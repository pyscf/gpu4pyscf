/*
 * Copyright 2026 The PySCF Developers. All Rights Reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// Kernels of the sgX exchange matrix (sgx.cuh). The matrix products F = X D
// and K = X^T G are done by the caller (gpu4pyscf/sgx/sgx.py). All arrays are
// row-major device memory: ao, F and G are ngrid x nao, coords ngrid x 3.

#include <limits.h>
#include <stdio.h>
#include <string.h>
#include <algorithm>
#include "gpu_compat.h"
#include "pair_potential.cuh"

#define THREADS 256
// Threads per block of scale_rows_fmax_kernel: one per column, at most this many.
#define FMAX_MAX_THREADS 512
// Grid-stride launches of contract_potential_kernel stay below 2^32 threads.
#define MAX_TASK_BLOCKS (1 << 20)
// Largest npairs * nblocks of one class: task indices and thread ids fit an int.
#define MAX_TASKS (INT_MAX - THREADS)

static __global__ void eval_ao_kernel(double *ao, const Shell *shells, int nshells, const double *exponents,
                                      const double *coefficients, const double *coords, int ngrid, int nao)
{
    setup_context();
    const int g = blockIdx_x * blockDim_x + threadIdx_x;
    if (g >= ngrid) {
        return;
    }
    const double r[3] = {coords[3 * (size_t)g], coords[3 * (size_t)g + 1], coords[3 * (size_t)g + 2]};
    for (int s = 0; s < nshells; ++s) {
        eval_shell(shells[s], exponents, coefficients, r, ao + (size_t)g * nao + shells[s].ao_offset);
    }
}

// F[g][mu] *= w_g and Fmax[b][s] = the bits of max |F[g][mu]| over the points
// g of grid block b and the functions mu of shell s. One CUDA block per grid block,
// thread t owns columns t, t + blockDim, ..., so all loads and stores of F
// are coalesced. The maximum over a shell's columns is an integer atomicMax
// on the bits of |F|: for non-negative doubles the IEEE bit patterns order
// like the values, and a NaN (bits above +inf) wins, so that no task of its
// shell is screened out.
static __global__ void scale_rows_fmax_kernel(double *F, const double *weights, int ngrid, int nao,
                                              const int *ao_shell, int nshells, unsigned long long *Fmax)
{
    setup_context();
    const int g_begin = blockIdx_x * GRID_POINTS_PER_BLOCK;
    const int g_end = min(g_begin + GRID_POINTS_PER_BLOCK, ngrid);
    unsigned long long *fmax_row = Fmax + (size_t)blockIdx_x * nshells;
    for (int s = threadIdx_x; s < nshells; s += blockDim_x) {
        fmax_row[s] = 0ull;
    }
    __syncthreads();
    for (int mu = threadIdx_x; mu < nao; mu += blockDim_x) {
        double *f = F + (size_t)g_begin * nao + mu;
        unsigned long long m = 0ull;
        for (int g = g_begin; g < g_end; ++g) {
            const double v = *f * weights[g];
            *f = v;
            const double a = fabs(v);
            unsigned long long bits;
            memcpy(&bits, &a, sizeof(bits));
            m = bits > m ? bits : m;
            f += nao;
        }
        atomicMax(&fmax_row[ao_shell[mu]], m);
    }
}

// The tasks t = p * nblocks + b (pair p of one class, grid block b) that pass
// the density screening, appended to tasks; *ntasks counts them. The order of
// the tasks varies from run to run, the set does not.
static __global__ void select_tasks_kernel(int *tasks, int *ntasks, const ShellPair *pairs, int npairs,
                                           const unsigned long long *Fmax, int nshells, int nblocks)
{
    setup_context();
    DECLARE_SHARED(int, block_count);
    DECLARE_SHARED(int, block_offset);
    const int t = blockIdx_x * blockDim_x + threadIdx_x;
    bool keep = false;
    if (t < npairs * nblocks) {
        const int p = t / nblocks;
        const int b = t - p * nblocks;
        const ShellPair pair = pairs[p];
        double fi, fj;
        memcpy(&fi, Fmax + (size_t)b * nshells + pair.i, sizeof(fi));
        memcpy(&fj, Fmax + (size_t)b * nshells + pair.j, sizeof(fj));
        // A NaN bound keeps the task.
        keep = !(pair.bound * fmax(fi, fj) <= DENSITY_SCREEN_CUTOFF);
    }
    if (threadIdx_x == 0) {
        block_count = 0;
    }
    __syncthreads();
    int slot = 0;
    if (keep) {
        slot = atomicAdd(&block_count, 1);
    }
    __syncthreads();
    if (threadIdx_x == 0) {
        block_offset = atomicAdd(ntasks, block_count);
    }
    __syncthreads();
    if (keep) {
        tasks[block_offset + slot] = t;
    }
}

// G[g][.] += A(r_g) F[g][.] for the shell pairs of class (LA, LB): CUDA block
// i runs task tasks[i], thread k grid point b * GRID_POINTS_PER_BLOCK + k.
// Pairs of different blocks write the same rows of G, hence atomicAdd.
template <int LA, int LB>
__global__ void contract_potential_kernel(double *G, const double *F, const double *coords, int ngrid, int nao,
                                          const Shell *shells, const ShellPair *pairs, const PrimPair *prims,
                                          const double *hermite_E, const int *tasks, int ntasks, int nblocks)
{
    setup_context();
    constexpr int ni = ncart(LA);
    constexpr int nj = ncart(LB);
    for (int i = blockIdx_x; i < ntasks; i += gridDim_x) {
        const int task = tasks[i];
        const int p = task / nblocks;
        const int g = (task - p * nblocks) * GRID_POINTS_PER_BLOCK + threadIdx_x;
        if (g >= ngrid) {
            continue;
        }
        const double r[3] = {coords[3 * (size_t)g], coords[3 * (size_t)g + 1], coords[3 * (size_t)g + 2]};
        const double *f = F + (size_t)g * nao;
        double *row = G + (size_t)g * nao;
        const ShellPair pair = pairs[p];
        const Shell si = shells[pair.i];
        const Shell sj = shells[pair.j];
        double A[ni * nj];
        pair_potential(LA, LB, si, prims + pair.prim_offset, pair.nprim, hermite_E, r, A);
        // F into registers before the first atomicAdd: the compiler cannot
        // tell that F and G do not overlap.
        double fi[ni];
        double fj[nj];
        for (int a = 0; a < ni; ++a) {
            fi[a] = f[si.ao_offset + a];
        }
        for (int b = 0; b < nj; ++b) {
            fj[b] = f[sj.ao_offset + b];
        }
        for (int a = 0; a < ni; ++a) {
            double sum = 0.;
            for (int b = 0; b < nj; ++b) {
                sum += A[a * nj + b] * fj[b];
            }
            atomicAdd(row + si.ao_offset + a, sum);
        }
        // A is symmetric: the transposed block goes to the rows of shell j.
        if (pair.i != pair.j) {
            for (int b = 0; b < nj; ++b) {
                double sum = 0.;
                for (int a = 0; a < ni; ++a) {
                    sum += A[a * nj + b] * fi[a];
                }
                atomicAdd(row + sj.ao_offset + b, sum);
            }
        }
    }
}

static int check_launch(const char *name)
{
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA Error in %s: %s\n", name, cudaGetErrorString(err));
        return 1;
    }
    return 0;
}

extern "C" {
int SGXeval_ao(double *ao, const Shell *shells, int nshells, const double *exponents,
               const double *coefficients, const double *coords, int ngrid, int nao, cudaStream_t stream)
{
    LAUNCH_KERNEL(eval_ao_kernel, make_grid((ngrid + THREADS - 1) / THREADS), make_block(THREADS), 0, stream,
                  ao, shells, nshells, exponents, coefficients, coords, ngrid, nao);
    return check_launch("SGXeval_ao");
}

// Fmax: (ngrid + GRID_POINTS_PER_BLOCK - 1) / GRID_POINTS_PER_BLOCK x nshells
int SGXscale_rows_fmax(double *F, const double *weights, int ngrid, int nao, const int *ao_shell, int nshells,
                       unsigned long long *Fmax, cudaStream_t stream)
{
    const int nblocks = (ngrid + GRID_POINTS_PER_BLOCK - 1) / GRID_POINTS_PER_BLOCK;
    // a multiple of the warp or wavefront size
    const int threads = std::min((nao + 63) / 64 * 64, FMAX_MAX_THREADS);
    LAUNCH_KERNEL(scale_rows_fmax_kernel, make_grid(nblocks), make_block(threads), 0, stream,
                  F, weights, ngrid, nao, ao_shell, nshells, Fmax);
    return check_launch("SGXscale_rows_fmax");
}

// tasks holds npairs * nblocks ints; *ntasks must be zero on entry.
int SGXselect_tasks(int *tasks, int *ntasks, const ShellPair *pairs, int npairs, const unsigned long long *Fmax,
                    int nshells, int ngrid, cudaStream_t stream)
{
    const int nblocks = (ngrid + GRID_POINTS_PER_BLOCK - 1) / GRID_POINTS_PER_BLOCK;
    if ((long long)npairs * nblocks > MAX_TASKS) {
        fprintf(stderr, "SGXselect_tasks: %d shell pairs x %d grid blocks exceed %d tasks\n",
                npairs, nblocks, MAX_TASKS);
        return 1;
    }
    const int ntotal = npairs * nblocks;
    LAUNCH_KERNEL(select_tasks_kernel, make_grid((ntotal + THREADS - 1) / THREADS), make_block(THREADS), 0,
                  stream, tasks, ntasks, pairs, npairs, Fmax, nshells, nblocks);
    return check_launch("SGXselect_tasks");
}

// G += the contribution of the pairs of class (la, lb) in tasks[0 .. ntasks).
int SGXcontract_potential(double *G, const double *F, const double *coords, int ngrid, int nao,
                          const Shell *shells, const ShellPair *pairs, const PrimPair *prims,
                          const double *hermite_E, const int *tasks, int ntasks, int la, int lb,
                          cudaStream_t stream)
{
    if (ntasks == 0) {
        return 0;
    }
    if (lb > la) {
        fprintf(stderr, "SGXcontract_potential: la = %d < lb = %d\n", la, lb);
        return 1;
    }
    const int nblocks = (ngrid + GRID_POINTS_PER_BLOCK - 1) / GRID_POINTS_PER_BLOCK;
    const auto grid = make_grid(std::min(ntasks, MAX_TASK_BLOCKS));
    const auto block = make_block(GRID_POINTS_PER_BLOCK);
    switch (pair_class(la, lb)) {
    case 0: LAUNCH_KERNEL((contract_potential_kernel<0, 0>), grid, block, 0, stream,
                          G, F, coords, ngrid, nao, shells, pairs, prims, hermite_E, tasks, ntasks, nblocks); break;
    case 1: LAUNCH_KERNEL((contract_potential_kernel<1, 0>), grid, block, 0, stream,
                          G, F, coords, ngrid, nao, shells, pairs, prims, hermite_E, tasks, ntasks, nblocks); break;
    case 2: LAUNCH_KERNEL((contract_potential_kernel<1, 1>), grid, block, 0, stream,
                          G, F, coords, ngrid, nao, shells, pairs, prims, hermite_E, tasks, ntasks, nblocks); break;
    case 3: LAUNCH_KERNEL((contract_potential_kernel<2, 0>), grid, block, 0, stream,
                          G, F, coords, ngrid, nao, shells, pairs, prims, hermite_E, tasks, ntasks, nblocks); break;
    case 4: LAUNCH_KERNEL((contract_potential_kernel<2, 1>), grid, block, 0, stream,
                          G, F, coords, ngrid, nao, shells, pairs, prims, hermite_E, tasks, ntasks, nblocks); break;
    case 5: LAUNCH_KERNEL((contract_potential_kernel<2, 2>), grid, block, 0, stream,
                          G, F, coords, ngrid, nao, shells, pairs, prims, hermite_E, tasks, ntasks, nblocks); break;
    default:
        fprintf(stderr, "SGXcontract_potential: no kernel for la = %d, lb = %d\n", la, lb);
        return 1;
    }
    return check_launch("SGXcontract_potential");
}
}
