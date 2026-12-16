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

#include <stdio.h>
#include <new>
#include "rys/rys_generator.cuh"
#include "rys/rsh_rys_roots.cuh"

// Compile both generators together to share the quadrature and DCT constants.
#include "rys/rsh_rys_roots.cu"

// For x > cut, y=x*u*u gives the generalized Laguerre rule with alpha=-1/2.
__device__ static void init_asymptotic_rule(double *table, int n)
{
    constexpr double HALF_SQRT_PI = 0.88622692545275801365;
    int base = n * (n - 1) / 2;
    sr_dd d[RYS_MAX_ROOTS], e[RYS_MAX_ROOTS], z2[RYS_MAX_ROOTS];
    for (int i = 0; i < n; ++i) {
        d[i] = sr_dd_make(2*i + 0.5);
        e[i] = sr_dd_sqrt(sr_dd_make((i+1) * (i+0.5)));
    }
    sr_tql2_first_row_dd(n, d, e, z2);
    double *tail = table + RYS_PAIRS * RYS_INTERVALS * RYS_PATCH_DOUBLES;
    for (int i = 0; i < n; ++i) {
        tail[2*(base+i)] = d[i].hi;
        tail[2*(base+i)+1] = HALF_SQRT_PI * z2[i].hi;
    }
}

// One warp handles three intervals of the same order, ten lanes per interval.
constexpr int NODES_PER_INTERVAL = 10;
constexpr int INTERVALS_PER_BLOCK = 3;
constexpr int BLOCKS_PER_ORDER = RYS_INTERVALS / INTERVALS_PER_BLOCK;
static_assert(RYS_INTERVALS % INTERVALS_PER_BLOCK == 0, "Incomplete Rys block");

__global__ static void init_regular_kernel(double *table)
{
    setup_context();
    int tid = threadIdx_x;
    // Reserve block zero for the large-x rules, one thread per order.
    if (blockIdx_x == 0) {
        if (tid < RYS_MAX_ROOTS) {
            init_asymptotic_rule(table, tid + 1);
        }
        return;
    }

    int block = blockIdx_x - 1;
    int n = block / BLOCKS_PER_ORDER + 1;
    int slot = tid / NODES_PER_INTERVAL;
    int lane = tid % NODES_PER_INTERVAL;
    int interval = (block % BLOCKS_PER_ORDER) * INTERVALS_PER_BLOCK + slot;
    DECLARE_SHARED(double, roots, [INTERVALS_PER_BLOCK][RYS_MAX_ROOTS][NODES_PER_INTERVAL]);
    DECLARE_SHARED(double, weights, [INTERVALS_PER_BLOCK][RYS_MAX_ROOTS][NODES_PER_INTERVAL]);

    // Each lane solves all n roots at one Chebyshev node.
    if (slot < INTERVALS_PER_BLOCK) {
        double cut = 35 + 5 * n;
        double dt = cut / ((cut + RYS_CT) * RYS_INTERVALS);
        double t = (interval + 0.5 + 0.5 * c_sr_cheb_u10[lane]) * dt;
        double x = RYS_CT * t / (1 - t);
        double r[RYS_MAX_ROOTS], w[RYS_MAX_ROOTS];
        // A zero lower bound gives the full-range measure exp(-x*u*u) du.
        rys_stieltjes_node_dd(n, sr_dd_make(x), sr_dd_make(0), r, w);
        for (int i = 0; i < n; ++i) {
            roots[slot][i][lane] = r[i];
            weights[slot][i][lane] = w[i];
        }
    }
    __syncthreads();

    // The first n lanes now fit one root-weight pair each across all nodes.
    if (slot < INTERVALS_PER_BLOCK && lane < n) {
        int base = n * (n - 1) / 2;
        int patch = base * RYS_INTERVALS + interval * n + lane;
        fit_rys_pair(roots[slot][lane], weights[slot][lane],
                     table + patch * RYS_PATCH_DOUBLES);
    }
}

extern "C"
int init_rys_table(RysTableDesc **out, double **regular, cudaStream_t stream)
{
    auto desc = new (std::nothrow) RysTableDesc{};
    if (!desc) return 1;
    size_t size = RYS_PAIRS * (RYS_INTERVALS * RYS_PATCH_DOUBLES + 2) * sizeof(double);
    double *buf = nullptr;
    cudaError_t err = cudaMalloc((void **)&buf, size);
    if (err == cudaSuccess) {
        auto grid = make_grid(1 + RYS_MAX_ROOTS * BLOCKS_PER_ORDER);
        auto block = make_block(32);
        LAUNCH_KERNEL(init_regular_kernel, grid, block, 0, stream, buf);
        err = cudaGetLastError();
        if (err == cudaSuccess) err = cudaStreamSynchronize(stream);
    }
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA Error initializing regular Rys table: %s\n", cudaGetErrorString(err));
        if (buf) cudaFree(buf);
        delete desc;
        return 1;
    }
    desc->regular = buf;
    *regular = buf;
    *out = desc;
    return 0;
}

// Exercise the same cooperative writes as the integral kernels, with theta = 1.
__global__ static void eval_rys_kernel(RysDesc desc, int n, int count, double omega, double lr, double sr,
                                       const double *x, double *rw)
{
    setup_context();
    int i = global_x;
    if (i >= count * n) return;
    int roots = rys_two_rules(omega, lr, sr) ? 2*n : n;
    rys_roots_for_k(desc, roots, 1., x[i / n], rw + (i / n) * 2*roots, omega, lr, sr, 1, n, i % n);
}

extern "C"
int eval_rys_test(const RysDesc *desc, int n, int count, double omega, double lr, double sr,
                  const double *x, double *rw, cudaStream_t stream)
{
    if (n < 1 || n > RYS_MAX_ROOTS) return 1;
    auto grid = make_grid((n * count + 127) / 128);
    auto block = make_block(128);
    LAUNCH_KERNEL(eval_rys_kernel, grid, block, 0, stream, *desc, n, count, omega, lr, sr, x, rw);
    return (int)cudaGetLastError();
}
