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

// One thread per order and interval. At low=0 the SR measure reduces to
// exp(-x*u*u) du and the quadrature variable is u*u.
__global__ static void init_regular_kernel(double *table)
{
    setup_context();
    int tid = global_x;
    int n = tid / RYS_INTERVALS + 1;
    if (n > RYS_MAX_ROOTS) return;
    int it = tid % RYS_INTERVALS;
    int base = n * (n - 1) / 2;
    double cut = 35 + 5 * n;
    double dt = cut / ((cut + RYS_CT) * RYS_INTERVALS);
    double roots[RYS_MAX_ROOTS][10], weights[RYS_MAX_ROOTS][10];
    for (int j = 0; j < 10; ++j) {
        double t = (it + 0.5 + 0.5 * c_sr_cheb_u10[j]) * dt;
        double x = RYS_CT * t / (1 - t);
        double r[RYS_MAX_ROOTS], w[RYS_MAX_ROOTS];
        rys_stieltjes_node_dd(n, sr_dd_make(x), sr_dd_make(0), r, w);
        for (int i = 0; i < n; ++i) {
            roots[i][j] = r[i];
            weights[i][j] = w[i];
        }
    }
    for (int i = 0; i < n; ++i) {
        int patch = base * RYS_INTERVALS + it * n + i;
        fit_rys_pair(roots[i], weights[i], table + patch * RYS_PATCH_DOUBLES);
    }

    // For x > cut, y=x*u*u gives the generalized Laguerre rule with alpha=-1/2.
    if (it == 0) {
        sr_dd d[RYS_MAX_ROOTS], e[RYS_MAX_ROOTS], z2[RYS_MAX_ROOTS];
        for (int i = 0; i < n; ++i) {
            d[i] = sr_dd_make(2*i + 0.5);
            e[i] = sr_dd_sqrt(sr_dd_make((i+1) * (i+0.5)));
        }
        sr_tql2_first_row_dd(n, d, e, z2);
        double *tail = table + RYS_PAIRS * RYS_INTERVALS * RYS_PATCH_DOUBLES;
        for (int i = 0; i < n; ++i) {
            tail[2*(base+i)] = d[i].hi;
            tail[2*(base+i)+1] = 0.88622692545275801365 * z2[i].hi;
        }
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
        auto grid = make_grid((RYS_MAX_ROOTS * RYS_INTERVALS + 31) / 32);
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

__global__ static void eval_regular_kernel(const double *table, int n, int count,
                                           const double *x, double *rw)
{
    setup_context();
    int i = global_x;
    if (i >= count * n) return;
    double r, w;
    rys_root_pair(table, n, i % n, x[i / n], r, w);
    rw[2*i] = r;
    rw[2*i+1] = w;
}

extern "C"
int eval_rys_test(const RysTableDesc *desc, int n, int count,
                  const double *x, double *rw, cudaStream_t stream)
{
    if (n < 1 || n > RYS_MAX_ROOTS) return 1;
    auto grid = make_grid((n * count + 127) / 128);
    auto block = make_block(128);
    LAUNCH_KERNEL(eval_regular_kernel, grid, block, 0, stream, desc->regular, n, count, x, rw);
    return (int)cudaGetLastError();
}
