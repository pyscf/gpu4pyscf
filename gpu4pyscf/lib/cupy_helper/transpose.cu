/*
 * Copyright 2021-2024 The PySCF Developers. All Rights Reserved.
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

#include "gpu_compat.h"

#define THREADS     16
#define BLOCK_DIM   16

static __global__
void _transpose_dsum(double *a, int n, int counts, int hermi)
{
    setup_context();
    // Pad the row stride to reduce bank conflicts in transposed accesses.
    DECLARE_SHARED(double, block, [THREADS][THREADS+1]);
    if(blockIdx_x > blockIdx_y){
        return;
    }

    int blockx_off = blockIdx_x * BLOCK_DIM;
    int blocky_off = blockIdx_y * BLOCK_DIM;
    size_t x0 = blockx_off + threadIdx_x;
    size_t y0 = blocky_off + threadIdx_y;
    size_t x1 = blocky_off + threadIdx_x;
    size_t y1 = blockx_off + threadIdx_y;
    size_t nn = n * n;
    size_t xy0 = y0 * n + x0;
    size_t xy1 = y1 * n + x1;

    for (int k = 0; k < counts; ++k) {
        double *pa = a + nn * k;
        if (x0 < n && y0 < n){
            block[threadIdx_y][threadIdx_x] = pa[xy0];
        }
        __syncthreads();
        if (x1 < n && y1 < n){
            if (hermi == 1) {
                block[threadIdx_x][threadIdx_y] += pa[xy1];
            } else {
                block[threadIdx_x][threadIdx_y] -= pa[xy1];
            }
        }
        __syncthreads();

        if(x0 < n && y0 < n){
            pa[xy0] = block[threadIdx_y][threadIdx_x];
        }
        if(x1 < n && y1 < n){
            if (hermi == 1) {
                pa[xy1] = block[threadIdx_x][threadIdx_y];
            } else {
                pa[xy1] = -block[threadIdx_x][threadIdx_y];
            }
        }
        __syncthreads();
    }
}

static __global__
void _transpose_zsum(double *a, int n, int counts, int hermi)
{
    setup_context();
    // Pad both components for transposed shared-memory accesses.
    DECLARE_SHARED(double, blockR, [THREADS][THREADS+1]);
    DECLARE_SHARED(double, blockI, [THREADS][THREADS+1]);
    if(blockIdx_x > blockIdx_y){
        return;
    }

    int blockx_off = blockIdx_x * BLOCK_DIM;
    int blocky_off = blockIdx_y * BLOCK_DIM;
    size_t x0 = blockx_off + threadIdx_x;
    size_t y0 = blocky_off + threadIdx_y;
    size_t x1 = blocky_off + threadIdx_x;
    size_t y1 = blockx_off + threadIdx_y;
    size_t nn = n * n * 2;
    size_t xy0 = (y0 * n + x0) * 2;
    size_t xy1 = (y1 * n + x1) * 2;

    for (int k = 0; k < counts; ++k) {
        double *pa = a + nn * k;
        if (x0 < n && y0 < n){
            blockR[threadIdx_y][threadIdx_x] = pa[xy0  ];
            blockI[threadIdx_y][threadIdx_x] = pa[xy0+1];
        }
        __syncthreads();
        if (x1 < n && y1 < n){
            if (hermi == 1) {
                blockR[threadIdx_x][threadIdx_y] += pa[xy1  ];
                blockI[threadIdx_x][threadIdx_y] -= pa[xy1+1];
            } else {
                blockR[threadIdx_x][threadIdx_y] -= pa[xy1  ];
                blockI[threadIdx_x][threadIdx_y] += pa[xy1+1];
            }
        }
        __syncthreads();

        if(x0 < n && y0 < n){
            pa[xy0  ] = blockR[threadIdx_y][threadIdx_x];
            pa[xy0+1] = blockI[threadIdx_y][threadIdx_x];
        }
        if(x1 < n && y1 < n){
            if (hermi == 1) {
                pa[xy1  ] =  blockR[threadIdx_x][threadIdx_y];
                pa[xy1+1] = -blockI[threadIdx_x][threadIdx_y];
            } else {
                pa[xy1  ] = -blockR[threadIdx_x][threadIdx_y];
                pa[xy1+1] =  blockI[threadIdx_x][threadIdx_y];
            }
        }
        __syncthreads();
    }
}

static __device__ __forceinline__
void transpose_add_value(double *out, double value)
{
    *out += value;
}

static __device__ __forceinline__
void transpose_add_value(double2 *out, double2 value)
{
    out->x += value.x;
    out->y += value.y;
}

// Load and store contiguous rows, transposing through a padded shared tile.
template <typename T, bool indexed_add>
static __global__
void _transpose_copy(T *out, const T *inp, size_t out_stride,
                     size_t rows, size_t cols, const int *indices)
{
    setup_context();
    DECLARE_SHARED(T, tile, [32][33]);
    size_t nx = (cols + 31) / 32;
    size_t ntiles = nx * ((rows + 31) / 32);
    for (size_t t = blockIdx_x; t < ntiles; t += gridDim_x) {
        size_t x0 = (t % nx) * 32;
        size_t y0 = (t / nx) * 32;
        size_t x = x0 + threadIdx_x;
        for (int j = threadIdx_y; j < 32; j += blockDim_y) {
            if (x < cols && y0 + j < rows) {
                tile[j][threadIdx_x] = inp[(y0 + j) * cols + x];
            }
        }
        __syncthreads();
        size_t y = y0 + threadIdx_x;
        for (int j = threadIdx_y; j < 32; j += blockDim_y) {
            if (y < rows && x0 + j < cols) {
                if (indexed_add) {
                    // indices are unique within this launch. Different launches
                    // may overlap, provided they execute on the same stream.
                    transpose_add_value(out + (x0 + j) * out_stride + indices[y],
                                        tile[threadIdx_x][j]);
                } else {
                    out[(x0 + j) * out_stride + y] = tile[threadIdx_x][j];
                }
            }
        }
        __syncthreads();
    }
}

extern "C" {
int transpose_copy(double *out, const double *inp, size_t out_stride,
                   size_t rows, size_t cols, int is_complex, cudaStream_t stream)
{
    if (rows == 0 || cols == 0) return 0;
    size_t nblocks = ((rows + 31) / 32) * ((cols + 31) / 32);
    if (nblocks > 65535) nblocks = 65535;
    auto blocks = make_grid(nblocks);
    auto threads = make_block(32, 8);
    if (is_complex) {
        LAUNCH_KERNEL((_transpose_copy<double2, false>), blocks, threads, 0, stream,
                      (double2 *)out, (const double2 *)inp, out_stride, rows, cols, nullptr);
    } else {
        LAUNCH_KERNEL((_transpose_copy<double, false>), blocks, threads, 0, stream,
                      out, inp, out_stride, rows, cols, nullptr);
    }
    return cudaGetLastError() != cudaSuccess;
}

int transpose_add(double *out, const double *inp, const int *indices,
                  size_t out_stride, size_t rows, size_t cols,
                  int is_complex, cudaStream_t stream)
{
    if (rows == 0 || cols == 0) return 0;
    size_t nblocks = ((rows + 31) / 32) * ((cols + 31) / 32);
    if (nblocks > 65535) nblocks = 65535;
    auto blocks = make_grid(nblocks);
    auto threads = make_block(32, 8);
    if (is_complex) {
        LAUNCH_KERNEL((_transpose_copy<double2, true>), blocks, threads, 0, stream,
                      (double2 *)out, (const double2 *)inp, out_stride, rows, cols, indices);
    } else {
        LAUNCH_KERNEL((_transpose_copy<double, true>), blocks, threads, 0, stream,
                      out, inp, out_stride, rows, cols, indices);
    }
    return cudaGetLastError() != cudaSuccess;
}

int transpose_dsum(double *a, int n, int counts, int hermi, cudaStream_t stream)
{
    int ntile = (n + THREADS - 1) / THREADS;
    auto threads = make_block(THREADS, THREADS);
    auto blocks = make_grid(ntile, ntile);
    LAUNCH_KERNEL(_transpose_dsum, blocks, threads, 0, stream,
                  a, n, counts, hermi);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return 1;
    }
    return 0;
}

int transpose_zsum(double *a, int n, int counts, int hermi, cudaStream_t stream)
{
    int ntile = (n + THREADS - 1) / THREADS;
    auto threads = make_block(THREADS, THREADS);
    auto blocks = make_grid(ntile, ntile);
    LAUNCH_KERNEL(_transpose_zsum, blocks, threads, 0, stream,
                  a, n, counts, hermi);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return 1;
    }
    return 0;
}
}
