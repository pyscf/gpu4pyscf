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

#include <stdio.h>
#include "ozaki2_gemm.cuh"

// ============================================================================
// GGA/MGGA XC Fock Matrix Build, applying General Ozaki-II INT8 Tensor Core
// And Kernel Fusion
// ============================================================================

// Maximum K-chunk size for GGA weight_vxc quantization (32 * 128 = 4096):
// matches MIN_BLK_SIZE (4096) and keeps __shared__ double sm_B[GGA_MAX_K_CHUNK] at 32 KB (< 48 KB static smem).
#define GGA_MAX_K_CHUNK 4096

template<int SYMMETRIC, int ATOMIC>
__device__ __forceinline__ void add_fock_element(
    double* __restrict__ vmat, int nao,
    const int* __restrict__ ao_idx,
    int i, int j, double val
)
{
    if constexpr (SYMMETRIC) {
        if (i > j) {
            return;
        }
        double scale = (i == j) ? 1.0 : 2.0;
        if constexpr (ATOMIC) {
            atomicAdd(&vmat[(size_t)ao_idx[i] * nao + ao_idx[j]], scale * val);
        } else {
            vmat[(size_t)ao_idx[i] * nao + ao_idx[j]] += scale * val;
        }
    } else {
        if constexpr (ATOMIC) {
            atomicAdd(&vmat[(size_t)ao_idx[i] * nao + ao_idx[j]], val);
        } else {
            vmat[(size_t)ao_idx[i] * nao + ao_idx[j]] += val;
        }
    }
}

// Fused _scale_ao + Ozaki-II CRT quantization for GGA (vxc_rho, vxc_nabla_rho).
template<int S>
__global__ void ozaki2_quantize_rho4_ao(
    const double* __restrict__ ao,
    const double* __restrict__ weight_vxc, int ngrids,
    int M, int n_K_total, int i_K_start, int n_K_valid, int n_K_chunk, int M_padded,
    int8_t* __restrict__ A_i8,
    int8_t* __restrict__ B_i8,
    int* __restrict__ A_exp2_exponents,
    int* __restrict__ B_exp2_exponents
)
{
    int row = blockIdx.x;
    int tid = threadIdx.x;
    size_t stride_s = (size_t)M_padded * n_K_chunk;
    size_t row_offset = (size_t)row * n_K_chunk;

    if (row >= M) {
        if (tid == 0) {
            A_exp2_exponents[row] = OZAKI2_EXP_FOR_ZERO;
            B_exp2_exponents[row] = OZAKI2_EXP_FOR_ZERO;
        }
        for (int k_i32 = tid * 4; k_i32 < n_K_chunk; k_i32 += blockDim.x * 4) {
            #pragma unroll
            for (int s = 0; s < S; s++) {
                *(uint32_t*)(A_i8 + (size_t)s * stride_s + row_offset + k_i32) = 0;
                *(uint32_t*)(B_i8 + (size_t)s * stride_s + row_offset + k_i32) = 0;
            }
        }
        return;
    }

    size_t ao_stride_axis0 = (size_t)M * n_K_total;
    const double* ao0 = ao + (size_t)row * n_K_total + i_K_start;
    const double* ao1 = ao0 + ao_stride_axis0;
    const double* ao2 = ao1 + ao_stride_axis0;
    const double* ao3 = ao2 + ao_stride_axis0;
    const double* w0 = weight_vxc + i_K_start;
    const double* w1 = w0 + ngrids;
    const double* w2 = w1 + ngrids;
    const double* w3 = w2 + ngrids;

    __shared__ double sm_B[GGA_MAX_K_CHUNK];
    double sum2A = 0.0;
    double sum2B = 0.0;
    for (int k = tid; k < n_K_valid; k += blockDim.x) {
        double a = ao0[k];
        double b = a * w0[k] + ao1[k] * w1[k] + ao2[k] * w2[k] + ao3[k] * w3[k];
        sm_B[k] = b;
        sum2A = fma(a, a, sum2A);
        sum2B = fma(b, b, sum2B);
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum2A += __shfl_down_sync(0xffffffff, sum2A, offset, 32);
        sum2B += __shfl_down_sync(0xffffffff, sum2B, offset, 32);
    }
    __shared__ double sm_A_for_block_sum[8];
    __shared__ double sm_B_for_block_sum[8];
    if ((tid & 31) == 0) { // (tid % 32) == 0
        sm_A_for_block_sum[tid >> 5] = sum2A; // tid / 32
        sm_B_for_block_sum[tid >> 5] = sum2B; // tid / 32
    }
    __syncthreads();
    double total2A = 0.0, total2B = 0.0;
    int n_warps = blockDim.x >> 5;
    for (int w = 0; w < n_warps; w++) {
        total2A += sm_A_for_block_sum[w];
        total2B += sm_B_for_block_sum[w];
    }
    double normA = sqrt(total2A);
    double normB = sqrt(total2B);

    int exp_A = (normA > 0.0) ? ilogb(normA) : OZAKI2_EXP_FOR_ZERO;
    int exp_B = (normB > 0.0) ? ilogb(normB) : OZAKI2_EXP_FOR_ZERO;
    if (tid == 0) {
        A_exp2_exponents[row] = exp_A;
        B_exp2_exponents[row] = exp_B;
    }
    if (exp_A == OZAKI2_EXP_FOR_ZERO && exp_B == OZAKI2_EXP_FOR_ZERO) {
        return;
    }

    constexpr int b_bits = crt_mantissa_bits[S];
    double scale_A = (exp_A > OZAKI2_EXP_FOR_ZERO) ? ldexp(1.0, (b_bits - 1) - exp_A) : 0.0;
    double scale_B = (exp_B > OZAKI2_EXP_FOR_ZERO) ? ldexp(1.0, (b_bits - 1) - exp_B) : 0.0;

    for (int i_k4 = tid * 4; i_k4 < n_K_chunk; i_k4 += blockDim.x * 4) {
        double a[4] = {0.0, 0.0, 0.0, 0.0};
        double b[4] = {0.0, 0.0, 0.0, 0.0};
        #pragma unroll
        for (int i_in_k4 = 0; i_in_k4 < 4; i_in_k4++) {
            int k = i_k4 + i_in_k4;
            if (k < n_K_valid) {
                a[i_in_k4] = ao0[k];
                b[i_in_k4] = sm_B[k];
            }
        }
        quantize_4_values_to_moduli<S>(a[0], a[1], a[2], a[3], scale_A, A_i8, stride_s, row_offset + i_k4);
        quantize_4_values_to_moduli<S>(b[0], b[1], b[2], b[3], scale_B, B_i8, stride_s, row_offset + i_k4);
    }
}

// General Ozaki-II INT8 Tensor Core GEMM (A * B^T) + CRT reconstruction + Fock scatter
template<int S, int ATOMIC>
__global__ __launch_bounds__(128, 6) void ozaki2_compute_gemm_and_form_fock(
    const int8_t* __restrict__ A_i8,
    const int8_t* __restrict__ B_i8,
    const int* __restrict__ A_exp2_exponents,
    const int* __restrict__ B_exp2_exponents,
    int M, int M_padded, int n_K_chunk, int n_K_chunk_per_split,
    double* __restrict__ vmat, int nao,
    const int* __restrict__ ao_idx
)
{
    int k_start = ATOMIC ? (blockIdx.z * n_K_chunk_per_split) : 0;
    int k_end = ATOMIC ? min(n_K_chunk, k_start + n_K_chunk_per_split) : n_K_chunk;
    if (k_start >= k_end) {
        return;
    }

    int n_tile = gridDim.x; // number of 32x32 tiles along each dimension (M_padded / 32)
    int n_tile_flatten = blockIdx.y * n_tile + blockIdx.x; // 1D flattened block index in [0, n_tile * n_tile)

    // L2-cache tile swizzling: group 8 consecutive tile-rows into a horizontal strip and
    // walk column-by-column inside each strip so concurrent blocks reuse the same A and B
    // tiles in L2 cache instead of streaming across the entire row width.
    // The group construction is intended only for L2 cache hit, and determines only the i_tile_row and i_tile_col variables.
    constexpr int n_tile_row_per_group = 8;
    int n_tile_2d_per_group = n_tile_row_per_group * n_tile;
    int i_group = n_tile_flatten / n_tile_2d_per_group;
    int i_tile_group_row_offset = i_group * n_tile_row_per_group;
    int n_tile_group_row_actual = min(n_tile - i_tile_group_row_offset, n_tile_row_per_group);
    int i_tile_2d_in_group = n_tile_flatten - i_group * n_tile_2d_per_group;
    int i_tile_row = i_tile_group_row_offset + (i_tile_2d_in_group % n_tile_group_row_actual);
    int i_tile_col = i_tile_2d_in_group / n_tile_group_row_actual;

    __shared__ __align__(16) double output_tile[32][32];
    int i_row_block_start = i_tile_row * 32;
    int i_col_block_start = i_tile_col * 32;
    bool active = ozaki2_gemm_tile_32x32_to_smem<S>(
        A_i8, B_i8, A_exp2_exponents, B_exp2_exponents, M, M, M_padded, M_padded,
        i_row_block_start, i_col_block_start, k_start, k_end, n_K_chunk, output_tile
    );
    if (!active) {
        return;
    }

    for (int idx = threadIdx.x; idx < 32 * 32; idx += blockDim.x) {
        int r = idx >> 5; // idx / 32
        int c = idx & 31; // idx % 32
        if (i_row_block_start + r < M && i_col_block_start + c < M) {
            add_fock_element<0, ATOMIC>(vmat, nao, ao_idx, i_row_block_start + r, i_col_block_start + c, output_tile[r][c]);
        }
    }
}

template<int S>
__host__ static int GDFTcontract_rho4_to_fock_emulated_implementation(
    double* vmat, const double* ao, const double* weight_vxc, const int* ao_idx,
    int nao, int ngrids, int M, int K, cudaStream_t stream, void* workspace, size_t workspace_nbytes
)
{
    int M_padded = ((M + 31) / 32) * 32;
    int n_tile = M_padded / 32;
    size_t exponents_nbytes = (size_t)M_padded * 8ULL + 256ULL;
    size_t i8_nbytes_per_k = (size_t)2 * S * M_padded;
    size_t min_nbytes = i8_nbytes_per_k * 128ULL + exponents_nbytes;
    if (workspace_nbytes < min_nbytes) {
        fprintf(stderr,
                "Error in GDFTcontract_rho4_to_fock_emulated: insufficient workspace "
                "(workspace_nbytes=%zu < min_required=%zu for nao=%d, M=%d, M_padded=%d, K=%d, S=%d)\n",
                workspace_nbytes, min_nbytes, nao, M, M_padded, K, S);
        return 1;
    }
    size_t i8_available_nbytes = workspace_nbytes - exponents_nbytes;
    int K_chunk = (int)(i8_available_nbytes / i8_nbytes_per_k);
    K_chunk = (K_chunk / 128) * 128;
    int K_chunk_cap = GGA_MAX_K_CHUNK;
    if (K_chunk > K_chunk_cap) {
        K_chunk = K_chunk_cap;
    }

    int8_t* workspace_byte_ptr = (int8_t*)workspace;
    int8_t* A_i8 = workspace_byte_ptr;
    workspace_byte_ptr += (size_t)S * M_padded * K_chunk;
    int8_t* B_i8 = workspace_byte_ptr;
    workspace_byte_ptr += (((size_t)S * M_padded * K_chunk + 15ULL) / 16ULL) * 16ULL;
    int* A_exp2_exponents = (int*)workspace_byte_ptr;
    workspace_byte_ptr += (size_t)M_padded * 4ULL;
    int* B_exp2_exponents = (int*)workspace_byte_ptr;

    int n_tile_2d = n_tile * n_tile;
    for (int i_K_start = 0; i_K_start < K; i_K_start += K_chunk) {
        int n_K_valid = (K - i_K_start < K_chunk) ? (K - i_K_start) : K_chunk;
        int n_K_chunk = ((n_K_valid + 127) / 128) * 128;

        // Split-K heuristic: many NVIDIA GPUs have ~76-170 SMs (~450-1000 blocks/wave at 6 blocks/SM), so split K when tile count is below ~120-160 / ~400
        int n_split_k = 1;
        if (n_K_chunk >= 1024) {
            if (n_tile_2d < 120) {
                n_split_k = 4;
            } else if (n_tile_2d < 400) {
                n_split_k = 2;
            }
        }
        int n_K_chunk_per_split = ((n_K_chunk / n_split_k + 127) / 128) * 128;

        ozaki2_quantize_rho4_ao<S><<<M_padded, 256, 0, stream>>>(
            ao, weight_vxc, ngrids, M, K, i_K_start, n_K_valid, n_K_chunk, M_padded, A_i8, B_i8, A_exp2_exponents, B_exp2_exponents
        );

        dim3 gga_block_per_grid(n_tile, n_tile, n_split_k);
        constexpr dim3 gemm_thread_per_block(128, 1, 1);

        if (n_split_k > 1) {
            ozaki2_compute_gemm_and_form_fock<S, 1><<<gga_block_per_grid, gemm_thread_per_block, 0, stream>>>(
                A_i8, B_i8, A_exp2_exponents, B_exp2_exponents, M, M_padded, n_K_chunk, n_K_chunk_per_split, vmat, nao, ao_idx);
        } else {
            ozaki2_compute_gemm_and_form_fock<S, 0><<<gga_block_per_grid, gemm_thread_per_block, 0, stream>>>(
                A_i8, B_i8, A_exp2_exponents, B_exp2_exponents, M, M_padded, n_K_chunk, n_K_chunk, vmat, nao, ao_idx);
        }
    }

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA Error of GDFTcontract_rho4_to_fock_emulated: %s\n", cudaGetErrorString(err));
        return 1;
    }
    return 0;
}

// Partition tau weights weight_vxc_tau into positive and negative sets with sqrt(|0.5 * weight_vxc_tau|)
__global__ void partition_positive_negative_tau_wv(
    const double* __restrict__ weight_vxc_tau, int sliced_ngrids,
    int* __restrict__ vxctau_positive_original_i_grid, double* __restrict__ vxctau_positive_sqrt_wv,
    int* __restrict__ vxctau_negative_original_i_grid, double* __restrict__ vxctau_negative_sqrt_wv,
    int* __restrict__ counts
)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int tid_stride = blockDim.x * gridDim.x;
    int tid_in_warp = threadIdx.x & 31; // threadIdx.x % 32
    int i_warp = (tid & ~31); // (tid / 32) * 32
    for (int i_grid_offset = i_warp; i_grid_offset < sliced_ngrids; i_grid_offset += tid_stride) {
        int i_grid = i_grid_offset + tid_in_warp;
        double wv = (i_grid < sliced_ngrids) ? (0.5 * weight_vxc_tau[i_grid]) : 0.0;
        int if_positive = (wv > 0.0);
        int if_negative = (wv < 0.0);
        unsigned if_positive_warp_votes = __ballot_sync(0xffffffff, if_positive);
        unsigned if_negative_warp_votes = __ballot_sync(0xffffffff, if_negative);
        unsigned lower_lane_mask = (1u << tid_in_warp) - 1u; // bitmask with bits [0, tid_in_warp) set to 1
        if (if_positive_warp_votes) {
            int positive_idx_offset = 0;
            if (tid_in_warp == 0) {
                positive_idx_offset = atomicAdd(&counts[0], __popc(if_positive_warp_votes));
            }
            positive_idx_offset = __shfl_sync(0xffffffff, positive_idx_offset, 0, 32);
            if (if_positive) {
                int idx = positive_idx_offset + __popc(if_positive_warp_votes & lower_lane_mask);
                vxctau_positive_original_i_grid[idx] = i_grid;
                vxctau_positive_sqrt_wv[idx] = sqrt(wv);
            }
        }
        if (if_negative_warp_votes) {
            int negative_idx_offset = 0;
            if (tid_in_warp == 0) {
                negative_idx_offset = atomicAdd(&counts[1], __popc(if_negative_warp_votes));
            }
            negative_idx_offset = __shfl_sync(0xffffffff, negative_idx_offset, 0, 32);
            if (if_negative) {
                int idx = negative_idx_offset + __popc(if_negative_warp_votes & lower_lane_mask);
                vxctau_negative_original_i_grid[idx] = i_grid;
                vxctau_negative_sqrt_wv[idx] = sqrt(-wv);
            }
        }
    }
}

// Quantize 3 AO derivatives scaled by sqrt(|0.5 * weight_vxc_tau|) into a single symmetric slab
template<int S>
__global__ void ozaki2_quantize_tau_ao_symmetric(
    const double* __restrict__ ao,
    const int* __restrict__ vxctau_original_i_grid,
    const double* __restrict__ vxctau_sqrt_wv,
    const int* __restrict__ count_ptr,
    int M, int n_K_total, int i_K_start, int n_K_chunk_per_derivative_dimension, int M_padded,
    int8_t* __restrict__ A_i8,
    int* __restrict__ A_exp2_exponents
)
{
    int n_K_reordered = *count_ptr;
    if (i_K_start >= n_K_reordered) {
        return;
    }
    int n_K_valid = n_K_reordered - i_K_start;
    if (n_K_valid > n_K_chunk_per_derivative_dimension) {
        n_K_valid = n_K_chunk_per_derivative_dimension;
    }
    // Round n_K_valid up to a multiple of 4 so each derivative segment (dx, dy, dz) starts
    // on a 4-byte boundary for quantize_4_values_to_moduli's packed 4-int8 (uint32_t) stores.
    int n_K_valid_pad4 = (n_K_valid + 3) & ~3; // ((n_K_valid + 3) / 4) * 4
    int n_K_valid_3_derivative = 3 * n_K_valid_pad4;
    int n_K_chunk = ((n_K_valid_3_derivative + 127) / 128) * 128;

    int row = blockIdx.x;
    int tid = threadIdx.x;
    size_t stride_s = (size_t)M_padded * n_K_chunk;
    size_t row_offset = (size_t)row * n_K_chunk;

    if (row >= M) {
        if (tid == 0) {
            A_exp2_exponents[row] = OZAKI2_EXP_FOR_ZERO;
        }
        for (int k_i32 = tid * 4; k_i32 < n_K_chunk; k_i32 += blockDim.x * 4) {
            #pragma unroll
            for (int s = 0; s < S; s++) {
                *(uint32_t*)(A_i8 + (size_t)s * stride_s + row_offset + k_i32) = 0;
            }
        }
        return;
    }

    size_t ao_stride_axis0 = (size_t)M * n_K_total;
    const double* ao1 = ao + ao_stride_axis0 + (size_t)row * n_K_total;
    const double* ao2 = ao1 + ao_stride_axis0;
    const double* ao3 = ao2 + ao_stride_axis0;
    const int* original_i_grid_ptr = vxctau_original_i_grid + i_K_start;
    const double* sqrt_wv_ptr = vxctau_sqrt_wv + i_K_start;

    double sum2A = 0.0;
    for (int k = tid; k < n_K_valid; k += blockDim.x) {
        int i_grid_original = original_i_grid_ptr[k];
        double sqrt_wv = sqrt_wv_ptr[k];
        double vxc_dx = ao1[i_grid_original] * sqrt_wv;
        double vxc_dy = ao2[i_grid_original] * sqrt_wv;
        double vxc_dz = ao3[i_grid_original] * sqrt_wv;
        sum2A = fma(vxc_dx, vxc_dx, fma(vxc_dy, vxc_dy, fma(vxc_dz, vxc_dz, sum2A)));
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum2A += __shfl_down_sync(0xffffffff, sum2A, offset, 32);
    }
    __shared__ double sm_A_for_block_sum[8];
    int n_warps = blockDim.x >> 5;
    if ((tid & 31) == 0) { // (tid % 32) == 0
        sm_A_for_block_sum[tid >> 5] = sum2A; // tid / 32
    }
    __syncthreads();
    double total2A = 0.0;
    for (int w = 0; w < n_warps; w++) {
        total2A += sm_A_for_block_sum[w];
    }
    double normA = sqrt(total2A);

    int exp_A = (normA > 0.0) ? ilogb(normA) : OZAKI2_EXP_FOR_ZERO;
    if (tid == 0) {
        A_exp2_exponents[row] = exp_A;
    }
    if (exp_A == OZAKI2_EXP_FOR_ZERO) {
        return;
    }

    constexpr int b_bits = crt_mantissa_bits[S];
    double scale_A = ldexp(1.0, (b_bits - 1) - exp_A);

    for (int i_k4 = tid * 4; i_k4 < n_K_valid_pad4; i_k4 += blockDim.x * 4) {
        double vxc_dx[4] = {0.0, 0.0, 0.0, 0.0};
        double vxc_dy[4] = {0.0, 0.0, 0.0, 0.0};
        double vxc_dz[4] = {0.0, 0.0, 0.0, 0.0};
        #pragma unroll
        for (int i_in_k4 = 0; i_in_k4 < 4; i_in_k4++) {
            int k = i_k4 + i_in_k4;
            if (k < n_K_valid) {
                int i_grid_original = original_i_grid_ptr[k];
                double sqrt_wv = sqrt_wv_ptr[k];
                vxc_dx[i_in_k4] = ao1[i_grid_original] * sqrt_wv;
                vxc_dy[i_in_k4] = ao2[i_grid_original] * sqrt_wv;
                vxc_dz[i_in_k4] = ao3[i_grid_original] * sqrt_wv;
            }
        }
        quantize_4_values_to_moduli<S>(vxc_dx[0], vxc_dx[1], vxc_dx[2], vxc_dx[3], scale_A, A_i8, stride_s, row_offset + i_k4);
        quantize_4_values_to_moduli<S>(vxc_dy[0], vxc_dy[1], vxc_dy[2], vxc_dy[3], scale_A, A_i8, stride_s, row_offset + n_K_valid_pad4 + i_k4);
        quantize_4_values_to_moduli<S>(vxc_dz[0], vxc_dz[1], vxc_dz[2], vxc_dz[3], scale_A, A_i8, stride_s, row_offset + 2 * n_K_valid_pad4 + i_k4);
    }
    for (int k_i32 = n_K_valid_3_derivative + tid * 4; k_i32 < n_K_chunk; k_i32 += blockDim.x * 4) {
        #pragma unroll
        for (int s = 0; s < S; s++) {
            *(uint32_t*)(A_i8 + (size_t)s * stride_s + row_offset + k_i32) = 0;
        }
    }
}

// Map 1D linear upper-triangular index mn in [0, T*(T+1)/2) to 2D coordinates (m, n) with 0 <= m <= n < T.
__device__ __forceinline__ void unpack_upper_triangular_index(int mn, int& m, int& n)
{
    int r = (int)(sqrtf(2.0f * (float)mn + 0.25f) - 0.5f);
    while ((r + 1) * (r + 2) / 2 <= mn) {
        r++;
    }
    while (r * (r + 1) / 2 > mn) {
        r--;
    }
    n = r;
    m = mn - r * (r + 1) / 2;
}

// Symmetric Ozaki-II INT8 Tensor Core SYRK (SIGN * A * A^T) + CRT reconstruction + Fock scatter
template<int S, int ATOMIC, int SIGN>
__global__ __launch_bounds__(128, 6) void ozaki2_compute_syrk_and_form_fock(
    const int8_t* __restrict__ A_i8,
    const int* __restrict__ A_exp2_exponents,
    const int* __restrict__ count_ptr,
    int M, int M_padded, int i_K_start, int n_K_chunk_per_derivative_dimension, int n_split_k,
    double* __restrict__ vmat, int nao,
    const int* __restrict__ ao_idx
)
{
    int n_K_reordered = *count_ptr;
    if (i_K_start >= n_K_reordered) {
        return;
    }
    int n_K_valid = n_K_reordered - i_K_start;
    if (n_K_valid > n_K_chunk_per_derivative_dimension) {
        n_K_valid = n_K_chunk_per_derivative_dimension;
    }
    int n_K_valid_pad4 = (n_K_valid + 3) & ~3; // ((n_K_valid + 3) / 4) * 4
    int n_K_chunk = ((3 * n_K_valid_pad4 + 127) / 128) * 128;
    int k_per_split = ATOMIC ? ((((n_K_chunk + n_split_k - 1) / n_split_k) + 127) / 128) * 128 : n_K_chunk;
    int k_start = ATOMIC ? (blockIdx.z * k_per_split) : 0;
    int k_end = ATOMIC ? min(n_K_chunk, k_start + k_per_split) : n_K_chunk;
    if (k_start >= k_end) {
        return;
    }

    int i_tile_row, i_tile_col;
    unpack_upper_triangular_index(blockIdx.x, i_tile_row, i_tile_col);

    __shared__ __align__(16) double output_tile[32][32];
    int i_row_block_start = i_tile_row * 32;
    int i_col_block_start = i_tile_col * 32;
    bool active = ozaki2_gemm_tile_32x32_to_smem<S>(
        A_i8, A_i8, A_exp2_exponents, A_exp2_exponents, M, M, M_padded, M_padded,
        i_row_block_start, i_col_block_start, k_start, k_end, n_K_chunk, output_tile
    );
    if (!active) {
        return;
    }
    for (int idx = threadIdx.x; idx < 32 * 32; idx += blockDim.x) {
        int r = idx >> 5; // idx / 32
        int c = idx & 31; // idx % 32
        if (i_row_block_start + r < M && i_col_block_start + c < M) {
            double value = (SIGN > 0) ? output_tile[r][c] : -output_tile[r][c];
            add_fock_element<1, ATOMIC>(vmat, nao, ao_idx, i_row_block_start + r, i_col_block_start + c, value);
        }
    }
}

template<int S>
__host__ static int GDFTcontract_tau_to_fock_emulated_implementation(
    double* vmat, const double* ao, const double* weight_vxc_tau, const int* ao_idx,
    int nao, int M, int K, cudaStream_t stream, void* workspace, size_t workspace_nbytes
)
{
    int M_padded = ((M + 31) / 32) * 32;
    int n_tile = M_padded / 32;

    size_t partition_nbytes = (size_t)K * 24ULL + 128ULL;
    size_t min_nbytes = partition_nbytes + (size_t)S * M_padded * 128ULL + (size_t)M_padded * 4ULL + 256ULL;
    if (workspace_nbytes < min_nbytes) {
        fprintf(stderr,
                "Error in GDFTcontract_tau_to_fock_emulated: insufficient workspace "
                "(workspace_nbytes=%zu < min_required=%zu for nao=%d, M=%d, M_padded=%d, K=%d, S=%d)\n",
                workspace_nbytes, min_nbytes, nao, M, M_padded, K, S);
        return 1;
    }

    size_t exponents_nbytes = (size_t)M_padded * 4ULL + 256ULL;
    size_t i8_available_nbytes = workspace_nbytes - partition_nbytes - exponents_nbytes;
    size_t i8_nbytes_per_k = (size_t)S * M_padded;
    int K_sym_cap = GGA_MAX_K_CHUNK * 3;
    int K_sym = (int)(i8_available_nbytes / i8_nbytes_per_k);
    K_sym = (K_sym / 128) * 128;
    if (K_sym > K_sym_cap) {
        K_sym = K_sym_cap;
    }
    if (K_sym < 128) {
        K_sym = 128;
    }

    int8_t* workspace_byte_ptr = (int8_t*)workspace;
    int8_t* A_i8_symmetric = workspace_byte_ptr;
    workspace_byte_ptr += (((size_t)S * M_padded * K_sym + 15ULL) / 16ULL) * 16ULL;
    int* A_exp2_exponent_symmetric = (int*)workspace_byte_ptr;
    workspace_byte_ptr += (((size_t)M_padded * 4ULL + 15ULL) / 16ULL) * 16ULL;
    int* d_counts = (int*)workspace_byte_ptr;
    workspace_byte_ptr += 16ULL;
    int* vxctau_positive_original_i_grid = (int*)workspace_byte_ptr;
    workspace_byte_ptr += (((size_t)K * 4ULL + 15ULL) / 16ULL) * 16ULL;
    int* vxctau_negative_original_i_grid = (int*)workspace_byte_ptr;
    workspace_byte_ptr += (((size_t)K * 4ULL + 15ULL) / 16ULL) * 16ULL;
    double* vxctau_positive_sqrt_wv = (double*)workspace_byte_ptr;
    workspace_byte_ptr += (((size_t)K * 8ULL + 15ULL) / 16ULL) * 16ULL;
    double* vxctau_negative_sqrt_wv = (double*)workspace_byte_ptr;

    cudaMemsetAsync(d_counts, 0, 8, stream);
    int part_blocks = (K + 255) / 256;
    if (part_blocks > 16) {
        part_blocks = 16;
    }
    partition_positive_negative_tau_wv<<<part_blocks, 256, 0, stream>>>(
        weight_vxc_tau, K, vxctau_positive_original_i_grid, vxctau_positive_sqrt_wv, vxctau_negative_original_i_grid, vxctau_negative_sqrt_wv, d_counts);

    int n_K_chunk_per_derivative_dimension = (K_sym / 3) & ~3; // ((K_sym / 3) / 4) * 4
    if (n_K_chunk_per_derivative_dimension < 1) {
        n_K_chunk_per_derivative_dimension = 1;
    }
    int n_tile_uppertriangular = n_tile * (n_tile + 1) / 2;

    // Split-K heuristic: modern GPUs have ~76-170 SMs (~450-1000 blocks/wave at 6 blocks/SM), so split K when tile count is below ~120-160 / ~400
    int n_split_k = 1;
    if (n_tile_uppertriangular < 160) {
        n_split_k = 4;
    } else if (n_tile_uppertriangular < 400) {
        n_split_k = 2;
    }
    dim3 grid_tau(n_tile_uppertriangular, 1, n_split_k);
    constexpr dim3 gemm_thread_per_block(128, 1, 1);

    for (int i_K_start = 0; i_K_start < K; i_K_start += n_K_chunk_per_derivative_dimension) {
        ozaki2_quantize_tau_ao_symmetric<S><<<M_padded, 256, 0, stream>>>(
            ao, vxctau_positive_original_i_grid, vxctau_positive_sqrt_wv, d_counts, M, K, i_K_start, n_K_chunk_per_derivative_dimension, M_padded, A_i8_symmetric, A_exp2_exponent_symmetric);
        if (n_split_k > 1) {
            ozaki2_compute_syrk_and_form_fock<S, 1, 1><<<grid_tau, gemm_thread_per_block, 0, stream>>>(
                A_i8_symmetric, A_exp2_exponent_symmetric, d_counts, M, M_padded, i_K_start, n_K_chunk_per_derivative_dimension, n_split_k, vmat, nao, ao_idx);
        } else {
            ozaki2_compute_syrk_and_form_fock<S, 0, 1><<<grid_tau, gemm_thread_per_block, 0, stream>>>(
                A_i8_symmetric, A_exp2_exponent_symmetric, d_counts, M, M_padded, i_K_start, n_K_chunk_per_derivative_dimension, 1, vmat, nao, ao_idx);
        }

        ozaki2_quantize_tau_ao_symmetric<S><<<M_padded, 256, 0, stream>>>(
            ao, vxctau_negative_original_i_grid, vxctau_negative_sqrt_wv, d_counts + 1, M, K, i_K_start, n_K_chunk_per_derivative_dimension, M_padded, A_i8_symmetric, A_exp2_exponent_symmetric);
        if (n_split_k > 1) {
            ozaki2_compute_syrk_and_form_fock<S, 1, -1><<<grid_tau, gemm_thread_per_block, 0, stream>>>(
                A_i8_symmetric, A_exp2_exponent_symmetric, d_counts + 1, M, M_padded, i_K_start, n_K_chunk_per_derivative_dimension, n_split_k, vmat, nao, ao_idx);
        } else {
            ozaki2_compute_syrk_and_form_fock<S, 0, -1><<<grid_tau, gemm_thread_per_block, 0, stream>>>(
                A_i8_symmetric, A_exp2_exponent_symmetric, d_counts + 1, M, M_padded, i_K_start, n_K_chunk_per_derivative_dimension, 1, vmat, nao, ao_idx);
        }
    }

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA Error of GDFTcontract_tau_to_fock_emulated: %s\n", cudaGetErrorString(err));
        return 1;
    }
    return 0;
}

extern "C" {
__host__
size_t GDFTcontract_rho4_to_fock_emulated_workspace_max_nbytes(int nao, int max_ngrids_blk, int num_moduli)
{
    if (num_moduli < OZAKI2_MIN_MODULI || num_moduli > OZAKI2_MAX_MODULI) {
        fprintf(stderr, "Error in GDFTcontract_rho4_to_fock_emulated_workspace_max_nbytes: num_moduli=%d out of range [%d, %d]\n",
                num_moduli, OZAKI2_MIN_MODULI, OZAKI2_MAX_MODULI);
        return -1;
    }
    int M_padded = ((nao + 31) / 32) * 32;
    int K_chunk_cap = ((max_ngrids_blk + 127) / 128) * 128;
    if (K_chunk_cap > GGA_MAX_K_CHUNK) {
        K_chunk_cap = GGA_MAX_K_CHUNK;
    }
    return (size_t)2 * num_moduli * M_padded * K_chunk_cap + (size_t)M_padded * 8ULL + 256ULL;
}

__host__
size_t GDFTcontract_rho4_to_fock_emulated_workspace_min_nbytes(int nao, int num_moduli)
{
    if (num_moduli < OZAKI2_MIN_MODULI || num_moduli > OZAKI2_MAX_MODULI) {
        fprintf(stderr, "Error in GDFTcontract_rho4_to_fock_emulated_workspace_min_nbytes: num_moduli=%d out of range [%d, %d]\n",
                num_moduli, OZAKI2_MIN_MODULI, OZAKI2_MAX_MODULI);
        return -1;
    }
    int M_padded = ((nao + 31) / 32) * 32;
    return (size_t)2 * num_moduli * M_padded * 128ULL + (size_t)M_padded * 8ULL + 256ULL;
}

__host__
size_t GDFTcontract_tau_to_fock_emulated_workspace_max_nbytes(int nao, int max_ngrids_blk, int num_moduli)
{
    if (num_moduli < OZAKI2_MIN_MODULI || num_moduli > OZAKI2_MAX_MODULI) {
        fprintf(stderr, "Error in GDFTcontract_tau_to_fock_emulated_workspace_max_nbytes: num_moduli=%d out of range [%d, %d]\n",
                num_moduli, OZAKI2_MIN_MODULI, OZAKI2_MAX_MODULI);
        return -1;
    }
    int M_padded = ((nao + 31) / 32) * 32;
    int K_sym_cap = ((3 * max_ngrids_blk + 127) / 128) * 128;
    size_t partition_nbytes = (size_t)max_ngrids_blk * 24ULL + 128ULL;
    return (size_t)num_moduli * M_padded * K_sym_cap + (size_t)M_padded * 4ULL + partition_nbytes + 512ULL;
}

__host__
size_t GDFTcontract_tau_to_fock_emulated_workspace_min_nbytes(int nao, int max_ngrids_blk, int num_moduli)
{
    if (num_moduli < OZAKI2_MIN_MODULI || num_moduli > OZAKI2_MAX_MODULI) {
        fprintf(stderr, "Error in GDFTcontract_tau_to_fock_emulated_workspace_min_nbytes: num_moduli=%d out of range [%d, %d]\n",
                num_moduli, OZAKI2_MIN_MODULI, OZAKI2_MAX_MODULI);
        return -1;
    }
    int M_padded = ((nao + 31) / 32) * 32;
    size_t partition_nbytes = (size_t)max_ngrids_blk * 24ULL + 128ULL;
    return partition_nbytes + (size_t)num_moduli * M_padded * 128ULL + (size_t)M_padded * 4ULL + 256ULL + 1ULL;
}

// Emulated Ozaki-II Fock build for rho + nabla rho (weight_vxc[0..3]):
//   Math:
//     b[j, k] = sum_{d in 0..3} ao[d, j, k] * weight_vxc[d, k]
//     vmat[ao_idx[i], ao_idx[j]] += sum_{g=0..ngrids-1} ao[0, i, g] * b[j, k]
//   (Symmetrization vmat + vmat.T is not performed in the kernel)
//   Arguments:
//     nao    : full basis size (vmat is [nao, nao])
//     ngrids : full ngrids of the block_loop batch (row stride between weight_vxc[0..3])
//     M      : sparse nao (number of screened non-zero AOs in this sub-block, len(ao_idx))
//     K      : sliced ngrids for this sub-block (p1 - p0)
__host__
int GDFTcontract_rho4_to_fock_emulated(
    double* vmat, const double* ao, const double* weight_vxc, const int* ao_idx,
    int nao, int ngrids, int M, int K, int num_moduli,
    cudaStream_t stream, void* workspace, size_t workspace_nbytes
)
{
    if (M <= 0 || K <= 0) {
        return 0;
    }
    switch (num_moduli) {
        case 7:
            return GDFTcontract_rho4_to_fock_emulated_implementation<7>(vmat, ao, weight_vxc, ao_idx, nao, ngrids, M, K, stream, workspace, workspace_nbytes);
        case 8:
            // save compile time and binary size
            // return GDFTcontract_rho4_to_fock_emulated_implementation<8>(vmat, ao, weight_vxc, ao_idx, nao, ngrids, M, K, stream, workspace, workspace_nbytes);
        case 9:
            return GDFTcontract_rho4_to_fock_emulated_implementation<9>(vmat, ao, weight_vxc, ao_idx, nao, ngrids, M, K, stream, workspace, workspace_nbytes);
        case 10:
            // save compile time and binary size
            // return GDFTcontract_rho4_to_fock_emulated_implementation<10>(vmat, ao, weight_vxc, ao_idx, nao, ngrids, M, K, stream, workspace, workspace_nbytes);
        case 11:
            return GDFTcontract_rho4_to_fock_emulated_implementation<11>(vmat, ao, weight_vxc, ao_idx, nao, ngrids, M, K, stream, workspace, workspace_nbytes);
        case 12:
            // save compile time and binary size
            // return GDFTcontract_rho4_to_fock_emulated_implementation<12>(vmat, ao, weight_vxc, ao_idx, nao, ngrids, M, K, stream, workspace, workspace_nbytes);
        case 13:
            return GDFTcontract_rho4_to_fock_emulated_implementation<13>(vmat, ao, weight_vxc, ao_idx, nao, ngrids, M, K, stream, workspace, workspace_nbytes);
        case 14:
            // save compile time and binary size
            // return GDFTcontract_rho4_to_fock_emulated_implementation<14>(vmat, ao, weight_vxc, ao_idx, nao, ngrids, M, K, stream, workspace, workspace_nbytes);
        case 15:
            return GDFTcontract_rho4_to_fock_emulated_implementation<15>(vmat, ao, weight_vxc, ao_idx, nao, ngrids, M, K, stream, workspace, workspace_nbytes);
        default:
            fprintf(stderr, "Error in GDFTcontract_rho4_to_fock_emulated: num_moduli=%d out of range [%d, %d]\n",
                    num_moduli, OZAKI2_MIN_MODULI, OZAKI2_MAX_MODULI);
            return -1;
    }
}

// Emulated Ozaki-II symmetric Fock build for vxc tau contribution (wv[4]):
//   Math:
//     vmat[ao_idx[i], ao_idx[j]] += sum_{d in {x,y,z}} sum_{g=0..ngrids-1} (0.5 * weight_vxc_tau[g]) * ao[d, i, g] * ao[d, j, g]
//   Sign-partitioning factorization (partition_positive_negative_tau_wv):
//     Splits grid points by sign of weight_vxc_tau[g] into positive (>0) and negative (<0) sets,
//     forming A_pos = [sqrt(0.5*w) * ao_x, sqrt(0.5*w) * ao_y, sqrt(0.5*w) * ao_z] (and A_neg for w < 0),
//     so that:  vmat += A_pos * A_pos^T - A_neg * A_neg^T.
//   Arguments:
//     nao : full basis size (vmat is [nao, nao])
//     M   : sparse nao (number of screened non-zero AOs in this sub-block, len(ao_idx))
//     K   : sliced ngrids for this sub-block (p1 - p0)
__host__
int GDFTcontract_tau_to_fock_emulated(
    double* vmat, const double* ao, const double* weight_vxc_tau, const int* ao_idx,
    int nao, int M, int K, int num_moduli,
    cudaStream_t stream, void* workspace, size_t workspace_nbytes
)
{
    if (M <= 0 || K <= 0) {
        return 0;
    }
    switch (num_moduli) {
        case 7:
            return GDFTcontract_tau_to_fock_emulated_implementation<7>(vmat, ao, weight_vxc_tau, ao_idx, nao, M, K, stream, workspace, workspace_nbytes);
        case 8:
            // save compile time and binary size
            // return GDFTcontract_tau_to_fock_emulated_implementation<8>(vmat, ao, weight_vxc_tau, ao_idx, nao, M, K, stream, workspace, workspace_nbytes);
        case 9:
            return GDFTcontract_tau_to_fock_emulated_implementation<9>(vmat, ao, weight_vxc_tau, ao_idx, nao, M, K, stream, workspace, workspace_nbytes);
        case 10:
            // save compile time and binary size
            // return GDFTcontract_tau_to_fock_emulated_implementation<10>(vmat, ao, weight_vxc_tau, ao_idx, nao, M, K, stream, workspace, workspace_nbytes);
        case 11:
            return GDFTcontract_tau_to_fock_emulated_implementation<11>(vmat, ao, weight_vxc_tau, ao_idx, nao, M, K, stream, workspace, workspace_nbytes);
        case 12:
            // save compile time and binary size
            // return GDFTcontract_tau_to_fock_emulated_implementation<12>(vmat, ao, weight_vxc_tau, ao_idx, nao, M, K, stream, workspace, workspace_nbytes);
        case 13:
            return GDFTcontract_tau_to_fock_emulated_implementation<13>(vmat, ao, weight_vxc_tau, ao_idx, nao, M, K, stream, workspace, workspace_nbytes);
        case 14:
            // save compile time and binary size
            // return GDFTcontract_tau_to_fock_emulated_implementation<14>(vmat, ao, weight_vxc_tau, ao_idx, nao, M, K, stream, workspace, workspace_nbytes);
        case 15:
            return GDFTcontract_tau_to_fock_emulated_implementation<15>(vmat, ao, weight_vxc_tau, ao_idx, nao, M, K, stream, workspace, workspace_nbytes);
        default:
            fprintf(stderr, "Error in GDFTcontract_tau_to_fock_emulated: num_moduli=%d out of range [%d, %d]\n",
                    num_moduli, OZAKI2_MIN_MODULI, OZAKI2_MAX_MODULI);
            return -1;
    }
}

} // extern "C"
