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

#include <cfloat>
#include <stdint.h>
#include <stdio.h>
#include <math.h>

#include <cub/cub.cuh>
#include <cuda_runtime.h>

#include "ffloat.cuh"

/*
 * Algorithm Overview (VXC_vv10nlc_fock_eval_UWE_emulated)
 * =======================================================
 * Mixed-precision GPU evaluator for the VV10 non-local correlation intermediates (E, U, W).
 * The required workspace is ~45.7 bytes/grid.
 *
 * 5-Stage Pipeline (all on the caller's CUDA stream):
 *   1. Global Bounding Box & 3D Hilbert Spatial Sort
 *      (initialize_boundingbox, get_global_boundingbox, get_hilbert_keys, cub::DeviceRadixSort):
 *      Computes the global coordinate bounding box of active grid points
 *      (|rho_weight| >= VV10_EMULATION_ZERO_RHOWEIGHT_THRESHOLD),
 *      maps active points to 30-bit 3D Hilbert curve keys (inactive points get
 *      sentinel key 0x3FFFFFFFu), and radix-sorts indices so all n_active
 *      points are spatially localized in [0, n_active), i.e. points close in 3D space end up
 *      close in memory after sorting.
 *
 *   2. Sorted Data Array Packing & 2-Level Bounding Metadata (pack_sorted):
 *      Reuses the temporary sort buffer to store the sorted active points in
 *      contiguous FP32 arrays (sorted_x, sorted_y, sorted_z, sorted_omega, sorted_kappa, sorted_rho_weight) for coalesced GPU
 *      memory access. Simultaneously computes axis-aligned
 *      bounding boxes and magnitude bounds (W_sum = sum |rho_weight|,
 *      omega_min = min omega, kappa_min = min kappa) at two granularities:
 *        - 64-point leaf blocks: boundingbox_64points, magnitude_bound_64points
 *        - 32-point half-blocks: boundingbox_32points, magnitude_bound_32points
 *
 *   3. 2-Level Certified Mixed-Precision Gate:
 *      For any pair of boxes (I, J) with minimum squared box-to-box distance
 *      r_min^2, the exact VV10 energy upper bound is:
 *        g_I_min = omega_I_min * r_min^2 + kappa_I_min
 *        g_J_min = omega_J_min * r_min^2 + kappa_J_min
 *        E_ub(I, J) = 1.5 * W_I * W_J / (g_I_min * g_J_min * (g_I_min + g_J_min))
 *      (In code, the 1.5 prefactor is folded into VV10_EMULATION_NEAR_FAR_ENERGY_THRESHOLD = 4e-9 / 1.5.)
 *      - Level 1 (64x64 dispatch): routed to vv10_uppertriangular_eval_farfield if
 *        r_min^2 >= VV10_EMULATION_NEAR_FAR_R2_CUTOFF or E_ub64 < 4 * VV10_EMULATION_NEAR_FAR_ENERGY_THRESHOLD;
 *        otherwise handled by vv10_uppertriangular_eval_nearfield.
 *      - Level 2 (32x32 sub-box gate inside vv10_uppertriangular_eval_nearfield): each 32-thread
 *        warp tests its 32x32 sub-box against r_min^2 >= VV10_EMULATION_NEAR_FAR_R2_CUTOFF or
 *        E_ub32 < VV10_EMULATION_NEAR_FAR_ENERGY_THRESHOLD. Passing sub-boxes run in pure FP32; only
 *        the remaining high-weight, short-range 32x32 sub-boxes run in ffloat.
 *
 *   4. Split Specialized Upper-Triangular Evaluation
 *      (vv10_uppertriangular_eval_farfield, then vv10_uppertriangular_eval_nearfield):
 *      Both kernels exploit upper-triangular symmetry (i_box <= j_box), 2D strided
 *      j_box-splitting (n_column_parallel = 8 for < 2000 2-box pairs, 4 otherwise), and coalesced
 *      sorted-order accumulation (sorted_E in FP64; sorted_U, sorted_W in FP32).
 *      - vv10_uppertriangular_eval_farfield (pure FP32): 2-row-per-thread (128x64 tile per
 *        64-thread CTA) with a 3-shuffle register ring (__shfl_sync rotating
 *        ej, uj, wj across the 32-lane warp), #pragma unroll 4, and one
 *        reciprocal per pair (g_sum_1 = __fdividef(1.0f, gij * gji * g_sum)) reused
 *        algebraically for E, U, W.
 *      - vv10_uppertriangular_eval_nearfield (hybrid FP32 / fast double-single ffloat): handles
 *        diagonal blocks (i_box == j_box) and off-diagonal near blocks. Surviving
 *        32x32 sub-boxes evaluate E in fast certified double-single (ffloat:
 *        unnormalized intermediates ffloat_sub_unnormalized, ffloat_sqr_unnormalized including
 *        a.lo * a.lo, ffloat_add_unnormalized, ffloat_mul; __fdividef + 1 Newton step
 *        in ffloat_rcp for >= 44-bit significand; 32-step ffloat_add_unnormalized
 *        accumulation inside #pragma unroll 4 normalized once per sub-tile)
 *        and compute U, W in FP32 from the .hi components.
 *
 *   5. Final Un-Permute Merge (unsort_UWE):
 *      Scatters the sorted accumulators (sorted_E, sorted_U, sorted_W) back to the original grid
 *      ordering (E, U, W) in a single pass with the VV10 prefactor 1.5.
 */

#define VV10_EMULATION_NEAR_FAR_R2_CUTOFF 52.0f
#define VV10_EMULATION_NEAR_FAR_ENERGY_THRESHOLD (4.0e-9f / 1.5f)
#define VV10_EMULATION_ZERO_RHOWEIGHT_THRESHOLD 1.0e-14

// Purpose of the following two device helper functions:
// CUDA does NOT have a native atomicMin/atomicMax instruction for float, only for int/unsigned int.
// If simply reinterpret a float's bits as a signed int, positive floats sort in the right order, but
// negative floats sort in reverse order, because IEEE-754 is sign-magnitude, not two's complement.
__device__ __forceinline__ int float_to_ordered_int(float f)
{
    int i = __float_as_int(f);
    return (i >= 0) ? i : (i ^ 0x7FFFFFFF);
}
__device__ __forceinline__ float ordered_int_to_float(int i)
{
    return __int_as_float((i >= 0) ? i : (i ^ 0x7FFFFFFF));
}

__global__ static void initialize_boundingbox(
    int* __restrict__ active_count, int* __restrict__ global_boundingbox
)
{
    active_count[0] = 0;
    global_boundingbox[0] = 0x7F7FFFFF;
    global_boundingbox[1] = 0x7F7FFFFF;
    global_boundingbox[2] = 0x7F7FFFFF;
    global_boundingbox[3] = (int)0x80800000u;
    global_boundingbox[4] = (int)0x80800000u;
    global_boundingbox[5] = (int)0x80800000u;
}

__global__ static void get_global_boundingbox(
    const double* __restrict__ grid_coord, const double* __restrict__ rho_weight,
    int* __restrict__ global_boundingbox, const double zero_rho_weight_threshold, const int ngrids
)
{
    float minx = FLT_MAX, miny = FLT_MAX, minz = FLT_MAX;
    float maxx = -FLT_MAX, maxy = -FLT_MAX, maxz = -FLT_MAX;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < ngrids; i += gridDim.x * blockDim.x) {
        if (fabs(rho_weight[i]) >= zero_rho_weight_threshold) {
            float x = (float)grid_coord[i * 3 + 0], y = (float)grid_coord[i * 3 + 1], z = (float)grid_coord[i * 3 + 2];
            minx = fminf(minx, x); maxx = fmaxf(maxx, x);
            miny = fminf(miny, y); maxy = fmaxf(maxy, y);
            minz = fminf(minz, z); maxz = fmaxf(maxz, z);
        }
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        minx = fminf(minx, __shfl_xor_sync(0xFFFFFFFFu, minx, offset));
        miny = fminf(miny, __shfl_xor_sync(0xFFFFFFFFu, miny, offset));
        minz = fminf(minz, __shfl_xor_sync(0xFFFFFFFFu, minz, offset));
        maxx = fmaxf(maxx, __shfl_xor_sync(0xFFFFFFFFu, maxx, offset));
        maxy = fmaxf(maxy, __shfl_xor_sync(0xFFFFFFFFu, maxy, offset));
        maxz = fmaxf(maxz, __shfl_xor_sync(0xFFFFFFFFu, maxz, offset));
    }
    if ((threadIdx.x & 31) == 0 && minx <= maxx) {
        atomicMin(&global_boundingbox[0], float_to_ordered_int(minx));
        atomicMin(&global_boundingbox[1], float_to_ordered_int(miny));
        atomicMin(&global_boundingbox[2], float_to_ordered_int(minz));
        atomicMax(&global_boundingbox[3], float_to_ordered_int(maxx));
        atomicMax(&global_boundingbox[4], float_to_ordered_int(maxy));
        atomicMax(&global_boundingbox[5], float_to_ordered_int(maxz));
    }
}

__device__ __forceinline__ uint32_t encode_hilbert3d_10bit(float x, float y, float z)
{
    // Skilling, J. Programming the Hilbert curve. AIP Conference Proceedings. 2004; pp 381-387.
    // https://doi.org/10.1063/1.1751381
    uint32_t X[3] = {(uint32_t)x, (uint32_t)y, (uint32_t)z};
    const uint32_t M = 1u << 9;
    for (uint32_t Q = M; Q > 1; Q >>= 1) {
        uint32_t P = Q - 1;
        for (int i = 0; i < 3; i++) {
            if (X[i] & Q) {
                X[0] ^= P;
            } else {
                uint32_t t = (X[0] ^ X[i]) & P; X[0] ^= t; X[i] ^= t;
            }
        }
    }
    for (int i = 1; i < 3; i++) {
        X[i] ^= X[i - 1];
    }
    uint32_t t = 0;
    for (uint32_t Q = M; Q > 1; Q >>= 1) {
        if (X[2] & Q) {
            t ^= (Q - 1);
        }
    }
    for (int i = 0; i < 3; i++) {
        X[i] ^= t;
    }
    uint32_t h = 0;
    #pragma unroll
    for (int b = 9; b >= 0; b--) {
        h = (h << 3) | (((X[0] >> b) & 1u) << 2) | (((X[1] >> b) & 1u) << 1) | ((X[2] >> b) & 1u);
    }
    return h;
}

__global__ static void get_hilbert_keys(
    uint32_t* __restrict__ keys, int* __restrict__ ordered_index,
    const double* __restrict__ grid_coord, const double* __restrict__ rho_weight,
    int* __restrict__ active_count, const int* __restrict__ global_boundingbox,
    const double zero_rho_weight_threshold, const int ngrids
)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ngrids) {
        return;
    }
    ordered_index[i] = i;
    if (fabs(rho_weight[i]) < zero_rho_weight_threshold) {
        keys[i] = 0x3FFFFFFFu;
        return;
    }
    atomicAdd(active_count, 1);
    float xmin = ordered_int_to_float(global_boundingbox[0]), ymin = ordered_int_to_float(global_boundingbox[1]), zmin = ordered_int_to_float(global_boundingbox[2]);
    float xmax = ordered_int_to_float(global_boundingbox[3]), ymax = ordered_int_to_float(global_boundingbox[4]), zmax = ordered_int_to_float(global_boundingbox[5]);
    float scale = 1023.0f / fmaxf(fmaxf(xmax - xmin, ymax - ymin), fmaxf(zmax - zmin, 1e-3f));
    float x = fminf(fmaxf(((float)grid_coord[i * 3 + 0] - xmin) * scale, 0.0f), 1023.0f);
    float y = fminf(fmaxf(((float)grid_coord[i * 3 + 1] - ymin) * scale, 0.0f), 1023.0f);
    float z = fminf(fmaxf(((float)grid_coord[i * 3 + 2] - zmin) * scale, 0.0f), 1023.0f);
    uint32_t h = encode_hilbert3d_10bit(x, y, z);
    keys[i] = (h == 0x3FFFFFFFu) ? 0x3FFFFFFEu : h;
}

__global__ static void pack_sorted(
    float* __restrict__ sorted_x, float* __restrict__ sorted_y, float* __restrict__ sorted_z,
    float* __restrict__ sorted_omega, float* __restrict__ sorted_kappa, float* __restrict__ sorted_rho_weight,
    float* __restrict__ boundingbox_64points, float* __restrict__ boundingbox_32points,
    float* __restrict__ magnitude_bound_64points, float* __restrict__ magnitude_bound_32points,
    const int* __restrict__ sort_index,
    const double* __restrict__ grid_coord, const double* __restrict__ rho_weight,
    const double* __restrict__ omega, const double* __restrict__ kappa, const int n_active
)
{
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const int sid = bid * 64 + tid;
    __shared__ float shared_min_x[64];
    __shared__ float shared_max_x[64];
    __shared__ float shared_min_y[64];
    __shared__ float shared_max_y[64];
    __shared__ float shared_min_z[64];
    __shared__ float shared_max_z[64];
    __shared__ float shared_weight_sum[64];
    __shared__ float shared_omega_min[64];
    __shared__ float shared_kappa_min[64];
    if (sid < n_active) {
        int i_original = sort_index[sid];
        float x = (float)grid_coord[i_original * 3 + 0], y = (float)grid_coord[i_original * 3 + 1], z = (float)grid_coord[i_original * 3 + 2];
        float o = (float)omega[i_original], k = (float)kappa[i_original], w = (float)rho_weight[i_original];
        sorted_x[sid] = x; sorted_y[sid] = y; sorted_z[sid] = z;
        sorted_omega[sid] = o; sorted_kappa[sid] = k; sorted_rho_weight[sid] = w;

        shared_min_x[tid] = x; shared_max_x[tid] = x;
        shared_min_y[tid] = y; shared_max_y[tid] = y;
        shared_min_z[tid] = z; shared_max_z[tid] = z;
        shared_weight_sum[tid] = fabsf(w); shared_omega_min[tid] = o; shared_kappa_min[tid] = k;
    } else {
        shared_min_x[tid] = FLT_MAX; shared_max_x[tid] = -FLT_MAX;
        shared_min_y[tid] = FLT_MAX; shared_max_y[tid] = -FLT_MAX;
        shared_min_z[tid] = FLT_MAX; shared_max_z[tid] = -FLT_MAX;
        shared_weight_sum[tid] = 0.0f; shared_omega_min[tid] = FLT_MAX; shared_kappa_min[tid] = FLT_MAX;
    }
    __syncthreads();
    for (int offset = 16; offset > 0; offset >>= 1) {
        int local = tid & 31, base = tid & ~31;
        if (local < offset) {
            shared_min_x[base + local] = fminf(shared_min_x[base + local], shared_min_x[base + local + offset]);
            shared_max_x[base + local] = fmaxf(shared_max_x[base + local], shared_max_x[base + local + offset]);
            shared_min_y[base + local] = fminf(shared_min_y[base + local], shared_min_y[base + local + offset]);
            shared_max_y[base + local] = fmaxf(shared_max_y[base + local], shared_max_y[base + local + offset]);
            shared_min_z[base + local] = fminf(shared_min_z[base + local], shared_min_z[base + local + offset]);
            shared_max_z[base + local] = fmaxf(shared_max_z[base + local], shared_max_z[base + local + offset]);
            shared_weight_sum[base + local] += shared_weight_sum[base + local + offset];
            shared_omega_min[base + local] = fminf(shared_omega_min[base + local], shared_omega_min[base + local + offset]);
            shared_kappa_min[base + local] = fminf(shared_kappa_min[base + local], shared_kappa_min[base + local + offset]);
        }
        __syncthreads();
    }
    if ((tid & 31) == 0) {
        int h = (bid << 1) | (tid >> 5); // bid * 2 + (tid / 32) // the global 32-point half-block index
        boundingbox_32points[h * 6 + 0] = shared_min_x[tid]; boundingbox_32points[h * 6 + 1] = shared_max_x[tid];
        boundingbox_32points[h * 6 + 2] = shared_min_y[tid]; boundingbox_32points[h * 6 + 3] = shared_max_y[tid];
        boundingbox_32points[h * 6 + 4] = shared_min_z[tid]; boundingbox_32points[h * 6 + 5] = shared_max_z[tid];
        magnitude_bound_32points[h * 3 + 0] = shared_weight_sum[tid]; magnitude_bound_32points[h * 3 + 1] = shared_omega_min[tid]; magnitude_bound_32points[h * 3 + 2] = shared_kappa_min[tid];
    }
    if (tid == 0) {
        boundingbox_64points[bid * 6 + 0] = fminf(shared_min_x[0], shared_min_x[32]); boundingbox_64points[bid * 6 + 1] = fmaxf(shared_max_x[0], shared_max_x[32]);
        boundingbox_64points[bid * 6 + 2] = fminf(shared_min_y[0], shared_min_y[32]); boundingbox_64points[bid * 6 + 3] = fmaxf(shared_max_y[0], shared_max_y[32]);
        boundingbox_64points[bid * 6 + 4] = fminf(shared_min_z[0], shared_min_z[32]); boundingbox_64points[bid * 6 + 5] = fmaxf(shared_max_z[0], shared_max_z[32]);
        magnitude_bound_64points[bid * 3 + 0] = shared_weight_sum[0] + shared_weight_sum[32];
        magnitude_bound_64points[bid * 3 + 1] = fminf(shared_omega_min[0], shared_omega_min[32]);
        magnitude_bound_64points[bid * 3 + 2] = fminf(shared_kappa_min[0], shared_kappa_min[32]);
    }
}

__global__ static void unsort_UWE(
    double* __restrict__ U, double* __restrict__ W, double* __restrict__ E,
    const float* __restrict__ sorted_U, const float* __restrict__ sorted_W, const double* __restrict__ sorted_E,
    const int* __restrict__ sort_index, const int n_active
)
{
    int sid = blockIdx.x * blockDim.x + threadIdx.x;
    if (sid < n_active) {
        int i_original = sort_index[sid];
        U[i_original] += (double)sorted_U[sid] * 1.5;
        W[i_original] += (double)sorted_W[sid] * 1.5;
        E[i_original] -= sorted_E[sid] * 1.5;
    }
}

__global__ static void vv10_uppertriangular_eval_farfield(
    float* __restrict__ sorted_U, float* __restrict__ sorted_W, double* __restrict__ sorted_E,
    const float* __restrict__ sorted_x, const float* __restrict__ sorted_y, const float* __restrict__ sorted_z,
    const float* __restrict__ sorted_omega, const float* __restrict__ sorted_kappa, const float* __restrict__ sorted_rho_weight,
    const float* __restrict__ boundingbox_64points, const float* __restrict__ magnitude_bound_64points,
    const float near_far_r2_cut, const float near_far_energy_threshold, const int n_active, const int n_blocks
)
{
    const int i_box0 = 2 * blockIdx.x;
    const int i_box1 = i_box0 + 1;
    const int i_2box_in_block = blockIdx.y;
    const int n_2box_per_block = gridDim.y;
    const int tid = threadIdx.x;
    const int i_warp = tid >> 5; // 0 or 1
    const int tid_in_warp = tid & 31;
    const int sid_box0 = i_box0 * 64 + tid;
    const int sid_box1 = i_box1 * 64 + tid;
    const bool active_box0 = (sid_box0 < n_active);
    const bool active_box1 = (sid_box1 < n_active);

    __shared__ float shared_x[64];
    __shared__ float shared_y[64];
    __shared__ float shared_z[64];
    __shared__ float shared_omega[64];
    __shared__ float shared_kappa[64];
    __shared__ float shared_rho_weight[64];
    __shared__ float shared_ej[2][64];
    __shared__ float shared_uj[2][64];
    __shared__ float shared_wj[2][64];

    float x_box0 = 0.0f, y_box0 = 0.0f, z_box0 = 0.0f, omega_box0 = 1.0f, kappa_box0 = 1.0f, rho_weight_box0 = 0.0f;
    float x_box1 = 0.0f, y_box1 = 0.0f, z_box1 = 0.0f, omega_box1 = 1.0f, kappa_box1 = 1.0f, rho_weight_box1 = 0.0f;
    if (active_box0) {
        x_box0 = sorted_x[sid_box0]; y_box0 = sorted_y[sid_box0]; z_box0 = sorted_z[sid_box0];
        omega_box0 = sorted_omega[sid_box0]; kappa_box0 = sorted_kappa[sid_box0]; rho_weight_box0 = sorted_rho_weight[sid_box0];
    }
    if (active_box1) {
        x_box1 = sorted_x[sid_box1]; y_box1 = sorted_y[sid_box1]; z_box1 = sorted_z[sid_box1];
        omega_box1 = sorted_omega[sid_box1]; kappa_box1 = sorted_kappa[sid_box1]; rho_weight_box1 = sorted_rho_weight[sid_box1];
    }

    const float minx_box0 = boundingbox_64points[i_box0 * 6 + 0];
    const float maxx_box0 = boundingbox_64points[i_box0 * 6 + 1];
    const float miny_box0 = boundingbox_64points[i_box0 * 6 + 2];
    const float maxy_box0 = boundingbox_64points[i_box0 * 6 + 3];
    const float minz_box0 = boundingbox_64points[i_box0 * 6 + 4];
    const float maxz_box0 = boundingbox_64points[i_box0 * 6 + 5];
    const float minx_box1 = (i_box1 < n_blocks) ? boundingbox_64points[i_box1 * 6 + 0] : minx_box0;
    const float maxx_box1 = (i_box1 < n_blocks) ? boundingbox_64points[i_box1 * 6 + 1] : maxx_box0;
    const float miny_box1 = (i_box1 < n_blocks) ? boundingbox_64points[i_box1 * 6 + 2] : miny_box0;
    const float maxy_box1 = (i_box1 < n_blocks) ? boundingbox_64points[i_box1 * 6 + 3] : maxy_box0;
    const float minz_box1 = (i_box1 < n_blocks) ? boundingbox_64points[i_box1 * 6 + 4] : minz_box0;
    const float maxz_box1 = (i_box1 < n_blocks) ? boundingbox_64points[i_box1 * 6 + 5] : maxz_box0;

    double e_box0 = 0.0, u_box0 = 0.0, w_box0 = 0.0;
    double e_box1 = 0.0, u_box1 = 0.0, w_box1 = 0.0;
    const int next_tid_in_warp = (tid_in_warp + 1) & 31; // For warp-shuffle ring

    for (int j_box = i_box0 + i_2box_in_block + 2; j_box < n_blocks; j_box += n_2box_per_block) {
        const float minx_j_box = boundingbox_64points[j_box * 6 + 0], maxx_j_box = boundingbox_64points[j_box * 6 + 1];
        const float miny_j_box = boundingbox_64points[j_box * 6 + 2], maxy_j_box = boundingbox_64points[j_box * 6 + 3];
        const float minz_j_box = boundingbox_64points[j_box * 6 + 4], maxz_j_box = boundingbox_64points[j_box * 6 + 5];
        float boundingbox_distance_0j_x = fmaxf(0.0f, fmaxf(minx_box0 - maxx_j_box, minx_j_box - maxx_box0));
        float boundingbox_distance_0j_y = fmaxf(0.0f, fmaxf(miny_box0 - maxy_j_box, miny_j_box - maxy_box0));
        float boundingbox_distance_0j_z = fmaxf(0.0f, fmaxf(minz_box0 - maxz_j_box, minz_j_box - maxz_box0));
        float boundingbox_distance_0j_r2 = boundingbox_distance_0j_x * boundingbox_distance_0j_x + boundingbox_distance_0j_y * boundingbox_distance_0j_y + boundingbox_distance_0j_z * boundingbox_distance_0j_z;
        bool if_farfield_0j = (boundingbox_distance_0j_r2 >= near_far_r2_cut);
        if (!if_farfield_0j) {
            float min_gij_0j = fmaf(magnitude_bound_64points[i_box0 * 3 + 1], boundingbox_distance_0j_r2, magnitude_bound_64points[i_box0 * 3 + 2]);
            float min_gji_0j = fmaf(magnitude_bound_64points[j_box * 3 + 1], boundingbox_distance_0j_r2, magnitude_bound_64points[j_box * 3 + 2]);
            if_farfield_0j = (magnitude_bound_64points[i_box0 * 3 + 0] * magnitude_bound_64points[j_box * 3 + 0] / (min_gij_0j * min_gji_0j * (min_gij_0j + min_gji_0j)) < near_far_energy_threshold);
        }
        if (!if_farfield_0j) {
            continue;
        }
        if (i_box1 < n_blocks) {
            float boundingbox_distance_1j_x = fmaxf(0.0f, fmaxf(minx_box1 - maxx_j_box, minx_j_box - maxx_box1));
            float boundingbox_distance_1j_y = fmaxf(0.0f, fmaxf(miny_box1 - maxy_j_box, miny_j_box - maxy_box1));
            float boundingbox_distance_1j_z = fmaxf(0.0f, fmaxf(minz_box1 - maxz_j_box, minz_j_box - maxz_box1));
            float boundingbox_distance_1j_r2 = boundingbox_distance_1j_x * boundingbox_distance_1j_x + boundingbox_distance_1j_y * boundingbox_distance_1j_y + boundingbox_distance_1j_z * boundingbox_distance_1j_z;
            bool if_farfield_1j = (boundingbox_distance_1j_r2 >= near_far_r2_cut);
            if (!if_farfield_1j) {
                float min_gij_1j = fmaf(magnitude_bound_64points[i_box1 * 3 + 1], boundingbox_distance_1j_r2, magnitude_bound_64points[i_box1 * 3 + 2]);
                float min_gji_1j = fmaf(magnitude_bound_64points[j_box * 3 + 1], boundingbox_distance_1j_r2, magnitude_bound_64points[j_box * 3 + 2]);
                if_farfield_1j = (magnitude_bound_64points[i_box1 * 3 + 0] * magnitude_bound_64points[j_box * 3 + 0] / (min_gij_1j * min_gji_1j * (min_gij_1j + min_gji_1j)) < near_far_energy_threshold);
            }
            if (!if_farfield_1j) {
                continue;
            }
        }

        const int j_point = j_box * 64 + tid;
        const bool active_j = (j_point < n_active);
        if (active_j) {
            shared_x[tid] = sorted_x[j_point]; shared_y[tid] = sorted_y[j_point]; shared_z[tid] = sorted_z[j_point];
            shared_omega[tid] = sorted_omega[j_point]; shared_kappa[tid] = sorted_kappa[j_point]; shared_rho_weight[tid] = sorted_rho_weight[j_point];
        } else {
            shared_x[tid] = 0.0f; shared_y[tid] = 0.0f; shared_z[tid] = 0.0f;
            shared_omega[tid] = 1.0f; shared_kappa[tid] = 1.0f; shared_rho_weight[tid] = 0.0f;
        }
        __syncthreads();

        float e_box0_sum_over_jbox = 0.0f, u_box0_sum_over_jbox = 0.0f, w_box0_sum_over_jbox = 0.0f;
        float e_box1_sum_over_jbox = 0.0f, u_box1_sum_over_jbox = 0.0f, w_box1_sum_over_jbox = 0.0f;
        #pragma unroll
        for (int i_half_block = 0; i_half_block < 2; i_half_block++) {
            float ej = 0.0f, uj = 0.0f, wj = 0.0f;
            #pragma unroll 4
            for (int i_ring_step = 0; i_ring_step < 32; i_ring_step++) {
                const int j_point_rotated = i_half_block * 32 + ((tid_in_warp + i_ring_step) & 31);
                const float xj = shared_x[j_point_rotated], yj = shared_y[j_point_rotated], zj = shared_z[j_point_rotated];
                const float omega_j = shared_omega[j_point_rotated], kappa_j = shared_kappa[j_point_rotated], rho_weight_j = shared_rho_weight[j_point_rotated];
                {
                    float dx = x_box0 - xj, dy = y_box0 - yj, dz = z_box0 - zj;
                    float r2 = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
                    float gij = fmaf(omega_box0, r2, kappa_box0);
                    float gji = fmaf(omega_j, r2, kappa_j);
                    float g_sum = gij + gji;
                    float g_sum_1 = __fdividef(1.0f, gij * gji * g_sum);
                    float e_ij = rho_weight_j * g_sum_1;
                    e_box0_sum_over_jbox += e_ij;
                    float u_ij = e_ij * (gij + g_sum) * gji * g_sum_1;
                    u_box0_sum_over_jbox += u_ij;
                    w_box0_sum_over_jbox = fmaf(u_ij, r2, w_box0_sum_over_jbox);
                    float e_ji = rho_weight_box0 * g_sum_1;
                    ej += e_ji;
                    float u_ji = e_ji * (gji + g_sum) * gij * g_sum_1;
                    uj += u_ji;
                    wj = fmaf(u_ji, r2, wj);
                }
                {
                    float dx = x_box1 - xj, dy = y_box1 - yj, dz = z_box1 - zj;
                    float r2 = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
                    float gij = fmaf(omega_box1, r2, kappa_box1);
                    float gji = fmaf(omega_j, r2, kappa_j);
                    float g_sum = gij + gji;
                    float g_sum_1 = __fdividef(1.0f, gij * gji * g_sum);
                    float e_ij = rho_weight_j * g_sum_1;
                    e_box1_sum_over_jbox += e_ij;
                    float u_ij = e_ij * (gij + g_sum) * gji * g_sum_1;
                    u_box1_sum_over_jbox += u_ij;
                    w_box1_sum_over_jbox = fmaf(u_ij, r2, w_box1_sum_over_jbox);
                    float e_ji = rho_weight_box1 * g_sum_1;
                    ej += e_ji;
                    float u_ji = e_ji * (gji + g_sum) * gij * g_sum_1;
                    uj += u_ji;
                    wj = fmaf(u_ji, r2, wj);
                }
                ej = __shfl_sync(0xFFFFFFFFu, ej, next_tid_in_warp, 32);
                uj = __shfl_sync(0xFFFFFFFFu, uj, next_tid_in_warp, 32);
                wj = __shfl_sync(0xFFFFFFFFu, wj, next_tid_in_warp, 32);
            }
            shared_ej[i_warp][i_half_block * 32 + tid_in_warp] = ej;
            shared_uj[i_warp][i_half_block * 32 + tid_in_warp] = uj;
            shared_wj[i_warp][i_half_block * 32 + tid_in_warp] = wj;
        }
        __syncthreads();
        if (active_box0) {
            e_box0 += (double)e_box0_sum_over_jbox; u_box0 += (double)u_box0_sum_over_jbox; w_box0 += (double)w_box0_sum_over_jbox;
        }
        if (active_box1) {
            e_box1 += (double)e_box1_sum_over_jbox; u_box1 += (double)u_box1_sum_over_jbox; w_box1 += (double)w_box1_sum_over_jbox;
        }
        if (active_j) {
            atomicAdd(&sorted_E[j_point], (double)shared_ej[0][tid] + (double)shared_ej[1][tid]);
            atomicAdd(&sorted_U[j_point], shared_uj[0][tid] + shared_uj[1][tid]);
            atomicAdd(&sorted_W[j_point], shared_wj[0][tid] + shared_wj[1][tid]);
        }
        __syncthreads();
    }

    if (active_box0) {
        atomicAdd(&sorted_E[sid_box0], e_box0); atomicAdd(&sorted_U[sid_box0], (float)u_box0); atomicAdd(&sorted_W[sid_box0], (float)w_box0);
    }
    if (active_box1) {
        atomicAdd(&sorted_E[sid_box1], e_box1); atomicAdd(&sorted_U[sid_box1], (float)u_box1); atomicAdd(&sorted_W[sid_box1], (float)w_box1);
    }
}

__global__ static void vv10_uppertriangular_eval_nearfield(
    float* __restrict__ sorted_U, float* __restrict__ sorted_W, double* __restrict__ sorted_E,
    const float* __restrict__ boundingbox_64points, const float* __restrict__ boundingbox_32points, const float* __restrict__ magnitude_bound_64points, const float* __restrict__ magnitude_bound_32points, const int* __restrict__ sort_index,
    const double* __restrict__ grid_coord, const double* __restrict__ rho_weight,
    const double* __restrict__ omega, const double* __restrict__ kappa,
    const float near_far_r2_cut, const float near_far_energy_threshold, const int n_active, const int n_blocks
)
{
    const int i_box0 = 2 * blockIdx.x;
    const int i_box1 = i_box0 + 1;
    const int i_2box_in_block = blockIdx.y;
    const int n_2box_per_block = gridDim.y;
    const int tid = threadIdx.x;
    const int i_warp = tid >> 5; // 0 or 1
    const int tid_in_warp = tid & 31;
    const int sid_box0 = i_box0 * 64 + tid;
    const int sid_box1 = i_box1 * 64 + tid;
    const bool active_box0 = (sid_box0 < n_active);
    const bool active_box1 = (sid_box1 < n_active);

    const int i_unsorted_box0 = active_box0 ? sort_index[sid_box0] : 0; // Unsorted index required to read the fp64 input (which is not packed into sorted order)
    const int i_unsorted_box1 = active_box1 ? sort_index[sid_box1] : 0; // Unsorted index required to read the fp64 input (which is not packed into sorted order)
    const int next_tid_in_warp = (tid_in_warp + 1) & 31; // For warp-shuffle ring

    __shared__ ffloat shared_x[64];
    __shared__ ffloat shared_y[64];
    __shared__ ffloat shared_z[64];
    __shared__ ffloat shared_omega[64];
    __shared__ ffloat shared_kappa[64];
    __shared__ ffloat shared_rho_weight[64];
    __shared__ ffloat shared_ej[2][64];
    __shared__ float shared_uj[2][64];
    __shared__ float shared_wj[2][64];

    const float minx_box0 = boundingbox_64points[i_box0 * 6 + 0];
    const float maxx_box0 = boundingbox_64points[i_box0 * 6 + 1];
    const float miny_box0 = boundingbox_64points[i_box0 * 6 + 2];
    const float maxy_box0 = boundingbox_64points[i_box0 * 6 + 3];
    const float minz_box0 = boundingbox_64points[i_box0 * 6 + 4];
    const float maxz_box0 = boundingbox_64points[i_box0 * 6 + 5];
    const float minx_box1 = (i_box1 < n_blocks) ? boundingbox_64points[i_box1 * 6 + 0] : minx_box0;
    const float maxx_box1 = (i_box1 < n_blocks) ? boundingbox_64points[i_box1 * 6 + 1] : maxx_box0;
    const float miny_box1 = (i_box1 < n_blocks) ? boundingbox_64points[i_box1 * 6 + 2] : miny_box0;
    const float maxy_box1 = (i_box1 < n_blocks) ? boundingbox_64points[i_box1 * 6 + 3] : maxy_box0;
    const float minz_box1 = (i_box1 < n_blocks) ? boundingbox_64points[i_box1 * 6 + 4] : minz_box0;
    const float maxz_box1 = (i_box1 < n_blocks) ? boundingbox_64points[i_box1 * 6 + 5] : maxz_box0;

    double e_box0 = 0.0, u_box0 = 0.0, w_box0 = 0.0;
    double e_box1 = 0.0, u_box1 = 0.0, w_box1 = 0.0;

    // box0-box0 diagonal block
    if (i_2box_in_block == 0) {
        ffloat x_box0 = active_box0 ? double_to_ffloat(grid_coord[i_unsorted_box0 * 3 + 0]) : FFLOAT_ZERO;
        ffloat y_box0 = active_box0 ? double_to_ffloat(grid_coord[i_unsorted_box0 * 3 + 1]) : FFLOAT_ZERO;
        ffloat z_box0 = active_box0 ? double_to_ffloat(grid_coord[i_unsorted_box0 * 3 + 2]) : FFLOAT_ZERO;
        ffloat omega_box0 = active_box0 ? double_to_ffloat(omega[i_unsorted_box0]) : FFLOAT_ONE;
        ffloat kappa_box0 = active_box0 ? double_to_ffloat(kappa[i_unsorted_box0]) : FFLOAT_ONE;
        ffloat rho_weight_box0 = active_box0 ? double_to_ffloat(rho_weight[i_unsorted_box0]) : FFLOAT_ZERO;
        shared_x[tid] = x_box0; shared_y[tid] = y_box0; shared_z[tid] = z_box0;
        shared_omega[tid] = omega_box0; shared_kappa[tid] = kappa_box0; shared_rho_weight[tid] = rho_weight_box0;
        __syncthreads();
        if (active_box0) {
            int j_end = min(64, n_active - i_box0 * 64);
            ffloat e_diagonal_sum_over_jbox = FFLOAT_ZERO;
            float u_diagonal_sum_over_jbox = 0.0f, w_diagonal_sum_over_jbox = 0.0f;
            for (int j = 0; j < j_end; j++) {
                ffloat dx = ffloat_sub_unnormalized(x_box0, shared_x[j]), dy = ffloat_sub_unnormalized(y_box0, shared_y[j]), dz = ffloat_sub_unnormalized(z_box0, shared_z[j]);
                ffloat r2 = ffloat_add_unnormalized(ffloat_add_unnormalized(ffloat_sqr_unnormalized(dx), ffloat_sqr_unnormalized(dy)), ffloat_sqr_unnormalized(dz));
                ffloat gij = ffloat_add_unnormalized(ffloat_mul(omega_box0, r2), kappa_box0);
                ffloat gji = ffloat_add_unnormalized(ffloat_mul(shared_omega[j], r2), shared_kappa[j]);
                ffloat g_sum = ffloat_add_unnormalized(gij, gji);
                ffloat g_sum_1 = ffloat_rcp(ffloat_mul(ffloat_mul(gij, gji), g_sum));
                ffloat e_ij = ffloat_mul(shared_rho_weight[j], g_sum_1);
                e_diagonal_sum_over_jbox = ffloat_add_unnormalized(e_diagonal_sum_over_jbox, e_ij);
                float u_ij = e_ij.hi * (gij.hi + g_sum.hi) * gji.hi * g_sum_1.hi;
                u_diagonal_sum_over_jbox += u_ij;
                w_diagonal_sum_over_jbox = fmaf(u_ij, r2.hi, w_diagonal_sum_over_jbox);
            }
            e_box0 += ffloat_to_double(e_diagonal_sum_over_jbox);
            u_box0 += (double)u_diagonal_sum_over_jbox;
            w_box0 += (double)w_diagonal_sum_over_jbox;
        }
        __syncthreads();
    }

    // box1-box1 diagonal block and box0-box1 off-diagonal block
    if (i_2box_in_block == 1 && i_box1 < n_blocks) {
        ffloat x_box1 = active_box1 ? double_to_ffloat(grid_coord[i_unsorted_box1 * 3 + 0]) : FFLOAT_ZERO;
        ffloat y_box1 = active_box1 ? double_to_ffloat(grid_coord[i_unsorted_box1 * 3 + 1]) : FFLOAT_ZERO;
        ffloat z_box1 = active_box1 ? double_to_ffloat(grid_coord[i_unsorted_box1 * 3 + 2]) : FFLOAT_ZERO;
        ffloat omega_box1 = active_box1 ? double_to_ffloat(omega[i_unsorted_box1]) : FFLOAT_ONE;
        ffloat kappa_box1 = active_box1 ? double_to_ffloat(kappa[i_unsorted_box1]) : FFLOAT_ONE;
        ffloat rho_weight_box1 = active_box1 ? double_to_ffloat(rho_weight[i_unsorted_box1]) : FFLOAT_ZERO;
        shared_x[tid] = x_box1; shared_y[tid] = y_box1; shared_z[tid] = z_box1;
        shared_omega[tid] = omega_box1; shared_kappa[tid] = kappa_box1; shared_rho_weight[tid] = rho_weight_box1;
        shared_ej[0][tid] = FFLOAT_ZERO; shared_ej[1][tid] = FFLOAT_ZERO;
        shared_uj[0][tid] = 0.0f; shared_uj[1][tid] = 0.0f; shared_wj[0][tid] = 0.0f; shared_wj[1][tid] = 0.0f;
        __syncthreads();
        if (active_box1) {
            int j_end = min(64, n_active - i_box1 * 64);
            ffloat e_diagonal_sum_over_jbox = FFLOAT_ZERO;
            float u_diagonal_sum_over_jbox = 0.0f, w_diagonal_sum_over_jbox = 0.0f;
            for (int j = 0; j < j_end; j++) {
                ffloat dx = ffloat_sub_unnormalized(x_box1, shared_x[j]), dy = ffloat_sub_unnormalized(y_box1, shared_y[j]), dz = ffloat_sub_unnormalized(z_box1, shared_z[j]);
                ffloat r2 = ffloat_add_unnormalized(ffloat_add_unnormalized(ffloat_sqr_unnormalized(dx), ffloat_sqr_unnormalized(dy)), ffloat_sqr_unnormalized(dz));
                ffloat gij = ffloat_add(ffloat_mul(omega_box1, r2), kappa_box1);
                ffloat gji = ffloat_add_unnormalized(ffloat_mul(shared_omega[j], r2), shared_kappa[j]);
                ffloat g_sum = ffloat_add_unnormalized(gij, gji);
                ffloat g_sum_1 = ffloat_rcp(ffloat_mul(ffloat_mul(gij, gji), g_sum));
                ffloat e_ij = ffloat_mul(shared_rho_weight[j], g_sum_1);
                e_diagonal_sum_over_jbox = ffloat_add_unnormalized(e_diagonal_sum_over_jbox, e_ij);
                float u_ij = e_ij.hi * (gij.hi + g_sum.hi) * gji.hi * g_sum_1.hi;
                u_diagonal_sum_over_jbox += u_ij;
                w_diagonal_sum_over_jbox = fmaf(u_ij, r2.hi, w_diagonal_sum_over_jbox);
            }
            e_box1 += ffloat_to_double(e_diagonal_sum_over_jbox);
            u_box1 += (double)u_diagonal_sum_over_jbox;
            w_box1 += (double)w_diagonal_sum_over_jbox;
        }
        {
            ffloat x_box0 = active_box0 ? double_to_ffloat(grid_coord[i_unsorted_box0 * 3 + 0]) : FFLOAT_ZERO;
            ffloat y_box0 = active_box0 ? double_to_ffloat(grid_coord[i_unsorted_box0 * 3 + 1]) : FFLOAT_ZERO;
            ffloat z_box0 = active_box0 ? double_to_ffloat(grid_coord[i_unsorted_box0 * 3 + 2]) : FFLOAT_ZERO;
            ffloat omega_box0 = active_box0 ? double_to_ffloat(omega[i_unsorted_box0]) : FFLOAT_ONE;
            ffloat kappa_box0 = active_box0 ? double_to_ffloat(kappa[i_unsorted_box0]) : FFLOAT_ONE;
            ffloat rho_weight_box0 = active_box0 ? double_to_ffloat(rho_weight[i_unsorted_box0]) : FFLOAT_ZERO;
            ffloat e_t = FFLOAT_ZERO; float u_t = 0.0f, w_t = 0.0f;
            for (int i_half_block = 0; i_half_block < 2; i_half_block++) {
                ffloat ej = FFLOAT_ZERO; float uj = 0.0f, wj = 0.0f;
                for (int i_ring_step = 0; i_ring_step < 32; i_ring_step++) {
                    int j_point_rotated = i_half_block * 32 + ((tid_in_warp + i_ring_step) & 31);
                    ffloat dx = ffloat_sub_unnormalized(x_box0, shared_x[j_point_rotated]), dy = ffloat_sub_unnormalized(y_box0, shared_y[j_point_rotated]), dz = ffloat_sub_unnormalized(z_box0, shared_z[j_point_rotated]);
                    ffloat r2 = ffloat_add_unnormalized(ffloat_add_unnormalized(ffloat_sqr_unnormalized(dx), ffloat_sqr_unnormalized(dy)), ffloat_sqr_unnormalized(dz));
                    ffloat gij = ffloat_add(ffloat_mul(omega_box0, r2), kappa_box0);
                    ffloat gji = ffloat_add_unnormalized(ffloat_mul(shared_omega[j_point_rotated], r2), shared_kappa[j_point_rotated]);
                    ffloat g_sum = ffloat_add_unnormalized(gij, gji);
                    ffloat g_sum_1 = ffloat_rcp(ffloat_mul(ffloat_mul(gij, gji), g_sum));
                    ffloat e_ij = ffloat_mul(shared_rho_weight[j_point_rotated], g_sum_1);
                    e_t = ffloat_add_unnormalized(e_t, e_ij);
                    float u_ij = e_ij.hi * (gij.hi + g_sum.hi) * gji.hi * g_sum_1.hi;
                    u_t += u_ij;
                    w_t = fmaf(u_ij, r2.hi, w_t);
                    ffloat e_ji = ffloat_mul(rho_weight_box0, g_sum_1);
                    ej = ffloat_add_unnormalized(ej, e_ji);
                    float u_ji = e_ji.hi * (gji.hi + g_sum.hi) * gij.hi * g_sum_1.hi;
                    uj += u_ji;
                    wj = fmaf(u_ji, r2.hi, wj);

                    ej.hi = __shfl_sync(0xFFFFFFFFu, ej.hi, next_tid_in_warp, 32);
                    ej.lo = __shfl_sync(0xFFFFFFFFu, ej.lo, next_tid_in_warp, 32);
                    uj = __shfl_sync(0xFFFFFFFFu, uj, next_tid_in_warp, 32);
                    wj = __shfl_sync(0xFFFFFFFFu, wj, next_tid_in_warp, 32);
                }
                shared_ej[i_warp][i_half_block * 32 + tid_in_warp] = ej;
                shared_uj[i_warp][i_half_block * 32 + tid_in_warp] = uj;
                shared_wj[i_warp][i_half_block * 32 + tid_in_warp] = wj;
            }
            __syncthreads();
            if (active_box0) {
                e_box0 += ffloat_to_double(e_t); u_box0 += (double)u_t; w_box0 += (double)w_t;
            }
            if (active_box1) {
                e_box1 += ffloat_to_double(shared_ej[0][tid]) + ffloat_to_double(shared_ej[1][tid]);
                u_box1 += (double)shared_uj[0][tid] + (double)shared_uj[1][tid];
                w_box1 += (double)shared_wj[0][tid] + (double)shared_wj[1][tid];
            }
        }
        __syncthreads();
    }

    // Other off-diagonal near-field blocks
    for (int j_box = i_box0 + i_2box_in_block + 2; j_box < n_blocks; j_box += n_2box_per_block) {
        const float minx_j_box = boundingbox_64points[j_box * 6 + 0], maxx_j_box = boundingbox_64points[j_box * 6 + 1];
        const float miny_j_box = boundingbox_64points[j_box * 6 + 2], maxy_j_box = boundingbox_64points[j_box * 6 + 3];
        const float minz_j_box = boundingbox_64points[j_box * 6 + 4], maxz_j_box = boundingbox_64points[j_box * 6 + 5];
        float boundingbox_distance_0j_x = fmaxf(0.0f, fmaxf(minx_box0 - maxx_j_box, minx_j_box - maxx_box0));
        float boundingbox_distance_0j_y = fmaxf(0.0f, fmaxf(miny_box0 - maxy_j_box, miny_j_box - maxy_box0));
        float boundingbox_distance_0j_z = fmaxf(0.0f, fmaxf(minz_box0 - maxz_j_box, minz_j_box - maxz_box0));
        float boundingbox_distance_0j_r2 = boundingbox_distance_0j_x * boundingbox_distance_0j_x + boundingbox_distance_0j_y * boundingbox_distance_0j_y + boundingbox_distance_0j_z * boundingbox_distance_0j_z;
        bool if_farfield_0j = (boundingbox_distance_0j_r2 >= near_far_r2_cut);
        if (!if_farfield_0j) {
            float min_gij_0j = fmaf(magnitude_bound_64points[i_box0 * 3 + 1], boundingbox_distance_0j_r2, magnitude_bound_64points[i_box0 * 3 + 2]);
            float min_gji_0j = fmaf(magnitude_bound_64points[j_box * 3 + 1], boundingbox_distance_0j_r2, magnitude_bound_64points[j_box * 3 + 2]);
            if_farfield_0j = (magnitude_bound_64points[i_box0 * 3 + 0] * magnitude_bound_64points[j_box * 3 + 0] / (min_gij_0j * min_gji_0j * (min_gij_0j + min_gji_0j)) < 4.0f * near_far_energy_threshold);
        }
        bool if_farfield_1j = (i_box1 >= n_blocks);
        if (!if_farfield_1j) {
            float boundingbox_distance_1j_x = fmaxf(0.0f, fmaxf(minx_box1 - maxx_j_box, minx_j_box - maxx_box1));
            float boundingbox_distance_1j_y = fmaxf(0.0f, fmaxf(miny_box1 - maxy_j_box, miny_j_box - maxy_box1));
            float boundingbox_distance_1j_z = fmaxf(0.0f, fmaxf(minz_box1 - maxz_j_box, minz_j_box - maxz_box1));
            float boundingbox_distance_1j_r2 = boundingbox_distance_1j_x * boundingbox_distance_1j_x + boundingbox_distance_1j_y * boundingbox_distance_1j_y + boundingbox_distance_1j_z * boundingbox_distance_1j_z;
            if_farfield_1j = (boundingbox_distance_1j_r2 >= near_far_r2_cut);
            if (!if_farfield_1j) {
                float min_gij_1j = fmaf(magnitude_bound_64points[i_box1 * 3 + 1], boundingbox_distance_1j_r2, magnitude_bound_64points[i_box1 * 3 + 2]);
                float min_gji_1j = fmaf(magnitude_bound_64points[j_box * 3 + 1], boundingbox_distance_1j_r2, magnitude_bound_64points[j_box * 3 + 2]);
                if_farfield_1j = (magnitude_bound_64points[i_box1 * 3 + 0] * magnitude_bound_64points[j_box * 3 + 0] / (min_gij_1j * min_gji_1j * (min_gij_1j + min_gji_1j)) < 4.0f * near_far_energy_threshold);
            }
        }
        if (if_farfield_0j && if_farfield_1j) {
            continue;
        }

        const int j_point = j_box * 64 + tid;
        const bool active_j = (j_point < n_active);
        shared_ej[0][tid] = FFLOAT_ZERO; shared_ej[1][tid] = FFLOAT_ZERO;
        shared_uj[0][tid] = 0.0f; shared_uj[1][tid] = 0.0f; shared_wj[0][tid] = 0.0f; shared_wj[1][tid] = 0.0f;
        if (active_j) {
            int oj = sort_index[j_point];
            shared_x[tid] = double_to_ffloat(grid_coord[oj * 3 + 0]);
            shared_y[tid] = double_to_ffloat(grid_coord[oj * 3 + 1]);
            shared_z[tid] = double_to_ffloat(grid_coord[oj * 3 + 2]);
            shared_omega[tid] = double_to_ffloat(omega[oj]);
            shared_kappa[tid] = double_to_ffloat(kappa[oj]);
            shared_rho_weight[tid] = double_to_ffloat(rho_weight[oj]);
        } else {
            shared_x[tid] = FFLOAT_ZERO; shared_y[tid] = FFLOAT_ZERO; shared_z[tid] = FFLOAT_ZERO;
            shared_omega[tid] = FFLOAT_ONE; shared_kappa[tid] = FFLOAT_ONE; shared_rho_weight[tid] = FFLOAT_ZERO;
        }
        __syncthreads();

        for (int b_box = 0; b_box < 2; b_box++) {
            bool active_boxb = (b_box == 0) ? active_box0 : active_box1;
            int i_unsorted_boxb = (b_box == 0) ? i_unsorted_box0 : i_unsorted_box1;
            int i_boxb = (b_box == 0) ? i_box0 : i_box1;
            if (i_boxb >= n_blocks) {
                break;
            }
            ffloat x_boxb = active_boxb ? double_to_ffloat(grid_coord[i_unsorted_boxb * 3 + 0]) : FFLOAT_ZERO;
            ffloat y_boxb = active_boxb ? double_to_ffloat(grid_coord[i_unsorted_boxb * 3 + 1]) : FFLOAT_ZERO;
            ffloat z_boxb = active_boxb ? double_to_ffloat(grid_coord[i_unsorted_boxb * 3 + 2]) : FFLOAT_ZERO;
            ffloat omega_boxb = active_boxb ? double_to_ffloat(omega[i_unsorted_boxb]) : FFLOAT_ONE;
            ffloat kappa_boxb = active_boxb ? double_to_ffloat(kappa[i_unsorted_boxb]) : FFLOAT_ONE;
            ffloat rho_weight_boxb = active_boxb ? double_to_ffloat(rho_weight[i_unsorted_boxb]) : FFLOAT_ZERO;
            ffloat e_boxb = FFLOAT_ZERO; float u_boxb = 0.0f, w_boxb = 0.0f;

            int i_32boxb = (i_boxb << 1) | i_warp; // i_boxb * 2 + i_warp
            float minx_b_32box = boundingbox_32points[i_32boxb * 6 + 0], maxx_b_32box = boundingbox_32points[i_32boxb * 6 + 1];
            float miny_b_32box = boundingbox_32points[i_32boxb * 6 + 2], maxy_b_32box = boundingbox_32points[i_32boxb * 6 + 3];
            float minz_b_32box = boundingbox_32points[i_32boxb * 6 + 4], maxz_b_32box = boundingbox_32points[i_32boxb * 6 + 5];

            for (int i_half_block = 0; i_half_block < 2; i_half_block++) {
                int j_32boxb = (j_box << 1) | i_half_block; // j_box * 2 + i_half_block
                float boundingbox32_distance_x = fmaxf(0.0f, fmaxf(minx_b_32box - boundingbox_32points[j_32boxb * 6 + 1], boundingbox_32points[j_32boxb * 6 + 0] - maxx_b_32box));
                float boundingbox32_distance_y = fmaxf(0.0f, fmaxf(miny_b_32box - boundingbox_32points[j_32boxb * 6 + 3], boundingbox_32points[j_32boxb * 6 + 2] - maxy_b_32box));
                float boundingbox32_distance_z = fmaxf(0.0f, fmaxf(minz_b_32box - boundingbox_32points[j_32boxb * 6 + 5], boundingbox_32points[j_32boxb * 6 + 4] - maxz_b_32box));
                float boundingbox32_distance_r2 = boundingbox32_distance_x * boundingbox32_distance_x + boundingbox32_distance_y * boundingbox32_distance_y + boundingbox32_distance_z * boundingbox32_distance_z;
                float min_gij = fmaf(magnitude_bound_32points[i_32boxb * 3 + 1], boundingbox32_distance_r2, magnitude_bound_32points[i_32boxb * 3 + 2]);
                float min_gji = fmaf(magnitude_bound_32points[j_32boxb * 3 + 1], boundingbox32_distance_r2, magnitude_bound_32points[j_32boxb * 3 + 2]);
                float e_ub = magnitude_bound_32points[i_32boxb * 3 + 0] * magnitude_bound_32points[j_32boxb * 3 + 0] / (min_gij * min_gji * (min_gij + min_gji));
                if (boundingbox32_distance_r2 >= near_far_r2_cut || e_ub < near_far_energy_threshold) {
                    float ej = 0.0f, uj = 0.0f, wj = 0.0f, e_i_fp32 = 0.0f;
                    #pragma unroll 4
                    for (int i_ring_step = 0; i_ring_step < 32; i_ring_step++) {
                        int j_point_rotated = i_half_block * 32 + ((tid_in_warp + i_ring_step) & 31);
                        float dx = x_boxb.hi - shared_x[j_point_rotated].hi, dy = y_boxb.hi - shared_y[j_point_rotated].hi, dz = z_boxb.hi - shared_z[j_point_rotated].hi;
                        float r2 = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
                        float gij = fmaf(omega_boxb.hi, r2, kappa_boxb.hi);
                        float gji = fmaf(shared_omega[j_point_rotated].hi, r2, shared_kappa[j_point_rotated].hi);
                        float g_sum = gij + gji;
                        float g_sum_1 = __fdividef(1.0f, gij * gji * g_sum);
                        float e_ij = shared_rho_weight[j_point_rotated].hi * g_sum_1;
                        e_i_fp32 += e_ij;
                        float u_ij = e_ij * (gij + g_sum) * gji * g_sum_1;
                        u_boxb += u_ij;
                        w_boxb = fmaf(u_ij, r2, w_boxb);
                        float e_ji = rho_weight_boxb.hi * g_sum_1;
                        ej += e_ji;
                        float u_ji = e_ji * (gji + g_sum) * gij * g_sum_1;
                        uj += u_ji;
                        wj = fmaf(u_ji, r2, wj);

                        ej = __shfl_sync(0xFFFFFFFFu, ej, next_tid_in_warp, 32);
                        uj = __shfl_sync(0xFFFFFFFFu, uj, next_tid_in_warp, 32);
                        wj = __shfl_sync(0xFFFFFFFFu, wj, next_tid_in_warp, 32);
                    }
                    e_boxb = ffloat_add(e_boxb, ffloat{e_i_fp32, 0.0f});
                    shared_ej[i_warp][i_half_block * 32 + tid_in_warp] = ffloat_add(shared_ej[i_warp][i_half_block * 32 + tid_in_warp], ffloat{ej, 0.0f});
                    shared_uj[i_warp][i_half_block * 32 + tid_in_warp] += uj; shared_wj[i_warp][i_half_block * 32 + tid_in_warp] += wj;
                } else {
                    ffloat ej = FFLOAT_ZERO; float uj = 0.0f, wj = 0.0f;
                    #pragma unroll 4
                    for (int i_ring_step = 0; i_ring_step < 32; i_ring_step++) {
                        int j_point_rotated = i_half_block * 32 + ((tid_in_warp + i_ring_step) & 31);
                        ffloat dx = ffloat_sub_unnormalized(x_boxb, shared_x[j_point_rotated]), dy = ffloat_sub_unnormalized(y_boxb, shared_y[j_point_rotated]), dz = ffloat_sub_unnormalized(z_boxb, shared_z[j_point_rotated]);
                        ffloat r2 = ffloat_add_unnormalized(ffloat_add_unnormalized(ffloat_sqr_unnormalized(dx), ffloat_sqr_unnormalized(dy)), ffloat_sqr_unnormalized(dz));
                        ffloat gij = ffloat_add_unnormalized(ffloat_mul(omega_boxb, r2), kappa_boxb);
                        ffloat gji = ffloat_add_unnormalized(ffloat_mul(shared_omega[j_point_rotated], r2), shared_kappa[j_point_rotated]);
                        ffloat g_sum = ffloat_add_unnormalized(gij, gji);
                        ffloat g_sum_1 = ffloat_rcp(ffloat_mul(ffloat_mul(gij, gji), g_sum));
                        ffloat e_ij = ffloat_mul(shared_rho_weight[j_point_rotated], g_sum_1);
                        e_boxb = ffloat_add_unnormalized(e_boxb, e_ij);
                        float u_ij = e_ij.hi * (gij.hi + g_sum.hi) * gji.hi * g_sum_1.hi;
                        u_boxb += u_ij;
                        w_boxb = fmaf(u_ij, r2.hi, w_boxb);
                        ffloat e_ji = ffloat_mul(rho_weight_boxb, g_sum_1);
                        ej = ffloat_add_unnormalized(ej, e_ji);
                        float u_ji = e_ji.hi * (gji.hi + g_sum.hi) * gij.hi * g_sum_1.hi;
                        uj += u_ji;
                        wj = fmaf(u_ji, r2.hi, wj);

                        ej.hi = __shfl_sync(0xFFFFFFFFu, ej.hi, next_tid_in_warp, 32);
                        ej.lo = __shfl_sync(0xFFFFFFFFu, ej.lo, next_tid_in_warp, 32);
                        uj = __shfl_sync(0xFFFFFFFFu, uj, next_tid_in_warp, 32);
                        wj = __shfl_sync(0xFFFFFFFFu, wj, next_tid_in_warp, 32);
                    }
                    shared_ej[i_warp][i_half_block * 32 + tid_in_warp] = ffloat_add(shared_ej[i_warp][i_half_block * 32 + tid_in_warp], ej);
                    shared_uj[i_warp][i_half_block * 32 + tid_in_warp] += uj; shared_wj[i_warp][i_half_block * 32 + tid_in_warp] += wj;
                }
            }
            if (active_boxb) {
                if (b_box == 0) {
                    e_box0 += ffloat_to_double(e_boxb); u_box0 += (double)u_boxb; w_box0 += (double)w_boxb;
                }
                else {
                    e_box1 += ffloat_to_double(e_boxb); u_box1 += (double)u_boxb; w_box1 += (double)w_boxb;
                }
            }
        }
        __syncthreads();
        if (active_j) {
            double ej = ffloat_to_double(shared_ej[0][tid]) + ffloat_to_double(shared_ej[1][tid]);
            atomicAdd(&sorted_E[j_point], ej);
            atomicAdd(&sorted_U[j_point], shared_uj[0][tid] + shared_uj[1][tid]);
            atomicAdd(&sorted_W[j_point], shared_wj[0][tid] + shared_wj[1][tid]);
        }
        __syncthreads();
    }

    if (active_box0) {
        atomicAdd(&sorted_E[sid_box0], e_box0); atomicAdd(&sorted_U[sid_box0], (float)u_box0); atomicAdd(&sorted_W[sid_box0], (float)w_box0);
    }
    if (active_box1) {
        atomicAdd(&sorted_E[sid_box1], e_box1); atomicAdd(&sorted_U[sid_box1], (float)u_box1); atomicAdd(&sorted_W[sid_box1], (float)w_box1);
    }
}

static inline size_t align256(size_t x)
{
    return (x + 255) & ~((size_t)255);
}

extern "C" {
__host__
size_t VXC_vv10nlc_fock_eval_UWE_emulated_workspace_nbytes(int ngrids)
{
    if (ngrids <= 0) {
        return 256;
    }
    size_t cub_sortpairs_nbytes = 0;
    cub::DeviceRadixSort::SortPairs(
        nullptr, cub_sortpairs_nbytes, (uint32_t*)nullptr, (uint32_t*)nullptr, (int*)nullptr, (int*)nullptr, ngrids, 0, 30, 0
    );
    const int n_blocks = (ngrids + 63) / 64;
    size_t offset_of_sort_idx = 0;
    size_t offset_of_boundingbox_64points = align256(offset_of_sort_idx + (size_t)ngrids * sizeof(int));
    size_t offset_of_boundingbox_32points = align256(offset_of_boundingbox_64points + (size_t)n_blocks * 6 * sizeof(float));
    size_t offset_of_magnitude_bound_32points = align256(offset_of_boundingbox_32points + (size_t)n_blocks * 12 * sizeof(float));
    size_t offset_of_magnitude_bound_64points = align256(offset_of_magnitude_bound_32points + (size_t)n_blocks * 6 * sizeof(float));
    size_t offset_of_control_block = align256(offset_of_magnitude_bound_64points + (size_t)n_blocks * 3 * sizeof(float));
    size_t offset_of_shared_scratch = align256(offset_of_control_block + 32 * sizeof(int));
    size_t size_of_sort_index = align256((size_t)ngrids * sizeof(uint32_t)) * 2 + align256((size_t)ngrids * sizeof(int)) + align256(cub_sortpairs_nbytes);
    size_t size_of_evaluation = align256((size_t)ngrids * 10 * sizeof(float));
    return offset_of_shared_scratch + (size_of_sort_index > size_of_evaluation ? size_of_sort_index : size_of_evaluation);
}

__host__
int VXC_vv10nlc_fock_eval_UWE_emulated(
    double* U, double* W, double* E,
    const double* grid_coord, const double* rho_weight,
    const double* omega, const double* kappa,
    int ngrids, cudaStream_t stream,
    void* workspace, size_t workspace_nbytes
)
{
    if (ngrids <= 0) {
        return 0;
    }
    size_t required_workspace_nbytes = VXC_vv10nlc_fock_eval_UWE_emulated_workspace_nbytes(ngrids);
    if (workspace_nbytes < required_workspace_nbytes) {
        return -2;
    }

    size_t cub_sortpairs_nbytes = 0;
    cub::DeviceRadixSort::SortPairs(
        nullptr, cub_sortpairs_nbytes, (uint32_t*)nullptr, (uint32_t*)nullptr, (int*)nullptr, (int*)nullptr, ngrids, 0, 30, stream
    );
    const int n_blocks = (ngrids + 63) / 64;
    size_t offset_of_sort_idx = 0;
    size_t offset_of_boundingbox_64points = align256(offset_of_sort_idx + (size_t)ngrids * sizeof(int));
    size_t offset_of_boundingbox_32points = align256(offset_of_boundingbox_64points + (size_t)n_blocks * 6 * sizeof(float));
    size_t offset_of_magnitude_bound_32points = align256(offset_of_boundingbox_32points + (size_t)n_blocks * 12 * sizeof(float));
    size_t offset_of_magnitude_bound_64points = align256(offset_of_magnitude_bound_32points + (size_t)n_blocks * 6 * sizeof(float));
    size_t offset_of_control_block = align256(offset_of_magnitude_bound_64points + (size_t)n_blocks * 3 * sizeof(float));
    size_t offset_of_shared_scratch = align256(offset_of_control_block + 32 * sizeof(int));

    int* sort_index = (int*)((char*)workspace + offset_of_sort_idx);
    float* boundingbox_64points = (float*)((char*)workspace + offset_of_boundingbox_64points);
    float* boundingbox_32points = (float*)((char*)workspace + offset_of_boundingbox_32points);
    float* magnitude_bound_32points = (float*)((char*)workspace + offset_of_magnitude_bound_32points);
    float* magnitude_bound_64points = (float*)((char*)workspace + offset_of_magnitude_bound_64points);
    int* active_count = (int*)((char*)workspace + offset_of_control_block);
    int* global_boundingbox = active_count + 1;
    char* shared_scratch = (char*)workspace + offset_of_shared_scratch;

    uint32_t* sort_key_input = (uint32_t*)shared_scratch;
    uint32_t* sort_key_output = (uint32_t*)(shared_scratch + align256((size_t)ngrids * sizeof(uint32_t))); // Required by cub::DeviceRadixSort::SortPairs API, not actually needed
    int* ordered_index = (int*)((char*)sort_key_output + align256((size_t)ngrids * sizeof(uint32_t))); // Array of 0, 1, ..., ngrids - 1, input for sort_index
    void* cub_sortpairs_workspace = (void*)((char*)ordered_index + align256((size_t)ngrids * sizeof(int)));

    constexpr double zero_rho_weight_threshold = VV10_EMULATION_ZERO_RHOWEIGHT_THRESHOLD;

    initialize_boundingbox<<<1, 1, 0, stream>>>(active_count, global_boundingbox);
    get_global_boundingbox<<<min((ngrids + 255) / 256, 256), 256, 0, stream>>>(grid_coord, rho_weight, global_boundingbox, zero_rho_weight_threshold, ngrids);
    get_hilbert_keys<<<(ngrids + 255) / 256, 256, 0, stream>>>(sort_key_input, ordered_index, grid_coord, rho_weight, active_count, global_boundingbox, zero_rho_weight_threshold, ngrids);
    int h_active_count = ngrids;
    cudaMemcpyAsync(&h_active_count, active_count, sizeof(int), cudaMemcpyDeviceToHost, stream);
    cub::DeviceRadixSort::SortPairs(cub_sortpairs_workspace, cub_sortpairs_nbytes, sort_key_input, sort_key_output, ordered_index, sort_index, ngrids, 0, 30, stream);
    cudaStreamSynchronize(stream);

    cudaMemsetAsync(U, 0, (size_t)ngrids * sizeof(double), stream);
    cudaMemsetAsync(W, 0, (size_t)ngrids * sizeof(double), stream);
    cudaMemsetAsync(E, 0, (size_t)ngrids * sizeof(double), stream);
    if (h_active_count <= 0) {
        return 0;
    }

    const int n_active = min(h_active_count, ngrids);
    const int n_active_blocks = (n_active + 63) / 64;

    float* sorted_x = (float*)shared_scratch;
    float* sorted_y = sorted_x + ngrids;
    float* sorted_z = sorted_y + ngrids;
    float* sorted_omega = sorted_z + ngrids;
    float* sorted_kappa = sorted_omega + ngrids;
    float* sorted_rho_weight = sorted_kappa + ngrids;
    float* sorted_U = sorted_rho_weight + ngrids;
    float* sorted_W = sorted_U + ngrids;
    double* sorted_E = (double*)(sorted_W + ngrids);

    cudaMemsetAsync(sorted_U, 0, (size_t)ngrids * 4 * sizeof(float), stream);

    constexpr float near_far_r2_cut = VV10_EMULATION_NEAR_FAR_R2_CUTOFF;
    constexpr float near_far_energy_threshold = VV10_EMULATION_NEAR_FAR_ENERGY_THRESHOLD;

    pack_sorted<<<n_active_blocks, 64, 0, stream>>>(
        sorted_x, sorted_y, sorted_z, sorted_omega, sorted_kappa, sorted_rho_weight, boundingbox_64points, boundingbox_32points, magnitude_bound_64points, magnitude_bound_32points, sort_index,
        grid_coord, rho_weight, omega, kappa, n_active
    );

    const int n_thread_per_two_row_block = (n_active_blocks + 1) / 2;
    const int n_column_parallel = (n_thread_per_two_row_block < 2000) ? 8 : 4;
    dim3 grid2d(n_thread_per_two_row_block, n_column_parallel);
    vv10_uppertriangular_eval_farfield<<<grid2d, 64, 0, stream>>>(
        sorted_U, sorted_W, sorted_E, sorted_x, sorted_y, sorted_z, sorted_omega, sorted_kappa, sorted_rho_weight, boundingbox_64points, magnitude_bound_64points,
        near_far_r2_cut, 4.0f * near_far_energy_threshold, n_active, n_active_blocks
    );
    vv10_uppertriangular_eval_nearfield<<<grid2d, 64, 0, stream>>>(
        sorted_U, sorted_W, sorted_E, boundingbox_64points, boundingbox_32points, magnitude_bound_64points, magnitude_bound_32points, sort_index,
        grid_coord, rho_weight, omega, kappa, near_far_r2_cut, near_far_energy_threshold, n_active, n_active_blocks
    );
    unsort_UWE<<<(n_active + 255) / 256, 256, 0, stream>>>(
        U, W, E, sorted_U, sorted_W, sorted_E, sort_index, n_active
    );

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA Error in VXC_vv10nlc_fock_eval_UWE_emulated: %s\n", cudaGetErrorString(err));
        return 1;
    }
    return 0;
}
}
