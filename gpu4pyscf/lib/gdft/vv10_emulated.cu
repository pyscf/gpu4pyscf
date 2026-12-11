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

#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <math.h>
#include <stdio.h>
#include <stdint.h>

#include "ffloat.cuh"

// ============================================================================
// Unified 3D-Hilbert 2-Level KIFMM-ID VV10 Kernel
// ============================================================================
//
// OVERVIEW
// --------
// Accelerates the VV10 kernel on FP32-heavy GPUs (e.g. RTX 4090/5090) using
// ffloat emulation of FP64 and FP32/ffloat mixed precision. All temporary
// buffers are provided by the caller in a single pre-allocated workspace
// (<= 80 * N bytes; zero cudaMalloc/cudaFree on the C/CUDA side).
//
// KIFMM stands for Kernel-Independent Fast Multipole Method
// (Ying, Biros, & Zorin, 2004).
// Unlike classical analytical FMM, which requires hand-derived spherical
// harmonic multipole expansions tailored to 1/r, KIFMM works for any smooth
// kernel (such as VV10) by replacing each far-field block with a small set
// of equivalent source points ("skeletons") whose weights ("skeleton charges")
// are solved numerically using only direct kernel evaluations against
// proxy targets.
//
// ALGORITHM PIPELINE (7 STAGES)
// -----------------------------
// 1. 3D Hilbert Spatial Sort & Zero-Overhead Compaction
//    (compute_hilbert30_sort_keys_kernel + cub::DeviceRadixSort::SortPairs):
//    - Maps each grid point's 3D coordinate onto a 30-bit 3D Hilbert curve
//      (Skilling 2004, 10 bits/axis) so that points close in 3D space end up
//      close in memory after sorting.
//    - Points with |rho_j * w_j| < rho_weight_cutoff receive key 0x3FFFFFFF so
//      radix sort automatically compacts active points to [0, n_active) with
//      zero extra memory or compaction kernels.
//
// 2. Pack Sorted Structure-of-Arrays (SoA) & Leaf Bounding Boxes
//    (pack_sorted_grids_and_leaf_bboxes_kernel):
//    - Repacks active points in Hilbert order into FP32 SoA arrays
//      (x, y, z, omega, kappa, rho_weight) and computes tight 3D bounding boxes
//      for every 64-point leaf block (Level 1, B0 = 64).
//
// 3. Level-1 Leaf Skeletonization (P2M, B0 = 64 -> M0 skeletons)
//    (build_level1_leaf_skeletons_kernel):
//    Goal: Replace the 64-term far-field sum over a leaf block with an M0-term
//    sum over M0 representative points ("skeletons") carrying solved effective
//    weights q_tilde ("skeleton charges", analogous to FMM equivalent charges).
//    - 4D Farthest-Point Sampling (FPS) [FP32]:
//      Unlike 1/r Coulomb FMM, the VV10 kernel Phi_ij ~ 1/(g_i * g_j * (g_i + g_j))
//      with g_j = omega_j * r_ij^2 + kappa_j depends strongly on omega_j, which
//      spans many orders of magnitude between core and valence regions. Each point
//      is embedded in 4D as (x_j, y_j, z_j, 0.75 * log2(omega_j)), and greedy FPS
//      iteratively picks the point maximizing its minimum 4D Euclidean distance to
//      already-selected skeletons, spanning both 3D space and omega.
//    - Interpolative Decomposition (ID) via Proxy Targets [FP32]:
//      FPS chooses which M0 points to keep; ID solves for their skeleton charges
//      q_tilde so they reproduce the full 64-point far-field potential. Using
//      P = 128 far-field proxy targets sampled directly from the molecule's grid,
//      we evaluate the skeleton-to-proxy kernel matrix A (128 x M0) and the exact
//      64-point proxy potential b (128) in FP32, and solve the regularized
//      least-squares problem min ||A * q_tilde - b||_2^2 + eps * ||q_tilde||_2^2.
//    - Normal Equations & Cholesky Factorization:
//      * Gram matrix G = A^T A + eps * I (M0 x M0, lower triangle) and RHS A^T b:
//        accumulated in ffloat (double-single) for tiers 0/1, and in FP64 with
//        eps = 1e-13 for tier 2.
//      * Cholesky factorization G = L * L^T and forward/backward triangular solves
//        (L * y = A^T b, L^T * q_tilde = y): performed in FP64 in shared memory.
//      * Output skeleton (x, y, z, omega, kappa, q_tilde): stored in FP32.
//
// 4. Level-2 Parent Skeletonization (True M2M, B1 = 256 -> M1 skeletons)
//    (build_level2_parent_skeletons_kernel):
//    - Groups 4 consecutive Level-1 leaves (4 * M0 child skeletons) into one
//      256-point parent block, merges their bounding boxes, and compresses the
//      child skeletons into M1 parent skeletons using the same 4D FPS +
//      proxy-sphere Cholesky ID.
//
// 5. Near-Field Pair Worklist Construction
//    (build_near_field_pair_worklist_kernel):
//    - Scans leaf-box pairs (bi <= bj) and appends touching/overlapping pairs
//      (bbox_min_r2 < 1e-6) to a flat int2 worklist for load-balanced evaluation.
//
// 6. Far-Field & Mid-Field Hierarchical Evaluation
//    (vv10_kifmm_far_field_kernel):
//    - Each 64-thread block evaluates one target leaf T against all source blocks S
//      using a 2-level multipole admissibility check (min_r2 >= R_min^2 and
//      min_r2 >= theta^2 * diam^2), where:
//        * min_r2 : minimum squared Euclidean distance between the 3D axis-aligned
//                   bounding boxes bbox(T) and bbox(S) (0 if touching/overlapping;
//                   strict lower bound on r_ij^2 for all i in T, j in S).
//        * diam^2 : squared diagonal of the source bounding box bbox(S),
//                   (xmax-xmin)^2 + (ymax-ymin)^2 + (zmax-zmin)^2.
//      The relative check (min_r2 >= theta^2 * diam^2) ensures low-rank smoothness,
//      while the absolute floor (min_r2 >= R_min^2) prevents compressing tiny,
//      physically close core-grid boxes where VV10 has sharp short-range curvature.
//    - And the leaf T and source block S relationship is classified as:
//      * Well-separated L2 parent  -> evaluate M1 parent skeletons (FP32)
//      * Well-separated L1 leaf    -> evaluate M0 leaf skeletons (FP32)
//      * Non-admissible, non-touching leaf -> direct 64x64 fallback:
//          - Tier 2 within min_r2 < 25.0 (5.0 Bohr): variational mixed precision
//            with ffloat (double-single) for E_i and FP32 for U_i/W_i using
//            2-way Montgomery batched reciprocal.
//          - Otherwise: pure FP32 with 2-way Montgomery batched reciprocal.
//        (2-way Montgomery batched reciprocal computes inv01 = 1/(d0*d1),
//         inv0 = inv01*d1, inv1 = inv01*d0, replacing 2 slow SFU reciprocals
//         with 1 reciprocal + 3 fast multiplies.)
//    - For Tier 0 (M0 = M1 = 4), 16 consecutive blocks (64 skeletons) are
//      batched per __syncthreads() to amortize barrier overhead.
//
// 7. Touching Near-Field Evaluation
//    (vv10_kifmm_near_field_worklist_kernel):
//    - Evaluates touching 64x64 leaf pairs from the flat worklist in symmetric
//      (bi <= bj) fashion: pure FP32 for Tiers 0/1, and full ffloat for Tier 2
//      to avoid near-field FP32 cancellation.
//
// ACCURACY TIERS (accuracy_level)
// -------------------------------
//   0 : Ultra-coarse early-SCF tier
//       M0=4,  M1=4,  theta2=1.5/1.5, R=2.0/2.0, |rw|>=1e-7, 16x-batched FP32
//   1 : Coarse transition-SCF tier
//       M0=12, M1=16, theta2=4.0/4.0, R=4.0/4.0, |rw|>=1e-10, pure-FP32 near
//   2 : Fine converged-SCF tier
//       M0=32, M1=40, theta2=32/36,   R=8.5/8.0, |rw|>=1e-14,
//       FP64 Gram + ffloat < 5 Bohr + full ffloat near
// ============================================================================

__device__ __forceinline__ void decompose_lower_triangular_index(int idx, int& row, int& col)
{
    int rr = (int)(sqrtf((float)(8 * idx + 1)) - 1.0f) >> 1;
    while ((rr + 1) * (rr + 2) <= 2 * idx) rr++;
    while (rr * (rr + 1) > 2 * idx) rr--;
    row = rr;
    col = idx - ((rr * (rr + 1)) >> 1);
}

__device__ __forceinline__ uint32_t encode_hilbert3d_10bit(float x, float y, float z)
{
    // Skilling, J. Programming the Hilbert curve. AIP Conference Proceedings. 2004; pp 381-387.
    uint32_t X[3] = {(uint32_t)x, (uint32_t)y, (uint32_t)z};
    const uint32_t M = 1u << 9;
    for (uint32_t Q = M; Q > 1; Q >>= 1) {
        uint32_t P = Q - 1;
        for (int i = 0; i < 3; i++) {
            if (X[i] & Q) {
                X[0] ^= P;
            } else {
                uint32_t t = (X[0] ^ X[i]) & P;
                X[0] ^= t;
                X[i] ^= t;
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

// Purpose of the following two kernels:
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

__global__ void init_grid_bbox_and_count_kernel(int* __restrict__ scratch)
{
    scratch[0] = 0;
    scratch[1] = 0x7F7FFFFF; // +FLT_MAX in ordered int
    scratch[2] = 0x7F7FFFFF;
    scratch[3] = 0x7F7FFFFF;
    scratch[4] = (int)0x80800000u; // -FLT_MAX in ordered int
    scratch[5] = (int)0x80800000u;
    scratch[6] = (int)0x80800000u;
}

__global__ void compute_grid_bbox_kernel(
    const double* __restrict__ grid_coord, const double* __restrict__ rho_weight,
    int* __restrict__ global_boundingbox, const double rho_cutoff, const int ngrids
)
{
    float minx = 1e30f, miny = 1e30f, minz = 1e30f;
    float maxx = -1e30f, maxy = -1e30f, maxz = -1e30f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < ngrids; i += gridDim.x * blockDim.x) {
        if (fabs(rho_weight[i]) >= rho_cutoff) {
            float x = (float)grid_coord[i * 3 + 0];
            float y = (float)grid_coord[i * 3 + 1];
            float z = (float)grid_coord[i * 3 + 2];
            minx = fminf(minx, x); maxx = fmaxf(maxx, x);
            miny = fminf(miny, y); maxy = fmaxf(maxy, y);
            minz = fminf(minz, z); maxz = fmaxf(maxz, z);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        minx = fminf(minx, __shfl_xor_sync(0xFFFFFFFFu, minx, off));
        miny = fminf(miny, __shfl_xor_sync(0xFFFFFFFFu, miny, off));
        minz = fminf(minz, __shfl_xor_sync(0xFFFFFFFFu, minz, off));
        maxx = fmaxf(maxx, __shfl_xor_sync(0xFFFFFFFFu, maxx, off));
        maxy = fmaxf(maxy, __shfl_xor_sync(0xFFFFFFFFu, maxy, off));
        maxz = fmaxf(maxz, __shfl_xor_sync(0xFFFFFFFFu, maxz, off));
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

__global__ void compute_hilbert30_sort_keys_kernel(
    uint32_t* __restrict__ keys, int* __restrict__ indices,
    const double* __restrict__ grid_coord, const double* __restrict__ rho_weight,
    int* __restrict__ active_count, const int* __restrict__ global_boundingbox,
    const double rho_cutoff, const int ngrids
)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ngrids)
        return;
    indices[i] = i;
    if (fabs(rho_weight[i]) < rho_cutoff) {
        keys[i] = 0x3FFFFFFFu;
        return;
    }
    atomicAdd(active_count, 1);
    float xmin = ordered_int_to_float(global_boundingbox[0]);
    float ymin = ordered_int_to_float(global_boundingbox[1]);
    float zmin = ordered_int_to_float(global_boundingbox[2]);
    float xmax = ordered_int_to_float(global_boundingbox[3]);
    float ymax = ordered_int_to_float(global_boundingbox[4]);
    float zmax = ordered_int_to_float(global_boundingbox[5]);
    float extent = fmaxf(fmaxf(xmax - xmin, ymax - ymin), fmaxf(zmax - zmin, 1e-3f));
    float scale = 1023.0f / extent;
    uint32_t x = (uint32_t)fminf(fmaxf(((float)grid_coord[i * 3 + 0] - xmin) * scale, 0.0f), 1023.0f);
    uint32_t y = (uint32_t)fminf(fmaxf(((float)grid_coord[i * 3 + 1] - ymin) * scale, 0.0f), 1023.0f);
    uint32_t z = (uint32_t)fminf(fmaxf(((float)grid_coord[i * 3 + 2] - zmin) * scale, 0.0f), 1023.0f);
    uint32_t h = encode_hilbert3d_10bit(x, y, z);
    keys[i] = (h == 0x3FFFFFFFu) ? 0x3FFFFFFEu : h;
}

__global__ void pack_sorted_grids_and_leaf_bboxes_kernel(
    float* __restrict__ sorted_x, float* __restrict__ sorted_y, float* __restrict__ sorted_z,
    float* __restrict__ sorted_omega, float* __restrict__ sorted_kappa, float* __restrict__ sorted_rho_weight,
    float* __restrict__ boundingbox_64, const int* __restrict__ sort_index,
    const double* __restrict__ grid_coord, const double* __restrict__ rho_weight,
    const double* __restrict__ omega, const double* __restrict__ kappa,
    const int ngrids
)
{
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const int sid = bid * 64 + tid;
    __shared__ float s_minx[64], s_maxx[64], s_miny[64], s_maxy[64], s_minz[64], s_maxz[64];
    if (sid < ngrids) {
        int orig = sort_index[sid];
        float x = (float)grid_coord[orig * 3 + 0];
        float y = (float)grid_coord[orig * 3 + 1];
        float z = (float)grid_coord[orig * 3 + 2];
        sorted_x[sid] = x;
        sorted_y[sid] = y;
        sorted_z[sid] = z;
        sorted_omega[sid] = (float)omega[orig];
        sorted_kappa[sid] = (float)kappa[orig];
        sorted_rho_weight[sid] = (float)rho_weight[orig];
        s_minx[tid] = x; s_maxx[tid] = x;
        s_miny[tid] = y; s_maxy[tid] = y;
        s_minz[tid] = z; s_maxz[tid] = z;
    } else {
        s_minx[tid] = 1e30f; s_maxx[tid] = -1e30f;
        s_miny[tid] = 1e30f; s_maxy[tid] = -1e30f;
        s_minz[tid] = 1e30f; s_maxz[tid] = -1e30f;
    }
    __syncthreads();
    for (int stride = 32; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_minx[tid] = fminf(s_minx[tid], s_minx[tid + stride]);
            s_maxx[tid] = fmaxf(s_maxx[tid], s_maxx[tid + stride]);
            s_miny[tid] = fminf(s_miny[tid], s_miny[tid + stride]);
            s_maxy[tid] = fmaxf(s_maxy[tid], s_maxy[tid + stride]);
            s_minz[tid] = fminf(s_minz[tid], s_minz[tid + stride]);
            s_maxz[tid] = fmaxf(s_maxz[tid], s_maxz[tid + stride]);
        }
        __syncthreads();
    }
    if (tid == 0) {
        boundingbox_64[bid * 6 + 0] = s_minx[0]; boundingbox_64[bid * 6 + 1] = s_maxx[0];
        boundingbox_64[bid * 6 + 2] = s_miny[0]; boundingbox_64[bid * 6 + 3] = s_maxy[0];
        boundingbox_64[bid * 6 + 4] = s_minz[0]; boundingbox_64[bid * 6 + 5] = s_maxz[0];
    }
}

// Level-1 P2M: B0=64 -> M0 skeletons via 4D FPS
template <int M0, bool FP64Gram>
__global__ void build_level1_leaf_skeletons_kernel(
    float* __restrict__ skeletons_level1, float* __restrict__ boundingbox_level1,
    const float* __restrict__ sorted_x, const float* __restrict__ sorted_y, const float* __restrict__ sorted_z,
    const float* __restrict__ sorted_omega, const float* __restrict__ sorted_kappa, const float* __restrict__ sorted_rho_weight,
    const float* __restrict__ boundingbox_64, const float theta2, const float r2_min,
    const double gram_matrix_regularization_eps, const int ngrids, const int n_level1_block
)
{
    constexpr int NUM_LOWER_TRI = (M0 * (M0 + 1)) / 2;
    constexpr int NUM_GRAM_REGS = (NUM_LOWER_TRI + 63) / 64;
    const int b = blockIdx.x;
    if (b >= n_level1_block)
        return;
    const int tid = threadIdx.x;
    const int start = b * 64;
    const int cnt = min(64, ngrids - start);

    float cx0 = boundingbox_64[b * 6 + 0], cx1 = boundingbox_64[b * 6 + 1];
    float cy0 = boundingbox_64[b * 6 + 2], cy1 = boundingbox_64[b * 6 + 3];
    float cz0 = boundingbox_64[b * 6 + 4], cz1 = boundingbox_64[b * 6 + 5];
    float dx_d = cx1 - cx0, dy_d = cy1 - cy0, dz_d = cz1 - cz0;
    float diam2 = dx_d * dx_d + dy_d * dy_d + dz_d * dz_d;
    float far_r2 = fmaxf(theta2 * diam2, r2_min);

    if (tid == 0) {
        boundingbox_level1[b * 7 + 0] = cx0; boundingbox_level1[b * 7 + 1] = cx1;
        boundingbox_level1[b * 7 + 2] = cy0; boundingbox_level1[b * 7 + 3] = cy1;
        boundingbox_level1[b * 7 + 4] = cz0; boundingbox_level1[b * 7 + 5] = cz1;
        boundingbox_level1[b * 7 + 6] = (cnt >= 64) ? far_r2 : 1e30f;
    }
    if (cnt < 64)
        return;

    __shared__ float bx[64], by[64], bz[64], blog[64], bdist[64];
    __shared__ int s_best_idx[64];
    __shared__ float s_best_val[64];
    bx[tid] = sorted_x[start + tid]; by[tid] = sorted_y[start + tid]; bz[tid] = sorted_z[start + tid];
    blog[tid] = 0.75f * log2f(fmaxf(sorted_omega[start + tid], 1e-6f));
    bdist[tid] = 1e30f;
    __syncthreads();

    __shared__ float sx[M0], sy[M0], sz[M0], som[M0], skp[M0];
    int pick = 0;
    for (int m = 0; m < M0; m++) {
        if (tid == 0) {
            int sk_idx = start + pick;
            sx[m] = sorted_x[sk_idx]; sy[m] = sorted_y[sk_idx]; sz[m] = sorted_z[sk_idx];
            som[m] = sorted_omega[sk_idx]; skp[m] = sorted_kappa[sk_idx];
        }
        __syncthreads();
        float pxm = bx[pick], pym = by[pick], pzm = bz[pick], plm = blog[pick];
        float dx = bx[tid] - pxm, dy = by[tid] - pym, dz = bz[tid] - pzm, dl = blog[tid] - plm;
        float md = fminf(bdist[tid], dx*dx + dy*dy + dz*dz + dl*dl);
        bdist[tid] = md;
        s_best_val[tid] = md; s_best_idx[tid] = tid;
        __syncthreads();
        for (int st = 32; st > 0; st >>= 1) {
            if (tid < st && s_best_val[tid + st] > s_best_val[tid]) {
                s_best_val[tid] = s_best_val[tid + st];
                s_best_idx[tid] = s_best_idx[tid + st];
            }
            __syncthreads();
        }
        pick = s_best_idx[0];
        __syncthreads();
    }

    __shared__ double G[M0][M0];
    __shared__ double rhs_b[M0];
    __shared__ double row_a[M0];
    double g_d[NUM_GRAM_REGS];
    ffloat g_f[NUM_GRAM_REGS];
    int gram_row[NUM_GRAM_REGS], gram_col[NUM_GRAM_REGS];
    #pragma unroll
    for (int m = 0; m < NUM_GRAM_REGS; m++) {
        g_d[m] = 0.0; g_f[m] = {0.0f, 0.0f};
        int idx = tid + m * 64;
        if (idx < NUM_LOWER_TRI) decompose_lower_triangular_index(idx, gram_row[m], gram_col[m]); else { gram_row[m] = 0; gram_col[m] = 0; }
    }
    if (tid < M0) rhs_b[tid] = 0.0;
    __syncthreads();

    int stride_p = max(1, ngrids / 256);
    int found = 0;
    for (int p_try = 0; p_try < 256 && found < 128; p_try++) {
        int p_idx = (int)(((long long)p_try * stride_p + (long long)start * 17) % ngrids);
        float p_x = sorted_x[p_idx], p_y = sorted_y[p_idx], p_z = sorted_z[p_idx];
        float dx0 = fmaxf(0.0f, fmaxf(cx0 - p_x, p_x - cx1));
        float dy0 = fmaxf(0.0f, fmaxf(cy0 - p_y, p_y - cy1));
        float dz0 = fmaxf(0.0f, fmaxf(cz0 - p_z, p_z - cz1));
        if (dx0 * dx0 + dy0 * dy0 + dz0 * dz0 < far_r2) continue;
        found++;

        float p_om = sorted_omega[p_idx], p_kp = sorted_kappa[p_idx], p_rw = fabsf(sorted_rho_weight[p_idx]);
        if (tid < M0) {
            if constexpr (FP64Gram) {
                double dx = (double)p_x - (double)sx[tid], dy = (double)p_y - (double)sy[tid], dz = (double)p_z - (double)sz[tid];
                double r2 = dx * dx + dy * dy + dz * dz;
                double gi = (double)p_om * r2 + (double)p_kp, gj = (double)som[tid] * r2 + (double)skp[tid];
                row_a[tid] = 1.0 / (gi * gj * (gi + gj));
            } else {
                float dx = p_x - sx[tid], dy = p_y - sy[tid], dz = p_z - sz[tid];
                float r2 = dx * dx + dy * dy + dz * dz;
                float gi = fmaf(p_om, r2, p_kp), gj = fmaf(som[tid], r2, skp[tid]);
                row_a[tid] = (double)__fdividef(1.0f, gi * gj * (gi + gj));
            }
        }
        double ak;
        if constexpr (FP64Gram) {
            double dkx = (double)p_x - (double)bx[tid], dky = (double)p_y - (double)by[tid], dkz = (double)p_z - (double)bz[tid];
            double rk2 = dkx * dkx + dky * dky + dkz * dkz;
            double gik = (double)p_om * rk2 + (double)p_kp, gjk = (double)sorted_omega[start + tid] * rk2 + (double)sorted_kappa[start + tid];
            ak = 1.0 / (gik * gjk * (gik + gjk));
        } else {
            float dkx = p_x - bx[tid], dky = p_y - by[tid], dkz = p_z - bz[tid];
            float rk2 = dkx * dkx + dky * dky + dkz * dkz;
            float gik = fmaf(p_om, rk2, p_kp), gjk = fmaf(sorted_omega[start + tid], rk2, sorted_kappa[start + tid]);
            ak = (double)__fdividef(1.0f, gik * gjk * (gik + gjk));
        }
        __shared__ double s_red1[64], s_red2[64];
        s_red1[tid] = ak * (double)sorted_rho_weight[start + tid];
        s_red2[tid] = ak * ak;
        __syncthreads();
        for (int s = 32; s > 0; s >>= 1) {
            if (tid < s) { s_red1[tid] += s_red1[tid + s]; s_red2[tid] += s_red2[tid + s]; }
            __syncthreads();
        }
        double rw_scale = ((double)p_rw + 1e-12) / (s_red2[0] + 1e-30);
        double rhs_p = s_red1[0];
        if (tid < M0) rhs_b[tid] += rw_scale * row_a[tid] * rhs_p;
        #pragma unroll
        for (int m = 0; m < NUM_GRAM_REGS; m++) {
            if (tid + m * 64 < NUM_LOWER_TRI) {
                if constexpr (FP64Gram) {
                    g_d[m] += row_a[gram_row[m]] * row_a[gram_col[m]] * rw_scale;
                } else {
                    ffloat prod = ffloat_mul(ffloat_mul({(float)row_a[gram_row[m]], 0.0f}, {(float)row_a[gram_col[m]], 0.0f}), double_to_ffloat(rw_scale));
                    g_f[m] = ffloat_add(g_f[m], prod);
                }
            }
        }
        __syncthreads();
    }

    if (found < M0) {
        if (tid == 0) {
            boundingbox_level1[b * 7 + 6] = 1e30f;
        }
        return;
    }

    #pragma unroll
    for (int m = 0; m < NUM_GRAM_REGS; m++) {
        if (tid + m * 64 < NUM_LOWER_TRI) G[gram_row[m]][gram_col[m]] = FP64Gram ? g_d[m] : ffloat_to_double(g_f[m]);
    }
    __syncthreads();
    __shared__ double s_reg;
    if (tid == 0) {
        double max_diag = 0.0;
        for (int i = 0; i < M0; i++) max_diag = fmax(max_diag, G[i][i]);
        s_reg = max_diag * gram_matrix_regularization_eps + 1e-30;
    }
    __syncthreads();
    if (tid < M0) G[tid][tid] += s_reg;
    __syncthreads();
    for (int j = 0; j < M0; j++) {
        if (tid == 0) {
            double sum = G[j][j];
            for (int k = 0; k < j; k++) sum -= G[j][k] * G[j][k];
            G[j][j] = sqrt(fmax(sum, 1e-30));
        }
        __syncthreads();
        double inv_d = 1.0 / G[j][j];
        if (tid > j && tid < M0) {
            double s_v = G[tid][j];
            for (int k = 0; k < j; k++) s_v -= G[tid][k] * G[j][k];
            G[tid][j] = s_v * inv_d;
        }
        __syncthreads();
    }
    if (tid == 0) {
        for (int i = 0; i < M0; i++) {
            double s_v = rhs_b[i];
            for (int k = 0; k < i; k++) s_v -= G[i][k] * rhs_b[k];
            rhs_b[i] = s_v / G[i][i];
        }
        for (int i = M0 - 1; i >= 0; i--) {
            double s_v = rhs_b[i];
            for (int k = i + 1; k < M0; k++) s_v -= G[k][i] * rhs_b[k];
            rhs_b[i] = s_v / G[i][i];
        }
    }
    __syncthreads();

    if (tid < M0) {
        int base = (b * M0 + tid) * 6;
        skeletons_level1[base + 0] = sx[tid]; skeletons_level1[base + 1] = sy[tid]; skeletons_level1[base + 2] = sz[tid];
        skeletons_level1[base + 3] = som[tid]; skeletons_level1[base + 4] = skp[tid]; skeletons_level1[base + 5] = (float)rhs_b[tid];
    }
}

// Level-2 True M2M: 4 x M0 child skeletons -> M1 parent skeletons via 4D FPS
template <int M0, int M1, bool FP64Gram>
__global__ void build_level2_parent_skeletons_kernel(
    float* __restrict__ skeletons_level2, float* __restrict__ boundingbox_level2,
    const float* __restrict__ skeletons_level1, const float* __restrict__ boundingbox_level1,
    const float* __restrict__ sorted_x, const float* __restrict__ sorted_y, const float* __restrict__ sorted_z,
    const float* __restrict__ sorted_omega, const float* __restrict__ sorted_kappa, const float* __restrict__ sorted_rho_weight,
    const float theta2, const float r2_min, const double gram_matrix_regularization_eps,
    const int ngrids, const int n_level2_block, const int n_level1_block
)
{
    constexpr int NUM_CHILD_SKELS = 4 * M0;
    constexpr int NUM_LOWER_TRI = (M1 * (M1 + 1)) / 2;
    constexpr int NUM_GRAM_REGS = (NUM_LOWER_TRI + 63) / 64;
    const int p = blockIdx.x;
    if (p >= n_level2_block)
        return;
    const int tid = threadIdx.x;
    const int c0 = p * 4;
    const int c1 = min(c0 + 4, n_level1_block);
    const int n_ch = c1 - c0;

    float cx0 = 1e30f, cx1 = -1e30f, cy0 = 1e30f, cy1 = -1e30f, cz0 = 1e30f, cz1 = -1e30f;
    bool all_valid = (n_ch == 4);
    for (int c = c0; c < c1; c++) {
        cx0 = fminf(cx0, boundingbox_level1[c * 7 + 0]); cx1 = fmaxf(cx1, boundingbox_level1[c * 7 + 1]);
        cy0 = fminf(cy0, boundingbox_level1[c * 7 + 2]); cy1 = fmaxf(cy1, boundingbox_level1[c * 7 + 3]);
        cz0 = fminf(cz0, boundingbox_level1[c * 7 + 4]); cz1 = fmaxf(cz1, boundingbox_level1[c * 7 + 5]);
        if (boundingbox_level1[c * 7 + 6] > 1e20f) all_valid = false;
    }
    float dx_d = cx1 - cx0, dy_d = cy1 - cy0, dz_d = cz1 - cz0;
    float diam2 = dx_d * dx_d + dy_d * dy_d + dz_d * dz_d;
    float far_r2 = fmaxf(theta2 * diam2, r2_min);
    if (tid == 0) {
        boundingbox_level2[p * 7 + 0] = cx0; boundingbox_level2[p * 7 + 1] = cx1;
        boundingbox_level2[p * 7 + 2] = cy0; boundingbox_level2[p * 7 + 3] = cy1;
        boundingbox_level2[p * 7 + 4] = cz0; boundingbox_level2[p * 7 + 5] = cz1;
        boundingbox_level2[p * 7 + 6] = all_valid ? far_r2 : 1e30f;
    }
    if (!all_valid)
        return;

    __shared__ float bx[NUM_CHILD_SKELS], by[NUM_CHILD_SKELS], bz[NUM_CHILD_SKELS], bom[NUM_CHILD_SKELS], bkp[NUM_CHILD_SKELS], brw[NUM_CHILD_SKELS], blog[NUM_CHILD_SKELS], bdist[NUM_CHILD_SKELS];
    __shared__ int s_best_idx[64];
    __shared__ float s_best_val[64];
    for (int k = tid; k < NUM_CHILD_SKELS; k += 64) {
        int cb = ((c0 + (k / M0)) * M0 + (k % M0)) * 6;
        bx[k] = skeletons_level1[cb + 0]; by[k] = skeletons_level1[cb + 1]; bz[k] = skeletons_level1[cb + 2];
        bom[k] = skeletons_level1[cb + 3]; bkp[k] = skeletons_level1[cb + 4]; brw[k] = skeletons_level1[cb + 5];
        blog[k] = 0.75f * log2f(fmaxf(bom[k], 1e-6f));
        bdist[k] = 1e30f;
    }
    __syncthreads();

    __shared__ float sx[M1], sy[M1], sz[M1], som[M1], skp[M1];
    int pick = 0;
    for (int m = 0; m < M1; m++) {
        if (tid == 0) {
            sx[m] = bx[pick]; sy[m] = by[pick]; sz[m] = bz[pick];
            som[m] = bom[pick]; skp[m] = bkp[pick];
        }
        __syncthreads();
        float pxm = bx[pick], pym = by[pick], pzm = bz[pick], plm = blog[pick];
        float best_v = -1.0f; int best_k = 0;
        for (int k = tid; k < NUM_CHILD_SKELS; k += 64) {
            float dx = bx[k] - pxm, dy = by[k] - pym, dz = bz[k] - pzm, dl = blog[k] - plm;
            float md = fminf(bdist[k], dx*dx + dy*dy + dz*dz + dl*dl);
            bdist[k] = md;
            if (md > best_v) { best_v = md; best_k = k; }
        }
        s_best_val[tid] = best_v; s_best_idx[tid] = best_k;
        __syncthreads();
        for (int st = 32; st > 0; st >>= 1) {
            if (tid < st && s_best_val[tid + st] > s_best_val[tid]) {
                s_best_val[tid] = s_best_val[tid + st];
                s_best_idx[tid] = s_best_idx[tid + st];
            }
            __syncthreads();
        }
        pick = s_best_idx[0];
        __syncthreads();
    }

    __shared__ double G[M1][M1];
    __shared__ double rhs_b[M1];
    __shared__ double row_a[M1];
    double g_d[NUM_GRAM_REGS];
    ffloat g_f[NUM_GRAM_REGS];
    int gram_row[NUM_GRAM_REGS], gram_col[NUM_GRAM_REGS];
    #pragma unroll
    for (int m = 0; m < NUM_GRAM_REGS; m++) {
        g_d[m] = 0.0; g_f[m] = {0.0f, 0.0f};
        int idx = tid + m * 64;
        if (idx < NUM_LOWER_TRI) decompose_lower_triangular_index(idx, gram_row[m], gram_col[m]); else { gram_row[m] = 0; gram_col[m] = 0; }
    }
    if (tid < M1) rhs_b[tid] = 0.0;
    __syncthreads();

    int stride_p = max(1, ngrids / 256);
    int found = 0;
    for (int p_try = 0; p_try < 256 && found < 128; p_try++) {
        int p_idx = (int)(((long long)p_try * stride_p + (long long)p * 53) % ngrids);
        float p_x = sorted_x[p_idx], p_y = sorted_y[p_idx], p_z = sorted_z[p_idx];
        float dx0 = fmaxf(0.0f, fmaxf(cx0 - p_x, p_x - cx1));
        float dy0 = fmaxf(0.0f, fmaxf(cy0 - p_y, p_y - cy1));
        float dz0 = fmaxf(0.0f, fmaxf(cz0 - p_z, p_z - cz1));
        if (dx0 * dx0 + dy0 * dy0 + dz0 * dz0 < far_r2) continue;
        found++;

        float p_om = sorted_omega[p_idx], p_kp = sorted_kappa[p_idx], p_rw = fabsf(sorted_rho_weight[p_idx]);
        if (tid < M1) {
            if constexpr (FP64Gram) {
                double dx = (double)p_x - (double)sx[tid], dy = (double)p_y - (double)sy[tid], dz = (double)p_z - (double)sz[tid];
                double r2 = dx * dx + dy * dy + dz * dz;
                double gi = (double)p_om * r2 + (double)p_kp, gj = (double)som[tid] * r2 + (double)skp[tid];
                row_a[tid] = 1.0 / (gi * gj * (gi + gj));
            } else {
                float dx = p_x - sx[tid], dy = p_y - sy[tid], dz = p_z - sz[tid];
                float r2 = dx * dx + dy * dy + dz * dz;
                float gi = fmaf(p_om, r2, p_kp), gj = fmaf(som[tid], r2, skp[tid]);
                row_a[tid] = (double)__fdividef(1.0f, gi * gj * (gi + gj));
            }
        }
        double local_rhs = 0.0, local_nrm2 = 0.0;
        for (int k = tid; k < NUM_CHILD_SKELS; k += 64) {
            double ak;
            if constexpr (FP64Gram) {
                double dkx = (double)p_x - (double)bx[k], dky = (double)p_y - (double)by[k], dkz = (double)p_z - (double)bz[k];
                double rk2 = dkx * dkx + dky * dky + dkz * dkz;
                double gik = (double)p_om * rk2 + (double)p_kp, gjk = (double)bom[k] * rk2 + (double)bkp[k];
                ak = 1.0 / (gik * gjk * (gik + gjk));
            } else {
                float dkx = p_x - bx[k], dky = p_y - by[k], dkz = p_z - bz[k];
                float rk2 = dkx * dkx + dky * dky + dkz * dkz;
                float gik = fmaf(p_om, rk2, p_kp), gjk = fmaf(bom[k], rk2, bkp[k]);
                ak = (double)__fdividef(1.0f, gik * gjk * (gik + gjk));
            }
            local_rhs += ak * (double)brw[k];
            local_nrm2 += ak * ak;
        }
        __shared__ double s_red1[64], s_red2[64];
        s_red1[tid] = local_rhs; s_red2[tid] = local_nrm2;
        __syncthreads();
        for (int s = 32; s > 0; s >>= 1) {
            if (tid < s) { s_red1[tid] += s_red1[tid + s]; s_red2[tid] += s_red2[tid + s]; }
            __syncthreads();
        }
        double rw_scale = ((double)p_rw + 1e-12) / (s_red2[0] + 1e-30);
        double rhs_p = s_red1[0];
        if (tid < M1) rhs_b[tid] += rw_scale * row_a[tid] * rhs_p;
        #pragma unroll
        for (int m = 0; m < NUM_GRAM_REGS; m++) {
            if (tid + m * 64 < NUM_LOWER_TRI) {
                if constexpr (FP64Gram) {
                    g_d[m] += row_a[gram_row[m]] * row_a[gram_col[m]] * rw_scale;
                } else {
                    ffloat prod = ffloat_mul(ffloat_mul({(float)row_a[gram_row[m]], 0.0f}, {(float)row_a[gram_col[m]], 0.0f}), double_to_ffloat(rw_scale));
                    g_f[m] = ffloat_add(g_f[m], prod);
                }
            }
        }
        __syncthreads();
    }

    if (found < M1) {
        if (tid == 0) {
            boundingbox_level2[p * 7 + 6] = 1e30f;
        }
        return;
    }

    #pragma unroll
    for (int m = 0; m < NUM_GRAM_REGS; m++) {
        if (tid + m * 64 < NUM_LOWER_TRI) G[gram_row[m]][gram_col[m]] = FP64Gram ? g_d[m] : ffloat_to_double(g_f[m]);
    }
    __syncthreads();
    __shared__ double s_reg;
    if (tid == 0) {
        double max_diag = 0.0;
        for (int i = 0; i < M1; i++) {
            max_diag = fmax(max_diag, G[i][i]);
        }
        s_reg = max_diag * gram_matrix_regularization_eps + 1e-30;
    }
    __syncthreads();
    if (tid < M1) G[tid][tid] += s_reg;
    __syncthreads();
    for (int j = 0; j < M1; j++) {
        if (tid == 0) {
            double sum = G[j][j];
            for (int k = 0; k < j; k++) {
                sum -= G[j][k] * G[j][k];
            }
            G[j][j] = sqrt(fmax(sum, 1e-30));
        }
        __syncthreads();
        double inv_d = 1.0 / G[j][j];
        if (tid > j && tid < M1) {
            double s_v = G[tid][j];
            for (int k = 0; k < j; k++) s_v -= G[tid][k] * G[j][k];
            G[tid][j] = s_v * inv_d;
        }
        __syncthreads();
    }
    if (tid == 0) {
        for (int i = 0; i < M1; i++) {
            double s_v = rhs_b[i];
            for (int k = 0; k < i; k++) {
                s_v -= G[i][k] * rhs_b[k];
            }
            rhs_b[i] = s_v / G[i][i];
        }
        for (int i = M1 - 1; i >= 0; i--) {
            double s_v = rhs_b[i];
            for (int k = i + 1; k < M1; k++) {
                s_v -= G[k][i] * rhs_b[k];
            }
            rhs_b[i] = s_v / G[i][i];
        }
    }
    __syncthreads();

    if (tid < M1) {
        int base = (p * M1 + tid) * 6;
        skeletons_level2[base + 0] = sx[tid];
        skeletons_level2[base + 1] = sy[tid];
        skeletons_level2[base + 2] = sz[tid];
        skeletons_level2[base + 3] = som[tid];
        skeletons_level2[base + 4] = skp[tid];
        skeletons_level2[base + 5] = (float)rhs_b[tid];
    }
}

__global__ void build_near_field_pair_worklist_kernel(
    int2* __restrict__ near_pairs, int* __restrict__ near_count,
    const float* __restrict__ boundingbox_64, const float rcut2, const int n_64point_block, const int max_pairs
)
{
    const int bi = blockIdx.x;
    if (bi >= n_64point_block)
        return;
    const float bix0 = boundingbox_64[bi * 6 + 0];
    const float bix1 = boundingbox_64[bi * 6 + 1];
    const float biy0 = boundingbox_64[bi * 6 + 2];
    const float biy1 = boundingbox_64[bi * 6 + 3];
    const float biz0 = boundingbox_64[bi * 6 + 4];
    const float biz1 = boundingbox_64[bi * 6 + 5];
    for (int bj = bi + threadIdx.x; bj < n_64point_block; bj += blockDim.x) {
        if (bj == bi) {
            int idx = atomicAdd(near_count, 1);
            if (idx < max_pairs) {
                near_pairs[idx] = make_int2(bi, bj);
            }
        } else {
            float dx = fmaxf(0.0f, fmaxf(bix0 - boundingbox_64[bj * 6 + 1], boundingbox_64[bj * 6 + 0] - bix1));
            float dy = fmaxf(0.0f, fmaxf(biy0 - boundingbox_64[bj * 6 + 3], boundingbox_64[bj * 6 + 2] - biy1));
            float dz = fmaxf(0.0f, fmaxf(biz0 - boundingbox_64[bj * 6 + 5], boundingbox_64[bj * 6 + 4] - biz1));
            if (dx * dx + dy * dy + dz * dz < rcut2) {
                int idx = atomicAdd(near_count, 1);
                if (idx < max_pairs) {
                    near_pairs[idx] = make_int2(bi, bj);
                }
            }
        }
    }
}

template <int K, typename AccT>
__device__ __forceinline__ void evaluate_far_tile_fp32(
    float rx, float ry, float rz, float om_i, float kp_i,
    const float* __restrict__ s_x, const float* __restrict__ s_y, const float* __restrict__ s_z,
    const float* __restrict__ s_om, const float* __restrict__ s_kp, const float* __restrict__ s_rw,
    AccT& U_tot, AccT& W_tot, AccT& E_tot
)
{
    float u_t = 0.0f, w_t = 0.0f, e_t = 0.0f;
    #pragma unroll 4
    for (int k = 0; k < K; k += 2) {
        float dx0 = rx - s_x[k],   dy0 = ry - s_y[k],   dz0 = rz - s_z[k];
        float r20 = fmaf(dx0, dx0, fmaf(dy0, dy0, dz0 * dz0));
        float gi0 = fmaf(om_i, r20, kp_i), gj0 = fmaf(s_om[k], r20, s_kp[k]);
        float g0 = gi0 + gj0, d0 = gi0 * gj0 * g0;

        float dx1 = rx - s_x[k+1], dy1 = ry - s_y[k+1], dz1 = rz - s_z[k+1];
        float r21 = fmaf(dx1, dx1, fmaf(dy1, dy1, dz1 * dz1));
        float gi1 = fmaf(om_i, r21, kp_i), gj1 = fmaf(s_om[k+1], r21, s_kp[k+1]);
        float g1 = gi1 + gj1, d1 = gi1 * gj1 * g1;

        float inv01 = __fdividef(1.0f, d0 * d1);
        float T0 = s_rw[k] * (inv01 * d1);
        float T1 = s_rw[k+1] * (inv01 * d0);

        float q0 = __fdividef(1.0f, gi0) + __fdividef(1.0f, g0);
        float q1 = __fdividef(1.0f, gi1) + __fdividef(1.0f, g1);

        e_t += T0 + T1;
        u_t = fmaf(T0, q0, fmaf(T1, q1, u_t));
        w_t = fmaf(T0 * q0, r20, fmaf(T1 * q1, r21, w_t));
    }
    U_tot += (AccT)u_t; W_tot += (AccT)w_t; E_tot += (AccT)e_t;
}

__device__ __forceinline__ void evaluate_exact_tile64_ffloat_montgomery_reciprocal_2(
    ffloat rx, ffloat ry, ffloat rz, ffloat om_i, ffloat kp_i,
    const ffloat* __restrict__ s_x, const ffloat* __restrict__ s_y, const ffloat* __restrict__ s_z,
    const ffloat* __restrict__ s_om, const ffloat* __restrict__ s_kp, const ffloat* __restrict__ s_rw,
    double& U_tot, double& W_tot, double& E_tot
)
{
    float u_t = 0.0f, w_t = 0.0f;
    ffloat e_t = {0.0f, 0.0f};
    #pragma unroll 2
    for (int k = 0; k < 64; k += 2) {
        ffloat dx0 = ffloat_sub(rx, s_x[k]);
        ffloat dy0 = ffloat_sub(ry, s_y[k]);
        ffloat dz0 = ffloat_sub(rz, s_z[k]);
        ffloat r20 = ffloat_add(ffloat_add(ffloat_mul(dx0, dx0), ffloat_mul(dy0, dy0)), ffloat_mul(dz0, dz0));
        ffloat gi0 = ffloat_add(ffloat_mul(om_i, r20), kp_i);
        ffloat gj0 = ffloat_add(ffloat_mul(s_om[k], r20), s_kp[k]);
        ffloat g0  = ffloat_add(gi0, gj0);
        ffloat d0  = ffloat_mul(ffloat_mul(gi0, gj0), g0);

        ffloat dx1 = ffloat_sub(rx, s_x[k+1]);
        ffloat dy1 = ffloat_sub(ry, s_y[k+1]);
        ffloat dz1 = ffloat_sub(rz, s_z[k+1]);
        ffloat r21 = ffloat_add(ffloat_add(ffloat_mul(dx1, dx1), ffloat_mul(dy1, dy1)), ffloat_mul(dz1, dz1));
        ffloat gi1 = ffloat_add(ffloat_mul(om_i, r21), kp_i);
        ffloat gj1 = ffloat_add(ffloat_mul(s_om[k+1], r21), s_kp[k+1]);
        ffloat g1  = ffloat_add(gi1, gj1);
        ffloat d1  = ffloat_mul(ffloat_mul(gi1, gj1), g1);

        ffloat inv01 = ffloat_rcp(ffloat_mul(d0, d1));
        ffloat T0 = ffloat_mul(s_rw[k],   ffloat_mul(inv01, d1));
        ffloat T1 = ffloat_mul(s_rw[k+1], ffloat_mul(inv01, d0));
        e_t = ffloat_add(e_t, ffloat_add(T0, T1));

        float q0 = __fdividef(1.0f, gi0.hi) + __fdividef(1.0f, g0.hi);
        float q1 = __fdividef(1.0f, gi1.hi) + __fdividef(1.0f, g1.hi);
        u_t = fmaf(T0.hi, q0, fmaf(T1.hi, q1, u_t));
        w_t = fmaf(T0.hi * q0, r20.hi, fmaf(T1.hi * q1, r21.hi, w_t));
    }
    U_tot += (double)u_t; W_tot += (double)w_t; E_tot += ffloat_to_double(e_t);
}

template <int M0, int M1, bool BatchedSkeletonLoading, bool FF64MidField>
__global__ __launch_bounds__(64, 8)
void vv10_kifmm_far_field_kernel(
    double* __restrict__ U, double* __restrict__ W, double* __restrict__ E,
    const float* __restrict__ sorted_x, const float* __restrict__ sorted_y, const float* __restrict__ sorted_z,
    const float* __restrict__ sorted_omega, const float* __restrict__ sorted_kappa, const float* __restrict__ sorted_rho_weight,
    const float* __restrict__ boundingbox_64,
    const float* __restrict__ skeletons_level1, const float* __restrict__ boundingbox_level1,
    const float* __restrict__ skeletons_level2, const float* __restrict__ boundingbox_level2,
    const int* __restrict__ sort_index,
    const double* __restrict__ grid_coord, const double* __restrict__ rho_weight,
    const double* __restrict__ omega, const double* __restrict__ kappa,
    const float rcut2, const int ngrids, const int n_level2_block, const int n_level1_block
)
{
    const int bi = blockIdx.x;
    const int tid = threadIdx.x;
    const int s_i = bi * 64 + tid;
    const bool active = (s_i < ngrids);

    __shared__ float s_x[64], s_y[64], s_z[64], s_om[64], s_kp[64], s_rw[64];
    __shared__ ffloat sf_x[FF64MidField ? 64 : 1], sf_y[FF64MidField ? 64 : 1], sf_z[FF64MidField ? 64 : 1];
    __shared__ ffloat sf_om[FF64MidField ? 64 : 1], sf_kp[FF64MidField ? 64 : 1], sf_rw[FF64MidField ? 64 : 1];

    float rx = 0.0f, ry = 0.0f, rz = 0.0f, om_i = 1.0f, kp_i = 1.0f;
    ffloat rxf = {0, 0}, ryf = {0, 0}, rzf = {0, 0}, omf = {1, 0}, kpf = {1, 0};
    if (active) {
        if constexpr (FF64MidField) {
            int oi = sort_index[s_i];
            rxf = double_to_ffloat(grid_coord[oi * 3 + 0]); ryf = double_to_ffloat(grid_coord[oi * 3 + 1]); rzf = double_to_ffloat(grid_coord[oi * 3 + 2]);
            omf = double_to_ffloat(omega[oi]); kpf = double_to_ffloat(kappa[oi]);
            rx = rxf.hi; ry = ryf.hi; rz = rzf.hi; om_i = omf.hi; kp_i = kpf.hi;
        } else {
            rx = sorted_x[s_i]; ry = sorted_y[s_i]; rz = sorted_z[s_i]; om_i = sorted_omega[s_i]; kp_i = sorted_kappa[s_i];
        }
    }

    const float bix0 = boundingbox_64[bi * 6 + 0], bix1 = boundingbox_64[bi * 6 + 1];
    const float biy0 = boundingbox_64[bi * 6 + 2], biy1 = boundingbox_64[bi * 6 + 3];
    const float biz0 = boundingbox_64[bi * 6 + 4], biz1 = boundingbox_64[bi * 6 + 5];

    using AccT = typename std::conditional<BatchedSkeletonLoading, float, double>::type;
    AccT U_tot = 0, W_tot = 0, E_tot = 0;

    int l2_block_queue[16], l1_block_queue[16];
    int num_queued_l2 = 0, num_queued_l1 = 0;

    for (int p = 0; p < n_level2_block; p++) {
        float pdx = fmaxf(0.0f, fmaxf(bix0 - boundingbox_level2[p * 7 + 1], boundingbox_level2[p * 7 + 0] - bix1));
        float pdy = fmaxf(0.0f, fmaxf(biy0 - boundingbox_level2[p * 7 + 3], boundingbox_level2[p * 7 + 2] - biy1));
        float pdz = fmaxf(0.0f, fmaxf(biz0 - boundingbox_level2[p * 7 + 5], boundingbox_level2[p * 7 + 4] - biz1));
        if (pdx * pdx + pdy * pdy + pdz * pdz >= boundingbox_level2[p * 7 + 6]) {
            if constexpr (BatchedSkeletonLoading && M1 == 4) {
                l2_block_queue[num_queued_l2++] = p;
                if (num_queued_l2 == 16) {
                    int pb = l2_block_queue[tid >> 2];
                    int base = (pb * 4 + (tid & 3)) * 6;
                    s_x[tid] = skeletons_level2[base + 0]; s_y[tid] = skeletons_level2[base + 1]; s_z[tid] = skeletons_level2[base + 2];
                    s_om[tid] = skeletons_level2[base + 3]; s_kp[tid] = skeletons_level2[base + 4]; s_rw[tid] = skeletons_level2[base + 5];
                    __syncthreads();
                    evaluate_far_tile_fp32<64>(rx, ry, rz, om_i, kp_i, s_x, s_y, s_z, s_om, s_kp, s_rw, U_tot, W_tot, E_tot);
                    __syncthreads();
                    num_queued_l2 = 0;
                }
            } else {
                if (tid < M1) {
                    int base = (p * M1 + tid) * 6;
                    s_x[tid] = skeletons_level2[base + 0]; s_y[tid] = skeletons_level2[base + 1]; s_z[tid] = skeletons_level2[base + 2];
                    s_om[tid] = skeletons_level2[base + 3]; s_kp[tid] = skeletons_level2[base + 4]; s_rw[tid] = skeletons_level2[base + 5];
                }
                __syncthreads();
                evaluate_far_tile_fp32<M1>(rx, ry, rz, om_i, kp_i, s_x, s_y, s_z, s_om, s_kp, s_rw, U_tot, W_tot, E_tot);
                __syncthreads();
            }
        } else {
            int c0 = p * 4, c1 = min(c0 + 4, n_level1_block);
            for (int b = c0; b < c1; b++) {
                float dx0 = fmaxf(0.0f, fmaxf(bix0 - boundingbox_level1[b * 7 + 1], boundingbox_level1[b * 7 + 0] - bix1));
                float dy0 = fmaxf(0.0f, fmaxf(biy0 - boundingbox_level1[b * 7 + 3], boundingbox_level1[b * 7 + 2] - biy1));
                float dz0 = fmaxf(0.0f, fmaxf(biz0 - boundingbox_level1[b * 7 + 5], boundingbox_level1[b * 7 + 4] - biz1));
                float min_r2 = dx0 * dx0 + dy0 * dy0 + dz0 * dz0;
                if (min_r2 >= boundingbox_level1[b * 7 + 6]) {
                    if constexpr (BatchedSkeletonLoading && M0 == 4) {
                        l1_block_queue[num_queued_l1++] = b;
                        if (num_queued_l1 == 16) {
                            int bb = l1_block_queue[tid >> 2];
                            int base = (bb * 4 + (tid & 3)) * 6;
                            s_x[tid] = skeletons_level1[base + 0]; s_y[tid] = skeletons_level1[base + 1]; s_z[tid] = skeletons_level1[base + 2];
                            s_om[tid] = skeletons_level1[base + 3]; s_kp[tid] = skeletons_level1[base + 4]; s_rw[tid] = skeletons_level1[base + 5];
                            __syncthreads();
                            evaluate_far_tile_fp32<64>(rx, ry, rz, om_i, kp_i, s_x, s_y, s_z, s_om, s_kp, s_rw, U_tot, W_tot, E_tot);
                            __syncthreads();
                            num_queued_l1 = 0;
                        }
                    } else {
                        if (tid < M0) {
                            int base = (b * M0 + tid) * 6;
                            s_x[tid] = skeletons_level1[base + 0]; s_y[tid] = skeletons_level1[base + 1]; s_z[tid] = skeletons_level1[base + 2];
                            s_om[tid] = skeletons_level1[base + 3]; s_kp[tid] = skeletons_level1[base + 4]; s_rw[tid] = skeletons_level1[base + 5];
                        }
                        __syncthreads();
                        evaluate_far_tile_fp32<M0>(rx, ry, rz, om_i, kp_i, s_x, s_y, s_z, s_om, s_kp, s_rw, U_tot, W_tot, E_tot);
                        __syncthreads();
                    }
                } else {
                    if (bi == b || min_r2 < rcut2) continue;
                    int s_j = b * 64 + tid;
                    if constexpr (FF64MidField) {
                        if (min_r2 < 25.0f) {
                            if (s_j < ngrids) {
                                int oj = sort_index[s_j];
                                sf_x[tid] = double_to_ffloat(grid_coord[oj * 3 + 0]);
                                sf_y[tid] = double_to_ffloat(grid_coord[oj * 3 + 1]);
                                sf_z[tid] = double_to_ffloat(grid_coord[oj * 3 + 2]);
                                sf_om[tid] = double_to_ffloat(omega[oj]);
                                sf_kp[tid] = double_to_ffloat(kappa[oj]);
                                sf_rw[tid] = double_to_ffloat(rho_weight[oj]);
                            } else {
                                sf_x[tid] = {0, 0}; sf_y[tid] = {0, 0}; sf_z[tid] = {0, 0};
                                sf_om[tid] = {1, 0}; sf_kp[tid] = {1, 0}; sf_rw[tid] = {0, 0};
                            }
                            __syncthreads();
                            evaluate_exact_tile64_ffloat_montgomery_reciprocal_2(rxf, ryf, rzf, omf, kpf, sf_x, sf_y, sf_z, sf_om, sf_kp, sf_rw, U_tot, W_tot, E_tot);
                            __syncthreads();
                            continue;
                        }
                    }
                    if (s_j < ngrids) {
                        s_x[tid] = sorted_x[s_j]; s_y[tid] = sorted_y[s_j]; s_z[tid] = sorted_z[s_j];
                        s_om[tid] = sorted_omega[s_j]; s_kp[tid] = sorted_kappa[s_j]; s_rw[tid] = sorted_rho_weight[s_j];
                    } else {
                        s_x[tid] = 0.0f; s_y[tid] = 0.0f; s_z[tid] = 0.0f;
                        s_om[tid] = 1.0f; s_kp[tid] = 1.0f; s_rw[tid] = 0.0f;
                    }
                    __syncthreads();
                    evaluate_far_tile_fp32<64>(rx, ry, rz, om_i, kp_i, s_x, s_y, s_z, s_om, s_kp, s_rw, U_tot, W_tot, E_tot);
                    __syncthreads();
                }
            }
        }
    }

    if constexpr (BatchedSkeletonLoading && M0 == 4) {
        if (num_queued_l1 > 0) {
            if (tid < num_queued_l1 * 4) {
                int bb = l1_block_queue[tid >> 2];
                int base = (bb * 4 + (tid & 3)) * 6;
                s_x[tid] = skeletons_level1[base + 0]; s_y[tid] = skeletons_level1[base + 1]; s_z[tid] = skeletons_level1[base + 2];
                s_om[tid] = skeletons_level1[base + 3]; s_kp[tid] = skeletons_level1[base + 4]; s_rw[tid] = skeletons_level1[base + 5];
            } else {
                s_x[tid] = 0.0f; s_y[tid] = 0.0f; s_z[tid] = 0.0f;
                s_om[tid] = 1.0f; s_kp[tid] = 1.0f; s_rw[tid] = 0.0f;
            }
            __syncthreads();
            evaluate_far_tile_fp32<64>(rx, ry, rz, om_i, kp_i, s_x, s_y, s_z, s_om, s_kp, s_rw, U_tot, W_tot, E_tot);
            __syncthreads();
        }
    }
    if constexpr (BatchedSkeletonLoading && M1 == 4) {
        if (num_queued_l2 > 0) {
            if (tid < num_queued_l2 * 4) {
                int pb = l2_block_queue[tid >> 2];
                int base = (pb * 4 + (tid & 3)) * 6;
                s_x[tid] = skeletons_level2[base + 0]; s_y[tid] = skeletons_level2[base + 1]; s_z[tid] = skeletons_level2[base + 2];
                s_om[tid] = skeletons_level2[base + 3]; s_kp[tid] = skeletons_level2[base + 4]; s_rw[tid] = skeletons_level2[base + 5];
            } else {
                s_x[tid] = 0.0f; s_y[tid] = 0.0f; s_z[tid] = 0.0f;
                s_om[tid] = 1.0f; s_kp[tid] = 1.0f; s_rw[tid] = 0.0f;
            }
            __syncthreads();
            evaluate_far_tile_fp32<64>(rx, ry, rz, om_i, kp_i, s_x, s_y, s_z, s_om, s_kp, s_rw, U_tot, W_tot, E_tot);
            __syncthreads();
        }
    }

    if (active) {
        int orig_i = sort_index[s_i];
        U[orig_i] = (double)U_tot * 1.5; W[orig_i] = (double)W_tot * 1.5; E[orig_i] = -(double)E_tot * 1.5;
    }
}

template <bool PureFP32>
__global__ void vv10_kifmm_near_field_worklist_kernel(
    double* __restrict__ U, double* __restrict__ W, double* __restrict__ E,
    const double* __restrict__ grid_coord, const double* __restrict__ rho_weight,
    const double* __restrict__ omega, const double* __restrict__ kappa,
    const int2* __restrict__ near_pairs, const int* __restrict__ near_count,
    const int* __restrict__ sort_index, const int ngrids
)
{
    const int total_pairs = min(*near_count, ngrids * 4);
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    __shared__ ffloat s_x[64], s_y[64], s_z[64], s_om[64], s_kp[64], s_rw[64];
    __shared__ float s_uj[2][64], s_wj[2][64];
    __shared__ ffloat s_ej[2][64];

    for (int p = blockIdx.x; p < total_pairs; p += gridDim.x) {
        int2 pair = near_pairs[p];
        const int bi = pair.x; const int bj = pair.y;
        const int s_i = bi * 64 + tid;
        const bool active_i = (s_i < ngrids);
        const int orig_i = active_i ? sort_index[s_i] : 0;
        ffloat rx = {0, 0}, ry = {0, 0}, rz = {0, 0}, om_i = {1, 0}, kp_i = {1, 0}, rw_i = {0, 0};
        if (active_i) {
            rx = double_to_ffloat(grid_coord[orig_i * 3 + 0]);
            ry = double_to_ffloat(grid_coord[orig_i * 3 + 1]);
            rz = double_to_ffloat(grid_coord[orig_i * 3 + 2]);
            om_i = double_to_ffloat(omega[orig_i]);
            kp_i = double_to_ffloat(kappa[orig_i]);
            rw_i = double_to_ffloat(rho_weight[orig_i]);
        }
        const int j0 = bj * 64;
        const int s_j = j0 + tid;
        if (s_j < ngrids) {
            int orig_j = sort_index[s_j];
            s_x[tid] = double_to_ffloat(grid_coord[orig_j * 3 + 0]);
            s_y[tid] = double_to_ffloat(grid_coord[orig_j * 3 + 1]);
            s_z[tid] = double_to_ffloat(grid_coord[orig_j * 3 + 2]);
            s_om[tid] = double_to_ffloat(omega[orig_j]);
            s_kp[tid] = double_to_ffloat(kappa[orig_j]);
            s_rw[tid] = double_to_ffloat(rho_weight[orig_j]);
        } else {
            s_x[tid] = {0, 0}; s_y[tid] = {0, 0}; s_z[tid] = {0, 0};
            s_om[tid] = {1, 0}; s_kp[tid] = {1, 0}; s_rw[tid] = {0, 0};
        }
        if (bi == bj) {
            __syncthreads();
            const int j_end = min(64, ngrids - j0);
            ffloat E_tot = {0.0f, 0.0f}; float u_t = 0.0f, w_t = 0.0f;
            for (int k = 0; k < j_end; k++) {
                ffloat dx = ffloat_sub(rx, s_x[k]); ffloat dy = ffloat_sub(ry, s_y[k]); ffloat dz = ffloat_sub(rz, s_z[k]);
                ffloat r2 = ffloat_add(ffloat_add(ffloat_mul(dx, dx), ffloat_mul(dy, dy)), ffloat_mul(dz, dz));
                ffloat g_ij = ffloat_add(ffloat_mul(om_i, r2), kp_i);
                ffloat g_ji = ffloat_add(ffloat_mul(s_om[k], r2), s_kp[k]);
                ffloat g_sum = ffloat_add(g_ij, g_ji);
                ffloat inv = ffloat_rcp(ffloat_mul(ffloat_mul(g_ij, g_ji), g_sum));
                ffloat e_ij = ffloat_mul(s_rw[k], inv);
                ffloat se = two_sum(E_tot.hi, e_ij.hi);
                E_tot = {se.hi, E_tot.lo + se.lo + e_ij.lo};
                float u_ij = e_ij.hi * (g_sum.hi + g_ij.hi) * g_ji.hi * inv.hi;
                u_t += u_ij; w_t += u_ij * r2.hi;
            }
            if (active_i) {
                atomicAdd(&U[orig_i], (double)u_t * 1.5);
                atomicAdd(&W[orig_i], (double)w_t * 1.5);
                atomicAdd(&E[orig_i], -ffloat_to_double(E_tot) * 1.5);
            }
            __syncthreads();
        } else {
            s_uj[0][tid] = 0.0f; s_uj[1][tid] = 0.0f;
            s_wj[0][tid] = 0.0f; s_wj[1][tid] = 0.0f;
            s_ej[0][tid] = {0.0f, 0.0f}; s_ej[1][tid] = {0.0f, 0.0f};
            __shared__ float jb32[2][6];
            float ix0 = active_i ? rx.hi : 1e30f, ix1 = active_i ? rx.hi : -1e30f;
            float iy0 = active_i ? ry.hi : 1e30f, iy1 = active_i ? ry.hi : -1e30f;
            float iz0 = active_i ? rz.hi : 1e30f, iz1 = active_i ? rz.hi : -1e30f;
            float jx0 = (s_j < ngrids) ? s_x[tid].hi : 1e30f, jx1 = (s_j < ngrids) ? s_x[tid].hi : -1e30f;
            float jy0 = (s_j < ngrids) ? s_y[tid].hi : 1e30f, jy1 = (s_j < ngrids) ? s_y[tid].hi : -1e30f;
            float jz0 = (s_j < ngrids) ? s_z[tid].hi : 1e30f, jz1 = (s_j < ngrids) ? s_z[tid].hi : -1e30f;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                ix0 = fminf(ix0, __shfl_xor_sync(0xffffffffu, ix0, off)); ix1 = fmaxf(ix1, __shfl_xor_sync(0xffffffffu, ix1, off));
                iy0 = fminf(iy0, __shfl_xor_sync(0xffffffffu, iy0, off)); iy1 = fmaxf(iy1, __shfl_xor_sync(0xffffffffu, iy1, off));
                iz0 = fminf(iz0, __shfl_xor_sync(0xffffffffu, iz0, off)); iz1 = fmaxf(iz1, __shfl_xor_sync(0xffffffffu, iz1, off));
                jx0 = fminf(jx0, __shfl_xor_sync(0xffffffffu, jx0, off)); jx1 = fmaxf(jx1, __shfl_xor_sync(0xffffffffu, jx1, off));
                jy0 = fminf(jy0, __shfl_xor_sync(0xffffffffu, jy0, off)); jy1 = fmaxf(jy1, __shfl_xor_sync(0xffffffffu, jy1, off));
                jz0 = fminf(jz0, __shfl_xor_sync(0xffffffffu, jz0, off)); jz1 = fmaxf(jz1, __shfl_xor_sync(0xffffffffu, jz1, off));
            }
            if (lane == 0) {
                jb32[warp_id][0] = jx0; jb32[warp_id][1] = jx1;
                jb32[warp_id][2] = jy0; jb32[warp_id][3] = jy1;
                jb32[warp_id][4] = jz0; jb32[warp_id][5] = jz1;
            }
            __syncthreads();
            ffloat E_tot = {0.0f, 0.0f}; float u_t = 0.0f, w_t = 0.0f;
            #pragma unroll
            for (int sub = 0; sub < 2; sub++) {
                const int col_base = sub * 32;
                float qdx = fmaxf(0.0f, fmaxf(ix0 - jb32[sub][1], jb32[sub][0] - ix1));
                float qdy = fmaxf(0.0f, fmaxf(iy0 - jb32[sub][3], jb32[sub][2] - iy1));
                float qdz = fmaxf(0.0f, fmaxf(iz0 - jb32[sub][5], jb32[sub][4] - iz1));
                if (PureFP32) {
                    float e_fp = 0.0f;
                    for (int s = 0; s < 32; s++) {
                        const int k = col_base + ((lane + s) & 31);
                        float dx = rx.hi - s_x[k].hi, dy = ry.hi - s_y[k].hi, dz = rz.hi - s_z[k].hi;
                        float r2 = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
                        float gi = fmaf(om_i.hi, r2, kp_i.hi), gj = fmaf(s_om[k].hi, r2, s_kp[k].hi);
                        float gs = gi + gj;
                        float inv = __fdividef(1.0f, gi * gj * gs);
                        float e_ij = s_rw[k].hi * inv;
                        e_fp += e_ij;
                        float u_ij = e_ij * (gs + gi) * gj * inv;
                        u_t += u_ij; w_t += u_ij * r2;
                        float e_ji = rw_i.hi * inv;
                        s_ej[warp_id][k].hi += e_ji;
                        float u_ji = e_ji * (gs + gj) * gi * inv;
                        s_uj[warp_id][k] += u_ji; s_wj[warp_id][k] += u_ji * r2;
                        __syncwarp();
                    }
                    ffloat se = two_sum(E_tot.hi, e_fp);
                    E_tot = {se.hi, E_tot.lo + se.lo};
                } else {
                    for (int s = 0; s < 32; s++) {
                        const int k = col_base + ((lane + s) & 31);
                        ffloat dx = ffloat_sub(rx, s_x[k]); ffloat dy = ffloat_sub(ry, s_y[k]); ffloat dz = ffloat_sub(rz, s_z[k]);
                        ffloat r2 = ffloat_add(ffloat_add(ffloat_mul(dx, dx), ffloat_mul(dy, dy)), ffloat_mul(dz, dz));
                        ffloat g_ij = ffloat_add(ffloat_mul(om_i, r2), kp_i);
                        ffloat g_ji = ffloat_add(ffloat_mul(s_om[k], r2), s_kp[k]);
                        ffloat g_sum = ffloat_add(g_ij, g_ji);
                        ffloat inv = ffloat_rcp(ffloat_mul(ffloat_mul(g_ij, g_ji), g_sum));
                        ffloat e_ij = ffloat_mul(s_rw[k], inv);
                        ffloat se = two_sum(E_tot.hi, e_ij.hi);
                        E_tot = {se.hi, E_tot.lo + se.lo + e_ij.lo};
                        float u_ij = e_ij.hi * (g_sum.hi + g_ij.hi) * g_ji.hi * inv.hi;
                        u_t += u_ij; w_t += u_ij * r2.hi;
                        ffloat e_ji = ffloat_mul(rw_i, inv);
                        ffloat cur = s_ej[warp_id][k];
                        ffloat sej = two_sum(cur.hi, e_ji.hi);
                        s_ej[warp_id][k] = {sej.hi, cur.lo + sej.lo + e_ji.lo};
                        float u_ji = e_ji.hi * (g_sum.hi + g_ji.hi) * g_ij.hi * inv.hi;
                        s_uj[warp_id][k] += u_ji; s_wj[warp_id][k] += u_ji * r2.hi;
                        __syncwarp();
                    }
                }
            }
            __syncthreads();
            if (active_i) {
                atomicAdd(&U[orig_i], (double)u_t * 1.5);
                atomicAdd(&W[orig_i], (double)w_t * 1.5);
                atomicAdd(&E[orig_i], -ffloat_to_double(E_tot) * 1.5);
            }
            if (s_j < ngrids) {
                int orig_j = sort_index[s_j];
                double uj = (double)s_uj[0][tid] + (double)s_uj[1][tid];
                double wj = (double)s_wj[0][tid] + (double)s_wj[1][tid];
                double ej = ffloat_to_double(s_ej[0][tid]) + ffloat_to_double(s_ej[1][tid]);
                atomicAdd(&U[orig_j], uj * 1.5);
                atomicAdd(&W[orig_j], wj * 1.5);
                atomicAdd(&E[orig_j], -ej * 1.5);
            }
            __syncthreads();
        }
    }
}

__host__
static inline size_t align256(size_t x)
{
    return (x + 255) & ~((size_t)255);
}

template <int M0, int M1, bool FP64Gram, bool BatchedSkeletonLoading, bool FF64MidField, bool PureFP32Near>
static int launch_vv10_kifmm_pipeline(
    double* U, double* W, double* E,
    const double* grid_coord, const double* rho_weight,
    const double* omega, const double* kappa,
    void* workspace, size_t workspace_nbytes, int ngrids, cudaStream_t stream,
    double rho_cutoff, float theta2_L1, float theta2_L2,
    float r2_min_L1, float r2_min_L2, double gram_matrix_regularization_eps
)
{
    static_assert(M0 > 0 && M0 <= 64, "M0 must be in (0, 64]");
    static_assert(M1 > 0 && M1 <= 4 * M0, "M1 must be in (0, 4*M0]");
    if (ngrids <= 0 || rho_cutoff < 0.0 || theta2_L1 <= 0.0f || theta2_L2 <= 0.0f ||
        r2_min_L1 <= 0.0f || r2_min_L2 <= 0.0f || gram_matrix_regularization_eps <= 0.0) {
        return -1;
    }

    size_t cub_sortpairs_scratch_nbytes = 0;
    cub::DeviceRadixSort::SortPairs(
        nullptr, cub_sortpairs_scratch_nbytes, (uint32_t*)nullptr, (uint32_t*)nullptr, (int*)nullptr, (int*)nullptr, ngrids, 0, 30, stream
    );
    const int n_64point_block = (ngrids + 63) >> 6;
    const int n_level1_block = n_64point_block;
    const int n_level2_block = (n_level1_block + 3) >> 2;
    size_t max_pairs = (size_t)ngrids * 4;
    size_t offset_sort_index = 0;
    size_t offset_boundingbox_64 = align256(offset_sort_index + (size_t)ngrids * sizeof(int));
    size_t offset_boundingbox_level1 = align256(offset_boundingbox_64 + (size_t)n_64point_block * 6 * sizeof(float));
    size_t offset_skeletons_level1 = align256(offset_boundingbox_level1 + (size_t)n_level1_block * 7 * sizeof(float));
    size_t offset_boundingbox_level2 = align256(offset_skeletons_level1 + (size_t)n_level1_block * M0 * 6 * sizeof(float));
    size_t offset_skeletons_level2 = align256(offset_boundingbox_level2 + (size_t)n_level2_block * 7 * sizeof(float));
    size_t offset_active_count = align256(offset_skeletons_level2 + (size_t)n_level2_block * M1 * 6 * sizeof(float));
    size_t offset_reusable_scratch = align256(offset_active_count + sizeof(int));
    size_t nbytes_for_sort = align256((size_t)ngrids * sizeof(uint32_t)) * 2 + align256((size_t)ngrids * sizeof(int)) + align256(cub_sortpairs_scratch_nbytes);
    size_t nbytes_for_eval = align256((size_t)ngrids * 6 * sizeof(float)) + align256(max_pairs * sizeof(int2));
    size_t required_nbytes = offset_reusable_scratch + (nbytes_for_sort > nbytes_for_eval ? nbytes_for_sort : nbytes_for_eval);
    if (workspace_nbytes < required_nbytes) {
        return -2;
    }

    char* buf = (char*)workspace;
    int* sort_index = (int*)(buf + offset_sort_index);
    float* boundingbox_64 = (float*)(buf + offset_boundingbox_64);
    float* boundingbox_level1 = (float*)(buf + offset_boundingbox_level1);
    float* skeletons_level1 = (float*)(buf + offset_skeletons_level1);
    float* boundingbox_level2 = (float*)(buf + offset_boundingbox_level2);
    float* skeletons_level2 = (float*)(buf + offset_skeletons_level2);
    int* active_count = (int*)(buf + offset_active_count);
    char* reusable_scratch = buf + offset_reusable_scratch;

    uint32_t* hilbert_keys_sort_input = (uint32_t*)reusable_scratch;
    uint32_t* hilbert_keys_sort_output = (uint32_t*)(reusable_scratch + align256((size_t)ngrids * sizeof(uint32_t)));
    int* index_before_sort = (int*)((char*)hilbert_keys_sort_output + align256((size_t)ngrids * sizeof(uint32_t)));
    void* cub_sortpairs_scratch = (void*)((char*)index_before_sort + align256((size_t)ngrids * sizeof(int)));

    int* global_boundingbox = active_count + 1; // fits in the 256-byte-aligned offset_active_count slot
    init_grid_bbox_and_count_kernel<<<1, 1, 0, stream>>>(active_count);
    int n_boundingbox_blocks = min((ngrids + 255) / 256, 256);
    compute_grid_bbox_kernel<<<n_boundingbox_blocks, 256, 0, stream>>>(
        grid_coord, rho_weight, global_boundingbox, rho_cutoff, ngrids
    );
    compute_hilbert30_sort_keys_kernel<<<(ngrids + 255) / 256, 256, 0, stream>>>(
        hilbert_keys_sort_input, index_before_sort, grid_coord, rho_weight, active_count, global_boundingbox, rho_cutoff, ngrids
    );
    int h_active_count = ngrids;
    cudaMemcpyAsync(&h_active_count, active_count, sizeof(int), cudaMemcpyDeviceToHost, stream);
    cub::DeviceRadixSort::SortPairs(
        cub_sortpairs_scratch, cub_sortpairs_scratch_nbytes, hilbert_keys_sort_input, hilbert_keys_sort_output, index_before_sort, sort_index, ngrids, 0, 30, stream
    );

    cudaStreamSynchronize(stream);
    const int n_active = max(1, min(h_active_count, ngrids));
    const int n_active_64point_block = (n_active + 63) >> 6;
    const int n_active_level1_block = n_active_64point_block;
    const int n_active_level2_block = (n_active_level1_block + 3) >> 2;

    float* sorted_x = (float*)reusable_scratch;
    float* sorted_y = sorted_x + ngrids;
    float* sorted_z = sorted_y + ngrids;
    float* sorted_omega = sorted_z + ngrids;
    float* sorted_kappa = sorted_omega + ngrids;
    float* sorted_rho_weight = sorted_kappa + ngrids;
    pack_sorted_grids_and_leaf_bboxes_kernel<<<n_active_64point_block, 64, 0, stream>>>(
        sorted_x, sorted_y, sorted_z, sorted_omega, sorted_kappa, sorted_rho_weight,
        boundingbox_64, sort_index, grid_coord, rho_weight, omega, kappa, n_active
    );

    build_level1_leaf_skeletons_kernel<M0, FP64Gram><<<n_active_level1_block, 64, 0, stream>>>(
        skeletons_level1, boundingbox_level1, sorted_x, sorted_y, sorted_z, sorted_omega, sorted_kappa, sorted_rho_weight,
        boundingbox_64, theta2_L1, r2_min_L1, gram_matrix_regularization_eps, n_active, n_active_level1_block
    );

    build_level2_parent_skeletons_kernel<M0, M1, FP64Gram><<<n_active_level2_block, 64, 0, stream>>>(
        skeletons_level2, boundingbox_level2, skeletons_level1, boundingbox_level1,
        sorted_x, sorted_y, sorted_z, sorted_omega, sorted_kappa, sorted_rho_weight,
        theta2_L2, r2_min_L2, gram_matrix_regularization_eps, n_active, n_active_level2_block, n_active_level1_block
    );

    int2* near_pairs = (int2*)(reusable_scratch + align256((size_t)ngrids * 6 * sizeof(float)));
    int* near_field_pair_count = (int*)(buf + offset_active_count);
    cudaMemsetAsync(near_field_pair_count, 0, sizeof(int), stream);
    build_near_field_pair_worklist_kernel<<<n_active_64point_block, 128, 0, stream>>>(
        near_pairs, near_field_pair_count, boundingbox_64, 1e-6f, n_active_64point_block, (int)max_pairs
    );

    if (n_active < ngrids) {
        cudaMemsetAsync(U, 0, (size_t)ngrids * sizeof(double), stream);
        cudaMemsetAsync(W, 0, (size_t)ngrids * sizeof(double), stream);
        cudaMemsetAsync(E, 0, (size_t)ngrids * sizeof(double), stream);
    }

    vv10_kifmm_far_field_kernel<M0, M1, BatchedSkeletonLoading, FF64MidField><<<n_active_64point_block, 64, 0, stream>>>(
        U, W, E, sorted_x, sorted_y, sorted_z, sorted_omega, sorted_kappa, sorted_rho_weight,
        boundingbox_64, skeletons_level1, boundingbox_level1, skeletons_level2, boundingbox_level2, sort_index,
        grid_coord, rho_weight, omega, kappa, 1e-6f, n_active, n_active_level2_block, n_active_level1_block
    );

    vv10_kifmm_near_field_worklist_kernel<PureFP32Near><<<2048, 64, 0, stream>>>(
        U, W, E, grid_coord, rho_weight, omega, kappa, near_pairs, near_field_pair_count, sort_index, n_active);

    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA Error of VXC_vv10nlc_fock_eval_UWE_emulated: %s\n", cudaGetErrorString(err));
        return 1;
    }
    return 0;
}

extern "C" {
__host__
size_t VXC_vv10nlc_fock_eval_UWE_emulated_workspace_bytes(int ngrids, int accuracy_level)
{
    int M0 = -1, M1 = -1;
    if (accuracy_level == 0) { M0 = 4; M1 = 4; }
    else if (accuracy_level == 1) { M0 = 12; M1 = 16; }
    else { M0 = 32; M1 = 40; }

    size_t cub_sortpairs_scratch_nbytes = 0;
    cub::DeviceRadixSort::SortPairs(
        nullptr, cub_sortpairs_scratch_nbytes, (uint32_t*)nullptr, (uint32_t*)nullptr, (int*)nullptr, (int*)nullptr, ngrids, 0, 30, 0
    );
    const int n_64point_block = (ngrids + 63) >> 6;
    const int n_level1_block = n_64point_block;
    const int n_level2_block = (n_level1_block + 3) >> 2;
    size_t max_pairs = (size_t)ngrids * 4;
    size_t offset_sort_index = 0;
    size_t offset_boundingbox_64 = align256(offset_sort_index + (size_t)ngrids * sizeof(int));
    size_t offset_boundingbox_level1 = align256(offset_boundingbox_64 + (size_t)n_64point_block * 6 * sizeof(float));
    size_t offset_skeletons_level1 = align256(offset_boundingbox_level1 + (size_t)n_level1_block * 7 * sizeof(float));
    size_t offset_boundingbox_level2 = align256(offset_skeletons_level1 + (size_t)n_level1_block * M0 * 6 * sizeof(float));
    size_t offset_skeletons_level2 = align256(offset_boundingbox_level2 + (size_t)n_level2_block * 7 * sizeof(float));
    size_t offset_active_count = align256(offset_skeletons_level2 + (size_t)n_level2_block * M1 * 6 * sizeof(float));
    size_t offset_reusable_scratch = align256(offset_active_count + sizeof(int));
    size_t nbytes_for_sort = align256((size_t)ngrids * sizeof(uint32_t)) * 2 + align256((size_t)ngrids * sizeof(int)) + align256(cub_sortpairs_scratch_nbytes);
    size_t nbytes_for_eval = align256((size_t)ngrids * 6 * sizeof(float)) + align256(max_pairs * sizeof(int2));
    return offset_reusable_scratch + (nbytes_for_sort > nbytes_for_eval ? nbytes_for_sort : nbytes_for_eval);
}

__host__
int VXC_vv10nlc_fock_eval_UWE_emulated(
    double* U, double* W, double* E,
    const double* grid_coord, const double* rho_weight,
    const double* omega, const double* kappa,
    void* workspace, size_t workspace_nbytes, int ngrids, int accuracy_level, cudaStream_t stream
)
{
    if (ngrids <= 0)
        return 0;
    if (accuracy_level == 0) {
        return launch_vv10_kifmm_pipeline<4, 4, false, true, false, true>(
            U, W, E, grid_coord, rho_weight, omega, kappa, workspace, workspace_nbytes, ngrids, stream,
            1e-7, 1.5f, 1.5f, 4.0f, 4.0f, 1e-11);
    } else if (accuracy_level == 1) {
        return launch_vv10_kifmm_pipeline<12, 16, false, false, false, true>(
            U, W, E, grid_coord, rho_weight, omega, kappa, workspace, workspace_nbytes, ngrids, stream,
            1e-10, 4.0f, 4.0f, 16.0f, 16.0f, 1e-11);
    } else if (accuracy_level == 2) {
        return launch_vv10_kifmm_pipeline<32, 40, true, false, true, false>(
            U, W, E, grid_coord, rho_weight, omega, kappa, workspace, workspace_nbytes, ngrids, stream,
            1e-14, 32.0f, 36.0f, 72.25f, 64.0f, 1e-13);
    } else {
        printf("accuracy_level %d not supported\n", accuracy_level);
        return 3;
    }
}

} // extern "C"
