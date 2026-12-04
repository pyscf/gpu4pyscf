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

__device__ __forceinline__ void lower_triangle_index_to_rc(int idx, int& r, int& c) {
    int rr = (int)(sqrtf((float)(8 * idx + 1)) - 1.0f) >> 1;
    while ((rr + 1) * (rr + 2) <= 2 * idx) rr++;
    while (rr * (rr + 1) > 2 * idx) rr--;
    r = rr;
    c = idx - ((rr * (rr + 1)) >> 1);
}

__device__ __forceinline__ uint32_t encode_hilbert3d_10bit(uint32_t x, uint32_t y, uint32_t z) {
    uint32_t X[3] = {x, y, z};
    uint32_t M = 1u << 9;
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
    for (int i = 1; i < 3; i++) X[i] ^= X[i - 1];
    uint32_t t = 0;
    for (uint32_t Q = M; Q > 1; Q >>= 1) {
        if (X[2] & Q) t ^= (Q - 1);
    }
    for (int i = 0; i < 3; i++) X[i] ^= t;
    uint32_t h = 0;
    #pragma unroll
    for (int b = 9; b >= 0; b--) {
        h = (h << 3) | (((X[0] >> b) & 1u) << 2) | (((X[1] >> b) & 1u) << 1) | ((X[2] >> b) & 1u);
    }
    return h;
}

__global__ void compute_hilbert30_sort_keys_kernel(
    uint32_t* __restrict__ keys, int* __restrict__ indices,
    const double* __restrict__ grid_coord, const double* __restrict__ rho_weight,
    int* __restrict__ active_count, const double rho_cutoff, const int ngrids)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ngrids) return;
    indices[i] = i;
    if (fabs(rho_weight[i]) < rho_cutoff) {
        keys[i] = 0x3FFFFFFFu;
        return;
    }
    atomicAdd(active_count, 1);
    float x = fminf(fmaxf(((float)grid_coord[i * 3 + 0] + 64.0f) * (1023.0f / 128.0f), 0.0f), 1023.0f);
    float y = fminf(fmaxf(((float)grid_coord[i * 3 + 1] + 64.0f) * (1023.0f / 128.0f), 0.0f), 1023.0f);
    float z = fminf(fmaxf(((float)grid_coord[i * 3 + 2] + 64.0f) * (1023.0f / 128.0f), 0.0f), 1023.0f);
    uint32_t h = encode_hilbert3d_10bit((uint32_t)x, (uint32_t)y, (uint32_t)z);
    keys[i] = (h == 0x3FFFFFFFu) ? 0x3FFFFFFEu : h;
}

__global__ void pack_sorted_grids_and_leaf_bboxes_kernel(
    float* __restrict__ px, float* __restrict__ py, float* __restrict__ pz,
    float* __restrict__ pom, float* __restrict__ pkp, float* __restrict__ prw,
    float* __restrict__ bbox64, const int* __restrict__ perm,
    const double* __restrict__ grid_coord, const double* __restrict__ rho_weight,
    const double* __restrict__ omega, const double* __restrict__ kappa,
    const int ngrids)
{
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int s_idx = b * 64 + tid;
    __shared__ float s_minx[64], s_maxx[64], s_miny[64], s_maxy[64], s_minz[64], s_maxz[64];
    if (s_idx < ngrids) {
        int orig = perm[s_idx];
        float x = (float)grid_coord[orig * 3 + 0];
        float y = (float)grid_coord[orig * 3 + 1];
        float z = (float)grid_coord[orig * 3 + 2];
        px[s_idx] = x; py[s_idx] = y; pz[s_idx] = z;
        pom[s_idx] = (float)omega[orig];
        pkp[s_idx] = (float)kappa[orig];
        prw[s_idx] = (float)rho_weight[orig];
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
        bbox64[b * 6 + 0] = s_minx[0]; bbox64[b * 6 + 1] = s_maxx[0];
        bbox64[b * 6 + 2] = s_miny[0]; bbox64[b * 6 + 3] = s_maxy[0];
        bbox64[b * 6 + 4] = s_minz[0]; bbox64[b * 6 + 5] = s_maxz[0];
    }
}

// Level-1 P2M: B0=64 -> M0 skeletons via 4D FPS
template <int M0, bool FP64Gram>
__global__ void build_level1_leaf_skeletons_kernel(
    float* __restrict__ skel1, float* __restrict__ bbox1,
    const float* __restrict__ px, const float* __restrict__ py, const float* __restrict__ pz,
    const float* __restrict__ pom, const float* __restrict__ pkp, const float* __restrict__ prw,
    const float* __restrict__ bbox64, const float theta2, const float r2_min,
    const double reg_eps, const int ngrids, const int nblk1)
{
    constexpr int NUM_LOWER_TRI = (M0 * (M0 + 1)) / 2;
    constexpr int NUM_GRAM_REGS = (NUM_LOWER_TRI + 63) / 64;
    const int b = blockIdx.x;
    if (b >= nblk1) return;
    const int tid = threadIdx.x;
    const int start = b * 64;
    const int cnt = min(64, ngrids - start);

    float cx0 = bbox64[b * 6 + 0], cx1 = bbox64[b * 6 + 1];
    float cy0 = bbox64[b * 6 + 2], cy1 = bbox64[b * 6 + 3];
    float cz0 = bbox64[b * 6 + 4], cz1 = bbox64[b * 6 + 5];
    float dx_d = cx1 - cx0, dy_d = cy1 - cy0, dz_d = cz1 - cz0;
    float diam2 = dx_d * dx_d + dy_d * dy_d + dz_d * dz_d;
    float far_r2 = fmaxf(theta2 * diam2, r2_min);

    if (tid == 0) {
        bbox1[b * 7 + 0] = cx0; bbox1[b * 7 + 1] = cx1;
        bbox1[b * 7 + 2] = cy0; bbox1[b * 7 + 3] = cy1;
        bbox1[b * 7 + 4] = cz0; bbox1[b * 7 + 5] = cz1;
        bbox1[b * 7 + 6] = (cnt >= 64) ? far_r2 : 1e30f;
    }
    if (cnt < 64) return;

    __shared__ float bx[64], by[64], bz[64], blog[64], bdist[64];
    __shared__ int s_best_idx[64];
    __shared__ float s_best_val[64];
    bx[tid] = px[start + tid]; by[tid] = py[start + tid]; bz[tid] = pz[start + tid];
    blog[tid] = 0.75f * log2f(fmaxf(pom[start + tid], 1e-6f));
    bdist[tid] = 1e30f;
    __syncthreads();

    __shared__ float sx[M0], sy[M0], sz[M0], som[M0], skp[M0];
    int pick = 0;
    for (int m = 0; m < M0; m++) {
        if (tid == 0) {
            int sk_idx = start + pick;
            sx[m] = px[sk_idx]; sy[m] = py[sk_idx]; sz[m] = pz[sk_idx];
            som[m] = pom[sk_idx]; skp[m] = pkp[sk_idx];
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
        if (idx < NUM_LOWER_TRI) lower_triangle_index_to_rc(idx, gram_row[m], gram_col[m]); else { gram_row[m] = 0; gram_col[m] = 0; }
    }
    if (tid < M0) rhs_b[tid] = 0.0;
    __syncthreads();

    int stride_p = max(1, ngrids / 256);
    int found = 0;
    for (int p_try = 0; p_try < 256 && found < 128; p_try++) {
        int p_idx = (int)(((long long)p_try * stride_p + (long long)start * 17) % ngrids);
        float p_x = px[p_idx], p_y = py[p_idx], p_z = pz[p_idx];
        float dx0 = fmaxf(0.0f, fmaxf(cx0 - p_x, p_x - cx1));
        float dy0 = fmaxf(0.0f, fmaxf(cy0 - p_y, p_y - cy1));
        float dz0 = fmaxf(0.0f, fmaxf(cz0 - p_z, p_z - cz1));
        if (dx0 * dx0 + dy0 * dy0 + dz0 * dz0 < far_r2) continue;
        found++;

        float p_om = pom[p_idx], p_kp = pkp[p_idx], p_rw = fabsf(prw[p_idx]);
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
            double gik = (double)p_om * rk2 + (double)p_kp, gjk = (double)pom[start + tid] * rk2 + (double)pkp[start + tid];
            ak = 1.0 / (gik * gjk * (gik + gjk));
        } else {
            float dkx = p_x - bx[tid], dky = p_y - by[tid], dkz = p_z - bz[tid];
            float rk2 = dkx * dkx + dky * dky + dkz * dkz;
            float gik = fmaf(p_om, rk2, p_kp), gjk = fmaf(pom[start + tid], rk2, pkp[start + tid]);
            ak = (double)__fdividef(1.0f, gik * gjk * (gik + gjk));
        }
        __shared__ double s_red1[64], s_red2[64];
        s_red1[tid] = ak * (double)prw[start + tid];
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

    if (found < M0) { if (tid == 0) bbox1[b * 7 + 6] = 1e30f; return; }

    #pragma unroll
    for (int m = 0; m < NUM_GRAM_REGS; m++) {
        if (tid + m * 64 < NUM_LOWER_TRI) G[gram_row[m]][gram_col[m]] = FP64Gram ? g_d[m] : ffloat_to_double(g_f[m]);
    }
    __syncthreads();
    __shared__ double s_reg;
    if (tid == 0) {
        double max_diag = 0.0;
        for (int i = 0; i < M0; i++) max_diag = fmax(max_diag, G[i][i]);
        s_reg = max_diag * reg_eps + 1e-30;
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
        skel1[base + 0] = sx[tid]; skel1[base + 1] = sy[tid]; skel1[base + 2] = sz[tid];
        skel1[base + 3] = som[tid]; skel1[base + 4] = skp[tid]; skel1[base + 5] = (float)rhs_b[tid];
    }
}

// Level-2 True M2M: 4 x M0 child skeletons -> M1 parent skeletons via 4D FPS
template <int M0, int M1, bool FP64Gram>
__global__ void build_level2_parent_skeletons_kernel(
    float* __restrict__ skel2, float* __restrict__ bbox2,
    const float* __restrict__ skel1, const float* __restrict__ bbox1,
    const float* __restrict__ px, const float* __restrict__ py, const float* __restrict__ pz,
    const float* __restrict__ pom, const float* __restrict__ pkp, const float* __restrict__ prw,
    const float theta2, const float r2_min, const double reg_eps,
    const int ngrids, const int nblk2, const int nblk1)
{
    constexpr int NUM_CHILD_SKELS = 4 * M0;
    constexpr int NUM_LOWER_TRI = (M1 * (M1 + 1)) / 2;
    constexpr int NUM_GRAM_REGS = (NUM_LOWER_TRI + 63) / 64;
    const int p = blockIdx.x;
    if (p >= nblk2) return;
    const int tid = threadIdx.x;
    const int c0 = p * 4;
    const int c1 = min(c0 + 4, nblk1);
    const int n_ch = c1 - c0;

    float cx0 = 1e30f, cx1 = -1e30f, cy0 = 1e30f, cy1 = -1e30f, cz0 = 1e30f, cz1 = -1e30f;
    bool all_valid = (n_ch == 4);
    for (int c = c0; c < c1; c++) {
        cx0 = fminf(cx0, bbox1[c * 7 + 0]); cx1 = fmaxf(cx1, bbox1[c * 7 + 1]);
        cy0 = fminf(cy0, bbox1[c * 7 + 2]); cy1 = fmaxf(cy1, bbox1[c * 7 + 3]);
        cz0 = fminf(cz0, bbox1[c * 7 + 4]); cz1 = fmaxf(cz1, bbox1[c * 7 + 5]);
        if (bbox1[c * 7 + 6] > 1e20f) all_valid = false;
    }
    float dx_d = cx1 - cx0, dy_d = cy1 - cy0, dz_d = cz1 - cz0;
    float diam2 = dx_d * dx_d + dy_d * dy_d + dz_d * dz_d;
    float far_r2 = fmaxf(theta2 * diam2, r2_min);
    if (tid == 0) {
        bbox2[p * 7 + 0] = cx0; bbox2[p * 7 + 1] = cx1;
        bbox2[p * 7 + 2] = cy0; bbox2[p * 7 + 3] = cy1;
        bbox2[p * 7 + 4] = cz0; bbox2[p * 7 + 5] = cz1;
        bbox2[p * 7 + 6] = all_valid ? far_r2 : 1e30f;
    }
    if (!all_valid) return;

    __shared__ float bx[NUM_CHILD_SKELS], by[NUM_CHILD_SKELS], bz[NUM_CHILD_SKELS], bom[NUM_CHILD_SKELS], bkp[NUM_CHILD_SKELS], brw[NUM_CHILD_SKELS], blog[NUM_CHILD_SKELS], bdist[NUM_CHILD_SKELS];
    __shared__ int s_best_idx[64];
    __shared__ float s_best_val[64];
    for (int k = tid; k < NUM_CHILD_SKELS; k += 64) {
        int cb = ((c0 + (k / M0)) * M0 + (k % M0)) * 6;
        bx[k] = skel1[cb + 0]; by[k] = skel1[cb + 1]; bz[k] = skel1[cb + 2];
        bom[k] = skel1[cb + 3]; bkp[k] = skel1[cb + 4]; brw[k] = skel1[cb + 5];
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
        if (idx < NUM_LOWER_TRI) lower_triangle_index_to_rc(idx, gram_row[m], gram_col[m]); else { gram_row[m] = 0; gram_col[m] = 0; }
    }
    if (tid < M1) rhs_b[tid] = 0.0;
    __syncthreads();

    int stride_p = max(1, ngrids / 256);
    int found = 0;
    for (int p_try = 0; p_try < 256 && found < 128; p_try++) {
        int p_idx = (int)(((long long)p_try * stride_p + (long long)p * 53) % ngrids);
        float p_x = px[p_idx], p_y = py[p_idx], p_z = pz[p_idx];
        float dx0 = fmaxf(0.0f, fmaxf(cx0 - p_x, p_x - cx1));
        float dy0 = fmaxf(0.0f, fmaxf(cy0 - p_y, p_y - cy1));
        float dz0 = fmaxf(0.0f, fmaxf(cz0 - p_z, p_z - cz1));
        if (dx0 * dx0 + dy0 * dy0 + dz0 * dz0 < far_r2) continue;
        found++;

        float p_om = pom[p_idx], p_kp = pkp[p_idx], p_rw = fabsf(prw[p_idx]);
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

    if (found < M1) { if (tid == 0) bbox2[p * 7 + 6] = 1e30f; return; }

    #pragma unroll
    for (int m = 0; m < NUM_GRAM_REGS; m++) {
        if (tid + m * 64 < NUM_LOWER_TRI) G[gram_row[m]][gram_col[m]] = FP64Gram ? g_d[m] : ffloat_to_double(g_f[m]);
    }
    __syncthreads();
    __shared__ double s_reg;
    if (tid == 0) {
        double max_diag = 0.0;
        for (int i = 0; i < M1; i++) max_diag = fmax(max_diag, G[i][i]);
        s_reg = max_diag * reg_eps + 1e-30;
    }
    __syncthreads();
    if (tid < M1) G[tid][tid] += s_reg;
    __syncthreads();
    for (int j = 0; j < M1; j++) {
        if (tid == 0) {
            double sum = G[j][j];
            for (int k = 0; k < j; k++) sum -= G[j][k] * G[j][k];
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
            for (int k = 0; k < i; k++) s_v -= G[i][k] * rhs_b[k];
            rhs_b[i] = s_v / G[i][i];
        }
        for (int i = M1 - 1; i >= 0; i--) {
            double s_v = rhs_b[i];
            for (int k = i + 1; k < M1; k++) s_v -= G[k][i] * rhs_b[k];
            rhs_b[i] = s_v / G[i][i];
        }
    }
    __syncthreads();

    if (tid < M1) {
        int base = (p * M1 + tid) * 6;
        skel2[base + 0] = sx[tid]; skel2[base + 1] = sy[tid]; skel2[base + 2] = sz[tid];
        skel2[base + 3] = som[tid]; skel2[base + 4] = skp[tid]; skel2[base + 5] = (float)rhs_b[tid];
    }
}

__global__ void build_near_field_pair_worklist_kernel(
    int2* __restrict__ near_pairs, int* __restrict__ near_count,
    const float* __restrict__ bbox64, const float rcut2, const int ntiles, const int max_pairs)
{
    const int bi = blockIdx.x;
    if (bi >= ntiles) return;
    const float bix0 = bbox64[bi * 6 + 0], bix1 = bbox64[bi * 6 + 1];
    const float biy0 = bbox64[bi * 6 + 2], biy1 = bbox64[bi * 6 + 3];
    const float biz0 = bbox64[bi * 6 + 4], biz1 = bbox64[bi * 6 + 5];
    for (int bj = bi + threadIdx.x; bj < ntiles; bj += blockDim.x) {
        if (bj == bi) {
            int idx = atomicAdd(near_count, 1);
            if (idx < max_pairs) near_pairs[idx] = make_int2(bi, bj);
        } else {
            float dx = fmaxf(0.0f, fmaxf(bix0 - bbox64[bj * 6 + 1], bbox64[bj * 6 + 0] - bix1));
            float dy = fmaxf(0.0f, fmaxf(biy0 - bbox64[bj * 6 + 3], bbox64[bj * 6 + 2] - biy1));
            float dz = fmaxf(0.0f, fmaxf(biz0 - bbox64[bj * 6 + 5], bbox64[bj * 6 + 4] - biz1));
            if (dx * dx + dy * dy + dz * dz < rcut2) {
                int idx = atomicAdd(near_count, 1);
                if (idx < max_pairs) near_pairs[idx] = make_int2(bi, bj);
            }
        }
    }
}

template <int K, typename AccT>
__device__ __forceinline__ void evaluate_far_tile_fp32(
    float rx, float ry, float rz, float om_i, float kp_i,
    const float* __restrict__ s_x, const float* __restrict__ s_y, const float* __restrict__ s_z,
    const float* __restrict__ s_om, const float* __restrict__ s_kp, const float* __restrict__ s_rw,
    AccT& U_tot, AccT& W_tot, AccT& E_tot)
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
    double& U_tot, double& W_tot, double& E_tot)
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

template <int M0, int M1, bool Batch64, bool SelectiveFF64>
__global__ __launch_bounds__(64, 8)
void vv10_kifmm_far_field_kernel(
    double* __restrict__ U, double* __restrict__ W, double* __restrict__ E,
    const float* __restrict__ px, const float* __restrict__ py, const float* __restrict__ pz,
    const float* __restrict__ pom, const float* __restrict__ pkp, const float* __restrict__ prw,
    const float* __restrict__ bbox64,
    const float* __restrict__ skel1, const float* __restrict__ bbox1,
    const float* __restrict__ skel2, const float* __restrict__ bbox2,
    const int* __restrict__ perm,
    const double* __restrict__ grid_coord, const double* __restrict__ rho_weight,
    const double* __restrict__ omega, const double* __restrict__ kappa,
    const float rcut2, const int ngrids, const int nblk2, const int nblk1)
{
    const int bi = blockIdx.x;
    const int tid = threadIdx.x;
    const int s_i = bi * 64 + tid;
    const bool active = (s_i < ngrids);

    __shared__ float s_x[64], s_y[64], s_z[64], s_om[64], s_kp[64], s_rw[64];
    __shared__ ffloat sf_x[SelectiveFF64 ? 64 : 1], sf_y[SelectiveFF64 ? 64 : 1], sf_z[SelectiveFF64 ? 64 : 1];
    __shared__ ffloat sf_om[SelectiveFF64 ? 64 : 1], sf_kp[SelectiveFF64 ? 64 : 1], sf_rw[SelectiveFF64 ? 64 : 1];

    float rx = 0.0f, ry = 0.0f, rz = 0.0f, om_i = 1.0f, kp_i = 1.0f;
    ffloat rxf = {0, 0}, ryf = {0, 0}, rzf = {0, 0}, omf = {1, 0}, kpf = {1, 0};
    if (active) {
        if constexpr (SelectiveFF64) {
            int oi = perm[s_i];
            rxf = double_to_ffloat(grid_coord[oi * 3 + 0]); ryf = double_to_ffloat(grid_coord[oi * 3 + 1]); rzf = double_to_ffloat(grid_coord[oi * 3 + 2]);
            omf = double_to_ffloat(omega[oi]); kpf = double_to_ffloat(kappa[oi]);
            rx = rxf.hi; ry = ryf.hi; rz = rzf.hi; om_i = omf.hi; kp_i = kpf.hi;
        } else {
            rx = px[s_i]; ry = py[s_i]; rz = pz[s_i]; om_i = pom[s_i]; kp_i = pkp[s_i];
        }
    }

    const float bix0 = bbox64[bi * 6 + 0], bix1 = bbox64[bi * 6 + 1];
    const float biy0 = bbox64[bi * 6 + 2], biy1 = bbox64[bi * 6 + 3];
    const float biz0 = bbox64[bi * 6 + 4], biz1 = bbox64[bi * 6 + 5];

    using AccT = typename std::conditional<Batch64, float, double>::type;
    AccT U_tot = 0, W_tot = 0, E_tot = 0;

    int l2_block_queue[16], l1_block_queue[16];
    int num_queued_l2 = 0, num_queued_l1 = 0;

    for (int p = 0; p < nblk2; p++) {
        float pdx = fmaxf(0.0f, fmaxf(bix0 - bbox2[p * 7 + 1], bbox2[p * 7 + 0] - bix1));
        float pdy = fmaxf(0.0f, fmaxf(biy0 - bbox2[p * 7 + 3], bbox2[p * 7 + 2] - biy1));
        float pdz = fmaxf(0.0f, fmaxf(biz0 - bbox2[p * 7 + 5], bbox2[p * 7 + 4] - biz1));
        if (pdx * pdx + pdy * pdy + pdz * pdz >= bbox2[p * 7 + 6]) {
            if constexpr (Batch64 && M1 == 4) {
                l2_block_queue[num_queued_l2++] = p;
                if (num_queued_l2 == 16) {
                    int pb = l2_block_queue[tid >> 2];
                    int base = (pb * 4 + (tid & 3)) * 6;
                    s_x[tid] = skel2[base + 0]; s_y[tid] = skel2[base + 1]; s_z[tid] = skel2[base + 2];
                    s_om[tid] = skel2[base + 3]; s_kp[tid] = skel2[base + 4]; s_rw[tid] = skel2[base + 5];
                    __syncthreads();
                    evaluate_far_tile_fp32<64>(rx, ry, rz, om_i, kp_i, s_x, s_y, s_z, s_om, s_kp, s_rw, U_tot, W_tot, E_tot);
                    __syncthreads();
                    num_queued_l2 = 0;
                }
            } else {
                if (tid < M1) {
                    int base = (p * M1 + tid) * 6;
                    s_x[tid] = skel2[base + 0]; s_y[tid] = skel2[base + 1]; s_z[tid] = skel2[base + 2];
                    s_om[tid] = skel2[base + 3]; s_kp[tid] = skel2[base + 4]; s_rw[tid] = skel2[base + 5];
                }
                __syncthreads();
                evaluate_far_tile_fp32<M1>(rx, ry, rz, om_i, kp_i, s_x, s_y, s_z, s_om, s_kp, s_rw, U_tot, W_tot, E_tot);
                __syncthreads();
            }
        } else {
            int c0 = p * 4, c1 = min(c0 + 4, nblk1);
            for (int b = c0; b < c1; b++) {
                float dx0 = fmaxf(0.0f, fmaxf(bix0 - bbox1[b * 7 + 1], bbox1[b * 7 + 0] - bix1));
                float dy0 = fmaxf(0.0f, fmaxf(biy0 - bbox1[b * 7 + 3], bbox1[b * 7 + 2] - biy1));
                float dz0 = fmaxf(0.0f, fmaxf(biz0 - bbox1[b * 7 + 5], bbox1[b * 7 + 4] - biz1));
                float min_r2 = dx0 * dx0 + dy0 * dy0 + dz0 * dz0;
                if (min_r2 >= bbox1[b * 7 + 6]) {
                    if constexpr (Batch64 && M0 == 4) {
                        l1_block_queue[num_queued_l1++] = b;
                        if (num_queued_l1 == 16) {
                            int bb = l1_block_queue[tid >> 2];
                            int base = (bb * 4 + (tid & 3)) * 6;
                            s_x[tid] = skel1[base + 0]; s_y[tid] = skel1[base + 1]; s_z[tid] = skel1[base + 2];
                            s_om[tid] = skel1[base + 3]; s_kp[tid] = skel1[base + 4]; s_rw[tid] = skel1[base + 5];
                            __syncthreads();
                            evaluate_far_tile_fp32<64>(rx, ry, rz, om_i, kp_i, s_x, s_y, s_z, s_om, s_kp, s_rw, U_tot, W_tot, E_tot);
                            __syncthreads();
                            num_queued_l1 = 0;
                        }
                    } else {
                        if (tid < M0) {
                            int base = (b * M0 + tid) * 6;
                            s_x[tid] = skel1[base + 0]; s_y[tid] = skel1[base + 1]; s_z[tid] = skel1[base + 2];
                            s_om[tid] = skel1[base + 3]; s_kp[tid] = skel1[base + 4]; s_rw[tid] = skel1[base + 5];
                        }
                        __syncthreads();
                        evaluate_far_tile_fp32<M0>(rx, ry, rz, om_i, kp_i, s_x, s_y, s_z, s_om, s_kp, s_rw, U_tot, W_tot, E_tot);
                        __syncthreads();
                    }
                } else {
                    if (bi == b || min_r2 < rcut2) continue;
                    int s_j = b * 64 + tid;
                    if constexpr (SelectiveFF64) {
                        if (min_r2 < 25.0f) {
                            if (s_j < ngrids) {
                                int oj = perm[s_j];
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
                        s_x[tid] = px[s_j]; s_y[tid] = py[s_j]; s_z[tid] = pz[s_j];
                        s_om[tid] = pom[s_j]; s_kp[tid] = pkp[s_j]; s_rw[tid] = prw[s_j];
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

    if constexpr (Batch64 && M0 == 4) {
        if (num_queued_l1 > 0) {
            if (tid < num_queued_l1 * 4) {
                int bb = l1_block_queue[tid >> 2];
                int base = (bb * 4 + (tid & 3)) * 6;
                s_x[tid] = skel1[base + 0]; s_y[tid] = skel1[base + 1]; s_z[tid] = skel1[base + 2];
                s_om[tid] = skel1[base + 3]; s_kp[tid] = skel1[base + 4]; s_rw[tid] = skel1[base + 5];
            } else {
                s_x[tid] = 0.0f; s_y[tid] = 0.0f; s_z[tid] = 0.0f;
                s_om[tid] = 1.0f; s_kp[tid] = 1.0f; s_rw[tid] = 0.0f;
            }
            __syncthreads();
            evaluate_far_tile_fp32<64>(rx, ry, rz, om_i, kp_i, s_x, s_y, s_z, s_om, s_kp, s_rw, U_tot, W_tot, E_tot);
            __syncthreads();
        }
    }
    if constexpr (Batch64 && M1 == 4) {
        if (num_queued_l2 > 0) {
            if (tid < num_queued_l2 * 4) {
                int pb = l2_block_queue[tid >> 2];
                int base = (pb * 4 + (tid & 3)) * 6;
                s_x[tid] = skel2[base + 0]; s_y[tid] = skel2[base + 1]; s_z[tid] = skel2[base + 2];
                s_om[tid] = skel2[base + 3]; s_kp[tid] = skel2[base + 4]; s_rw[tid] = skel2[base + 5];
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
        int orig_i = perm[s_i];
        U[orig_i] = (double)U_tot * 1.5; W[orig_i] = (double)W_tot * 1.5; E[orig_i] = -(double)E_tot * 1.5;
    }
}

template <bool PureFP32>
__global__ void vv10_kifmm_near_field_worklist_kernel(
    double* __restrict__ U, double* __restrict__ W, double* __restrict__ E,
    const double* __restrict__ grid_coord, const double* __restrict__ rho_weight,
    const double* __restrict__ omega, const double* __restrict__ kappa,
    const int2* __restrict__ near_pairs, const int* __restrict__ near_count,
    const int* __restrict__ perm, const int ngrids)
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
        const int orig_i = active_i ? perm[s_i] : 0;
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
            int orig_j = perm[s_j];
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
                int orig_j = perm[s_j];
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

static inline size_t align256(size_t x) {
    return (x + 255) & ~((size_t)255);
}

template <int M0, int M1, bool FP64Gram, bool Batch64, bool SelectiveFF64, bool PureFP32Near>
static int launch_vv10_kifmm_pipeline(
    double* U, double* W, double* E,
    const double* grid_coord, const double* rho_weight,
    const double* omega, const double* kappa,
    void* workspace, size_t workspace_nbytes, int ngrids, cudaStream_t stream,
    double rho_cutoff, float theta2_L1, float theta2_L2,
    float r2_min_L1, float r2_min_L2, double reg_eps)
{
    static_assert(M0 > 0 && M0 <= 64, "M0 must be in (0, 64]");
    static_assert(M1 > 0 && M1 <= 4 * M0, "M1 must be in (0, 4*M0]");
    if (ngrids <= 0 || rho_cutoff < 0.0 || theta2_L1 <= 0.0f || theta2_L2 <= 0.0f ||
        r2_min_L1 <= 0.0f || r2_min_L2 <= 0.0f || reg_eps <= 0.0) {
        return -1;
    }

    size_t cub_temp_bytes = 0;
    cub::DeviceRadixSort::SortPairs(nullptr, cub_temp_bytes, (uint32_t*)nullptr, (uint32_t*)nullptr, (int*)nullptr, (int*)nullptr, ngrids, 0, 30, stream);
    const int ntiles = (ngrids + 63) >> 6;
    const int nblk1  = ntiles;
    const int nblk2  = (nblk1 + 3) >> 2;
    size_t max_pairs  = (size_t)ngrids * 4;
    size_t off_perm   = 0;
    size_t off_bb64   = align256(off_perm + (size_t)ngrids * sizeof(int));
    size_t off_bb1    = align256(off_bb64 + (size_t)ntiles * 6 * sizeof(float));
    size_t off_sk1    = align256(off_bb1  + (size_t)nblk1 * 7 * sizeof(float));
    size_t off_bb2    = align256(off_sk1  + (size_t)nblk1 * M0 * 6 * sizeof(float));
    size_t off_sk2    = align256(off_bb2  + (size_t)nblk2 * 7 * sizeof(float));
    size_t off_cnt    = align256(off_sk2  + (size_t)nblk2 * M1 * 6 * sizeof(float));
    size_t off_region = align256(off_cnt  + sizeof(int));
    size_t need_sort  = align256((size_t)ngrids * sizeof(uint32_t)) * 2 + align256((size_t)ngrids * sizeof(int)) + align256(cub_temp_bytes);
    size_t need_eval  = align256((size_t)ngrids * 6 * sizeof(float)) + align256(max_pairs * sizeof(int2));
    size_t required_nbytes = off_region + (need_sort > need_eval ? need_sort : need_eval);
    if (workspace_nbytes < required_nbytes) {
        return -2;
    }

    char* buf = (char*)workspace;
    int* perm         = (int*)(buf + off_perm);
    float* bbox64     = (float*)(buf + off_bb64);
    float* bbox1      = (float*)(buf + off_bb1);
    float* skel1      = (float*)(buf + off_sk1);
    float* bbox2      = (float*)(buf + off_bb2);
    float* skel2      = (float*)(buf + off_sk2);
    int* near_count   = (int*)(buf + off_cnt);
    char* reg         = buf + off_region;

    uint32_t* keys_in  = (uint32_t*)reg;
    uint32_t* keys_out = (uint32_t*)(reg + align256((size_t)ngrids * sizeof(uint32_t)));
    int* vals_in       = (int*)((char*)keys_out + align256((size_t)ngrids * sizeof(uint32_t)));
    void* cub_temp     = (void*)((char*)vals_in + align256((size_t)ngrids * sizeof(int)));

    cudaMemsetAsync(near_count, 0, sizeof(int), stream);
    compute_hilbert30_sort_keys_kernel<<<(ngrids + 255) / 256, 256, 0, stream>>>(
        keys_in, vals_in, grid_coord, rho_weight, near_count, rho_cutoff, ngrids);
    int h_active = ngrids;
    cudaMemcpyAsync(&h_active, near_count, sizeof(int), cudaMemcpyDeviceToHost, stream);
    cub::DeviceRadixSort::SortPairs(cub_temp, cub_temp_bytes, keys_in, keys_out, vals_in, perm, ngrids, 0, 30, stream);

    cudaStreamSynchronize(stream);
    const int n_src = max(1, min(h_active, ngrids));
    const int ntiles_src = (n_src + 63) >> 6;
    const int nblk1_src  = ntiles_src;
    const int nblk2_src  = (nblk1_src + 3) >> 2;

    float* px = (float*)reg; float* py = px + ngrids; float* pz = py + ngrids;
    float* pom = pz + ngrids; float* pkp = pom + ngrids; float* prw = pkp + ngrids;
    pack_sorted_grids_and_leaf_bboxes_kernel<<<ntiles_src, 64, 0, stream>>>(
        px, py, pz, pom, pkp, prw, bbox64, perm, grid_coord, rho_weight, omega, kappa, n_src);

    build_level1_leaf_skeletons_kernel<M0, FP64Gram><<<nblk1_src, 64, 0, stream>>>(
        skel1, bbox1, px, py, pz, pom, pkp, prw, bbox64, theta2_L1, r2_min_L1, reg_eps, n_src, nblk1_src);

    build_level2_parent_skeletons_kernel<M0, M1, FP64Gram><<<nblk2_src, 64, 0, stream>>>(
        skel2, bbox2, skel1, bbox1, px, py, pz, pom, pkp, prw, theta2_L2, r2_min_L2, reg_eps, n_src, nblk2_src, nblk1_src);

    int2* near_pairs = (int2*)(reg + align256((size_t)ngrids * 6 * sizeof(float)));
    cudaMemsetAsync(near_count, 0, sizeof(int), stream);
    build_near_field_pair_worklist_kernel<<<ntiles_src, 128, 0, stream>>>(near_pairs, near_count, bbox64, 1e-6f, ntiles_src, (int)max_pairs);

    if (n_src < ngrids) {
        cudaMemsetAsync(U, 0, (size_t)ngrids * sizeof(double), stream);
        cudaMemsetAsync(W, 0, (size_t)ngrids * sizeof(double), stream);
        cudaMemsetAsync(E, 0, (size_t)ngrids * sizeof(double), stream);
    }

    vv10_kifmm_far_field_kernel<M0, M1, Batch64, SelectiveFF64><<<ntiles_src, 64, 0, stream>>>(
        U, W, E, px, py, pz, pom, pkp, prw, bbox64, skel1, bbox1, skel2, bbox2, perm,
        grid_coord, rho_weight, omega, kappa, 1e-6f, n_src, nblk2_src, nblk1_src);

    vv10_kifmm_near_field_worklist_kernel<PureFP32Near><<<2048, 64, 0, stream>>>(
        U, W, E, grid_coord, rho_weight, omega, kappa, near_pairs, near_count, perm, n_src);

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

    size_t cub_temp_bytes = 0;
    cub::DeviceRadixSort::SortPairs(nullptr, cub_temp_bytes, (uint32_t*)nullptr, (uint32_t*)nullptr, (int*)nullptr, (int*)nullptr, ngrids, 0, 30, 0);
    const int ntiles = (ngrids + 63) >> 6;
    const int nblk1  = ntiles;
    const int nblk2  = (nblk1 + 3) >> 2;
    size_t max_pairs  = (size_t)ngrids * 4;
    size_t off_perm   = 0;
    size_t off_bb64   = align256(off_perm + (size_t)ngrids * sizeof(int));
    size_t off_bb1    = align256(off_bb64 + (size_t)ntiles * 6 * sizeof(float));
    size_t off_sk1    = align256(off_bb1  + (size_t)nblk1 * 7 * sizeof(float));
    size_t off_bb2    = align256(off_sk1  + (size_t)nblk1 * M0 * 6 * sizeof(float));
    size_t off_sk2    = align256(off_bb2  + (size_t)nblk2 * 7 * sizeof(float));
    size_t off_cnt    = align256(off_sk2  + (size_t)nblk2 * M1 * 6 * sizeof(float));
    size_t off_region = align256(off_cnt  + sizeof(int));
    size_t need_sort  = align256((size_t)ngrids * sizeof(uint32_t)) * 2 + align256((size_t)ngrids * sizeof(int)) + align256(cub_temp_bytes);
    size_t need_eval  = align256((size_t)ngrids * 6 * sizeof(float)) + align256(max_pairs * sizeof(int2));
    return off_region + (need_sort > need_eval ? need_sort : need_eval);
}

__host__
int VXC_vv10nlc_fock_eval_UWE_emulated(
    double* U, double* W, double* E,
    const double* grid_coord, const double* rho_weight,
    const double* omega, const double* kappa,
    void* workspace, size_t workspace_nbytes, int ngrids, int accuracy_level, cudaStream_t stream)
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
