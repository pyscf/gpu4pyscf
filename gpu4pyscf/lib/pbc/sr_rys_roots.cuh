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

#pragma once

#include <stddef.h>
#include <math.h>
#include "gpu_compat.h"

#define SR_RYS_MAX_ORDER      8
#define SR_RYS_NROOTS_SUM     36   // sum_{n=1}^8 n
#define SR_RYS_DEG_2D         7    // total degree a + b <= 7
#define SR_RYS_NODES_2D       8    // 8x8 Chebyshev nodes per patch
// Mixed-precision 416-byte patch layout (26 x 16B = 52 doubles stride):
//   Slots  0..10 (11 x float4  = 176B): 21 high-degree (5 <= a+b <= 7) float2 pairs + 1 zero pad
//   Slots 11..25 (15 x double2 = 240B): 15 low-degree  (0 <= a+b <= 4) double2 pairs
#define SR_RYS_PATCH_SLOTS16  26
#define SR_RYS_PATCH_DOUBLES  52
#define SR_RYS_NA             58   // 1D asymptotic bins on a = sqrt(Y) in [0, 7.25] (> sqrt(50) = 7.071), da = 1/8
#define SR_RYS_DA             0.125
#define SR_RYS_INV_DA         8.0
#define SR_RYS_ASYMP_DOUBLES  16   // 128B cache-line aligned: 2x float4 (deg 9..6) + 6x double2 (deg 5..0)

#define SR_RYS_CT             22.0
#define SR_RYS_Y_CUTOFF       44.0
#define SR_RYS_KAB_CUTOFF     50.0
#define SR_RYS_LOW_CORE       0.0035

struct SR_RysOrderDesc {
    int nt;
    int ns;
    int patch_base;     // base index in 416B patches (each patch = SR_RYS_PATCH_DOUBLES doubles)
    int asymp_base;     // base root-slice index in 1D asymptotic table
    double tcut;        // 35.0 + 5.0 * n
    double dtau;
    double inv_dtau;
    double sig_min;
    double dsig;
    double inv_dsig;
    double low_lo;
    double low_hi;
};

struct SR_RysTableDesc {
    const double *table_2d;
    const double *table_asymp;
    int n_max_active;
    // Automatically configured on host: 0 when all basis pairs are guaranteed in-band
    // (n <= SR_RYS_MAX_ORDER, low >= SR_RYS_LOW_CORE). Always setting 1 incurs overhead even
    // without actual fallbacks: 2*nroots shared-memory rw capacity (halving nst_per_block on
    // several triplets), an extra __syncthreads_or barrier per image, and blocking early exit
    // of idle rt_id >= n_sr lanes.
    int allow_fallback;
    SR_RysOrderDesc ord[SR_RYS_MAX_ORDER + 1];
};

extern "C" {
int PBC_configure_sr_rys_table(int n_max_req, const double *low_min_per_n,
                               const double *low_max_per_n, int allow_fallback,
                               cudaStream_t stream);
int PBC_get_sr_rys_desc(SR_RysTableDesc *out_desc, cudaStream_t stream);
size_t PBC_sr_rys_table_bytes(void);
int PBC_eval_sr_rys_test(int n, int M, double omega,
                         const double *h_T, const double *h_low,
                         double *h_r, double *h_w, int *h_n_used);
}

// 128B single-cache-line mixed-precision degree-9 monomial reverse-Horner evaluator for T >= tcut:
//   2x float4 (deg 9..6, 6 FFMA on FP32 pipe) + 6x double2 (deg 5..0, 12 DFMA on FP64 pipe).
// Replaces degree-13 3-term Chebyshev recurrence (14 -> 8 128-bit loads, 39 -> 12 DFMA, 0 local arrays).
__device__ __forceinline__
void sr_rys_eval_1d_cheb_pair(const double * __restrict__ c_bin, double uA,
                              double &val_z, double &val_w)
{
    float uf = (float)uA;
#ifndef USE_SYCL
    const float4 * __restrict__ pf = (const float4 *)c_bin;
    const double2 * __restrict__ pd = (const double2 *)(c_bin + 4);
    float4 q0 = __ldg(pf + 0); // deg 9, 8
    float4 q1 = __ldg(pf + 1); // deg 7, 6
    float vz32 = fmaf(fmaf(fmaf(q0.x, uf, q0.z), uf, q1.x), uf, q1.z);
    float vw32 = fmaf(fmaf(fmaf(q0.y, uf, q0.w), uf, q1.y), uf, q1.w);
    double vz = (double)vz32;
    double vw = (double)vw32;
#pragma unroll
    for (int k = 0; k < 6; ++k) {
        double2 dk = __ldg(pd + k);
        vz = fma(vz, uA, dk.x);
        vw = fma(vw, uA, dk.y);
    }
    val_z = vz;
    val_w = vw;
#else
    const float *pf = (const float *)c_bin;
    const double *pd = c_bin + 4;
    float vz32 = fmaf(fmaf(fmaf(pf[0], uf, pf[2]), uf, pf[4]), uf, pf[6]);
    float vw32 = fmaf(fmaf(fmaf(pf[1], uf, pf[3]), uf, pf[5]), uf, pf[7]);
    double vz = (double)vz32, vw = (double)vw32;
    for (int k = 0; k < 6; ++k) {
        vz = fma(vz, uA, pd[2 * k + 0]);
        vw = fma(vw, uA, pd[2 * k + 1]);
    }
    val_z = vz;
    val_w = vw;
#endif
}

// Mixed-precision FP32+FP64 bivariate reverse-Horner evaluator (26 x 128-bit loads = 416B, 0 local arrays):
// Offloads 60% of polynomial FMAs (42/70) to the idle FP32 pipe while keeping <= 4.3e-16 quantization error:
//   f4[0..10] holds 21 high-degree (5 <= a+b <= 7) float2 pairs:
//     f4[0] : (7,0), (6,1)
//     f4[1] : (6,0), (5,2)
//     f4[2] : (5,1), (5,0)
//     f4[3] : (4,3), (4,2)
//     f4[4] : (4,1), (3,4)
//     f4[5] : (3,3), (3,2)
//     f4[6] : (2,5), (2,4)
//     f4[7] : (2,3), (1,6)
//     f4[8] : (1,5), (1,4)
//     f4[9] : (0,7), (0,6)
//     f4[10]: (0,5), (pad=0)
//   d2[0..14] (at offset +11*16B) holds 15 low-degree (0 <= a+b <= 4) double2 pairs:
//     d2[0]     : (4,0)
//     d2[1..2]  : (3,1), (3,0)
//     d2[3..5]  : (2,2), (2,1), (2,0)
//     d2[6..9]  : (1,3), (1,2), (1,1), (1,0)
//     d2[10..14]: (0,4), (0,3), (0,2), (0,1), (0,0)
__device__ __forceinline__
void sr_rys_eval_2d_mixed_pair(const double * __restrict__ patch_ptr,
                               double uT, double uS,
                               double &val_r, double &val_w)
{
    float uTf = (float)uT;
    float uSf = (float)uS;
#ifndef USE_SYCL
    const float4 * __restrict__ pf = (const float4 *)patch_ptr;
    const double2 * __restrict__ pd = (const double2 *)(patch_ptr + 22);

    // Pure FP32 rows a = 7, 6, 5 (6 float2s in pf[0..2])
    float4 q0 = __ldg(pf + 0); // (7,0), (6,1)
    float4 q1 = __ldg(pf + 1); // (6,0), (5,2)
    float4 q2 = __ldg(pf + 2); // (5,1), (5,0)

    float vr32 = q0.x;
    float vw32 = q0.y;
    float s6r = fmaf(q0.z, uSf, q1.x);
    float s6w = fmaf(q0.w, uSf, q1.y);
    vr32 = fmaf(vr32, uTf, s6r);
    vw32 = fmaf(vw32, uTf, s6w);

    float s5r = fmaf(fmaf(q1.z, uSf, q2.x), uSf, q2.z);
    float s5w = fmaf(fmaf(q1.w, uSf, q2.y), uSf, q2.w);
    vr32 = fmaf(vr32, uTf, s5r);
    vw32 = fmaf(vw32, uTf, s5w);

    // Promote accumulated a=7..5 polynomial to FP64
    double vr = (double)vr32;
    double vw = (double)vw32;

    int di = 0;
#pragma unroll
    for (int row = 0; row < 5; ++row) {
        // row = 0..4 corresponds to a = 4 - row, each has exactly 3 float2s (6 floats) starting at float2 index 6 + 3*row
        float sr_hi, sw_hi;
        if ((row & 1) == 0) {
            int q_idx = 3 + (3 * row) / 2;
            float4 qa = __ldg(pf + q_idx);
            float4 qb = __ldg(pf + q_idx + 1);
            sr_hi = fmaf(fmaf(qa.x, uSf, qa.z), uSf, qb.x);
            sw_hi = fmaf(fmaf(qa.y, uSf, qa.w), uSf, qb.y);
        } else {
            int q_idx = 3 + (3 * row - 1) / 2;
            float4 qa = __ldg(pf + q_idx);
            float4 qb = __ldg(pf + q_idx + 1);
            sr_hi = fmaf(fmaf(qa.z, uSf, qb.x), uSf, qb.z);
            sw_hi = fmaf(fmaf(qa.w, uSf, qb.y), uSf, qb.w);
        }
        double sr = (double)sr_hi;
        double sw = (double)sw_hi;
#pragma unroll
        for (int k = 0; k <= row; ++k) {
            double2 db = __ldg(pd + di);
            sr = fma(sr, uS, db.x);
            sw = fma(sw, uS, db.y);
            ++di;
        }
        vr = fma(vr, uT, sr);
        vw = fma(vw, uT, sw);
    }
    val_r = vr;
    val_w = vw;
#else
    const float *pf = (const float *)patch_ptr;
    const double *pd = patch_ptr + 22;
    float vr32 = pf[0], vw32 = pf[1];
    vr32 = fmaf(vr32, uTf, fmaf(pf[2], uSf, pf[4]));
    vw32 = fmaf(vw32, uTf, fmaf(pf[3], uSf, pf[5]));
    vr32 = fmaf(vr32, uTf, fmaf(fmaf(pf[6], uSf, pf[8]), uSf, pf[10]));
    vw32 = fmaf(vw32, uTf, fmaf(fmaf(pf[7], uSf, pf[9]), uSf, pf[11]));
    double vr = (double)vr32, vw = (double)vw32;
    int fi = 12, di = 0;
    for (int a = 4; a >= 0; --a) {
        float sr32 = fmaf(fmaf(pf[fi], uSf, pf[fi+2]), uSf, pf[fi+4]);
        float sw32 = fmaf(fmaf(pf[fi+1], uSf, pf[fi+3]), uSf, pf[fi+5]);
        fi += 6;
        double sr = (double)sr32, sw = (double)sw32;
        for (int b = 4 - a; b >= 0; --b) {
            sr = fma(sr, uS, pd[di]);
            sw = fma(sw, uS, pd[di+1]);
            di += 2;
        }
        vr = fma(vr, uT, sr);
        vw = fma(vw, uT, sw);
    }
    val_r = vr;
    val_w = vw;
#endif
}

template <bool WITH_EXP_MY = true>
__device__ __forceinline__
int sr_rys_roots_coop(int n_sr, double theta, double rr, double omega,
                      const SR_RysTableDesc &desc,
                      double * __restrict__ rw, int block_size, int rt_id, int stride,
                      double sr_factor = 1.0, double Kab = 0.0)
{
    // Gate idle lanes (rt_id >= n_sr) before FP64/MUFU ops when 2*n fallback cannot trigger.
    if (WITH_EXP_MY && !desc.allow_fallback && n_sr <= desc.n_max_active) {
        if (rt_id >= n_sr) {
            return 0;
        }
    }

    double abs_om = fabs(omega);
    double omega2 = abs_om * abs_om;
    double s_tot = omega2 + theta;
    // 1-step Newton-refined rsqrt(omega^2 + theta) computes both low and 1/(omega^2 + theta) without FP64 div/sqrt.
    double inv_s = rsqrt(s_tot);
    inv_s = fma(inv_s, 0.5 * fma(-s_tot, inv_s * inv_s, 1.0), inv_s);
    double inv_denom = inv_s * inv_s;
    double low = abs_om * inv_s;
    double low2 = low * low;
    double one_m_low2 = theta * inv_denom;
    double x = theta * rr;
    double Y = low2 * x;

    if ((WITH_EXP_MY ? (Y > SR_RYS_Y_CUTOFF || Kab + Y > SR_RYS_KAB_CUTOFF) : (Y > SR_RYS_KAB_CUTOFF)) || one_m_low2 <= 1e-15) {
        for (int r = rt_id; r < n_sr; r += stride) {
            rw[(2 * r) * block_size] = low2;
            rw[(2 * r + 1) * block_size] = 0.0;
        }
        return 0;
    }

    if (n_sr > desc.n_max_active) {
        rys_roots_rs(2 * n_sr, theta, rr, -abs_om, rw, block_size, rt_id, stride);
        if (!WITH_EXP_MY || sr_factor != 1.0) {
            double scale = (WITH_EXP_MY ? 1.0 : exp(Y)) * sr_factor;
            for (int r = rt_id; r < 2 * n_sr; r += stride) {
                rw[(2 * r + 1) * block_size] *= scale;
            }
        }
        return 2 * n_sr;
    }

    double T = one_m_low2 * x;
    const SR_RysOrderDesc &ord = desc.ord[n_sr];
    if (T >= ord.tcut) {
        if (rt_id < n_sr) {
            double exp_mY = WITH_EXP_MY ? (exp(-Y) * sr_factor) : sr_factor;
            double a, inv_x, w_prefac;
            if (WITH_EXP_MY) {
                a = sqrt(Y);
                inv_x = 1.0 / x;
                w_prefac = exp_mY * sqrt(inv_x);
            } else {
                double inv_sx = rsqrt(x);
                inv_sx = fma(inv_sx, 0.5 * fma(-x, inv_sx * inv_sx, 1.0), inv_sx);
                inv_x = inv_sx * inv_sx;
                a = low * (x * inv_sx);
                w_prefac = exp_mY * inv_sx;
            }
            int ia = (int)(a * SR_RYS_INV_DA);
            if (ia >= SR_RYS_NA) ia = SR_RYS_NA - 1;
            double uA = fma(a, 2.0 * SR_RYS_INV_DA, -2.0 * ia - 1.0);
            for (int r = rt_id; r < n_sr; r += stride) {
                const double * __restrict__ c_pair =
                    desc.table_asymp + (((size_t)(ord.asymp_base + r) * SR_RYS_NA + ia) * SR_RYS_ASYMP_DOUBLES);
                double vr, vw;
                sr_rys_eval_1d_cheb_pair(c_pair, uA, vr, vw);
                rw[(2 * r) * block_size] = fma(vr, inv_x, low2);
                rw[(2 * r + 1) * block_size] = w_prefac * vw;
            }
        }
        return (rt_id < n_sr) ? n_sr : 0;
    }

    if ((desc.allow_fallback || !WITH_EXP_MY) && (low < ord.low_lo || low > ord.low_hi)) {
        rys_roots_rs(2 * n_sr, theta, rr, -abs_om, rw, block_size, rt_id, stride);
        if (!WITH_EXP_MY || sr_factor != 1.0) {
            double scale = (WITH_EXP_MY ? 1.0 : exp(Y)) * sr_factor;
            for (int r = rt_id; r < 2 * n_sr; r += stride) {
                rw[(2 * r + 1) * block_size] *= scale;
            }
        }
        return 2 * n_sr;
    }

    if (rt_id < n_sr) {
        double exp_mY = WITH_EXP_MY ? (exp(-Y) * sr_factor) : sr_factor;
        double tau = T / (T + SR_RYS_CT);
        int it = (int)(tau * ord.inv_dtau);
        if (it < 0) it = 0;
        if (it >= ord.nt) it = ord.nt - 1;
        double uT = (tau - it * ord.dtau) * (2.0 * ord.inv_dtau) - 1.0;

        double sig = sqrt(low);
        double sig_rel = sig - ord.sig_min;
        int is_ = (int)(sig_rel * ord.inv_dsig);
        if (is_ < 0) is_ = 0;
        if (is_ >= ord.ns) is_ = ord.ns - 1;
        double uS = (sig_rel - is_ * ord.dsig) * (2.0 * ord.inv_dsig) - 1.0;

        // Avoid 1 - low cancellation near low -> 1 while skipping FP64 division on the common low <= 0.90 branch.
        double w_low_fac = (low <= 0.90) ? (1.0 - low) : (one_m_low2 / (1.0 + low));
        double w_scale = w_low_fac * exp_mY;

        for (int r = rt_id; r < n_sr; r += stride) {
            size_t patch_idx = (size_t)ord.patch_base + ((size_t)r * ord.ns + is_) * ord.nt + it;
            const double * __restrict__ c_pair = desc.table_2d + patch_idx * SR_RYS_PATCH_DOUBLES;
            double vr, vw;
            sr_rys_eval_2d_mixed_pair(c_pair, uT, uS, vr, vw);
            rw[(2 * r) * block_size] = fma(one_m_low2, vr, low2);
            rw[(2 * r + 1) * block_size] = w_scale * vw;
        }
        return n_sr;
    }
    return 0;
    return 0;
}

// Direct non-cooperative wrapper for single-thread callers
__device__ __forceinline__
int sr_rys_roots(int n_sr, double theta, double rr, double omega,
                 const SR_RysTableDesc &desc, double *rw)
{
    return sr_rys_roots_coop<true>(n_sr, theta, rr, omega, desc, rw, 1, 0, 1, 1.0);
}

// Compact precomputed per-(ai, aj, ak) state for nroots = 1
struct SR_RysPre1 {
    double low2;
    double one_m_low2;
    double w_low_fac;
    double uS;
    const double *row0;
    const double *asymp_base;
    int nt;
    double tcut;
    double dtau;
    double inv_dtau;
    int in_band;
};

__device__ __forceinline__
void sr_rys_precompute1(double theta, double abs_om, double omega2, const SR_RysTableDesc &desc, SR_RysPre1 &pre)
{
    double s_tot = omega2 + theta;
    double inv_s = rsqrt(s_tot);
    inv_s = fma(inv_s, 0.5 * fma(-s_tot, inv_s * inv_s, 1.0), inv_s);
    double inv_denom = inv_s * inv_s;
    double low = abs_om * inv_s;
    pre.low2 = low * low;
    pre.one_m_low2 = theta * inv_denom;
    pre.w_low_fac = (low <= 0.90) ? (1.0 - low) : (pre.one_m_low2 / (1.0 + low));
    const SR_RysOrderDesc &ord = desc.ord[1];
    pre.nt = ord.nt;
    pre.tcut = ord.tcut;
    pre.dtau = ord.dtau;
    pre.inv_dtau = ord.inv_dtau;
    pre.asymp_base = desc.table_asymp + ((size_t)ord.asymp_base * SR_RYS_NA * SR_RYS_ASYMP_DOUBLES);
    if (desc.n_max_active >= 1 && (!desc.allow_fallback || (low >= ord.low_lo && low <= ord.low_hi))) {
        pre.in_band = 1;
        double sig = sqrt(low);
        double sig_rel = sig - ord.sig_min;
        int is_ = (int)(sig_rel * ord.inv_dsig);
        if (is_ < 0) is_ = 0;
        if (is_ >= ord.ns) is_ = ord.ns - 1;
        pre.uS = (sig_rel - is_ * ord.dsig) * (2.0 * ord.inv_dsig) - 1.0;
        size_t base0 = (size_t)ord.patch_base + (size_t)is_ * ord.nt;
        pre.row0 = desc.table_2d + base0 * SR_RYS_PATCH_DOUBLES;
    } else {
        pre.in_band = 0;
        pre.uS = 0.0;
        pre.row0 = nullptr;
    }
}

__device__ __forceinline__
int sr_rys_roots1_eval(double theta, double rr, double omega, double Kab,
                       const SR_RysPre1 &pre, double r_out[2], double w_out[2])
{
    double x = theta * rr;
    double Y = pre.low2 * x;
    if (Kab + Y > SR_RYS_Y_CUTOFF || pre.one_m_low2 <= 1e-15) {
        return 0;
    }
    double T = pre.one_m_low2 * x;
    double exp_mKY = exp(-(Kab + Y));
    if (T >= pre.tcut) {
        double a = sqrt(Y);
        int ia = (int)(a * SR_RYS_INV_DA);
        if (ia >= SR_RYS_NA) ia = SR_RYS_NA - 1;
        double uA = (a - ia * SR_RYS_DA) * (2.0 * SR_RYS_INV_DA) - 1.0;
        double inv_x = 1.0 / x;
        const double * __restrict__ c0 = pre.asymp_base + ((size_t)ia * SR_RYS_ASYMP_DOUBLES);
        double vr0, vw0;
        sr_rys_eval_1d_cheb_pair(c0, uA, vr0, vw0);
        r_out[0] = fma(vr0, inv_x, pre.low2);
        w_out[0] = exp_mKY * sqrt(inv_x) * vw0;
        return 1;
    }
    if (__builtin_expect(pre.in_band, 1)) {
        double tau = T / (T + SR_RYS_CT);
        int it = (int)(tau * pre.inv_dtau);
        if (it < 0) it = 0;
        if (it >= pre.nt) it = pre.nt - 1;
        double uT = (tau - it * pre.dtau) * (2.0 * pre.inv_dtau) - 1.0;
        size_t off = (size_t)it * SR_RYS_PATCH_DOUBLES;
        double vr0, vw0;
        sr_rys_eval_2d_mixed_pair(pre.row0 + off, uT, pre.uS, vr0, vw0);
        r_out[0] = fma(pre.one_m_low2, vr0, pre.low2);
        w_out[0] = pre.w_low_fac * exp_mKY * vw0;
        return 1;
    } else {
        double rw_loc[4];
        rys_roots_rs(2, theta, rr, -fabs(omega), rw_loc, 1, 0, 1);
        double exp_mK = exp(-Kab);
        r_out[0] = rw_loc[0];
        w_out[0] = rw_loc[1] * exp_mK;
        r_out[1] = rw_loc[2];
        w_out[1] = rw_loc[3] * exp_mK;
        return 2;
    }
}

// Compact precomputed per-(ai, aj, ak) state for nroots = 2
struct SR_RysPre2 {
    double low2;
    double one_m_low2;
    double w_low_fac;
    double uS;
    const double *row0;
    const double *row1;
    const double *asymp_base;
    int nt;
    double tcut;
    double dtau;
    double inv_dtau;
    int in_band;
};

__device__ __forceinline__
void sr_rys_precompute2(double theta, double abs_om, double omega2, const SR_RysTableDesc &desc, SR_RysPre2 &pre)
{
    double s_tot = omega2 + theta;
    double inv_s = rsqrt(s_tot);
    inv_s = fma(inv_s, 0.5 * fma(-s_tot, inv_s * inv_s, 1.0), inv_s);
    double inv_denom = inv_s * inv_s;
    double low = abs_om * inv_s;
    pre.low2 = low * low;
    pre.one_m_low2 = theta * inv_denom;
    pre.w_low_fac = (low <= 0.90) ? (1.0 - low) : (pre.one_m_low2 / (1.0 + low));
    const SR_RysOrderDesc &ord = desc.ord[2];
    pre.nt = ord.nt;
    pre.tcut = ord.tcut;
    pre.dtau = ord.dtau;
    pre.inv_dtau = ord.inv_dtau;
    pre.asymp_base = desc.table_asymp + ((size_t)ord.asymp_base * SR_RYS_NA * SR_RYS_ASYMP_DOUBLES);
    if (desc.n_max_active >= 2 && (!desc.allow_fallback || (low >= ord.low_lo && low <= ord.low_hi))) {
        pre.in_band = 1;
        double sig = sqrt(low);
        double sig_rel = sig - ord.sig_min;
        int is_ = (int)(sig_rel * ord.inv_dsig);
        if (is_ < 0) is_ = 0;
        if (is_ >= ord.ns) is_ = ord.ns - 1;
        pre.uS = (sig_rel - is_ * ord.dsig) * (2.0 * ord.inv_dsig) - 1.0;
        size_t base0 = (size_t)ord.patch_base + (size_t)is_ * ord.nt;
        size_t base1 = (size_t)ord.patch_base + (size_t)(ord.ns + is_) * ord.nt;
        pre.row0 = desc.table_2d + base0 * SR_RYS_PATCH_DOUBLES;
        pre.row1 = desc.table_2d + base1 * SR_RYS_PATCH_DOUBLES;
    } else {
        pre.in_band = 0;
        pre.uS = 0.0;
        pre.row0 = nullptr;
        pre.row1 = nullptr;
    }
}

__device__ __forceinline__
int sr_rys_roots2_eval(double theta, double rr, double omega, double Kab,
                       const SR_RysPre2 &pre, double r_out[4], double w_out[4])
{
    double x = theta * rr;
    double Y = pre.low2 * x;
    if (Kab + Y > SR_RYS_Y_CUTOFF || pre.one_m_low2 <= 1e-15) {
        return 0;
    }
    double T = pre.one_m_low2 * x;
    double exp_mKY = exp(-(Kab + Y));
    if (T >= pre.tcut) {
        double a = sqrt(Y);
        int ia = (int)(a * SR_RYS_INV_DA);
        if (ia >= SR_RYS_NA) ia = SR_RYS_NA - 1;
        double uA = (a - ia * SR_RYS_DA) * (2.0 * SR_RYS_INV_DA) - 1.0;
        double inv_x = 1.0 / x;
        double w_prefac = exp_mKY * sqrt(inv_x);
        const double * __restrict__ c0 = pre.asymp_base + ((size_t)ia * SR_RYS_ASYMP_DOUBLES);
        const double * __restrict__ c1 = pre.asymp_base + (((size_t)SR_RYS_NA + ia) * SR_RYS_ASYMP_DOUBLES);
        double vr0, vw0, vr1, vw1;
        sr_rys_eval_1d_cheb_pair(c0, uA, vr0, vw0);
        sr_rys_eval_1d_cheb_pair(c1, uA, vr1, vw1);
        r_out[0] = fma(vr0, inv_x, pre.low2);
        w_out[0] = w_prefac * vw0;
        r_out[1] = fma(vr1, inv_x, pre.low2);
        w_out[1] = w_prefac * vw1;
        return 2;
    }
    if (__builtin_expect(pre.in_band, 1)) {
        double tau = T / (T + SR_RYS_CT);
        int it = (int)(tau * pre.inv_dtau);
        if (it < 0) it = 0;
        if (it >= pre.nt) it = pre.nt - 1;
        double uT = (tau - it * pre.dtau) * (2.0 * pre.inv_dtau) - 1.0;
        double w_scale = pre.w_low_fac * exp_mKY;
        size_t off = (size_t)it * SR_RYS_PATCH_DOUBLES;
        double vr0, vw0, vr1, vw1;
        sr_rys_eval_2d_mixed_pair(pre.row0 + off, uT, pre.uS, vr0, vw0);
        sr_rys_eval_2d_mixed_pair(pre.row1 + off, uT, pre.uS, vr1, vw1);
        r_out[0] = fma(pre.one_m_low2, vr0, pre.low2);
        w_out[0] = w_scale * vw0;
        r_out[1] = fma(pre.one_m_low2, vr1, pre.low2);
        w_out[1] = w_scale * vw1;
        return 2;
    } else {
        double rw_loc[8];
        rys_roots_rs(4, theta, rr, -fabs(omega), rw_loc, 1, 0, 1);
        double exp_mK = exp(-Kab);
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            r_out[r] = rw_loc[2 * r];
            w_out[r] = rw_loc[2 * r + 1] * exp_mK;
        }
        return 4;
    }
}
