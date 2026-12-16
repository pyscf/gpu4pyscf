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
#include "rys/rys_roots.cuh"

#define SR_RYS_MAX_ORDER      RYS_MAX_ROOTS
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

struct RysOrderDesc {
    int nt;
    int ns;
    int patch_base;     // base index in root-weight patches
    int asymp_base;     // base root-slice index in 1D asymptotic table
    double tcut;        // 35.0 + 5.0 * n
    double dtau;
    double inv_dtau;
    double dsig;
    double inv_dsig;
};

struct RysTableDesc {
    const double *regular;
    const double *table_2d;
    const double *table_asymp;
    RysOrderDesc ord[SR_RYS_MAX_ORDER + 1];
};

extern "C" {
int init_rys_table(RysTableDesc **out, double **regular, cudaStream_t stream);
int init_sr_rys_table(RysTableDesc *out, RysTableDesc **device, int first, int last,
                      cudaStream_t stream);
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
                      const RysTableDesc &desc,
                      double * __restrict__ rw, int block_size, int rt_id, int stride,
                      double sr_factor = 1.0, double Kab = 0.0)
{
    if (rt_id >= n_sr) {
        return 0;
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

    double T = one_m_low2 * x;
    const RysOrderDesc &ord = desc.ord[n_sr];
    if (T >= ord.tcut) {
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
            rys_eval_poly9(c_pair, uA, vr, vw);
            rw[(2 * r) * block_size] = fma(vr, inv_x, low2);
            rw[(2 * r + 1) * block_size] = w_prefac * vw;
        }
        return n_sr;
    }

    double exp_mY = WITH_EXP_MY ? (exp(-Y) * sr_factor) : sr_factor;
    double tau = T / (T + SR_RYS_CT);
    int it = (int)(tau * ord.inv_dtau);
    if (it < 0) it = 0;
    if (it >= ord.nt) it = ord.nt - 1;
    double uT = (tau - it * ord.dtau) * (2.0 * ord.inv_dtau) - 1.0;

    double sig = sqrt(low);
    int is_ = (int)(sig * ord.inv_dsig);
    if (is_ < 0) is_ = 0;
    if (is_ >= ord.ns) is_ = ord.ns - 1;
    double uS = (sig - is_ * ord.dsig) * (2.0 * ord.inv_dsig) - 1.0;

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

// The sign of omega selects full, long or short range for a single rule.
__device__ static int rys_roots(const RysDesc &desc, int nroots, double theta, double rr,
                                double omega, double *rw, int block_size, int rt_id,
                                int stride, double factor = 1.)
{
    if (rt_id >= nroots) return 0;
    if (omega < 0) {
        return sr_rys_roots_coop(nroots, theta, rr, omega, *desc.sr, rw,
                                 block_size, rt_id, stride, factor);
    }
    double x = theta * rr;
    for (int i = rt_id; i < nroots; i += stride) {
        double r, w;
        rys_regular_pair(desc.regular, nroots, i, theta, x, omega, r, w);
        rw[2*i*block_size] = r;
        rw[(2*i+1)*block_size] = w * factor;
    }
    return nroots;
}

// Same-sign mixtures outside the fitted interval and signed measures retain
// the FR + LR decomposition. Keep in sync with _rys_two_rules in rys.py.
__host__ __device__ static inline bool rys_two_rules(double omega, double lr, double sr)
{
    if (omega >= 0 || lr == 0) return false;
    double ratio = lr / sr;
    return ratio < 0.2 || ratio > 7.;
}

constexpr int MIX_RYS_PATCH_DOUBLES = 70;
constexpr double MIX_RYS_CT = 36.;
constexpr double MIX_RYS_CUT = 100.;

// Degree <= 7 per coordinate, total degree <= 9. Reverse Horner order
// within each precision group, 28 float2 pairs followed by 21 double2.
__device__ static inline void mixed_rys_eval_pair(const double *patch, double t, double s,
                                                 double &r, double &w)
{
    const float2 *pf = reinterpret_cast<const float2 *>(patch);
    const double2 *pd = reinterpret_cast<const double2 *>(patch + 28);
    int fi = 0, di = 0;
    float fr = 0, fw = 0;
    r = w = 0.;
#pragma unroll
    for (int i = 7; i >= 0; --i) {
        float hr = 0, hw = 0;
#pragma unroll
        for (int j = i < 2 ? 7 : 9-i; j >= 0 && i+j >= 6; --j) {
            float2 c = pf[fi++];
            hr = fmaf(hr, (float)s, c.x);
            hw = fmaf(hw, (float)s, c.y);
        }
        if (i >= 6) {
            fr = fmaf(fr, (float)t, hr);
            fw = fmaf(fw, (float)t, hw);
        } else {
            if (i == 5) {
                r = fr;
                w = fw;
            }
            double dr = hr, dw = hw;
#pragma unroll
            for (int j = 5-i; j >= 0; --j) {
                double2 c = pd[di++];
                dr = fma(dr, s, c.x);
                dw = fma(dw, s, c.y);
            }
            r = fma(r, t, dr);
            w = fma(w, t, dw);
        }
    }
}

__device__ static int mixed_rys_roots(const RysTableDesc &desc, int n, double x, double a,
                                      double scale, double *rw, int block_size, int stride, int rt_id)
{
    if (rt_id >= n) return 0;
    // For x > 100 substitute u = h*v and use the last edge of the 2D fit.
    double h = 1.;
    if (x > MIX_RYS_CUT) {
        h = sqrt(MIX_RYS_CUT / x);
        a = fmin(a / h, 1.);
        x = MIX_RYS_CUT;
    }
    const RysOrderDesc &ord = desc.ord[n];
    double t = x / (x + MIX_RYS_CT) * ord.inv_dtau;
    double s = a < 1./6 ? sqrt(.375*a) :
               a > 5./6 ? 1. - sqrt(.375*(1.-a)) : .75*a + .125;
    s *= ord.ns;
    int it = min((int)t, ord.nt-1);
    int is = min((int)s, ord.ns-1);
    for (int i = rt_id; i < n; i += stride) {
        int patch = ord.patch_base + (i * ord.ns + is) * ord.nt + it;
        double r, w;
        mixed_rys_eval_pair(desc.table_2d + patch * MIX_RYS_PATCH_DOUBLES,
                            2*(t-it)-1, 2*(s-is)-1, r, w);
        rw[2*i*block_size] = r * h*h;
        rw[(2*i+1)*block_size] = w * scale*h;
    }
    return n;
}

__device__ __forceinline__
int rys_roots_for_k(const RysDesc &desc, int count, double theta, double rr, double *rw,
                    double omega, double lr_factor, double sr_factor,
                    int block_size, int stride, int rt_id)
{
    if (omega < 0 && lr_factor != 0) {
        if (!rys_two_rules(omega, lr_factor, sr_factor)) {
            double a = -omega / sqrt(omega*omega + theta);
            double scale = fabs(lr_factor) > fabs(sr_factor) ? lr_factor : sr_factor;
            return mixed_rys_roots(*desc.sr, count, theta*rr, a, scale, rw, block_size, stride, rt_id);
        }
        int n = count / 2;
        rys_roots(desc, n, theta, rr, 0., rw, block_size, rt_id, stride, sr_factor);
        rys_roots(desc, n, theta, rr, -omega, rw + count * block_size,
                  block_size, rt_id, stride, lr_factor - sr_factor);
        return count;
    }
    double factor = omega < 0 ? sr_factor : lr_factor;
    return rys_roots(desc, count, theta, rr, omega, rw, block_size, rt_id, stride, factor);
}

__device__ __forceinline__
int sr_rys_roots_3c(int nroots, double theta, double theta_ij, double omega, const RysDesc &desc,
                    const double *rjri, const double *Rpq,
                    double *rw, int nst, int gout_id, int gout_stride)
{
    if (gout_id >= nroots) return 0;
    double xji = rjri[0];
    double yji = rjri[nst];
    double zji = rjri[2*nst];
    double Kab = theta_ij * (xji*xji + yji*yji + zji*zji);
    double xpq = Rpq[0];
    double ypq = Rpq[nst];
    double zpq = Rpq[2*nst];
    double rr = xpq*xpq + ypq*ypq + zpq*zpq;
    return sr_rys_roots_coop(nroots, theta, rr, omega, *desc.sr, rw, nst, gout_id, gout_stride, 1., Kab);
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
};

__device__ __forceinline__
void sr_rys_precompute1(double theta, double abs_om, double omega2, const RysTableDesc &desc, SR_RysPre1 &pre)
{
    double s_tot = omega2 + theta;
    double inv_s = rsqrt(s_tot);
    inv_s = fma(inv_s, 0.5 * fma(-s_tot, inv_s * inv_s, 1.0), inv_s);
    double inv_denom = inv_s * inv_s;
    double low = abs_om * inv_s;
    pre.low2 = low * low;
    pre.one_m_low2 = theta * inv_denom;
    pre.w_low_fac = (low <= 0.90) ? (1.0 - low) : (pre.one_m_low2 / (1.0 + low));
    const RysOrderDesc &ord = desc.ord[1];
    pre.nt = ord.nt;
    pre.tcut = ord.tcut;
    pre.dtau = ord.dtau;
    pre.inv_dtau = ord.inv_dtau;
    pre.asymp_base = desc.table_asymp + ((size_t)ord.asymp_base * SR_RYS_NA * SR_RYS_ASYMP_DOUBLES);
    double sig = sqrt(low);
    int is_ = (int)(sig * ord.inv_dsig);
    if (is_ < 0) is_ = 0;
    if (is_ >= ord.ns) is_ = ord.ns - 1;
    pre.uS = (sig - is_ * ord.dsig) * (2.0 * ord.inv_dsig) - 1.0;
    size_t base0 = (size_t)ord.patch_base + (size_t)is_ * ord.nt;
    pre.row0 = desc.table_2d + base0 * SR_RYS_PATCH_DOUBLES;
}

__device__ __forceinline__
bool sr_rys_roots1_eval(double theta, double rr, double Kab,
                       const SR_RysPre1 &pre, double r_out[1], double w_out[1])
{
    double x = theta * rr;
    double Y = pre.low2 * x;
    if (Kab + Y > SR_RYS_Y_CUTOFF || pre.one_m_low2 <= 1e-15) {
        return false;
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
        rys_eval_poly9(c0, uA, vr0, vw0);
        r_out[0] = fma(vr0, inv_x, pre.low2);
        w_out[0] = exp_mKY * sqrt(inv_x) * vw0;
        return true;
    }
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
    return true;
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
};

__device__ __forceinline__
void sr_rys_precompute2(double theta, double abs_om, double omega2, const RysTableDesc &desc, SR_RysPre2 &pre)
{
    double s_tot = omega2 + theta;
    double inv_s = rsqrt(s_tot);
    inv_s = fma(inv_s, 0.5 * fma(-s_tot, inv_s * inv_s, 1.0), inv_s);
    double inv_denom = inv_s * inv_s;
    double low = abs_om * inv_s;
    pre.low2 = low * low;
    pre.one_m_low2 = theta * inv_denom;
    pre.w_low_fac = (low <= 0.90) ? (1.0 - low) : (pre.one_m_low2 / (1.0 + low));
    const RysOrderDesc &ord = desc.ord[2];
    pre.nt = ord.nt;
    pre.tcut = ord.tcut;
    pre.dtau = ord.dtau;
    pre.inv_dtau = ord.inv_dtau;
    pre.asymp_base = desc.table_asymp + ((size_t)ord.asymp_base * SR_RYS_NA * SR_RYS_ASYMP_DOUBLES);
    double sig = sqrt(low);
    int is_ = (int)(sig * ord.inv_dsig);
    if (is_ < 0) is_ = 0;
    if (is_ >= ord.ns) is_ = ord.ns - 1;
    pre.uS = (sig - is_ * ord.dsig) * (2.0 * ord.inv_dsig) - 1.0;
    size_t base0 = (size_t)ord.patch_base + (size_t)is_ * ord.nt;
    size_t base1 = (size_t)ord.patch_base + (size_t)(ord.ns + is_) * ord.nt;
    pre.row0 = desc.table_2d + base0 * SR_RYS_PATCH_DOUBLES;
    pre.row1 = desc.table_2d + base1 * SR_RYS_PATCH_DOUBLES;
}

__device__ __forceinline__
bool sr_rys_roots2_eval(double theta, double rr, double Kab,
                       const SR_RysPre2 &pre, double r_out[2], double w_out[2])
{
    double x = theta * rr;
    double Y = pre.low2 * x;
    if (Kab + Y > SR_RYS_Y_CUTOFF || pre.one_m_low2 <= 1e-15) {
        return false;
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
        rys_eval_poly9(c0, uA, vr0, vw0);
        rys_eval_poly9(c1, uA, vr1, vw1);
        r_out[0] = fma(vr0, inv_x, pre.low2);
        w_out[0] = w_prefac * vw0;
        r_out[1] = fma(vr1, inv_x, pre.low2);
        w_out[1] = w_prefac * vw1;
        return true;
    }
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
    return true;
}
