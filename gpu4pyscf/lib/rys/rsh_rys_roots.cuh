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
#define SR_RYS_2D_COEFF_STRIDE 52  // Doubles per root-weight pair per 2D grid cell
#define SR_RYS_NA             58   // 1D asymptotic bins on a = sqrt(Y) in [0, 7.25] (> sqrt(50) = 7.071), da = 1/8
#define SR_RYS_DA             0.125
#define SR_RYS_INV_DA         8.0
#define SR_RYS_1D_COEFF_STRIDE 16  // Doubles per root-weight pair per asymptotic bin (128 bytes)

#define SR_RYS_CT             22.0
#define SR_RYS_Y_CUTOFF       44.0
#define SR_RYS_KAB_CUTOFF     50.0

#define MIX_RYS_2D_COEFF_STRIDE 70  // Doubles per root-weight pair per 2D grid cell
#define MIX_RYS_CT             36.0
#define MIX_RYS_CUT            100.0

// Interpolation grid for an n-root rule. With x = theta * R^2 and
// low = |omega| / sqrt(omega^2 + theta), the SR coordinates are
//   T = (1 - low^2) * x, tau = T / (T + SR_RYS_CT), sigma = sqrt(low).
// The mixed rule uses tau = x / (x + MIX_RYS_CT) and the piecewise
// transformation of low in mixed_rys_roots.
struct RysOrderDesc {
    int nt;             // Number of tau bins per sigma bin
    int ns;             // Number of sigma bins per root-weight pair
    int patch_base;     // First 2D patch of this order, in units of root-weight patches
    int asymp_base;     // First SR asymptotic root of this order, in units of SR_RYS_NA bins
    double tcut;        // SR switches to the 1D table at T >= 35 + 5*n
    double dtau;        // Bin width in tau
    double inv_dtau;    // 1 / dtau
    double dsig;        // Bin width in sigma, 1 / ns
    double inv_dsig;    // 1 / dsig for SR. The mixed rule uses ns directly.
};

// Device pointers to cached quadrature coefficients. RysDesc passes regular
// directly for FR/LR and points to a device copy of this descriptor for SR
// or mixed evaluation. Each mixed LR/SR ratio has its own 2D table.
//
// For zero-based root r and bin indices is, it and ia, the patch indices are
//   2D: ord[n].patch_base + (r * ord[n].ns + is) * ord[n].nt + it
//   1D: (ord[n].asymp_base + r) * SR_RYS_NA + ia
// Multiply by the corresponding patch size in doubles to index the buffer.
struct RysTableDesc {
    const double *regular;     // Full-range table, also used for scaled long-range arguments
    const double *table_2d;    // SR_RYS_2D_COEFF_STRIDE or MIX_RYS_2D_COEFF_STRIDE per patch
    const double *table_asymp; // SR only, SR_RYS_1D_COEFF_STRIDE per bin in sqrt(x) * low
    RysOrderDesc ord[SR_RYS_MAX_ORDER + 1]; // Indexed by root count n, slot 0 unused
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

// Cooperative callers interleave roots and weights at a pitch of 2*block_size.
// A single thread can instead supply separate contiguous arrays with pitch 1.
__device__ __forceinline__
void sr_rys_eval_asymp(int nroots, const double *base, double a, double low2,
                       double inv_x, double w_scale, double *roots, double *weights,
                       int pitch, int rt_id, int stride)
{
    int ia = (int)(a * SR_RYS_INV_DA);
    if (ia >= SR_RYS_NA) ia = SR_RYS_NA - 1;
    double uA = fma(a, 2.0 * SR_RYS_INV_DA, -2.0 * ia - 1.0);
    for (int r = rt_id; r < nroots; r += stride) {
        const double *c = base + (size_t)(r * SR_RYS_NA + ia) * SR_RYS_1D_COEFF_STRIDE;
        double vr, vw;
        rys_eval_poly9(c, uA, vr, vw);
        roots[r * pitch] = fma(vr, inv_x, low2);
        weights[r * pitch] = w_scale * vw;
    }
}

template <class Grid>
__device__ __forceinline__
void sr_rys_eval_regular(int nroots, const Grid &grid, int row_stride, const double *row0,
                         double T, double uS, double low2, double one_m_low2,
                         double w_scale, double *roots, double *weights,
                         int pitch, int rt_id, int stride)
{
    double tau = T / (T + SR_RYS_CT);
    int it = (int)(tau * grid.inv_dtau);
    if (it < 0) it = 0;
    if (it >= grid.nt) it = grid.nt - 1;
    double uT = (tau - it * grid.dtau) * (2.0 * grid.inv_dtau) - 1.0;
    for (int r = rt_id; r < nroots; r += stride) {
        const double *c = row0 + r * row_stride + (size_t)it * SR_RYS_2D_COEFF_STRIDE;
        double vr, vw;
        sr_rys_eval_2d_mixed_pair(c, uT, uS, vr, vw);
        roots[r * pitch] = fma(one_m_low2, vr, low2);
        weights[r * pitch] = w_scale * vw;
    }
}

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

    if (Y > SR_RYS_Y_CUTOFF || Kab + Y > SR_RYS_KAB_CUTOFF || one_m_low2 <= 1e-15) {
        for (int r = rt_id; r < n_sr; r += stride) {
            rw[(2 * r) * block_size] = low2;
            rw[(2 * r + 1) * block_size] = 0.0;
        }
        return 0;
    }

    double T = one_m_low2 * x;
    double exp_mY = exp(-Y) * sr_factor;
    const RysOrderDesc &ord = desc.ord[n_sr];
    if (T >= ord.tcut) {
        double a = sqrt(Y);
        double inv_x = 1.0 / x;
        double w_prefac = exp_mY * sqrt(inv_x);
        const double *base = desc.table_asymp + ord.asymp_base * SR_RYS_NA * SR_RYS_1D_COEFF_STRIDE;
        sr_rys_eval_asymp(n_sr, base, a, low2, inv_x, w_prefac, rw, rw + block_size,
                          2 * block_size, rt_id, stride);
        return n_sr;
    }

    double sig = sqrt(low);
    int is_ = (int)(sig * ord.inv_dsig);
    if (is_ < 0) is_ = 0;
    if (is_ >= ord.ns) is_ = ord.ns - 1;
    double uS = (sig - is_ * ord.dsig) * (2.0 * ord.inv_dsig) - 1.0;

    // Avoid 1 - low cancellation near low -> 1 while skipping FP64 division on the common low <= 0.90 branch.
    double w_low_fac = (low <= 0.90) ? (1.0 - low) : (one_m_low2 / (1.0 + low));
    double w_scale = w_low_fac * exp_mY;

    const double *row0 = desc.table_2d + (ord.patch_base + is_ * ord.nt) * SR_RYS_2D_COEFF_STRIDE;
    int row_stride = ord.ns * ord.nt * SR_RYS_2D_COEFF_STRIDE;
    sr_rys_eval_regular(n_sr, ord, row_stride, row0, T, uS, low2, one_m_low2, w_scale,
                        rw, rw + block_size, 2 * block_size, rt_id, stride);
    return n_sr;
}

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
            hr = fmaf(hr, (float)s, D2X(c));
            hw = fmaf(hw, (float)s, D2Y(c));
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
                dr = fma(dr, s, D2X(c));
                dw = fma(dw, s, D2Y(c));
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
        mixed_rys_eval_pair(desc.table_2d + patch * MIX_RYS_2D_COEFF_STRIDE,
                            2*(t-it)-1, 2*(s-is)-1, r, w);
        rw[2*i*block_size] = r * h*h;
        rw[(2*i+1)*block_size] = w * scale*h;
    }
    return n;
}

// count is the number of root-weight pairs consumed by the recurrence.
__device__ static int rys_roots(const RysDesc &desc, int count, double theta, double rr,
                                double *rw, int block_size, int rt_id, int stride)
{
    if (rt_id >= count) return 0;
    if (desc.type == RYS_SR) {
        return sr_rys_roots_coop(count, theta, rr, desc.omega, *desc.rsh, rw,
                                 block_size, rt_id, stride, desc.factor);
    }
    double x = theta * rr;
    if (desc.type == RYS_MIXED) {
        double a = fabs(desc.omega) / sqrt(desc.omega * desc.omega + theta);
        return mixed_rys_roots(*desc.rsh, count, x, a, desc.factor, rw, block_size, stride, rt_id);
    }

    for (int i = rt_id; i < count; i += stride) {
        double r, w;
        rys_regular_pair(desc.regular, count, i, theta, x, desc.omega, r, w);
        rw[2*i*block_size] = r;
        rw[(2*i+1)*block_size] = w * desc.factor;
    }
    return count;
}

__device__ __forceinline__
int sr_rys_roots_3c(int nroots, double theta, double theta_ij, const RysDesc &desc,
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
    return sr_rys_roots_coop(nroots, theta, rr, desc.omega, *desc.rsh, rw, nst, gout_id, gout_stride, 1., Kab);
}
