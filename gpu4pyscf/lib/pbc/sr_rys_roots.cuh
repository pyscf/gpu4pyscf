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

#define SR_RYS_MAX_ORDER    8
#define SR_RYS_NROOTS_SUM   35   // sum_{n=2}^8 n
#define SR_RYS_DEG_2D       7    // total degree a + b <= 7 in Chebyshev basis
#define SR_RYS_NODES_2D     8    // 8x8 Chebyshev nodes per patch
#define SR_RYS_COEFFS_2D    36   // (7+1)*(7+2)/2 simplex pairs
#define SR_RYS_NA           34   // 1D asymptotic bins on a = sqrt(Y) in [0, 6.8]
#define SR_RYS_DA           0.20
#define SR_RYS_INV_DA       5.0
#define SR_RYS_DEG_A        13
#define SR_RYS_DEG_A1       14

#define SR_RYS_CT           22.0
#define SR_RYS_CL           0.35
#define SR_RYS_Y_CUTOFF     44.0
#define SR_RYS_LOW_CORE     0.005
#define SR_RYS_SQRTPIE4     0.88622692545275801365

struct SR_RysOrderDesc {
    int nt;
    int ns;
    int patch_base;     // base index in double2 patches (each patch = SR_RYS_COEFFS_2D double2s)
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

__device__ __forceinline__
double sr_rys_erfcx(double u)
{
#ifdef USE_SYCL
    if (u < 4.0) {
        return exp(u * u) * erfc(u);
    }
    double cf = u;
    for (int k = 16; k >= 1; --k) {
        cf = u + (0.5 * k) / cf;
    }
    return 0.56418958354775628695 / cf;
#else
    return erfcx(u);
#endif
}

// Exact nroots = 1 short-range quadrature on [low, 1] (<= 6.7e-16 pre-exp moment error everywhere)
__device__ __forceinline__
void sr_rys_root1_core(double x, double low2, double one_m_low2, double low,
                       double T, double exp_mY, double &r0, double &w0)
{
    if (T < 0.60) {
        // 8-point Gauss-Legendre on [0, 1] with degree-16 Horner for exp(-z), |z| < 0.60
        double inv_1plow = 1.0 / (1.0 + low);
        double d = one_m_low2 * inv_1plow;
        constexpr double gl_t[8] = {
            1.98550717512318841695e-02, 1.01666761293186636017e-01, 2.37233795041835504591e-01, 4.08282678752175109960e-01,
            5.91717321247824945551e-01, 7.62766204958164495409e-01, 8.98333238706813363983e-01, 9.80144928248768088075e-01
        };
        constexpr double gl_w[8] = {
            5.06142681451881293331e-02, 1.11190517226687241026e-01, 1.56853322938943634535e-01, 1.81341891689180995106e-01,
            1.81341891689180995106e-01, 1.56853322938943634535e-01, 1.11190517226687241026e-01, 5.06142681451881293331e-02
        };
        double m0 = 0.0;
        double m1 = 0.0;
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            double t = gl_t[q];
            double s = fma(d, t, low);
            double z = T * t * fma(d, t, 2.0 * low) * inv_1plow;
            double ez = 1.0;
#pragma unroll
            for (int k = 16; k >= 1; --k) {
                ez = fma(-z, ez * (1.0 / k), 1.0);
            }
            double wq = gl_w[q] * ez;
            m0 += wq;
            m1 = fma(wq, s * s, m1);
        }
        r0 = m1 / m0;
        w0 = d * exp_mY * m0;
    } else {
        double sx = sqrt(x);
        double exp_mT = exp(-T);
        double scaled_m0 = (SR_RYS_SQRTPIE4 / sx) * fma(-exp_mT, sr_rys_erfcx(sx), sr_rys_erfcx(low * sx));
        double scaled_m1 = (scaled_m0 + low - exp_mT) / (2.0 * x);
        r0 = scaled_m1 / scaled_m0;
        w0 = exp_mY * scaled_m0;
    }
    (void)low2;
}

__device__ __forceinline__
void sr_rys_cheb_basis7(double u, double t[8])
{
    double two_u = u + u;
    t[0] = 1.0;
    t[1] = u;
    t[2] = fma(two_u, u, -1.0);
    t[3] = fma(two_u, t[2], -u);
    t[4] = fma(two_u, t[3], -t[2]);
    t[5] = fma(two_u, t[4], -t[3]);
    t[6] = fma(two_u, t[5], -t[4]);
    t[7] = fma(two_u, t[6], -t[5]);
}

__device__ __forceinline__
void sr_rys_cheb_basis13(double u, double t[14])
{
    double two_u = u + u;
    t[0] = 1.0;
    t[1] = u;
#pragma unroll
    for (int k = 2; k <= 13; ++k) {
        t[k] = fma(two_u, t[k - 1], -t[k - 2]);
    }
}

__device__ __forceinline__
void sr_rys_eval_1d_cheb_pair(const double * __restrict__ c_pair, const double ta[14],
                              double &val_z, double &val_w)
{
#ifndef USE_SYCL
    const double2 * __restrict__ p = (const double2 *)c_pair;
    double2 c0 = __ldg(p + 0);
    double vz = c0.x;
    double vw = c0.y;
#pragma unroll
    for (int k = 1; k <= 13; ++k) {
        double2 ck = __ldg(p + k);
        vz = fma(ck.x, ta[k], vz);
        vw = fma(ck.y, ta[k], vw);
    }
    val_z = vz;
    val_w = vw;
#else
    double vz = c_pair[0];
    double vw = c_pair[1];
#pragma unroll
    for (int k = 1; k <= 13; ++k) {
        vz = fma(c_pair[2 * k + 0], ta[k], vz);
        vw = fma(c_pair[2 * k + 1], ta[k], vw);
    }
    val_z = vz;
    val_w = vw;
#endif
}

// Evaluate D=7 Chebyshev simplex (36 double2s ordered as a=0..7, b=0..(7-a))
__device__ __forceinline__
void sr_rys_eval_2d_cheb_pair(const double * __restrict__ c_pair,
                              const double tx[8], const double ty[8],
                              double &val_r, double &val_w)
{
#ifndef USE_SYCL
    const double2 * __restrict__ p = (const double2 *)c_pair;
    double vr = 0.0;
    double vw = 0.0;
    int idx = 0;
#pragma unroll
    for (int a = 0; a <= 7; ++a) {
        double2 c0 = __ldg(p + idx);
        double sr = c0.x;
        double sw = c0.y;
        ++idx;
#pragma unroll
        for (int b = 1; b <= 7 - a; ++b) {
            double2 cb = __ldg(p + idx);
            sr = fma(cb.x, ty[b], sr);
            sw = fma(cb.y, ty[b], sw);
            ++idx;
        }
        if (a == 0) {
            vr = sr;
            vw = sw;
        } else {
            vr = fma(tx[a], sr, vr);
            vw = fma(tx[a], sw, vw);
        }
    }
    val_r = vr;
    val_w = vw;
#else
    double vr = 0.0, vw = 0.0;
    int idx = 0;
    for (int a = 0; a <= 7; ++a) {
        double sr = c_pair[2 * idx + 0];
        double sw = c_pair[2 * idx + 1];
        ++idx;
        for (int b = 1; b <= 7 - a; ++b) {
            sr = fma(c_pair[2 * idx + 0], ty[b], sr);
            sw = fma(c_pair[2 * idx + 1], ty[b], sw);
            ++idx;
        }
        vr = (a == 0) ? sr : fma(tx[a], sr, vr);
        vw = (a == 0) ? sw : fma(tx[a], sw, vw);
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
                      double sr_factor = 1.0)
{
    double omega2 = omega * omega;
    double inv_denom = 1.0 / (omega2 + theta);
    double low2 = omega2 * inv_denom;
    double one_m_low2 = theta * inv_denom;
    double x = theta * rr;
    double Y = low2 * x;

    if ((WITH_EXP_MY && Y > SR_RYS_Y_CUTOFF) || one_m_low2 <= 1e-15) {
        for (int r = rt_id; r < n_sr; r += stride) {
            rw[(2 * r) * block_size] = low2;
            rw[(2 * r + 1) * block_size] = 0.0;
        }
        return 0;
    }

    double exp_mY = WITH_EXP_MY ? (exp(-Y) * sr_factor) : sr_factor;
    if (n_sr == 1) {
        if (rt_id == 0) {
            double T = one_m_low2 * x;
            double low = sqrt(low2);
            double r0, w0;
            sr_rys_root1_core(x, low2, one_m_low2, low, T, exp_mY, r0, w0);
            rw[0] = r0;
            rw[block_size] = w0;
        }
        return 1;
    }

    double low = sqrt(low2);
    double T = one_m_low2 * x;

    if (n_sr > desc.n_max_active) {
        rys_roots_rs(2 * n_sr, theta, rr, -fabs(omega), rw, block_size, rt_id, stride);
        if (!WITH_EXP_MY || sr_factor != 1.0) {
            double scale = (WITH_EXP_MY ? 1.0 : exp(Y)) * sr_factor;
            for (int r = rt_id; r < 2 * n_sr; r += stride) {
                rw[(2 * r + 1) * block_size] *= scale;
            }
        }
        return 2 * n_sr;
    }

    const SR_RysOrderDesc &ord = desc.ord[n_sr];
    if (T >= ord.tcut) {
        if (rt_id < n_sr) {
            double a = sqrt(Y);
            int ia = (int)(a * SR_RYS_INV_DA);
            if (ia >= SR_RYS_NA) ia = SR_RYS_NA - 1;
            double uA = (a - ia * SR_RYS_DA) * (2.0 * SR_RYS_INV_DA) - 1.0;
            double ta[14];
            sr_rys_cheb_basis13(uA, ta);
            double inv_x = 1.0 / x;
            double w_prefac = exp_mY * sqrt(inv_x);
            for (int r = rt_id; r < n_sr; r += stride) {
                const double * __restrict__ c_pair =
                    desc.table_asymp + (((size_t)(ord.asymp_base + r) * SR_RYS_NA + ia) * SR_RYS_DEG_A1) * 2;
                double vr, vw;
                sr_rys_eval_1d_cheb_pair(c_pair, ta, vr, vw);
                rw[(2 * r) * block_size] = fma(vr, inv_x, low2);
                rw[(2 * r + 1) * block_size] = w_prefac * vw;
            }
        }
        return n_sr;
    }

    if ((desc.allow_fallback || !WITH_EXP_MY) && (low < ord.low_lo || low > ord.low_hi)) {
        rys_roots_rs(2 * n_sr, theta, rr, -fabs(omega), rw, block_size, rt_id, stride);
        if (!WITH_EXP_MY || sr_factor != 1.0) {
            double scale = (WITH_EXP_MY ? 1.0 : exp(Y)) * sr_factor;
            for (int r = rt_id; r < 2 * n_sr; r += stride) {
                rw[(2 * r + 1) * block_size] *= scale;
            }
        }
        return 2 * n_sr;
    }

    if (rt_id < n_sr) {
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

        double tx[8], ty[8];
        sr_rys_cheb_basis7(uT, tx);
        sr_rys_cheb_basis7(uS, ty);
        double w_scale = (one_m_low2 / (1.0 + low)) * exp_mY;

        for (int r = rt_id; r < n_sr; r += stride) {
            size_t patch_idx = (size_t)ord.patch_base + ((size_t)r * ord.ns + is_) * ord.nt + it;
            const double * __restrict__ c_pair = desc.table_2d + patch_idx * (SR_RYS_COEFFS_2D * 2);
            double vr, vw;
            sr_rys_eval_2d_cheb_pair(c_pair, tx, ty, vr, vw);
            rw[(2 * r) * block_size] = fma(one_m_low2, vr, low2);
            rw[(2 * r + 1) * block_size] = w_scale * vw;
        }
    }
    return n_sr;
}

// Register-resident nroots = 1 with precomputed (low2, one_m_low2, low) outside image loop
__device__ __forceinline__
int sr_rys_root1_pre(double theta, double rr, double low2, double one_m_low2, double low,
                     double Kab, double &r0, double &w0_with_kab)
{
    double x = theta * rr;
    double Y = low2 * x;
    if (Kab + Y > SR_RYS_Y_CUTOFF || one_m_low2 <= 1e-15) {
        r0 = low2;
        w0_with_kab = 0.0;
        return 0;
    }
    double T = one_m_low2 * x;
    double exp_mKY = exp(-(Kab + Y));
    sr_rys_root1_core(x, low2, one_m_low2, low, T, exp_mKY, r0, w0_with_kab);
    return 1;
}

// Precomputed per-(ai, aj, ak) state for register-resident nroots = 2 across lattice images
struct SR_RysPre2 {
    double low2;
    double one_m_low2;
    double w_low_fac;
    double ty[8];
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
void sr_rys_precompute2(double theta, double omega2, const SR_RysTableDesc &desc, SR_RysPre2 &pre)
{
    double inv_denom = 1.0 / (omega2 + theta);
    pre.low2 = omega2 * inv_denom;
    pre.one_m_low2 = theta * inv_denom;
    double low = sqrt(pre.low2);
    pre.w_low_fac = pre.one_m_low2 / (1.0 + low);
    const SR_RysOrderDesc &ord = desc.ord[2];
    pre.nt = ord.nt;
    pre.tcut = ord.tcut;
    pre.dtau = ord.dtau;
    pre.inv_dtau = ord.inv_dtau;
    pre.asymp_base = desc.table_asymp + ((size_t)ord.asymp_base * SR_RYS_NA * SR_RYS_DEG_A1) * 2;
    if (desc.n_max_active >= 2 && (!desc.allow_fallback || (low >= ord.low_lo && low <= ord.low_hi))) {
        pre.in_band = 1;
        double sig = sqrt(low);
        double sig_rel = sig - ord.sig_min;
        int is_ = (int)(sig_rel * ord.inv_dsig);
        if (is_ < 0) is_ = 0;
        if (is_ >= ord.ns) is_ = ord.ns - 1;
        double uS = (sig_rel - is_ * ord.dsig) * (2.0 * ord.inv_dsig) - 1.0;
        sr_rys_cheb_basis7(uS, pre.ty);
        size_t base0 = (size_t)ord.patch_base + (size_t)is_ * ord.nt;
        size_t base1 = (size_t)ord.patch_base + (size_t)(ord.ns + is_) * ord.nt;
        pre.row0 = desc.table_2d + base0 * (SR_RYS_COEFFS_2D * 2);
        pre.row1 = desc.table_2d + base1 * (SR_RYS_COEFFS_2D * 2);
    } else {
        pre.in_band = 0;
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
        double ta[14];
        sr_rys_cheb_basis13(uA, ta);
        double inv_x = 1.0 / x;
        double w_prefac = exp_mKY * sqrt(inv_x);
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const double * __restrict__ c_pair =
                pre.asymp_base + (((size_t)r * SR_RYS_NA + ia) * SR_RYS_DEG_A1) * 2;
            double vr, vw;
            sr_rys_eval_1d_cheb_pair(c_pair, ta, vr, vw);
            r_out[r] = fma(vr, inv_x, pre.low2);
            w_out[r] = w_prefac * vw;
        }
        return 2;
    }
    if (__builtin_expect(pre.in_band, 1)) {
        double tau = T / (T + SR_RYS_CT);
        int it = (int)(tau * pre.inv_dtau);
        if (it < 0) it = 0;
        if (it >= pre.nt) it = pre.nt - 1;
        double uT = (tau - it * pre.dtau) * (2.0 * pre.inv_dtau) - 1.0;
        double tx[8];
        sr_rys_cheb_basis7(uT, tx);
        double w_scale = pre.w_low_fac * exp_mKY;
        size_t off = (size_t)it * (SR_RYS_COEFFS_2D * 2);
        double vr0, vw0, vr1, vw1;
        sr_rys_eval_2d_cheb_pair(pre.row0 + off, tx, pre.ty, vr0, vw0);
        sr_rys_eval_2d_cheb_pair(pre.row1 + off, tx, pre.ty, vr1, vw1);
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
