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

#include "rys/rsh_rys_roots.cuh"

// SR Rys data shared by all periodic images of a primitive triple (ai, aj, ak).
// The exponents fix low = |omega| / sqrt(omega^2 + theta) and sigma = sqrt(low).
// Each image sets x = theta * |P-Q|^2, Y = low^2 * x and T = (1-low^2) * x.
// The regular table uses (sigma, tau) with tau = T / (T + SR_RYS_CT).
struct SR_RysPre {
    double low2;              // low^2, the lower bound of the quadrature variable t^2
    double one_m_low2;        // Maps a regular table root v to low^2 + (1 - low^2) * v
    double w_low_fac;         // 1 - low, the integration interval length for regular weights
    double uS;                // Local coordinate in [-1, 1] within the sigma bin
    const double *row0;       // First root-weight pair's patches for this sigma bin, ordered by tau
    int row_stride;           // Distance in doubles between consecutive roots at fixed sigma
    const double *asymp_base; // 1D coefficients for this order, indexed by root then sqrt(Y) bin
    int nt;                   // Number of tau bins per row
    double tcut;              // Use the 1D asymptotic table when T >= tcut
    double dtau;              // Width of a tau bin
    double inv_dtau;          // 1 / dtau
};

__device__ __forceinline__
void sr_rys_precompute(int nroots, double theta, double abs_om, double omega2,
                       const RysTableDesc &desc, SR_RysPre &pre)
{
    double s_tot = omega2 + theta;
    double inv_s = rsqrt(s_tot);
    inv_s = fma(inv_s, 0.5 * fma(-s_tot, inv_s * inv_s, 1.0), inv_s);
    double inv_denom = inv_s * inv_s;
    double low = abs_om * inv_s;
    pre.low2 = low * low;
    pre.one_m_low2 = theta * inv_denom;
    // Near low = 1, rounding error in low can dominate the small difference 1 - low.
    // Use (1 - low^2) / (1 + low) with the numerator computed directly from theta.
    pre.w_low_fac = (low <= 0.90) ? (1.0 - low) : (pre.one_m_low2 / (1.0 + low));
    const RysOrderDesc &ord = desc.ord[nroots];
    pre.nt = ord.nt;
    pre.tcut = ord.tcut;
    pre.dtau = ord.dtau;
    pre.inv_dtau = ord.inv_dtau;
    pre.asymp_base = desc.table_asymp + ((size_t)ord.asymp_base * SR_RYS_NA * SR_RYS_1D_COEFF_STRIDE);
    double sig = sqrt(low);
    int is_ = (int)(sig * ord.inv_dsig);
    if (is_ < 0) is_ = 0;
    if (is_ >= ord.ns) is_ = ord.ns - 1;
    pre.uS = (sig - is_ * ord.dsig) * (2.0 * ord.inv_dsig) - 1.0;
    size_t base0 = (size_t)ord.patch_base + (size_t)is_ * ord.nt;
    pre.row0 = desc.table_2d + base0 * SR_RYS_2D_COEFF_STRIDE;
    pre.row_stride = ord.ns * ord.nt * SR_RYS_2D_COEFF_STRIDE;
}

__device__ __forceinline__
bool sr_rys_roots_eval(int nroots, double theta, double rr, double Kab,
                       const SR_RysPre &pre, double *r_out, double *w_out)
{
    double x = theta * rr;
    double Y = pre.low2 * x;
    if (Kab + Y > SR_RYS_Y_CUTOFF || pre.one_m_low2 <= 1e-15) {
        return false;
    }
    double T = pre.one_m_low2 * x;
    double exp_mKY = exp(-(Kab + Y));
    if (T >= pre.tcut) {
        double inv_x = 1.0 / x;
        sr_rys_eval_asymp(nroots, pre.asymp_base, sqrt(Y), pre.low2, inv_x,
                          exp_mKY * sqrt(inv_x), r_out, w_out, 1, 0, 1);
    } else {
        sr_rys_eval_regular(nroots, pre, pre.row_stride,
                            pre.row0, T, pre.uS, pre.low2, pre.one_m_low2,
                            pre.w_low_fac * exp_mKY, r_out, w_out, 1, 0, 1);
    }
    return true;
}
