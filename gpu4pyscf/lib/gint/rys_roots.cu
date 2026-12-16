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

#include "gvhf-rys/rys_roots.cuh"
// Backend macros for the converted helpers below.

#define SQRTPIE4        .8862269254527580136
#define PIE4            .7853981633974483096

template <int NROOTS> __device__
static void GINTrys_root(double x, double *rw)
{
    constexpr int off = NROOTS * (NROOTS - 1) / 2;

    if (x<3.0e-7){
        for (int rt_id = 0; rt_id < NROOTS; ++rt_id) {
            const double r = ROOT_SMALLX_R0[off+rt_id] + ROOT_SMALLX_R1[off+rt_id] * x;
            const double w = ROOT_SMALLX_W0[off+rt_id] + ROOT_SMALLX_W1[off+rt_id] * x;
            rw[rt_id] = r / (1 - r);
            rw[rt_id+NROOTS] = w;
        }
        return;
    }

    if (x>35+NROOTS*5){
        const double t = sqrt(PIE4/x);
        for (int rt_id = 0; rt_id < NROOTS; ++rt_id) {
            const double r = ROOT_LARGEX_R_DATA[off+rt_id] / x;
            const double w = ROOT_LARGEX_W_DATA[off+rt_id] * t;
            rw[rt_id] = r / (1 - r);
            rw[rt_id+NROOTS] = w;
        }
        return;
    }

    const int it = (int)(x * .4);
    const double u = (x - it * 2.5) * 0.8 - 1.;
    const double u2 = u * 2.;
    // Transposed [it][i][DEGREE1] layout with +1 double2 pad per interval
    // to keep both i-stride (7) and it-stride (14*NROOTS+1) odd in double2.
    constexpr int stride_it = (DEGREE1 / 2) * (2 * NROOTS) + 1;
    const double2 *base_it = reinterpret_cast<const double2 *>(ROOT_RW_DATA)
        + INTERVALS * ((DEGREE1 / 2) * NROOTS * (NROOTS - 1) + (NROOTS - 1))
        + it * stride_it;

    for (int rt_id = 0; rt_id < NROOTS; ++rt_id) {
        const double2 *c2p = base_it + (2 * rt_id) * (DEGREE1 / 2);
        double2 p = rys_ldg_d2(&c2p[DEGREE1 / 2 - 1]);
        double c0 = D2Y(p);
        double c1 = D2X(p);
        double c2, c3;
#pragma unroll
        for (int k = DEGREE1 / 2 - 2; k >= 0; --k) {
            p = rys_ldg_d2(&c2p[k]);
            c2 = D2Y(p) - c1;
            c3 = c0 + c1*u2;
            c1 = c2 + c3*u2;
            c0 = D2X(p) - c3;
        }
        double r = c0 + c1*u;

        // For weights
        c2p = base_it + (2 * rt_id + 1) * (DEGREE1 / 2);
        p = rys_ldg_d2(&c2p[DEGREE1 / 2 - 1]);
        c0 = D2Y(p);
        c1 = D2X(p);
#pragma unroll
        for (int k = DEGREE1 / 2 - 2; k >= 0; --k) {
            p = rys_ldg_d2(&c2p[k]);
            c2 = D2Y(p) - c1;
            c3 = c0 + c1*u2;
            c1 = c2 + c3*u2;
            c0 = D2X(p) - c3;
        }
        double w = c0 + c1*u;

        rw[rt_id] = r / (1 - r);
        rw[rt_id+NROOTS] = w;
    }
}

template<> __device__
inline void GINTrys_root<1>(double x, double *rw)
{
    double tt = sqrt(x);
    double fmt0 = SQRTPIE4 / tt * erf(tt);
    rw[1] = fmt0;
    double e = exp(-x);
    double b = .5 / x;
    double fmt1 = b * (fmt0 - e);
    rw[0] = fmt1 / (fmt0 - fmt1);
    return;
}

template <int NROOTS> __device__
inline void GINTscale_u(double *u, double theta)
{
# pragma unroll
    for(int i = 0; i < NROOTS; i++){
        u[i] /= u[i] + 1 - u[i] * theta;
    }
}

__device__
static void GINTrys_root(int nroots, double x, double *rw)
{
    setup_context();
    const int gint_tx = threadIdx_x;
    // roots and weights are distributed in each thread
    const int off = nroots * (nroots - 1) / 2;
    const int rt_id = gint_tx % nroots;
    if (x<3.0e-7){
        const double r = ROOT_SMALLX_R0[off+rt_id] + ROOT_SMALLX_R1[off+rt_id] * x;
        const double w = ROOT_SMALLX_W0[off+rt_id] + ROOT_SMALLX_W1[off+rt_id] * x;
        rw[0] = r / (1 - r);
        rw[1] = w;
        return;
    }

    if (x>35+nroots*5){
        const double t = sqrt(PIE4/x);
        const double r = ROOT_LARGEX_R_DATA[off+rt_id] / x;
        const double w = ROOT_LARGEX_W_DATA[off+rt_id] * t;
        rw[0] = r / (1 - r);
        rw[1] = w;
        return;
    }

    const int it = (int)(x * .4);
    const double u = (x - it * 2.5) * 0.8 - 1.;
    const double u2 = u * 2.;
    const int stride_it = (DEGREE1 / 2) * (2 * nroots) + 1;
    const double2 *base_it = reinterpret_cast<const double2 *>(ROOT_RW_DATA)
        + INTERVALS * ((DEGREE1 / 2) * nroots * (nroots - 1) + (nroots - 1))
        + it * stride_it;

    const double2 *c2p = base_it + (2 * rt_id) * (DEGREE1 / 2);
    double2 p = rys_ldg_d2(&c2p[DEGREE1 / 2 - 1]);
    double c0 = D2Y(p);
    double c1 = D2X(p);
    double c2, c3;
#pragma unroll
    for (int k = DEGREE1 / 2 - 2; k >= 0; --k) {
        p = rys_ldg_d2(&c2p[k]);
        c2 = D2Y(p) - c1;
        c3 = c0 + c1*u2;
        c1 = c2 + c3*u2;
        c0 = D2X(p) - c3;
    }
    double r = c0 + c1*u;

    // For weights
    c2p = base_it + (2 * rt_id + 1) * (DEGREE1 / 2);
    p = rys_ldg_d2(&c2p[DEGREE1 / 2 - 1]);
    c0 = D2Y(p);
    c1 = D2X(p);
#pragma unroll
    for (int k = DEGREE1 / 2 - 2; k >= 0; --k) {
        p = rys_ldg_d2(&c2p[k]);
        c2 = D2Y(p) - c1;
        c3 = c0 + c1*u2;
        c1 = c2 + c3*u2;
        c0 = D2X(p) - c3;
    }
    double w = c0 + c1*u;

    rw[0] = r / (1 - r);
    rw[1] = w;
}
