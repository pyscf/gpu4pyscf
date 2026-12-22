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
#include "rys/rys_desc.h"

#define RYS_MAX_ROOTS 10
#define RYS_INTERVALS 48
#define RYS_CT 22.0
#define RYS_PATCH_DOUBLES 16
#define RYS_PAIRS (RYS_MAX_ROOTS * (RYS_MAX_ROOTS + 1) / 2)

__device__ __forceinline__
void rys_eval_poly9(const double * __restrict__ c_bin, double uA,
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

// The final RYS_PAIRS double2 values hold the infinite-interval rule.
__device__ __forceinline__
void rys_root_pair(const double *table, int n, int i, double x, double &r, double &w)
{
    int base = n * (n - 1) / 2;
    double cut = 35 + 5 * n;
    if (x > cut) {
        const double *tail = table + RYS_PAIRS * RYS_INTERVALS * RYS_PATCH_DOUBLES;
        r = tail[2 * (base + i)] / x;
        w = tail[2 * (base + i) + 1] / sqrt(x);
        return;
    }
    double t = x / (x + RYS_CT) * (RYS_INTERVALS * (cut + RYS_CT) / cut);
    int it = min((int)t, RYS_INTERVALS - 1);
    double u = 2 * (t - it) - 1;
    int patch = base * RYS_INTERVALS + it * n + i;
    rys_eval_poly9(table + patch * RYS_PATCH_DOUBLES, u, r, w);
}

// The LR substitution u = a*v scales both the argument and the squared root.
__device__ __forceinline__
void rys_regular_pair(const double *table, int n, int i, double theta, double x,
                      double omega, double &r, double &w)
{
    if (omega > 0) {
        double omega2 = omega * omega;
        double a2 = omega2 / (omega2 + theta);
        rys_root_pair(table, n, i, a2 * x, r, w);
        r *= a2;
        w *= sqrt(a2);
    } else {
        rys_root_pair(table, n, i, x, r, w);
    }
}
