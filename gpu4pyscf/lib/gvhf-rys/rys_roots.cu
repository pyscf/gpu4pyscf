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

#pragma once

#include "rys/rys_roots.cuh"

__device__
static void rys_roots(const double *table, int nroots, double x, double *rw,
                      int block_size, int rt_id, int stride)
{
    for (int i = rt_id; i < nroots; i += stride) {
        double r, w;
        rys_root_pair(table, nroots, i, x, r, w);
        rw[2*i*block_size] = r;
        rw[(2*i+1)*block_size] = w;
    }
}

// rys_roots for range-separation Coulomb
__device__ __forceinline__
void rys_roots_rs(const double *table, int nroots, double theta, double rr, double omega,
                  double *rw, int block_size, int rt_id, int stride)
{
    setup_context();
    double theta_rr = theta * rr;
    if (omega == 0) {
        rys_roots(table, nroots, theta_rr, rw, block_size, rt_id, stride);
    } else if (omega > 0) {
        double theta_fac = omega * omega / (omega * omega + theta);
        rys_roots(table, nroots, theta_fac*theta_rr, rw, block_size, rt_id, stride);
        if (stride != 1) __syncthreads();
        double sqrt_theta_fac = sqrt(theta_fac);
        for (int irys = rt_id; irys < nroots; irys+=stride) {
            rw[ irys*2   *block_size] *= theta_fac;
            rw[(irys*2+1)*block_size] *= sqrt_theta_fac;
        }
    } else {
        int _nroots = nroots / 2;
        rys_roots(table, _nroots, theta_rr, rw, block_size, rt_id, stride);
        double theta_fac = omega * omega / (omega * omega + theta);
        double *rw1 = rw + nroots*block_size;
        rys_roots(table, _nroots, theta_fac*theta_rr, rw1, block_size, rt_id, stride);
        if (stride != 1) __syncthreads();
        double sqrt_theta_fac = -sqrt(theta_fac);
        for (int irys = rt_id; irys < _nroots; irys+=stride) {
            rw1[ irys*2   *block_size] *= theta_fac;
            rw1[(irys*2+1)*block_size] *= sqrt_theta_fac;
        }
    }
}
