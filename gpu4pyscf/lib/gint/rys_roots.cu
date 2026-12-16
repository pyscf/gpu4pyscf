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

#include "rys/rys_roots.cuh"

template <int NROOTS> __device__
static void GINTrys_root(double x, double *rw)
{
    for (int i = 0; i < NROOTS; ++i) {
        double r, w;
        rys_root_pair(c_bpcache.rys, NROOTS, i, x, r, w);
        rw[i] = r / (1 - r);
        rw[i+NROOTS] = w;
    }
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
    double r, w;
    rys_root_pair(c_bpcache.rys, nroots, threadIdx_x % nroots, x, r, w);
    rw[0] = r / (1 - r);
    rw[1] = w;
}
