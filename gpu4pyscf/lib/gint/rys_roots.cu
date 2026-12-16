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

// GINT accepts full- and long-range operators. Its basis cache can be
// reused with different omega values, so bind omega only for this evaluation.
__device__ __forceinline__
static void GINTrys_pair(int n, int i, double theta, double x, double omega,
                         double &u, double &w)
{
    double r;
    rys_regular_pair(c_bpcache.rys, n, i, theta, x, omega, r, w);
    u = r / (1 - r);
}

template <int NROOTS> __device__
static void GINTrys_root(double theta, double x, double omega, double *rw)
{
    for (int i = 0; i < NROOTS; ++i) {
        GINTrys_pair(NROOTS, i, theta, x, omega, rw[i], rw[i+NROOTS]);
    }
}

__device__
static void GINTrys_root(int nroots, double theta, double x, double omega, double *rw)
{
    setup_context();
    GINTrys_pair(nroots, threadIdx_x % nroots, theta, x, omega, rw[0], rw[1]);
}
