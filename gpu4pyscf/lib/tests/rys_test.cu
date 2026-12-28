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

#include "rys/rsh_rys_roots.cuh"

// Exercise the same cooperative writes as the integral kernels, with theta = 1.
extern "C" __global__ void eval_rys_test(RysDesc desc, int n, int count,
                                           const double *x, double *rw)
{
    setup_context();
    int i = global_x;
    if (i >= count * n) return;
    rys_roots(desc, n, 1., x[i / n], rw + (i / n) * 2*n, 1, i % n, n);
}

extern "C" __global__ void eval_sr_rys_test(RysDesc desc, int n, int M,
                                               const double *T_in, const double *low_in,
                                               double *r_out, double *w_out, int *n_used_out)
{
    setup_context();
    int idx = global_x;
    if (idx >= M) return;
    double T = T_in[idx];
    double low = low_in[idx];
    double oml2 = (1.0 - low) * (1.0 + low);
    // At low = 0 use the Coulomb limit. At low = 1 the interval is empty.
    if (low == 1.0) {
        n_used_out[idx] = 0;
        return;
    }
    double omega = low == 0.0 ? 0.0 : 1.0;
    double theta = low == 0.0 ? 1.0 : (omega * omega) * oml2 / (low * low);
    double x = T / oml2;
    double rr = x / theta;
    // Cancel exp(-Y) so the tests can compare scaled moments.
    double Y = low * low * x;
    double rw_loc[2 * SR_RYS_MAX_ORDER];
    int n_used = sr_rys_roots_coop(n, theta, rr, omega, *desc.rsh, rw_loc, 1, 0, 1, exp(Y));
    n_used_out[idx] = n_used;
    for (int k = 0; k < n_used; ++k) {
        r_out[idx * n + k] = rw_loc[2 * k];
        w_out[idx * n + k] = rw_loc[2 * k + 1];
    }
}
