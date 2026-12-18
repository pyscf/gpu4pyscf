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

// The pair potential A[a][b] = int phi_a(r) phi_b(r) / |r - C| dr of one shell
// pair at the point C, from its precomputed primitive pairs (sgx.cuh).

#pragma once

#include "sgx.cuh"

// For T >= BOYS_FAR_FIELD, erf(sqrt(T)) = 1 and exp(-T) < 3e-20, so
//   F_n(T) = (2n-1)!! / 2^(n+1) sqrt(pi / T^(2n+1))
// to about 2e-15 for n <= 4.
constexpr double BOYS_FAR_FIELD = 45.;
// Below BOYS_SWITCH the series and the downward recursion, above it the upward recursion.
constexpr double BOYS_SWITCH = 12.;

// F_0(T) = sqrt(pi / T) erf(sqrt(T)) / 2; its Taylor series 1 - T / 3 near T = 0.
__device__ inline double boys_f0(double T)
{
    if (T >= BOYS_FAR_FIELD) {
        return .5 * sqrt(M_PI / T);
    }
    if (T < 1e-8) {
        return 1. - T / 3.;
    }
    const double s = sqrt(T);
    return .5 * sqrt(M_PI) * erf(s) / s;
}

// F_0(T) .. F_nmax(T), relative error near 1e-15 for nmax <= 8.
__device__ inline void boys_function(int nmax, double T, double *F)
{
    if (T >= BOYS_FAR_FIELD) {
        F[0] = .5 * sqrt(M_PI / T);
        for (int n = 0; n < nmax; ++n) {
            F[n + 1] = (2 * n + 1) * F[n] / (2. * T);
        }
        return;
    }
    const double exp_minus_t = exp(-T);
    if (T < BOYS_SWITCH) {
        // F_nmax = exp(-T) sum_k (2T)^k / ((2 nmax + 1)(2 nmax + 3) ... (2 nmax + 2k + 1))
        double term = 1. / (2 * nmax + 1);
        double sum = term;
        for (int k = 1; term > 1e-17 * sum; ++k) {
            term *= 2. * T / (2 * nmax + 2 * k + 1);
            sum += term;
        }
        F[nmax] = exp_minus_t * sum;
        for (int n = nmax; n > 0; --n) {
            F[n - 1] = (2. * T * F[n] + exp_minus_t) / (2 * n - 1);
        }
    } else {
        F[0] = .5 * sqrt(M_PI / T) * erf(sqrt(T));
        for (int n = 0; n < nmax; ++n) {
            F[n + 1] = ((2 * n + 1) * F[n] - exp_minus_t) / (2. * T);
        }
    }
}

// Hermite Coulomb integrals R[t][u][v] = R^0_tuv, t + u + v <= L (eqs. 9.9.18-9.9.20):
//   R^n_000       = (-2p)^n F_n(p |PC|^2)
//   R^n_{t+1,u,v} = t R^{n+1}_{t-1,u,v} + X_PC R^{n+1}_{t,u,v}, and likewise for u, v.
// Two levels n are alive at a time: even levels in R, odd levels in scratch.
__device__ inline void hermite_coulomb(int L, double p, const double pc[3],
                                       double R[HERMITE_DIM][HERMITE_DIM][HERMITE_DIM])
{
    double F[2 * SGX_LMAX + 1];
    boys_function(L, p * (pc[0] * pc[0] + pc[1] * pc[1] + pc[2] * pc[2]), F);
    double minus_2p_pow[2 * SGX_LMAX + 1];
    minus_2p_pow[0] = 1.;
    for (int n = 1; n <= L; ++n) {
        minus_2p_pow[n] = -2. * p * minus_2p_pow[n - 1];
    }
    double scratch[HERMITE_DIM][HERMITE_DIM][HERMITE_DIM];
#pragma unroll
    for (int n = L; n >= 0; --n) {
        double (*cur)[HERMITE_DIM][HERMITE_DIM] = (n % 2 == 0) ? R : scratch;
        double (*prev)[HERMITE_DIM][HERMITE_DIM] = (n % 2 == 0) ? scratch : R;
        cur[0][0][0] = minus_2p_pow[n] * F[n];
        const int top = L - n;
#pragma unroll
        for (int t = 0; t <= top; ++t) {
            for (int u = 0; u <= top - t; ++u) {
                for (int v = 0; v <= top - t - u; ++v) {
                    if (t > 0) {
                        cur[t][u][v] = pc[0] * prev[t - 1][u][v] + (t > 1 ? (t - 1) * prev[t - 2][u][v] : 0.);
                    } else if (u > 0) {
                        cur[0][u][v] = pc[1] * prev[0][u - 1][v] + (u > 1 ? (u - 1) * prev[0][u - 2][v] : 0.);
                    } else if (v > 0) {
                        cur[0][0][v] = pc[2] * prev[0][0][v - 1] + (v > 1 ? (v - 1) * prev[0][0][v - 2] : 0.);
                    }
                }
            }
        }
    }
}

// ss: A = sum_k prefactor_ab_k F_0(p_k |P_k - C|^2)
__device__ inline double ss_pair_potential(const PrimPair *prims, int nprim, const double C[3])
{
    double A = 0.;
    for (int k = 0; k < nprim; ++k) {
        const PrimPair &pp = prims[k];
        const double x = pp.P[0] - C[0];
        const double y = pp.P[1] - C[1];
        const double z = pp.P[2] - C[2];
        A += pp.prefactor_ab * boys_f0(pp.p * (x * x + y * y + z * z));
    }
    return A;
}

// ps, p shell on center Q:
//   A[d] = sum_k prefactor_ab_k ((P_k - Q)_d F_0(T_k) - (P_k - C)_d F_1(T_k))
__device__ inline void ps_pair_potential(const double Q[3], const PrimPair *prims, int nprim,
                                         const double C[3], double A[3])
{
    A[0] = 0.;
    A[1] = 0.;
    A[2] = 0.;
    for (int k = 0; k < nprim; ++k) {
        const PrimPair &pp = prims[k];
        const double pc[3] = {pp.P[0] - C[0], pp.P[1] - C[1], pp.P[2] - C[2]};
        double F[2];
        boys_function(1, pp.p * (pc[0] * pc[0] + pc[1] * pc[1] + pc[2] * pc[2]), F);
        for (int d = 0; d < 3; ++d) {
            A[d] += pp.prefactor_ab * ((pp.P[d] - Q[d]) * F[0] - pc[d] * F[1]);
        }
    }
}

// The general class: A[a][b] += prefactor sum_tuv E^x_t E^y_u E^z_v R_tuv.
// la and lb are compile-time constants in the kernels, so the loops unroll
// and R and A stay in registers.
__device__ inline void general_pair_potential(int la, int lb, const PrimPair *prims, int nprim,
                                              const double *hermite_E, const double C[3], double *A)
{
    const int nb = ncart(lb);
    const int table_size = hermite_table_size(la, lb);
    for (int k = 0; k < ncart(la) * nb; ++k) {
        A[k] = 0.;
    }
    for (int k = 0; k < nprim; ++k) {
        const PrimPair &pp = prims[k];
        const double *Ex = hermite_E + pp.e_offset;
        const double *Ey = Ex + table_size;
        const double *Ez = Ey + table_size;
        const double pc[3] = {pp.P[0] - C[0], pp.P[1] - C[1], pp.P[2] - C[2]};
        double R[HERMITE_DIM][HERMITE_DIM][HERMITE_DIM];
        hermite_coulomb(la + lb, pp.p, pc, R);
        int a = 0;
#pragma unroll
        for (int ax = la; ax >= 0; --ax) {
#pragma unroll
            for (int ay = la - ax; ay >= 0; --ay) {
                const int az = la - ax - ay;
                int b = 0;
#pragma unroll
                for (int bx = lb; bx >= 0; --bx) {
#pragma unroll
                    for (int by = lb - bx; by >= 0; --by) {
                        const int bz = lb - bx - by;
                        const double *ex = Ex + hermite_table_index(la, lb, ax, bx, 0);
                        const double *ey = Ey + hermite_table_index(la, lb, ay, by, 0);
                        const double *ez = Ez + hermite_table_index(la, lb, az, bz, 0);
                        double sum = 0.;
                        for (int t = 0; t <= ax + bx; ++t) {
                            for (int u = 0; u <= ay + by; ++u) {
                                for (int v = 0; v <= az + bz; ++v) {
                                    sum += ex[t] * ey[u] * ez[v] * R[t][u][v];
                                }
                            }
                        }
                        A[a * nb + b] += pp.prefactor * sum;
                        ++b;
                    }
                }
                ++a;
            }
        }
    }
}

// The pair potential of shells sa (l = la) and sb (l = lb <= la).
__device__ inline void pair_potential(int la, int lb, const Shell &sa, const PrimPair *prims, int nprim,
                                      const double *hermite_E, const double C[3], double *A)
{
    if (la == 0) {
        A[0] = ss_pair_potential(prims, nprim, C);
    } else if (la == 1 && lb == 0) {
        ps_pair_potential(sa.center, prims, nprim, C, A);
    } else {
        general_pair_potential(la, lb, prims, nprim, hermite_E, C, A);
    }
}
