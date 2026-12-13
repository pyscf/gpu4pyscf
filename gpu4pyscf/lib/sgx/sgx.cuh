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

// Seminumerical exchange (sgX) on a grid r_g with weights w_g:
//   X[g][mu]  = phi_mu(r_g)
//   F         = (X D) * w
//   G[g][nu]  = sum_sigma A_{nu sigma}(r_g) F[g][sigma]
//   K         = X^T G, symmetrized
// with the pair potential A_{nu sigma}(C) = int phi_nu(r) phi_sigma(r) / |r - C| dr.
// The basis is Cartesian with s, p and d shells, one contraction per shell,
// and the coefficients include the normalization (gpu4pyscf/sgx/sgx.py).
// This header holds what the host pair data (pair_data.cu) and the kernels
// (sgx.cu) share.

#pragma once

#include <math.h>

constexpr int SGX_LMAX = 2;

__host__ __device__ constexpr int ncart(int l) { return (l + 1) * (l + 2) / 2; }

// Shell pairs are grouped by class, l_i >= l_j: ss, ps, pp, ds, dp, dd.
constexpr int NPAIR_CLASSES = (SGX_LMAX + 1) * (SGX_LMAX + 2) / 2;
__host__ __device__ constexpr int pair_class(int la, int lb) { return la * (la + 1) / 2 + lb; }

// Grid points per CUDA block in the screening (Fmax) and in contract_potential.
constexpr int GRID_POINTS_PER_BLOCK = 128;

// A primitive pair is dropped when |c_a c_b| (2 pi / p) exp(-mu |A - B|^2) is
// below PRIM_PAIR_CUTOFF. A shell pair is skipped on a block of grid points when
// bound_ij * max(Fmax_i, Fmax_j) <= DENSITY_SCREEN_CUTOFF (Fmax: largest |F| of
// the shell's functions on the block).
constexpr double PRIM_PAIR_CUTOFF = 1e-14;
constexpr double DENSITY_SCREEN_CUTOFF = 1e-14;

struct Shell {
    int l;
    int nprim;
    int prim_offset;  // first primitive in the exponent and coefficient arrays
    int ao_offset;    // first Cartesian function
    double center[3];
};

// Shells i and j with l_i >= l_j, and their surviving primitive pairs
// prims[prim_offset .. prim_offset + nprim).
struct ShellPair {
    int i;
    int j;
    int prim_offset;
    int nprim;
    double bound;  // estimate of the largest |A_ij| times the functions per row
};

// The grid-independent part of a primitive pair (exponents a, b on centers A, B):
//   p = a + b, P = (a A + b B) / p, prefactor = c_a c_b 2 pi / p,
//   prefactor_ab = prefactor exp(-a b |A - B|^2 / p),
// and the Hermite tables E^x, E^y, E^z at hermite_E + e_offset
// (layout: hermite_table_index).
struct PrimPair {
    double P[3];
    double p;
    double prefactor;
    double prefactor_ab;
    int e_offset;
};

__host__ __device__ inline double int_pow(double x, int n)
{
    double result = 1.;
    for (int k = 0; k < n; ++k) {
        result *= x;
    }
    return result;
}

// The ncart(sh.l) values at r of one shell, in PySCF's Cartesian order
// (d: xx, xy, xz, yy, yz, zz).
__host__ __device__ inline void eval_shell(const Shell &sh, const double *exponents,
                                           const double *coefficients, const double r[3],
                                           double *values)
{
    const double dx = r[0] - sh.center[0];
    const double dy = r[1] - sh.center[1];
    const double dz = r[2] - sh.center[2];
    const double r2 = dx * dx + dy * dy + dz * dz;
    double radial = 0.;
    for (int p = 0; p < sh.nprim; ++p) {
        radial += coefficients[sh.prim_offset + p] * exp(-exponents[sh.prim_offset + p] * r2);
    }
    int k = 0;
    for (int lx = sh.l; lx >= 0; --lx) {
        for (int ly = sh.l - lx; ly >= 0; --ly) {
            const int lz = sh.l - lx - ly;
            values[k++] = radial * int_pow(dx, lx) * int_pow(dy, ly) * int_pow(dz, lz);
        }
    }
}

// McMurchie-Davidson scheme (Helgaker, Jorgensen, Olsen, Molecular
// Electronic-Structure Theory, sections 9.5 and 9.9).
constexpr int HERMITE_DIM = 2 * SGX_LMAX + 1;

__host__ __device__ constexpr int hermite_table_size(int la, int lb) { return (la + 1) * (lb + 1) * (la + lb + 1); }

__host__ __device__ constexpr int hermite_table_index(int la, int lb, int i, int j, int t)
{
    return (i * (lb + 1) + j) * (la + lb + 1) + t;
}

// Hermite expansion coefficients along one axis, i <= la, j <= lb (eqs. 9.5.6, 9.5.7):
//   E[0][0][0]   = exp(-mu x_ab^2)
//   E[i+1][j][t] = E[i][j][t-1] / (2p) + x_pa E[i][j][t] + (t+1) E[i][j][t+1]
//   E[i][j+1][t] = E[i][j][t-1] / (2p) + x_pb E[i][j][t] + (t+1) E[i][j][t+1]
__host__ __device__ inline void hermite_coefficients(int la, int lb, double p, double mu,
                                                     double x_ab, double x_pa, double x_pb,
                                                     double E[SGX_LMAX + 1][SGX_LMAX + 1][HERMITE_DIM])
{
    for (int i = 0; i <= SGX_LMAX; ++i) {
        for (int j = 0; j <= SGX_LMAX; ++j) {
            for (int t = 0; t < HERMITE_DIM; ++t) {
                E[i][j][t] = 0.;
            }
        }
    }
    E[0][0][0] = exp(-mu * x_ab * x_ab);
    const double one_over_2p = .5 / p;
    for (int i = 0; i <= la; ++i) {
        for (int j = 0; j <= lb; ++j) {
            if (i == 0 && j == 0) {
                continue;
            }
            // (i, j) from (i - 1, j) when i > 0, otherwise from (0, j - 1)
            const int pi = (i > 0) ? i - 1 : 0;
            const int pj = (i > 0) ? j : j - 1;
            const double x = (i > 0) ? x_pa : x_pb;
            const int tmax_prev = pi + pj;
            for (int t = 0; t <= i + j; ++t) {
                double e = 0.;
                if (t > 0) {
                    e += one_over_2p * E[pi][pj][t - 1];
                }
                if (t <= tmax_prev) {
                    e += x * E[pi][pj][t];
                }
                if (t + 1 <= tmax_prev) {
                    e += (t + 1) * E[pi][pj][t + 1];
                }
                E[i][j][t] = e;
            }
        }
    }
}
