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

// Host code: the shell pairs of a basis with their primitive pairs and
// Hermite tables, grouped by pair class, for the kernels in sgx.cu.

#include <limits.h>
#include <stdio.h>
#include <string.h>
#include <algorithm>
#include <exception>
#include <vector>
#include "sgx.cuh"

namespace {

struct PairData {
    std::vector<Shell> shells;
    std::vector<ShellPair> pairs;
    std::vector<PrimPair> prims;
    std::vector<double> hermite_E;
    int class_offset[NPAIR_CLASSES + 1] = {};
};

// bas: nshells x 3 ints (l, nprim, ao_offset); the primitives of shell s follow
// those of shell s - 1 in exponents and coefficients.
PairData make_pair_data(const int *bas, const double *centers, const double *exponents,
                        const double *coefficients, int nshells)
{
    PairData data;
    int prim_offset = 0;
    for (int s = 0; s < nshells; ++s) {
        Shell sh;
        sh.l = bas[3 * s];
        sh.nprim = bas[3 * s + 1];
        sh.ao_offset = bas[3 * s + 2];
        sh.prim_offset = prim_offset;
        prim_offset += sh.nprim;
        for (int d = 0; d < 3; ++d) {
            sh.center[d] = centers[3 * s + d];
        }
        data.shells.push_back(sh);
    }

    for (int i = 0; i < nshells; ++i) {
        for (int j = 0; j <= i; ++j) {
            // The shell with the higher l goes first, so all E tables of a
            // class have the same (la, lb) layout.
            const bool swap = data.shells[i].l < data.shells[j].l;
            const int ia = swap ? j : i;
            const int ib = swap ? i : j;
            const Shell &sa = data.shells[ia];
            const Shell &sb = data.shells[ib];
            const int la = sa.l;
            const int lb = sb.l;
            double ab[3];
            for (int d = 0; d < 3; ++d) {
                ab[d] = sa.center[d] - sb.center[d];
            }
            const double ab2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];

            ShellPair pair{ia, ib, (int)data.prims.size(), 0, 0.};
            for (int ip = 0; ip < sa.nprim; ++ip) {
                const double alpha = exponents[sa.prim_offset + ip];
                const double ca = coefficients[sa.prim_offset + ip];
                for (int jp = 0; jp < sb.nprim; ++jp) {
                    const double beta = exponents[sb.prim_offset + jp];
                    const double cb = coefficients[sb.prim_offset + jp];
                    const double p = alpha + beta;
                    const double mu = alpha * beta / p;
                    const double prefactor = 2. * M_PI / p * ca * cb;
                    const double pair_size = fabs(prefactor) * exp(-mu * ab2);
                    if (pair_size < PRIM_PAIR_CUTOFF) {
                        continue;
                    }

                    PrimPair pp;
                    pp.p = p;
                    pp.prefactor = prefactor;
                    pp.prefactor_ab = prefactor;
                    pp.e_offset = (int)data.hermite_E.size();
                    for (int d = 0; d < 3; ++d) {
                        pp.P[d] = (alpha * sa.center[d] + beta * sb.center[d]) / p;
                        double E[SGX_LMAX + 1][SGX_LMAX + 1][HERMITE_DIM];
                        hermite_coefficients(la, lb, p, mu, ab[d], pp.P[d] - sa.center[d],
                                             pp.P[d] - sb.center[d], E);
                        pp.prefactor_ab *= E[0][0][0];
                        for (int a = 0; a <= la; ++a) {
                            for (int b = 0; b <= lb; ++b) {
                                for (int t = 0; t <= la + lb; ++t) {
                                    data.hermite_E.push_back(E[a][b][t]);
                                }
                            }
                        }
                    }
                    data.prims.push_back(pp);
                    ++pair.nprim;

                    // pair_size (|P - A| + s)^la (|P - B| + s)^lb, s = 1.2 / sqrt(p)
                    // about the width of the product Gaussian: an upper bound of
                    // |A| for two s shells (F_0 <= 1), an estimate for p and d.
                    double pa2 = 0.;
                    double pb2 = 0.;
                    for (int d = 0; d < 3; ++d) {
                        pa2 += (pp.P[d] - sa.center[d]) * (pp.P[d] - sa.center[d]);
                        pb2 += (pp.P[d] - sb.center[d]) * (pp.P[d] - sb.center[d]);
                    }
                    const double s = 1.2 / sqrt(p);
                    pair.bound += pair_size * (int_pow(sqrt(pa2) + s, la) * int_pow(sqrt(pb2) + s, lb));
                }
            }
            // times the functions in a row or column of A
            pair.bound *= std::max(ncart(la), ncart(lb));
            if (pair.nprim > 0) {
                data.pairs.push_back(pair);
            }
        }
    }

    // One contiguous range of pairs per class, (i, j) order kept inside a class.
    auto class_of = [&data](const ShellPair &pair) {
        return pair_class(data.shells[pair.i].l, data.shells[pair.j].l);
    };
    std::stable_sort(data.pairs.begin(), data.pairs.end(),
                     [&class_of](const ShellPair &a, const ShellPair &b) { return class_of(a) < class_of(b); });
    for (const ShellPair &pair : data.pairs) {
        ++data.class_offset[class_of(pair) + 1];
    }
    for (int c = 0; c < NPAIR_CLASSES; ++c) {
        data.class_offset[c + 1] += data.class_offset[c];
    }
    return data;
}

template <typename T>
void copy_out(T *out, const std::vector<T> &values)
{
    if (!values.empty()) {
        memcpy(out, values.data(), values.size() * sizeof(T));
    }
}

} // namespace

extern "C" {
// Called twice. With shells NULL it writes sizes only:
//   sizes[0..2]   number of shell pairs, primitive pairs and Hermite table entries
//   sizes[3..5]   sizeof(Shell), sizeof(ShellPair), sizeof(PrimPair)
//   sizes[6..12]  class_offset: class c is pairs[class_offset[c] .. class_offset[c+1])
// Then, with host buffers of those sizes, it fills shells (nshells), pairs,
// prims and hermite_E.
int SGXpair_data(int *sizes, Shell *shells, ShellPair *pairs, PrimPair *prims, double *hermite_E,
                 const int *bas, const double *centers, const double *exponents,
                 const double *coefficients, int nshells)
{
    for (int s = 0; s < nshells; ++s) {
        if (bas[3 * s] < 0 || bas[3 * s] > SGX_LMAX || bas[3 * s + 1] <= 0) {
            fprintf(stderr, "SGXpair_data: shell %d has l = %d, nprim = %d\n", s, bas[3 * s], bas[3 * s + 1]);
            return 1;
        }
    }
    try {
        const PairData data = make_pair_data(bas, centers, exponents, coefficients, nshells);
        if (data.hermite_E.size() > INT_MAX) {
            fprintf(stderr, "SGXpair_data: more than INT_MAX Hermite table entries\n");
            return 1;
        }
        if (shells == NULL) {
            sizes[0] = (int)data.pairs.size();
            sizes[1] = (int)data.prims.size();
            sizes[2] = (int)data.hermite_E.size();
            sizes[3] = sizeof(Shell);
            sizes[4] = sizeof(ShellPair);
            sizes[5] = sizeof(PrimPair);
            std::copy(data.class_offset, data.class_offset + NPAIR_CLASSES + 1, sizes + 6);
            return 0;
        }
        copy_out(shells, data.shells);
        copy_out(pairs, data.pairs);
        copy_out(prims, data.prims);
        copy_out(hermite_E, data.hermite_E);
    } catch (const std::exception &e) {
        fprintf(stderr, "SGXpair_data: %s\n", e.what());
        return 1;
    }
    return 0;
}
}
