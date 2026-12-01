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

#include <stddef.h>
#include <stdint.h>
#include <limits.h>
#include <stdlib.h>
#include <string.h>
#include "gint/gint.h"

#ifdef __cplusplus
extern "C" {
#endif

#define NOT_INITIALIZED -1

/* Map primitive contributions to contracted (i, image, j) addresses.
 * Preserve orientation and half-weight diagonal primitive shell blocks.
 */
static int pair_recontraction_info(int *inp_idx, int *out_idx, double *coef,
                                   int *orig_ao_pair_id, int *output_lut,
                                   int *cderi_size, uint32_t *bas_ij_idx, int npairs,
                                   int *mapping_orig_shell, int *prim_id_within_shell,
                                   int *recontract_bas, double *recontract_coef,
                                   int *ao_loc, int nbas, int ncells, int nao,
                                   int cart, int input_cart,
                                   const double *c2s, const int *c2s_offsets)
{
    int cderi_npairs = *cderi_size;
    int bvk_nbas = nbas * ncells;
    int count = 0;
    int inp_offset = 0;
    for (int pair_id = 0; pair_id < npairs; pair_id++) {
        uint32_t bas_ij = bas_ij_idx[pair_id];
        int ish = bas_ij / bvk_nbas;
        int jsh = bas_ij - bvk_nbas * ish;
        int jL = jsh / nbas;
        jsh = jsh - jL * nbas;
        int orig_ish = mapping_orig_shell[ish];
        int orig_jsh = mapping_orig_shell[jsh];
        int ip = prim_id_within_shell[ish];
        int jp = prim_id_within_shell[jsh];
        int li = recontract_bas[orig_ish*BAS_SLOTS+ANG_OF];
        int lj = recontract_bas[orig_jsh*BAS_SLOTS+ANG_OF];
        int di = li * 2 + 1;
        int dj = lj * 2 + 1;
        if (cart) {
            di = (li + 1) * (li + 2) / 2;
            dj = (lj + 1) * (lj + 2) / 2;
        }
        int ni = input_cart ? (li+1)*(li+2)/2 : di;
        int nj = input_cart ? (lj+1)*(lj+2)/2 : dj;
        const double *si = c2s + c2s_offsets[li];
        const double *sj = c2s + c2s_offsets[lj];
        int iprim = recontract_bas[orig_ish*BAS_SLOTS+NPRIM_OF];
        int jprim = recontract_bas[orig_jsh*BAS_SLOTS+NPRIM_OF];
        int ictr = recontract_bas[orig_ish*BAS_SLOTS+NCTR_OF];
        int jctr = recontract_bas[orig_jsh*BAS_SLOTS+NCTR_OF];
        double *ci = recontract_coef + recontract_bas[orig_ish*BAS_SLOTS+PTR_COEFF];
        double *cj = recontract_coef + recontract_bas[orig_jsh*BAS_SLOTS+PTR_COEFF];
        int i0 = ao_loc[orig_ish];
        int j0 = ao_loc[orig_jsh];
        // The evaluator keeps ish >= jsh in the primitive unit-cell basis.
        // Diagonal primitive blocks contain all AO components and image
        // partners, so half-weight them before additive symmetry completion.
        double weight = ish == jsh ? .5 : 1.;
        for (int j_in_shell = 0; j_in_shell < nj; ++j_in_shell) {
        for (int i_in_shell = 0; i_in_shell < ni; ++i_in_shell, ++inp_offset) {
            for (int m = 0; m < di; ++m) {
                double wi = si[i_in_shell*di+m];
                if (wi == 0) continue;
                for (int n = 0; n < dj; ++n) {
                    double wj = sj[j_in_shell*dj+n];
                    if (wj == 0) continue;
                    for (int ic = 0; ic < ictr; ++ic) {
                        int i = i0 + ic * di + m;
                        for (int jc = 0; jc < jctr; ++jc) {
                            double cc = weight * wi * wj * ci[ic*iprim+ip] * cj[jc*jprim+jp];
                            if (cc == 0) continue;
                            int j = j0 + jc * dj + n;
                            int ij = (i * ncells + jL) * nao + j;
                            if (output_lut[ij] == NOT_INITIALIZED) {
                                orig_ao_pair_id[cderi_npairs] = ij;
                                output_lut[ij] = cderi_npairs++;
                            }
                            inp_idx[count] = inp_offset;
                            out_idx[count] = output_lut[ij];
                            coef[count++] = cc;
                        }
                    }
                }
            }
        } }
    }
    *cderi_size = cderi_npairs;
    return count;
}

/* Group the mapping by destination, matching the molecular gather builder.
 * The shared output lookup preserves contracted addresses across SR/DD batches.
 */
int PBCpair_recontraction_info(int *inp_idx, int *offsets, double *coef,
                               int *orig_ao_pair_id, int *output_lut,
                               int *cderi_size, uint32_t *bas_ij_idx, int npairs,
                               int *mapping_orig_shell, int *prim_id_within_shell,
                               int *recontract_bas, double *recontract_coef,
                               int *ao_loc, int nbas, int ncells, int nao,
                               int cart, int input_cart,
                               const double *c2s, const int *c2s_offsets,
                               const int *angular_nnz)
{
    size_t capacity = 0;
    for (int pair = 0; pair < npairs; ++pair) {
        uint32_t ij = bas_ij_idx[pair];
        int ish = mapping_orig_shell[ij / (nbas * ncells)];
        int jsh = mapping_orig_shell[ij % nbas];
        int li = recontract_bas[ish*BAS_SLOTS+ANG_OF];
        int lj = recontract_bas[jsh*BAS_SLOTS+ANG_OF];
        capacity += (size_t)angular_nnz[li] * angular_nnz[lj]
                                   * recontract_bas[ish*BAS_SLOTS+NCTR_OF]
                                   * recontract_bas[jsh*BAS_SLOTS+NCTR_OF];
    }
    if (capacity == 0) {
        memset(offsets, 0, ((size_t)*cderi_size + 1) * sizeof(int));
        return 0;
    }
    int *scatter_inp = malloc(capacity * sizeof(int));
    int *scatter_out = malloc(capacity * sizeof(int));
    double *scatter_coef = malloc(capacity * sizeof(double));
    int count = pair_recontraction_info(
        scatter_inp, scatter_out, scatter_coef, orig_ao_pair_id, output_lut,
        cderi_size, bas_ij_idx, npairs, mapping_orig_shell, prim_id_within_shell,
        recontract_bas, recontract_coef, ao_loc, nbas, ncells, nao,
        cart, input_cart, c2s, c2s_offsets);
    int nout = *cderi_size;
    int *cursor = calloc(nout, sizeof(int));
    for (int k = 0; k < count; ++k) ++cursor[scatter_out[k]];
    offsets[0] = 0;
    for (int pair = 0; pair < nout; ++pair) {
        offsets[pair+1] = offsets[pair] + cursor[pair];
        cursor[pair] = offsets[pair];
    }
    // Stable insertion keeps the primitive contribution order in each row.
    for (int k = 0; k < count; ++k) {
        int dst = cursor[scatter_out[k]]++;
        inp_idx[dst] = scatter_inp[k];
        coef[dst] = scatter_coef[k];
    }
    free(cursor);
    free(scatter_inp);
    free(scatter_out);
    free(scatter_coef);
    return count;
}

/* Gather into host CDERI [aux, contracted pair], writing each element once. */
void PBCrecontract_cderi(double* __restrict__ out,
          const double* __restrict__ inp,
          const int *inp_idx, const int *offsets, const double *coef,
          int naux, int out_npair, int inp_npair, int pair_start)
{
#pragma omp parallel for schedule(static)
    for (int pair = 0; pair < out_npair; ++pair) {
        for (int a = 0; a < naux; ++a) {
            double value = 0.;
            for (int k = offsets[pair]; k < offsets[pair+1]; ++k) {
                int src = inp_idx[k] - pair_start;
                if (src >= 0 && src < inp_npair) {
                    value += coef[k] * inp[(size_t)src * naux + a];
                }
            }
            out[(size_t)a * out_npair + pair] += value;
        }
    }
}

/* Gather into host CDERI [aux, contracted pair], writing each element once. */
void PBCzrecontract_cderi(double _Complex* __restrict__ out,
          const double _Complex* __restrict__ inp,
          const int *inp_idx, const int *offsets, const double *coef,
          int naux, int out_npair, int inp_npair, int pair_start)
{
#pragma omp parallel for schedule(static)
    for (int pair = 0; pair < out_npair; ++pair) {
        for (int a = 0; a < naux; ++a) {
            double _Complex value = 0.;
            for (int k = offsets[pair]; k < offsets[pair+1]; ++k) {
                int src = inp_idx[k] - pair_start;
                if (src >= 0 && src < inp_npair) {
                    value += coef[k] * inp[(size_t)src * naux + a];
                }
            }
            out[(size_t)a * out_npair + pair] += value;
        }
    }
}

#ifdef __cplusplus
} // extern "C"
#endif
