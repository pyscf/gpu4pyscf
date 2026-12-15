/*
 * Copyright 2024-2026 The PySCF Developers. All Rights Reserved.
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

#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include "gvhf-rys/rys_roots.cu"
#include "pbc/sr_rys_roots.cuh"
#include "gvhf-rys/rys_contract_k.cuh"
#include "gvhf-rys/build_rys_gxyz.cuh"
#include "int3c2e_create_tasks.cuh"
#include "unrolled_int3c2e.cu"

#define REMOTE_THRESHOLD 50
#define GOUT_WIDTH      54

// lattice sum over j and k for (ij|k)
__global__ static
void pbc_int3c2e_latsum23_kernel(double *out, double omega, SR_RysTableDesc sr_desc, PBCIntEnvVars envs, uint32_t *img_pool,
                                 ShellTripletTaskInfo *task_pool, int shm_size,
                                 uint32_t *bas_ij_idx, int *shl_pair_offsets, int *ksh_offsets,
                                 int *img_idx, uint32_t *sp_img_offsets,
                                 int *gout_stride_lookup, int *ao_pair_loc,
                                 int ao_pair_offset, int aux_offset,
                                 int nauxbas, int naux,
                                 float *diffuse_exps, float *diffuse_coefs, float log_cutoff,
                                 int *head, int nbatches_shl_pair, int nbatches_ksh)
{
    setup_context();
    DECLARE_SHARED(int, sp_block_id);
    DECLARE_SHARED(int, ksh_block_id);
    DECLARE_SHARED(int, ksh0_cell0);
    DECLARE_SHARED(int, ksh1_cell0);
    DECLARE_SHARED(int, shl_pair0);
    DECLARE_SHARED(int, shl_pair1);
    DECLARE_SHARED(int, li);
    DECLARE_SHARED(int, lj);
    DECLARE_SHARED(int, lk);
    DECLARE_SHARED(int, nroots);
    DECLARE_SHARED(int, nf);
    DECLARE_SHARED(int, iprim);
    DECLARE_SHARED(int, jprim);
    DECLARE_SHARED(int, kprim);
    DECLARE_SHARED(int, g_size);
    DECLARE_SHARED(int, gout_stride);
    DECLARE_SHARED(int, nst_per_block);
    DECLARE_SHARED(int, num_ijk_tasks);
    DECLARE_SHARED(int, num_sub_tasks);
    DECLARE_SHARED(int, img_not_processed);
    DECLARE_SHARED(int, img_tile_size);
    DYNAMIC_SHARED_PTR(double, shared_memory);
    int thread_id = threadIdx_x;
    int worker_id = blockIdx_x;
    img_pool += worker_id * POOL_SIZE * (MAX_IMGS_PER_TASK+2);
    // rem_task_idx stores the Id of the ijk tasks which has remaining_imgs > 0
    uint32_t *rem_task_idx = img_pool + POOL_SIZE * MAX_IMGS_PER_TASK;
    uint32_t *sub_task_idx = img_pool + POOL_SIZE *(MAX_IMGS_PER_TASK+1);
    ShellTripletTaskInfo *ijk_tasks_info = task_pool + worker_id * POOL_SIZE;
while (1) {
    if (thread_id == 0) {
        int batch_id = atomicAdd(head, 1);
        sp_block_id = nbatches_shl_pair - 1 - batch_id / nbatches_ksh;
        ksh_block_id = nbatches_ksh - 1 - batch_id % nbatches_ksh;
    }
    __syncthreads();
    if (sp_block_id < 0) {
        return;
    }

    int ncells = envs.bvk_ncells;
    int *bas = envs.bas;
    double *env = envs.env;
    double *img_coords = envs.img_coords;
    int nimgs = envs.nimgs;
    if (thread_id == 0) {
        int bvk_nbas = envs.nbas * ncells;
        shl_pair0 = shl_pair_offsets[sp_block_id];
        shl_pair1 = shl_pair_offsets[sp_block_id+1];
        ksh0_cell0 = ksh_offsets[ksh_block_id];
        ksh1_cell0 = ksh_offsets[ksh_block_id+1];
        uint32_t bas_ij = bas_ij_idx[shl_pair0];
        int ish = bas_ij / bvk_nbas;
        int jsh = bas_ij - bvk_nbas * ish;
        int ksh = bvk_nbas + ksh0_cell0;
        li = bas[ish*BAS_SLOTS+ANG_OF];
        lj = bas[jsh*BAS_SLOTS+ANG_OF];
        lk = bas[ksh*BAS_SLOTS+ANG_OF];
        int lij = li + lj;
        nroots = (omega < 0) ? ((lij + lk) / 2 + 1) : (((lij + lk) / 2 + 1) * 2);
        iprim = bas[ish*BAS_SLOTS+NPRIM_OF];
        jprim = bas[jsh*BAS_SLOTS+NPRIM_OF];
        kprim = bas[ksh*BAS_SLOTS+NPRIM_OF];
        int nfi = c_nf[li];
        int nfj = c_nf[lj];
        int nfk = c_nf[lk];
        int nfij = nfi * nfj;
        nf = nfij * nfk;
        int stride_j = li + 1;
        int stride_k = stride_j * (lj + 1);
        g_size = stride_k * (lk + 1);
        gout_stride = gout_stride_lookup[lk*LMAX1*LMAX1+li*LMAX1+lj];
        nst_per_block = THREADS / gout_stride;
    }
    __syncthreads();

    int nfi = c_nf[li];
    int nfj = c_nf[lj];
    int nfk = c_nf[lk];
    int *idx_i = (int*)shared_memory + shm_size/4 - (nfi+nfj+nfk)*3;
    int *idx_j = idx_i + nfi * 3;
    int *idx_k = idx_j + nfj * 3;
    int stride_j = li + 1;
    int stride_k = stride_j * (lj + 1);
    int gx_len = g_size * nst_per_block;
    if (thread_id < nfi * 3) {
        idx_i[thread_id] = lex_xyz_address(li, thread_id) * nst_per_block;
        idx_i[thread_id] += (thread_id % 3) * gx_len;
    }
    if (thread_id < nfj * 3) {
        idx_j[thread_id] = lex_xyz_address(lj, thread_id) * stride_j * nst_per_block;
    }
    if (thread_id < nfk * 3) {
        idx_k[thread_id] = lex_xyz_address(lk, thread_id) * stride_k * nst_per_block;
    }

    if (thread_id == 0) {
        int nshl_pairs = shl_pair1 - shl_pair0;
        int nksh = ksh1_cell0 - ksh0_cell0;
        num_ijk_tasks = nksh * ncells * nshl_pairs;
    }
    __syncthreads();
    initialize_ijk_tasks(img_pool, rem_task_idx, ijk_tasks_info, omega, envs,
                         shl_pair0, shl_pair1, ksh0_cell0, ksh1_cell0,
                         li, lj, lk, nauxbas, bas_ij_idx, img_idx, sp_img_offsets,
                         diffuse_exps, diffuse_coefs, log_cutoff);
    while (num_ijk_tasks > 0) {
    _filter_jk_images(img_pool, rem_task_idx, num_ijk_tasks, ijk_tasks_info,
                      envs, img_idx);
    if (thread_id == 0) {
        img_tile_size = 8;
        img_not_processed = MAX_IMGS_PER_TASK;
    }
    __syncthreads();
    while (img_not_processed > 0) {
        _select_sub_ijk(sub_task_idx, num_sub_tasks, img_not_processed, img_tile_size,
                        rem_task_idx, num_ijk_tasks, ijk_tasks_info, (int *)shared_memory);
        if (num_sub_tasks > 0) {
        if (!int3c2e_unrolled(out, omega, sr_desc, envs, img_pool, sub_task_idx, num_sub_tasks,
                              img_tile_size, ijk_tasks_info,
                              shm_size, iprim, jprim, kprim, li, lj, lk,
                              bas_ij_idx, ao_pair_loc, ao_pair_offset, aux_offset,
                              nauxbas, naux, thread_id, worker_id, shared_memory)) {
            int gout_id = thread_id / nst_per_block;
            int st_id = thread_id - gout_id * nst_per_block;
            double *rjri = shared_memory + st_id;
            double *Rpq = shared_memory + nst_per_block * 3 + st_id;
            double *gx = shared_memory + nst_per_block * 6 + st_id;
            double *rw = shared_memory + nst_per_block * (g_size*3+6) + st_id;
            for (int task_id = st_id; task_id < num_sub_tasks + st_id; task_id += nst_per_block) {
                ShellTripletTaskInfo *ijk_task = ijk_tasks_info;
                int ijk_id = 0;
                int img_start = 0;
                if (task_id < num_sub_tasks) {
                    ijk_id = sub_task_idx[task_id];
                    ijk_task += ijk_id;
                    img_start = ijk_task->img_count;
                }
                int ksh = ijk_task->ksh;
                int pair_ij = ijk_task->pair_ij;
                uint32_t bas_ij = bas_ij_idx[pair_ij];
                int bvk_nbas = envs.nbas * ncells;
                int ish = bas_ij / bvk_nbas;
                int jsh = bas_ij - bvk_nbas * ish;
                int expi = bas[ish*BAS_SLOTS+PTR_EXP];
                int expj = bas[jsh*BAS_SLOTS+PTR_EXP];
                int expk = bas[ksh*BAS_SLOTS+PTR_EXP];
                int ci = bas[ish*BAS_SLOTS+PTR_COEFF];
                int cj = bas[jsh*BAS_SLOTS+PTR_COEFF];
                int ck = bas[ksh*BAS_SLOTS+PTR_COEFF];
                int ri = bas[ish*BAS_SLOTS+PTR_BAS_COORD];
                int rj = bas[jsh*BAS_SLOTS+PTR_BAS_COORD];
                int rk = bas[ksh*BAS_SLOTS+PTR_BAS_COORD];
                double gout[GOUT_WIDTH];
#pragma unroll
                for (int n = 0; n < GOUT_WIDTH; ++n) { gout[n] = 0; }

                for (int ijp = 0; ijp < iprim*jprim; ++ijp) {
                    int ip = ijp / jprim;
                    int jp = ijp - jprim * ip;
                    double ai = env[expi+ip];
                    double aj = env[expj+jp];
                    double aij = ai + aj;
                    double aj_aij = aj / aij;
                    for (int img = 0; img < img_tile_size; img++) {
                        int img_jk = 0;
                        if (task_id < num_sub_tasks) {
                            img_jk = img_pool[ijk_id+POOL_SIZE*(img_start+img)];
                        }
                        __syncthreads();
                        if (gout_id == 0) {
                            int jL = img_jk / nimgs;
                            int kL = img_jk - nimgs * jL;
                            double xi = env[ri+0];
                            double yi = env[ri+1];
                            double zi = env[ri+2];
                            double xjxi = env[rj+0] - xi;
                            double yjyi = env[rj+1] - yi;
                            double zjzi = env[rj+2] - zi;
                            double xjLxi = xjxi + img_coords[jL*3+0];
                            double yjLyi = yjyi + img_coords[jL*3+1];
                            double zjLzi = zjzi + img_coords[jL*3+2];
                            double fac_ij = 0;
                            if (task_id < num_sub_tasks) {
                                double rr_ij = xjLxi * xjLxi + yjLyi * yjLyi + zjLzi * zjLzi;
                                double theta_ij = ai * aj_aij;
                                double Kab = theta_ij * rr_ij;
                                if (omega >= 0 || Kab <= SR_RYS_KAB_CUTOFF) {
                                    double cicj = PI_FAC * env[ci+ip] * env[cj+jp];
                                    fac_ij = exp(-Kab) * cicj;
                                }
                            }
                            double xij = xjLxi * aj_aij + xi;
                            double yij = yjLyi * aj_aij + yi;
                            double zij = zjLzi * aj_aij + zi;
                            double xpq = xij - env[rk+0] - img_coords[kL*3+0];
                            double ypq = yij - env[rk+1] - img_coords[kL*3+1];
                            double zpq = zij - env[rk+2] - img_coords[kL*3+2];
                            rjri[0*nst_per_block] = xjLxi;
                            rjri[1*nst_per_block] = yjLyi;
                            rjri[2*nst_per_block] = zjLzi;
                            Rpq[0*nst_per_block] = xpq;
                            Rpq[1*nst_per_block] = ypq;
                            Rpq[2*nst_per_block] = zpq;
                            int gx_len = g_size * nst_per_block;
                            gx[gx_len] = fac_ij;
                        }
                        for (int kp = 0; kp < kprim; ++kp) {
                            double ak = env[expk+kp];
                            double theta = aij * ak / (aij + ak);
                            __syncthreads();
                            if (gout_id == 0) {
                                gx[0] = env[ck+kp] / (aij*ak*sqrt(aij+ak));
                            }
                            double xpq = Rpq[0*nst_per_block];
                            double ypq = Rpq[1*nst_per_block];
                            double zpq = Rpq[2*nst_per_block];
                            double rr = xpq*xpq + ypq*ypq + zpq*zpq;
                            int n_loop = nroots;
                            if (omega < 0) {
                                int r_used = 0;
                                if (task_id < num_sub_tasks) {
                                    if (gx[g_size * nst_per_block] != 0.0) {
                                        double Kab_loc = 0.0;
                                        if (sr_desc.allow_fallback || gout_id < nroots) {
                                            double xjL = rjri[0*nst_per_block];
                                            double yjL = rjri[1*nst_per_block];
                                            double zjL = rjri[2*nst_per_block];
                                            Kab_loc = (ai * aj_aij) * (xjL*xjL + yjL*yjL + zjL*zjL);
                                        }
                                        r_used = sr_rys_roots_coop(nroots, theta, rr, omega, sr_desc,
                                                                   rw, nst_per_block, gout_id, gout_stride, 1.0, Kab_loc);
                                    } else {
                                        for (int r = gout_id; r < nroots; r += gout_stride) {
                                            rw[(2 * r) * nst_per_block] = 0.0;
                                            rw[(2 * r + 1) * nst_per_block] = 0.0;
                                        }
                                    }
                                } else {
                                    for (int r = gout_id; r < nroots; r += gout_stride) {
                                        rw[(2 * r) * nst_per_block] = 0.0;
                                        rw[(2 * r + 1) * nst_per_block] = 0.0;
                                    }
                                }
                                if (!__syncthreads_or(r_used > 0)) {
                                    continue;
                                }
                                // Fallback check is gated by host-proven allow_fallback so in-band runs
                                // skip this extra block-wide barrier and keep 1*nroots shared-memory rw.
                                if (sr_desc.allow_fallback && __syncthreads_or(r_used > nroots)) {
                                    if (r_used <= nroots) {
                                        for (int r = nroots + gout_id; r < 2 * nroots; r += gout_stride) {
                                            rw[(2 * r) * nst_per_block] = 0.0;
                                            rw[(2 * r + 1) * nst_per_block] = 0.0;
                                        }
                                    }
                                    n_loop = 2 * nroots;
                                }
                            } else {
                                rys_roots_rs(nroots, theta, rr, omega,
                                             rw, nst_per_block, gout_id, gout_stride);
                            }
                            for (int irys = 0; irys < n_loop; ++irys) {
                                int lij = li + lj;
                                BUILD_3C_GXYZ(lj, lk, nst_per_block, task_id < num_sub_tasks);
                                if (task_id < num_sub_tasks) {
                                    int nfi = c_nf[li];
                                    int nfj = c_nf[lj];
                                    int nfk = c_nf[lk];
                                    int *idx_j = idx_i + nfi * 3;
                                    int *idx_k = idx_j + nfj * 3;
                                    float div_nfi = c_div_nf[li];
                                    float div_nfk = c_div_nf[lk];
#pragma unroll
                                    for (int n = 0; n < GOUT_WIDTH; ++n) {
                                        uint32_t ijk = n*gout_stride+gout_id;
                                        if (ijk >= nf) break;
                                        uint32_t ij = ijk * div_nfk;
                                        uint32_t k = ijk - nfk * ij;
                                        uint32_t j = ij * div_nfi;
                                        uint32_t i = ij - nfi * j;
                                        int addrx = idx_i[i*3+0] + idx_j[j*3+0] + idx_k[k*3+0];
                                        int addry = idx_i[i*3+1] + idx_j[j*3+1] + idx_k[k*3+1];
                                        int addrz = idx_i[i*3+2] + idx_j[j*3+2] + idx_k[k*3+2];
                                        gout[n] += gx[addrx] * gx[addry] * gx[addrz];
                                    }
                                }
                            }
                        }
                    }
                }
                __syncthreads();
                int bvk_naux = naux * ncells;
                int k_cell_id = (ksh - bvk_nbas) / nauxbas;
                int ksh_cell0 = ksh - k_cell_id * nauxbas;
                size_t pair_offset = ao_pair_loc[pair_ij] - ao_pair_offset;
                int k0 = envs.ao_loc[ksh_cell0] - envs.ao_loc[bvk_nbas];
                double *j3c = out + (pair_offset * ncells + k_cell_id) * naux + k0 - aux_offset;
                if (task_id < num_sub_tasks) {
                    int nfk = c_nf[lk];
#pragma unroll
                    for (int n = 0; n < GOUT_WIDTH; ++n) {
                        int ijk = n*gout_stride+gout_id;
                        if (ijk >= nf) break;
                        int ij = ijk / nfk;
                        int k  = ijk - nfk * ij;
                        j3c[ij*bvk_naux + k] += gout[n];
                    }
                }
            }
        } }
    } // while (img_not_processed > 0)
    _filter_ijk_tasks(rem_task_idx, num_ijk_tasks, ijk_tasks_info,
                      (int *)shared_memory);
    } // while (num_ijk_tasks > 0)
}
}

__global__ static
void ovlp_img_counts_kernel(int *img_counts, PBCIntEnvVars envs,
                            float *exps, float *log_coef, float log_cutoff,
                            int permutation_symmetry, const int *parent_shell,
                            const int *contraction_group)
{
    setup_context();
    int bas_ij = global_x;
    int bvk_nbas = envs.bvk_ncells * envs.nbas;
    int ish = bas_ij / bvk_nbas;
    int jsh = bas_ij - bvk_nbas * ish;
    if (ish >= envs.nbas || jsh >= bvk_nbas) {
        return;
    }
    int ish_cell0 = ish;
    int jsh_cell0 = jsh % envs.nbas;
    if (permutation_symmetry) {
        if (parent_shell != NULL) {
            // Select complete group blocks with li >= lj, then one parent
            // orientation within a group. Equal parents keep the full square.
            // Parent IDs need not follow group order: group 0 may contain
            // parents [0,2] and group 1 parents [1,3]. Python keeps group
            // pair (1,0), including parent pair (1,2). An unconditional
            // parent-ID comparison would reject it, while its reverse
            // lies in the omitted group pair (0,1). Compare parent IDs
            // only within equal groups to avoid losing both orientations.
            int i_group = contraction_group[ish_cell0];
            int j_group = contraction_group[jsh_cell0];
            if (i_group < j_group) return;
            if (i_group == j_group &&
                parent_shell[ish_cell0] < parent_shell[jsh_cell0]) return;
        } else if (ish_cell0 < jsh_cell0) {
            return;
        }
    }
    int nimgs = envs.nimgs;
    int *atm = envs.atm;
    int *bas = envs.bas;
    double *env = envs.env;
    double *img_coords = envs.img_coords;
    int li = bas[ANG_OF + ish_cell0*BAS_SLOTS];
    int lj = bas[ANG_OF + jsh_cell0*BAS_SLOTS];
    float ai = exps[ish_cell0];
    float aj = exps[jsh_cell0];
    float aij = ai + aj;
    float ai_aij = ai / aij;
    float aj_aij = aj / aij;
    float theta_ij = ai * aj / aij;
    float log_ci = log_coef[ish_cell0];
    float log_cj = log_coef[jsh_cell0];
    float log_cicj = log_ci + log_cj;
    double *ri = env + atm[bas[ish*BAS_SLOTS+ATOM_OF] * ATM_SLOTS + PTR_COORD];
    double *rj = env + atm[bas[jsh*BAS_SLOTS+ATOM_OF] * ATM_SLOTS + PTR_COORD];
    float xjxi = rj[0] - ri[0];
    float yjyi = rj[1] - ri[1];
    float zjzi = rj[2] - ri[2];
    // log(ci*cj * (pi/aij)**1.5)
    float log_fac = log_cicj + 1.717f - 1.5f*logf(aij);
    // An addiitonal factor for Coulomb integrals
    // log_fac += .25 * logf(2./pi * aij)
    log_fac += .25f * logf(0.6366f * aij);
    log_cutoff = log_cutoff - log_fac;

    int counts = 0;
    for (int img = 0; img < nimgs; ++img) {
        float xjLxi = xjxi + img_coords[img*3+0];
        float yjLyi = yjyi + img_coords[img*3+1];
        float zjLzi = zjzi + img_coords[img*3+2];
        float rr_ij = xjLxi * xjLxi + yjLyi * yjLyi + zjLzi * zjLzi;
        float theta_ij_rr = theta_ij * rr_ij;
        if (theta_ij_rr > REMOTE_THRESHOLD) {
            continue;
        }
        float dri = aj_aij * aj_aij * rr_ij;
        float drj = ai_aij * ai_aij * rr_ij;
        float dri_fac = .5f*li * logf(.5f*li/aij + dri + 1e-9f);
        float drj_fac = .5f*lj * logf(.5f*lj/aij + drj + 1e-9f);
        float estimator = dri_fac + drj_fac - theta_ij_rr;
        if (estimator > log_cutoff) {
            counts++;
        }
    }
    img_counts[bas_ij] = counts;
}

__global__ static
void ovlp_img_idx_kernel(int *img_idx, uint32_t *img_offsets, uint32_t *bas_ij_idx, int npairs,
                         PBCIntEnvVars envs, float *exps, float *log_coef, float log_cutoff)
{
    setup_context();
    int pair_id = global_x;
    if (pair_id >= npairs) {
        return;
    }
    uint32_t bas_ij = bas_ij_idx[pair_id];
    int bvk_nbas = envs.bvk_ncells * envs.nbas;
    int ish = bas_ij / bvk_nbas;
    int jsh = bas_ij - bvk_nbas * ish;
    int ish_cell0 = ish;
    int jsh_cell0 = jsh % envs.nbas;
    int nimgs = envs.nimgs;
    int *atm = envs.atm;
    int *bas = envs.bas;
    double *env = envs.env;
    double *img_coords = envs.img_coords;
    int li = bas[ANG_OF + ish_cell0*BAS_SLOTS];
    int lj = bas[ANG_OF + jsh_cell0*BAS_SLOTS];
    float ai = exps[ish_cell0];
    float aj = exps[jsh_cell0];
    float aij = ai + aj;
    float ai_aij = ai / aij;
    float aj_aij = aj / aij;
    float theta_ij = ai * aj / aij;
    float log_ci = log_coef[ish_cell0];
    float log_cj = log_coef[jsh_cell0];
    float log_cicj = log_ci + log_cj;
    double *ri = env + atm[bas[ish*BAS_SLOTS+ATOM_OF] * ATM_SLOTS + PTR_COORD];
    double *rj = env + atm[bas[jsh*BAS_SLOTS+ATOM_OF] * ATM_SLOTS + PTR_COORD];
    float xjxi = rj[0] - ri[0];
    float yjyi = rj[1] - ri[1];
    float zjzi = rj[2] - ri[2];
    // log(ci*cj * (pi/aij)**1.5)
    float log_fac = log_cicj + 1.717f - 1.5f*logf(aij);
    // An addiitonal factor for Coulomb integrals
    // log_fac += .25 * logf(2./pi * aij)
    log_fac += .25f * logf(0.6366f * aij);
    log_cutoff = log_cutoff - log_fac;

    int counts = img_offsets[pair_id];
    for (int img = 0; img < nimgs; ++img) {
        float xjLxi = xjxi + img_coords[img*3+0];
        float yjLyi = yjyi + img_coords[img*3+1];
        float zjLzi = zjzi + img_coords[img*3+2];
        float rr_ij = xjLxi * xjLxi + yjLyi * yjLyi + zjLzi * zjLzi;
        float theta_ij_rr = theta_ij * rr_ij;
        if (theta_ij_rr > REMOTE_THRESHOLD) {
            continue;
        }
        float dr = sqrtf(rr_ij);
        float dri = aj_aij * dr;
        float drj = ai_aij * dr;
        float dri_fac = .5f*li * logf(.5f*li/aij + dri*dri + 1e-9f);
        float drj_fac = .5f*lj * logf(.5f*lj/aij + drj*drj + 1e-9f);
        float estimator = dri_fac + drj_fac - theta_ij_rr;
        if (estimator > log_cutoff) {
            img_idx[counts] = img;
            counts++;
        }
    }
}

extern "C" {
int PBCsr_int3c2e_latsum23(double *out, double omega, PBCIntEnvVars *envs, uint32_t *pool,
                           ShellTripletTaskInfo *task_pool, int *head,
                           int shm_size, int nbatches_shl_pair, int nbatches_ksh,
                           uint32_t *bas_ij_idx, int *shl_pair_offsets, int *ksh_offsets,
                           int *img_idx, uint32_t *sp_img_offsets,
                           int *gout_stride_lookup, int *ao_pair_loc,
                           int ao_pair_offset, int aux_offset,
                           int nauxbas, int naux,
                           float *diffuse_exps, float *diffuse_coefs, float log_cutoff, cudaStream_t stream)
{
    if (nbatches_shl_pair == 0 || nbatches_ksh == 0) {
        return 0;
    }
    SR_RysTableDesc sr_desc = {};
    if (omega < 0) {
        if (PBC_get_sr_rys_desc(&sr_desc, stream) != 0) {
            return 1;
        }
    }
    cudaFuncSetAttribute(pbc_int3c2e_latsum23_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, shm_size);
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, dev);
    int workers = prop.multiProcessorCount;
    cudaMemsetAsync(head, 0, sizeof(int), stream);
    auto blocks = make_grid(workers);
    auto threads = make_block(THREADS);
    LAUNCH_KERNEL( pbc_int3c2e_latsum23_kernel, blocks, threads, shm_size, stream,
            out, omega, sr_desc, *envs, pool, task_pool, shm_size,
            bas_ij_idx, shl_pair_offsets, ksh_offsets, img_idx, sp_img_offsets,
            gout_stride_lookup, ao_pair_loc,
            ao_pair_offset, aux_offset, nauxbas, naux,
            diffuse_exps, diffuse_coefs, log_cutoff,
            head, nbatches_shl_pair, nbatches_ksh);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA Error in fill_int3c2e: %s\n", cudaGetErrorString(err));
        return 1;
    }
    return 0;
}

int bvk_ovlp_img_counts(int *img_counts, PBCIntEnvVars *envs,
                        float *exps, float *log_coef, float log_cutoff,
                        int permutation_symmetry, const int *parent_shell,
                        const int *contraction_group, cudaStream_t stream)
{
    constexpr int threads = 512;
    int bvk_nbas = envs->nbas * envs->bvk_ncells;
    int nbatches = (envs->nbas * bvk_nbas + threads-1) / threads;
    auto blocks = make_grid(nbatches);
    auto thread_block = make_block(threads);
    LAUNCH_KERNEL( ovlp_img_counts_kernel, blocks, thread_block, 0, stream,
            img_counts, *envs, exps, log_coef, log_cutoff, permutation_symmetry,
            parent_shell, contraction_group);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA Error in bvk_ovlp_img_counts: %s\n", cudaGetErrorString(err));
        return 1;
    }
    return 0;
}

int bvk_ovlp_img_idx(int *img_idx, uint32_t *img_offsets, uint32_t *bas_ij_idx, int npairs,
                     PBCIntEnvVars *envs, float *exps, float *log_coef, float log_cutoff, cudaStream_t stream)
{
    constexpr int threads = 512;
    int blocks = (npairs + threads-1) / threads;
    auto grid = make_grid(blocks);
    auto thread_block = make_block(threads);
    LAUNCH_KERNEL( ovlp_img_idx_kernel, grid, thread_block, 0, stream,
        img_idx, img_offsets, bas_ij_idx, npairs, *envs, exps, log_coef, log_cutoff);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA Error in bvk_ovlp_img_idx: %s\n", cudaGetErrorString(err));
        return 1;
    }
    return 0;
}
}

#include "pbc/sr_rys_roots.cu"
