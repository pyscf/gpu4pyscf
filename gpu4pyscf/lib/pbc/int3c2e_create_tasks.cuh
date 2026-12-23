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
#include "gpu_compat.h"
#include "warp_size.h"
#include "sr_int3c2e_estimator.cuh"

#define THREADS         256
#define LMAX            4
#define LMAX1           (LMAX+1)
#define MAX_IMGS_PER_TASK  31
#define POOL_SIZE       16384

typedef struct {
    int ksh;
    int pair_ij;
    int img_count;
    int remaining_imgs;
    uint32_t img_j_offset;
    int nimgs_j;
    float theta_rr_threshold;
    float theta;
    float theta_ij;
    float aj_ij;
    float xjxi;
    float yjyi;
    float zjzi;
    float xixk;
    float yiyk;
    float zizk;
} ShellTripletTaskInfo;

// Optional direct-estimator inputs. Keep the shared 16-word task ABI unchanged;
// derivative and direct-contraction kernels continue to use the legacy screen.
struct SRInt3c2eScreen {
    const uint32_t *bas_ij_idx;
    const float *exps, *coefs;
    int li, lj, lk;
    double omega, scale, log_cutoff;
    int cache_mode = 0;
    int tail_mode = 0;
    double tail_budget = 0., volume = 0.;
};

// Sum conditional auxiliary tails over the SAME overlap-retained bra images.
// Gamma only for now; there is no dense AO-pair threshold table.
__device__ inline
double conditional_tail_sum(const ShellTripletTaskInfo &t, const SRCachedEstimator &e,
                            double logeps, PBCIntEnvVars &envs, const int *img_idx,
                            double volume, bool leading)
{
    constexpr double pi = 3.14159265358979323846;
    double sum = 0.;
    for (int j=0; j<t.nimgs_j; ++j) {
        int img = img_idx[t.img_j_offset+j];
        // Match the image loop's single-precision translated bra distance.
        float x = t.xjxi+envs.img_coords[img*3];
        float y = t.yjyi+envs.img_coords[img*3+1];
        float z = t.zjzi+envs.img_coords[img*3+2];
        float d2 = x*x+y*y+z*z;
        double logamp = e.log_amplitude-e.mu*d2;
        if (leading) {
            double r2 = SRConditionalTail::radius2(logamp,logeps,e.theta,e.gamma);
            sum += 2*pi*sqrt(r2)/(volume*e.theta);
        } else {
            sum += SRConditionalTail::mass(logamp,logeps,e.theta,e.gamma,volume);
        }
    }
    return sum;
}

__device__ inline
double conditional_log_cutoff(const ShellTripletTaskInfo &t, const SRCachedEstimator &e,
                               PBCIntEnvVars &envs, const int *img_idx,
                               const SRInt3c2eScreen &screen)
{
    double logtau = log(screen.tail_budget);
    if (screen.tail_mode == 1 || screen.tail_mode == 3) {
        // Historical leading-T pilot: old epsilon seeds T, but does NOT cap it.
        double mult = conditional_tail_sum(t,e,screen.log_cutoff,envs,img_idx,
                                          screen.volume,true);
        return mult > 0. ? logtau-log(mult) : e.log_amplitude+1.;
    }
    double hi = e.log_amplitude+1.; // peak of every bra row is <= exp(log_amplitude)
    double mass = conditional_tail_sum(t,e,hi,envs,img_idx,screen.volume,false);
    if (mass <= screen.tail_budget) return hi; // budget covers all these rows
    double lo = fmin(screen.log_cutoff, logtau)-40.;
    for (int n=0; n<8; ++n) {
        mass = conditional_tail_sum(t,e,lo,envs,img_idx,screen.volume,false);
        if (mass <= screen.tail_budget) break;
        lo -= 40.;
    }
    if (!(mass <= screen.tail_budget)) return -INFINITY; // retain all on failure
    for (int n=0; n<20; ++n) {
        double mid = .5*(lo+hi);
        mass = conditional_tail_sum(t,e,mid,envs,img_idx,screen.volume,false);
        if (mass <= screen.tail_budget) lo=mid;
        else hi=mid;
    }
    return lo; // final bracket endpoint satisfies the continuum-model budget
}

// Cached angular work is performed once per shell task, never per image/chunk.
__device__ inline
void initialize_cached_sr(SRCachedEstimator *cached, ShellTripletTaskInfo *tasks,
                          int ntasks, PBCIntEnvVars &envs, const SRInt3c2eScreen &screen,
                          const int *img_idx)
{
    setup_context();
    int bvk_nbas = envs.nbas * envs.bvk_ncells;
    for (int id=threadIdx_x; id<ntasks; id+=THREADS) {
        ShellTripletTaskInfo t = tasks[id];
        uint32_t ij = screen.bas_ij_idx[t.pair_ij];
        int i = ij/bvk_nbas, j = ij%bvk_nbas, k = t.ksh;
        double a=screen.exps[i], b=screen.exps[j], c=screen.exps[k];
        double ci=screen.coefs[i], cj=screen.coefs[j], ck=screen.coefs[k];
        // Preserve the legacy threshold seed: the correction changes only the
        // proposed prefactor/radial envelope, never the overlap list or cutoff.
        double old_k = SRInt3c2eEstimator::legacy_log_prefactor(a,b,c,ci,cj,ck,screen.omega);
        int mode=screen.cache_mode;
        if (mode > 4) {
            mode -= 4;
            int nprim=envs.bas[k*BAS_SLOTS+NPRIM_OF];
            if (screen.lk == 0 && nprim > 1) {
                const double *exps=envs.env+envs.bas[k*BAS_SLOTS+PTR_EXP];
                const double *coeffs=envs.env+envs.bas[k*BAS_SLOTS+PTR_COEFF];
                c=exps[0];
                for (int n=1; n<nprim; ++n) c=fmin(c,exps[n]);
                // env coefficients already include s normalization. Undo it here
                // because make() applies N(0) once to the RADIAL coefficient.
                ck=SRInt3c2eEstimator::aux_s_coefficient(a+b,screen.omega,c,
                    exps,coeffs,nprim,sqrt(4*3.14159265358979323846));
            }
        }
        auto e = SRInt3c2eEstimator::make(a,b,c,ci,cj,ck,
                    screen.li,screen.lj,screen.lk,screen.omega,screen.scale);
        double dref = sqrt(double(t.xjxi)*t.xjxi+double(t.yjyi)*t.yjyi+double(t.zjzi)*t.zjzi);
        double log_a = e.cache_angular(screen.li,screen.lj,screen.lk,screen.omega,
                                      dref,screen.log_cutoff,old_k,mode);
        cached[id] = {e.mu,e.theta,e.gamma,e.log_k+log_a,screen.log_cutoff,0.,-1};
        if (screen.tail_mode) cached[id].log_cutoff =
            conditional_log_cutoff(t,cached[id],envs,img_idx,screen);
    }
    __syncthreads();
}

// np.where(threads_mask)[0]
__device__ inline
int mask_to_index(int keep, int *tmp_storage, int threads, int t_id)
{
    tmp_storage[t_id] = keep;
    __syncthreads();
    for (int offset = 1; offset < threads; offset <<= 1) {
        int val = 0;
        if (t_id >= offset) {
            val = tmp_storage[t_id - offset];
        }
        __syncthreads();
        tmp_storage[t_id] += val;
        __syncthreads();
    }
    int offset = tmp_storage[t_id] - keep;
    return offset;
}

__device__ inline
void initialize_ijk_tasks(uint32_t *img_pool, uint32_t *rem_task_idx,
                          ShellTripletTaskInfo *ijk_tasks_info,
                          double omega, PBCIntEnvVars &envs, int shl_pair0, int shl_pair1,
                          int ksh0_cell0, int ksh1_cell0, int li, int lj, int lk, int nauxbas,
                          uint32_t *bas_ij_idx, int *img_idx, uint32_t *sp_img_offsets,
                          float *diffuse_exps, float *diffuse_coefs, float log_cutoff)
{
    setup_context();
    int thread_id = threadIdx_x;
    int ncells = envs.bvk_ncells;
    int bvk_nbas = envs.nbas * ncells;
    int *bas = envs.bas;
    double *env = envs.env;
    if (omega == 0) {
        omega = 0.1f;
    }
    float omega2 = omega * omega;
    int nimgs = envs.nimgs;
    int nksh = ksh1_cell0 - ksh0_cell0;
    int bvk_nksh = nksh * ncells;
    int nshl_pairs = shl_pair1 - shl_pair0;
    for (int ijk_id = thread_id; ijk_id < bvk_nksh * nshl_pairs; ijk_id += THREADS) {
        int pair_ij = ijk_id / bvk_nksh;
        int kidx = ijk_id - pair_ij * bvk_nksh;
        pair_ij += shl_pair0;

        uint32_t img0 = sp_img_offsets[pair_ij];
        int nimgs_j = sp_img_offsets[pair_ij+1] - img0;
        int nimgs2 = nimgs_j * nimgs;

        uint32_t bas_ij = bas_ij_idx[pair_ij];
        int cell_id = kidx / nksh;
        int ksh_cell0 = ksh0_cell0 + kidx - nksh * cell_id;
        int ksh = cell_id * nauxbas + ksh_cell0 + bvk_nbas;
        int ish = bas_ij / bvk_nbas;
        int jsh = bas_ij - bvk_nbas * ish;

        float ai = diffuse_exps[ish];
        float aj = diffuse_exps[jsh];
        float ak = diffuse_exps[ksh];
        float aij = ai + aj;
        float aj_aij = aj / aij;
        float theta_ij = ai * aj_aij;
        float aij_ak = aij * ak;
        float theta = aij_ak * omega2 / (aij_ak + (aij + ak) * omega2);
        float ci = diffuse_coefs[ish];
        float cj = diffuse_coefs[jsh];
        float ck = diffuse_coefs[ksh];
        float omega_aij = omega2 / (omega2 + aij);
        // fac_guess = log(sqrt(2.x/(omega*sqrt(pi))) * ((2*li+1)*(2*lj+1)*(2*lk+1))**.5/(4*pi)**1.5)
        //           ~ between [0, 2]
        float fac_guess = .5f - logf(omega2)/4;
        // log(ci*cj * (pi/aij)**1.5)
        float log_fac = logf(fabsf(ci*cj*ck)) + 1.717f*2 - 1.5f*logf(aij*ak) + fac_guess;
        // An addiitonal factor for Coulomb integrals
        // log_fac += .25 * logf(2./pi * aij)
        log_fac += .25f * logf(0.6366f * aij);
        float log_cutoff_w_fac = log_cutoff - log_fac;

        int ri = bas[ish*BAS_SLOTS+PTR_BAS_COORD];
        int rj = bas[jsh*BAS_SLOTS+PTR_BAS_COORD];
        int rk = bas[ksh*BAS_SLOTS+PTR_BAS_COORD];
        float xi = env[ri+0];
        float yi = env[ri+1];
        float zi = env[ri+2];
        float xj = env[rj+0];
        float yj = env[rj+1];
        float zj = env[rj+2];
        float xk = env[rk+0];
        float yk = env[rk+1];
        float zk = env[rk+2];
        float xjxi = xj - xi;
        float yjyi = yj - yi;
        float zjzi = zj - zi;
        float xixk = xi - xk;
        float yiyk = yi - yk;
        float zizk = zi - zk;

        // The estimated rr for dri_fac and drj_fac below satisfies the condition
        // (dri_fac + drj_fac - theta*rr > log_cutoff). In this case rr_ij = 0,
        // corresponding to the maximum overlap between the two orbital basis.
        // The resulting dri_fac and drj_fac can be used as an estimation of the upper limits.
        // These factors are then combined with log_cutoff to provide an overall threshold.
        // float rt_aij = omega_aij * sqrtf(rr);
        // float dr = sqrtf(rr_ij);
        // float dri = aj_aij * dr + rt_aij;
        // float drj = ai_aij * dr + rt_aij;
        // float dri_fac = .5f*li * logf(dri*dri + li*u + 1e-9f);
        // float drj_fac = .5f*lj * logf(drj*drj + lj*u + 1e-9f);
        // theta_rr_threshold ~ dri_fac + drj_fac - log_cutoff_w_fac
        float penalty = logf(1.f);
        float rr_estimate = fabsf(log_cutoff_w_fac + penalty) / theta;
        float r_estimate = sqrtf(rr_estimate);
        float rt_aij = omega_aij * r_estimate;
        float rt_ak = omega2/(omega2+ak) * r_estimate;
        float rr_ij = xjxi * xjxi + yjyi * yjyi + zjzi * zjzi;
        float dr = sqrtf(rr_ij);
        float dri = dr/2 + rt_aij;
        float u = .5f / aij;
        float log_rt_aij = max(0.f, logf(dri*dri + (li+lj)*u));
        float log_rt_ak = max(0.f, logf(rt_ak*rt_ak + lk/(2*ak)));
        float theta_rr_threshold = .5f*(li+lj)*log_rt_aij + .5f*lk*log_rt_ak - log_cutoff_w_fac;

        ShellTripletTaskInfo cur_task = {
            ksh, pair_ij, 0, nimgs2, img0, nimgs_j,
            theta_rr_threshold, theta, theta_ij, aj_aij,
            xjxi, yjyi, zjzi, xixk, yiyk, zizk};
        ijk_tasks_info[ijk_id] = cur_task;
        rem_task_idx[ijk_id] = ijk_id;
    }
    __syncthreads();
}

__device__ inline
void _filter_ijk_tasks(uint32_t *rem_task_idx, int& num_ijk_tasks,
                       ShellTripletTaskInfo *ijk_tasks_info, int *swap)
{
    setup_context();
    int thread_id = threadIdx_x;
    int tot_tasks = num_ijk_tasks;
    __syncthreads();
    if (thread_id == 0) {
        num_ijk_tasks = 0;
    }
    for (int task_id = thread_id; task_id < tot_tasks+thread_id; task_id += THREADS) {
        register int ijk_id = 0;
        int keep = 0;
        if (task_id < tot_tasks) {
            ijk_id = rem_task_idx[task_id];
            keep = ijk_tasks_info[ijk_id].remaining_imgs > 0;
        }

        int offset = mask_to_index(keep, swap, THREADS, thread_id);
        if (keep) {
            rem_task_idx[num_ijk_tasks + offset] = ijk_id;
        }
        __syncthreads();
        if (thread_id == 0) {
            num_ijk_tasks += swap[THREADS - 1];
        }
        __syncthreads();
    }
    __syncthreads();
}

__device__ inline
void _select_sub_ijk(uint32_t *sub_task_idx, int &num_sub_tasks,
                     int& img_not_processed, int& img_tile_size,
                     uint32_t *rem_task_idx, int num_ijk_tasks,
                     ShellTripletTaskInfo *ijk_tasks_info, int *swap)
{
    setup_context();
    int thread_id = threadIdx_x;
    __syncthreads();
    if (thread_id == 0) {
        num_sub_tasks = 0;
        if (img_not_processed < img_tile_size) {
            img_tile_size = (img_not_processed+1) / 2;
        }
        img_not_processed -= img_tile_size;
    }
    __syncthreads();

    for (int task_id = thread_id; task_id < num_ijk_tasks+thread_id; task_id += THREADS) {
        register int ijk_id = 0;
        int keep = 0;
        int img_count = 0;
        if (task_id < num_ijk_tasks) {
            ijk_id = rem_task_idx[task_id];
            img_count = ijk_tasks_info[ijk_id].img_count;
            keep = img_count >= img_tile_size;
        }

        int offset = mask_to_index(keep, swap, THREADS, thread_id);
        if (keep) {
            sub_task_idx[num_sub_tasks + offset] = ijk_id;
            ijk_tasks_info[ijk_id].img_count = img_count - img_tile_size;
        }
        __syncthreads();
        if (thread_id == 0) {
            num_sub_tasks += swap[THREADS - 1];
        }
        __syncthreads();
    }
    __syncthreads();
}

__device__ inline
void _filter_jk_images(uint32_t *img_pool, uint32_t *rem_task_idx,
                       int num_ijk_tasks, ShellTripletTaskInfo *ijk_tasks_info,
                       PBCIntEnvVars &envs, int *sp_img_idx,
                       const SRInt3c2eScreen *screen = nullptr,
                       SRCachedEstimator *cached = nullptr)
{
    setup_context();
    int thread_id = threadIdx_x;
    DECLARE_SHARED(int, task_head);
    if (thread_id == 0) {
        task_head = THREADS;
    }
    __syncthreads();

    double *img_coords = envs.img_coords;
    uint32_t nimgs = envs.nimgs;
    register int remaining_imgs = 0;
    register int task_id = -1;
    register int ijk_id = 0;
    register int img_count = MAX_IMGS_PER_TASK;
    float theta, theta_ij, aj_aij, theta_rr_threshold;
    float xjxi, yjyi, zjzi;
    float xixk, yiyk, zizk;
    uint32_t img0;
    SRInt3c2eEstimator estimator;
    SRCachedEstimator cached_estimator;
    const bool use_row_cutoff = cached != nullptr && screen->tail_mode == 3;
    int previous_jL = -1;
    float bra_x = 0.f, bra_y = 0.f, bra_z = 0.f, bra_d2 = 0.f;
    double row_cutoff2 = 0.;
    while (1) {
        if (img_count == MAX_IMGS_PER_TASK || remaining_imgs <= 0) {
            if (task_id < 0) { // the first iteration, nothing needs to be updated
                task_id = thread_id;
            } else {
                ijk_tasks_info[ijk_id].img_count = img_count;
                ijk_tasks_info[ijk_id].remaining_imgs = remaining_imgs;
                // next available ijk_task
                task_id = atomicAdd(&task_head, 1);
            }
            if (task_id >= num_ijk_tasks) break;

            img_count = 0;
            previous_jL = -1; // coordinates must be reloaded for each task
            ijk_id = rem_task_idx[task_id];
            ShellTripletTaskInfo cur_task = ijk_tasks_info[ijk_id];
            remaining_imgs = cur_task.remaining_imgs;
            if (remaining_imgs <= 0) continue;
            img0 = cur_task.img_j_offset;
            theta = cur_task.theta;
            theta_ij = cur_task.theta_ij;
            aj_aij = cur_task.aj_ij;
            theta_rr_threshold = cur_task.theta_rr_threshold;
            xjxi = cur_task.xjxi;
            yjyi = cur_task.yjyi;
            zjzi = cur_task.zjzi;
            xixk = cur_task.xixk;
            yiyk = cur_task.yiyk;
            zizk = cur_task.zizk;
            if (cached != nullptr) cached_estimator = cached[ijk_id];
            if (screen != nullptr && cached == nullptr) {
                int bvk_nbas = envs.nbas * envs.bvk_ncells;
                uint32_t ij = screen->bas_ij_idx[cur_task.pair_ij];
                int i = ij / bvk_nbas, j = ij % bvk_nbas, k = cur_task.ksh;
                estimator = SRInt3c2eEstimator::make(
                    screen->exps[i], screen->exps[j], screen->exps[k],
                    screen->coefs[i], screen->coefs[j], screen->coefs[k],
                    screen->li, screen->lj, screen->lk, screen->omega, screen->scale);
            }
        }

        remaining_imgs--;
        int jL = remaining_imgs / nimgs;
        int kL = remaining_imgs - nimgs * jL;
        jL = sp_img_idx[img0 + (uint32_t)jL];
        float xixkL = xixk - img_coords[kL*3+0];
        float yiykL = yiyk - img_coords[kL*3+1];
        float zizkL = zizk - img_coords[kL*3+2];
        float xjLxi, yjLyi, zjLzi, rr_ij;
        if (use_row_cutoff) {
            if (jL != previous_jL) {
                bra_x = xjxi + img_coords[jL*3+0];
                bra_y = yjyi + img_coords[jL*3+1];
                bra_z = zjzi + img_coords[jL*3+2];
                bra_d2 = bra_x*bra_x + bra_y*bra_y + bra_z*bra_z;
                if (cached_estimator.row_image != jL) {
                    cached_estimator.row_cutoff2 = SRConditionalTail::cutoff_upper2(
                        cached_estimator.log_amplitude-cached_estimator.mu*bra_d2,
                        cached_estimator.log_cutoff, cached_estimator.theta,
                        cached_estimator.gamma);
                    cached_estimator.row_image = jL;
                    // Keep the current row across image-pool refills, without
                    // an O(tasks*images) table or any change to the task ABI.
                    cached[ijk_id].row_cutoff2 = cached_estimator.row_cutoff2;
                    cached[ijk_id].row_image = jL;
                }
                row_cutoff2 = cached_estimator.row_cutoff2;
                previous_jL = jL;
            }
            if (row_cutoff2 < 0.) {
                remaining_imgs -= kL; // skip the rest of this wholly rejected row
                continue;
            }
            xjLxi = bra_x; yjLyi = bra_y; zjLzi = bra_z; rr_ij = bra_d2;
        } else {
            xjLxi = xjxi + img_coords[jL*3+0];
            yjLyi = yjyi + img_coords[jL*3+1];
            zjLzi = zjzi + img_coords[jL*3+2];
            rr_ij = xjLxi*xjLxi + yjLyi*yjLyi + zjLzi*zjLzi;
        }
        float theta_ij_rr = theta_ij * rr_ij;
        float xijk = xjLxi * aj_aij + xixkL;
        float yijk = yjLyi * aj_aij + yiykL;
        float zijk = zjLzi * aj_aij + zizkL;
        float rr = xijk * xijk + yijk * yijk + zijk * zijk;
        float theta_rr = theta * rr + theta_ij_rr;
        //if (theta_rr < REMOTE_THRESHOLD) {
        //    // theta*rr ~ log_cutoff would be the largest rr we need to consider
        //    // dri_fac and drj_fac at this rr would be the upper limit of the
        //    // contribution from these factors.
        //    // The approx value of dri_fac and drj_fac are estimated and
        //    // cached in the ijk_tasks_info
        //    float rt_aij = omega_aij * sqrtf(rr);
        //    float dr = sqrtf(rr_ij);
        //    float dri = aj_aij * dr + rt_aij;
        //    float drj = ai_aij * dr + rt_aij;
        //    float dri_fac = .5f*li * logf(dri*dri + li*u + 1e-9f);
        //    float drj_fac = .5f*lj * logf(drj*drj + lj*u + 1e-9f);
        //    float estimator = dri_fac + drj_fac - theta_rr;
        //    if (estimator > log_cutoff) {
        //        img_pool[img_count*POOL_SIZE+task_id] = jL * nimgs + kL;
        //        img_count++;
        //    }
        //}
        bool keep = theta_rr < theta_rr_threshold;
        if (screen != nullptr && cached == nullptr) {
            // Replace ONLY the SR predicate. Global images and the overlap gate
            // are unchanged. cutoff already equals tau/S_lattice: apply S ONCE.
            // Direct evaluation intentionally has no cached root or radial prefix.
            double log_est = estimator.log_value(rr_ij, rr, screen->li, screen->lj, screen->lk);
            keep = !(log_est < screen->log_cutoff); // retain equality and NaNs
        }
        if (use_row_cutoff) {
            keep = !(double(rr) > row_cutoff2); // retain equality and NaNs
        } else if (cached != nullptr) {
            double log_est = cached_estimator.log_value(rr_ij, rr);
            // Tail mode uses a task-local epsilon; legacy cached modes keep the old epsilon.
            keep = !(log_est < cached_estimator.log_cutoff);
        }
        if (keep) {
            img_pool[ijk_id+POOL_SIZE*img_count] = jL * nimgs + kL;
            img_count++;
        }
    }
    __syncthreads();
}

// The two functions do not work on SYCL. The final shuffle in block_max runs on
// only the first nwarps lanes. The SYCL shuffle maps to a whole-subgroup
// collective and ignores the lane mask and width.
#ifndef USE_SYCL
__device__ inline
int warp_max(int val)
{
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        // ~0 masks in all lanes of the wavefront (32 or 64). A 32-bit
        // 0xffffffff would drop lanes 32-63 on wave64; on CUDA ~0 is 0xffffffff.
        val = max(val, __shfl_down_sync(~0, val, offset, WARP_SIZE));
    }
    return val;
}

__device__ inline
void block_max(int val, int& out)
{
    setup_context();
    int thread_id = threadIdx_x;
    val = warp_max(val);
    constexpr int nwarps = THREADS / WARP_SIZE;
    __shared__ int buf[nwarps];
    int lane = thread_id % WARP_SIZE;
    int warp_id = thread_id / WARP_SIZE;
    if (lane == 0) {
        buf[warp_id] = val;
    }
    __syncthreads();
    if (thread_id < nwarps) {
        val = buf[thread_id];
        constexpr unsigned int mask = (1u << nwarps) - 1;
        for (int offset = nwarps / 2; offset > 0; offset >>= 1) {
            val = max(val, __shfl_down_sync(mask, val, offset, nwarps));
        }
        if (thread_id == 0) {
            out = val;
        }
    }
    __syncthreads();
}
#endif
