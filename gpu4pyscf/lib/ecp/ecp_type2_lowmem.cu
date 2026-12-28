/*
 * Copyright 2021-2025 The PySCF Developers. All Rights Reserved.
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
#include "gpu_compat.h"
#include "ecp.h"
#include "ecp_launchers.h"
#include "bessel.cuh"
#include "cart2sph.cuh"
#include "gauss_chebyshev.cuh"
#include "common.cuh"
#include "type2_ang_nuc.cuh"
#include "ecp_type2.cuh"

// For g shells with a g projector, the scratch of type2_cart_kernel can
// exceed the shared memory a block may have on some GPUs (64 KB). The
// *_lowmem kernels use type2_cart_kernel_lowmem instead, which keeps the
// angular factors omegai and omegaj, the largest arrays, in a per-block
// global-memory workspace. rad_all, angi and angj, which the inner loop
// reads, stay in shared memory.
__host__ __device__ inline
int type2_omega_size(const int LI, const int LC){
    return (LI+LC+2)/2 * (LI+1)*(LI+2)*(LI+3)/6 * (2*LC+1);
}

__host__ __device__ inline
int type2_lowmem_smem_size(const int LI, const int LJ, const int LC){
    const int nfi = (LI+1) * (LI+2) / 2;
    const int nfj = (LJ+1) * (LJ+2) / 2;
    return (LI+LJ+1)*(LI+LC+1)*(LJ+LC+1)  // rad_all
         + (LI+1)*nfi*(LI+LC+1)           // angi
         + (LJ+1)*nfj*(LJ+LC+1);          // angj
}

__host__ __device__ inline
int type2_lowmem_work_size(const int LI, const int LJ, const int LC){
    return type2_omega_size(LI, LC) + type2_omega_size(LJ, LC);
}

// type2_cart_kernel with omegai and omegaj in the global workspace omega
template <int orderi, int orderj> __device__
void type2_cart_kernel_lowmem(double *gctr,
                const int LI, const int LJ, const int LC,
                const int ish, const int jsh, const int ksh,
                const int *ecpbas, const int *ecploc,
                const int *atm, const int *bas, const double *env,
                double *omega)
{
    setup_context();
    DYNAMIC_SHARED_PTR(double, smem);

    const double *ri = env + atm[PTR_COORD+bas[ATOM_OF+ish*BAS_SLOTS]*ATM_SLOTS];
    const double *rj = env + atm[PTR_COORD+bas[ATOM_OF+jsh*BAS_SLOTS]*ATM_SLOTS];

    const int atm_id = ecpbas[ATOM_OF+ecploc[ksh]*BAS_SLOTS];
    const double *rc = env + atm[PTR_COORD+atm_id*ATM_SLOTS];

    double rca[3], rcb[3];
    rca[0] = rc[0] - ri[0];
    rca[1] = rc[1] - ri[1];
    rca[2] = rc[2] - ri[2];
    rcb[0] = rc[0] - rj[0];
    rcb[1] = rc[1] - rj[1];
    rcb[2] = rc[2] - rj[2];

    double* omegai = omega;
    double* omegaj = omegai + type2_omega_size(LI, LC);

    type2_facs_omega(omegai, LI, LC, rca);
    type2_facs_omega(omegaj, LJ, LC, rcb);
    __syncthreads();

    double* rad_all = smem;
    set_shared_memory(rad_all, (LI+LJ+1)*(LI+LC+1)*(LJ+LC+1));

    const int npi = bas[NPRIM_OF+ish*BAS_SLOTS];
    const int npj = bas[NPRIM_OF+jsh*BAS_SLOTS];
    const double *ai = env + bas[PTR_EXP+ish*BAS_SLOTS];
    const double *aj = env + bas[PTR_EXP+jsh*BAS_SLOTS];
    const double *ci = env + bas[PTR_COEFF+ish*BAS_SLOTS];
    const double *cj = env + bas[PTR_COEFF+jsh*BAS_SLOTS];

    const double dca = norm3d(rca[0], rca[1], rca[2]);
    const double dcb = norm3d(rcb[0], rcb[1], rcb[2]);

    double radi[AO_LMAX+ECP_LMAX+orderi+1];
    type2_facs_rad<orderi>(radi, LI+LC, npi, dca, ci, ai);
    double radj[AO_LMAX+ECP_LMAX+orderj+1];
    type2_facs_rad<orderj>(radj, LJ+LC, npj, dcb, cj, aj);

    double ur = 0.0;
    // Each ECP shell has multiple powers and primitive basis
    for (int kbas = ecploc[ksh]; kbas < ecploc[ksh+1]; kbas++){
        ur += rad_part(kbas, ecpbas, env);
    }
    double ur_tmp = ur;
    for (int p = 0; p <= LI+LJ; p++){
        double *prad = rad_all + p*(LI+LC+1)*(LJ+LC+1);
        for (int i = 0; i <= LI+LC; i++){
        for (int j = 0; j <= LJ+LC; j++){
            block_reduce(radi[i]*radj[j]*ur_tmp, prad+i*(LJ+LC+1)+j);
        }}
        const int ir = threadIdx_x;
        ur_tmp *= r128[ir];
    }
    __syncthreads();

    const int nfi = (LI+1) * (LI+2) / 2;
    const int nfj = (LJ+1) * (LJ+2) / 2;
    double* angi = rad_all + (LI+LJ+1)*(LI+LC+1)*(LJ+LC+1);
    double* angj = angi + (LI+1)*nfi*(LI+LC+1);

    const double fac = 16.0 * M_PI * M_PI * _common_fac[LI] * _common_fac[LJ];

    for (int ij = threadIdx_x; ij < nfi*nfj; ij+=blockDim_x){
        gctr[ij] = 0.0;
    }
    __syncthreads();

    // (k+l)pq,kimp,ljmq->ij
    for (int m = 0; m < 2*LC+1; m++){
        type2_ang(angi, LI, LC, rca, omegai+m);
        type2_ang(angj, LJ, LC, rcb, omegaj+m);
        __syncthreads();
        for (int ij = threadIdx_x; ij < nfi*nfj; ij+=blockDim_x){
            const int i = ij%nfi;
            const int j = ij/nfi;
            double s = 0;
            for (int k = 0; k <= LI; k++){
            for (int l = 0; l <= LJ; l++){
                const int LIC1 = LI+LC+1;
                const int LJC1 = LJ+LC+1;
                double *pangi = angi + k*nfi*LIC1 + i*LIC1;
                double *pangj = angj + l*nfj*LJC1 + j*LJC1;
                double *prad = rad_all + (k+l)*LIC1*LJC1;

                double reg_angi[AO_LMAX+ECP_LMAX+orderi+1];
                double reg_angj[AO_LMAX+ECP_LMAX+orderj+1];
                for (int p = 0; p < LIC1; p++){reg_angi[p] = pangi[p];}
                for (int q = 0; q < LJC1; q++){reg_angj[q] = pangj[q];}
                for (int p = 0; p < LIC1; p++){
                for (int q = 0; q < LJC1; q++){
                    s += prad[p*LJC1+q] * reg_angi[p] * reg_angj[q];
                }}
            }}
            gctr[ij] += fac*s;
        }
        __syncthreads();
    }
}

__global__
void type2_cart_ip1_lowmem(double *gctr,
                const int LI, const int LJ, const int LC,
                const int *ao_loc, const int nao,
                const int *tasks, const int ntasks,
                const int *ecpbas, const int *ecploc,
                const int *atm, const int *bas, const double *env,
                double *work, const int work_size)
{
    setup_context();
    double *omega = work + (size_t)blockIdx_x * work_size;
    DECLARE_SHARED(double, gctr_smem, [NF_MAX*NF_MAX*3]);
    constexpr int NFI_MAX = (AO_LMAX+2)*(AO_LMAX+3)/2;
    constexpr int NFJ_MAX = (AO_LMAX+1)*(AO_LMAX+2)/2;
    DECLARE_SHARED(double, buf, [NFI_MAX*NFJ_MAX]);

    for (int task_id = blockIdx_x; task_id < ntasks; task_id += gridDim_x){
        const int ish = tasks[task_id];
        const int jsh = tasks[task_id + ntasks];
        const int ksh = tasks[task_id + 2*ntasks];
        const int ioff = ao_loc[ish];
        const int joff = ao_loc[jsh];
        const int ecp_id = ecpbas[ECP_ATOM_ID+ecploc[ksh]*BAS_SLOTS];
        double *pgctr = gctr + 3*ecp_id*nao*nao + ioff*nao + joff;

        for (int ij = threadIdx_x; ij < NF_MAX*NF_MAX*3; ij+=blockDim_x){
            gctr_smem[ij] = 0.0;
        }
        __syncthreads();

        type2_cart_kernel_lowmem<1,0>(
            buf, LI+1, LJ, LC,
            ish, jsh, ksh,
            ecpbas, ecploc,
            atm, bas, env, omega);
        _li_down(gctr_smem, buf, LI, LJ);
        __syncthreads();
        if (LI > 0){
            type2_cart_kernel_lowmem<0,0>(
                buf, LI-1, LJ, LC,
                ish, jsh, ksh,
                ecpbas, ecploc,
                atm, bas, env, omega);
            _li_up(gctr_smem, buf, LI, LJ);
            __syncthreads();
        }

        const int nfi = (LI+1) * (LI+2) / 2;
        const int nfj = (LJ+1) * (LJ+2) / 2;
        for (int ij = threadIdx_x; ij < nfi*nfj; ij+=blockDim_x){
            const int i = ij%nfi;
            const int j = ij/nfi;
            double *gx = pgctr;
            double *gy = pgctr +   nao*nao;
            double *gz = pgctr + 2*nao*nao;
            atomicAdd(gx + i*nao + j, gctr_smem[ij]);
            atomicAdd(gy + i*nao + j, gctr_smem[ij+nfi*nfj]);
            atomicAdd(gz + i*nao + j, gctr_smem[ij+2*nfi*nfj]);
        }
        __syncthreads();
    }
}

__global__
void type2_cart_ipipv_lowmem(double *gctr,
                const int LI, const int LJ, const int LC,
                const int *ao_loc, const int nao,
                const int *tasks, const int ntasks,
                const int *ecpbas, const int *ecploc,
                const int *atm, const int *bas, const double *env,
                double *work, const int work_size)
{
    setup_context();
    double *omega = work + (size_t)blockIdx_x * work_size;
    constexpr int nfi2_max = (AO_LMAX+3)*(AO_LMAX+4)/2;
    constexpr int nfi1_max = (AO_LMAX+2)*(AO_LMAX+3)/2;
    constexpr int nfj_max = (AO_LMAX+1)*(AO_LMAX+2)/2;
    DECLARE_SHARED(double, buf1, [nfi2_max*nfj_max]);
    DYNAMIC_SHARED_PTR(double, smem);
    double *buf = smem;

    for (int task_id = blockIdx_x; task_id < ntasks; task_id += gridDim_x){
        const int ish = tasks[task_id];
        const int jsh = tasks[task_id + ntasks];
        const int ksh = tasks[task_id + 2*ntasks];

        const int ioff = ao_loc[ish];
        const int joff = ao_loc[jsh];
        const int ecp_id = ecpbas[ECP_ATOM_ID+ecploc[ksh]*BAS_SLOTS];
        double *pgctr = gctr + ioff*nao + joff + 9*ecp_id*nao*nao;

        type2_cart_kernel_lowmem<2,0>(
            buf1, LI+2, LJ, LC,
            ish, jsh, ksh,
            ecpbas, ecploc,
            atm, bas, env, omega);

        set_shared_memory(buf, 3*nfi1_max*nfj_max);
        _li_down(buf, buf1, LI+1, LJ);
        __syncthreads();
        _li_down_and_write(pgctr, buf, LI, LJ, nao);
        __syncthreads();

        type2_cart_kernel_lowmem<1,0>(
            buf1, LI, LJ, LC,
            ish, jsh, ksh,
            ecpbas, ecploc,
            atm, bas, env, omega);
        set_shared_memory(buf, 3*nfi1_max*nfj_max);
        _li_up(buf, buf1, LI+1, LJ);
        __syncthreads();
        _li_down_and_write(pgctr, buf, LI, LJ, nao);
        __syncthreads();

        if (LI > 0){
            set_shared_memory(buf, 3*nfi1_max*nfj_max);
            _li_down(buf, buf1, LI-1, LJ);
            __syncthreads();
            _li_up_and_write(pgctr, buf, LI, LJ, nao);
            __syncthreads();
            if (LI > 1){
                type2_cart_kernel_lowmem<0,0>(
                    buf1, LI-2, LJ, LC,
                    ish, jsh, ksh,
                    ecpbas, ecploc,
                    atm, bas, env, omega);
                set_shared_memory(buf, 3*nfi1_max*nfj_max);
                _li_up(buf, buf1, LI-1, LJ);
                __syncthreads();
                _li_up_and_write(pgctr, buf, LI, LJ, nao);
            }
        }
        __syncthreads();
    }
}

__global__
void type2_cart_ipvip_lowmem(double *gctr,
                const int LI, const int LJ, const int LC,
                const int *ao_loc, const int nao,
                const int *tasks, const int ntasks,
                const int *ecpbas, const int *ecploc,
                const int *atm, const int *bas, const double *env,
                double *work, const int work_size)
{
    setup_context();
    double *omega = work + (size_t)blockIdx_x * work_size;
    constexpr int nfi_max = (AO_LMAX+1)*(AO_LMAX+2)/2;
    constexpr int nfi1_max = (AO_LMAX+2)*(AO_LMAX+3)/2;
    constexpr int nfj1_max = (AO_LMAX+2)*(AO_LMAX+3)/2;
    DECLARE_SHARED(double, buf1, [nfi1_max*nfj1_max]);
    DYNAMIC_SHARED_PTR(double, smem);
    double *buf = smem;

    for (int task_id = blockIdx_x; task_id < ntasks; task_id += gridDim_x){
        const int ish = tasks[task_id];
        const int jsh = tasks[task_id + ntasks];
        const int ksh = tasks[task_id + 2*ntasks];

        const int ioff = ao_loc[ish];
        const int joff = ao_loc[jsh];
        const int ecp_id = ecpbas[ECP_ATOM_ID+ecploc[ksh]*BAS_SLOTS];
        double *pgctr = gctr + ioff*nao + joff + 9*ecp_id*nao*nao;

        type2_cart_kernel_lowmem<1,1>(
            buf1, LI+1, LJ+1, LC,
            ish, jsh, ksh,
            ecpbas, ecploc,
            atm, bas, env, omega);

        set_shared_memory(buf, 3*nfi_max*nfj1_max);
        _li_down(buf, buf1, LI, LJ+1);
        __syncthreads();
        _lj_down_and_write(pgctr, buf, LI, LJ, nao);
        __syncthreads();
        if (LI > 0){
            type2_cart_kernel_lowmem<0,1>(
                buf1, LI-1, LJ+1, LC,
                ish, jsh, ksh,
                ecpbas, ecploc,
                atm, bas, env, omega);
            set_shared_memory(buf, 3*nfi_max*nfj1_max);
            _li_up(buf, buf1, LI, LJ+1);
            __syncthreads();
            _lj_down_and_write(pgctr, buf, LI, LJ, nao);
            __syncthreads();
        }

        if (LJ > 0){
            type2_cart_kernel_lowmem<1,0>(
                buf1, LI+1, LJ-1, LC,
                ish, jsh, ksh,
                ecpbas, ecploc,
                atm, bas, env, omega);
            set_shared_memory(buf, 3*nfi_max*nfj1_max);
            _li_down(buf, buf1, LI, LJ-1);
            __syncthreads();
            _lj_up_and_write(pgctr, buf, LI, LJ, nao);
            __syncthreads();
            if (LI > 0){
                type2_cart_kernel_lowmem<0,0>(
                    buf1, LI-1, LJ-1, LC,
                    ish, jsh, ksh,
                    ecpbas, ecploc,
                    atm, bas, env, omega);
                set_shared_memory(buf, 3*nfi_max*nfj1_max);
                _li_up(buf, buf1, LI, LJ-1);
                __syncthreads();
                _lj_up_and_write(pgctr, buf, LI, LJ, nao);
                __syncthreads();
            }
        }
        __syncthreads();
    }
}

// Launches a *_lowmem kernel. Its grid is at most two blocks per
// multiprocessor, and each block loops over tasks with its own omega
// workspace of work_size doubles, so the workspace does not grow with the
// number of tasks. The workspace is released once the kernel has finished.
template <auto kernel>
static int type2_launch_lowmem(const char *name,
                double *gctr, const int li, const int lj, const int lc,
                const int smem_size, const int work_size,
                const int *ao_loc, const int nao,
                const int *tasks, const int ntasks,
                const int *ecpbas, const int *ecploc,
                const int *atm, const int *bas, const double *env,
                cudaStream_t stream)
{
    if (ntasks == 0) return 0;
    cudaError_t err = cudaFuncSetAttribute(
        kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        smem_size*sizeof(double));
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA Error in cudaFuncSetAttribute %s (li,lj,lc = %d,%d,%d): %s\n", name, li,lj,lc, cudaGetErrorString(err));
        return 1;
    }

    int device;
    (void)cudaGetDevice(&device);
    int workers;
    (void)cudaDeviceGetAttribute(&workers, cudaDevAttrMultiProcessorCount, device);
    const int nblocks = min(ntasks, 2*workers);
    double *work = NULL;
    (void)cudaMalloc((void **)&work, (size_t)nblocks * work_size * sizeof(double));
    if (work == NULL) {
        fprintf(stderr, "CUDA Error in %s (li,lj,lc = %d,%d,%d): cannot allocate the workspace\n", name, li,lj,lc);
        return 1;
    }

    LAUNCH_KERNEL((kernel), make_grid(nblocks), make_block(THREADS), smem_size*sizeof(double), stream,
        gctr, li, lj, lc,
        ao_loc, nao,
        tasks, ntasks,
        ecpbas, ecploc,
        atm, bas, env,
        work, work_size);
    err = cudaGetLastError();
    (void)cudaStreamSynchronize(stream);
    (void)cudaFree(work);
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA Error in %s (li,lj,lc = %d,%d,%d): %s\n", name, li,lj,lc, cudaGetErrorString(err));
        return 1;
    }
    return 0;
}

constexpr int NF1_MAX = (AO_LMAX+2)*(AO_LMAX+3)/2;
constexpr int NF0_MAX = (AO_LMAX+1)*(AO_LMAX+2)/2;

int ECP_type2_ip_cart_lowmem(double *gctr,
            const int *ao_loc, const int nao,
            const int *tasks, const int ntasks,
            const int *ecpbas, const int *ecploc,
            const int *atm, const int *bas, const double *env,
            const int li, const int lj, const int lc, cudaStream_t stream)
{
    return type2_launch_lowmem<type2_cart_ip1_lowmem>(__func__,
        gctr, li, lj, lc,
        type2_lowmem_smem_size(li+1, lj, lc),
        type2_lowmem_work_size(li+1, lj, lc),
        ao_loc, nao, tasks, ntasks,
        ecpbas, ecploc, atm, bas, env, stream);
}

int ECP_type2_ipipv_cart_lowmem(double *gctr,
            const int *ao_loc, const int nao,
            const int *tasks, const int ntasks,
            const int *ecpbas, const int *ecploc,
            const int *atm, const int *bas, const double *env,
            const int li, const int lj, const int lc, cudaStream_t stream)
{
    return type2_launch_lowmem<type2_cart_ipipv_lowmem>(__func__,
        gctr, li, lj, lc,
        max(type2_lowmem_smem_size(li+2, lj, lc), 3*NF1_MAX*NF0_MAX),
        type2_lowmem_work_size(li+2, lj, lc),
        ao_loc, nao, tasks, ntasks,
        ecpbas, ecploc, atm, bas, env, stream);
}

int ECP_type2_ipvip_cart_lowmem(double *gctr,
            const int *ao_loc, const int nao,
            const int *tasks, const int ntasks,
            const int *ecpbas, const int *ecploc,
            const int *atm, const int *bas, const double *env,
            const int li, const int lj, const int lc, cudaStream_t stream)
{
    return type2_launch_lowmem<type2_cart_ipvip_lowmem>(__func__,
        gctr, li, lj, lc,
        max(type2_lowmem_smem_size(li+1, lj+1, lc), 3*NF0_MAX*NF1_MAX),
        type2_lowmem_work_size(li+1, lj+1, lc),
        ao_loc, nao, tasks, ntasks,
        ecpbas, ecploc, atm, bas, env, stream);
}
