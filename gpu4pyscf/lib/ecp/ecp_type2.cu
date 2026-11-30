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

template <int LI, int LJ, int LC> __global__
void type2_cart(double * __restrict__ gctr,
                const int *ao_loc, const int nao,
                const int *tasks, const int ntasks,
                const int *ecpbas, const int *ecploc,
                const int *atm, const int *bas, const double *env)
{
    setup_context();
    const int task_id = blockIdx_x;
    if (task_id >= ntasks){
        return;
    }

    const int ish = tasks[task_id];
    const int jsh = tasks[task_id + ntasks];
    const int ksh = tasks[task_id + 2*ntasks];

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

    constexpr int LI1 = LI+1;
    constexpr int LJ1 = LJ+1;
    constexpr int LIC1 = LI+LC+1;
    constexpr int LJC1 = LJ+LC+1;
    constexpr int LCC1 = (2*LC+1);

    constexpr int BLKI = (LIC1+1)/2 * LCC1;
    constexpr int BLKJ = (LJC1+1)/2 * LCC1;

    DECLARE_SHARED(double, omegai, [LI1*(LI1+1)*(LI1+2)/6 * BLKI]);
    DECLARE_SHARED(double, omegaj, [LJ1*(LJ1+1)*(LJ1+2)/6 * BLKJ]);

    type2_facs_omega<LI, LC>(omegai, rca);
    type2_facs_omega<LJ, LC>(omegaj, rcb);
    __syncthreads();

    const int npi = bas[NPRIM_OF+ish*BAS_SLOTS];
    const int npj = bas[NPRIM_OF+jsh*BAS_SLOTS];
    const double *ai = env + bas[PTR_EXP+ish*BAS_SLOTS];
    const double *aj = env + bas[PTR_EXP+jsh*BAS_SLOTS];
    const double *ci = env + bas[PTR_COEFF+ish*BAS_SLOTS];
    const double *cj = env + bas[PTR_COEFF+jsh*BAS_SLOTS];

    const double dca = norm3d(rca[0], rca[1], rca[2]);
    double radi[LIC1];
    type2_facs_rad<0>(radi, LI+LC, npi, dca, ci, ai);

    const double dcb = norm3d(rcb[0], rcb[1], rcb[2]);
    double radj[LJC1];
    type2_facs_rad<0>(radj, LJ+LC, npj, dcb, cj, aj);

    DECLARE_SHARED(double, rad_all, [(LI+LJ+1) * LIC1 * LJC1]);
    set_shared_memory(rad_all, (LI+LJ+1)*LIC1*LJC1);

    double ur = 0.0;
    // Each ECP shell has multiple powers and primitive basis
    for (int kbas = ecploc[ksh]; kbas < ecploc[ksh+1]; kbas++){
        ur += rad_part(kbas, ecpbas, env);
    }

    double root = 0.0;
    if (threadIdx_x < NGAUSS){
        root = r128[threadIdx_x];
    }
    for (int p = 0; p <= LI+LJ; p++){
        double *prad = rad_all + p*LIC1*LJC1;
        for (int i = 0; i <= LI+LC; i++){
        for (int j = 0; j <= LJ+LC; j++){
            block_reduce(radi[i]*radj[j]*ur, prad+i*LJC1+j);
        }}
        ur *= root;
    }
    __syncthreads();

    constexpr int nfi = (LI+1) * (LI+2) / 2;
    constexpr int nfj = (LJ+1) * (LJ+2) / 2;

    DECLARE_SHARED(double, angi, [LI1*nfi*LIC1]);
    DECLARE_SHARED(double, angj, [LJ1*nfj*LJC1]);

    const double fac = 16.0 * M_PI * M_PI * _common_fac[LI] * _common_fac[LJ];

    constexpr int nreg = (nfi*nfj + THREADS - 1)/THREADS;
    double reg_gctr[nreg];
    for (int i = 0; i < nreg; i++){
        reg_gctr[i] = 0.0;
    }

    // (k+l)pq,kimp,ljmq->ij
    for (int m = 0; m < LCC1; m++){
        type2_ang<LI, LC>(angi, rca, omegai+m);
        type2_ang<LJ, LC>(angj, rcb, omegaj+m);
        __syncthreads();
        for (int ij = threadIdx_x; ij < nfi*nfj; ij+=blockDim_x){
            const int i = ij%nfi;
            const int j = ij/nfi;
            double s = 0;
            for (int k = 0; k <= LI; k++){
            for (int l = 0; l <= LJ; l++){
                double *pangi = angi + k*nfi*LIC1 + i*LIC1;
                double *pangj = angj + l*nfj*LJC1 + j*LJC1;
                double *prad = rad_all + (k+l)*LIC1*LJC1;
                double reg_angi[LIC1];
                double reg_angj[LJC1];
                for (int p = 0; p < LIC1; p++){reg_angi[p] = pangi[p];}
                for (int q = 0; q < LJC1; q++){reg_angj[q] = pangj[q];}
                for (int p = 0; p < LIC1; p++){
                for (int q = 0; q < LJC1; q++){
                    s += prad[p*LJC1+q] * reg_angi[p] * reg_angj[q];
                }}
            }}
            reg_gctr[ij/THREADS] += fac*s;
        }
        __syncthreads();
    }

    const int ioff = ao_loc[ish];
    const int joff = ao_loc[jsh];
    for (int ij = threadIdx_x; ij < nfi*nfj; ij+=blockDim_x){
        const int i = ij%nfi;
        const int j = ij/nfi;
        double tmp = reg_gctr[ij/THREADS];
        atomicAdd(gctr + i+ioff + (j+joff)*nao, tmp);
        if (ish != jsh){
            atomicAdd(gctr + (i+ioff)*nao + j+joff, tmp);
        }
    }
    return;
}

__global__
void type2_cart_general(double * __restrict__ gctr,
                const int LI, const int LJ, const int LC,
                const int *ao_loc, const int nao,
                const int *tasks, const int ntasks,
                const int *ecpbas, const int *ecploc,
                const int *atm, const int *bas, const double *env)
{
    setup_context();
    const int task_id = blockIdx_x;
    if (task_id >= ntasks){
        return;
    }

    const int ish = tasks[task_id];
    const int jsh = tasks[task_id + ntasks];
    const int ksh = tasks[task_id + 2*ntasks];

    DYNAMIC_SHARED_PTR(double, smem);

    const double *ri = env + atm[PTR_COORD+bas[ATOM_OF+ish*BAS_SLOTS]*ATM_SLOTS];
    const double *rj = env + atm[PTR_COORD+bas[ATOM_OF+jsh*BAS_SLOTS]*ATM_SLOTS];

    const int atm_id = ecpbas[ATOM_OF+ecploc[ksh]*BAS_SLOTS];
    const double *rc = env + atm[PTR_COORD+atm_id*ATM_SLOTS];

    double ur = 0.0;
    // Each ECP shell has multiple powers and primitive basis
    for (int kbas = ecploc[ksh]; kbas < ecploc[ksh+1]; kbas++){
        ur += rad_part(kbas, ecpbas, env);
    }

    double rca[3], rcb[3];
    rca[0] = rc[0] - ri[0];
    rca[1] = rc[1] - ri[1];
    rca[2] = rc[2] - ri[2];
    rcb[0] = rc[0] - rj[0];
    rcb[1] = rc[1] - rj[1];
    rcb[2] = rc[2] - rj[2];

    double* omegai = smem + (LI+LJ+1) * (LI+LC+1) * (LJ+LC+1);
    double* omegaj = omegai + (LI+LC+2)/2 * (LI+1)*(LI+2)*(LI+3)/6 * (2*LC+1);

    type2_facs_omega(omegai, LI, LC, rca);
    type2_facs_omega(omegaj, LJ, LC, rcb);
    __syncthreads();

    const int npi = bas[NPRIM_OF+ish*BAS_SLOTS];
    const int npj = bas[NPRIM_OF+jsh*BAS_SLOTS];
    const double *ai = env + bas[PTR_EXP+ish*BAS_SLOTS];
    const double *aj = env + bas[PTR_EXP+jsh*BAS_SLOTS];
    const double *ci = env + bas[PTR_COEFF+ish*BAS_SLOTS];
    const double *cj = env + bas[PTR_COEFF+jsh*BAS_SLOTS];

    double radi[AO_LMAX+ECP_LMAX+1];
    const double dca = norm3d(rca[0], rca[1], rca[2]);
    type2_facs_rad<0>(radi, LI+LC, npi, dca, ci, ai);

    double radj[AO_LMAX+ECP_LMAX+1];
    const double dcb = norm3d(rcb[0], rcb[1], rcb[2]);
    type2_facs_rad<0>(radj, LJ+LC, npj, dcb, cj, aj);

    double root = 0.0;
    if (threadIdx_x < NGAUSS){
        root = r128[threadIdx_x];
    }
    double* rad_all = smem;
    set_shared_memory(rad_all, (LI+LJ+1)*(LI+LC+1)*(LJ+LC+1));
    for (int p = 0; p <= LI+LJ; p++){
        double *prad = rad_all + p*(LI+LC+1)*(LJ+LC+1);
        for (int i = 0; i <= LI+LC; i++){
        for (int j = 0; j <= LJ+LC; j++){
            block_reduce(radi[i]*radj[j]*ur, prad+i*(LJ+LC+1)+j);
        }}
        ur *= root;
    }

    const int nfi = (LI+1) * (LI+2) / 2;
    const int nfj = (LJ+1) * (LJ+2) / 2;
    double* angi = omegaj + (LJ+LC+2)/2 * (LJ+1)*(LJ+2)*(LJ+3)/6 * (2*LC+1);
    double* angj = angi + (LI+1)*nfi*(LI+LC+1);

    const double fac = 16.0 * M_PI * M_PI * _common_fac[LI] * _common_fac[LJ];

    constexpr int nreg = (NF_MAX*NF_MAX + THREADS - 1)/THREADS;
    double reg_gctr[nreg];
    for (int i = 0; i < nreg; i++){
        reg_gctr[i] = 0.0;
    }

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
                double reg_angi[AO_LMAX+ECP_LMAX+1];
                double reg_angj[AO_LMAX+ECP_LMAX+1];
                for (int p = 0; p < LIC1; p++){reg_angi[p] = pangi[p];}
                for (int q = 0; q < LJC1; q++){reg_angj[q] = pangj[q];}
                for (int p = 0; p < LIC1; p++){
                for (int q = 0; q < LJC1; q++){
                    s += prad[p*LJC1+q] * reg_angi[p] * reg_angj[q];
                }}
            }}
            reg_gctr[ij/THREADS] += fac*s;
        }
        __syncthreads();
    }

    const int ioff = ao_loc[ish];
    const int joff = ao_loc[jsh];
    double *gctr_ij = gctr + ioff + joff*nao;
    double *gctr_ji = gctr + joff + ioff*nao;
    for (int ij = threadIdx_x; ij < nfi*nfj; ij+=blockDim_x){
        const int i = ij%nfi;
        const int j = ij/nfi;
        double tmp = reg_gctr[ij/THREADS];
        atomicAdd(gctr_ij + i + j*nao, tmp);
        if (ish != jsh){
            atomicAdd(gctr_ji + i*nao + j, tmp);
        }
    }

    return;
}

int ECP_type2_cart(double *gctr,
            const int *ao_loc, const int nao,
            const int *tasks, const int ntasks,
            const int *ecpbas, const int *ecploc,
            const int *atm, const int *bas, const double *env,
            const int li, const int lj, const int lc, cudaStream_t stream)
{
    // one task per thread block
    auto threads = make_block(THREADS);
    auto blocks = make_grid(ntasks);
    int task_type = li * 100 + lj * 10 + lc;
    switch (task_type) {
    case 0:  LAUNCH_KERNEL((type2_cart<0,0,0>), blocks, threads, 0, stream, gctr, ao_loc, nao, tasks, ntasks, ecpbas, ecploc, atm, bas, env); break;
    case 1:  LAUNCH_KERNEL((type2_cart<0,0,1>), blocks, threads, 0, stream, gctr, ao_loc, nao, tasks, ntasks, ecpbas, ecploc, atm, bas, env); break;
    case 2:  LAUNCH_KERNEL((type2_cart<0,0,2>), blocks, threads, 0, stream, gctr, ao_loc, nao, tasks, ntasks, ecpbas, ecploc, atm, bas, env); break;
    case 3:  LAUNCH_KERNEL((type2_cart<0,0,3>), blocks, threads, 0, stream, gctr, ao_loc, nao, tasks, ntasks, ecpbas, ecploc, atm, bas, env); break;
    case 10:  LAUNCH_KERNEL((type2_cart<0,1,0>), blocks, threads, 0, stream, gctr, ao_loc, nao, tasks, ntasks, ecpbas, ecploc, atm, bas, env); break;
    case 11:  LAUNCH_KERNEL((type2_cart<0,1,1>), blocks, threads, 0, stream, gctr, ao_loc, nao, tasks, ntasks, ecpbas, ecploc, atm, bas, env); break;
    case 12:  LAUNCH_KERNEL((type2_cart<0,1,2>), blocks, threads, 0, stream, gctr, ao_loc, nao, tasks, ntasks, ecpbas, ecploc, atm, bas, env); break;
    case 110: LAUNCH_KERNEL((type2_cart<1,1,0>), blocks, threads, 0, stream, gctr, ao_loc, nao, tasks, ntasks, ecpbas, ecploc, atm, bas, env); break;
    case 111: LAUNCH_KERNEL((type2_cart<1,1,1>), blocks, threads, 0, stream, gctr, ao_loc, nao, tasks, ntasks, ecpbas, ecploc, atm, bas, env); break;
    case 112: LAUNCH_KERNEL((type2_cart<1,1,2>), blocks, threads, 0, stream, gctr, ao_loc, nao, tasks, ntasks, ecpbas, ecploc, atm, bas, env); break;
    case 20:  LAUNCH_KERNEL((type2_cart<0,2,0>), blocks, threads, 0, stream, gctr, ao_loc, nao, tasks, ntasks, ecpbas, ecploc, atm, bas, env); break;
    case 21:  LAUNCH_KERNEL((type2_cart<0,2,1>), blocks, threads, 0, stream, gctr, ao_loc, nao, tasks, ntasks, ecpbas, ecploc, atm, bas, env); break;
    case 30:  LAUNCH_KERNEL((type2_cart<0,3,0>), blocks, threads, 0, stream, gctr, ao_loc, nao, tasks, ntasks, ecpbas, ecploc, atm, bas, env); break;
    case 120: LAUNCH_KERNEL((type2_cart<1,2,0>), blocks, threads, 0, stream, gctr, ao_loc, nao, tasks, ntasks, ecpbas, ecploc, atm, bas, env); break;

    // General kernel
    default: {
        const int li1 = li+1;
        const int lj1 = lj+1;
        const int nfi = (li+1)*(li+2)/2;
        const int nfj = (lj+1)*(lj+2)/2;
        const int lic1 = li+lc+1;
        const int ljc1 = lj+lc+1;
        const int lcc1 = 2*lc+1;
        const int blki = (lic1+1)/2 * lcc1;
        const int blkj = (ljc1+1)/2 * lcc1;

        int smem_size0 = (li+lj+1) * lic1 * ljc1; // rad_all
        int smem_size1 = li1*(li1+1)*(li1+2)/6 * blki; // omegai
        int smem_size2 = lj1*(lj1+1)*(lj1+2)/6 * blkj; // omegaj
        int smem_size3 = li1*nfi*lic1; // angi
        int smem_size4 = lj1*nfj*ljc1; // angj
        int smem_size = smem_size0 + smem_size1 + smem_size2 + smem_size3 + smem_size4;

        LAUNCH_KERNEL(type2_cart_general, blocks, threads, smem_size*sizeof(double), stream,
            gctr,
            li, lj, lc,
            ao_loc, nao,
            tasks, ntasks,
            ecpbas, ecploc,
            atm, bas, env);
    }}
    return 0;
}
