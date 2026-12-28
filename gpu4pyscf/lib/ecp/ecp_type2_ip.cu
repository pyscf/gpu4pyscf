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
#include "ecp_type2_ip.cuh"

template <int LI, int LJ, int LC> __global__
void type2_cart_ip1(double *gctr,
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
    const int ioff = ao_loc[ish];
    const int joff = ao_loc[jsh];
    const int ecp_id = ecpbas[ECP_ATOM_ID+ecploc[ksh]*BAS_SLOTS];
    gctr += 3*ecp_id*nao*nao + ioff*nao + joff;

    constexpr int nfi = (LI+1) * (LI+2) / 2;
    constexpr int nfj = (LJ+1) * (LJ+2) / 2;
    DECLARE_SHARED(double, gctr_smem, [nfi*nfj*3]);
    for (int ij = threadIdx_x; ij < nfi*nfj*3; ij+=blockDim_x){
        gctr_smem[ij] = 0.0;
    }
    __syncthreads();

    constexpr int nfi1 = (LI+2) * (LI+3)/2;
    DECLARE_SHARED(double, buf, [nfi1*nfj]);
    type2_cart_unrolled_kernel<1,0,LI+1,LJ,LC>(
        buf, ish, jsh, ksh, 
        ecpbas, ecploc, 
        atm, bas, env);
    _li_down(gctr_smem, buf, LI, LJ);
    __syncthreads();
    if constexpr (LI > 0){
        type2_cart_unrolled_kernel<0,0,LI-1,LJ,LC>(
            buf, ish, jsh, ksh, 
            ecpbas, ecploc, 
            atm, bas, env);
        _li_up(gctr_smem, buf, LI, LJ);
        __syncthreads();
    }

    for (int ij = threadIdx_x; ij < nfi*nfj; ij+=blockDim_x){
        const int i = ij%nfi;
        const int j = ij/nfi;
        double *gx = gctr;
        double *gy = gctr +   nao*nao;
        double *gz = gctr + 2*nao*nao;
        atomicAdd(gx + i*nao + j, gctr_smem[ij]);
        atomicAdd(gy + i*nao + j, gctr_smem[ij+nfi*nfj]);
        atomicAdd(gz + i*nao + j, gctr_smem[ij+2*nfi*nfj]);
    }
    return;
}


__global__
void type2_cart_ip1_general(double *gctr,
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
    const int ioff = ao_loc[ish];
    const int joff = ao_loc[jsh];
    const int ecp_id = ecpbas[ECP_ATOM_ID+ecploc[ksh]*BAS_SLOTS];
    gctr += 3*ecp_id*nao*nao + ioff*nao + joff;

    DECLARE_SHARED(double, gctr_smem, [NF_MAX*NF_MAX*3]);
    for (int ij = threadIdx_x; ij < NF_MAX*NF_MAX*3; ij+=blockDim_x){
        gctr_smem[ij] = 0.0;
    }
    __syncthreads();

    constexpr int NFI_MAX = (AO_LMAX+2)*(AO_LMAX+3)/2;
    constexpr int NFJ_MAX = (AO_LMAX+1)*(AO_LMAX+2)/2;
    DECLARE_SHARED(double, buf, [NFI_MAX*NFJ_MAX]);
    type2_cart_kernel<1,0>(
        buf, LI+1, LJ, LC, 
        ish, jsh, ksh, 
        ecpbas, ecploc, 
        atm, bas, env);
    _li_down(gctr_smem, buf, LI, LJ);
    __syncthreads();
    if (LI > 0){
        type2_cart_kernel<0,0>(
            buf, LI-1, LJ, LC, 
            ish, jsh, ksh, 
            ecpbas, ecploc, 
            atm, bas, env);
        _li_up(gctr_smem, buf, LI, LJ);
        __syncthreads();
    }

    const int nfi = (LI+1) * (LI+2) / 2;
    const int nfj = (LJ+1) * (LJ+2) / 2;
    for (int ij = threadIdx_x; ij < nfi*nfj; ij+=blockDim_x){
        const int i = ij%nfi;
        const int j = ij/nfi;
        double *gx = gctr;
        double *gy = gctr +   nao*nao;
        double *gz = gctr + 2*nao*nao;
        atomicAdd(gx + i*nao + j, gctr_smem[ij]);
        atomicAdd(gy + i*nao + j, gctr_smem[ij+nfi*nfj]);
        atomicAdd(gz + i*nao + j, gctr_smem[ij+2*nfi*nfj]);
    }
    return;
}

int ECP_type2_ip_cart(double *gctr,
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
    case 0:  LAUNCH_KERNEL((type2_cart_ip1<0,0,0>), blocks, threads, 0, stream, gctr, ao_loc, nao, tasks, ntasks, ecpbas, ecploc, atm, bas, env); break;
    case 1:  LAUNCH_KERNEL((type2_cart_ip1<0,0,1>), blocks, threads, 0, stream, gctr, ao_loc, nao, tasks, ntasks, ecpbas, ecploc, atm, bas, env); break;
    case 2:  LAUNCH_KERNEL((type2_cart_ip1<0,0,2>), blocks, threads, 0, stream, gctr, ao_loc, nao, tasks, ntasks, ecpbas, ecploc, atm, bas, env); break;
    case 3:  LAUNCH_KERNEL((type2_cart_ip1<0,0,3>), blocks, threads, 0, stream, gctr, ao_loc, nao, tasks, ntasks, ecpbas, ecploc, atm, bas, env); break;
    case 10:  LAUNCH_KERNEL((type2_cart_ip1<0,1,0>), blocks, threads, 0, stream, gctr, ao_loc, nao, tasks, ntasks, ecpbas, ecploc, atm, bas, env); break;
    case 11:  LAUNCH_KERNEL((type2_cart_ip1<0,1,1>), blocks, threads, 0, stream, gctr, ao_loc, nao, tasks, ntasks, ecpbas, ecploc, atm, bas, env); break;
    case 12:  LAUNCH_KERNEL((type2_cart_ip1<0,1,2>), blocks, threads, 0, stream, gctr, ao_loc, nao, tasks, ntasks, ecpbas, ecploc, atm, bas, env); break;
    case 110: LAUNCH_KERNEL((type2_cart_ip1<1,1,0>), blocks, threads, 0, stream, gctr, ao_loc, nao, tasks, ntasks, ecpbas, ecploc, atm, bas, env); break;
    case 111: LAUNCH_KERNEL((type2_cart_ip1<1,1,1>), blocks, threads, 0, stream, gctr, ao_loc, nao, tasks, ntasks, ecpbas, ecploc, atm, bas, env); break;
    case 112: LAUNCH_KERNEL((type2_cart_ip1<1,1,2>), blocks, threads, 0, stream, gctr, ao_loc, nao, tasks, ntasks, ecpbas, ecploc, atm, bas, env); break;
    case 20:  LAUNCH_KERNEL((type2_cart_ip1<0,2,0>), blocks, threads, 0, stream, gctr, ao_loc, nao, tasks, ntasks, ecpbas, ecploc, atm, bas, env); break;
    case 21:  LAUNCH_KERNEL((type2_cart_ip1<0,2,1>), blocks, threads, 0, stream, gctr, ao_loc, nao, tasks, ntasks, ecpbas, ecploc, atm, bas, env); break;
    case 30:  LAUNCH_KERNEL((type2_cart_ip1<0,3,0>), blocks, threads, 0, stream, gctr, ao_loc, nao, tasks, ntasks, ecpbas, ecploc, atm, bas, env); break;
    case 120: LAUNCH_KERNEL((type2_cart_ip1<1,2,0>), blocks, threads, 0, stream, gctr, ao_loc, nao, tasks, ntasks, ecpbas, ecploc, atm, bas, env); break;

    // General kernel
    default: {
        const int li1 = li+2;
        const int lj1 = lj+1;
        const int lij1 = (li+1)+lj+1;
        const int nfi = (li+2)*(li+3)/2;
        const int nfj = (lj+1)*(lj+2)/2;
        const int lic1 = li1+lc+1;
        const int ljc1 = lj1+lc+1;
        const int lcc1 = 2*lc+1;
        const int blki = (lic1+1)/2 * lcc1;
        const int blkj = (ljc1+1)/2 * lcc1;

        int smem_size0 = lij1 * lic1 * ljc1; // rad_all
        int smem_size1 = li1*(li1+1)*(li1+2)/6 * blki; // omegai
        int smem_size2 = lj1*(lj1+1)*(lj1+2)/6 * blkj; // omegaj
        int smem_size3 = li1*lic1*nfi; // angi
        int smem_size4 = lj1*ljc1*nfj; // angj

        int dynamic_smem_size = smem_size0 + smem_size1 + smem_size2 + smem_size3 + smem_size4;
        cudaError_t err = cudaFuncSetAttribute(
            type2_cart_ip1_general,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            dynamic_smem_size*sizeof(double));

        if (err != cudaSuccess) {
            // More shared memory than a block can have on this device
            (void)cudaGetLastError();
            return ECP_type2_ip_cart_lowmem(gctr, ao_loc, nao, tasks, ntasks,
                ecpbas, ecploc, atm, bas, env, li, lj, lc, stream);
        }

        LAUNCH_KERNEL((type2_cart_ip1_general), blocks, threads, dynamic_smem_size*sizeof(double), stream,
            gctr, li, lj, lc,
            ao_loc, nao,
            tasks, ntasks,
            ecpbas, ecploc,
            atm, bas, env);
    }}
    return 0;
}
