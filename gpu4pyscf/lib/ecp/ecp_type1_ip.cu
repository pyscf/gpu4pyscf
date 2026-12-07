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
#include "type1_ang_nuc.cuh"
#include "ecp_type1.cuh"
#include "ecp_type1_ip.cuh"

template <int LI, int LJ> __global__
void type1_cart_ip1(double *gctr,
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

    constexpr int nfi1 = (LI+2)*(LI+3)/2;
    DECLARE_SHARED(double, buf, [nfi1*nfj]);

    type1_cart_unrolled_kernel<1,0,LI+1,LJ>(
        buf, ish, jsh, ksh,
        ecpbas, ecploc,
        atm, bas, env);
    __syncthreads();
    _li_down(gctr_smem, buf, LI, LJ);
    __syncthreads();

    if constexpr (LI > 0){
        type1_cart_unrolled_kernel<0,0,LI-1,LJ>(
            buf, ish, jsh, ksh,
            ecpbas, ecploc,
            atm, bas, env);
        __syncthreads();
        _li_up(gctr_smem, buf, LI, LJ);
        __syncthreads();
    }

    for (int ij = threadIdx_x; ij < nfi*nfj; ij+=blockDim_x){
        const int i = ij%nfi;
        const int j = ij/nfi;
        double *gx = gctr;
        double *gy = gctr +   nao*nao;
        double *gz = gctr + 2*nao*nao;
        atomicAdd(gx+i*nao+j, gctr_smem[ij]);
        atomicAdd(gy+i*nao+j, gctr_smem[ij+nfi*nfj]);
        atomicAdd(gz+i*nao+j, gctr_smem[ij+2*nfi*nfj]);
    }
    return;
}

__global__
void type1_cart_ip1_general(double *gctr,
                const int LI, const int LJ,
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

    constexpr int nfi_max = (AO_LMAX+2)*(AO_LMAX+3)/2;
    constexpr int nfj_max = (AO_LMAX+1)*(AO_LMAX+2)/2;
    DECLARE_SHARED(double, buf, [nfi_max*nfj_max]);

    type1_cart_kernel<1,0>(
        buf, LI+1, LJ,
        ish, jsh, ksh,
        ecpbas, ecploc,
        atm, bas, env);
    __syncthreads();
    _li_down(gctr_smem, buf, LI, LJ);
    __syncthreads();

    if (LI > 0){
        type1_cart_kernel<0,0>(
            buf, LI-1, LJ,
            ish, jsh, ksh,
            ecpbas, ecploc,
            atm, bas, env);
        __syncthreads();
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
        atomicAdd(gx+i*nao+j, gctr_smem[ij]);
        atomicAdd(gy+i*nao+j, gctr_smem[ij+nfi*nfj]);
        atomicAdd(gz+i*nao+j, gctr_smem[ij+2*nfi*nfj]);
    }
    return;
}

int ECP_type1_ip_cart(double *gctr,
            const int *ao_loc, const int nao,
            const int *tasks, const int ntasks,
            const int *ecpbas, const int *ecploc,
            const int *atm, const int *bas, const double *env,
            const int li, const int lj, const int lc, cudaStream_t stream)
{
    // one task per thread block
    auto threads = make_block(THREADS);
    auto blocks = make_grid(ntasks);
    int task_type = li * 10 + lj;
    switch (task_type) {
    case 0:  LAUNCH_KERNEL((type1_cart_ip1<0,0>), blocks, threads, 0, stream, gctr, ao_loc, nao, tasks, ntasks, ecpbas, ecploc, atm, bas, env); break;
    case 1:  LAUNCH_KERNEL((type1_cart_ip1<0,1>), blocks, threads, 0, stream, gctr, ao_loc, nao, tasks, ntasks, ecpbas, ecploc, atm, bas, env); break;
    case 11: LAUNCH_KERNEL((type1_cart_ip1<1,1>), blocks, threads, 0, stream, gctr, ao_loc, nao, tasks, ntasks, ecpbas, ecploc, atm, bas, env); break;
    case 2:  LAUNCH_KERNEL((type1_cart_ip1<0,2>), blocks, threads, 0, stream, gctr, ao_loc, nao, tasks, ntasks, ecpbas, ecploc, atm, bas, env); break;
    case 3:  LAUNCH_KERNEL((type1_cart_ip1<0,3>), blocks, threads, 0, stream, gctr, ao_loc, nao, tasks, ntasks, ecpbas, ecploc, atm, bas, env); break;
    case 12: LAUNCH_KERNEL((type1_cart_ip1<1,2>), blocks, threads, 0, stream, gctr, ao_loc, nao, tasks, ntasks, ecpbas, ecploc, atm, bas, env); break;
    case 4:  LAUNCH_KERNEL((type1_cart_ip1<0,4>), blocks, threads, 0, stream, gctr, ao_loc, nao, tasks, ntasks, ecpbas, ecploc, atm, bas, env); break;
    case 13: LAUNCH_KERNEL((type1_cart_ip1<1,3>), blocks, threads, 0, stream, gctr, ao_loc, nao, tasks, ntasks, ecpbas, ecploc, atm, bas, env); break;
    case 22: LAUNCH_KERNEL((type1_cart_ip1<2,2>), blocks, threads, 0, stream, gctr, ao_loc, nao, tasks, ntasks, ecpbas, ecploc, atm, bas, env); break;
    default: {
        const int lij1 = li+lj+2;
        const int lij3 = lij1*lij1*lij1;

        int smem_size = 0;
        smem_size += lij3;      // rad_ang
        smem_size += lij1*lij1; // rad_all
        LAUNCH_KERNEL((type1_cart_ip1_general), blocks, threads, smem_size*sizeof(double), stream,
            gctr, li, lj,
            ao_loc, nao,
            tasks, ntasks,
            ecpbas, ecploc,
            atm, bas, env);
    }}
    return 0;
}
