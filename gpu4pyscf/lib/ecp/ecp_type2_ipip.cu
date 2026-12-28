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



__global__
void type2_cart_ipipv(double *gctr,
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
    gctr += ioff*nao + joff + 9*ecp_id*nao*nao;

    constexpr int nfi2_max = (AO_LMAX+3)*(AO_LMAX+4)/2;
    constexpr int nfj_max = (AO_LMAX+1)*(AO_LMAX+2)/2;
    DECLARE_SHARED(double, buf1, [nfi2_max*nfj_max]);
    type2_cart_kernel<2,0>(
        buf1, LI+2, LJ, LC,
        ish, jsh, ksh,
        ecpbas, ecploc,
        atm, bas, env);

    constexpr int nfi1_max = (AO_LMAX+2)*(AO_LMAX+3)/2;
    DYNAMIC_SHARED_PTR(double, smem);
    double *buf = smem;
    set_shared_memory(buf, 3*nfi1_max*nfj_max);
    _li_down(buf, buf1, LI+1, LJ);
    __syncthreads();
    _li_down_and_write(gctr, buf, LI, LJ, nao);
    __syncthreads();

    type2_cart_kernel<1,0>(
        buf1, LI, LJ, LC,
        ish, jsh, ksh,
        ecpbas, ecploc,
        atm, bas, env);
    set_shared_memory(buf, 3*nfi1_max*nfj_max);
    _li_up(buf, buf1, LI+1, LJ);
    __syncthreads();
    _li_down_and_write(gctr, buf, LI, LJ, nao);
    __syncthreads();

    if (LI > 0){
        set_shared_memory(buf, 3*nfi1_max*nfj_max);
        _li_down(buf, buf1, LI-1, LJ);
        __syncthreads();
        _li_up_and_write(gctr, buf, LI, LJ, nao);
        __syncthreads();
        if (LI > 1){
            type2_cart_kernel<0,0>(
                buf1, LI-2, LJ, LC,
                ish, jsh, ksh,
                ecpbas, ecploc,
                atm, bas, env);
            set_shared_memory(buf, 3*nfi1_max*nfj_max);
            _li_up(buf, buf1, LI-1, LJ);
            __syncthreads();
            _li_up_and_write(gctr, buf, LI, LJ, nao);
        }
    }
    return;
}

__global__
void type2_cart_ipvip(double *gctr,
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
    gctr += ioff*nao + joff + 9*ecp_id*nao*nao;

    constexpr int nfi1_max = (AO_LMAX+2)*(AO_LMAX+3)/2;
    constexpr int nfj1_max = (AO_LMAX+2)*(AO_LMAX+3)/2;
    DECLARE_SHARED(double, buf1, [nfi1_max*nfj1_max]);
    type2_cart_kernel<1,1>(
        buf1, LI+1, LJ+1, LC,
        ish, jsh, ksh,
        ecpbas, ecploc,
        atm, bas, env);

    constexpr int nfi_max = (AO_LMAX+1)*(AO_LMAX+2)/2;
    DYNAMIC_SHARED_PTR(double, smem);
    double *buf = smem;
    set_shared_memory(buf, 3*nfi_max*nfj1_max);
    _li_down(buf, buf1, LI, LJ+1);
    __syncthreads();
    _lj_down_and_write(gctr, buf, LI, LJ, nao);
    __syncthreads();
    if (LI > 0){
        type2_cart_kernel<0,1>(
            buf1, LI-1, LJ+1, LC,
            ish, jsh, ksh,
            ecpbas, ecploc,
            atm, bas, env);
        set_shared_memory(buf, 3*nfi_max*nfj1_max);
        _li_up(buf, buf1, LI, LJ+1);
        __syncthreads();
        _lj_down_and_write(gctr, buf, LI, LJ, nao);
        __syncthreads();
    }

    if (LJ > 0){
        type2_cart_kernel<1,0>(
            buf1, LI+1, LJ-1, LC,
            ish, jsh, ksh,
            ecpbas, ecploc,
            atm, bas, env);
        set_shared_memory(buf, 3*nfi_max*nfj1_max);
        _li_down(buf, buf1, LI, LJ-1);
        __syncthreads();
        _lj_up_and_write(gctr, buf, LI, LJ, nao);
        __syncthreads();
        if (LI > 0){
            type2_cart_kernel<0,0>(
                buf1, LI-1, LJ-1, LC,
                ish, jsh, ksh,
                ecpbas, ecploc,
                atm, bas, env);
            set_shared_memory(buf, 3*nfi_max*nfj1_max);
            _li_up(buf, buf1, LI, LJ-1);
            __syncthreads();
            _lj_up_and_write(gctr, buf, LI, LJ, nao);
            __syncthreads();
        }
    }
    return;
}

int ECP_type2_ipipv_cart(double *gctr,
            const int *ao_loc, const int nao,
            const int *tasks, const int ntasks,
            const int *ecpbas, const int *ecploc,
            const int *atm, const int *bas, const double *env,
            const int li, const int lj, const int lc, cudaStream_t stream)
{
    // one task per thread block
    auto threads = make_block(THREADS);
    auto blocks = make_grid(ntasks);
    const int li1 = li+3;
    const int lj1 = lj+1;
    const int lij1 = li1+lj;
    const int nfi =  li1*(li1+1)/2;
    const int nfj = lj1*(lj1+1)/2;
    const int lic1 = li1+lc;
    const int ljc1 = lj1+lc;
    const int lcc1 = 2*lc+1;
    const int blki = (lic1+1)/2 * lcc1;
    const int blkj = (ljc1+1)/2 * lcc1;

    int smem_size0 = lij1 * lic1 * ljc1; // rad_all
    int smem_size1 = li1*(li1+1)*(li1+2)/6 * blki; // omegai
    int smem_size2 = lj1*(lj1+1)*(lj1+2)/6 * blkj; // omegaj
    int smem_size3 = li1*lic1*nfi; // angi
    int smem_size4 = lj1*ljc1*nfj; // angj

    //int NF2_MAX = (AO_LMAX+3)*(AO_LMAX+4)/2;
    int NF1_MAX = (AO_LMAX+2)*(AO_LMAX+3)/2;
    int NF0_MAX = (AO_LMAX+1)*(AO_LMAX+2)/2;
    //int static_smem_size = NF2_MAX*NF0_MAX;
    int dynamic_smem_size = smem_size0 + smem_size1 + smem_size2 + smem_size3 + smem_size4;
    dynamic_smem_size = max(dynamic_smem_size, 3*NF1_MAX*NF0_MAX);
    //int total_smem_size = static_smem_size + dynamic_smem_size;

    cudaError_t err = cudaFuncSetAttribute(type2_cart_ipipv,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     dynamic_smem_size*sizeof(double));
    if (err != cudaSuccess) {
        // More shared memory than a block can have on this device
        (void)cudaGetLastError();
        return ECP_type2_ipipv_cart_lowmem(gctr, ao_loc, nao, tasks, ntasks,
            ecpbas, ecploc, atm, bas, env, li, lj, lc, stream);
    }

    LAUNCH_KERNEL((type2_cart_ipipv), blocks, threads, dynamic_smem_size*sizeof(double), stream,
        gctr, li, lj, lc,
        ao_loc, nao,
        tasks, ntasks,
        ecpbas, ecploc,
        atm, bas, env);

    return 0;
}

int ECP_type2_ipvip_cart(double *gctr,
            const int *ao_loc, const int nao,
            const int *tasks, const int ntasks,
            const int *ecpbas, const int *ecploc,
            const int *atm, const int *bas, const double *env,
            const int li, const int lj, const int lc, cudaStream_t stream)
{
    // one task per thread block
    auto threads = make_block(THREADS);
    auto blocks = make_grid(ntasks);
    const int li1 = li+2;
    const int lj1 = lj+2;
    const int lij1 = li1+lj1-1;
    const int nfi = li1*(li1+1)/2;
    const int nfj = lj1*(lj1+1)/2;
    const int lic1 = li1+lc;
    const int ljc1 = lj1+lc;
    const int lcc1 = 2*lc+1;
    const int blki = (lic1+1)/2 * lcc1;
    const int blkj = (ljc1+1)/2 * lcc1;

    int smem_size0 = lij1 * lic1 * ljc1; // rad_all
    int smem_size1 = li1*(li1+1)*(li1+2)/6 * blki; // omegai
    int smem_size2 = lj1*(lj1+1)*(lj1+2)/6 * blkj; // omegaj
    int smem_size3 = li1*lic1*nfi; // angi
    int smem_size4 = lj1*ljc1*nfj; // angj

    int NF1_MAX = (AO_LMAX+2)*(AO_LMAX+3)/2;
    int NF0_MAX = (AO_LMAX+1)*(AO_LMAX+2)/2;
    //int static_smem_size = NF1_MAX*NF1_MAX;
    int dynamic_smem_size = smem_size0 + smem_size1 + smem_size2 + smem_size3 + smem_size4;
    dynamic_smem_size = max(dynamic_smem_size, 3*NF0_MAX*NF1_MAX);

    //int total_smem_size = static_smem_size + dynamic_smem_size;
    cudaError_t err = cudaFuncSetAttribute(
        type2_cart_ipvip,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        dynamic_smem_size*sizeof(double));
    if (err != cudaSuccess) {
        // More shared memory than a block can have on this device
        (void)cudaGetLastError();
        return ECP_type2_ipvip_cart_lowmem(gctr, ao_loc, nao, tasks, ntasks,
            ecpbas, ecploc, atm, bas, env, li, lj, lc, stream);
    }

    LAUNCH_KERNEL((type2_cart_ipvip), blocks, threads, dynamic_smem_size*sizeof(double), stream,
        gctr, li, lj, lc,
        ao_loc, nao,
        tasks, ntasks,
        ecpbas, ecploc,
        atm, bas, env);
    return 0;
}
