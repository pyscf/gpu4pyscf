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


__global__
void type1_cart_ipipv(double *gctr,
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
    gctr += ioff*nao + joff + 9*ecp_id*nao*nao;

    constexpr int nfi2_max = (AO_LMAX+3)*(AO_LMAX+4)/2;
    constexpr int nfj_max = (AO_LMAX+1)*(AO_LMAX+2)/2;
    DECLARE_SHARED(double, buf1, [nfi2_max*nfj_max]);
    type1_cart_kernel<2,0>(
        buf1, LI+2, LJ,
        ish, jsh, ksh,
        ecpbas, ecploc,
        atm, bas, env);
    __syncthreads();

    constexpr int nfi1_max = (AO_LMAX+2)*(AO_LMAX+3)/2;
    DECLARE_SHARED(double, buf, [3*nfi1_max*nfj_max]);
    for (int i = threadIdx_x; i < 3*nfi1_max*nfj_max; i+=blockDim_x){
        buf[i] = 0.0;
    }
    __syncthreads();
    _li_down(buf, buf1, LI+1, LJ);
    __syncthreads();

    type1_cart_kernel<1,0>(
        buf1, LI, LJ,
        ish, jsh, ksh,
        ecpbas, ecploc,
        atm, bas, env);
    __syncthreads();
    _li_up(buf, buf1, LI+1, LJ);
    __syncthreads();
    _li_down_and_write(gctr, buf, LI, LJ, nao);
    __syncthreads();
    if (LI > 0){
        for (int i = threadIdx_x; i < 3*nfi1_max*nfj_max; i+=blockDim_x){
            buf[i] = 0.0;
        }
        __syncthreads();
        _li_down(buf, buf1, LI-1, LJ);
        if (LI > 1){
            type1_cart_kernel<0,0>(
                buf1, LI-2, LJ,
                ish, jsh, ksh,
                ecpbas, ecploc,
                atm, bas, env);
            __syncthreads();
            _li_up(buf, buf1, LI-1, LJ);
            __syncthreads();
        }
        _li_up_and_write(gctr, buf, LI, LJ, nao);
        __syncthreads();
    }
    return;
}

__global__
void type1_cart_ipvip(double *gctr,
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
    gctr += ioff*nao + joff + 9*ecp_id*nao*nao;

    constexpr int nfi1_max = (AO_LMAX+2)*(AO_LMAX+3)/2;
    constexpr int nfj1_max = (AO_LMAX+2)*(AO_LMAX+3)/2;
    DECLARE_SHARED(double, buf1, [nfi1_max*nfj1_max]);
    type1_cart_kernel<1,1>(
        buf1, LI+1, LJ+1,
        ish, jsh, ksh,
        ecpbas, ecploc,
        atm, bas, env);
    __syncthreads();

    constexpr int nfi_max = (AO_LMAX+1)*(AO_LMAX+2)/2;
    DECLARE_SHARED(double, buf, [3*nfi_max*nfj1_max]);
    for (int i = threadIdx_x; i < 3*nfi_max*nfj1_max; i+=blockDim_x){
        buf[i] = 0.0;
    }
    __syncthreads();
    _li_down(buf, buf1, LI, LJ+1);
    __syncthreads();
    if (LI > 0){
        type1_cart_kernel<0,1>(
            buf1, LI-1, LJ+1,
            ish, jsh, ksh,
            ecpbas, ecploc,
            atm, bas, env);
        __syncthreads();
        _li_up(buf, buf1, LI, LJ+1);
        __syncthreads();
    }
    _lj_down_and_write(gctr, buf, LI, LJ, nao);
    __syncthreads();

    if (LJ > 0){
        for (int i = threadIdx_x; i < 3*nfi_max*nfj1_max; i+=blockDim_x){
            buf[i] = 0.0;
        }
        __syncthreads();
        type1_cart_kernel<1,0>(
            buf1, LI+1, LJ-1,
            ish, jsh, ksh,
            ecpbas, ecploc,
            atm, bas, env);
        __syncthreads();
        _li_down(buf, buf1, LI, LJ-1);
        __syncthreads();
        if (LI > 0){
            type1_cart_kernel<0,0>(
                buf1, LI-1, LJ-1,
                ish, jsh, ksh,
                ecpbas, ecploc,
                atm, bas, env);
            __syncthreads();
            _li_up(buf, buf1, LI, LJ-1);
            __syncthreads();
        }
        _lj_up_and_write(gctr, buf, LI, LJ, nao);
    }
    return;
}

int ECP_type1_ipipv_cart(double *gctr,
            const int *ao_loc, const int nao,
            const int *tasks, const int ntasks,
            const int *ecpbas, const int *ecploc,
            const int *atm, const int *bas, const double *env,
            const int li, const int lj, const int lc, cudaStream_t stream)
{
    // one task per thread block
    auto threads = make_block(THREADS);
    auto blocks = make_grid(ntasks);
    const int lij1 = li+lj+3; //
    const int lij3 = lij1*lij1*lij1;

    int smem_size = 0;
    smem_size += lij3;      // rad_ang
    smem_size += lij1*lij1; // rad_all
    LAUNCH_KERNEL((type1_cart_ipipv), blocks, threads, smem_size*sizeof(double), stream,
        gctr, li, lj,
        ao_loc, nao,
        tasks, ntasks,
        ecpbas, ecploc,
        atm, bas, env);

    return 0;
}

int ECP_type1_ipvip_cart(double *gctr,
            const int *ao_loc, const int nao,
            const int *tasks, const int ntasks,
            const int *ecpbas, const int *ecploc,
            const int *atm, const int *bas, const double *env,
            const int li, const int lj, const int lc, cudaStream_t stream)
{
    // one task per thread block
    auto threads = make_block(THREADS);
    auto blocks = make_grid(ntasks);
    const int lij1 = li+lj+3; //
    const int lij3 = lij1*lij1*lij1;

    int smem_size = 0;
    smem_size += lij3;      // rad_ang
    smem_size += lij1*lij1; // rad_all
    LAUNCH_KERNEL((type1_cart_ipvip), blocks, threads, smem_size*sizeof(double), stream,
        gctr, li, lj,
        ao_loc, nao,
        tasks, ntasks,
        ecpbas, ecploc,
        atm, bas, env);
    return 0;
}
