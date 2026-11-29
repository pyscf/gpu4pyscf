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
#include "ecp_launchers.h"

extern "C" {
int ECP_cart(double *gctr,
            const int *ao_loc, const int nao,
            const int *tasks, const int ntasks,
            const int *ecpbas, const int *ecploc,
            const int *atm, const int *bas, const double *env,
            const int li, const int lj, const int lc, cudaStream_t stream){
    int ret = (lc >= 0) ?
        ECP_type2_cart(gctr, ao_loc, nao, tasks, ntasks, ecpbas, ecploc, atm, bas, env, li, lj, lc, stream) :
        ECP_type1_cart(gctr, ao_loc, nao, tasks, ntasks, ecpbas, ecploc, atm, bas, env, li, lj, lc, stream);
    if (ret != 0) {
        return ret;
    }
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA Error in %s (li,lj,lc = %d,%d,%d): %s\n", __func__, li,lj,lc, cudaGetErrorString(err));
        return 1;
    }
    return 0;
    }

int ECP_ip_cart(double *gctr,
            const int *ao_loc, const int nao,
            const int *tasks, const int ntasks,
            const int *ecpbas, const int *ecploc,
            const int *atm, const int *bas, const double *env,
            const int li, const int lj, const int lc, cudaStream_t stream){
    int ret = (lc < 0) ?
        ECP_type1_ip_cart(gctr, ao_loc, nao, tasks, ntasks, ecpbas, ecploc, atm, bas, env, li, lj, lc, stream) :
        ECP_type2_ip_cart(gctr, ao_loc, nao, tasks, ntasks, ecpbas, ecploc, atm, bas, env, li, lj, lc, stream);
    if (ret != 0) {
        return ret;
    }
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA Error in %s (li,lj,lc = %d,%d,%d): %s\n", __func__, li,lj,lc, cudaGetErrorString(err));
        return 1;
    }
    return 0;
    }

int ECP_ipipv_cart(double *gctr,
            const int *ao_loc, const int nao,
            const int *tasks, const int ntasks,
            const int *ecpbas, const int *ecploc,
            const int *atm, const int *bas, const double *env,
            const int li, const int lj, const int lc, cudaStream_t stream){
    int ret = (lc < 0) ?
        ECP_type1_ipipv_cart(gctr, ao_loc, nao, tasks, ntasks, ecpbas, ecploc, atm, bas, env, li, lj, lc, stream) :
        ECP_type2_ipipv_cart(gctr, ao_loc, nao, tasks, ntasks, ecpbas, ecploc, atm, bas, env, li, lj, lc, stream);
    if (ret != 0) {
        return ret;
    }
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA Error in %s (li,lj,lc = %d,%d,%d): %s\n", __func__, li,lj,lc, cudaGetErrorString(err));
        return 1;
    }
    return 0;
    }

int ECP_ipvip_cart(double *gctr,
            const int *ao_loc, const int nao,
            const int *tasks, const int ntasks,
            const int *ecpbas, const int *ecploc,
            const int *atm, const int *bas, const double *env,
            const int li, const int lj, const int lc, cudaStream_t stream){
    int ret = (lc < 0) ?
        ECP_type1_ipvip_cart(gctr, ao_loc, nao, tasks, ntasks, ecpbas, ecploc, atm, bas, env, li, lj, lc, stream) :
        ECP_type2_ipvip_cart(gctr, ao_loc, nao, tasks, ntasks, ecpbas, ecploc, atm, bas, env, li, lj, lc, stream);
    if (ret != 0) {
        return ret;
    }
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA Error in %s (li,lj,lc = %d,%d,%d): %s\n", __func__, li,lj,lc, cudaGetErrorString(err));
        return 1;
    }
    return 0;
    }
}
