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

#pragma once

__device__
static void type1_rad_part(double* __restrict__ rad_all, const int LIJ, double k, double aij, double ur)
{
    setup_context();
    const double kaij = k / (2*aij);
    double r = 0.0;
    if (threadIdx_x < NGAUSS){
        r = r128[threadIdx_x];
    }
    // _ine is exponentially scaled. Combine the compensating Gaussian
    // factors before exponentiation; the AO-pair prefactor is applied below.
    const double dr = r - kaij;
    double bval[AO_LIJMAX+1];
    const int LIJ1 = LIJ + 1;
    double rur = ur * exp(-aij*dr*dr);
    if (rur == 0) {
        for (int i = 0; i < LIJ1; i++){
            bval[i] = 0;
        }
    } else {
        _ine(bval, LIJ, k*r);
    }

    for (int i = threadIdx_x; i < LIJ1*LIJ1; i+=blockDim_x){
        rad_all[i] = 0.0;
    }
    __syncthreads();
    for (int lab = 0; lab <= LIJ; lab++){
        if (lab > 0){
            rur *= r;
        }
        for (int i = lab%2; i <= LIJ; i+=2){
            block_reduce(rur*bval[i], rad_all+lab*LIJ1+i);
        }
    }
}
/*
template <int l> __device__
double type1_ang_nuc_l(const int i, const int j, const int k, double *unitr){
    double rxPow[l+1], ryPow[l+1], rzPow[l+1];
    rxPow[0] = ryPow[0] = rzPow[0] = 1.0;
    for (int li = 1; li <= l; li++) {
        rxPow[li] = rxPow[li - 1] * unitr[0];
        ryPow[li] = ryPow[li - 1] * unitr[1];
        rzPow[li] = rzPow[li - 1] * unitr[2];
    }

    double g[(l+1)*(l+2)/2];
    int index = 0;
    for (int li = l; li >= 0; li--) {
        for (int lj = l - li; lj >= 0; lj--) {
            int lk = l - li - lj;
            g[index++] = rxPow[li] * ryPow[lj] * rzPow[lk];
        }
    }

    double c[2*l+1];
    cart2sph<l>(c, g);
    double nuc[(l+1)*(l+2)/2];
    sph2cart<l>(nuc, c);

    double tmp = 0.0;
    for (int n = 0; n < (l+1)*(l+2)/2; n++){
        const int ps = _cart_pow_y[n];
        const int pt = _cart_pow_z[n];
        const int pr = l - ps - pt;
        if ((i+pr)%2 || (j+ps)%2 || (k+pt)%2){
            continue;
        }
        tmp += nuc[n] * int_unit_xyz(i+pr, j+ps, k+pt);
    }
    return tmp;
}
*/

__device__
static void type1_rad_ang(double *rad_ang, const int LIJ, double *r, double *rad_all, const double fac)
{
    setup_context();
    double unitr[3];
    if (r[0]*r[0] + r[1]*r[1] + r[2]*r[2] < 1e-16){
        unitr[0] = 0;
        unitr[1] = 0;
        unitr[2] = 0;
    } else {
        double norm_r = -rnorm3d(r[0], r[1], r[2]);
        unitr[0] = r[0] * norm_r;
        unitr[1] = r[1] * norm_r;
        unitr[2] = r[2] * norm_r;
    }

    // loop over i+j+k<=LIJ
    // TODO: find a closed form?
    for (int n = threadIdx_x; n < (LIJ+1)*(LIJ+1)*(LIJ+1); n+=blockDim_x){
        const int i = n/(LIJ+1)/(LIJ+1);
        const int j = n/(LIJ+1)%(LIJ+1);
        const int k = n%(LIJ+1);
        if (i+j+k > LIJ || (i+j+k)%2 == 1){
            continue;
        }
        // need_even to ensure (i+j+k+lmb) is even
        double s = 0.0;
        double *prad = rad_all + (i+j+k)*(LIJ+1);
        if (LIJ >= 0) s += prad[0] * type1_ang_nuc_l<0>(i, j, k, unitr);
        if (LIJ >= 2) s += prad[2] * type1_ang_nuc_l<2>(i, j, k, unitr);
        if (LIJ >= 4) s += prad[4] * type1_ang_nuc_l<4>(i, j, k, unitr);
        if (LIJ >= 6) s += prad[6] * type1_ang_nuc_l<6>(i, j, k, unitr);
        if (LIJ >= 8) s += prad[8] * type1_ang_nuc_l<8>(i, j, k, unitr);
        if (LIJ >= 10)s += prad[10]* type1_ang_nuc_l<10>(i, j, k, unitr);
        rad_ang[i*(LIJ+1)*(LIJ+1) + j*(LIJ+1) + k] += fac*s;
        //atomicAdd(rad_ang + i*(LIJ+1)*(LIJ+1) + j*(LIJ+1) + k, fac*s);
    }

    for (int n = threadIdx_x; n < (LIJ+1)*(LIJ+1)*(LIJ+1); n+=blockDim_x){
        const int i = n/(LIJ+1)/(LIJ+1);
        const int j = n/(LIJ+1)%(LIJ+1);
        const int k = n%(LIJ+1);
        if (i+j+k > LIJ || (i+j+k)%2 == 0){
            continue;
        }
        // need_even to ensure (i+j+k+lmb) is even
        double s = 0.0;
        double *prad = rad_all + (i+j+k)*(LIJ+1);
        if (LIJ >= 1) s += prad[1] * type1_ang_nuc_l<1>(i, j, k, unitr);
        if (LIJ >= 3) s += prad[3] * type1_ang_nuc_l<3>(i, j, k, unitr);
        if (LIJ >= 5) s += prad[5] * type1_ang_nuc_l<5>(i, j, k, unitr);
        if (LIJ >= 7) s += prad[7] * type1_ang_nuc_l<7>(i, j, k, unitr);
        if (LIJ >= 9) s += prad[9] * type1_ang_nuc_l<9>(i, j, k, unitr);
        rad_ang[i*(LIJ+1)*(LIJ+1) + j*(LIJ+1) + k] += fac*s;
        //atomicAdd(rad_ang + i*(LIJ+1)*(LIJ+1) + j*(LIJ+1) + k, fac*s);
    }
}

template <int LIJ> __device__
void type1_rad_ang(double *rad_ang, double *r, double *rad_all, const double fac)
{
    setup_context();
    double unitr[3];
    if (r[0]*r[0] + r[1]*r[1] + r[2]*r[2] < 1e-16){
        unitr[0] = 0;
        unitr[1] = 0;
        unitr[2] = 0;
    } else {
        double norm_r = -rnorm3d(r[0], r[1], r[2]);
        unitr[0] = r[0] * norm_r;
        unitr[1] = r[1] * norm_r;
        unitr[2] = r[2] * norm_r;
    }

    // loop over i+j+k<=LIJ
    // TODO: find a closed form?
    for (int n = threadIdx_x; n < (LIJ+1)*(LIJ+1)*(LIJ+1); n+=blockDim_x){
        const int i = n/(LIJ+1)/(LIJ+1);
        const int j = n/(LIJ+1)%(LIJ+1);
        const int k = n%(LIJ+1);
        if (i+j+k > LIJ || (i+j+k)%2 == 1){
            continue;
        }
        // need_even to ensure (i+j+k+lmb) is even
        double s = 0.0;
        double *prad = rad_all + (i+j+k)*(LIJ+1);
        if constexpr (LIJ >= 0) s += prad[0] * type1_ang_nuc_l<0>(i, j, k, unitr);
        if constexpr (LIJ >= 2) s += prad[2] * type1_ang_nuc_l<2>(i, j, k, unitr);
        if constexpr (LIJ >= 4) s += prad[4] * type1_ang_nuc_l<4>(i, j, k, unitr);
        if constexpr (LIJ >= 6) s += prad[6] * type1_ang_nuc_l<6>(i, j, k, unitr);
        if constexpr (LIJ >= 8) s += prad[8] * type1_ang_nuc_l<8>(i, j, k, unitr);
        if constexpr (LIJ >= 10)s += prad[10]* type1_ang_nuc_l<10>(i, j, k, unitr);
        rad_ang[i*(LIJ+1)*(LIJ+1) + j*(LIJ+1) + k] += fac*s;
        //atomicAdd(rad_ang + i*(LIJ+1)*(LIJ+1) + j*(LIJ+1) + k, fac*s);
    }

    for (int n = threadIdx_x; n < (LIJ+1)*(LIJ+1)*(LIJ+1); n+=blockDim_x){
        const int i = n/(LIJ+1)/(LIJ+1);
        const int j = n/(LIJ+1)%(LIJ+1);
        const int k = n%(LIJ+1);
        if (i+j+k > LIJ || (i+j+k)%2 == 0){
            continue;
        }
        // need_even to ensure (i+j+k+lmb) is even
        double s = 0.0;
        double *prad = rad_all + (i+j+k)*(LIJ+1);
        if constexpr (LIJ >= 1) s += prad[1] * type1_ang_nuc_l<1>(i, j, k, unitr);
        if constexpr (LIJ >= 3) s += prad[3] * type1_ang_nuc_l<3>(i, j, k, unitr);
        if constexpr (LIJ >= 5) s += prad[5] * type1_ang_nuc_l<5>(i, j, k, unitr);
        if constexpr (LIJ >= 7) s += prad[7] * type1_ang_nuc_l<7>(i, j, k, unitr);
        if constexpr (LIJ >= 9) s += prad[9] * type1_ang_nuc_l<9>(i, j, k, unitr);
        rad_ang[i*(LIJ+1)*(LIJ+1) + j*(LIJ+1) + k] += fac*s;
        //atomicAdd(rad_ang + i*(LIJ+1)*(LIJ+1) + j*(LIJ+1) + k, fac*s);
    }
}
