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

template <int order> __device__
void type2_facs_rad(double* facs, const int LIC, const int np, const double rca,
                    const double *ci, const double *ai){
    setup_context();
    double root = 0.0;
    if (threadIdx_x < NGAUSS){
        root = r128[threadIdx_x];
    }
    const double r = root - rca;
    const double r2 = r*r;
    for (int j = 0; j <= LIC; j++){
        facs[j] = 0.0;
    }

    for (int ip = 0; ip < np; ip++){
        const double ka = 2.0 * ai[ip] * rca;
        const double ar2 = ai[ip] * r2;

        double buf[AO_LMAX+ECP_LMAX+order+1];
        if (ar2 > EXPCUTOFF + 6.0){
            for (int j = 0; j <= LIC; j++){
                buf[j] = 0.0;
            }
        } else {
            const double t1 = exp(-ar2);
            _ine(buf, LIC, ka*root);
            for (int j = 0; j <= LIC; j++){
                buf[j] *= t1;
            }
        }
        const double c = pow(-2.0*ai[ip], order) * ci[ip];
        for (int j = 0; j <= LIC; j++){
            facs[j] += c * buf[j];
        }
    }
}

__device__
static void type2_facs_omega(double* __restrict__ omega, const int LI, const int LC, double *r){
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

    // LC + (i+j+k) + (LI + LC) needs to be even
    // When i+j+k + LC is even
    for (int n = threadIdx_x; n < (LI+1)*(LI+1)*(LI+1); n+=blockDim_x){
        const int i = n/(LI+1)/(LI+1);
        const int j = n/(LI+1)%(LI+1);
        const int k = n%(LI+1);
        if (i+j+k > LI || (i+j+k+LC)%2 == 1){
            continue;
        }

        const int LI_i = LI-i;
        const int ioff = (LI_i)*(LI_i+1)*(LI_i+2)/6;
        const int joff = (LI_i-j)*(LI_i-j+1)/2;
        const int blk = (LI+LC+2)/2 * (LC*2+1);
        double *pomega = omega + (ioff+joff+k)*blk;

        //for (int lmb = need_even; lmb <= LI+LC; lmb+=2){
        if (LI+LC >= 0)  {type2_ang_nuc_l<0>(pomega, LC, i, j, k, unitr);  pomega+=(2*LC+1);}
        if (LI+LC >= 2)  {type2_ang_nuc_l<2>(pomega, LC, i, j, k, unitr);  pomega+=(2*LC+1);}
        if (LI+LC >= 4)  {type2_ang_nuc_l<4>(pomega, LC, i, j, k, unitr);  pomega+=(2*LC+1);}
        if (LI+LC >= 6)  {type2_ang_nuc_l<6>(pomega, LC, i, j, k, unitr);  pomega+=(2*LC+1);}
        if (LI+LC >= 8)  {type2_ang_nuc_l<8>(pomega, LC, i, j, k, unitr);  pomega+=(2*LC+1);}
        if (LI+LC >= 10) {type2_ang_nuc_l<10>(pomega, LC, i, j, k, unitr); pomega+=(2*LC+1);}
    }

    // When i+j+k + LC is odd
    for (int n = threadIdx_x; n < (LI+1)*(LI+1)*(LI+1); n+=blockDim_x){
        const int i = n/(LI+1)/(LI+1);
        const int j = n/(LI+1)%(LI+1);
        const int k = n%(LI+1);
        if (i+j+k > LI || (i+j+k+LC)%2 == 0){
            continue;
        }
        const int LI_i = LI-i;
        const int ioff = (LI_i)*(LI_i+1)*(LI_i+2)/6;
        const int joff = (LI_i-j)*(LI_i-j+1)/2;
        const int blk = (LI+LC+2)/2 * (LC*2+1);
        double *pomega = omega + (ioff+joff+k)*blk;

        //for (int lmb = need_even; lmb <= LI+LC; lmb+=2){
        if (LI+LC >= 1)  {type2_ang_nuc_l<1>(pomega, LC, i, j, k, unitr);  pomega+=(2*LC+1);}
        if (LI+LC >= 3)  {type2_ang_nuc_l<3>(pomega, LC, i, j, k, unitr);  pomega+=(2*LC+1);}
        if (LI+LC >= 5)  {type2_ang_nuc_l<5>(pomega, LC, i, j, k, unitr);  pomega+=(2*LC+1);}
        if (LI+LC >= 7)  {type2_ang_nuc_l<7>(pomega, LC, i, j, k, unitr);  pomega+=(2*LC+1);}
        if (LI+LC >= 9)  {type2_ang_nuc_l<9>(pomega, LC, i, j, k, unitr);  pomega+=(2*LC+1);}
    }
    __syncthreads();
}

template <int LI, int LC> __device__
void type2_facs_omega(double* __restrict__ omega, double *r){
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

    // LC + (i+j+k) + (LI + LC) needs to be even
    // When i+j+k + LC is even
    for (int n = threadIdx_x; n < (LI+1)*(LI+1)*(LI+1); n+=blockDim_x){
        const int i = n/(LI+1)/(LI+1);
        const int j = n/(LI+1)%(LI+1);
        const int k = n%(LI+1);
        if (i+j+k > LI || (i+j+k+LC)%2 == 1){
            continue;
        }

        const int LI_i = LI-i;
        const int ioff = (LI_i)*(LI_i+1)*(LI_i+2)/6;
        const int joff = (LI_i-j)*(LI_i-j+1)/2;
        constexpr int blk = (LI+LC+2)/2 * (LC*2+1);
        double *pomega = omega + (ioff+joff+k)*blk;

        //for (int lmb = need_even; lmb <= LI+LC; lmb+=2){
        if constexpr (LI+LC >= 0)  {type2_ang_nuc_l<0>(pomega, LC, i, j, k, unitr);  pomega+=(2*LC+1);}
        if constexpr (LI+LC >= 2)  {type2_ang_nuc_l<2>(pomega, LC, i, j, k, unitr);  pomega+=(2*LC+1);}
        if constexpr (LI+LC >= 4)  {type2_ang_nuc_l<4>(pomega, LC, i, j, k, unitr);  pomega+=(2*LC+1);}
        if constexpr (LI+LC >= 6)  {type2_ang_nuc_l<6>(pomega, LC, i, j, k, unitr);  pomega+=(2*LC+1);}
        if constexpr (LI+LC >= 8)  {type2_ang_nuc_l<8>(pomega, LC, i, j, k, unitr);  pomega+=(2*LC+1);}
        if constexpr (LI+LC >= 10) {type2_ang_nuc_l<10>(pomega, LC, i, j, k, unitr); pomega+=(2*LC+1);}
    }

    // When i+j+k + LC is odd
    for (int n = threadIdx_x; n < (LI+1)*(LI+1)*(LI+1); n+=blockDim_x){
        const int i = n/(LI+1)/(LI+1);
        const int j = n/(LI+1)%(LI+1);
        const int k = n%(LI+1);
        if (i+j+k > LI || (i+j+k+LC)%2 == 0){
            continue;
        }
        const int LI_i = LI-i;
        const int ioff = (LI_i)*(LI_i+1)*(LI_i+2)/6;
        const int joff = (LI_i-j)*(LI_i-j+1)/2;
        constexpr int blk = (LI+LC+2)/2 * (LC*2+1);
        double *pomega = omega + (ioff+joff+k)*blk;

        //for (int lmb = need_even; lmb <= LI+LC; lmb+=2){
        if constexpr (LI+LC >= 1)  {type2_ang_nuc_l<1>(pomega, LC, i, j, k, unitr);  pomega+=(2*LC+1);}
        if constexpr (LI+LC >= 3)  {type2_ang_nuc_l<3>(pomega, LC, i, j, k, unitr);  pomega+=(2*LC+1);}
        if constexpr (LI+LC >= 5)  {type2_ang_nuc_l<5>(pomega, LC, i, j, k, unitr);  pomega+=(2*LC+1);}
        if constexpr (LI+LC >= 7)  {type2_ang_nuc_l<7>(pomega, LC, i, j, k, unitr);  pomega+=(2*LC+1);}
        if constexpr (LI+LC >= 9)  {type2_ang_nuc_l<9>(pomega, LC, i, j, k, unitr);  pomega+=(2*LC+1);}
    }
}


__device__
static void type2_ang(double * __restrict__ facs, const int LI, const int LC, double *rca, double *omega){
    setup_context();
    const int LI1 = LI+1;
    const int nfi = LI1*(LI1+1)/2;
    const int LCC1 = (2*LC+1);
    const int LIC1 = LI+LC+1;
    const int BLK = (LIC1+1)/2 * LCC1;

    constexpr int NF_MAX_IP = (AO_LMAX_IP+1)*(AO_LMAX_IP+2)/2;
    double fi[NF_MAX_IP*3];
    cache_fac(fi, LI, rca);

    // i,j,k,ijkmn->(i+j+k)pmn
    for (int pmn = threadIdx_x; pmn < nfi*LIC1; pmn+=blockDim_x){
        const int m = pmn/nfi;
        const int p = pmn%nfi;

        const int iy = _cart_pow_y[p];
        const int iz = _cart_pow_z[p];
        const int ix = LI - iy - iz;

        const int ix_off = (ix+1)*ix/2;
        const int iy_off = (iy+1)*iy/2 + nfi;
        const int iz_off = (iz+1)*iz/2 + nfi*2;

        double ang_pmn[AO_LMAX_IP+1];
        for (int i = 0; i < AO_LMAX_IP+1; i++){
            ang_pmn[i] = 0.0;
        }

        for (int i = 0; i <= ix; i++){
        for (int j = 0; j <= iy; j++){
        for (int k = 0; k <= iz; k++){
            const int ijk = i+j+k;
            const double fac = fi[i+ix_off] * fi[j+iy_off] * fi[k+iz_off];
            const int LI_i = LI-i;
            const int ioff = (LI_i)*(LI_i+1)*(LI_i+2)/6;
            const int joff = (LI_i-j)*(LI_i-j+1)/2;
            double *pomega = omega + (ioff+joff+k)*BLK;
            if ((LC+ijk)%2 == m%2){
                ang_pmn[ijk] += fac * pomega[m/2*LCC1];
            }
        }}}

        for (int i = 0; i <= LI; i++){
            facs[i*nfi*LIC1 + p*LIC1 + m] = ang_pmn[i];
        }
    }
}

template <int LI, int LC> __device__
void type2_ang(double * __restrict__ facs, double *rca, double *omega){
    setup_context();
    constexpr int LI1 = LI+1;
    constexpr int nfi = LI1*(LI1+1)/2;
    constexpr int LCC1 = (2*LC+1);
    constexpr int LIC1 = LI+LC+1;
    constexpr int BLK = (LIC1+1)/2 * LCC1;

    constexpr int NF = (LI+1)*(LI+2)/2;
    double fi[NF*3];
    cache_fac<LI>(fi, rca);

    // i,j,k,ijkmn->(i+j+k)pmn
    for (int pmn = threadIdx_x; pmn < nfi*LIC1; pmn+=blockDim_x){
        const int m = pmn/nfi;
        const int p = pmn%nfi;

        const int iy = _cart_pow_y[p];
        const int iz = _cart_pow_z[p];
        const int ix = LI - iy - iz;

        const int ix_off = (ix+1)*ix/2;
        const int iy_off = (iy+1)*iy/2 + nfi;
        const int iz_off = (iz+1)*iz/2 + nfi*2;

        double ang_pmn[LI+1];
        for (int i = 0; i < LI+1; i++){
            ang_pmn[i] = 0.0;
        }

        for (int i = 0; i <= ix; i++){
        for (int j = 0; j <= iy; j++){
        for (int k = 0; k <= iz; k++){
            const int ijk = i+j+k;
            const double fac = fi[i+ix_off] * fi[j+iy_off] * fi[k+iz_off];
            const int LI_i = LI-i;
            const int ioff = (LI_i)*(LI_i+1)*(LI_i+2)/6;
            const int joff = (LI_i-j)*(LI_i-j+1)/2;
            double *pomega = omega + (ioff+joff+k)*BLK;
            if ((LC+ijk)%2 == m%2){
                ang_pmn[ijk] += fac * pomega[m/2*LCC1];
            }
        }}}

        for (int i = 0; i <= LI; i++){
            facs[i*nfi*LIC1 + p*LIC1 + m] = ang_pmn[i];
        }
    }
}
