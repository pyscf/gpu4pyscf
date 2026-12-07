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
#include "gvhf-rys/vhf.cuh"
#include "gvhf-rys/rys_contract_k.cuh"
#include "warp_size.h"   // WARP_SIZE (per-arch) + gpu4pyscf_effective_warp_size()
#include "ft_ao.cuh"

#define THREADS         256
#define GOUT_WIDTH      30

__global__ static
void ft_ao_bdiv_kernel(double *out, RysIntEnvVars envs, int nGv, double *Gv,
                      const int *shl_offsets, int nbatches_shell, int *head)
{
    setup_context();
    DECLARE_SHARED(double, g, [(AUXL+1)*FT_AO_THREADS * 6]);
    DECLARE_SHARED(int, batch_id);
    constexpr int nGv_per_block = WARP_SIZE;
    constexpr int nsh_per_block = FT_AO_THREADS / nGv_per_block;
    int thread_id = threadIdx_x;
    int sh_id_in_block = thread_id / nGv_per_block;
    int Gv_id_in_block = thread_id % nGv_per_block;
    while (1) {
        __syncthreads();
        if (thread_id == 0) {
            batch_id = atomicAdd(head, 1);
        }
        __syncthreads();
        int Gv_block_id = batch_id / nbatches_shell;
        int shell_batch_id = batch_id % nbatches_shell;
        if (Gv_block_id * nGv_per_block >= nGv) {
            return;
        }
        int sh0 = shl_offsets[shell_batch_id];
        int sh1 = shl_offsets[shell_batch_id+1];
        for (int sh = sh0; sh < sh1; sh += nsh_per_block) {
            bool active_shell = sh + sh_id_in_block < sh1;
            // All lanes must reach the primitive-loop barriers. A spare lane
            // uses a valid shell from the same (l, nprim) group without writing.
            int sh_id = active_shell ? sh + sh_id_in_block : sh0;
            int *atm = envs.atm;
            int *bas = envs.bas;
            double *env = envs.env;
            int li = bas[sh_id*BAS_SLOTS+ANG_OF];
            int nfi = c_nf[li];
            int iprim = bas[sh_id*BAS_SLOTS+NPRIM_OF];
            int Gv_id = Gv_block_id * nGv_per_block + Gv_id_in_block;
            double kx = 0;
            double ky = 0;
            double kz = 0;
            if (Gv_id < nGv) {
                kx = Gv[Gv_id];
                ky = Gv[Gv_id + nGv];
                kz = Gv[Gv_id + nGv * 2];
            }
            double kk = kx * kx + ky * ky + kz * kz;

            int gx_len = (AUXL+1) * FT_AO_THREADS;
            double *gxR = g + (AUXL+1) * nGv_per_block * sh_id_in_block + Gv_id_in_block;
            double *gxI = gxR + gx_len;
            double *gyR = gxR + gx_len*2;
            double *gyI = gxR + gx_len*3;
            double *gzR = gxR + gx_len*4;
            double *gzI = gxR + gx_len*5;
            const int *idx = _c_cartesian_lexical_xyz + lex_xyz_offset(li);

            double goutR[AUXNF];
            double goutI[AUXNF];
        #pragma unroll
            for (int n = 0; n < AUXNF; ++n) {
                goutR[n] = 0.;
                goutI[n] = 0.;
            }
            double s0xR, s1xR, s2xR;
            double s0xI, s1xI, s2xI;
            double s0yR, s1yR, s2yR;
            double s0yI, s1yI, s2yI;
            double s0zR, s1zR, s2zR;
            double s0zI, s1zI, s2zI;

            int ia = bas[sh_id*BAS_SLOTS+ATOM_OF];
            double *expi = env + bas[sh_id*BAS_SLOTS+PTR_EXP];
            double *ci = env + bas[sh_id*BAS_SLOTS+PTR_COEFF];
            double *ri = env + atm[ia*ATM_SLOTS+PTR_COORD];
            for (int ip = 0; ip < iprim; ++ip) {
                __syncthreads();
                double ai = expi[ip];
                double xi = ri[0];
                double yi = ri[1];
                double zi = ri[2];
                double kR = kx * xi + ky * yi + kz * zi;
                sincos(-kR, gzI, gzR);
                double Kab = exp(-.25/ai*kk);
                gxR[0] = OVERLAP_FAC * ci[ip] / (ai * sqrt(ai));
                gxI[0] = 0.;
                gyR[0] = 1.;
                gyI[0] = 0.;
                gzR[0] *= Kab;
                gzI[0] *= Kab;

                if (li > 0) {
                    double a2 = .5 / ai;
                    double xpaI = -a2 * kx;
                    double ypaI = -a2 * ky;
                    double zpaI = -a2 * kz;
                    s0xR = gxR[0];
                    s0xI = gxI[0];
                    s0yR = gyR[0];
                    s0yI = gyI[0];
                    s0zR = gzR[0];
                    s0zI = gzI[0];
                    s1xR = -xpaI * s0xI;
                    s1xI =  xpaI * s0xR;
                    s1yR = -ypaI * s0yI;
                    s1yI =  ypaI * s0yR;
                    s1zR = -zpaI * s0zI;
                    s1zI =  zpaI * s0zR;
                    gxR[nGv_per_block] = s1xR;
                    gxI[nGv_per_block] = s1xI;
                    gyR[nGv_per_block] = s1yR;
                    gyI[nGv_per_block] = s1yI;
                    gzR[nGv_per_block] = s1zR;
                    gzI[nGv_per_block] = s1zI;
                    for (int i = 2; i <= AUXL; i++) {
                        if (i > li) break;
                        double ia2 = (i-1) * a2;
                        s2xR = ia2 * s0xR - xpaI * s1xI;
                        s2xI = ia2 * s0xI + xpaI * s1xR;
                        s2yR = ia2 * s0yR - ypaI * s1yI;
                        s2yI = ia2 * s0yI + ypaI * s1yR;
                        s2zR = ia2 * s0zR - zpaI * s1zI;
                        s2zI = ia2 * s0zI + zpaI * s1zR;
                        gxR[i*nGv_per_block] = s2xR;
                        gxI[i*nGv_per_block] = s2xI;
                        gyR[i*nGv_per_block] = s2yR;
                        gyI[i*nGv_per_block] = s2yI;
                        gzR[i*nGv_per_block] = s2zR;
                        gzI[i*nGv_per_block] = s2zI;
                        s0xR = s1xR;
                        s0xI = s1xI;
                        s0yR = s1yR;
                        s0yI = s1yI;
                        s0zR = s1zR;
                        s0zI = s1zI;
                        s1xR = s2xR;
                        s1xI = s2xI;
                        s1yR = s2yR;
                        s1yI = s2yI;
                        s1zR = s2zR;
                        s1zI = s2zI;
                    }
                }
                __syncthreads();
        #pragma unroll
                for (int n = 0; n < AUXNF; ++n) {
                    if (n >= nfi) break;
                    int addrx = idx[n*3+0] * nGv_per_block;
                    int addry = idx[n*3+1] * nGv_per_block;
                    int addrz = idx[n*3+2] * nGv_per_block;
                    double xR = gxR[addrx];
                    double xI = gxI[addrx];
                    double yR = gyR[addry];
                    double yI = gyI[addry];
                    double zR = gzR[addrz];
                    double zI = gzI[addrz];
                    double xyR = xR * yR - xI * yI;
                    double xyI = xR * yI + xI * yR;
                    goutR[n] += xyR * zR - xyI * zI;
                    goutI[n] += xyR * zI + xyI * zR;
                }
            }

            if (active_shell && Gv_id < nGv) {
                size_t stride = (size_t)nGv * OF_COMPLEX;
                double *aft_tensor = out + ((size_t)envs.ao_loc[sh_id] * nGv + Gv_id) * OF_COMPLEX;
        #pragma unroll
                for (int n = 0; n < AUXNF; ++n) {
                    if (n >= nfi) break;
                    aft_tensor[n*stride  ] = goutR[n];
                    aft_tensor[n*stride+1] = goutI[n];
                }
            }
        }
    }
}


__global__ static
void ft_aopair_kernel(double *out, PBCIntEnvVars envs, int *shl_pair_offsets,
                      uint32_t *bas_ij_idx, int *img_idx, uint32_t *img_offsets,
                      int *gout_stride_lookup, int *ao_pair_loc, int ao_pair_offset,
                      double *Gv, int nGv, int *ao_loc, int compressing,
                      int *head, int nbatches_shl_pair)
{
    setup_context();
    DECLARE_SHARED(int, Gv_block_id);
    DECLARE_SHARED(int, sp_block_id);
    DECLARE_SHARED(int, shl_pair0);
    DECLARE_SHARED(int, shl_pair1);
    DECLARE_SHARED(int, li);
    DECLARE_SHARED(int, lj);
    DECLARE_SHARED(int, iprim);
    DECLARE_SHARED(int, jprim);
    DECLARE_SHARED(int, nao);
    DECLARE_SHARED(int, gout_stride);
    DECLARE_SHARED(int, nsp_per_block);
    DECLARE_SHARED(int, img_max);
    DECLARE_SHARED(int, img_counts, [WARPS]);
    DYNAMIC_SHARED_PTR(double, shared_memory);

    // WARPS groups of nGv_per_block threads, independent of the hardware
    // wavefront width; ft_ao_scheme in ft_ao.py assumes the same layout.
    constexpr int nGv_per_block = THREADS / WARPS;
    int thread_id = threadIdx_x;
    int Gv_id_in_block = thread_id % nGv_per_block;
    int warp_id = thread_id / nGv_per_block;
while (1) {
    __syncthreads();
    if (thread_id == 0) {
        int batch_id = atomicAdd(head, 1);
        Gv_block_id = batch_id / nbatches_shl_pair;
        sp_block_id = batch_id - Gv_block_id * nbatches_shl_pair;
    }
    __syncthreads();
    if (Gv_block_id * nGv_per_block >= nGv) {
        return;
    }

    int ncells = envs.bvk_ncells;
    int bvk_nbas = envs.nbas * ncells;
    int *bas = envs.bas;
    double *env = envs.env;
    double *img_coords = envs.img_coords;
    if (thread_id == 0) {
        shl_pair0 = shl_pair_offsets[sp_block_id];
        shl_pair1 = shl_pair_offsets[sp_block_id+1];
        uint32_t bas_ij0 = bas_ij_idx[shl_pair0];
        int ish0 = bas_ij0 / bvk_nbas;
        int jsh0 = bas_ij0 - bvk_nbas * ish0;
        li = bas[ish0*BAS_SLOTS+ANG_OF];
        lj = bas[jsh0*BAS_SLOTS+ANG_OF];
        iprim = bas[ish0*BAS_SLOTS+NPRIM_OF];
        jprim = bas[jsh0*BAS_SLOTS+NPRIM_OF];
        // Note: must use this ao_loc than envs.ao_loc because envs.ao_loc
        // cannot handle spherical integrals
        nao = ao_loc[envs.nbas];
        gout_stride = gout_stride_lookup[li*LMAX1+lj];
        nsp_per_block = WARPS / gout_stride;
    }
    __syncthreads();
    int nGsp_per_block = nGv_per_block * nsp_per_block;
    int gout_id = warp_id / nsp_per_block;
    int sp_id = warp_id - nsp_per_block * gout_id;

    int nfi = c_nf[li];
    int nfj = c_nf[lj];
    int nfij = nfi * nfj;
    int stride_j = li + 1;
    int g_size = stride_j * (lj + 1);
    int gx_len = g_size * nGsp_per_block;
    double *gxR = shared_memory + nGv_per_block * sp_id + Gv_id_in_block;
    double *gxI = gxR + gx_len;
    double *gyR = gxR + gx_len*2;
    double *gyI = gxR + gx_len*3;
    double *gzR = gxR + gx_len*4;
    double *gzI = gxR + gx_len*5;
    double *rjri = shared_memory + gx_len*6 + sp_id;
    int *idx_i = (int*)(shared_memory + gx_len*6+nsp_per_block*3);
    int *idx_j = idx_i + nfi * 3;
    if (thread_id < nfi * 3) {
        idx_i[thread_id] = lex_xyz_address(li, thread_id) * nGsp_per_block;
        idx_i[thread_id] += (thread_id % 3) * gx_len * OF_COMPLEX;
    }
    if (thread_id < nfj * 3) {
        idx_j[thread_id] = lex_xyz_address(lj, thread_id) * stride_j * nGsp_per_block;
    }

    int Gv_id = Gv_block_id * nGv_per_block + Gv_id_in_block;
    double kx = 0;
    double ky = 0;
    double kz = 0;
    if (Gv_id < nGv) {
        kx = Gv[Gv_id];
        ky = Gv[Gv_id + nGv];
        kz = Gv[Gv_id + nGv * 2];
    }
    double kk = kx * kx + ky * ky + kz * kz;

    for (int pair_idx = shl_pair0+sp_id; pair_idx < shl_pair1+sp_id; pair_idx += nsp_per_block) {
        __syncthreads();
        int pair_ij = pair_idx;
        if (pair_idx >= shl_pair1) {
            pair_ij = shl_pair0;
        }
        uint32_t bas_ij = bas_ij_idx[pair_ij];
        int ish = bas_ij / bvk_nbas;
        int jsh = bas_ij % bvk_nbas;
        int img0 = img_offsets[pair_ij];
        int img1 = img_offsets[pair_ij+1];
        if (Gv_id_in_block == 0) {
            img_counts[warp_id] = img1 - img0;
        }
        __syncthreads();
#ifdef USE_SYCL
        // Serial scan (not a sub-group shuffle): only thread_id < WARPS lanes
        // hold valid counts, so a shuffle would have partial sub-group
        // participation, which is UB in SYCL. Integer max is bit-identical
        // on both backends.
        if (thread_id == 0) {
            int count = img_counts[0];
            for (int w = 1; w < WARPS; ++w) {
                count = max(count, img_counts[w]);
            }
            img_max = count;
        }
#else
        if (thread_id < WARPS) {
            int count = img_counts[thread_id];
            unsigned mask = (1u << WARPS) - 1;
            for (int offset = WARPS/2; offset > 0; offset /= 2) {
                count = max(count, __shfl_down_sync(mask, count, offset));
            }
            if (thread_id == 0) {
                img_max = count;
            }
        }
#endif
        __syncthreads();

        int expi = bas[ish*BAS_SLOTS+PTR_EXP];
        int expj = bas[jsh*BAS_SLOTS+PTR_EXP];
        int ci = bas[ish*BAS_SLOTS+PTR_COEFF];
        int cj = bas[jsh*BAS_SLOTS+PTR_COEFF];
        double *ri = env + bas[ish*BAS_SLOTS+PTR_BAS_COORD];
        double *rj = env + bas[jsh*BAS_SLOTS+PTR_BAS_COORD];
        double xi = ri[0];
        double yi = ri[1];
        double zi = ri[2];
        double xjxi = rj[0] - xi;
        double yjyi = rj[1] - yi;
        double zjzi = rj[2] - zi;
        double goutR[GOUT_WIDTH];
        double goutI[GOUT_WIDTH];
#pragma unroll
        for (int n = 0; n < GOUT_WIDTH; ++n) {
            goutR[n] = 0.;
            goutI[n] = 0.;
        }
        double s0xR, s1xR, s2xR;
        double s0xI, s1xI, s2xI;
        int ijprim = iprim * jprim;
        for (int ijp = 0; ijp < ijprim; ++ijp) {
            int ip = ijp / jprim;
            int jp = ijp % jprim;
            double ai = env[expi+ip];
            double aj = env[expj+jp];
            double aij = ai + aj;
            double aj_aij = aj / aij;
            double theta_ij = ai * aj_aij;
            double a2 = .5 / aij;
            double fac = OVERLAP_FAC * env[ci+ip] * env[cj+jp] / (aij * sqrt(aij));
            for (int img = img0; img < img0+img_max; img++) {
                __syncthreads();
                int img_id = 0;
                if (img < img1) {
                    img_id = img_idx[img];
                } else {
                    fac = 0;
                }
                double Lx = img_coords[img_id*3+0];
                double Ly = img_coords[img_id*3+1];
                double Lz = img_coords[img_id*3+2];
                double xjLxi = xjxi + Lx;
                double yjLyi = yjyi + Ly;
                double zjLzi = zjzi + Lz;
                rjri[0*nsp_per_block] = xjLxi;
                rjri[1*nsp_per_block] = yjLyi;
                rjri[2*nsp_per_block] = zjLzi;
                if (gout_id == 0) {
                    double xij = xjLxi * aj_aij + xi;
                    double yij = yjLyi * aj_aij + yi;
                    double zij = zjLzi * aj_aij + zi;
                    double kR = kx * xij + ky * yij + kz * zij;
                    sincos(-kR, gzI, gzR);
                    double rr = xjLxi*xjLxi + yjLyi*yjLyi + zjLzi*zjLzi;
                    double theta_rr = theta_ij*rr + .5*a2*kk;
                    double Kab = exp(-theta_rr);
                    gxR[0] = fac;
                    gxI[0] = 0.;
                    gyR[0] = 1.;
                    gyI[0] = 0.;
                    // exp(-theta_rr-kR*1j)
                    gzR[0] *= Kab;
                    gzI[0] *= Kab;
                }
                int lij = li + lj;
                if (lij > 0) {
                    // gx[i+1] = ia2 * gx[i-1] + (rijrx[0] - kx[n]*a2*_Complex_I) * gx[i];
                    __syncthreads();
                    for (int n = gout_id; n < 3; n += gout_stride) {
                        double *_gxR = gxR + n * gx_len * OF_COMPLEX;
                        double *_gxI = _gxR + gx_len;
                        double RpaR = rjri[n*nsp_per_block] * aj_aij; // Rp - Ra
                        double RpaI = -a2;
                        if (Gv_id < nGv) {
                            RpaI *= Gv[Gv_id+nGv*n];
                        }
                        s0xR = _gxR[0];
                        s0xI = _gxI[0];
                        s1xR = RpaR * s0xR - RpaI * s0xI;
                        s1xI = RpaR * s0xI + RpaI * s0xR;
                        _gxR[nGsp_per_block] = s1xR;
                        _gxI[nGsp_per_block] = s1xI;
                        for (int i = 1; i < lij; i++) {
                            double ia2 = i * a2;
                            s2xR = ia2 * s0xR + RpaR * s1xR - RpaI * s1xI;
                            s2xI = ia2 * s0xI + RpaR * s1xI + RpaI * s1xR;
                            _gxR[(i+1)*nGsp_per_block] = s2xR;
                            _gxI[(i+1)*nGsp_per_block] = s2xI;
                            s0xR = s1xR;
                            s0xI = s1xI;
                            s1xR = s2xR;
                            s1xI = s2xI;
                        }
                    }
                }
                // hrr
                if (lj > 0) {
                    __syncthreads();
                    for (int n = gout_id; n < 3*OF_COMPLEX; n += gout_stride) {
                        double *_gx = gxR + n * gx_len;
                        // The real and imaginary parts call the same expression
                        int _ix = n / 2;
                        double xjxi = rjri[_ix*nsp_per_block];
                        for (int j = 0; j < lj; ++j) {
                            int ij = (lij-j) + j*stride_j;
                            s1xR = _gx[ij*nGsp_per_block];
                            for (--ij; ij >= j*stride_j; --ij) {
                                s0xR = _gx[ij*nGsp_per_block];
                                _gx[(ij+stride_j)*nGsp_per_block] = s1xR - xjxi * s0xR;
                                s1xR = s0xR;
                            }
                        }
                    }
                }
                __syncthreads();
                if (pair_idx < shl_pair1 && img < img1 && Gv_id < nGv) {
                    float div_nfi = c_div_nf[li];
#pragma unroll
                    for (int n = 0; n < GOUT_WIDTH; ++n) {
                        uint32_t ij = n*gout_stride + gout_id;
                        if (ij >= nfij) break;
                        uint32_t j = ij * div_nfi;
                        uint32_t i = ij - nfi * j;
                        int addrx = idx_i[i*3+0] + idx_j[j*3+0];
                        int addry = idx_i[i*3+1] + idx_j[j*3+1];
                        int addrz = idx_i[i*3+2] + idx_j[j*3+2];
                        double xR = gxR[addrx];
                        double xI = gxR[addrx+gx_len];
                        double yR = gxR[addry];
                        double yI = gxR[addry+gx_len];
                        double zR = gxR[addrz];
                        double zI = gxR[addrz+gx_len];
                        double xyR = xR * yR - xI * yI;
                        double xyI = xR * yI + xI * yR;
                        goutR[n] += xyR * zR - xyI * zI;
                        goutI[n] += xyR * zI + xyI * zR;
                    }
                }
            }
        }

        size_t pair_offset;
        size_t bvk_Nao = ncells * nao;
        if (compressing) {
            pair_offset = ao_pair_loc[pair_ij] - ao_pair_offset;
        } else {
            int i0 = ao_loc[ish];
            int cell_id = jsh / envs.nbas;
            int jsh_cell0 = jsh - cell_id * envs.nbas;
            int j0 = ao_loc[jsh_cell0];
            size_t Nao = nao;
            pair_offset = (i0 * ncells + cell_id) * Nao + j0;
        }
        if (pair_idx < shl_pair1 && Gv_id < nGv) {
            double *aft_tensor = out + ((size_t)pair_offset * nGv + Gv_id) * OF_COMPLEX;
#pragma unroll
            for (int n = 0; n < GOUT_WIDTH; ++n) {
                int ij = n*gout_stride + gout_id;
                if (ij >= nfij) break;
                size_t addr = ij;
                if (!compressing) {
                    size_t j = ij / nfi;
                    size_t i = ij - nfi * j;
                    addr = i * bvk_Nao + j;
                }
                addr *= (size_t)nGv * OF_COMPLEX;
                aft_tensor[addr  ] = goutR[n];
                aft_tensor[addr+1] = goutI[n];
            }
        }

    }
}
}

extern "C" {
int build_ft_ao(double *out, RysIntEnvVars *envs, int ngrids, double *grids,
                int *shl_offsets, int nbatches_shell, int *head, cudaStream_t stream)
{
    if (nbatches_shell == 0 || ngrids == 0) {
        return 0;
    }
    int device;
    cudaGetDevice(&device);
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, device);
    cudaMemsetAsync(head, 0, sizeof(int), stream);
    auto threads = make_block(FT_AO_THREADS);
    auto blocks = make_grid(prop.multiProcessorCount);
    LAUNCH_KERNEL(ft_ao_bdiv_kernel, blocks, threads, 0, stream,
            out, *envs, ngrids, grids, shl_offsets, nbatches_shell, head);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA Error in ft_ao_bdiv_kernel: %s\n", cudaGetErrorString(err));
        return 1;
    }
    return 0;
}

int build_ft_aopair(double *out, PBCIntEnvVars *envs, int *head,
                    int shm_size, int nbatches_shl_pair, int *shl_pair_offsets,
                    uint32_t *bas_ij_idx, int *img_idx, uint32_t *img_offsets,
                    int *gout_stride_lookup, int *ao_pair_loc, int ao_pair_offset,
                    double *grids, int ngrids, int *ao_loc, int compressing, cudaStream_t stream)
{
#ifdef USE_SYCL
    // No tasks: the persistent workers would compute batch_id / 0.
    if (nbatches_shl_pair <= 0 || ngrids <= 0) {
        return 0;
    }
#endif
    cudaFuncSetAttribute(ft_aopair_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, shm_size);
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    int workers = prop.multiProcessorCount;
    cudaMemsetAsync(head, 0, sizeof(int), stream);
    auto blocks = make_grid(workers);
    auto threads = make_block(THREADS);
    LAUNCH_KERNEL( ft_aopair_kernel, blocks, threads, shm_size, stream,
        out, *envs, shl_pair_offsets, bas_ij_idx, img_idx, img_offsets,
        gout_stride_lookup, ao_pair_loc, ao_pair_offset, grids, ngrids,
        ao_loc, compressing, head, nbatches_shl_pair);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA Error in ft_aopair_kernel: %s\n", cudaGetErrorString(err));
        return 1;
    }
    return 0;
}
}
