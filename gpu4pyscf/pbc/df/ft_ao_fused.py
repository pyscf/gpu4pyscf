# Copyright 2026 The PySCF Developers. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

'''Fused Gaussian Fourier center derivatives and complex atom contractions.

The CUDA kernel integrates on original segmented Cartesian shells, evaluates
bra/ket center derivatives, multiplies complex AO weights and reduces directly
to (natm,3). No raised/lowered auxiliary AO integrals or derivative matrices
are materialized. Exact general-contraction/spherical maps and the existing
FTOpt screening/BvK images are reused. s/p/d/f are supported. NVRTC compilation is cached by CuPy.
'''
import numpy as np
import cupy as cp
from pyscf.gto.mole import ANG_OF
from .ft_ao import FTOpt, LMAX

_module = None

# Independent of libpbc's build ABI; also compiled with NVRTC by CuPy.
# A block handles one screened shell pair and one Fourier momentum.
# Gaussian recurrences are shared across all Cartesian AO pairs. Derivatives
# and complex weights are contracted before any integral reaches global memory.
contract_ft_centers_code = '''\
#include <cuComplex.h>

// Independent of libpbc's build ABI; also compiled with NVRTC by CuPy.
// A block handles one screened shell pair and one Fourier momentum.
// Gaussian recurrences are shared across all Cartesian AO pairs. Derivatives
// and complex weights are contracted before any integral reaches global memory.
__device__ inline cuDoubleComplex scale(cuDoubleComplex z, double a) {
    return make_cuDoubleComplex(a*z.x, a*z.y);
}
__device__ inline void cart_xyz(int l, int index, int &x, int &y, int &z) {
    for (x=l; x>=0; --x) {
        int count = l-x+1;
        if (index < count) { y=l-x-index; z=index; return; }
        index -= count;
    }
    x=y=z=0;
}

extern "C" __global__
void contract_ft_centers(cuDoubleComplex *out, const cuDoubleComplex *weights,
    const unsigned int *pairs, const unsigned int *offsets, const int *images,
    const int *bas, const double *env, const double *coords, const int *ao_loc,
    const double *Gv, int npairs, int nG, int nbas, int ncells, int nao) {
    int pair = blockIdx.x;
    int g = blockIdx.y;
    if (pair >= npairs || g >= nG) return;
    unsigned int basij = pairs[pair];
    int ish = basij / (nbas*ncells);
    int jsh = basij % (nbas*ncells);
    int j0sh = jsh % nbas;
    int L = jsh / nbas;
    // libcint BAS_SLOTS=8, ANG_OF=1, NPRIM_OF=2, ATOM_OF=0,
    // PTR_EXP=5, PTR_COEFF=6, PTR_BAS_COORD=7 (GPU SortedGTO).
    int li = bas[ish*8+1], lj = bas[jsh*8+1];
    int nfi = (li+1)*(li+2)/2, nfj = (lj+1)*(lj+2)/2;
    int tid = threadIdx.x;
    int nfij = nfi*nfj;
    int ipow[3], jpow[3];
    int i = tid % nfi, j = tid / nfi;
    if (tid < nfij) {
        cart_xyz(li, i, ipow[0], ipow[1], ipow[2]);
        cart_xyz(lj, j, jpow[0], jpow[1], jpow[2]);
    }
    cuDoubleComplex w = make_cuDoubleComplex(0.,0.);
    if (tid < nfij) {
        int p = ao_loc[ish]+i, q = ao_loc[j0sh]+j;
        w = weights[((size_t)g*ncells+L)*nao*nao+(size_t)q*nao+p];
    }
    const double *ri = env+bas[ish*8+7];
    const double *rj = env+bas[jsh*8+7];
    double momentum[3] = {Gv[g*3], Gv[g*3+1], Gv[g*3+2]};
    double kk = momentum[0]*momentum[0]+momentum[1]*momentum[1]+momentum[2]*momentum[2];
    // l<=3: max total power = li+lj+2 <=8 and ket power <=4.
    __shared__ cuDoubleComplex table[3][5][9];
    __shared__ cuDoubleComplex prefactor;
    __shared__ double ai, aj;
    double sums[12] = {0.}; // bra xyz real/imag, ket xyz real/imag
    for (unsigned int img=offsets[pair]; img<offsets[pair+1]; ++img) {
        const double *translation = coords+images[img]*3;
        double delta[3] = {rj[0]+translation[0]-ri[0],
                           rj[1]+translation[1]-ri[1],
                           rj[2]+translation[2]-ri[2]};
        for (int ip=0; ip<bas[ish*8+2]; ++ip) {
            for (int jp=0; jp<bas[jsh*8+2]; ++jp) {
                if (tid == 0) {
                    ai = env[bas[ish*8+5]+ip];
                    aj = env[bas[jsh*8+5]+jp];
                    double aij=ai+aj, a2=.5/aij, ratio=aj/aij;
                    int total=li+lj+2;
                    double rr=0., phase=0.;
                    for (int d=0; d<3; ++d) {
                        rr += delta[d]*delta[d];
                        phase += momentum[d]*(ri[d]+ratio*delta[d]);
                        cuDoubleComplex shift = make_cuDoubleComplex(ratio*delta[d], -a2*momentum[d]);
                        table[d][0][0]=make_cuDoubleComplex(1.,0.);
                        table[d][0][1]=shift;
                        for (int a=1; a<total; ++a) {
                            table[d][0][a+1]=cuCadd(cuCmul(shift,table[d][0][a]),
                                                   scale(table[d][0][a-1], a*a2));
                        }
                        for (int b=1; b<=lj+1; ++b) {
                            for (int a=0; a<=total-b; ++a) {
                                table[d][b][a]=cuCsub(table[d][b-1][a+1],
                                                      scale(table[d][b-1][a],delta[d]));
                            }
                        }
                    }
                    double factor=5.56832799683170787*env[bas[ish*8+6]+ip]*env[bas[jsh*8+6]+jp]
                        /(aij*sqrt(aij))*exp(-ai*ratio*rr-kk/(4*aij));
                    double sr, cr;
                    sincos(-phase, &sr, &cr);
                    prefactor=make_cuDoubleComplex(factor*cr,factor*sr);
                }
                __syncthreads();
                if (tid < nfij) {
                    cuDoubleComplex v[3];
                    for (int d=0; d<3; ++d) v[d]=table[d][jpow[d]][ipow[d]];
                    for (int d=0; d<3; ++d) {
                        int a=ipow[d], b=jpow[d];
                        cuDoubleComplex bra=scale(table[d][b][a+1],2*ai);
                        cuDoubleComplex ket=scale(table[d][b+1][a],2*aj);
                        if (a) bra=cuCsub(bra,scale(table[d][b][a-1],a));
                        if (b) ket=cuCsub(ket,scale(table[d][b-1][a],b));
                        cuDoubleComplex common=cuCmul(w,prefactor);
                        common=cuCmul(common,v[(d+1)%3]);
                        common=cuCmul(common,v[(d+2)%3]);
                        bra=cuCmul(common,bra); ket=cuCmul(common,ket);
                        sums[d*2]+=bra.x; sums[d*2+1]+=bra.y;
                        sums[6+d*2]+=ket.x; sums[6+d*2+1]+=ket.y;
                    }
                }
                __syncthreads();
            }
        }
    }
    // Block reduction leaves only twelve atomic adds per shell-pair/momentum.
    __shared__ double reduction[128];
    int atom_i=bas[ish*8], atom_j=bas[j0sh*8];
    for (int component=0; component<12; ++component) {
        reduction[tid]=sums[component];
        __syncthreads();
        for (int stride=64; stride; stride>>=1) {
            if (tid < stride) reduction[tid]+=reduction[tid+stride];
            __syncthreads();
        }
        if (tid == 0) {
            int atom=component<6 ? atom_i : atom_j;
            int d=(component%6)/2, part=component%2;
            atomicAdd(reinterpret_cast<double*>(out)+(atom*3+d)*2+part,reduction[0]);
        }
        __syncthreads();
    }
}'''


def _kernel():
    '''Compile contract_ft_centers with NVRTC once and return its launcher.'''
    global _module
    if _module is None:
        _module = cp.RawModule(code=contract_ft_centers_code,
                               options=('--std=c++11',), name_expressions=('contract_ft_centers',))
    return _module.get_function('contract_ft_centers')


def _positive_integer(value, name):
    if not isinstance(value, (int, np.integer)) or value <= 0:
        raise ValueError(f'{name} must be a positive integer')
    return value


class FusedFTDerivativeOpt:
    '''Analytic Fourier center derivatives contracted directly to atoms in CUDA.

    Geometry and basis must stay fixed. The result is complex with no spin,
    k-point normalization, charge or real/imaginary projection added.
    '''
    def __init__(self, cell, bvk_kmesh=None):
        if not len(cell._bas) or np.max(cell._bas[:, ANG_OF]) >= LMAX:
            raise NotImplementedError(f'Fused Fourier center derivatives require nonempty l < {LMAX} basis')
        self.cell = cell
        # Screen shell pairs more tightly than for value integrals.
        screening_cell = cell.copy()
        screening_cell.precision *= .01
        self.opt = FTOpt(screening_cell, bvk_kmesh)
        self.opt.permutation_symmetry = False
        self.opt.build()
        self.sorted_cell = self.opt.cell
        self.pairs = cp.hstack(list(self.opt.bas_ij_cache.values()), dtype=cp.uint32)
        _, self.bas, self.env, _, self.coords = self.opt.aft_envs._env_ref_holder
        self.ao_loc = cp.asarray(self.sorted_cell.ao_loc_nr(cart=True), dtype=cp.int32)
        self.ncells = int(np.prod(self.opt.bvkmesh))
        self.nao = int(self.ao_loc[-1])
        self.offsets = cp.asarray(self.opt.img_offsets, dtype=cp.uint32)
        self.images = cp.asarray(self.opt.img_idx, dtype=cp.int32)

    def contract(self, weights, Gv, q=None, kpts=None, block_size=1,
                 k_block_size=8):
        '''Fold weights in bounded k blocks, then integrate each shell pair once.

        Gaussian Fourier integrals depend on the momentum/BvK cell, not on k.
        Accumulate sum_k exp(i*k*L)*W_k BEFORE differentiating and integrating,
        rather than recomputing all BvK integrals for each group of k points.

        Args:
            weights: Complex AO weights, shape (Nk, nGv, nao, nao).
            Gv: Fourier momenta, shape (nGv, 3).
            q: Optional momentum transfer added to every momentum.
            kpts: Absolute k points, shape (Nk, 3).
            block_size: Number of momenta integrated per kernel launch.
            k_block_size: Number of k points folded per pass; ``None`` uses all.

        Returns:
            Complex array of shape (natm, 3): the contraction of the bra/ket
            center derivatives with the weights, reduced per atom.
        '''
        _positive_integer(block_size, 'block_size')
        momenta = cp.asarray(Gv, dtype=cp.float64)
        if momenta.ndim != 2 or momenta.shape[1] != 3 or len(momenta) == 0:
            raise ValueError('Gv must have nonempty shape (nGv,3)')
        if q is not None:
            q = cp.asarray(q, dtype=cp.float64)
            if q.shape != (3,):
                raise ValueError('q must have shape (3,)')
            momenta = momenta + q
        kpts = cp.zeros((1,3)) if kpts is None else cp.asarray(kpts)
        if kpts.ndim != 2 or kpts.shape[1] != 3 or len(kpts) == 0:
            raise ValueError('kpts must have nonempty shape (Nk,3)')
        weights = cp.asarray(weights, dtype=cp.complex128)
        n = self.cell.nao_nr()
        if weights.shape != (len(kpts), len(momenta), n, n):
            raise ValueError('weights must have shape (Nk,nGv,nao,nao)')
        if k_block_size is None:
            k_block_size = len(kpts)
        _positive_integer(k_block_size, 'k_block_size')
        translations = cp.asarray(self.opt.bvkmesh_Ls)
        result = cp.zeros((self.cell.natm,3), dtype=cp.complex128)
        for start in range(0,len(momenta),block_size):
            stop = min(start+block_size,len(momenta))
            # BvK-folded weights of this momentum block: (nG, ncells, nao, nao).
            bvk = cp.zeros((stop-start,self.ncells,self.nao,self.nao),dtype=cp.complex128)
            for k0 in range(0,len(kpts),k_block_size):
                k1 = min(k0+k_block_size,len(kpts))
                w = weights[k0:k1,start:stop]
                # Spherical-to-Cartesian AO map, then the lattice phase exp(i k.L).
                cart = self.sorted_cell.apply_C_mat_CT(w.reshape(-1,n,n))
                cart = cart.reshape(k1-k0,stop-start,self.nao,self.nao)
                phase = cp.exp(1j*translations@kpts[k0:k1].T)
                bvk += cp.einsum('Lk,kgqp->gLqp',phase,cart)
            _kernel()((len(self.pairs),stop-start),(128,),
                (result,bvk,self.pairs,self.offsets,self.images,self.bas,self.env,
                 self.coords,self.ao_loc,cp.ascontiguousarray(momenta[start:stop]),
                 np.int32(len(self.pairs)),np.int32(stop-start),
                 np.int32(self.sorted_cell.nbas),np.int32(self.ncells),np.int32(self.nao)))
        return result
