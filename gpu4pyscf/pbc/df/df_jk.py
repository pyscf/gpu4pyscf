# Copyright 2024-2025 The PySCF Developers. All Rights Reserved.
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

__all__ = [
    'density_fit', 'get_j_kpts', 'get_k_kpts',
    'get_j_kpts_kshift', 'get_k_kpts_kshift',
    'get_jk'
]

import numpy as np
import cupy as cp
from pyscf import lib
from pyscf.pbc.lib.kpts_helper import is_zero
from pyscf.pbc.tools import k2gamma
from gpu4pyscf.lib import logger
from gpu4pyscf.lib import multi_gpu
from gpu4pyscf.lib.cupy_helper import contract, unpack_tril, ndarray
from gpu4pyscf.pbc.df.fft_jk import (
    _ewald_exxdiv_for_G0, _format_dms, _format_jks, _factorize_dm, _format_kpts_band)
from gpu4pyscf.pbc.df import rsdf_builder
from gpu4pyscf.pbc.lib.kpts_helper import (
    kk_adapted_iter, fft_matrix, conjugate_kmesh_indices, _get_kmesh, _normalize_kpts)

def density_fit(mf, auxbasis=None, with_df=None):
    '''Generate density-fitting SCF object

    Args:
        auxbasis : str or basis dict
            Same format to the input attribute mol.basis.  If auxbasis is
            None, auxiliary basis based on AO basis (if possible) or
            even-tempered Gaussian basis will be used.
        with_df : DF object
    '''
    from gpu4pyscf.pbc.df.df import GDF
    if with_df is None:
        if getattr(mf, 'kpts', None) is not None:
            kpts = mf.kpts
        else:
            kpts = np.reshape(mf.kpt, (1,3))
        with_df = GDF(mf.cell, kpts)
        with_df.stdout = mf.stdout
        with_df.verbose = mf.verbose
        with_df.auxbasis = auxbasis

    mf = mf.copy().reset()
    mf.with_df = with_df
    return mf

def _check_df_kpts(mydf, kpts):
    """Validate the requested sampling and return the DF sampling object."""
    if kpts is not mydf.kpts:
        kpts, _ = _normalize_kpts(mydf.cell, kpts)
        df_scaled_k = mydf.kpts.kpts_scaled
        assert (df_scaled_k.shape == kpts.kpts_scaled.shape and
                is_zero(df_scaled_k - kpts.kpts_scaled)), \
                'kpts must match the DF sampling in the same order'
    return mydf.kpts

def get_j_kpts(mydf, dm_kpts, hermi=1, kpts=None, kpts_band=None):
    '''Coulomb matrices for coordinate arrays or KPointSampling.'''
    log = logger.new_logger(mydf)
    t0 = log.init_timer()
    assert kpts_band is None or kpts_band is kpts
    kpts, input_kpts = _check_df_kpts(mydf, kpts), kpts
    if mydf._cderi is None:
        mydf.build(j_only=True)
        t0 = log.timer_debug1('Init get_j_kpts', *t0)

    kpts_band, input_band = _format_kpts_band(kpts_band, kpts), kpts_band

    dms = _format_dms(dm_kpts, kpts)
    nset, nkpts, nao = dms.shape[:3]
    # Alter the contraction order for
    # rho = einsum('piLj,LK,Kji->p', cderi, expLk, dm)
    # dm_sparse = einsum('LK,Kji->iLj', expLk, dm)[cderi_idx]
    pair_address, _ = mydf._cderi_idx
    pair_address = cp.asarray(pair_address, dtype=np.int32)
    kmesh, with_gamma_point = _get_kmesh(mydf.cell, kpts.kpts, mydf.bvkmesh)
    assert kmesh is not None, "A complete MP mesh in cell.make_kpts ordering is required"
    expLk = fft_matrix(kmesh, with_gamma_point)
    dm_sparse = contract('LK,nKji->niLj', expLk, dms)
    contract('LK,nKji->njLi', expLk.conj(), dms, beta=1, out=dm_sparse)
    dm_sparse = dm_sparse.reshape(nset, -1)
    dm_sparse = dm_sparse[:,pair_address]

    mem_free = cp.cuda.runtime.memGetInfo()[0]
    avail_mem = int(mem_free * .8)
    npairs = len(pair_address)
    blksize = avail_mem // ((nkpts+1)*npairs * 16)
    if blksize < 16:
        raise RuntimeError('Insufficient GPU memory')
    blksize = min(int(blksize), mydf.blockdim)
    logger.debug2(mydf, 'max_memory %d MB, blksize %d', avail_mem*1e-6, blksize)
    naux = mydf.get_naoaux()
    aux_iter = iter([(0, p0, p1) for p0, p1 in lib.prange(0, naux, blksize)])

    def proc():
        _dm_sparse = cp.asarray(dm_sparse)
        vj_packed = cp.zeros_like(dm_sparse)
        buf = cp.empty(nkpts*blksize*npairs, dtype=np.complex128)
        for k_aux, Lpq, sign in mydf.loop(blksize, unpack=False, kpts=kpts,
                                          aux_iter=aux_iter, out=buf):
            rho = sign * _dm_sparse.dot(Lpq.T)
            vj_packed += rho.dot(Lpq)
        return vj_packed

    results = multi_gpu.run(proc, non_blocking=True)
    vj_packed = multi_gpu.array_reduce(results, inplace=True)

    kj_idx = np.arange(nkpts)
    conj_mapping = conjugate_kmesh_indices(kmesh, with_gamma_point)
    # The ao-pair in vj_packed has the same storage order like the ao-pair in
    # cderi tensor. It can be unpacked using rsdf_builder.unpack_cderi. This
    # function returns a tensor sorted as [nkpt,naux,nao,nao]. vj for multiple
    # dms should be stored as [ndm,nkpt,nao,nao].
    vj = rsdf_builder._unpack_cderi_v2(
        vj_packed, pair_address, kj_idx, conj_mapping, expLk, nao)
    vj = vj.transpose(1,0,2,3)
    if kpts.is_gamma_only() and not np.iscomplexobj(dms):
        vj = vj.real
    vj *= 1./nkpts
    return _format_jks(vj, dm_kpts, input_band, input_kpts)


def get_j_kpts_kshift(mydf, dm_kpts, kshift, hermi=0, kpts=None, kpts_band=None):
    raise NotImplementedError

def get_k_kpts(mydf, dm_kpts, hermi=1, kpts=None, kpts_band=None,
               exxdiv=None):
    '''Exchange matrices for coordinate arrays or KPointSampling.'''
    cell = mydf.cell
    log = logger.new_logger(mydf)

    if exxdiv is not None and exxdiv != 'ewald':
        log.warn('GDF does not support exxdiv %s. '
                 'exxdiv needs to be "ewald" or None', exxdiv)
        raise RuntimeError('GDF does not support exxdiv %s' % exxdiv)

    t0 = (logger.process_clock(), logger.perf_counter())
    assert kpts_band is None or kpts_band is kpts
    kpts, input_kpts = _check_df_kpts(mydf, kpts), kpts
    # J-only integrals omit the k-point pairs required for exchange.
    if mydf._cderi is None or mydf._j_only:
        mydf.build(j_only=False)
        t0 = log.timer_debug1('Init get_k_kpts', *t0)

    kpts_band, input_band = _format_kpts_band(kpts_band, kpts), kpts_band
    nband = len(kpts_band)

    dms = _format_dms(dm_kpts, kpts)
    nset, nkpts, nao = dms.shape[:3]

    vk = cp.zeros((nset,nband,nao,nao), dtype=np.complex128)

    ''' math
    K(p,q; k2 from k1)
        = V(r k1, q k2, p k2, s k1) * D(s,r; k1)
        = V(L, r k1, q k2) * V(L, s k1, p k2).conj() * D(s,r; k1)         eqn (1)
    --> in case of Hermitian & PSD DM
        = ( V(L, s k1, p k2) * C(s,i; k1).conj() ).conj()
          * V(L, r k1, q k2) * C(r,i; k1).conj()                          eqn (2)
        = W(L, i k1, p k2).conj() * W(L, i k1, q k2)                      eqn (3)
    --> in case of non-Hermitian or non-PSD DM
        = ( V(L, s k1, p k2) * A(s,i; k1).conj() ).conj()
          * V(L, r k1, q k2) * B(r,i; k1).conj()                          eqn (4)
        = X(L, i k1, p k2).conj() * Y(L, i k1, q k2)                      eqn (5)

    if swap_2e:
    K(p,q; k1 from k2)
        = V(p k1, s k2, r k2, q k1) * D(s,r; k2)
        = V(L, p k1, s k2) * V(L, q k1, r k2).conj() * D(s,r; k2)         eqn (1')
    --> in case of Hermitian & PSD DM
        = V(L, p k1, s k2) * C(s,i; k2)
          * ( V(L, q k1, r k2) * C(r,i; k2) ).conj()                      eqn (2')
        = W(L, p k1, i k2) * W(L, q k1, i k2).conj()                      eqn (3')
    --> in case of non-Hermitian or non-PSD DM
        = V(L, p k1, s k2) * A(s,i; k2)
          * ( V(L, q k1, r k2) * B(r,i; k2) ).conj()                      eqn (4')
        = X(L, p k1, i k2) * Y(L, q k1, i k2).conj()                      eqn (5')

    Mode 1: DM-based K-build uses eqn (1) and eqn (1')
    (NA) Mode 2: Symm MO-based K-build uses eqns (2,3) and eqns (2',3')
    (NA) Mode 3: Asymm MO-based K-build uses eqns (4,5) and eqns (4',5')
    '''
    # K_pq = ( p{k1} i{k2} | i{k2} q{k1} )
    # input dm is not Hermitian/PSD --> build K from dm
    log.debug2('get_k_kpts: build K from dm')

    mem_free = cp.cuda.runtime.memGetInfo()[0]
    avail_mem = int(mem_free * .8)
    bvk_ncells = int(np.prod(mydf.bvkmesh))
    unit = (2*nkpts + bvk_ncells) * nao**2
    blksize = avail_mem // (unit * 16)
    if blksize < 16:
        raise RuntimeError('Insufficient GPU memory')
    blksize = min(int(blksize), mydf.blockdim)
    logger.debug1(mydf, 'max_memory %d MB, blksize %d', avail_mem*1e-6, blksize)
    naux = mydf.get_naoaux()
    aux_iter = iter([(kp, p0, p1)
                    for p0, p1 in lib.prange(0, naux, blksize)
                    for kp in mydf._cderi])
    k_adapt_dic = {}
    kmesh, with_gamma_point = _get_kmesh(mydf.cell, kpts.kpts, mydf.bvkmesh)
    assert kmesh is not None, "A complete MP mesh in cell.make_kpts ordering is required"
    for kp, kp_conj, ki_idx, kj_idx in kk_adapted_iter(kmesh, with_gamma_point):
        # ki_idx is already sorted
        k_adapt_dic[kp] = kp_conj, kj_idx

    assert len(mydf._cderi) == len(k_adapt_dic), \
            'cderi should be initialized with j_only=False'

    if kpts.is_gamma_only() and not np.iscomplexobj(dm_kpts):
        dtype = np.float64
    else:
        dtype = np.complex128

    def contract_vk(vk, pqL, orbl, orbr, kp, sign, buf, pqL_conj_buf):
        kp_conj, kj_idx = k_adapt_dic[kp]
        # Perform
        #:tmp = contract('nijL,Knjk->KnikL', pqL, dms[:,kj_idx])
        #:contract('KnikL,nlkL->Knil', tmp, pqL.conj(), alpha=sign, beta=1, out=vk)
        #:if kp != kp_conj:
        #:    tmp = contract('nijL,Knli->KnljL', pqL, dms)
        #:    vk[:,kj_idx] += contract('nlkL,KnljL->Knkj', pqL.conj(), tmp, alpha=sign)
        if orbr is None:
            piL = contract('nijL,njk->nikL', pqL, orbl[kj_idx], out=buf)
            piL_conj = cp.conjugate(piL, out=pqL_conj_buf)
        else:
            piL = contract('nijL,njk->nikL', pqL, orbr[kj_idx].conj(), out=buf)
            piL_conj = cp.conjugate(piL, out=pqL_conj_buf)
            piL = contract('nijL,njk->nikL', pqL, orbl[kj_idx], out=buf)
        contract('nikL,nlkL->nil', piL, piL_conj, alpha=sign, beta=1, out=vk)

        if kp != kp_conj:
            piL = contract('nijL,nil->njlL', pqL, orbl.conj(), out=buf)
            piL_conj = cp.conjugate(piL, out=pqL_conj_buf)
            if orbr is not None:
                piL = contract('nijL,nil->njlL', pqL, orbr, out=buf)
            vk[kj_idx] += contract('nklL,njlL->nkj', piL_conj, piL, alpha=sign)

    def proc():
        orbl, orbr = _factorize_dm(dm_kpts, kpts)
        if orbr is None:
            orbr = [None] * nset # to support indexing orbr[i] below
        vk = cp.zeros(dms.shape, dtype=dtype)
        buf = (cp.empty(nkpts*blksize*nao**2, dtype=dtype),
               cp.empty(bvk_ncells*blksize*nao**2, dtype=dtype),
               cp.empty(nkpts*blksize*nao**2, dtype=dtype))
        for kp, Lpq, sign in mydf.loop(blksize, kpts=kpts, aux_iter=aux_iter,
                                       buf=buf[1], out=buf[0]):
            kp_conj, kj = k_adapt_dic[kp]
            pqL = Lpq.transpose(0,2,3,1)
            naux_sub = pqL.shape[-1]
            nocc = orbl.shape[-1]
            buf1 = ndarray((nkpts,nao,nocc,naux_sub), dtype=dtype, buffer=buf[1])
            buf2 = ndarray(buf1.shape, dtype=dtype, buffer=buf[2])
            for i in range(nset):
                contract_vk(vk[i], pqL, orbl[i], orbr[i], kp, sign, buf1, buf2)
        return vk

    results = multi_gpu.run(proc, non_blocking=True)
    vk = multi_gpu.array_reduce(results, inplace=True)
    vk *= 1./nkpts
    if exxdiv == 'ewald':
        _ewald_exxdiv_for_G0(cell, kpts, dms, vk, kpts_band)
    log.timer('get_k_kpts', *t0)
    return _format_jks(vk, dm_kpts, input_band, input_kpts)

def get_k_kpts_kshift(mydf, dm_kpts, kshift, hermi=0, kpts=None, kpts_band=None,
                      exxdiv=None):
    raise NotImplementedError


##################################################
#
# Single k-point
#
##################################################

def get_jk(mydf, dm, hermi=1, kpt=np.zeros(3),
           kpts_band=None, with_j=True, with_k=True, exxdiv=None):
    '''JK for given k-point'''
    from gpu4pyscf.pbc.df import df_jk_real
    assert kpts_band is None
    if not is_zero(kpt):
        raise NotImplementedError(f'get_jk for single k-point {kpt}')
    assert mydf.kpts.is_gamma_only(), 'kpt must match the DF sampling'

    if mydf._cderi is None:
        mydf.build(j_only=not with_k)

    if dm.dtype == np.float64:
        return df_jk_real.get_jk(mydf, dm, hermi, with_j, with_k, exxdiv)
    else:
        kpts = kpt.reshape(1, 3)
        vj = vk = None
        if with_k:
            vk = get_k_kpts(mydf, dm, hermi, kpts, kpts_band, exxdiv)
        if with_j:
            vj = get_j_kpts(mydf, dm, hermi, kpts, kpts_band)
        return vj, vk
