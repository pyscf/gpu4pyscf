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

'''
Build GDF tensor using the range-separation integral algorithm.
'''

__all__ = [
    'build_cderi',
]

import os
import math
import ctypes
import warnings
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import cupy as cp
from gpu4pyscf.lib.cusolver import eigh_std, cholesky, LinAlgError
from cupyx.scipy.linalg import solve_triangular
from pyscf import lib
from pyscf.pbc.lib.kpts_helper import is_zero
from pyscf.pbc.df import aft as aft_cpu
from pyscf.pbc.tools.k2gamma import translation_vectors_for_kmesh
from pyscf.pbc.lib.kpts_helper import member
from gpu4pyscf.lib import logger
from gpu4pyscf.lib.cupy_helper import (
    contract, get_avail_mem, asarray, sandwich_dot, empty_mapped, ndarray,
    libcupy_helper, zero_fill, mapped_view, transpose_copy, transpose_add)
from gpu4pyscf.lib import multi_gpu
from gpu4pyscf.df.int3c2e_bdiv import libvhf_rys
from gpu4pyscf.pbc.df import ft_ao, int3c2e
from gpu4pyscf.pbc.df.aft import _get_ZSI, _fake_nuc
from gpu4pyscf.pbc.lib.kpts_helper import (
    kpts_to_bvkmesh, kk_adapted_iter, conj_kpts, _normalize_kpts, _get_kmesh,
    _as_kpts_array)
from gpu4pyscf.pbc.tools.pbc import get_coulG, _Gv_wrap_around
from gpu4pyscf.gto.mole import extract_pgto_params, SortedGTO
from gpu4pyscf.pbc.df.int3c2e import libpbc, SRInt3c2eOpt
from gpu4pyscf.pbc.df.int2c2e import sr_int2c2e

# In the ED of the j2c2e metric, the default LINEAR_DEP_THR setting in pyscf-2.8
# is too loose. The linear dependency truncation often leads to serious errors.
# PBC GDF very differs to the molecular GDF approximation where diffuse
# functions typically have insignificant contributions. The diffuse auxiliary
# crystal orbitals have large impacts on the accuracy of Coulomb integrals. A
# tight linear dependency threshold have to be applied to control the error,
# even this may cause more numerical stability issues.
LINEAR_DEP_THR = 1e-8
# Use eigenvalue decomposition in decompose_j2c
PREFER_ED = True

THREADS = 256

def build_cderi(cell, auxcell, kpts=None, bvkmesh=None, j_only=False,
                omega=None, linear_dep_threshold=LINEAR_DEP_THR,
                compress=False, exclude_dd=False, int3c2e_opt=None):
    '''
    Create density fitting integral tensor.

    kpts accepts Cartesian coordinate arrays or KPointSampling. A sampling
    object retains the k-point axis even for Gamma-only sampling.

    This function currently only supports full-range and short-range Coulomb
    potential.
    '''
    assert cell.low_dim_ft_type != 'inf_vacuum'
    assert cell.dimension >= 2

    kpts, _ = _normalize_kpts(cell, kpts)
    is_gamma_point = kpts.is_gamma_only()
    kpts = kpts.kpts
    if bvkmesh is None:
        bvkmesh = kpts_to_bvkmesh(cell, kpts, rcut=cell.rcut+10)
    kmesh, with_gamma_point = _get_kmesh(cell, kpts, bvkmesh)
    assert kmesh is not None, "A complete MP mesh in cell.make_kpts ordering is required"
    assert np.prod(kmesh) == len(kpts)

    if is_gamma_point:
        cderi, cderip, cderi_idx = compressed_cderi_gamma_point(
            cell, auxcell, omega, linear_dep_threshold, exclude_dd, int3c2e_opt)
    elif j_only:
        cderi, cderip, cderi_idx = compressed_cderi_j_only(
            cell, auxcell, bvkmesh, omega, linear_dep_threshold, exclude_dd, int3c2e_opt)
    else:
        cderi, cderip, cderi_idx = compressed_cderi_kk(
            cell, auxcell, kpts, bvkmesh, omega, linear_dep_threshold, exclude_dd, int3c2e_opt)
    if compress:
        return cderi, cderip, cderi_idx

    kpt_iters = list(kk_adapted_iter(kmesh, with_gamma_point))
    if not (is_gamma_point or j_only):
        assert len(kpt_iters) == len(cderi)

    pair_address = cp.asarray(cderi_idx[0], dtype=np.int32)
    conj_mapping = cp.asarray(conj_kpts(kmesh, with_gamma_point), dtype=np.int32)
    bvkmesh_Ls = cp.asarray(translation_vectors_for_kmesh(cell, bvkmesh, True))
    expLk = cp.exp(1j*bvkmesh_Ls.dot(cp.asarray(kpts).T))
    nao = cell.nao
    for kp, kp_conj, ki_idx, kj_idx in kpt_iters:
        if kp in cderi:
            cderi_k = _unpack_cderi_v2(cderi.pop(kp), pair_address, kj_idx,
                                       conj_mapping, expLk, nao)
            for (ki, kj) in zip(ki_idx, kj_idx):
                cderi[ki, kj] = cderi_k[ki]
        if cderip is not None and kp in cderip:
            cderi_k = _unpack_cderi_v2(cderip.pop(kp), pair_address, kj_idx,
                                       conj_mapping, expLk, nao)
            for (ki, kj) in zip(ki_idx, kj_idx):
                cderip[ki, kj] = cderi_k[ki]
    return cderi, cderip

def _weighted_coulG_LR(cell, Gv, omega, kws, kpt=np.zeros(3)):
    coulG = get_coulG(cell, kpt, exx=False, Gv=Gv, omega=abs(omega))
    if is_zero(kpt):
        assert Gv[0].dot(Gv[0]) == 0
        coulG[0] -= np.pi / omega**2
    coulG *= kws
    return asarray(coulG)

def _weighted_coulG_kpts(cell, mesh, omega, rsdf_omega, kpts=None):
    # _weighted_coulG_LR for multiple k-points.
    Gv, Gvbase, kws = cell.get_Gv_weights(mesh)
    ngrids = len(Gv)
    assert Gv[0].dot(Gv[0]) == 0
    if kpts is None:
        Gk = asarray(Gv)
        nkpts = 1
    else:
        kpts = _as_kpts_array(kpts).reshape(-1, 3)
        Gk = asarray((Gv + kpts[:,None]).reshape(-1, 3))
        # To ensure the symmetry between conjugated k-points, it is important to
        # wrap around the high-freq Gv.
        Gk = _Gv_wrap_around(cell, Gk, cp.zeros(3), mesh)
        nkpts = len(kpts)
    coulG = get_coulG(cell, Gv=Gk, omega=rsdf_omega).reshape(nkpts, ngrids)
    if omega != 0:
        coulG -= get_coulG(cell, Gv=Gk, omega=omega).reshape(nkpts, ngrids)
    # Remove the G=0 component for sr_int3c2e as it is evaluated in the real space
    coulG[0,0] -= np.pi / rsdf_omega**2
    coulG *= kws
    return coulG

def decompose_j2c(j2c, prefer_ed=PREFER_ED, linear_dep_threshold=LINEAR_DEP_THR):
    if not prefer_ed:
        try:
            return cholesky_decomposed_metric(j2c)
        except LinearDepencyError:
            # Restore to ED if the j2c metric is found to be linearly dependent
            pass
    return eigenvalue_decomposed_metric(j2c, linear_dep_threshold)

def cholesky_decomposed_metric(j2c):
    '''Return L for j2c = L L^T'''
    j2c_negative = None
    j2ctag = 'CD'
    # cupy.linalg.cholesky does not check positive-definite: it returns nan
    # with cuSOLVER and a partial factor with rocSOLVER, silently. cholesky
    # checks potrf's info instead.
    j2c = cp.asarray(j2c, order='C')
    try:
        j2c = cholesky(j2c)
    except (ValueError, LinAlgError):
        # dpnp raises LinAlgError (a ValueError) on non-PD input
        raise LinearDepencyError('j2c is not positive definite') from None
    return j2c, j2c_negative, j2ctag

def eigenvalue_decomposed_metric(j2c, linear_dep_threshold=LINEAR_DEP_THR):
    j2c = cp.asarray(j2c, order='C')
    w, v = eigh_std(j2c)
    mask = w > linear_dep_threshold
    # Note this implementation is different to the one in PySCF-2.10. In PySCf,
    # j2c at a wrong k-point is passed to this function. v.conj() is called.
    v1 = v[:,mask]
    v1 *= w[mask]**-.5
    j2c = v1
    # linear_dep_threshold for negative eigenvalues are too tight. Small errors
    # in 2c2e metric would lead to small negative eigenvalues. They can be
    # safely filtered.
    #idx = cp.where(w < -linear_dep_threshold)[0]
    idx = cp.where(w < -1e-4)[0]
    j2c_negative = None
    if len(idx) > 0:
        j2c_negative = (v[:,idx] * (-w[idx])**-.5)
    j2ctag = 'ED'
    return j2c, j2c_negative, j2ctag

def _get_2c2e(auxcell, uniq_kpts, omega, rsdf_omega, bvkmesh=None):
    # Compute SR Coulomb 2c2e
    if uniq_kpts is not None:
        uniq_kpts = _as_kpts_array(uniq_kpts)
        assert uniq_kpts.ndim == 2
    j2c = sr_int2c2e(auxcell, rsdf_omega, kpts=uniq_kpts, bvkmesh=bvkmesh)
    j2c = cp.asarray(j2c)

    with_long_range = omega < rsdf_omega
    # This is identical to _weighted_coulG_kpts with mesh=[1]*3 below
    #if not with_long_range:
    #    assert auxcell.dimension == 3
    #    from pyscf.pbc.df.rsdf_builder import _gaussian_int
    #    # Add G=0 contribution
    #    g0_fac = np.pi / rsdf_omega**2 / auxcell.vol
    #    # gaussian integral \int g(r) dr^3
    #    aux_chg = asarray(_gaussian_int(auxcell))
    #    sr_g0 = g0_fac * aux_chg[:,None] * aux_chg
    #    if uniq_kpts is None:
    #        j2c -= sr_g0
    #    else:
    #        gamma_point_idx = member(np.zeros(3), uniq_kpts)
    #        if len(gamma_point_idx) > 0:
    #            j2c[gamma_point_idx[0]] -= sr_g0
    #    return j2c

    # Compute LR Coulomb 2c2e
    precision = auxcell.precision * 1e-6
    ke_cutoff = estimate_ke_cutoff_for_omega(auxcell, rsdf_omega, precision)
    if with_long_range:
        mesh = auxcell.cutoff_to_mesh(ke_cutoff)
    else:
        assert auxcell.dimension == 3
        mesh = [1] * 3
    logger.debug(auxcell, 'Set 2c2e integrals precision %g, mesh %s', precision, mesh)

    coulG = _weighted_coulG_kpts(auxcell, mesh, omega, rsdf_omega, uniq_kpts)
    Gv = auxcell.get_Gv(mesh)
    ngrids = Gv.shape[0]
    naux = auxcell.nao
    mem_free = get_avail_mem(exclude_memory_pool=True)
    mem = mem_free - naux**2 * 16
    mem *= .5 # the temporary .conj() consumes another half mem
    blksize = int(mem//(16*naux*2))
    logger.debug2(auxcell, 'max_memory %s (MB)  blocksize %s', mem_free, blksize)

    if uniq_kpts is None:
        for p0, p1 in lib.prange(0, ngrids, blksize):
            auxG = ft_ao.ft_ao(auxcell, Gv[p0:p1], sort_output=True)
            auxG_conj = auxG.conj()
            auxG_conj *= coulG[0,p0:p1,None]
            j2c += auxG_conj.T.dot(auxG).real
            auxG = auxG_conj = None
    else:
        for k, kpt in enumerate(uniq_kpts):
            is_gamma_point = is_zero(kpt)
            for p0, p1 in lib.prange(0, ngrids, blksize):
                auxG = ft_ao.ft_ao(auxcell, Gv[p0:p1], kpt=kpt, sort_output=True)
                auxG_conj = auxG.conj()
                auxG_conj *= coulG[k,p0:p1,None]
                v = auxG_conj.T.dot(auxG)
                if is_gamma_point:
                    v = v.real
                j2c[k] += v
                auxG = auxG_conj = v = None
    return j2c

def _guess_omega(cell, bvkmesh=None):
    '''Guess optimal omega parameter for int3c2e'''
    #cell_exps, cs = extract_pgto_params(cell, 'diffuse')
    #omega = cell_exps.min()**.5
    omega = 0.4
    # SR cost ~= nkpts * naux * npairs * sparsity_factor
    # LR cost ~= nkpts * naux*nGv*npairs
    # sparsity_factor depends on nkpts and omega, reduced omega leads to
    # small sparsity_factor.
    ke_cutoff = estimate_ke_cutoff_for_omega(cell, omega)
    mesh = cell.cutoff_to_mesh(ke_cutoff)
    nGv = np.prod(mesh)
    if bvkmesh is None or np.prod(bvkmesh) == 1:
        if nGv > 2000:
            # Scale ke_cutoff to produce roughly ~3000 Gv points
            ke_cutoff *= (2e3/nGv)**(2./3)
            omega = estimate_omega_for_ke_cutoff(cell, ke_cutoff)
    else:
        if nGv > 1500:
            # Scale ke_cutoff to produce roughly ~2000 Gv points
            ke_cutoff *= (1.0e3/nGv)**(2./3)
            omega = estimate_omega_for_ke_cutoff(cell, ke_cutoff)
    return omega

def _recontract_dd_cderi(target, j3c, inp_idx, offsets, coef, pair_start=0):
    """Accumulate a DD primitive-pair slice into host or device CDERI."""
    if isinstance(target, cp.ndarray):
        # DD slices may contribute to the same output pairs. Gather
        # only this slice into a temporary, then add it to CDERI.
        rows = np.repeat(np.arange(len(offsets)-1), np.diff(offsets))
        keep = (inp_idx >= pair_start) & (inp_idx < pair_start+j3c.shape[0])
        rows, counts = np.unique(rows[keep], return_counts=True)
        local_offsets = np.append(0, np.cumsum(counts)).astype(np.int32)
        indices = cp.asarray(inp_idx[keep]-pair_start)
        weights = cp.asarray(coef[keep])
        gathered = cp.empty((len(rows), j3c.shape[1]), dtype=j3c.dtype)
        int3c2e._recontract_cderi_gpu(
            gathered, j3c, indices, cp.asarray(local_offsets), weights)
        transpose_add(gathered, target, cp.asarray(rows, dtype=np.int32))
        return target
    return int3c2e._recontract_cderi_cpu(
        target, j3c, inp_idx, offsets, coef, pair_start)

def _append_dd_cderi(opt, cderi, cd_j2c_cache, omega, recontract, kpts=None):
    """Recontract real or complex DD integrals in bounded pair/G batches."""
    dd_ft_opt = opt.dd_ft_opt
    cell = opt.cell

    real_output = kpts is None
    kpts, _ = _normalize_kpts(opt.cell, kpts)
    kpts = kpts.kpts
    if real_output:
        dtype = np.float64
    else:
        dtype = np.complex128

    Gv, _, weights = cell.get_Gv_weights(opt.mesh)
    naux_cart = cd_j2c_cache[0].shape[0]
    naux_max = max(x.shape[1] for x in cd_j2c_cache)
    itemsize = np.dtype(dtype).itemsize
    mem_free = int(get_avail_mem(exclude_memory_pool=True) * .8)

    # Caching transformed auxiliary functions avoids repeating their FT and
    # metric contraction for every pair batch. Fall back to recomputing them
    # when the complete cache does not fit in the bounded memory budget.
    aux_cache_size = len(Gv) * naux_max * np.dtype(np.complex128).itemsize # fourier needs complex128
    cache_auxG = aux_cache_size < mem_free
    reserved = aux_cache_size if cache_auxG else 0
    batch_size = max(1, (mem_free - reserved) //
                     (4 * itemsize * naux_max)) # max 25% occupy memory
    eval_ft, pair_offsets = dd_ft_opt.ft_evaluator(
        batch_size=batch_size, cart=cell.cell.cart,
        original_ao_order=False)
    max_pair_size = int(np.diff(pair_offsets).max(initial=0))
    if max_pair_size == 0:
        return

    # FT batch boundaries follow whole kernel blocks. Recheck memory after
    # creating the evaluator, then budget its actual pair block size and a
    # second j3c-sized contraction temporary.
    mem_free = int(get_avail_mem(exclude_memory_pool=True) * .8)
    j3c_size = max_pair_size * naux_max
    if cache_auxG and len(pair_offsets) == 2:
        cache_auxG = False
        reserved = 0
    work_mem = mem_free - reserved
    Gblksize = min(len(Gv), (work_mem - 2*j3c_size*itemsize) // # 2 for possible contract occupy mem
                   (16 * (max_pair_size + 2*naux_cart + naux_max)))
    # 16 * Gblksize * max_pair_size: for pair
    # 32 * Gblksize * naux_cart: for aux
    # 16 * Gblksize * naux_max: after fourier transform, output
    if Gblksize < 1 and cache_auxG:
        cache_auxG = False
        work_mem = mem_free
        Gblksize = min(len(Gv), (work_mem - 2*j3c_size*itemsize) //
                       (16 * (max_pair_size + 2*naux_cart + naux_max)))
    if Gblksize < 1:
        raise RuntimeError('Insufficient GPU memory for diffuse-pair integrals')

    logger.debug(cell, 'DD pairs = %d, pair batches = %d, max_pair_size = %d, '
                 'Gblksize = %d, cache_auxG = %s', pair_offsets[-1],
                 len(pair_offsets)-1, max_pair_size, Gblksize, cache_auxG)
    j3c_buf = cp.empty(j3c_size, dtype=dtype)
    ft_buf = cp.empty(max_pair_size*Gblksize, dtype=np.complex128)
    stream = cp.cuda.get_current_stream()
    host_output = any(not isinstance(x, cp.ndarray) for x in cderi.values())

    for (kp, target), coeff, q in zip(cderi.items(), cd_j2c_cache, kpts):
        if not isinstance(target, cp.ndarray):
            target = mapped_view(target)
        coulG = get_coulG(cell, k=q, Gv=Gv, omega=-omega, wrap_around=True)
        coulG *= weights
        coeff = asarray(coeff)
        naux = coeff.shape[1]
        auxG_cache = None
        if cache_auxG:
            auxG_cache = []
            for g0, g1 in lib.prange(0, len(Gv), Gblksize):
                auxG = ft_ao.ft_ao(opt.auxcell, Gv[g0:g1] + q).T
                auxG *= cp.asarray(coulG[g0:g1])
                if not real_output:
                    auxG.imag *= -1
                auxG_cache.append(coeff.T.dot(auxG))
                auxG = None

        for batch_id, (p0, p1) in enumerate(zip(pair_offsets[:-1], pair_offsets[1:])):
            pair_size = p1 - p0
            j3c = ndarray((pair_size, naux), dtype=dtype, buffer=j3c_buf)
            j3c.fill(0.)
            for g_id, (g0, g1) in enumerate(lib.prange(0, len(Gv), Gblksize)):
                Gk = Gv[g0:g1] + q
                pqG = eval_ft(Gk, batch_id, out=ft_buf)
                if auxG_cache is not None:
                    auxG = auxG_cache[g_id]
                else:
                    auxG = ft_ao.ft_ao(opt.auxcell, Gk).T
                    auxG *= cp.asarray(coulG[g0:g1])
                    if not real_output:
                        auxG.imag *= -1
                    auxG = coeff.T.dot(auxG)
                if real_output:
                    contract('pG,rG->pr', pqG.view(np.float64),
                             auxG.view(np.float64), beta=1., out=j3c)
                else:
                    contract('pG,rG->pr', pqG, auxG, beta=1., out=j3c)
                if auxG_cache is None:
                    auxG = None

            recontract(-1, target, j3c, pair_start=p0)

    if host_output:
        # Make mapped writes visible before CPU consumers access CDERI.
        stream.synchronize()

def compressed_cderi_gamma_point(cell, auxcell, omega=None,
                                 linear_dep_threshold=LINEAR_DEP_THR,
                                 exclude_dd=False, int3c2e_opt=None):
    bvkmesh = np.array([1, 1, 1])
    return compressed_cderi_j_only(
        cell, auxcell, bvkmesh, omega, linear_dep_threshold, exclude_dd, int3c2e_opt)

def compressed_cderi_j_only(cell, auxcell, bvkmesh, omega=None,
                            linear_dep_threshold=LINEAR_DEP_THR,
                            exclude_dd=False, int3c2e_opt=None):
    assert bvkmesh is not None
    log = logger.new_logger(cell)
    t0 = t1 = log.init_timer()

    if omega is None:
        omega = 0
    else:
        omega = abs(omega)
    bvk_ncells = int(np.prod(bvkmesh))
    if int3c2e_opt is None:
        rsdf_omega = max(omega, _guess_omega(cell, bvkmesh))
        contraction_group_size = int((get_avail_mem()*.25 /
                                      (bvk_ncells * auxcell.nao * 8 * 3))**.5)
        int3c2e_opt = SRInt3c2eOpt(
            cell, auxcell, omega=rsdf_omega, bvkmesh=bvkmesh).build(
                separate_dd=True, contraction_group_size=contraction_group_size)

    cell = int3c2e_opt.cell
    auxcell = int3c2e_opt.auxcell
    rsdf_omega = int3c2e_opt.omega
    log.debug('omega = %g, rsdf_builder omega = %g', omega, rsdf_omega)

    log.debug('Generate auxcell 2c2e integrals. naux=%d', auxcell.nao)
    cd_j2c_cache, negative_metric_size = _precontract_j2c_aux_coeff(
        auxcell, None, omega, rsdf_omega, linear_dep_threshold)
    naux_cart, naux = cd_j2c_cache[0].shape

    is_gamma_point = bvkmesh is None or bvk_ncells == 1

    with_long_range = omega < rsdf_omega
    if with_long_range:
        mesh = int3c2e_opt.mesh
    else:
        assert cell.dimension == 3
        mesh = [1] * 3
    log.debug('mesh = %s', mesh)
    coulG = _weighted_coulG_kpts(auxcell, mesh, omega, rsdf_omega)
    Gv = cell.get_Gv(mesh)
    ngrids = len(Gv)

    n_compact_pairs = int3c2e_opt.get_n_compact_pairs()
    mem_free = get_avail_mem(exclude_memory_pool=True)
    mem_free -= cd_j2c_cache[0].nbytes # cd_j2c_cache
    mem_free -= ngrids * naux * 16 # auxG_cache
    # To ensure tasks consistently distributed to each processor, the same batch
    # size should be used for int3c2e_evaluator for each processor.
    # Estimate one reduced SR input, recontracted SR, and final output,
    pair_unit_size = 2*naux_cart + naux
    batch_size = min(n_compact_pairs+1, int(mem_free*0.4) // (8 * pair_unit_size))
    log.debug('Avail GPU mem = %.6g GB. batch_size = %d', mem_free*1e-9, batch_size)
    if batch_size < 1:
        raise RuntimeError('Insufficient GPU memory')

    cart = cell.cell.cart
    context_device = cp.cuda.device.get_device_id()
    context = int3c2e_opt.int3c2e_evaluator(ao_pair_batch_size=batch_size, cart=cart)
    bas_ij_batches = context[1]

    with_dd = not exclude_dd and int3c2e_opt.dd_ft_opt is not None
    metadata_batches = list(bas_ij_batches)
    if with_dd:
        metadata_batches.append(cell.aggregate_shl_pairs(
            int3c2e_opt.dd_ft_opt.bas_ij_cache, ft_ao.ft_ao_scheme()[0]))
    params, pair_addresses = int3c2e._pair_recontraction_info(
        cell, metadata_batches, cart, bvk_ncells)

    # Compact batches own disjoint, contiguous output columns. DD may also
    # contribute to these columns and retains global output-pair offsets.
    pair_slices = []
    column_end = 0
    for _, offsets, _ in params[:len(bas_ij_batches)]:
        active = np.flatnonzero(np.diff(offsets))
        if active.size:
            q0, q1 = int(active[0]), int(active[-1])+1
            assert q0 == column_end
            column_end = q1
        else:
            q0 = q1 = column_end
        pair_slices.append((q0, q1))
    max_contracted_pairs = max((q1-q0 for q0, q1 in pair_slices), default=0)

    # Primitive diagonal blocks were half-weighted before contraction.
    # No additional contracted-diagonal correction is needed by J contractions.
    diag = np.empty(0, dtype=np.int32)
    cderi_idx = cp.asarray(pair_addresses, dtype=np.int32), diag
    nao_pairs = len(pair_addresses)
    log.debug('nao_pairs = %d, n_compact_pairs = %d', nao_pairs, n_compact_pairs)

    ao_pair_counts = int3c2e._count_ao_pairs(cell, bas_ij_batches, cart, bvk_ncells)
    max_pair_size = int(max(ao_pair_counts, default=0))
    cderi_size = naux*nao_pairs*8
    cderi_on_gpu = (multi_gpu.num_devices == 1 and
                    cderi_size <= get_avail_mem(exclude_memory_pool=True)*.6)
    if cderi_on_gpu:
        mem_free -= cderi_size
    log.info('Requires %.6g GB %s memory', cderi_size*1e-9,
             'GPU' if cderi_on_gpu else 'mapped host')

    def allocate_cderi():
        if cderi_on_gpu:
            with cp.cuda.Device(context_device):
                out = cp.zeros((naux, nao_pairs))
                # Workers use other streams; publish only after initialization.
                cp.cuda.get_current_stream().synchronize()
                return out
        out = empty_mapped((naux, nao_pairs))
        zero_fill(out)
        return out

    tasks = iter(range(len(ao_pair_counts)))
    def proc():
        device_id = cp.cuda.device.get_device_id()
        t1 = log.init_timer()

        local_context = context
        if device_id != context_device:
            local_context = int3c2e_opt.int3c2e_evaluator(
                ao_pair_batch_size=batch_size, cart=cart)
        eval_j3c, bas_ij_batches, _ = local_context

        shl_pair_batches = len(ao_pair_counts)
        aux_coeff = cp.asarray(cd_j2c_cache[0])

        ft_opt = ft_ao.FTOpt.from_intopt(int3c2e_opt)
        eval_ft, _ = ft_opt.ft_evaluator(
            cart=cart, original_ao_order=False, bas_ij_batches=bas_ij_batches)

        log.debug1('cache auxG')
        auxG = aux_coeff.T.dot(ft_ao.ft_ao(auxcell, Gv).T)
        auxG *= cp.asarray(coulG[0])

        # Budget the reduced SR input, recontracted SR and final output.
        avail_mem = int(mem_free*.7)
        avail_mem -= max_pair_size*naux_cart*8
        avail_mem -= max_contracted_pairs*(naux_cart+naux)*8
        Gblksize = min(ngrids, int(avail_mem //
                        (16*(max_pair_size+max_contracted_pairs+naux*2))))
        if Gblksize <= 0:
            raise RuntimeError('Insufficient GPU memory')
        log.debug1('ngrids = %d Gblksize = %d naux=%d max_pair_size=%d',
                   ngrids, Gblksize, naux, max_pair_size)
        pair_buf = cp.empty(max(max_pair_size*naux_cart*bvk_ncells,
                                2*max_pair_size*Gblksize))
        contracted_buf = cp.empty(max(naux_cart*max_contracted_pairs,
                                      2*Gblksize*max_contracted_pairs))
        output_buf = cp.empty(naux*max_contracted_pairs)
        cderi = cderi_future.result()
        if not cderi_on_gpu:
            cderi = mapped_view(cderi)
        for batch_id in tasks:
            q0, q1 = pair_slices[batch_id]
            log.debug1('batch %d/%d', batch_id+1, shl_pair_batches)
            inp_idx, offsets, coef = params[batch_id]
            ncolumns = q1-q0
            offsets = offsets[q0:q1+1]
            inp_idx, offsets, coef = (cp.asarray(x) for x in (inp_idx, offsets, coef))
            j3c = eval_j3c(shl_pair_batch_id=batch_id, out=pair_buf)
            if is_gamma_point:
                j3c = j3c[:,0,:]
            else:
                j3c = j3c.sum(axis=1)
            sr = ndarray((ncolumns, naux_cart), buffer=contracted_buf)
            int3c2e._recontract_cderi_gpu(sr, j3c, inp_idx, offsets, coef)
            j3c = None
            target = ndarray((ncolumns, naux), buffer=output_buf)
            sr.dot(aux_coeff, out=target)
            t1 = log.timer_debug1(f'sr int3c2e on Device {device_id}', *t1)

            # This LR contraction must run even for SR-only integrals (omega == rsdf_omega).
            # In that case, only G=0 remains, and its correction removes the
            # zero mode included in the real-space SR integrals.
            for p0, p1 in lib.prange(0, ngrids, Gblksize):
                pqG = eval_ft(Gv[p0:p1], batch_id, out=pair_buf)
                # \sum_G coulG * ints(ij * exp(-i G * r)) * ints(P * exp(i G * r))
                # = \sum_G FT(ij, G) conj(FT(aux, G)) , where aux
                # functions |P> are assumed to be real
                pqG_contracted = ndarray((ncolumns, 2*(p1-p0)), buffer=contracted_buf)
                int3c2e._recontract_cderi_gpu(
                    pqG_contracted, pqG.view(np.float64), inp_idx, offsets, coef)
                # Real/imaginary components give Re[FT(ij,G) conj(FT(P,G))].
                contract('pG,rG->pr', pqG_contracted,
                         auxG[:,p0:p1].view(np.float64), beta=1, out=target)
            t1 = log.timer_debug1(f'ft_ao and lr int3c2e on Device {device_id}', *t1)
            transpose_copy(target, cderi[:,q0:q1])
            t1 = log.timer_debug1(f'store int3c2e on Device {device_id}', *t1)

    with ThreadPoolExecutor(max_workers=1) as allocator:
        cderi_future = allocator.submit(allocate_cderi)
        if n_compact_pairs > 0:
            multi_gpu.run(proc, non_blocking=True)
            multi_gpu.synchronize()
        cderi = {0: cderi_future.result()}

    if with_dd:
        t1 = log.timer_debug1('compact part of GDF tensor', *t0)
        def recontract(batch_id, target, j3c, pair_start=0):
            inp_idx, offsets, coef = params[batch_id]
            return _recontract_dd_cderi(
                target, j3c, inp_idx, offsets, coef, pair_start)
        _append_dd_cderi(
            int3c2e_opt, cderi, cd_j2c_cache, omega, recontract)
        t1 = log.timer_debug1('diffuse part of GDF tensor', *t1)

    cderip = None
    if negative_metric_size:
        cderip = {}
        for k, nauxp in negative_metric_size.items():
            # For low-dimensional systems, CDERI has negative eigenvectors
            cderip[k] = cderi[k][-nauxp:]
            cderi [k] = cderi[k][:-nauxp]
    t1 = log.timer_debug1('build cderi', *t1)
    return cderi, cderip, cderi_idx

def compressed_cderi_kk(cell, auxcell, kpts, bvkmesh=None, omega=None,
                        linear_dep_threshold=LINEAR_DEP_THR, exclude_dd=False,
                        int3c2e_opt=None):
    log = logger.new_logger(cell)
    t0 = log.init_timer()

    kpts, _ = _normalize_kpts(cell, kpts)
    kpts = kpts.kpts
    if bvkmesh is None:
        bvkmesh = kpts_to_bvkmesh(cell, kpts, rcut=cell.rcut+10)
    bvk_ncells = int(np.prod(bvkmesh))
    kmesh, with_gamma_point = _get_kmesh(cell, kpts, bvkmesh)
    assert kmesh is not None, "A complete MP mesh in cell.make_kpts ordering is required"
    kpt_iters = list(kk_adapted_iter(kmesh, with_gamma_point))
    # transfer mesh (q = kj - ki) must include gamma point.
    qmesh = kmesh
    qpts = _as_kpts_array(cell.make_kpts(qmesh, with_gamma_point=True))
    uniq_qpts = qpts[[x[0] for x in kpt_iters]]
    nqpts = len(uniq_qpts)

    if omega is None:
        omega = 0
    else:
        omega = abs(omega)
    if int3c2e_opt is None:
        rsdf_omega = max(omega, _guess_omega(cell, bvkmesh))
        contraction_group_size = int((get_avail_mem()*.25 /
                                      (bvk_ncells * auxcell.nao * 8 * (2*nqpts+5)))**.5)
        int3c2e_opt = SRInt3c2eOpt(
            cell, auxcell, omega=rsdf_omega, bvkmesh=bvkmesh).build(
                separate_dd=True, contraction_group_size=contraction_group_size)

    cell = int3c2e_opt.cell
    auxcell = int3c2e_opt.auxcell
    rsdf_omega = int3c2e_opt.omega
    log.debug('omega = %g, rsdf_builder omega = %g', omega, rsdf_omega)
    log.debug('Generate auxcell 2c2e integrals. naux=%d', auxcell.nao)

    cd_j2c_cache, negative_metric_size = _precontract_j2c_aux_coeff(
        auxcell, qpts, omega, rsdf_omega, linear_dep_threshold, qmesh)
    naux_cart = cd_j2c_cache[0].shape[0]
    naux_max = max(x.shape[1] for x in cd_j2c_cache)
    n_compact_pairs = int3c2e_opt.get_n_compact_pairs()
    log.debug1('n_compact_pairs = %d', n_compact_pairs)

    with_long_range = omega < rsdf_omega
    if with_long_range:
        mesh = int3c2e_opt.mesh
    else:
        assert cell.dimension == 3
        mesh = [1] * 3
    log.debug('mesh = %s', mesh)
    coulG = _weighted_coulG_kpts(auxcell, mesh, omega, rsdf_omega, uniq_qpts)
    Gv = cell.get_Gv(mesh)
    ngrids = len(Gv)

    mem_free = get_avail_mem(exclude_memory_pool=True)
    mem_free -= cd_j2c_cache[0].nbytes * nqpts # cd_j2c_cache
    mem_free -= ngrids * naux_cart * 16 * nqpts # auxG_conj
    # To ensure tasks consistently distributed to each processor, the same batch
    # size should be used for int3c2e_evaluator for each processor.
    pair_bytes = 8*naux_cart + 16*((nqpts+1)*naux_cart + naux_max)
    batch_size = min(n_compact_pairs+1, int(mem_free*0.4)//pair_bytes)
    log.debug('Avail GPU mem = %s GB. batch_size = %d', mem_free*1e-9, batch_size)
    if batch_size < 1:
        raise RuntimeError('Insufficient GPU memory')

    cart = cell.cell.cart
    context_device = cp.cuda.device.get_device_id()
    context = int3c2e_opt.int3c2e_evaluator(ao_pair_batch_size=batch_size, cart=cart)
    bas_ij_batches = context[1]

    with_dd = not exclude_dd and int3c2e_opt.dd_ft_opt is not None
    metadata_batches = list(bas_ij_batches)
    if with_dd:
        metadata_batches.append(cell.aggregate_shl_pairs(
            int3c2e_opt.dd_ft_opt.bas_ij_cache, ft_ao.ft_ao_scheme()[0]))
    params, pair_addresses = int3c2e._pair_recontraction_info(
        cell, metadata_batches, cart, bvk_ncells)
    pair_slices = []
    column_end = 0
    for _, offsets, _ in params[:len(bas_ij_batches)]:
        active = np.flatnonzero(np.diff(offsets))
        if active.size:
            q0, q1 = int(active[0]), int(active[-1])+1
            assert q0 == column_end
            column_end = q1
        else:
            q0 = q1 = column_end
        pair_slices.append((q0, q1))
    max_contracted_pairs = max((q1-q0 for q0, q1 in pair_slices), default=0)

    # Primitive diagonal blocks were half-weighted before contraction.
    # No additional contracted-diagonal correction is needed by J contractions.
    diag = np.empty(0, dtype=np.int32)
    cderi_idx = cp.asarray(pair_addresses, dtype=np.int32), cp.asarray(diag, dtype=np.int32)
    nao_pairs = len(pair_addresses)
    ao_pair_counts = int3c2e._count_ao_pairs(cell, bas_ij_batches, cart, bvk_ncells)
    max_pair_size = int(ao_pair_counts.max(initial=0))
    log.debug('nao_pairs = %d, n_compact_pairs = %d, max_pair_size = %d',
              nao_pairs, n_compact_pairs, max_pair_size)

    cderi_size = sum(x.shape[1] for x in cd_j2c_cache)*nao_pairs*16
    cderi_on_gpu = (multi_gpu.num_devices == 1 and
                    cderi_size <= get_avail_mem(exclude_memory_pool=True)*.6)
    if cderi_on_gpu:
        mem_free -= cderi_size
    log.info('Requires %.6g GB %s memory', cderi_size*1e-9,
             'GPU' if cderi_on_gpu else 'mapped host')

    def allocate_cderi(naux):
        if cderi_on_gpu:
            with cp.cuda.Device(context_device):
                out = cp.zeros((naux, nao_pairs), dtype=np.complex128)
                cp.cuda.get_current_stream().synchronize()
                return out
        out = empty_mapped((naux, nao_pairs), dtype=np.complex128)
        zero_fill(out)
        return out

    tasks = iter(range(len(ao_pair_counts)))
    def proc():
        device_id = cp.cuda.device.get_device_id()
        t1 = log.init_timer()

        local_context = context
        if device_id != context_device:
            local_context = int3c2e_opt.int3c2e_evaluator(
                ao_pair_batch_size=batch_size, cart=cart)
        eval_j3c, bas_ij_batches, _ = local_context
        shl_pair_batches = len(bas_ij_batches)

        expLk_conj = cp.exp(-1j*cp.asarray(int3c2e_opt.bvkmesh_Ls.dot(uniq_qpts.T)))
        expLk_conjz = expLk_conj.view(np.float64).reshape(bvk_ncells,nqpts,2)
        expLk_conj = None

        ft_opt = ft_ao.FTOpt.from_intopt(int3c2e_opt)
        eval_ft, _ = ft_opt.ft_evaluator(
            cart=cell.cell.cart, original_ao_order=False, bas_ij_batches=bas_ij_batches)

        log.debug1('cache transformed auxG')
        aux_coeffs = [cp.asarray(x, dtype=np.complex128) for x in cd_j2c_cache]
        auxG_cache = []
        for j2c_idx, q in enumerate(uniq_qpts):
            auxG = ft_ao.ft_ao(auxcell, Gv + q).T
            # Note: in the case of ft_ao, auxG[kp].conj() != auxG[kp_conj]
            # auxG_conj at -(kj-ki) = conj(kp)
            #:auxG_conj = auxG.conj()
            auxG = aux_coeffs[j2c_idx].T.dot(auxG.conj())
            auxG *= cp.asarray(coulG[j2c_idx])
            auxG_cache.append(auxG)
        auxG = None

        avail_mem = int(mem_free*.7)
        avail_mem -= max_pair_size*naux_cart*(8+nqpts*16)
        avail_mem -= max_contracted_pairs*(naux_cart+naux_max)*16
        Gblksize = min(ngrids, int(avail_mem //
                       (16*(max_pair_size+max_contracted_pairs+2*naux_max))))
        if Gblksize <= 0:
            raise RuntimeError('Insufficient GPU memory')
        log.debug1('ngrids = %d Gblksize = %d naux=%d max_pair_size=%d',
                   ngrids, Gblksize, naux_max, max_pair_size)
        # Preserve the image-transformed SR integrals while processing each q.
        sr_k_buf = cp.empty(nqpts*max_pair_size*naux_cart, dtype=np.complex128)
        pair_buf = cp.empty(max(max_pair_size*naux_cart*bvk_ncells,
                               2*max_pair_size*Gblksize))
        contracted_buf = cp.empty(max_contracted_pairs*max(naux_cart, Gblksize),
                                  dtype=np.complex128)
        output_buf = cp.empty(max_contracted_pairs*naux_max, dtype=np.complex128)
        outputs = {kp: future.result() for kp, future in cderi_futures.items()}
        if not cderi_on_gpu:
            outputs = {kp: mapped_view(out) for kp, out in outputs.items()}
        for batch_id in tasks:
            log.debug1('batch %d/%d', batch_id+1, shl_pair_batches)
            q0, q1 = pair_slices[batch_id]
            ncolumns = q1-q0
            inp_idx, offsets, coef = params[batch_id]
            inp_idx, offsets, coef = (
                cp.asarray(x) for x in (inp_idx, offsets[q0:q1+1], coef))
            j3c = eval_j3c(shl_pair_batch_id=batch_id, out=pair_buf)
            if j3c.size == 0:
                continue
            pair_size = j3c.shape[0]
            sr_k = ndarray((nqpts, pair_size, naux_cart, 2), buffer=sr_k_buf)
            contract('pLr,LKz->Kprz', j3c, expLk_conjz, out=sr_k)
            sr_k = sr_k.view(np.complex128)[:,:,:,0]
            j3c = None
            t1 = log.timer_debug1(f'sr int3c2e on Device {device_id}', *t1)

            for j2c_idx, (kp, _, _, _) in enumerate(kpt_iters):
                aux_coeff = aux_coeffs[j2c_idx]
                naux = aux_coeff.shape[1]
                sr = ndarray((ncolumns, naux_cart), dtype=np.complex128,
                             buffer=contracted_buf)
                int3c2e._recontract_cderi_gpu(
                    sr, sr_k[j2c_idx], inp_idx, offsets, coef)
                target = ndarray((ncolumns, naux), dtype=np.complex128,
                                 buffer=output_buf)
                sr.dot(aux_coeff, out=target)
                # Retain the zero-mode correction for SR-only integrals.
                for p0, p1 in lib.prange(0, ngrids, Gblksize):
                    pqG = eval_ft(Gv[p0:p1] + qpts[kp], batch_id, out=pair_buf)
                    pqG_contracted = ndarray((ncolumns, p1-p0), dtype=np.complex128,
                                             buffer=contracted_buf)
                    int3c2e._recontract_cderi_gpu(
                        pqG_contracted, pqG, inp_idx, offsets, coef)
                    contract('pG,rG->pr', pqG_contracted,
                             auxG_cache[j2c_idx][:,p0:p1], beta=1., out=target)
                transpose_copy(target, outputs[kp][:,q0:q1])
            t1 = log.timer_debug1(f'lr int3c2e and store int3c2e on Device {device_id}', *t1)

    with ThreadPoolExecutor(max_workers=1) as allocator:
        cderi_futures = {
            kp: allocator.submit(allocate_cderi, cd_j2c_cache[j2c_idx].shape[1])
            for j2c_idx, (kp, _, _, _) in enumerate(kpt_iters)
        }
        if n_compact_pairs > 0:
            multi_gpu.run(proc, non_blocking=True)
            multi_gpu.synchronize()
        cderi = {kp: future.result() for kp, future in cderi_futures.items()}
    if with_dd:
        t1 = log.timer_debug1('compact part of GDF tensor', *t0)
        def recontract(batch_id, target, j3c, pair_start=0):
            inp_idx, offsets, coef = params[batch_id]
            return _recontract_dd_cderi(
                target, j3c, inp_idx, offsets, coef, pair_start)
        _append_dd_cderi(int3c2e_opt, cderi, cd_j2c_cache, omega,
                         recontract, uniq_qpts)
        t1 = log.timer_debug1('diffuse part of GDF tensor', *t1)

    cderip = None
    if negative_metric_size:
        cderip = {}
        for j2c_idx, nauxp in negative_metric_size.items():
            kp = kpt_iters[j2c_idx][0]
            cderip[kp] = cderi[kp][-nauxp:]
            cderi [kp] = cderi[kp][:-nauxp]
    log.timer_debug1('build cderi', *t0)
    return cderi, cderip, cderi_idx

def _precontract_j2c_aux_coeff(auxcell, qpts, omega, rsdf_omega,
                               linear_dep_threshold, qmesh=None):
    auxcell = SortedGTO.from_cell(auxcell)
    if qmesh is None: # gamma point
        j2c = _get_2c2e(auxcell, qpts, omega, rsdf_omega, qmesh)
        if j2c.ndim == 2:
            j2c = j2c[None]
    else:
        assert len(qpts) == np.prod(qmesh)
        kpt_iters = list(kk_adapted_iter(qmesh))
        # uniq_qpts corresponds to (kj-ki)
        uniq_qpts = qpts[[x[0] for x in kpt_iters]]
        j2c = _get_2c2e(auxcell, uniq_qpts, omega, rsdf_omega, qmesh)
        # DF metric for self-conjugated k-point should be real
        j2c = [j2c_k.real if kp == kp_conj else j2c_k
               for j2c_k, (kp, kp_conj, _, _) in zip(j2c, kpt_iters)]

    aux_coeff = asarray(auxcell.ctr_coeff)
    prefer_ed = PREFER_ED
    if auxcell.dimension == 2:
        prefer_ed = True
    cd_j2c_cache = []
    negative_metric_size = {}
    for j2c_idx, j2c_k in enumerate(j2c):
        # The three-index tensor to construct is
        # cd_j2c^{-1} aux_cart2sph.T (aux[-(kj-ki)]|i,j)
        # The first two terms (cd_j2c^{-1} and aux_cart2sph.T).T can be
        # precomputed and cached.
        cd_j2c, cd_j2c_negative, j2ctag = decompose_j2c(
            j2c_k, prefer_ed, linear_dep_threshold)

        if cd_j2c_negative is not None:
            # concatenate the ED eigenvectors so that the transformation for the two
            # vectors can be processed together
            assert auxcell.dimension == 2
            cd_j2c = cp.hstack((cd_j2c, cd_j2c_negative))
            negative_metric_size[j2c_idx] = cd_j2c_negative.shape[1]

        if j2ctag == 'ED':
            # For ED, cd_j2c^{-1} ~ (ED_eigenvectors * eigvals^{-.5})^\dagger
            cd_j2c = aux_coeff.dot(cd_j2c.conj())
        else:
            #:cd_j2c = aux_coeff.dot(cp.linalg.inv(cd_j2c.T))
            cd_j2c = solve_triangular(cd_j2c, aux_coeff.T, lower=True).T
        cd_j2c_cache.append(cd_j2c)
    return cd_j2c_cache, negative_metric_size

def unpack_cderi(cderi_compressed, cderi_idx, k_idx, kk_conserv, expLk, nao,
                 axis=0, buf=None, out=None):
    r'''
    Constructs a dense cderi tensor from a partially compressed cderi at a
    specific k-point on the auxiliary dimension. The resulting tensor has the
    shape [Nk, naux, nao, nao]. The first dimension corresponds to the sorted
    kpts for orbital i in (ij|aux).

    Args:
        cderi_compressed :
            Compressed cderi tensor, with shape [naux, npair], where the
            orbital-pair is compressed.
        cderi_idx :
            (pair_addresses, and diag_addresses) for the compressed orbital pairs.
        k_idx (int):
            The index of the k-point = kpt_j - kpt_i
        kk_conserv (ndarray):
            kk = kk_conserv[ki,kj] satisfies qpts[kk] = kpts[kj] - kpts[ki],
            where qpts is the Gamma-containing transfer mesh and G is a reciprocal
            lattice vector.
            This table can be created by k2gamma.double_translation_indices(kmesh)
            (kk_conserv == k_idx) gives all the ki,kj pairs that can produce k_idx.
        axis (int):
            which index to apply the real-space to k-index transformation.
            If axis=0, transform i in (ij|k) with conj(exp(L*k)). If axis=1,
            transform j in (ij|k) with exp(L*k)
    '''
    pair_address, diag_idx = cderi_idx
    naux = cderi_compressed.shape[0]
    nL, nkpts = expLk.shape
    cderi_tril = ndarray((naux, nao*nL*nao), cderi_compressed.dtype, buffer=buf)
    cderi_tril.fill(0.)
    cderi_tril[:,pair_address] = cderi_compressed
    # diagonal blocks are accessed twice
    cderi_tril[:,pair_address[diag_idx]] *= .5
    cderi_tril = cderi_tril.reshape(naux, nao, nL, nao)
    if expLk.size == 1: # gamma point
        out = ndarray((naux,nao,nao), cderi_compressed.dtype, buffer=out)
        out[:] = cderi_tril[:,:,0,:]
        out += cderi_tril[:,:,0,:].transpose(0,2,1)
        return out.reshape(1,naux,nao,nao)

    assert expLk.dtype == np.complex128
    # Searching adapted k indices for (aux|ij)
    if kk_conserv is None:
        ki_idx = kj_idx = slice(None)
    else:
        ki_idx, kj_idx = np.where(kk_conserv == k_idx)
    if axis == 0:
        expLk_i = expLk.conj()
        # Make kpt_j in expLk_j correspond to the sorted kpt_i
        expLk_j = expLk[:,kj_idx]
    else:
        expLk_i = cp.empty_like(expLk)
        expLk_i[:,kj_idx] = expLk.conj()
        expLk_j = expLk
    if cderi_tril.dtype == np.complex128:
        out = ndarray((nkpts,naux,nao,nao), dtype=np.complex128, buffer=out)
        # p and q in (p q+L|r) are real orbitals: (p+L q|r) = (q p+L|r).
        # The k-adpated tensor (pq|r) can be derived by two types of
        # transformations: transforming index q for (p q+L|r) and transforming p
        # for (p+L q |r).
        out = contract('kjLi,LK->Kkij', cderi_tril, expLk_i, out=out)
        out = contract('kiLj,LK->Kkij', cderi_tril, expLk_j, beta=1., out=out)
    else:
        out = ndarray((nkpts,naux,nao,nao,2), dtype=np.float64, buffer=out)
        expLk_iz = expLk_i.view(np.float64).reshape(nL,nkpts,2)
        expLk_jz = expLk_j.view(np.float64).reshape(nL,nkpts,2)
        out = contract('kjLi,LKz->Kkijz', cderi_tril, expLk_iz, out=out)
        out = contract('kiLj,LKz->Kkijz', cderi_tril, expLk_jz, beta=1., out=out)
        out = out.view(np.complex128)[:,:,:,:,0]
    return out

def _symmetrize_cderi(out, ki_idx=None):
    """Add exchanged AO/momentum entries in place without complex conjugation.

    out is contiguous [nkpts, nao, nao, naux]. ki_idx must be an involution;
    None leaves the first index fixed, including independent Gamma matrices.
    """
    assert out.ndim == 4 and out.shape[1] == out.shape[2]
    assert out.flags.c_contiguous
    assert out.dtype in (np.float64, np.complex128)
    nkpts, nao, _, naux = out.shape
    mapping_ptr = ctypes.c_void_p()
    if ki_idx is not None:
        ki_idx = cp.asarray(ki_idx, dtype=np.int32, order='C')
        assert ki_idx.shape == (nkpts,)
        mapping_ptr = ctypes.cast(ki_idx.data.ptr, ctypes.c_void_p)
    # Addition treats the real and imaginary components independently.
    naux *= out.dtype.itemsize // 8
    stream = cp.cuda.get_current_stream()
    err = libpbc.symmetrize_cderi(
        ctypes.cast(out.data.ptr, ctypes.c_void_p), mapping_ptr,
        ctypes.c_int(nkpts), ctypes.c_int(nao), ctypes.c_int(naux),
        ctypes.cast(stream.ptr, ctypes.c_void_p))
    if err != 0:
        raise RuntimeError('symmetrize_cderi kernel failed')
    return out

def _unpack_cderi_v2(cderi_compressed, pair_address, kj_idx, conj_mapping,
                     expLk, nao, axis=0, buf=None, out=None):
    r'''
    Constructs a dense cderi tensor from a partially compressed cderi at a
    specific k-point on the auxiliary dimension. The resulting tensor has the
    shape [Nk, naux, nao, nao]. The first dimension corresponds to the sorted
    kpts for orbital i in (ij|aux). This version does the same thing as
    unpack_cderi in a more efficient way.

    Input contains ordered partial tensors with half-weighted primitive
    diagonal blocks. Complete symmetry by addition after the Fourier transform,
    since both contracted AO orientations may contain independent contributions.

    Args:
        cderi_compressed :
            Compressed cderi tensor, with shape [naux, npair], where the
            orbital-pair is compressed.
        kj_idx (ndarray):
            Indices to sort k-points associated with orbital j.
            These indices are obtained from k-point conservation table
            kk_conserv = k2gamma.double_translation_indices(kmesh).
            This table encodes k-point relationships for (ij|k) 3c2e integrals.
            kk = kk_conserv[ki,kj] satisfies qpts[kk] = kpts[kj] - kpts[ki],
            where qpts is the Gamma-containing transfer mesh and G is a reciprocal
            lattice vector.
            The indices can be extracted via
            ki_idx, kj_idx = np.where(kk_conserv == k_idx)
        conj_mapping (ndarray):
            Orbital k-point indices mapping k to -k modulo reciprocal lattice
            vectors, as returned by pbc.lib.kpts_helper.conj_kpts.
        axis (int):
            which index to apply the real-space to k-index transformation.
            If axis=0, transform i in (ij|k) with conj(exp(L*k)). If axis=1,
            transform j in (ij|k) with exp(L*k)
    '''
    pair_address = cp.asarray(pair_address, dtype=np.int32)
    nao_pairs = len(pair_address)
    naux = cderi_compressed.shape[0]
    nL, nkpts = expLk.shape
    is_gamma_point = expLk.size == 1 and cderi_compressed.dtype == np.float64
    if nao_pairs == 0:
        dtype = np.float64 if is_gamma_point else np.complex128
        out = ndarray((nkpts, nao, nao, naux), dtype=dtype, buffer=out)
        out.fill(0.)
        return out.transpose(0, 3, 1, 2)

    if is_gamma_point:
        buf = out # write to the output directly
    cderi = ndarray((nao*nL*nao, naux), cderi_compressed.dtype, buffer=buf)
    cderi.fill(0.)
    on_host = not isinstance(cderi_compressed, cp.ndarray)
    if cderi_compressed.flags.c_contiguous:
        if cderi_compressed.dtype == np.float64:
            kern = libcupy_helper.decompress_and_transpose
        else:
            kern = libcupy_helper.z_decompress_and_transpose
        if on_host:
            j3c_ptr = cderi_compressed.ctypes
        else:
            j3c_ptr = ctypes.cast(cderi_compressed.data.ptr, ctypes.c_void_p)
        stream = cp.cuda.get_current_stream()
        err = kern(
            ctypes.cast(cderi.data.ptr, ctypes.c_void_p), ctypes.c_int(naux),
            j3c_ptr,
            ctypes.cast(pair_address.data.ptr, ctypes.c_void_p),
            ctypes.c_int(nao_pairs),
            ctypes.c_int(nL*nao),
            ctypes.c_int(0), ctypes.c_int(naux),
            ctypes.c_int(0), ctypes.c_int(on_host),
            ctypes.cast(stream.ptr, ctypes.c_void_p))
        if err != 0:
            raise RuntimeError('decompress_and_transpose kernel failed')
    else:
        assert not on_host
        assert cderi_compressed.flags.f_contiguous
        cderi[pair_address] = cderi_compressed.T
    cderi = cderi.reshape(nao, nL, nao, naux)
    if is_gamma_point:
        _symmetrize_cderi(cderi.reshape(1, nao, nao, naux))
        return cderi.transpose(1,3,0,2)

    assert nkpts == len(conj_mapping)
    assert nkpts == len(kj_idx)
    assert expLk.dtype == np.complex128
    conj_mapping = cp.asarray(conj_mapping, dtype=np.int32)
    if axis == 0:
        # j is reordered so that the corresponding index i is sorted
        expLk_j = expLk[:,kj_idx]
        # index j in out has been transformed to an order corresponding to index
        # i in [0...Nk] order. The original kpt for each transformed j-index is
        # provided by the kj_idx.
        conj_ki_order = conj_mapping[kj_idx]
    else:
        expLk_j = expLk
        conj_ki_order = cp.empty(nkpts, dtype=np.int32)
        # index j in out has been transformed to the order [0...Nk]
        # The associated index i must be reordered to the argsort(kj_idx)
        # The conj_mapping corresponds to conj(expLk) for transforming index i
        conj_ki_order[kj_idx] = conj_mapping # == conj_mapping[ki_idx]

    if cderi.dtype == np.complex128:
        out = ndarray((nkpts,nao,nao,naux), dtype=np.complex128, buffer=out)
        out = contract('iLjk,LK->Kijk', cderi, expLk_j, out=out)
    else:
        out = ndarray((nkpts,nao,nao,naux,2), dtype=np.float64, buffer=out)
        expLkz = expLk_j.view(np.float64).reshape(nL,nkpts,2)
        out = contract('iLjk,LKz->Kijkz', cderi, expLkz, out=out)
        out = out.view(np.complex128)[:,:,:,:,0]

    _symmetrize_cderi(out, conj_ki_order)
    return out.transpose(0,3,1,2)

def get_pp_loc_part1(cell, kpts=None, with_pseudo=True, verbose=None):
    log = logger.new_logger(cell, verbose)

    kpts, is_single_kpt = _normalize_kpts(cell, kpts)
    is_gamma_point = kpts.is_gamma_only()
    kpts = kpts.kpts
    if is_gamma_point:
        bvkmesh = np.ones(3, dtype=int)
    else:
        bvkmesh = kpts_to_bvkmesh(cell, kpts, bound_by_supmol=True)

    # Guess range-separation parameter based on system size
    omega = 0.4
    ke_cutoff = estimate_ke_cutoff_for_omega(cell, omega)
    mesh = cell.cutoff_to_mesh(ke_cutoff)
    nGv = np.prod(mesh)
    ke_cutoff *= (3e3/nGv)**(2./3)
    omega = estimate_omega_for_ke_cutoff(cell, ke_cutoff)
    ke_cutoff = estimate_ke_cutoff_for_omega(cell, omega)
    mesh = cell.cutoff_to_mesh(ke_cutoff)
    mesh = cell.symmetrize_mesh(mesh)
    log.debug('get_pp_loc_part1: omega = %g Ecut = %s mesh = %s',
              omega, ke_cutoff, mesh)

    fakenuc = aft_cpu._fake_nuc(cell, with_pseudo=with_pseudo)
    int3c2e_opt = SRInt3c2eOpt(cell, fakenuc, omega=-omega, bvkmesh=bvkmesh).build()
    charges = -cp.asarray(cell.atom_charges(), dtype=np.float64)
    nuc = int3c2e_opt.contract_auxvec(charges, kpts)

    Gv, _, kws = cell.get_Gv_weights(mesh)
    if with_pseudo:
        #TODO: call multigrid.eval_vpplocG after removing its part2 contribution
        ZG = ft_ao.ft_ao(fakenuc, Gv).conj()
        ZG = ZG.dot(charges)
        ZG *= _weighted_coulG_LR(cell, Gv, omega, kws)
        if ((cell.dimension == 3 or
             (cell.dimension == 2 and cell.low_dim_ft_type != 'inf_vacuum'))):
            exps = cp.asarray(np.hstack(fakenuc.bas_exps()))
            ZG[0] -= charges.dot(np.pi/exps) / cell.vol
    else:
        ZG = _get_ZSI(cell, mesh).conj()
        ZG *= _weighted_coulG_LR(cell, Gv, omega, kws)

    ft_opt = ft_ao.FTOpt.from_intopt(int3c2e_opt)
    nuc_raw = ft_opt.contract_rhoG(ZG, Gv, kpts)

    nuc += nuc_raw
    if is_single_kpt and nuc.ndim == 3:
        nuc = nuc[0]
    return nuc

def get_nuc(cell, kpts=None):
    '''Get the periodic nuc-el AO matrix, with G=0 removed.

    kpts follows the PySCF kpts convention; see
    gpu4pyscf.pbc.lib.kpts_helper._normalize_kpts.
    '''
    log = logger.new_logger(cell)
    t0 = log.init_timer()
    nuc = get_pp_loc_part1(cell, kpts, with_pseudo=False, verbose=log)
    log.timer('get_nuc', *t0)
    return nuc

def get_pp(cell, kpts=None):
    '''Get the periodic pseudopotential nuc-el ao matrix, with G=0 removed.

    kpts follows the PySCF kpts convention; see
    gpu4pyscf.pbc.lib.kpts_helper._normalize_kpts.
    '''
    from gpu4pyscf.pbc.gto.pseudo.pp_int import get_pp_nl
    log = logger.new_logger(cell)
    t0 = log.init_timer()
    kpts, is_single_kpt = _normalize_kpts(cell, kpts)
    kpts = kpts.kpts
    pp2builder = aft_cpu._IntPPBuilder(cell, kpts)
    vpp  = cp.asarray(pp2builder.get_pp_loc_part2())
    t1 = log.timer_debug1('get_pp_loc_part2', *t0)
    vpp += cp.asarray(get_pp_nl(cell, kpts))
    t1 = log.timer_debug1('get_pp_nl', *t1)

    vpp += get_pp_loc_part1(cell, kpts, with_pseudo=True, verbose=log)
    if is_single_kpt and vpp.ndim == 3:
        vpp = vpp[0]
    t1 = log.timer_debug1('get_pp_loc_part1', *t1)
    log.timer('get_pp', *t0)
    return vpp

class LinearDepencyError(RuntimeError):
    pass

def estimate_ke_cutoff_for_omega(cell, omega, precision=None):
    '''Energy cutoff for AFTDF to converge attenuated Coulomb in moment space
    '''
    if precision is None:
        precision = cell.precision
    # Errors are dominated by the Coulomb integrals of the most compact density.
    # In this case, the error estimation can be approximated as
    # sum_(G^2>Ecut) 4*pi/G^2 exp(-G^2/(4*omega^2))
    #     ~ 16\pi^2 \int_sqrt(2*Ecut)^inf exp(-G^2/(4*omega^2)) dG
    #     < 16\pi^2 * 2*omega^2 / sqrt(2*Ecut) exp(-Ecut/(2*omega^2))
    exps, cs = extract_pgto_params(cell, 'compact')
    exp_max = exps.max()
    theta = 1./(1./(4*exp_max) + omega**-2)
    fac = 16*np.pi**2/cell.vol * 2*theta / precision
    Ecut = 20.
    Ecut = math.log(fac / (2*Ecut)**.5) * 2*theta
    Ecut = math.log(fac / (2*Ecut)**.5) * 2*theta
    return Ecut

def estimate_omega_for_ke_cutoff(cell, ke_cutoff, precision=None):
    '''The minimal omega in attenuated Coulomb given energy cutoff
    '''
    if precision is None:
        precision = cell.precision
    # estimation based on \int dk 4pi/k^2 exp(-k^2/4omega) sometimes is not
    # enough to converge the 2-electron integrals. A penalty term here is to
    # reduce the error in integrals
    exps, cs = extract_pgto_params(cell, 'compact')
    exp_max = exps.max()
    fac = 16*np.pi**2/cell.vol / (2*ke_cutoff)**.5 / precision
    omega = 0.5
    theta = 1./(1./(4*exp_max) + omega**-2)
    omega = (.5 * ke_cutoff / math.log(fac*2*theta))**.5
    theta = 1./(1./(4*exp_max) + omega**-2)
    omega = (.5 * ke_cutoff / math.log(fac*2*theta))**.5
    return omega
