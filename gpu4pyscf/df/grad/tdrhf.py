# Copyright 2021-2025 The PySCF Developers. All Rights Reserved.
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

import warnings
import ctypes
import numpy as np
import cupy as cp
from cupyx.scipy.linalg import solve_triangular
from pyscf import lib
from gpu4pyscf import BACKEND
from gpu4pyscf.lib.rys import _get_rys_table
from gpu4pyscf.lib import logger
from gpu4pyscf.lib.utils import splits_by_blocksize
from gpu4pyscf.lib.cupy_helper import (
    contract, asarray, ndarray, cholesky, eigh, transpose_sum, get_avail_mem)
from gpu4pyscf.df.grad.rhf import (
    _split_l_ctr_pattern, get_ao_pair_loc, libvhf_rys, Int3c2eOpt, int2c2e,
    int3c2e_scheme, _gen_metric_solver, _factorize_dm)
from gpu4pyscf.df.int3c2e_bdiv import int2c2e_ip1_per_atom
from gpu4pyscf.df import df
from gpu4pyscf.tdscf import rhf as tdrhf
from gpu4pyscf.grad import tdrhf as tdrhf_grad
from gpu4pyscf.gto.mole import SortedMole, _split_l_ctr_groups
from gpu4pyscf.scf.jk import _check_rsh_factors

__all__ = ['Gradients']

DM_BLOCK = 7
# Rows per GEMM when contracting j3c with DMs for the J aux vectors
J_DM_CHUNK = 4

def _jk_energy_per_atom(int3c2e_opt, dms, j_factor=None, k_factor=None, hermi=0,
                        verbose=None, omega=None, lr_factor=None, sr_factor=None):
    '''
    Computes the first-order derivatives of J/K contributions from multiple
    density matrices and adds up the results.
    '''
    if k_factor is None:
        assert omega is None or omega == 0
        return _j_energy_per_atom(int3c2e_opt, dms, j_factor, hermi, verbose)

    if j_factor is not None and (omega is not None and omega != 0):
        raise RuntimeError(
            'Cannot compute J contributions with range-separated Coulomb operator.')

    mol = int3c2e_opt.mol
    auxmol = int3c2e_opt.auxmol
    log = logger.new_logger(mol, verbose)
    t0 = log.init_timer()

    dm_factor_l, dm_factor_r = _factorize_dm(mol, dms, hermi)
    n_dm, nao, nocc = dm_factor_l.shape
    assert len(k_factor) == n_dm
    # TODO: if nocc is large, memory might not be enough to store a tensor of
    # shape (n_dm, naux, nocc, nocc). Split dms into several sub tensors and
    # process separately.
    log.debug1('dm_factor shape %s', dm_factor_l.shape)

    pair_addresses = int3c2e_opt.pair_and_diag_indices(
        cart=True, original_ao_order=False)[0]
    i_addr, j_addr = divmod(pair_addresses, nao)
    nao_pair = len(pair_addresses)
    naux = auxmol.nao

    omega, lr_factor, sr_factor = _check_rsh_factors(mol, omega, lr_factor, sr_factor)

    mem_free = get_avail_mem(exclude_memory_pool=True)
    mem_avail = mem_free - n_dm*naux*nocc**2*8 - n_dm*nao**2*8
    batch_size = max(1, min(naux, int(mem_avail*.5/(nao_pair*8))))
    eval_j3c, aux_sorting, _, aux_offsets = int3c2e_opt.int3c2e_evaluator(
        aux_batch_size=batch_size, reorder_aux=True, cart=True,
        omega=omega, lr_factor=lr_factor, sr_factor=sr_factor)
    batch_size = min(batch_size, int((aux_offsets[1:]-aux_offsets[:-1]).max()))
    aux_batches = len(aux_offsets) - 1

    blksize = max(1, min(batch_size, int(mem_avail*.4/(nao*nao*2*8))//8*8))
    log.debug('%.3f GB free memory. nao_pair=%d naux=%d batch_size=%d blksize=%d',
              mem_free*1e-9, nao_pair, naux, batch_size, blksize)

    aux0 = aux1 = 0
    j3c_full = cp.zeros((nao, nao, blksize))
    buf = cp.empty((batch_size, nao_pair))
    buf1 = cp.empty((blksize, nocc, nao))
    j3c_oo = [cp.empty((naux, nocc, nocc)) for i in range(n_dm)]
    for kbatch in range(aux_batches):
        compressed = eval_j3c(aux_batch_id=kbatch, out=buf)
        naux_in_batch = compressed.shape[1]
        for k0, k1 in lib.prange(0, naux_in_batch, blksize):
            dk = k1 - k0
            aux0, aux1 = aux1, aux1 + dk
            j3c = j3c_full[:,:,:dk]
            j3c[j_addr,i_addr] = j3c[i_addr,j_addr] = compressed[:,k0:k1]
            tmp = ndarray((nocc, nao, dk), buffer=buf1)
            for i in range(n_dm):
                contract('pqr,pi->iqr', j3c, dm_factor_r[i], out=tmp)
                contract('iqr,qj->rij', tmp, dm_factor_l[i], out=j3c_oo[i][aux0:aux1])
    j3c_full = buf = buf1 = eval_j3c = j3c = tmp = compressed = None
    t0 = log.timer_debug1('contract dm', *t0)

    aux_coeff = cp.asarray(auxmol.ctr_coeff)
    aux_coeff, tmp = cp.empty_like(aux_coeff), aux_coeff
    aux_coeff[aux_sorting] = tmp
    tmp = None

    j2c = int2c2e(auxmol, omega=omega, lr_factor=lr_factor, sr_factor=sr_factor)
    if mol.omega <= 0 and not auxmol.mol.cart:
        metric = aux_coeff.dot(_gen_metric_solver(j2c, 'CD')(aux_coeff.T))
    else:
        metric = aux_coeff.dot(_gen_metric_solver(j2c, 'ED')(aux_coeff.T))
    j2c = aux_coeff = None
    dm_oo = []
    buf = None
    for i in range(n_dm):
        dm_oo.append(contract('uv,vij->uij', metric, j3c_oo[i], out=buf))
        buf = j3c_oo[i]
    metric = j3c_oo = buf = None
    if j_factor is not None:
        auxvec = cp.empty((n_dm, naux))
        for i in range(n_dm):
            dm_oo[i].trace(axis1=1, axis2=2, out=auxvec[i])
        auxvec_jfac = cp.asarray(j_factor)[:,None] * auxvec

    # contract the derivatives and the pseudo DM/rho
    nsp_per_block, gout_stride, shm_size = int3c2e_scheme(
        short_range=omega < 0 and lr_factor != 0, gout_width=54, deriv=(1,0,0))
    gout_stride = cp.asarray(gout_stride, dtype=np.int32)
    lmax = mol.uniq_l_ctr[:,0].max()
    laux = auxmol.uniq_l_ctr[:,0].max()
    shm_size_max = shm_size[:laux+1,:lmax+1,:lmax+1].max()

    pair_batch_size = np.minimum(nsp_per_block[0]*4,
                                 np.maximum(nsp_per_block[0]//4, 16))
    bas_ij_idx, shl_pair_offsets = mol.aggregate_shl_pairs(
        int3c2e_opt.bas_ij_cache, pair_batch_size)
    ao_pair_loc = get_ao_pair_loc(mol.uniq_l_ctr[:,0], int3c2e_opt.bas_ij_cache)
    aux_loc = auxmol.ao_loc

    l_ctr_aux_offsets = np.append(0, np.cumsum(auxmol.l_ctr_counts))
    l_ctr_aux_offsets, uniq_l_ctr_aux = _split_l_ctr_pattern(
        l_ctr_aux_offsets, auxmol.uniq_l_ctr, batch_size)
    ksh_offsets_cpu = l_ctr_aux_offsets
    ksh_offsets_gpu = cp.asarray(ksh_offsets_cpu+mol.nbas, dtype=np.int32)
    aux_offsets = aux_loc[ksh_offsets_cpu]

    if j_factor is not None:
        dms = contract('npi,nqi->npq', dm_factor_l, dm_factor_r)

    int3c2e_envs = int3c2e_opt.int3c2e_envs
    if omega < 0 and lr_factor == 0:
        int3c2e_envs.rys = _get_rys_table(lmax + (laux + 1) // 2 + 1)
    kern = libvhf_rys.sum_ejk_int3c2e_ip1
    aux0 = aux1 = 0
    buf = cp.empty((nao_pair*batch_size))
    buf1 = cp.empty((blksize, nao, nao))
    # Non-Hermitian densities also use this buffer for an AO-sized transpose.
    buf2 = cp.empty((blksize, nocc if hermi == 1 else nao, nao))
    ejk = cp.zeros((mol.natm, 3))
    ejk_aux = cp.zeros((mol.natm, 3))
    aux_splits = splits_by_blocksize(aux_offsets, batch_size)
    for kbatch, kend in zip(aux_splits[:-1], aux_splits[1:]):
        naux_in_batch = aux_offsets[kend] - aux_offsets[kbatch]
        aux_ao_offset = aux_loc[ksh_offsets_cpu[kbatch]]
        compressed = ndarray((nao_pair, naux_in_batch), buffer=buf)
        for k0, k1 in lib.prange(0, naux_in_batch, blksize):
            dk = k1 - k0
            aux0, aux1 = aux1, aux1 + dk
            dm_tensor = ndarray((nao,nao,dk), buffer=buf1)
            tmp = ndarray((nocc,nao,dk), buffer=buf2)
            if j_factor is None:
                dm_tensor[:] = 0
            else:
                contract('npq,nr->pqr', dms, auxvec_jfac[:,aux0:aux1], out=dm_tensor)
            for i in range(n_dm):
                contract('rji,qj->iqr', dm_oo[i][aux0:aux1], dm_factor_l[i], out=tmp)
                contract('iqr,pi->pqr', tmp, dm_factor_r[i], -.5*k_factor[i], 1, out=dm_tensor)
            if hermi == 1:
                cp.take(dm_tensor.reshape(-1,dk), pair_addresses, axis=0,
                        out=compressed[:,k0:k1])
            else:
                dm_tensor1 = ndarray((nao,nao,dk), buffer=buf2)
                dm_tensor1[:] = dm_tensor.transpose(1,0,2)
                dm_tensor1[:] += dm_tensor
                cp.take(dm_tensor1.reshape(-1,dk), pair_addresses, axis=0,
                        out=compressed[:,k0:k1])
        err = kern(
            ctypes.cast(ejk.data.ptr, ctypes.c_void_p),
            ctypes.cast(ejk_aux.data.ptr, ctypes.c_void_p),
            ctypes.cast(compressed.data.ptr, ctypes.c_void_p),
            lib.c_null_ptr(),
            ctypes.c_int(1),
            ctypes.c_double(omega),
            ctypes.c_double(lr_factor),
            ctypes.c_double(sr_factor),
            ctypes.byref(int3c2e_envs),
            ctypes.c_int(shm_size_max),
            ctypes.c_int(len(shl_pair_offsets) - 1),
            ctypes.c_int(kend-kbatch),
            ctypes.cast(shl_pair_offsets.data.ptr, ctypes.c_void_p),
            ctypes.cast(bas_ij_idx.data.ptr, ctypes.c_void_p),
            ctypes.cast(ksh_offsets_gpu[kbatch:].data.ptr, ctypes.c_void_p),
            ctypes.cast(gout_stride.data.ptr, ctypes.c_void_p),
            ctypes.cast(ao_pair_loc.data.ptr, ctypes.c_void_p),
            ctypes.c_int(aux_ao_offset),
            ctypes.c_int(nao), ctypes.c_int(nao_pair),
            ctypes.c_int(naux_in_batch), ctypes.c_int(mol.natm),
            ctypes.c_void_p(cp.cuda.get_current_stream().ptr))
        if err != 0:
            raise RuntimeError('int3c2e_ejk_ip1 failed')
    buf = buf1 = buf2 = compressed = dm_tensor = dm_tensor1 = tmp = None
    if hermi == 1:
        ejk *= 2
        ejk_aux *= 2
    t0 = log.timer_debug1('contract int3c2e_ejk_ip1', *t0)

    # (d/dX P|Q) contributions
    if j_factor is None:
        dm_aux = cp.zeros((naux,naux))
    else:
        dm_aux = auxvec.T.dot(auxvec_jfac)
    for i in range(n_dm):
        contract('rij,sji->rs', dm_oo[i], dm_oo[i], -.5*k_factor[i], 1, out=dm_aux)
    dm_aux = dm_aux[aux_sorting[:,None], aux_sorting]
    ejk_aux -= cp.asarray(
        int2c2e_ip1_per_atom(auxmol, dm_aux, omega, lr_factor, sr_factor))
    t0 = log.timer_debug1('contract int2c2e_ip1', *t0)
    dm_aux = None

    ejk += ejk_aux
    ejk = ejk.get()
    return ejk

def _j_energy_per_atom(int3c2e_opt, dms, j_factor, hermi=0, verbose=None):
    '''
    Computes the first-order derivatives of the Coulomb energy
    '''
    mol = int3c2e_opt.mol
    auxmol = int3c2e_opt.auxmol
    log = logger.new_logger(mol, verbose)
    t0 = log.init_timer()

    if dms.ndim == 2:
        dms = dms[None]
    dms = mol.apply_C_mat_CT(dms)
    if hermi != 1:
        dms = transpose_sum(dms, inplace=True)
        dms[:] *= .5
    auxvec = int3c2e_opt.contract_dm(dms, hermi=1)
    auxvec = auxmol.apply_CT_dot(auxvec, axis=1)
    t0 = log.timer_debug1('contract dm', *t0)
    j2c = int2c2e(auxmol)

    n_dm = len(dms)
    assert len(j_factor) == n_dm
    if mol.omega <= 0 and not auxmol.mol.cart:
        auxvec = _gen_metric_solver(j2c, 'CD')(auxvec.T).T
    else:
        auxvec = _gen_metric_solver(j2c, 'ED')(auxvec.T).T
    auxvec = cp.asarray(auxmol.apply_C_dot(auxvec, axis=1), order='C')
    auxvec_jfac = auxvec * cp.asarray(j_factor)[:,None]
    naux = auxvec.shape[1]
    j2c = None

    omega, lr_factor, sr_factor = 0., 1., 1.

    nsp_per_block, gout_stride, shm_size = int3c2e_scheme(
        short_range=omega < 0 and lr_factor != 0, gout_width=54, deriv=(1,0,0))
    lmax = mol.uniq_l_ctr[:,0].max()
    laux = auxmol.uniq_l_ctr[:,0].max()
    shm_size_max = shm_size[:laux+1,:lmax+1,:lmax+1].max()
    bas_ij_idx, shl_pair_offsets = mol.aggregate_shl_pairs(
        int3c2e_opt.bas_ij_cache, nsp_per_block[0]*16)
    # Split auxbasis into small batches for load balance
    _, aux_counts = _split_l_ctr_groups(
        auxmol.uniq_l_ctr, auxmol.l_ctr_counts, [16]*(laux+1))
    ksh_offsets_cpu = np.append(0, np.cumsum(aux_counts))
    ksh_offsets_gpu = cp.asarray(ksh_offsets_cpu+mol.nbas, dtype=np.int32)

    int3c2e_envs = int3c2e_opt.int3c2e_envs
    if omega < 0 and lr_factor == 0:
        int3c2e_envs.rys = _get_rys_table(lmax + (laux + 1) // 2 + 1)
    kern = libvhf_rys.sum_ejk_int3c2e_ip1
    ej = cp.zeros((mol.natm, 3))
    ej_aux = cp.zeros_like(ej)

    err = kern(
        ctypes.cast(ej.data.ptr, ctypes.c_void_p),
        ctypes.cast(ej_aux.data.ptr, ctypes.c_void_p),
        ctypes.cast(dms.data.ptr, ctypes.c_void_p),
        ctypes.cast(auxvec_jfac.data.ptr, ctypes.c_void_p),
        ctypes.c_int(n_dm),
        ctypes.c_double(omega),
        ctypes.c_double(lr_factor),
        ctypes.c_double(sr_factor),
        ctypes.byref(int3c2e_envs),
        ctypes.c_int(shm_size_max),
        ctypes.c_int(len(shl_pair_offsets) - 1),
        ctypes.c_int(len(ksh_offsets_cpu) - 1),
        ctypes.cast(shl_pair_offsets.data.ptr, ctypes.c_void_p),
        ctypes.cast(bas_ij_idx.data.ptr, ctypes.c_void_p),
        ctypes.cast(ksh_offsets_gpu.data.ptr, ctypes.c_void_p),
        ctypes.cast(gout_stride.data.ptr, ctypes.c_void_p),
        lib.c_null_ptr(),
        ctypes.c_int(0),
        ctypes.c_int(0), ctypes.c_int(0),
        ctypes.c_int(naux), ctypes.c_int(mol.natm),
        ctypes.c_void_p(cp.cuda.get_current_stream().ptr))
    if err != 0:
        raise RuntimeError('int3c2e_ejk_ip1 failed')
    ej *= 2
    ej_aux *= 2
    ej = ej.get()
    t0 = log.timer_debug1('contract int3c2e_ejk_ip1', *t0)

    # (d/dX P|Q) contributions
    #ej_aux += .5*contract_h1e_dm(auxmol, auxmol.intor('int2c2e_ip1'), dm_aux)
    dm_aux = auxvec.T.dot(auxvec_jfac)
    ej_aux -= cp.asarray(int2c2e_ip1_per_atom(auxmol, dm_aux))
    ej += ej_aux.get()
    t0 = log.timer_debug1('contract int2c2e_ip1', *t0)
    return ej

def _jk_energies_per_atom(int3c2e_opt, dm_pairs, j_factor=None, k_factor=None,
                          sum_results=False, verbose=None,
                          omega=None, lr_factor=None, sr_factor=None):
    '''
    Computes a set of first-order derivatives of J/K contributions for each
    element (density matrix or a pair of density matrices) in dm_pairs.
    This method is similar _jk_energy_per_atom, but instead of summing all
    contributions into a single result, it returns derivatives for each
    individual set.

    This function supports evaluating multiple sets of energy derivatives in a
    single call. Additionally, for each set, the two density matrices for the
    four-index Coulomb integrals can be different.

    Args:
        dm_pairs:
            A list of density-matrix-pairs [[dm, dm], [dm, dm], ...].
            Each element corresponds to one set of energy derivative.
        j_factor:
            A list of factors for Coulomb (J) term
        k_factor:
            A list of factors for Coulomb (K) term
        hermi:
            No effects
        sum_results : bool
            If True, aggregate all sets of derivatives into a single result.

    Returns:
        An numpy ndarray of shape (*, Natm, 3)
    '''
    n_dm = len(dm_pairs)
    assert j_factor is None or len(j_factor) == n_dm
    assert k_factor is None or len(k_factor) == n_dm
    if k_factor is None or all(x == 0 for x in k_factor):
        assert omega is None or omega == 0
        return _j_energies_per_atom(int3c2e_opt, dm_pairs, j_factor,
                                    sum_results, verbose)

    if j_factor is not None and (omega is not None and omega != 0):
        raise RuntimeError(
            'Cannot compute J contributions with range-separated Coulomb operator.')

    mol = int3c2e_opt.mol
    dm_factors = [_factorize_multiple_dm(mol, dm1_dm2, hermi=0)
                  for dm1_dm2 in dm_pairs]

    splits = [0, n_dm]
    if n_dm > 2:
        mem_avail = get_avail_mem(exclude_memory_pool=True) * .6
        dm1_noccs = [x[0].shape[1] for x in dm_factors]
        dm2_noccs = [x[2].shape[1] for x in dm_factors]
        nao = int3c2e_opt.mol.nao
        naux = int3c2e_opt.auxmol.nao
        splits = [0]
        cost = 0
        for i, (x, y) in enumerate(zip(dm1_noccs, dm2_noccs)):
            if cost > mem_avail:
                splits.append(i)
                cost = 0
            elif i > 0 and (i - splits[-1]) % DM_BLOCK == 0:
                batches = (i - splits[-1]) // DM_BLOCK
                if cost/batches*(batches+1.2) > mem_avail:
                    # memory is not sufficient to include the next entire batch
                    splits.append(i)
                    cost = 0
            cost += (2*x*y*naux + 2*nao**2) * 8
        splits.append(n_dm)
        if len(splits) > 2:
            logger.debug(mol, 'Partition %d DMs into %d tasks', n_dm, len(splits)-1)

    out = []
    j_factor_batch = None
    for p0, p1 in zip(splits[:-1], splits[1:]):
        if j_factor is not None:
            j_factor_batch = j_factor[p0:p1]
        out.append(_jk_energies_by_dm_factors(
            int3c2e_opt, dm_factors[p0:p1], j_factor_batch, k_factor[p0:p1],
            sum_results, verbose, omega, lr_factor, sr_factor))
    if sum_results:
        return sum(out)
    else:
        return np.vstack(out)

def _jk_energies_by_dm_factors(int3c2e_opt, dm_factors, j_factor, k_factor,
                               sum_results, verbose,
                               omega=None, lr_factor=None, sr_factor=None):
    n_dm = len(dm_factors)
    mol = int3c2e_opt.mol
    auxmol = int3c2e_opt.auxmol
    log = logger.new_logger(mol, verbose)
    t0 = log.init_timer()

    dm1_factor_l, dm1_factor_r, dm2_factor_l, dm2_factor_r = zip(*dm_factors)
    dm1_noccs = [x.shape[1] for x in dm1_factor_l]
    dm2_noccs = [x.shape[1] for x in dm2_factor_l]
    nao = mol.nao
    nocc_max = max(max(dm1_noccs), max(dm2_noccs))
    log.debug1('nao=%d dm1_noccs=%s dm2_noccs=%s', nao, dm1_noccs, dm2_noccs)

    omega, lr_factor, sr_factor = _check_rsh_factors(mol, omega, lr_factor, sr_factor)

    pair_addresses = int3c2e_opt.pair_and_diag_indices(
        cart=True, original_ao_order=False)[0]
    i_addr, j_addr = divmod(pair_addresses, nao)
    nao_pair = len(pair_addresses)
    naux = auxmol.nao

    if j_factor is not None:
        dm1 = cp.empty((n_dm, nao, nao))
        dm2 = cp.empty((n_dm, nao, nao))
        for i in range(n_dm):
            dm1_factor_l[i].dot(dm1_factor_r[i].T, out=dm1[i])
            dm2_factor_l[i].dot(dm2_factor_r[i].T, out=dm2[i])
        auxvec1 = cp.empty((n_dm, naux))
        auxvec2 = cp.empty((n_dm, naux))
        # SYCL/dpnp only: contract j3c with the DMs in zero-padded chunks of
        # J_DM_CHUNK rows, so every GEMM has the same shape whatever n_dm is.
        # oneMKL picks its GEMM kernel by n_dm, so one (n_dm, nao*nao) GEMM
        # gives the same DM different rounding depending on how many DMs
        # share the call, and the aux metric amplifies that difference
        # (batched vs single-pair NAC). CUDA keeps the plain einsum.
        if BACKEND == 'sycl':
            n_pad = n_dm + (-n_dm) % J_DM_CHUNK
            dm1T = cp.zeros((n_pad, nao*nao))
            dm2T = cp.zeros((n_pad, nao*nao))
            dm1T[:n_dm] = dm1.transpose(0,2,1).reshape(n_dm, nao*nao)
            dm2T[:n_dm] = dm2.transpose(0,2,1).reshape(n_dm, nao*nao)

    mem_free = get_avail_mem(exclude_memory_pool=True)
    mem_avail = mem_free - 2*naux*np.dot(dm1_noccs, dm2_noccs)*8 - 2*n_dm*nao**2*8
    if sum_results:
        batch_size = int(mem_avail*.5/(2*nao_pair*8))
    else:
        batch_size = int(mem_avail*.5/(n_dm*nao_pair*8))
    laux = auxmol.uniq_l_ctr[:,0].max()
    if batch_size <= (laux+1)*(laux+2)//2:
        raise RuntimeError('Insufficient memory for storing intermediates')
    batch_size = min(naux, batch_size)
    eval_j3c, aux_sorting, _, aux_offsets = int3c2e_opt.int3c2e_evaluator(
        aux_batch_size=batch_size, reorder_aux=True, cart=True,
        omega=omega, lr_factor=lr_factor, sr_factor=sr_factor)
    batch_size = min(batch_size, int((aux_offsets[1:]-aux_offsets[:-1]).max()))
    aux_batches = len(aux_offsets) - 1

    blksize = max(1, min(batch_size, int(mem_avail*.45/(nao*nao*2*8))//8*8))
    log.debug('%.3f GB free memory. nao_pair=%d naux=%d batch_size=%d blksize=%d',
              mem_free*1e-9, nao_pair, naux, batch_size, blksize)

    aux0 = aux1 = 0
    j3c_full = cp.zeros((nao, nao, blksize))
    buf = cp.empty((batch_size, nao_pair))
    buf1 = cp.empty((blksize, nocc_max, nao))
    j3c_o2o1 = [cp.empty((naux, n2, n1)) for n1, n2 in zip(dm1_noccs, dm2_noccs)]
    j3c_o1o2 = [cp.empty((naux, n1, n2)) for n1, n2 in zip(dm1_noccs, dm2_noccs)]
    for kbatch in range(aux_batches):
        compressed = eval_j3c(aux_batch_id=kbatch, out=buf)
        naux_in_batch = compressed.shape[1]
        for k0, k1 in lib.prange(0, naux_in_batch, blksize):
            dk = k1 - k0
            aux0, aux1 = aux1, aux1 + dk
            j3c = j3c_full[:,:,:dk]
            j3c[j_addr,i_addr] = j3c[i_addr,j_addr] = compressed[:,k0:k1]
            for i, nocc in enumerate(dm2_noccs):
                tmp = ndarray((nocc, nao, dk), buffer=buf1)
                contract('pqr,pi->iqr', j3c, dm2_factor_r[i], out=tmp)
                contract('iqr,qj->rij', tmp, dm1_factor_l[i], out=j3c_o2o1[i][aux0:aux1])
            for i, nocc in enumerate(dm1_noccs):
                tmp = ndarray((nocc, nao, dk), buffer=buf1)
                contract('pqr,pi->iqr', j3c, dm1_factor_r[i], out=tmp)
                contract('iqr,qj->rij', tmp, dm2_factor_l[i], out=j3c_o1o2[i][aux0:aux1])
            if j_factor is not None:
                if BACKEND == 'sycl':
                    j3c_2d = j3c_full.reshape(nao*nao, -1)
                    for c0 in range(0, n_dm, J_DM_CHUNK):
                        c1 = min(c0 + J_DM_CHUNK, n_dm)
                        v1 = dm1T[c0:c0+J_DM_CHUNK].dot(j3c_2d)
                        v2 = dm2T[c0:c0+J_DM_CHUNK].dot(j3c_2d)
                        auxvec1[c0:c1,aux0:aux1] = v1[:c1-c0,:dk]
                        auxvec2[c0:c1,aux0:aux1] = v2[:c1-c0,:dk]
                    v1 = v2 = None
                else:
                    auxvec1[:,aux0:aux1] = cp.einsum('pqr,nqp->nr', j3c, dm1)
                    auxvec2[:,aux0:aux1] = cp.einsum('pqr,nqp->nr', j3c, dm2)
    j3c_full = buf = buf1 = eval_j3c = j3c = tmp = compressed = None
    dm1T = dm2T = j3c_2d = None
    t0 = log.timer_debug1('contract dm', *t0)

    aux_coeff = cp.asarray(auxmol.ctr_coeff)
    aux_coeff, tmp = cp.empty_like(aux_coeff), aux_coeff
    aux_coeff[aux_sorting] = tmp
    tmp = None

    j2c = int2c2e(auxmol, omega=omega, lr_factor=lr_factor, sr_factor=sr_factor)
    # Factor C M^-1 C.T as A A.T, following df.df._decompose_j2c,
    # while retaining the derivative builder's explicit CD/ED selection.
    if mol.omega <= 0 and not auxmol.mol.cart:
        decompose_j2c = 'CD'
        try:
            cd_low = cholesky(j2c)
            aux_coeff = solve_triangular(
                cd_low, aux_coeff.T, lower=True, overwrite_b=True).T
            cd_low = None
        except RuntimeError:
            decompose_j2c = 'ED'
    else:
        decompose_j2c = 'ED'
    if decompose_j2c == 'ED':
        w, v = eigh(j2c)
        idx = cp.where(w > df.LINEAR_DEP_THR)[0]
        aux_coeff = aux_coeff.dot(v[:,idx] / cp.sqrt(w[idx]))
        w = v = idx = None
    for i in range(n_dm):
        tmp = contract('up,uij->pij', aux_coeff, j3c_o2o1[i])
        j3c_o2o1[i] = contract('up,pij->uij', aux_coeff, tmp)
        tmp = contract('up,uij->pij', aux_coeff, j3c_o1o2[i])
        j3c_o1o2[i] = contract('up,pij->uij', aux_coeff, tmp)
    j2c = tmp = None
    cp.get_default_memory_pool().free_all_blocks()

    if j_factor is not None:
        j_factor = cp.asarray(j_factor)
        auxvec1 = aux_coeff.dot(aux_coeff.T.dot(auxvec1.T)).T
        auxvec2 = aux_coeff.dot(aux_coeff.T.dot(auxvec2.T)).T
        auxvec1_jfac = j_factor[:,None] * auxvec1
        auxvec2_jfac = j_factor[:,None] * auxvec2
    aux_coeff = None

    # (d/dX P|Q) contributions
    if sum_results:
        dm_aux = cp.zeros((naux, naux))
        buf = cp.empty_like(dm_aux)
        if j_factor is not None:
            for i in range(n_dm):
                dm_aux += cp.multiply(auxvec1[i,:,None], auxvec2_jfac[i], out=buf)
        for i in range(n_dm):
            contract('rij,sji->rs', j3c_o1o2[i], j3c_o2o1[i], -.5*k_factor[i],
                     1, out=dm_aux)
        # needs to scale by *.5, applied at the end of this function
        dm_aux = transpose_sum(dm_aux, inplace=True)
        dm_aux = dm_aux[aux_sorting[:,None], aux_sorting]
        ejk_aux = -cp.asarray(
            int2c2e_ip1_per_atom(auxmol, dm_aux, omega, lr_factor, sr_factor))
    else:
        dm_aux = cp.empty((naux, naux))
        ejk_aux = []
        for i in range(n_dm):
            if j_factor is None:
                beta = 0
            else:
                cp.multiply(auxvec1[i,:,None], auxvec2_jfac[i], out=dm_aux)
                beta = 1
            contract('rij,sji->rs', j3c_o1o2[i], j3c_o2o1[i], -.5*k_factor[i],
                     beta, out=dm_aux)
            # needs to scale by *.5, applied at the end of this function
            dm_aux = transpose_sum(dm_aux, inplace=True)
            dm_aux = dm_aux[aux_sorting[:,None], aux_sorting]
            ejk_aux.append(
                -int2c2e_ip1_per_atom(auxmol, dm_aux, omega, lr_factor, sr_factor))
        ejk_aux = cp.stack(ejk_aux)
    t0 = log.timer_debug1('contract int2c2e_ip1', *t0)
    auxvec1 = auxvec2 = dm_aux = None

    # contract the derivatives and the pseudo DM/rho
    nsp_per_block, gout_stride, shm_size = int3c2e_scheme(
        short_range=omega < 0 and lr_factor != 0, gout_width=54, deriv=(1,0,0))
    gout_stride = cp.asarray(gout_stride, dtype=np.int32)
    lmax = mol.uniq_l_ctr[:,0].max()
    laux = auxmol.uniq_l_ctr[:,0].max()
    shm_size_max = shm_size[:laux+1,:lmax+1,:lmax+1].max()

    pair_batch_size = np.minimum(nsp_per_block[0]*4,
                                 np.maximum(nsp_per_block[0]//4, 16))
    bas_ij_idx, shl_pair_offsets = mol.aggregate_shl_pairs(
        int3c2e_opt.bas_ij_cache, pair_batch_size)
    ao_pair_loc = get_ao_pair_loc(mol.uniq_l_ctr[:,0], int3c2e_opt.bas_ij_cache)
    aux_loc = auxmol.ao_loc

    l_ctr_aux_offsets = np.append(0, np.cumsum(auxmol.l_ctr_counts))
    l_ctr_aux_offsets, uniq_l_ctr_aux = _split_l_ctr_pattern(
        l_ctr_aux_offsets, auxmol.uniq_l_ctr, batch_size)
    ksh_offsets_cpu = l_ctr_aux_offsets
    ksh_offsets_gpu = cp.asarray(ksh_offsets_cpu+mol.nbas, dtype=np.int32)
    aux_offsets = aux_loc[ksh_offsets_cpu]

    int3c2e_envs = int3c2e_opt.int3c2e_envs
    if omega < 0 and lr_factor == 0:
        int3c2e_envs.rys = _get_rys_table(lmax + (laux + 1) // 2 + 1)
    aux0 = aux1 = 0
    buf1 = cp.empty((blksize, nao, nao))
    buf2 = cp.empty((blksize, nao, nao))
    if sum_results:
        kern = libvhf_rys.sum_ejk_int3c2e_ip1
        ejk = cp.zeros((mol.natm, 3))
        buf, buf3 = cp.empty((2, nao_pair*batch_size))
    else:
        kern = libvhf_rys.ejk_int3c2e_ip1
        ejk = cp.zeros((n_dm, mol.natm, 3))
        buf = cp.empty((n_dm*nao_pair*batch_size))

    aux_splits = splits_by_blocksize(aux_offsets, batch_size)
    for kbatch, kend in zip(aux_splits[:-1], aux_splits[1:]):
        naux_in_batch = aux_offsets[kend] - aux_offsets[kbatch]
        aux_ao_offset = aux_loc[ksh_offsets_cpu[kbatch]]
        if sum_results:
            compressed = ndarray((nao_pair, naux_in_batch), buffer=buf3)
            compressed.fill(0.)
        else:
            compressed = ndarray((n_dm, nao_pair, naux_in_batch), buffer=buf)
        for k0, k1 in lib.prange(0, naux_in_batch, blksize):
            dk = k1 - k0
            aux0, aux1 = aux1, aux1 + dk
            dm_tensor = ndarray((nao,nao,dk), buffer=buf2)
            dm_tensor1 = ndarray((nao,nao,dk), buffer=buf1)
            for i in range(n_dm):
                if j_factor is None:
                    dm_tensor[:] = 0
                else:
                    cp.multiply(dm1[i][:,:,None], auxvec2_jfac[i,None,None,aux0:aux1], out=dm_tensor)
                    cp.multiply(dm2[i][:,:,None], auxvec1_jfac[i,None,None,aux0:aux1], out=dm_tensor1)
                    dm_tensor += dm_tensor1
                tmp = ndarray((dm2_noccs[i],nao,dk), buffer=buf1)
                contract('rji,qj->iqr', j3c_o1o2[i][aux0:aux1], dm1_factor_l[i], out=tmp)
                contract('iqr,pi->pqr', tmp, dm2_factor_r[i], -.5*k_factor[i], 1, out=dm_tensor)
                tmp = ndarray((dm1_noccs[i],nao,dk), buffer=buf1)
                contract('rji,qj->iqr', j3c_o2o1[i][aux0:aux1], dm2_factor_l[i], out=tmp)
                contract('iqr,pi->pqr', tmp, dm1_factor_r[i], -.5*k_factor[i], 1, out=dm_tensor)
                dm_tensor1[:] = dm_tensor.transpose(1,0,2)
                dm_tensor1[:] += dm_tensor
                if sum_results:
                    compressed[:,k0:k1] += cp.take(
                        dm_tensor1.reshape(-1,dk), pair_addresses, axis=0,
                        out=ndarray((nao_pair, dk), buffer=buf))
                else:
                    cp.take(dm_tensor1.reshape(-1,dk), pair_addresses, axis=0,
                            out=compressed[i,:,k0:k1])
        err = kern(
            ctypes.cast(ejk.data.ptr, ctypes.c_void_p),
            ctypes.cast(ejk_aux.data.ptr, ctypes.c_void_p),
            ctypes.cast(compressed.data.ptr, ctypes.c_void_p),
            lib.c_null_ptr(),
            ctypes.c_int(n_dm),
            ctypes.c_double(omega),
            ctypes.c_double(lr_factor),
            ctypes.c_double(sr_factor),
            ctypes.byref(int3c2e_envs),
            ctypes.c_int(shm_size_max),
            ctypes.c_int(len(shl_pair_offsets) - 1),
            ctypes.c_int(kend-kbatch),
            ctypes.cast(shl_pair_offsets.data.ptr, ctypes.c_void_p),
            ctypes.cast(bas_ij_idx.data.ptr, ctypes.c_void_p),
            ctypes.cast(ksh_offsets_gpu[kbatch:].data.ptr, ctypes.c_void_p),
            ctypes.cast(gout_stride.data.ptr, ctypes.c_void_p),
            ctypes.cast(ao_pair_loc.data.ptr, ctypes.c_void_p),
            ctypes.c_int(aux_ao_offset),
            ctypes.c_int(nao), ctypes.c_int(nao_pair),
            ctypes.c_int(naux_in_batch), ctypes.c_int(mol.natm),
            ctypes.c_void_p(cp.cuda.get_current_stream().ptr))
        if err != 0:
            raise RuntimeError('int3c2e_ejk_ip1 failed')
    ejk += ejk_aux
    ejk *= .5
    ejk = ejk.get()
    t0 = log.timer_debug1('contract int3c2e_ejk_ip1', *t0)
    return ejk

def _j_energies_per_atom(int3c2e_opt, dm_pairs, j_factor,
                         sum_results=False, verbose=None):
    '''
    Computes first-order derivatives of Coulomb energy for multiple sets of
    density matrix pairs.
    '''
    mol = int3c2e_opt.mol
    auxmol = int3c2e_opt.auxmol
    log = logger.new_logger(mol, verbose)
    t0 = log.init_timer()

    n_dm = len(dm_pairs)

    if j_factor is None or all(x == 0 for x in j_factor):
        if sum_results:
            return np.zeros((mol.natm, 3))
        else:
            return np.zeros((n_dm, mol.natm, 3))

    assert len(j_factor) == n_dm
    nao = mol.mol.nao
    dms = cp.empty((2, n_dm, nao, nao))
    for i, dm1_dm2 in enumerate(dm_pairs):
        if isinstance(dm1_dm2, cp.ndarray) and dm1_dm2.ndim == 2:
            dms[0,i] = dms[1,i] = dm1_dm2
        else:
            dms[0,i] = dm1_dm2[0]
            dms[1,i] = dm1_dm2[1]
    dms = mol.apply_C_mat_CT(dms.reshape(2*n_dm,nao,nao))
    dms = transpose_sum(dms, inplace=True)
    dms[:] *= .5
    auxvec = int3c2e_opt.contract_dm(dms, hermi=1)
    auxvec = auxmol.apply_CT_dot(auxvec, axis=1)
    t0 = log.timer_debug1('contract dm', *t0)
    j2c = int2c2e(auxmol)

    if mol.omega <= 0 and not auxmol.mol.cart:
        auxvec = _gen_metric_solver(j2c, 'CD')(auxvec.T).T
    else:
        auxvec = _gen_metric_solver(j2c, 'ED')(auxvec.T).T
    auxvec = cp.asarray(auxmol.apply_C_dot(auxvec, axis=1), order='C')
    naux = auxvec.shape[1]
    # Swap the output of dm1 and dm2 in auxvec. They are cross-contracted in
    # ejk_int3c2e_ip1, i.e. dm1*auxvec2 + dm2*auxvec1
    auxvec = auxvec.reshape(2, n_dm, naux)
    auxvec_jfac = auxvec * cp.array(j_factor)[None,:,None]
    auxvec21 = auxvec_jfac[[1, 0]].reshape(2*n_dm, naux)
    j2c = None

    omega, lr_factor, sr_factor = 0., 1., 1.

    nsp_per_block, gout_stride, shm_size = int3c2e_scheme(
        short_range=omega < 0 and lr_factor != 0, gout_width=54, deriv=(1,0,0))
    lmax = mol.uniq_l_ctr[:,0].max()
    laux = auxmol.uniq_l_ctr[:,0].max()
    shm_size_max = shm_size[:laux+1,:lmax+1,:lmax+1].max()
    bas_ij_idx, shl_pair_offsets = mol.aggregate_shl_pairs(
        int3c2e_opt.bas_ij_cache, nsp_per_block[0]*16)
    # Split auxbasis into small batches for load balance
    _, aux_counts = _split_l_ctr_groups(
        auxmol.uniq_l_ctr, auxmol.l_ctr_counts, [16]*(laux+1))
    ksh_offsets_cpu = np.append(0, np.cumsum(aux_counts))
    ksh_offsets_gpu = cp.asarray(ksh_offsets_cpu+mol.nbas, dtype=np.int32)

    int3c2e_envs = int3c2e_opt.int3c2e_envs
    if omega < 0 and lr_factor == 0:
        int3c2e_envs.rys = _get_rys_table(lmax + (laux + 1) // 2 + 1)
    if sum_results:
        kern = libvhf_rys.sum_ejk_int3c2e_ip1
        ej = cp.zeros((mol.natm, 3))
        ej_aux = cp.zeros_like(ej)
    else:
        kern = libvhf_rys.ejk_int3c2e_ip1
        ej = cp.zeros((2, n_dm, mol.natm, 3))
        ej_aux = cp.zeros_like(ej)

    err = kern(
        ctypes.cast(ej.data.ptr, ctypes.c_void_p),
        ctypes.cast(ej_aux.data.ptr, ctypes.c_void_p),
        ctypes.cast(dms.data.ptr, ctypes.c_void_p),
        ctypes.cast(auxvec21.data.ptr, ctypes.c_void_p),
        ctypes.c_int(2*n_dm),
        ctypes.c_double(omega),
        ctypes.c_double(lr_factor),
        ctypes.c_double(sr_factor),
        ctypes.byref(int3c2e_envs),
        ctypes.c_int(shm_size_max),
        ctypes.c_int(len(shl_pair_offsets) - 1),
        ctypes.c_int(len(ksh_offsets_cpu) - 1),
        ctypes.cast(shl_pair_offsets.data.ptr, ctypes.c_void_p),
        ctypes.cast(bas_ij_idx.data.ptr, ctypes.c_void_p),
        ctypes.cast(ksh_offsets_gpu.data.ptr, ctypes.c_void_p),
        ctypes.cast(gout_stride.data.ptr, ctypes.c_void_p),
        lib.c_null_ptr(), ctypes.c_int(0),
        ctypes.c_int(dms.shape[-1]), ctypes.c_int(0),
        ctypes.c_int(naux), ctypes.c_int(mol.natm),
        ctypes.c_void_p(cp.cuda.get_current_stream().ptr))
    if err != 0:
        raise RuntimeError('int3c2e_ejk_ip1 failed')

    if not sum_results:
        ej = ej[0] + ej[1]
        ej_aux = ej_aux[0] + ej_aux[1]
    ej = ej.get()
    t0 = log.timer_debug1('contract int3c2e_ejk_ip1', *t0)

    # (d/dX P|Q) contributions
    #ej_aux += .5*contract_h1e_dm(auxmol, auxmol.intor('int2c2e_ip1'), dm_aux)
    if sum_results:
        dm_aux = cp.zeros((naux, naux))
        for i in range(n_dm):
            dm_aux += auxvec[0,i,:,None] * auxvec_jfac[1,i]
            dm_aux += auxvec[1,i,:,None] * auxvec_jfac[0,i]
        ej_aux -= .5 * cp.asarray(int2c2e_ip1_per_atom(auxmol, dm_aux))
    else:
        for i in range(n_dm):
            dm_aux  = auxvec[0,i,:,None] * auxvec_jfac[1,i]
            dm_aux += auxvec[1,i,:,None] * auxvec_jfac[0,i]
            ej_aux[i] -= .5 * cp.asarray(int2c2e_ip1_per_atom(auxmol, dm_aux))
    ej += ej_aux.get()
    t0 = log.timer_debug1('contract int2c2e_ip1', *t0)
    return ej

def _factorize_multiple_dm(mol, dm_pair, hermi):
    dm1_factor_r = dm2_factor_r = None
    if isinstance(dm_pair, cp.ndarray):
        res = _factorize_dm(mol, dm_pair, hermi)
        if dm_pair.ndim == 2: # dm pair employs two identical density matrices
            dm1_factor_l, dm1_factor_r = dm2_factor_l, dm2_factor_r = res
        else:
            dm1_factor_l, dm2_factor_l = res[0]
            dm1_factor_r, dm2_factor_r = res[1]
    else:
        dm1_factor_l, dm1_factor_r = _factorize_dm(mol, dm_pair[0], hermi)
        dm2_factor_l, dm2_factor_r = _factorize_dm(mol, dm_pair[1], hermi)
    return dm1_factor_l, dm1_factor_r, dm2_factor_l, dm2_factor_r

class Gradients(tdrhf_grad.Gradients):

    _keys = {'with_df', 'auxbasis_response'}

    auxbasis_response = True

    def check_sanity(self):
        assert isinstance(self.base._scf, df.df_jk._DFHF)
        assert isinstance(self.base, tdrhf.TDHF) or isinstance(self.base, tdrhf.TDA)

    def get_veff(self, mol, dm, j_factor=1, k_factor=1, omega=0,
                 hermi=0, verbose=None):
        warnings.warn('Use jk_energy_per_atom method instead',
                      DeprecationWarning, stacklevel=2)
        ejk = self.jk_energy_per_atom(
            dm, j_factor, k_factor, omega, hermi, verbose)
        return ejk * .5

    def jk_energy_per_atom(self, dms, j_factor=None, k_factor=None,
                           omega=None, lr_factor=None, sr_factor=None,
                           hermi=0, verbose=None):
        '''
        Computes the sum of first-order derivatives of J/K contributions for
        multiple density matrices.

        Args:
            dms:
                A list of density-matrices
            j_factor :
                A list of factors for Coulomb (J) term
            k_factor :
                A list of factors for Coulomb (K) term
            hermi :
                An overall symmetry code for all density matrices

        Returns:
            An array of shape (Natm, 3).
        '''
        return self.jk_energies_per_atom(dms, j_factor, k_factor,
                                         omega, lr_factor, sr_factor,
                                         sum_results=True, verbose=verbose)

    def jk_energies_per_atom(self, dm_list, j_factor=None, k_factor=None,
                             omega=None, lr_factor=None, sr_factor=None,
                             hermi=0, sum_results=False, verbose=None):
        '''
        Computes a set of first-order derivatives of J/K contributions for each
        element (density matrix or a pair of density matrices) in dm_pairs.

        This function supports evaluating multiple sets of energy derivatives in a
        single call. Additionally, for each set, the two density matrices for the
        four-index Coulomb integrals can be different.

        Args:
            dm_list :
                A list of density-matrix-pairs [[dm, dm], [dm, dm], ...].
                Each element corresponds to one set of energy derivative.
            j_factor :
                A list of factors for Coulomb (J) term
            k_factor :
                A list of factors for Coulomb (K) term
            hermi :
                An integer or a list of integer to indicate whether the density
                matrices are symmetric for each set . If an integer is specified,
                the same symmetry code is applied to all density matrices.
            sum_results : bool
                If True, aggregate all sets of derivatives into a single result.

        Returns:
            An array of shape (*, Natm, 3) if sum_results is False; otherwise,
            an array of shape (Natm, 3).
        '''
        assert self.auxbasis_response
        mf = self.base._scf
        mol = mf.with_df.mol
        auxmol = mf.with_df.auxmol
        mf.with_df.reset() # Release GPU memory
        with mol.with_range_coulomb(omega), auxmol.with_range_coulomb(omega):
            sorted_mol = SortedMole.from_mol(mol, decontract=True)
            int3c2e_opt = Int3c2eOpt(sorted_mol, auxmol).build()

        if (sum_results and
            # When the input is a list, each density matrix is applied twice in
            # a symmetric manner for computing the J and K contributions.
            isinstance(dm_list, cp.ndarray) and dm_list.ndim < 4):
            if not isinstance(hermi, int):
                hermi = all(x == 1 for x in hermi)
            return _jk_energy_per_atom(
                int3c2e_opt, dm_list, j_factor, k_factor, hermi,
                omega=omega, lr_factor=lr_factor, sr_factor=sr_factor,
                verbose=verbose)

        ejk = _jk_energies_per_atom(
            int3c2e_opt, dm_list, j_factor, k_factor, sum_results,
            verbose=verbose, omega=omega, lr_factor=lr_factor, sr_factor=sr_factor)
        return ejk

Grad = Gradients
