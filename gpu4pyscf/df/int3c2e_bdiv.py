# Copyright 2025 The PySCF Developers. All Rights Reserved.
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
3-center 2-electron Coulomb integral helper functions
'''

import ctypes
import math
import numpy as np
import cupy as cp
import warnings
from pyscf import lib
from pyscf.lib.parameters import ANGULAR
from pyscf import gto
from pyscf.gto.mole import (
    ANG_OF, ATOM_OF, PTR_COORD, PTR_EXP, NPRIM_OF, NCTR_OF, conc_env)
from gpu4pyscf.lib.rys import _get_rys_table
from gpu4pyscf.lib import logger
from gpu4pyscf.lib.cupy_helper import (
    load_library, contract, dist_matrix, asarray, hermi_triu, transpose_sum,
    ndarray, get_avail_mem)
from gpu4pyscf.lib.utils import splits_by_blocksize
from gpu4pyscf.lib import multi_gpu
from gpu4pyscf.gto.mole import (
    PTR_BAS_COORD, SortedMole, RysIntEnvVars, PBCIntEnvVars,
    extract_pgto_params, groupby, _split_l_ctr_groups)
from gpu4pyscf.scf.jk import (
    _nearest_power2, _scale_sp_ctr_coeff, _cache_q_cond_and_non0pairs,
    _check_rsh_factors, SHM_SIZE, libvhf_rys)
from gpu4pyscf.__config__ import props as gpu_specs

__all__ = [
    'aux_e2',
]

LMAX = 4
L_AUX_MAX = 6
GOUT_WIDTH = 54
THREADS = 256
POOL_SIZE = 25600

libvhf_rys.pair_recontraction_gather_info.restype = ctypes.c_int
libvhf_rys.recontract_ao_pair_gather.restype = ctypes.c_int

def aux_e2(mol, auxmol, omega=None, lr_factor=None, sr_factor=None):
    r'''
    3-center integrals (ij|k). The auxiliary basis functions are
    placed at the second electron.
    '''
    int3c2e_opt = Int3c2eOpt(mol, auxmol).build()
    eval_j3c, aux_sorting = int3c2e_opt.int3c2e_evaluator(
        reorder_aux=True, cart=mol.cart,
        omega=omega, lr_factor=lr_factor, sr_factor=sr_factor)[:2]
    aux_coef = int3c2e_opt.aux_coeff
    aux_coef, tmp = cp.empty_like(aux_coef), aux_coef
    aux_coef[aux_sorting] = tmp
    j3c = eval_j3c()
    j3c = j3c.dot(aux_coef)

    nao = mol.nao
    naux = auxmol.nao
    pair_address = int3c2e_opt.pair_and_diag_indices(cart=mol.cart)[0]
    rows, cols = divmod(pair_address, nao)
    out = cp.zeros((nao, nao, naux))
    out[cols,rows] = j3c
    out[rows,cols] = j3c
    return out

def compressed_aux_e2(mol, auxmol, omega=None, lr_factor=None, sr_factor=None):
    r'''
    Returns compressed_int3c, rows, cols. The compressed_int3c stores the
    3-center integrals (ij|k) compressed on the orbital-pair dimensions.
    The addresses of the non-zero pairs are stored in the rows and cols indices.
    The 3-center integral tensor can be restored by:
        int3c[rows,cols] = compressed_int3c
    '''
    int3c2e_opt = Int3c2eOpt(mol, auxmol).build()
    eval_j3c, aux_sorting = int3c2e_opt.int3c2e_evaluator(
        reorder_aux=True, cart=mol.cart,
        omega=omega, lr_factor=lr_factor, sr_factor=sr_factor)[:2]
    aux_coef = int3c2e_opt.auxmol.ctr_coeff
    aux_coef, tmp = cp.empty_like(aux_coef), aux_coef
    aux_coef[aux_sorting] = tmp
    j3c = eval_j3c()
    j3c = j3c.dot(aux_coef)
    pair_address = int3c2e_opt.pair_and_diag_indices(cart=mol.cart)[0]
    rows, cols = divmod(pair_address, mol.nao)
    return j3c, rows, cols

def contract_int3c2e_dm(mol, auxmol, dm, hermi=0, int3c2e_opt=None):
    if int3c2e_opt is None:
        int3c2e_opt = Int3c2eOpt(mol, auxmol).build()
    dm = int3c2e_opt.mol.apply_C_mat_CT(dm)
    auxvec = int3c2e_opt.contract_dm(dm, hermi)
    return int3c2e_opt.auxmol.apply_CT_dot(auxvec, axis=-1)

def contract_int3c2e_auxvec(mol, auxmol, auxvec, sort_output=True,
                            int3c2e_opt=None):
    if int3c2e_opt is None:
        int3c2e_opt = Int3c2eOpt(mol, auxmol).build()
    auxvec = int3c2e_opt.auxmol.apply_C_dot(auxvec, axis=-1)
    vj = int3c2e_opt.contract_auxvec(auxvec)
    if sort_output:
        vj = int3c2e_opt.mol.apply_CT_mat_C(vj)
    return vj

class Int3c2eOpt:
    def __init__(self, mol, auxmol):
        self.mol = mol
        self.auxmol = auxmol
        self._int3c2e_envs = None
        self.bas_ij_cache = None

    def build(self, cutoff=1e-14, tril=True):
        auxmol = self.auxmol = SortedMole.from_cell(self.auxmol)
        mol = SortedMole.from_cell(self.mol)
        assert mol.uniq_l_ctr[:,0].max() <= LMAX
        assert auxmol.uniq_l_ctr[:,0].max() <= L_AUX_MAX

        # If a l_ctr group has too many shells, the ao_pair batching in
        # evaluator method may fail.
        group_size = int((get_avail_mem() * .2 / (8 * auxmol.nao))**.5)
        ls = mol.uniq_l_ctr[:,0]
        nf = (ls + 1) * (ls + 2) // 2
        group_nao = np.bincount(mol.contraction_group_ids,
                                weights=mol.l_ctr_counts * nf)
        if group_nao.max() > group_size:
            mol = SortedMole.from_mol(mol.mol, group_size=group_size)
        self.mol = mol

        _atm, _bas, _env = conc_env(
            mol._atm, mol._bas, _scale_sp_ctr_coeff(mol),
            auxmol._atm, auxmol._bas, _scale_sp_ctr_coeff(auxmol))
        #NOTE: PTR_BAS_COORD is not updated in conc_env()
        off = _bas[mol.nbas,PTR_EXP] - auxmol._bas[0,PTR_EXP]
        _bas[mol.nbas:,PTR_BAS_COORD] += off
        ao_loc = mol.ao_loc
        aux_loc = auxmol.ao_loc
        ao_loc = cp.asarray(_conc_locs(ao_loc, aux_loc), dtype=np.int32)
        self._int3c2e_envs = RysIntEnvVars.new(
            mol.natm, mol.nbas, _atm, _bas, _env, ao_loc)

        bas_pair_cache = _cache_q_cond_and_non0pairs(
            mol, self._int3c2e_envs, cutoff, tril=tril)
        self.bas_ij_cache = {
            k: cp.sort(v[0]) for k, v in mol.iter_pair_by_contraction_group(bas_pair_cache)}
        return self

    @property
    def int3c2e_envs(self):
        _int3c2e_envs = self._int3c2e_envs
        if _int3c2e_envs is None or cp.cuda.device.get_device_id() == _int3c2e_envs.device.id:
            return self._int3c2e_envs
        return _int3c2e_envs.copy()

    def int3c2e_evaluator(self, ao_pair_batch_size=None, aux_batch_size=None,
                          reorder_aux=False, cart=None,
                          return_clone_context=False, clone_context=None,
                          omega=None, lr_factor=None, sr_factor=None):
        """Create an evaluator with contraction-group pair boundaries.

        ao_pair_batch_size is a target; a complete contraction-group pair may
        exceed it. Without a limit, all pairs are evaluated in one batch.
        """
        if self._int3c2e_envs is None:
            self.build()
        mol = self.mol
        auxmol = self.auxmol
        omega, lr_factor, sr_factor = _check_rsh_factors(mol, omega, lr_factor, sr_factor)

        nsp_per_block, gout_stride, shm_size = int3c2e_scheme(
            short_range=omega < 0 and lr_factor != 0, gout_width=54, cache_cart_idx=True)
        gout_stride = cp.asarray(gout_stride, dtype=np.int32)
        lmax = mol.uniq_l_ctr[:,0].max()
        laux = auxmol.uniq_l_ctr[:,0].max()
        shm_size_max = shm_size[:laux+1,:lmax+1,:lmax+1].max()

        if clone_context is None:
            if cart is None:
                cart = mol.mol.cart

            bas_ij_cache = self.bas_ij_cache
            # Bound pair work alongside the auxiliary-shell task subdivision.
            pair_batch_size = np.minimum(nsp_per_block[0]*4,
                                         np.maximum(nsp_per_block[0]//4, 16))
            bas_ij_idx, shl_pair_offsets = mol.aggregate_shl_pairs(
                bas_ij_cache, pair_batch_size)
            ao_pair_loc = get_ao_pair_loc(mol.uniq_l_ctr[:,0], bas_ij_cache, cart)
            nao_pair = ao_pair_loc[-1].get()

            if ao_pair_batch_size is None or nao_pair <= ao_pair_batch_size:
                pair_splits = np.array([0, len(shl_pair_offsets)-1])
                ao_pair_offsets = np.array([0, nao_pair])

            else:
                # A batch contains a complete contraction-group pair, so its
                # AO pairs can be recontracted without another batch's data.
                batch_offsets = contraction_group_pair_offsets(
                    bas_ij_cache, mol.contraction_group_ids)
                ao_pair_offsets = ao_pair_loc[shl_pair_offsets].get()
                pair_splits = np.searchsorted(shl_pair_offsets.get(), batch_offsets)
                ao_pair_offsets = ao_pair_offsets[pair_splits]

            l_ctr_aux_offsets = np.append(0, np.cumsum(auxmol.l_ctr_counts))
            uniq_l_ctr_aux = auxmol.uniq_l_ctr
            aux_loc = auxmol.ao_loc
            if aux_batch_size is None:
                # Follow df.j_engine_3c2e.Int3c2eOpt.contract_auxvec's 16-shell tasks.
                uniq_l_ctr_aux, aux_counts = _split_l_ctr_groups(
                    auxmol.uniq_l_ctr, auxmol.l_ctr_counts, [16]*(laux+1))
                l_ctr_aux_offsets = np.append(0, np.cumsum(aux_counts))
                ksh_offsets_cpu = l_ctr_aux_offsets
                aux_splits = [0, len(ksh_offsets_cpu)-1]
            else:
                l_ctr_aux_offsets, uniq_l_ctr_aux = _split_l_ctr_pattern(
                    l_ctr_aux_offsets, uniq_l_ctr_aux, aux_batch_size)
                ksh_offsets_cpu = l_ctr_aux_offsets
                aux_splits = splits_by_blocksize(aux_loc[ksh_offsets_cpu], aux_batch_size)
            aux_offsets = aux_loc[ksh_offsets_cpu[aux_splits]]
            if reorder_aux:
                aux_sorting = argsort_aux(l_ctr_aux_offsets, uniq_l_ctr_aux)
            else:
                aux_sorting = slice(aux_loc[-1])

            # Save the context for rebuilding evaluate_j3c on multiple GPUs
            clone_context = (bas_ij_idx, shl_pair_offsets, pair_splits, cart,
                             ksh_offsets_cpu, aux_splits, aux_sorting)
        else:
            # Restore the context for running evaluate_j3c on multiple GPUs
            bas_ij_idx, shl_pair_offsets, pair_splits, cart, \
                    ksh_offsets_cpu, aux_splits, aux_sorting = clone_context

            bas_ij_idx = cp.asarray(bas_ij_idx)
            shl_pair_offsets = cp.asarray(shl_pair_offsets)

            ish, jsh = divmod(bas_ij_idx, mol.nbas)
            ls = mol._bas[:,ANG_OF]
            if cart:
                nf = cp.asarray((ls + 1) * (ls + 2) // 2)
            else:
                nf = cp.asarray(ls * 2 + 1)
            ao_pair_counts = nf[ish] * nf[jsh]
            ao_pair_loc = cp.asarray(cp.concatenate(
                (cp.zeros(1, dtype=ao_pair_counts.dtype), ao_pair_counts.cumsum())), dtype=np.int32)
            ao_pair_offsets = ao_pair_loc[shl_pair_offsets[pair_splits]].get()

            aux_loc = auxmol.ao_loc
            aux_offsets = aux_loc[ksh_offsets_cpu[aux_splits]]
            if isinstance(aux_sorting, (np.ndarray, cp.ndarray)):
                # aux_sorting can be a slice() instance
                aux_sorting = cp.asarray(aux_sorting)

        ksh_offsets_gpu = cp.asarray(ksh_offsets_cpu+mol.nbas, dtype=np.int32)
        shl_pair_batches = len(ao_pair_offsets) - 1
        aux_batches = len(aux_offsets) - 1
        logger.debug1(self.mol, 'sp_batches = %d, ksh_batches = %d',
                      shl_pair_batches, aux_batches)

        workers = gpu_specs['multiProcessorCount']
        pool = cp.empty(workers * POOL_SIZE + 1)
        kern = libvhf_rys.fill_int3c2e
        int3c2e_envs = self.int3c2e_envs
        if omega < 0 and lr_factor == 0:
            int3c2e_envs.rys = _get_rys_table(lmax + laux // 2 + 1)

        def evaluate_j3c(shl_pair_batch_id=0, aux_batch_id=0, out=None):
            pair_split0 = pair_splits[shl_pair_batch_id]
            pair_split1 = pair_splits[shl_pair_batch_id+1]
            ao_pair_offset = ao_pair_offsets[shl_pair_batch_id]
            nao_pair = ao_pair_offsets[shl_pair_batch_id+1] - ao_pair_offset

            aux_split0 = aux_splits[aux_batch_id]
            aux_split1 = aux_splits[aux_batch_id+1]
            ksh0 = ksh_offsets_cpu[aux_split0]
            ksh1 = ksh_offsets_cpu[aux_split1]
            aux_ao_offset = aux_loc[ksh0]
            naux = aux_loc[ksh1] - aux_ao_offset
            out = ndarray((nao_pair, naux), buffer=out)
            if not cart:
                out[:] = 0.
            if out.size == 0:
                return out
            err = kern(
                ctypes.cast(out.data.ptr, ctypes.c_void_p),
                ctypes.byref(int3c2e_envs),
                ctypes.cast(pool.data.ptr, ctypes.c_void_p),
                ctypes.c_double(omega),
                ctypes.c_double(lr_factor), ctypes.c_double(sr_factor),
                ctypes.c_int(shm_size_max),
                ctypes.c_int(pair_split1 - pair_split0),
                ctypes.c_int(aux_split1 - aux_split0),
                ctypes.cast(shl_pair_offsets[pair_split0:].data.ptr, ctypes.c_void_p),
                ctypes.cast(bas_ij_idx.data.ptr, ctypes.c_void_p),
                ctypes.cast(ksh_offsets_gpu[aux_split0:].data.ptr, ctypes.c_void_p),
                ctypes.cast(gout_stride.data.ptr, ctypes.c_void_p),
                ctypes.cast(ao_pair_loc.data.ptr, ctypes.c_void_p),
                ctypes.c_int(ao_pair_offset), ctypes.c_int(aux_ao_offset),
                ctypes.c_int(naux), ctypes.c_int(reorder_aux),
                ctypes.c_int(not cart),
                ctypes.c_void_p(cp.cuda.get_current_stream().ptr))
            if err != 0:
                raise RuntimeError('fill_int3c2e kernel failed')
            return out


        if return_clone_context:
            return (evaluate_j3c, aux_sorting, ao_pair_offsets, aux_offsets,
                    clone_context)
        else:
            return evaluate_j3c, aux_sorting, ao_pair_offsets, aux_offsets

    def int3c2e_bdiv_generator(self, cutoff=1e-14, batch_size=None, verbose=None):
        '''An iterator to generate eri3c blocks using the block-divergent
        integral parallelism
        '''
        warnings.warn('int3c2e_bdiv_generator is deprecated')
        evaluate_j3c, _, _, aux_offsets = self.int3c2e_evaluator(
            aux_batch_size=batch_size, reorder_aux=False)
        aux_batches = len(aux_offsets) - 1
        for batch_id in range(aux_batches):
            yield evaluate_j3c(aux_batch_id=batch_id)

    def create_ao_pair_mapping(self):
        warnings.warn('create_ao_pair_mapping is deprecated')
        return self.pair_and_diag_indices(original_ao_order=True)[0]

    @property
    def coeff(self):
        return self.mol.ctr_coeff

    @property
    def aux_coeff(self):
        return self.auxmol.ctr_coeff

    def contract_dm(self, dm, hermi=0):
        if self._int3c2e_envs is None:
            self.build()
        log = logger.new_logger(self.mol)
        t0 = log.init_timer()
        mol = self.mol
        nao = mol.nao
        auxmol = self.auxmol
        assert dm.shape[-1] == nao, 'Requires transforming dm: mol.apply_C_mat_CT(dm)'
        assert dm.dtype == np.float64
        assert dm.flags.c_contiguous
        nbas_aux = auxmol.nbas
        if hermi != 1:
            dm = transpose_sum(dm)

        dm_ndim = dm.ndim
        if dm_ndim == 2:
            dm = dm[None]
        n_dm = len(dm)
        dm = cp.asarray(dm.reshape(n_dm,nao,nao), order='C')

        nsp_per_block, gout_stride, shm_size = int3c2e_scheme(
            cache_cart_idx=True)
        lmax = mol.uniq_l_ctr[:,0].max()
        laux = auxmol.uniq_l_ctr[:,0].max()
        shm_size_max = shm_size[:laux+1,:lmax+1,:lmax+1].max()
        bas_ij_idx, shl_pair_offsets = mol.aggregate_shl_pairs(
            self.bas_ij_cache, nsp_per_block[0]*16)
        gout_stride = cp.asarray(gout_stride, dtype=np.int32)

        int3c2e_envs = self.int3c2e_envs
        if mol.omega < 0:
            int3c2e_envs.rys = _get_rys_table(lmax + laux // 2 + 1)
        naux = auxmol.nao
        vj_aux = cp.zeros((n_dm, naux))
        err = libvhf_rys.contract_int3c2e_dm(
            ctypes.cast(vj_aux.data.ptr, ctypes.c_void_p),
            ctypes.cast(dm.data.ptr, ctypes.c_void_p),
            ctypes.c_int(n_dm), ctypes.c_int(naux),
            ctypes.byref(int3c2e_envs), ctypes.c_int(shm_size_max),
            ctypes.c_int(nbas_aux),
            ctypes.c_int(len(shl_pair_offsets) - 1),
            ctypes.cast(shl_pair_offsets.data.ptr, ctypes.c_void_p),
            ctypes.cast(bas_ij_idx.data.ptr, ctypes.c_void_p),
            ctypes.cast(gout_stride.data.ptr, ctypes.c_void_p),
            ctypes.c_void_p(cp.cuda.get_current_stream().ptr))
        if err != 0:
            raise RuntimeError('contract_int3c2e_dm failed')
        if hermi == 1:
            vj_aux *= 2
        if dm_ndim == 2:
            vj_aux = vj_aux[0]
        log.timer_debug1('processing contract_int3c2e_dm', *t0)
        return vj_aux

    def contract_auxvec(self, auxvec):
        if self._int3c2e_envs is None:
            self.build()
        log = logger.new_logger(self.mol)
        t0 = log.init_timer()
        mol = self.mol
        auxmol = self.auxmol
        naux = auxmol.nao
        assert auxvec.shape[-1] == naux

        auxvec_ndim = auxvec.ndim
        auxvec = cp.asarray(auxvec.reshape(-1,naux), order='C')
        n_dm = len(auxvec)
        lmax = mol.uniq_l_ctr[:,0].max()
        laux = auxmol.uniq_l_ctr[:,0].max()

        dm_batch_size = 4
        nfk_max = (laux + 1) * (laux + 2) // 2
        sizeof_float64 = 8
        shm_size = SHM_SIZE - dm_batch_size*nfk_max * sizeof_float64
        nsp_per_block, gout_stride, shm_size = int3c2e_scheme(
            shm_size=shm_size,
            gout_width=36, cache_cart_idx=True)
        shm_size_max = shm_size[:laux+1,:lmax+1,:lmax+1].max()
        shm_size_max += dm_batch_size*nfk_max * sizeof_float64
        bas_ij_idx, shl_pair_offsets = mol.aggregate_shl_pairs(
            self.bas_ij_cache, nsp_per_block[0]*4)
        gout_stride = cp.asarray(gout_stride, dtype=np.int32)

        # Split auxbasis into small batches for load balance
        _, aux_counts = _split_l_ctr_groups(
            auxmol.uniq_l_ctr, auxmol.l_ctr_counts, [16]*(laux+1))
        l_ctr_aux_offsets = np.append(0, np.cumsum(aux_counts))
        ksh_offsets = cp.asarray(l_ctr_aux_offsets + mol.nbas, dtype=np.int32)
        log.debug1('sp_blocks = %d, ksh_blocks = %d, shm_size = %d B',
                   len(shl_pair_offsets)-1, len(ksh_offsets)-1, shm_size_max)

        int3c2e_envs = self.int3c2e_envs
        if mol.omega < 0:
            int3c2e_envs.rys = _get_rys_table(lmax + laux // 2 + 1)
        nao = mol.nao
        vj = cp.zeros((n_dm, nao, nao))
        err = libvhf_rys.contract_int3c2e_auxvec(
            ctypes.cast(vj.data.ptr, ctypes.c_void_p),
            ctypes.cast(auxvec.data.ptr, ctypes.c_void_p),
            ctypes.c_int(n_dm), ctypes.c_int(naux),
            ctypes.byref(int3c2e_envs), ctypes.c_int(shm_size_max),
            ctypes.c_int(len(shl_pair_offsets) - 1),
            ctypes.c_int(len(ksh_offsets) - 1),
            ctypes.cast(shl_pair_offsets.data.ptr, ctypes.c_void_p),
            ctypes.cast(ksh_offsets.data.ptr, ctypes.c_void_p),
            ctypes.cast(bas_ij_idx.data.ptr, ctypes.c_void_p),
            ctypes.cast(gout_stride.data.ptr, ctypes.c_void_p),
            ctypes.c_void_p(cp.cuda.get_current_stream().ptr))
        if err != 0:
            raise RuntimeError('contract_int3c2e_auxvec kernel failed')
        log.timer_debug1('processing contract_int3c2e_auxvec', *t0)

        vj = hermi_triu(vj, inplace=True)
        if auxvec_ndim == 1:
            vj = vj[0]
        return vj

    def orbital_pair_cart2sph(self, compressed_eri3c):
        '''Transforms the AO of the compressed eri3c from Cartesian to spherical basis'''
        mol = self.mol
        uniq_l = mol.uniq_l_ctr[:,0]
        bas_ij_cache = self.bas_ij_cache
        bas_ij_idx = mol.aggregate_shl_pairs(bas_ij_cache, 1000000000)[0]
        cart_pair_loc = get_ao_pair_loc(uniq_l, bas_ij_cache, cart=True)
        assert compressed_eri3c.shape[0] == cart_pair_loc[-1].get(), \
                'compressed_eri3c might be already transformed into spherical GTOs'

        sph_pair_loc = get_ao_pair_loc(uniq_l, bas_ij_cache, cart=False)
        nao_pair = sph_pair_loc[-1].get()
        naux = compressed_eri3c.shape[1]
        out = cp.zeros((nao_pair, naux))
        envs = PBCIntEnvVars.from_RysIntEnvs(self.int3c2e_envs)
        assert envs.nbas == mol.nbas
        compressed = 1
        libvhf_rys.int3c2e_cart2sph(
            ctypes.cast(out.data.ptr, ctypes.c_void_p),
            ctypes.cast(compressed_eri3c.data.ptr, ctypes.c_void_p),
            ctypes.byref(envs),
            ctypes.cast(bas_ij_idx.data.ptr, ctypes.c_void_p),
            ctypes.cast(sph_pair_loc.data.ptr, ctypes.c_void_p),
            ctypes.cast(cart_pair_loc.data.ptr, ctypes.c_void_p),
            ctypes.c_int(len(bas_ij_idx)),
            ctypes.c_int(naux), ctypes.c_int(0), ctypes.c_int(compressed),
            ctypes.c_void_p(cp.cuda.get_current_stream().ptr))
        return out

    def pair_and_diag_indices(self, cart=None, original_ao_order=True):
        '''
        original_ao_order:
            controls whether to produce pair addresses corresponding to the
            original Mole (without sorting basis).
        '''
        mol = self.mol
        if cart is None:
            cart = mol.mol.cart
        nbas = mol.nbas
        ao_loc = mol.ao_loc_nr(cart=cart)
        nao = int(ao_loc[-1])
        ao_loc = cp.asarray(ao_loc)
        uniq_l = mol.uniq_l_ctr[:,0]
        if cart:
            nf = (uniq_l + 1) * (uniq_l + 2) // 2
        else:
            nf = uniq_l * 2 + 1
        carts = [cp.arange(n) for n in nf]
        # diag stores the indices for cderi_row that corresponds to
        # the diagonal blocks. Note this index array can contain some of the
        # off-diagonal elements which happen to be the off-diagonal elements
        # while within the diagonal blocks.
        offset = 0
        diag = []
        ao_pair_addresses = []
        for (i, j), bas_ij in self.bas_ij_cache.items():
            ish, jsh = divmod(bas_ij, nbas)
            iaddr = ao_loc[ish,None] + carts[i]
            jaddr = ao_loc[jsh,None] + carts[j]
            ao_pair_addresses.append((iaddr[:,None,:] * nao + jaddr[:,:,None]).ravel())
            if i == j: # the diagonal blocks
                nfi = nf[i]
                idx = cp.where(ish == jsh)[0]
                addr = offset + idx[:,None] * (nfi*nfi) + cp.arange(nfi*nfi)
                diag.append(addr.ravel())
            offset += len(bas_ij) * nf[i] * nf[j]
        ao_pair_addresses = cp.hstack(ao_pair_addresses)
        diag = cp.hstack(diag)

        if original_ao_order:
            ao_idx_mapping = np.empty(nao, dtype=int)
            ao_idx_mapping[mol.get_ao_idx(cart)] = np.arange(nao)
            ao_idx_mapping = cp.array(ao_idx_mapping)
            i, j = divmod(ao_pair_addresses, nao)
            ao_pair_addresses = ao_idx_mapping[i] * nao + ao_idx_mapping[j]

        return ao_pair_addresses, diag

def _conc_locs(ao_loc1, ao_loc2):
    return np.append(ao_loc1[:-1], ao_loc1[-1] + ao_loc2)

class Int3c2eEnvVars(ctypes.Structure):
    _fields_ = [
        ('natm', ctypes.c_int),
        ('nbas', ctypes.c_int),
        ('atm', ctypes.c_void_p),
        ('bas', ctypes.c_void_p),
        ('env', ctypes.c_void_p),
        ('ao_loc', ctypes.c_void_p),
        ('log_cutoff', ctypes.c_float),
    ]

    @classmethod
    def new(cls, natm, nbas, atm, bas, env, ao_loc, log_cutoff):
        obj = Int3c2eEnvVars(natm, nbas, atm.data.ptr, bas.data.ptr,
                             env.data.ptr, ao_loc.data.ptr, log_cutoff)
        # Keep a reference to these arrays, prevent releasing them upon returning
        obj._env_ref_holder = (atm, bas, env, ao_loc)
        obj._device = cp.cuda.device.get_device_id()
        return obj

    def copy(self):
        atm, bas, env, ao_loc = self._env_ref_holder
        atm = cp.asarray(atm)
        bas = cp.asarray(bas)
        env = cp.asarray(env)
        ao_loc = cp.asarray(ao_loc)
        return Int3c2eEnvVars.new(self.natm, self.nbas, atm, bas, env, ao_loc,
                                  self.log_cutoff)

def int3c2e_scheme(*, short_range=False, shm_size=SHM_SIZE, gout_width=None,
                   gout_ndim='ijk', deriv=None, cache_cart_idx=False,
                   angular_inc=None):
    if deriv is None:
        deriv = (0, 0, 0)
    if angular_inc is None:
        angular_inc = sum(deriv)
    i_inc, j_inc, k_inc = deriv

    li = np.arange(LMAX+1)[:,None]
    lj = np.arange(LMAX+1)
    lk = np.arange(L_AUX_MAX+1)[:,None,None]
    nfi = (li + 1) * (li + 2) // 2
    nfj = (lj + 1) * (lj + 2) // 2
    nfk = (lk + 1) * (lk + 2) // 2
    order = angular_inc + li + lj + lk
    nroots = order//2 + 1
    if short_range:
        nroots *= 2
    g_size = (li+1+i_inc)*(lj+1+j_inc)*(lk+1+k_inc)
    unit = g_size*3 + nroots*2 + 6
    shm_size = shm_size - 1024
    nsp_max = _nearest_power2(shm_size // (unit*8))
    nsp_per_block = THREADS
    if gout_width is not None:
        if gout_ndim == 'ij':
            gout_size = nfi * nfj
        elif gout_ndim == 'k':
            gout_size = nfk
        else:
            gout_size = nfi * nfj * nfk
        gout_stride = (gout_size + gout_width-1) // gout_width
        # Round up to the next 2^n
        gout_stride = _nearest_power2(gout_stride, return_leq=False)
        nsp_per_block = THREADS // gout_stride
    nsp_per_block = np.minimum(nsp_max, nsp_per_block)
    gout_stride = cp.asarray(THREADS // nsp_per_block, dtype=np.int32)
    shm_size = nsp_per_block * (unit*8)
    if cache_cart_idx:
        shm_size += (nfi + nfj + nfk) * 3 * 4
    return nsp_per_block, gout_stride, shm_size

def _split_l_ctr_pattern(l_ctr_offsets, uniq_l_ctr, batch_size):
    '''
    Split l_ctr patterns into smaller chunks.
    '''
    l = uniq_l_ctr[:,0]
    nf = (l + 1) * (l + 2) // 2
    l_ctr_counts = l_ctr_offsets[1:] - l_ctr_offsets[:-1]
    if any(l_ctr_counts * nf > batch_size):
        counts = l_ctr_counts.tolist()
        repeats = []
        for i, count in enumerate(l_ctr_counts):
            mxshl_in_batch = max(batch_size // nf[i], 1)
            repeat, remainder = divmod(count, mxshl_in_batch)
            expand = [mxshl_in_batch] * repeat
            if remainder != 0:
                expand.append(remainder)
                repeat += 1
            counts[i] = expand
            repeats.append(repeat)
        l_ctr_counts = np.hstack(counts)
        l_ctr_offsets = np.append(0, np.cumsum(l_ctr_counts))
        uniq_l_ctr = np.repeat(uniq_l_ctr, repeats, axis=0)
    return l_ctr_offsets, uniq_l_ctr

def argsort_aux(l_ctr_aux_offsets, uniq_l_ctr_aux):
    '''
    The auxiliary functions are sorted to
    [s,s,s,...,px,px,px,...,py,py,py,...,pz,pz,pz,...] than the
    conventional order [s,s,...,px,py,pz,px,py,pz,pz,...]. This function returns
    aux_sorting which maps the addresses of the two storge formats.
    Specifically, array_sss_pxpypz_pxpypz = array_sss_pxpx_pypy_pzpz[aux_sorting]
    '''
    l = uniq_l_ctr_aux[:,0]
    nf = (l + 1) * (l + 2) // 2
    aux0 = aux1 = 0
    aux_sorting = []
    nksh = l_ctr_aux_offsets[1:] - l_ctr_aux_offsets[:-1]
    for k, lk, in enumerate(uniq_l_ctr_aux[:,0]):
        aux0, aux1 = aux1, aux1 + nf[k] * nksh[k]
        aux_sorting.append(np.arange(aux0, aux1).reshape(nf[k], nksh[k]).T.ravel())
    return cp.asarray(np.hstack(aux_sorting))

def contraction_group_pair_offsets(bas_ij_cache, contraction_group_ids):
    """Return shell-pair offsets delimiting nonempty contraction-group pairs.

    bas_ij_cache maps shell-pattern pairs (i, j) to shell-pair arrays. Its
    entries must already be ordered by contraction-group pairs, as returned by
    iter_pair_by_contraction_group. The cache is not reordered: its order may
    already determine integral rows and lattice-image offsets.

    The returned NumPy array starts at zero and ends at the total number of
    shell pairs. Empty groups are skipped; an empty cache returns [0]. These
    are shell-pair offsets, not AO-pair offsets or kernel block indices.
    """
    ids = contraction_group_ids
    offsets = [0]
    count = 0
    last_key = None
    for (i, j), pairs in bas_ij_cache.items():
        key = (ids[i], ids[j])
        if key != last_key:
            if count != offsets[-1]:
                offsets.append(count)
            last_key = key
        count += len(pairs)
    if count != offsets[-1]:
        offsets.append(count)
    return np.asarray(offsets, dtype=np.int64)

def get_ao_pair_loc(uniq_l, bas_ij_cache, cart=True):
    '''
    For each primitive shell-pair in bas_ij_idx, ao_pair_loc points to the
    addresses of first element for the contracted pair-GTOs. In each
    shell-pair, there are nfij elements. Note, the nfij elements are
    sorted as [nfj,nfi] (in F-order).
    '''
    if cart:
        nf = (uniq_l + 1) * (uniq_l + 2) // 2
    else:
        nf = uniq_l * 2 + 1
    ao_pair_loc = []
    p0 = p1 = 0
    for (i, j), bas_ij in bas_ij_cache.items():
        nfij = nf[i] * nf[j]
        p0, p1 = p1, p1 + nfij * len(bas_ij)
        ao_pair_loc.append(cp.arange(p0, p1, nfij, dtype=np.int32))
    ao_pair_loc.append(np.int32(p1))
    ao_pair_loc = cp.hstack(ao_pair_loc, dtype=np.int32)
    return ao_pair_loc

def int2c2e(mol, sort_output=True,
            omega=None, lr_factor=None, sr_factor=None):
    '''2c2e Coulomb integrals for the auxiliary basis set'''
    from gpu4pyscf.pbc.df.int2c2e import int2c2e
    return int2c2e(mol, omega=omega, lr_factor=lr_factor, sr_factor=sr_factor)

def int2c2e_ip1(mol, sort_output=True,
                omega=None, lr_factor=None, sr_factor=None):
    '''2c2e Coulomb integrals for the auxiliary basis set'''
    from gpu4pyscf.pbc.df.int2c2e import int2c2e_ip1
    return int2c2e_ip1(mol, sort_output=sort_output,
                       omega=omega, lr_factor=lr_factor, sr_factor=sr_factor)

def int2c2e_ip1_per_atom(auxmol, dm, omega=None, lr_factor=None, sr_factor=None):
    '''Computes the first-order derivatives of the Coulomb energy per atom for
    the auxiliary basis set'''
    from gpu4pyscf.pbc.df.int2c2e import int2c2e_ip1_per_atom
    return int2c2e_ip1_per_atom(
        auxmol, dm, omega=omega, lr_factor=lr_factor, sr_factor=sr_factor)

def _create_pair_recontractor(mol, int3c2e_context):
    assert isinstance(mol, SortedMole)
    recontract_bas = cp.asnumpy(mol.recontract_bas)
    recontract_coef = cp.asnumpy(mol.recontract_coef)
    recontraction_idx = cp.asnumpy(mol.recontraction_idx)

    nprims = recontract_bas[:,NPRIM_OF]
    orig_shell_for_sorted_bas = np.empty(mol.nbas, dtype=np.int32)
    orig_shell_for_sorted_bas[recontraction_idx] = \
            np.repeat(np.arange(len(recontract_bas)), nprims)

    # Generate np.hstack([np.arange(i) for i in recontract_bas[:,NPRIM_OF]])
    prim_offsets = np.append(0, np.cumsum(nprims))
    prim_id_within_shell = np.empty(mol.nbas, dtype=np.int32)
    prim_id_within_shell[recontraction_idx] = \
            np.arange(mol.nbas) - np.repeat(prim_offsets[:-1], nprims)

    bas_ij_idx, shl_pair_offsets, pair_splits, cart = int3c2e_context[:4]
    bas_ij_splits = shl_pair_offsets[pair_splits].get()
    bas_ij_batches = cp.split(bas_ij_idx, bas_ij_splits[1:-1])

    l = mol._bas[:,ANG_OF]
    if cart:
        nf = (l + 1) * (l + 2) // 2
    else:
        nf = (l * 2 + 1)
    nf *= recontract_bas[orig_shell_for_sorted_bas, NCTR_OF]

    ao_pair_counts = []
    contracted_ao_pair_counts = []
    recontraction_params = []

    nbas_sorted = mol.nbas
    ao_loc = mol.mol.ao_loc
    nao = int(ao_loc[-1])
    pair_addresses = np.empty(nao**2, dtype=np.int32)
    offset = 0
    for batch_id, bas_ij_idx in enumerate(bas_ij_batches):
        bas_ij_idx = cp.asnumpy(bas_ij_idx)
        i, j = divmod(bas_ij_idx, nbas_sorted)
        # For diagonal blocks of mol, only the low-triangular part of the
        # corresonding integrals in sorted_mol are generated. They and their
        # transpose are both used in the contraction expansion.
        # *2 to ensure sufficient buffer size.
        size = np.dot(nf[i], nf[j]) * 2
        inp_idx = np.empty(size, dtype=np.int32)
        offsets = np.empty(size+1, dtype=np.int32)
        coef = np.empty(size, dtype=np.float64)
        count = ctypes.c_int(0)
        cderi_npairs = libvhf_rys.pair_recontraction_gather_info(
            inp_idx.ctypes, offsets.ctypes, coef.ctypes, ctypes.byref(count),
            pair_addresses[offset:].ctypes,
            bas_ij_idx.ctypes, ctypes.c_int(len(bas_ij_idx)),
            orig_shell_for_sorted_bas.ctypes, prim_id_within_shell.ctypes,
            recontract_bas.ctypes, recontract_coef.ctypes,
            ao_loc.ctypes,
            ctypes.c_int(nbas_sorted), ctypes.c_int(nao), ctypes.c_int(cart))
        count = count.value
        ao_pair_counts.append(count)
        contracted_ao_pair_counts.append(cderi_npairs)
        recontraction_params.append(
            (inp_idx[:count].copy(), offsets[:cderi_npairs+1].copy(), coef[:count].copy()))
        offset += cderi_npairs
    pair_addresses = pair_addresses[:offset]

    def recontract(batch_id, j3c, out=None):
        out_count = contracted_ao_pair_counts[batch_id]
        out = ndarray((out_count, j3c.shape[1]), dtype=j3c.dtype, buffer=out)
        inp_idx, offsets, coef = (
            asarray(x) for x in recontraction_params[batch_id])
        return _recontract_cderi_gpu(out, j3c, inp_idx, offsets, coef)
    return recontract, ao_pair_counts, contracted_ao_pair_counts, pair_addresses

def _recontract_cderi_gpu(cderi, j3c, inp_idx, offsets, coef):
    """Recontract a complete primitive-pair batch on the GPU.

    Args:
        cderi: C-contiguous output array of shape (contracted_pair, aux).
        j3c: C-contiguous input array of shape (primitive_pair, aux), with
            the same float64 or complex128 dtype as cderi.
        inp_idx: Primitive-pair row indices into j3c.
        offsets: Gather offsets of length cderi.shape[0] + 1. For output
            pair p, offsets[p]:offsets[p+1] selects its entries in inp_idx
            and coef.
        coef: Real recontraction coefficients for the gather entries.

    Returns:
        cderi, overwritten by the recontraction on the current CUDA stream.

    Note:
        All arrays must reside on the same device. Gather metadata can be reused
        for inputs with the same primitive-pair ordering.

        Batches must preserve contraction-group boundaries: all primitive
        contributions to a contracted pair must belong to a single batch.
        Output-pair ranges must not overlap between batches, since this
        function overwrites the output rather than accumulating into it.
    """
    assert j3c.dtype == cderi.dtype
    assert j3c.flags.c_contiguous and cderi.flags.c_contiguous
    naux = j3c.shape[1]
    if j3c.dtype == np.complex128:
        naux *= 2
    err = libvhf_rys.recontract_ao_pair_gather(
        ctypes.c_void_p(cderi.data.ptr), ctypes.c_void_p(j3c.data.ptr),
        ctypes.c_void_p(inp_idx.data.ptr), ctypes.c_void_p(coef.data.ptr),
        ctypes.c_void_p(offsets.data.ptr), ctypes.c_int(naux),
        ctypes.c_int(cderi.shape[0]),
        ctypes.c_void_p(cp.cuda.get_current_stream().ptr))
    if err != 0:
        raise RuntimeError('recontract_ao_pair_gather kernel failed')
    return cderi

def int3c2e_scheme_ip1(omega=0, gout_width=None, mixed_rsh=False):
    if omega is None:
        omega = 0
    return int3c2e_scheme(
        short_range=omega < 0 and mixed_rsh, gout_width=gout_width, deriv=(1,0,0))

def int3c2e_scheme_ipaux(omega=0, gout_width=None, mixed_rsh=False):
    if omega is None:
        omega = 0
    return int3c2e_scheme(
        short_range=omega < 0 and mixed_rsh, gout_width=gout_width, deriv=(0,0,1))

def _int3c2e_ip1_evaluator(int3c2e_opt, scheme, batch_size,
                           kern='fill_int3c2e_ip1',
                           omega=None, lr_factor=None, sr_factor=None):
    mol = int3c2e_opt.mol
    auxmol = int3c2e_opt.auxmol
    omega, lr_factor, sr_factor = _check_rsh_factors(mol, omega, lr_factor, sr_factor)
    nsp_per_block, gout_stride, shm_size = scheme
    gout_stride = cp.asarray(gout_stride, dtype=np.int32)
    lmax = mol.uniq_l_ctr[:,0].max()
    laux = auxmol.uniq_l_ctr[:,0].max()
    shm_size_max = shm_size[:laux+1,:lmax+1,:lmax+1].max()

    # Bound serial work in each derivative-integral task.
    pair_batch_size = np.minimum(nsp_per_block[0]*4,
                                 np.maximum(nsp_per_block[0]//4, 16))
    bas_ij_idx, shl_pair_offsets = mol.aggregate_shl_pairs(
        int3c2e_opt.bas_ij_cache, pair_batch_size)
    ao_pair_loc = get_ao_pair_loc(mol.uniq_l_ctr[:,0], int3c2e_opt.bas_ij_cache)
    nao_pair = int(ao_pair_loc[-1].get())

    l_ctr_aux_offsets = np.append(0, np.cumsum(auxmol.l_ctr_counts))
    uniq_l_ctr_aux = auxmol.uniq_l_ctr
    aux_loc = auxmol.ao_loc
    l_ctr_aux_offsets, uniq_l_ctr_aux = _split_l_ctr_pattern(
        l_ctr_aux_offsets, uniq_l_ctr_aux, batch_size)
    aux_sorting = argsort_aux(l_ctr_aux_offsets, uniq_l_ctr_aux)
    # assert cp.array_equal(aux_sorting, argsort_aux(l_ctr_aux_offsets, uniq_l_ctr_aux))

    ksh_offsets_cpu = l_ctr_aux_offsets
    ksh_offsets_gpu = cp.asarray(ksh_offsets_cpu+mol.nbas, dtype=np.int32)
    aux_splits = splits_by_blocksize(aux_loc[ksh_offsets_cpu], batch_size)
    aux_offsets = aux_loc[ksh_offsets_cpu[aux_splits]]
    kern = getattr(libvhf_rys, kern)
    int3c2e_envs = int3c2e_opt.int3c2e_envs
    if omega < 0 and lr_factor == 0:
        int3c2e_envs.rys = _get_rys_table(lmax + (laux + 1) // 2 + 1)

    def evaluate_j3c(batch_id, out=None):
        aux_split0 = aux_splits[batch_id]
        aux_split1 = aux_splits[batch_id+1]
        ksh0 = ksh_offsets_cpu[aux_split0]
        ksh1 = ksh_offsets_cpu[aux_split1]
        aux_ao_offset = aux_loc[ksh0]
        naux = aux_loc[ksh1] - aux_ao_offset
        out = ndarray((3, nao_pair, naux), buffer=out)
        if out.size == 0:
            return out

        err = kern(
            ctypes.cast(out.data.ptr, ctypes.c_void_p),
            ctypes.byref(int3c2e_envs),
            ctypes.c_double(omega),
            ctypes.c_double(lr_factor), ctypes.c_double(sr_factor),
            ctypes.c_int(shm_size_max),
            ctypes.c_int(len(shl_pair_offsets) - 1),
            ctypes.c_int(aux_split1 - aux_split0),
            ctypes.cast(shl_pair_offsets.data.ptr, ctypes.c_void_p),
            ctypes.cast(bas_ij_idx.data.ptr, ctypes.c_void_p),
            ctypes.cast(ksh_offsets_gpu[aux_split0:].data.ptr, ctypes.c_void_p),
            ctypes.cast(gout_stride.data.ptr, ctypes.c_void_p),
            ctypes.cast(ao_pair_loc.data.ptr, ctypes.c_void_p),
            ctypes.c_int(0),
            ctypes.c_int(aux_ao_offset),
            ctypes.c_int(nao_pair),
            ctypes.c_int(naux),
            ctypes.c_void_p(cp.cuda.get_current_stream().ptr))
        if err != 0:
            raise RuntimeError(f'{kern} failed')
        return out
    return evaluate_j3c, aux_sorting, aux_offsets
