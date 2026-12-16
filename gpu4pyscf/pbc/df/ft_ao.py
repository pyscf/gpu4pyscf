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
Analytical Fourier transform for orbital-products
'''

__all__ = [
    'ft_aopair', 'ft_aopair_kpts', 'ft_ao'
]

import ctypes
import math
import itertools
import numpy as np
import cupy as cp
import scipy.linalg
from pyscf import lib
from pyscf.gto.mole import ANG_OF, NCTR_OF, ATOM_OF, PTR_COORD
from pyscf.scf import _vhf
from pyscf.pbc import tools as pbctools
from pyscf.pbc.tools import k2gamma
from pyscf.pbc.lib.kpts_helper import is_zero, conj_mapping as get_conj_mapping
from gpu4pyscf.pbc.lib.kpts_helper import kpts_to_bvkmesh, fft_matrix
from gpu4pyscf.lib import logger
from gpu4pyscf.lib.cupy_helper import (
    load_library, contract, get_avail_mem, asarray, ndarray, transpose_sum)
from gpu4pyscf.df.int3c2e_bdiv import get_ao_pair_loc, contraction_group_pair_offsets
from gpu4pyscf.scf.jk import (
    _nearest_power2, _scale_sp_ctr_coeff, SHM_SIZE)
from gpu4pyscf.pbc.lib.kpts_helper import (
    conj_images_in_bvk_cell, conjugate_kmesh_indices, _normalize_kpts, _get_kmesh)
from gpu4pyscf.gto.mole import (
    group_basis, SortedGTO, PTR_BAS_COORD,
    extract_pgto_params, most_diffuse_pgto, RysIntEnvVars, PBCIntEnvVars)
from gpu4pyscf.__config__ import props as gpu_specs

libpbc = load_library('libpbc')
libpbc.build_ft_ao.restype = ctypes.c_int
libpbc.build_ft_aopair.restype = ctypes.c_int

LMAX = 4
GOUT_WIDTH = 30
THREADS = 256

def ft_aopair(cell, Gv, kpti_kptj=None, q=None):
    if kpti_kptj is None:
        kptj = np.zeros((1, 3))
    else:
        kpti, kptj = kpti_kptj
        if q is None:
            q = kptj - kpti
        kptj = kptj.reshape(1,3)
    return ft_aopair_kpts(cell, Gv, q, kptj)[0]

def ft_aopair_kpts(cell, Gv, q=None, kptjs=None):
    '''Analytical Fourier transform orbital-pair on Gv grids.

    Kwargs:
        q:
            Momentum transfer kptj - kpti. Defaults to zero.
        kptjs:
            Follows the PySCF kpts convention; see
            gpu4pyscf.pbc.lib.kpts_helper._normalize_kpts.

    Returns:
        cupy.ndarray
            Shape (nGv, nao, nao) for single-point input or
            (nkpts, nGv, nao, nao) for batched input.
    '''
    kptjs, is_single_kpt = _normalize_kpts(cell, kptjs)
    if q is None:
        q = np.zeros(3)
    ft_kernel = gen_ft_kernel(cell, kptjs)
    bvkmesh = kpts_to_bvkmesh(cell, kptjs, bound_by_supmol=True)
    bvk_ncells = int(np.prod(bvkmesh))
    nao = cell.nao_nr()
    nkpts = len(kptjs)
    bytes_per_gv = nkpts * nao**2 * bvk_ncells * np.dtype(np.complex128).itemsize
    scratch_bytes = 512 * 1024**2
    blksize = max(1, min(len(Gv), scratch_bytes // bytes_per_gv))
    if blksize < len(Gv):
        out = cp.empty((nkpts, len(Gv), nao, nao), dtype=np.complex128)
        for p0 in range(0, len(Gv), blksize):
            p1 = min(p0 + blksize, len(Gv))
            out[:, p0:p1] = ft_kernel(Gv[p0:p1], q)
    else:
        out = ft_kernel(Gv, q)
    return out[0] if is_single_kpt else out

def ft_ao(cell, Gv, shls_slice=None, b=None,
          gxyz=None, Gvbase=None, kpt=None, verbose=None,
          sort_output=None, out=None):
    '''Analytical Fourier transform basis functions on Gv grids.

    Kwargs:
        sort_output : bool
            Force the output being transformed back to original basis.
    '''
    assert shls_slice is None
    cell_sorted = isinstance(cell, SortedGTO)
    if not cell_sorted:
        cell = SortedGTO.from_cell(cell)
    _env = _scale_sp_ctr_coeff(cell)
    ao_loc = cell.ao_loc
    envs = RysIntEnvVars.new(
        cell.natm, cell.nbas, cell._atm, cell._bas, _env, ao_loc)
    ngrids = len(Gv)
    assert ngrids < np.iinfo(np.int32).max, "possible int32 overflow"
    if kpt is None:
        GvT = asarray(Gv.T).ravel()
    else:
        GvT = (asarray(Gv.T) + asarray(kpt[:,None])).ravel()

    # Split each (l, nprim) group into batches without mixing shell patterns.
    group_offsets = np.append(0, np.cumsum(cell.l_ctr_counts))
    shl_offsets = [np.arange(sh0, sh1, 16, dtype=np.int32)
                   for sh0, sh1 in zip(group_offsets[:-1], group_offsets[1:])]
    shl_offsets.append(np.int32(group_offsets[-1]))
    shl_offsets = cp.asarray(np.hstack(shl_offsets, dtype=np.int32))
    nbatches_shell = len(shl_offsets) - 1

    head = cp.empty(1, dtype=np.int32)
    nao = ao_loc[-1]
    out = ndarray((nao, ngrids), dtype=np.complex128, buffer=out)
    err = libpbc.build_ft_ao(
        ctypes.cast(out.data.ptr, ctypes.c_void_p),
        ctypes.byref(envs), ctypes.c_int(ngrids),
        ctypes.cast(GvT.data.ptr, ctypes.c_void_p),
        ctypes.cast(shl_offsets.data.ptr, ctypes.c_void_p),
        ctypes.c_int(nbatches_shell),
        ctypes.cast(head.data.ptr, ctypes.c_void_p),
        ctypes.c_void_p(cp.cuda.get_current_stream().ptr))
    if err != 0:
        raise RuntimeError('build_ft_ao failed')
    if sort_output or not cell_sorted:
        out = cell.apply_CT_dot(out, axis=0)
    return out.T

def ft_ao_ip1(cell, Gv, kpt=np.zeros(3), verbose=None, sort_output=True):
    raise NotImplementedError

def gen_ft_kernel(cell, kpts=None, verbose=None):
    r'''
    Generate the analytical fourier transform kernel for AO products

    \sum_T exp(-i k_j * T) \int exp(-i(G+q)r) i(r) j(r-T) dr^3

    The output tensor is saved in the shape [nGv, nao, nao] for single k-point
    case and [nkpts, nGv, nao, nao] for multiple k-points
    '''
    normalized_kpts, _ = _normalize_kpts(cell, kpts)
    bvkmesh = kpts_to_bvkmesh(cell, normalized_kpts, bound_by_supmol=True)
    opt = FTOpt(cell, bvkmesh)
    opt.permutation_symmetry = False
    return opt.gen_ft_kernel(kpts=kpts, verbose=verbose)

# TODO: merge with pbc.gto.int1e._Int1eOpt
class FTOpt:
    """Fourier pair lists with symmetry defined at either shell level.

    pair_symmetry_level selects the triangle and its diagonal blocks:

    * 'recontracted_shell' select triangle pairs based on rows of recontract_bas.
      Equal rows in recontract_bas retain all pairs of their generated shells.
      Prefer this level for integral tensor evaluation, such as CDERI and
      recontracted AFT/RSJK integral tensors.
    * 'sorted_shell' selects ish >= jsh in the sorted _bas array. Diagonal
      blocks contain AO pairs within the same generated shell. This evaluates
      fewer pairs and suits direct derivative contractions.

    Set pair_symmetry_level before building; changing it requires
    rebuilding intermediate attributes.
    """
    def __init__(self, cell, bvkmesh=None, *, pair_symmetry_level='recontracted_shell'):
        if pair_symmetry_level not in ('recontracted_shell', 'sorted_shell'):
            raise ValueError(f'Unknown pair symmetry level: {pair_symmetry_level}')
        self.pair_symmetry_level = pair_symmetry_level
        self.cell = cell
        if bvkmesh is None:
            bvkmesh = np.ones(3, dtype=int)
        self.bvkmesh = bvkmesh

        self.rcut = None
        self._aft_envs = None
        self.bvkcell = None
        self.bvkmesh_Ls = None
        # permutation_symmetry=True: evaluates only one triangle of ao-pairs
        self.permutation_symmetry = True
        self.bas_ij_cache = None
        self.img_idx = None
        self.img_offsets = None

    @classmethod
    def from_intopt(cls, opt):
        from gpu4pyscf.pbc.df.int3c2e import SRInt3c2eOpt
        assert isinstance(opt, SRInt3c2eOpt)
        ft_opt = FTOpt(opt.cell, opt.bvkmesh, pair_symmetry_level=opt.pair_symmetry_level)
        ft_opt.rcut = opt.rcut
        ft_opt._aft_envs = opt.rys_envs
        ft_opt.bvkcell = opt.bvkcell
        ft_opt.bvkmesh_Ls = opt.bvkmesh_Ls
        ft_opt.bas_ij_cache = opt.bas_ij_cache
        ft_opt.img_idx = opt.img_idx
        ft_opt.img_offsets = opt.img_offsets
        ft_opt.permutation_symmetry = True
        assert ft_opt.img_idx is not None
        return ft_opt

    def build(self):
        log = logger.new_logger(self.cell)
        cell = self.cell = SortedGTO.from_cell(self.cell)
        bvkmesh = self.bvkmesh
        bvk_ncells = np.prod(bvkmesh)
        self.bvkmesh_Ls = k2gamma.translation_vectors_for_kmesh(cell, bvkmesh, True)
        if np.prod(bvkmesh) == 1:
            bvkcell = cell
        else:
            bvkcell = pbctools.super_cell(cell, bvkmesh, wrap_around=True)
            # PTR_BAS_COORD was not initialized in pbctools.supe_rcell
            bvkcell._bas[:,PTR_BAS_COORD] = bvkcell._atm[bvkcell._bas[:,ATOM_OF],PTR_COORD]
        self.bvkcell = bvkcell

        Ls = cp.asarray(bvkcell.get_lattice_Ls(rcut=self.rcut))
        Ls = Ls[cp.linalg.norm(Ls-.5, axis=1).argsort()]
        nimgs = len(Ls)
        log.debug('ft_ao bvk_ncells=%d, nimgs=%d', bvk_ncells, nimgs)

        _env = _scale_sp_ctr_coeff(bvkcell)
        ao_loc = bvkcell.ao_loc
        self._aft_envs = PBCIntEnvVars.new(
            cell.natm, cell.nbas, bvk_ncells, nimgs,
            bvkcell._atm, bvkcell._bas, _env, ao_loc, Ls)

        exps, coef = extract_pgto_params(bvkcell, 'diffuse')
        self.diffuse_exps = cp.asarray(exps, dtype=np.float32)
        self.diffuse_coefs = cp.asarray(coef, dtype=np.float32)
        log_c = cp.log(self.diffuse_coefs)

        cutoff = self.estimate_cutoff_with_penalty()
        log_cutoff = math.log(cutoff)

        nbas = cell.nbas
        recontract_symmetry = self.pair_symmetry_level == 'recontracted_shell'
        parent_shell = cp.asarray(cell.shell_to_recontract_bas) if recontract_symmetry else None
        group_ids = cell.contraction_group_ids
        contraction_group = cp.asarray(np.repeat(group_ids, cell.l_ctr_counts),
                                       dtype=np.int32)
        img_counts = cp.zeros((nbas*bvk_ncells*nbas), dtype=np.uint32)
        stream = cp.cuda.get_current_stream()
        libpbc.bvk_ovlp_img_counts(
            ctypes.cast(img_counts.data.ptr, ctypes.c_void_p),
            ctypes.byref(self._aft_envs),
            ctypes.cast(self.diffuse_exps.data.ptr, ctypes.c_void_p),
            ctypes.cast(log_c.data.ptr, ctypes.c_void_p),
            ctypes.c_float(log_cutoff),
            ctypes.c_int(int(self.permutation_symmetry)),
            ctypes.c_void_p(parent_shell.data.ptr if recontract_symmetry else 0),
            ctypes.c_void_p(contraction_group.data.ptr),
            ctypes.c_void_p(stream.ptr))

        mask = img_counts.reshape(nbas, bvk_ncells, nbas) > 0
        self.bas_ij_cache = bas_ij_cache = {}
        groups = len(cell.uniq_l_ctr)
        l_ctr_offsets = np.append(0, np.cumsum(cell.l_ctr_counts))
        if self.permutation_symmetry and recontract_symmetry:
            ij_tasks = [(i, j) for i in range(groups) for j in range(groups)
                        if group_ids[i] >= group_ids[j]]
        elif self.permutation_symmetry:
            ij_tasks = [(i, j) for i in range(groups) for j in range(i+1)]
        else:
            ij_tasks = [(i, j) for i in range(groups) for j in range(groups)]
        img = cp.arange(bvk_ncells, dtype=np.uint32) * nbas
        for i, j in ij_tasks:
            ish0, ish1 = l_ctr_offsets[i], l_ctr_offsets[i+1]
            jsh0, jsh1 = l_ctr_offsets[j], l_ctr_offsets[j+1]
            ish = cp.arange(ish0, ish1, dtype=np.uint32)
            jsh = img[:,None] + cp.arange(jsh0, jsh1, dtype=np.uint32)
            bas_ij = ish[:,None,None] * (nbas*bvk_ncells) + jsh
            assert np.all(bas_ij < np.iinfo(np.uint32).max), "uint32 overflow"
            bas_ij = bas_ij.astype(np.uint32)
            sub_mask = mask[ish0:ish1,:,jsh0:jsh1]
            bas_ij_cache[i, j] = bas_ij[sub_mask]

        self.bas_ij_cache = bas_ij_cache = dict(
            cell.iter_pair_by_contraction_group(bas_ij_cache))
        bas_ij_idx = cp.hstack(list(bas_ij_cache.values()), dtype=np.uint32)
        img_counts = img_counts[bas_ij_idx]
        img_offsets = cp.empty(img_counts.size+1, dtype=np.uint32)
        img_counts.cumsum(out=img_offsets[1:])
        img_offsets[0] = 0
        img_idx_size = img_offsets[-1].get()
        assert img_idx_size < 2**32
        img_idx = cp.zeros(img_idx_size, dtype=np.int32)
        libpbc.bvk_ovlp_img_idx(
            ctypes.cast(img_idx.data.ptr, ctypes.c_void_p),
            ctypes.cast(img_offsets.data.ptr, ctypes.c_void_p),
            ctypes.cast(bas_ij_idx.data.ptr, ctypes.c_void_p),
            ctypes.c_int(len(bas_ij_idx)),
            ctypes.byref(self._aft_envs),
            ctypes.cast(self.diffuse_exps.data.ptr, ctypes.c_void_p),
            ctypes.cast(log_c.data.ptr, ctypes.c_void_p),
            ctypes.c_float(log_cutoff),
            ctypes.c_void_p(stream.ptr))
        self.img_idx = img_idx
        self.img_offsets = img_offsets
        return self

    def reset(self, cell=None):
        if cell is not None:
            self.cell = cell
        self._aft_envs = None
        self.bvkcell = None
        self.bas_ij_cache = None
        return self

    @property
    def aft_envs(self):
        _aft_envs = self._aft_envs
        if _aft_envs is None:
            raise RuntimeError('FTOpt not initialized')
        if cp.cuda.device.get_device_id() == _aft_envs.device:
            return self._aft_envs
        return _aft_envs.copy()

    @property
    def rys_envs(self):
        return self.aft_envs

    def estimate_cutoff_with_penalty(self):
        cell = self.cell
        rcut = self.rcut
        if rcut is None:
            rcut = cell.rcut
        vol = cell.vol
        cell_exp, _, cell_l = most_diffuse_pgto(cell)
        lsum = cell_l * 2 + 1
        rad = vol**(-1./3) * rcut + 1
        surface = 4*np.pi * rad**2
        lattice_sum_factor = 2*np.pi*rcut*lsum/(vol*cell_exp*2) + surface
        cutoff = cell.precision / lattice_sum_factor
        logger.debug1(cell, 'ft_ao min_exp=%g cutoff=%g', cell_exp, cutoff)
        return cutoff

    def pair_and_diag_indices(self, cart=None, original_ao_order=True):
        """Return pair addresses and diagonal-block indices in the **sorted_bas**.

        pair_addresses indexes a flattened [nao, bvk_ncells, nao] array,
        where nao counts sorted_bas AOs in one cell. With original_ao_order=False,
        the AOs follow the sorted shells in cell._bas. True undoes the shell
        sorting; it does not recontract the AOs. cart selects Cartesian or
        spherical AOs and defaults to the original cell's setting.

        diag_idx contains positions in pair_addresses, so
        pair_addresses[diag_idx] gives the addresses of diagonal-block entries.
        These include off-diagonal AO entries within a shell block.
        With pair_symmetry_level='sorted_shell', both AOs belong to the same
        generated shell. With 'recontracted_shell', their generated shells belong
        to the same recontracted shell.
        """
        if self.bvkmesh_Ls is None:
            self.build()
        cell = self.cell
        if cart is None:
            cart = cell.cell.cart
        bvk_ncells = np.prod(self.bvkmesh)
        nbas = cell.nbas
        ao_loc = self.bvkcell.ao_loc_nr(cart=cart)
        nao = ao_loc[-1]
        if original_ao_order:
            dims = (ao_loc[1:] - ao_loc[:-1]).reshape(bvk_ncells, nbas)
            dims, tmp = np.empty_like(dims), dims
            dims[:,cell.sorted_idx] = tmp
            ao_loc = cp.asarray(np.append(0, np.cumsum(dims.ravel())))
            sorted_idx = (cp.arange(bvk_ncells)[:,None] * nbas +
                          cp.asarray(cell.sorted_idx)).ravel()

        ao_loc = cp.asarray(ao_loc)
        uniq_l = cell.uniq_l_ctr[:,0]
        if cart:
            nf = (uniq_l + 1) * (uniq_l + 2) // 2
        else:
            nf = uniq_l * 2 + 1
        carts = [cp.arange(n) for n in nf]
        # Include every AO pair within each selected shell-diagonal block.
        offset = 0
        diag = []
        ao_pair_addresses = []
        if self.pair_symmetry_level == 'recontracted_shell':
            shell_ids = cp.asarray(cell.shell_to_recontract_bas)
        else:
            shell_ids = cp.arange(nbas, dtype=np.int32)
        for (i, j), bas_ij in self.bas_ij_cache.items():
            ish, jsh = divmod(bas_ij, bvk_ncells*nbas)
            same_shell = shell_ids[ish] == shell_ids[jsh % nbas]
            if original_ao_order:
                ish = sorted_idx[ish]
                jsh = sorted_idx[jsh]
            iaddr = ao_loc[ish,None] + carts[i]
            jaddr = ao_loc[jsh,None] + carts[j]
            ao_pair_addresses.append((iaddr[:,None,:] * nao + jaddr[:,:,None]).ravel())
            nfij = nf[i] * nf[j]
            idx = cp.where(same_shell)[0]
            addr = offset + idx[:,None] * nfij + cp.arange(nfij)
            diag.append(addr.ravel())
            offset += len(bas_ij) * nf[i] * nf[j]
        ao_pair_addresses = cp.hstack(ao_pair_addresses, dtype=np.int32)
        diag = cp.hstack(diag, dtype=np.int32)
        return ao_pair_addresses, diag

    def ft_evaluator(self, batch_size=None, compressing=True, bas_ij_batches=None):
        r'''
        Generate the analytical fourier transform kernel for AO products

        \sum_T exp(-i k_j * T) \int exp(-i(G+q)r) i(r) j(r-T) dr^3

        Output uses sorted Cartesian AOs: [pair, nGv] when compressed, or
        [nao, image, nao, nGv] otherwise. AO contraction and spherical
        conversion are handled by the caller.

        batch_size limits AO pairs, keeping each contraction-group pair intact.
        It must accommodate the largest group pair. With no limit, all pairs
        are evaluated in one batch.

        bas_ij_batches accepts the (pair indices, block offsets) batches
        returned by SRInt3c2eOpt.int3c2e_evaluator directly. They must
        partition the full cache in cache order. Their batch boundaries
        override batch_size and must coincide with FT block boundaries.
        FT retains its own kernel blocks within each batch.
        '''
        if self._aft_envs is None:
            self.build()

        cell = self.cell
        nsp_per_block, gout_stride, shm_size = ft_ao_scheme(cache_cart_idx=True)
        lmax = cell.uniq_l_ctr[:,0].max()
        shm_size_max = shm_size[:lmax+1,:lmax+1].max()
        bas_ij_idx, shl_pair_offsets = cell.aggregate_shl_pairs(
            self.bas_ij_cache, nsp_per_block)

        ao_pair_loc = get_ao_pair_loc(cell.uniq_l_ctr[:,0], self.bas_ij_cache, True)
        ao_loc = cell.ao_loc_nr(cart=True)
        nao = ao_loc[-1]
        ao_loc = cp.asarray(ao_loc, dtype=np.int32)

        if bas_ij_batches is not None:
            batch_offsets = np.cumsum([0] + [len(pairs) for pairs, _ in bas_ij_batches])
            block_offsets = shl_pair_offsets.get()
            assert np.isin(batch_offsets, block_offsets).all(), \
                'SR batch boundaries must coincide with FT block boundaries'
            pair_splits = np.searchsorted(block_offsets, batch_offsets)
            ao_pair_offsets = ao_pair_loc[shl_pair_offsets[pair_splits]].get()
        elif batch_size is None or ao_pair_loc[-1].get() <= batch_size:
            pair_splits = [0, len(shl_pair_offsets)-1]
            ao_pair_offsets = [0, ao_pair_loc[-1].get()]
        else:
            batch_offsets = contraction_group_pair_offsets(
                self.bas_ij_cache, cell.contraction_group_ids)
            pair_splits = np.searchsorted(shl_pair_offsets.get(), batch_offsets)
            ao_pair_offsets = ao_pair_loc[shl_pair_offsets[pair_splits]].get()
            assert np.diff(ao_pair_offsets).max(initial=0) <= batch_size

        head = cp.empty(1, dtype=np.int32)
        aft_envs = self.aft_envs
        img_idx = cp.asarray(self.img_idx)
        img_offsets = cp.asarray(self.img_offsets)
        bvk_ncells = len(self.bvkmesh_Ls)
        kern = libpbc.build_ft_aopair

        def evaluate_ft(Gv, batch_id=0, out=None):
            nGv = len(Gv)
            # Padding zeros, allowing idle threads to access these data
            GvT = cp.asarray(Gv.T.ravel())

            if compressing:
                pair_split0 = pair_splits[batch_id]
                pair_split1 = pair_splits[batch_id+1]
                pair_blocks = pair_split1 - pair_split0
                _shl_pair_offsets = shl_pair_offsets[pair_split0:]
                ao_pair_offset = ao_pair_offsets[batch_id]
                nao_pair = ao_pair_offsets[batch_id+1] - ao_pair_offset
                out = ndarray((nao_pair, nGv), dtype=np.complex128, buffer=out)
            else:
                pair_blocks = len(shl_pair_offsets) - 1
                _shl_pair_offsets = shl_pair_offsets
                ao_pair_offset = 0
                out = ndarray((nao, bvk_ncells, nao, nGv), dtype=np.complex128, buffer=out)
                out.fill(0)
            err = kern(
                ctypes.cast(out.data.ptr, ctypes.c_void_p),
                ctypes.byref(aft_envs),
                ctypes.cast(head.data.ptr, ctypes.c_void_p),
                ctypes.c_int(shm_size_max),
                ctypes.c_int(pair_blocks),
                ctypes.cast(_shl_pair_offsets.data.ptr, ctypes.c_void_p),
                ctypes.cast(bas_ij_idx.data.ptr, ctypes.c_void_p),
                ctypes.cast(img_idx.data.ptr, ctypes.c_void_p),
                ctypes.cast(img_offsets.data.ptr, ctypes.c_void_p),
                ctypes.cast(gout_stride.data.ptr, ctypes.c_void_p),
                ctypes.cast(ao_pair_loc.data.ptr, ctypes.c_void_p),
                ctypes.c_int(ao_pair_offset),
                ctypes.cast(GvT.data.ptr, ctypes.c_void_p),
                ctypes.c_int(nGv),
                ctypes.cast(ao_loc.data.ptr, ctypes.c_void_p),
                ctypes.c_int(compressing),
                ctypes.c_void_p(cp.cuda.get_current_stream().ptr))
            if err != 0:
                raise RuntimeError('build_ft_aopair kernel failed')
            return out

        return evaluate_ft, ao_pair_offsets

    def gen_ft_kernel(self, verbose=None, transform_ao=True, kpts=None):
        r'''
        Generate the analytical fourier transform kernel for AO products

        \sum_T exp(-i k_j * T) \int exp(-i(G+q)r) i(r) j(r-T) dr^3

        By default, the output tensor is saved in the shape [nGv, nao, nao] for
        single k-point case and [nkpts, nGv, nao, nao] for multiple k-points

        kpts fixes the sampling and output shape for the returned kernel.
        Create a separate kernel to use different k-points.

        FT tensor is first computed in the basis of sorted_cell.
        transform_ao=True contracts and transforms Cartesian AOs to the
        original AO basis after the image and symmetry operations.
        '''
        eval_ft = self.ft_evaluator(compressing=False)[0]
        kpts_cached = kpts

        pair_address, diag_idx = self.pair_and_diag_indices(
            cart=True, original_ao_order=False)
        diag_address = pair_address[diag_idx]
        bvk_ncells = len(self.bvkmesh_Ls)
        if bvk_ncells == 1:
            image_conj_mapping = cp.zeros(1, dtype=np.int32)
        else:
            image_conj_mapping = conj_images_in_bvk_cell(self.bvkmesh)
            image_conj_mapping = cp.asarray(image_conj_mapping, dtype=np.int32)

        cell = self.cell
        kpts, _ = _normalize_kpts(self.cell, kpts)
        kpts = kpts.kpts
        kmesh_cached, with_gamma_point_cached = _get_kmesh(cell, kpts, self.bvkmesh)
        conj_mapping = None
        if self.permutation_symmetry:
            if kmesh_cached is not None:
                conj_mapping = conjugate_kmesh_indices(kmesh_cached, with_gamma_point_cached)
            else:
                conj_mapping = get_conj_mapping(cell, kpts)
            conj_mapping = cp.asarray(conj_mapping, dtype=np.int32)

        nao = cell.nao_nr(cart=True)

        def ft_kernel(Gv, q=None, kpts=None, kj_idx=None, out=None, buf=None):
            '''
            Analytical FT for orbital products. The output tensor has the shape
            [nk, nGv, nao, nao]. The k-index is omitted for the single k-point case.

            kj_idx indicates the mapping between ki and kj index that satisfies
            kpt_j - kpt_i == q. If permutation_symmetry is enabled, it must be
            provided to fill the upper triangular blocks.
            '''
            ki_kj_identical = q is None or is_zero(q)
            if kj_idx is None and not ki_kj_identical and self.permutation_symmetry:
                raise RuntimeError('kj_idx must be specified when permutation_symmetry is enabled')

            if q is not None:
                assert q.shape == (3,)
                Gv = cp.asarray(Gv) + cp.asarray(q)

            assert kpts is None or kpts is kpts_cached
            kpts, is_single_kpt = _normalize_kpts(cell, kpts_cached)
            kpts_is_gamma_point = kpts.is_gamma_only()
            kpts = kpts.kpts
            kmesh = kmesh_cached
            with_gamma_point = with_gamma_point_cached

            output_buffer = out
            if transform_ao:
                # Caller buffers are sized for the original contracted AO basis.
                out = buf = None
            if kpts_is_gamma_point and bvk_ncells == 1:
                assert ki_kj_identical
                out_buf = out, buf
            else:
                out_buf = buf, out
            out = eval_ft(Gv, out=out_buf[0])

            nGv = len(Gv)
            if self.permutation_symmetry:
                out.reshape(-1, nGv)[diag_address] *= .5
            symmetric_for_bvk_orbitals = self.permutation_symmetry and ki_kj_identical
            if symmetric_for_bvk_orbitals:
                logger.debug1(cell, 'symmetrize ft_aopair')
                _symmetrize_ft(out, image_conj_mapping, bvk_axis=1)

            if kpts_is_gamma_point:
                if bvk_ncells != 1:
                    tmp = ndarray((nao,nao,nGv), dtype=out.dtype, buffer=out_buf[1])
                    out = out.sum(axis=1, out=tmp)[:,None]
                if self.permutation_symmetry and not ki_kj_identical:
                    _symmetrize_ft(out, conj_mapping)
                out = out.transpose(1,0,2,3)
            else:
                logger.debug1(cell, 'transform BvK-cell to k-points')
                kpts = asarray(kpts, order='C')
                if kmesh is not None:
                    expLk = fft_matrix(kmesh, with_gamma_point)
                else:
                    expLk = cp.exp(1j*asarray(self.bvkmesh_Ls).dot(kpts.T))
                nkpts = expLk.shape[1]
                tmp = ndarray((nkpts,nao,nao,nGv), dtype=out.dtype, buffer=out_buf[1])
                out = contract('Lk,pLqG->kpqG', expLk, out, out=tmp)
                if (kj_idx is not None and
                    self.permutation_symmetry and not ki_kj_identical):
                    # Using the identity FW(i[ki], j[kj], G+q) == FW(j[-kj], i[-ki], G+q),
                    # The upper-triangular block at (ki, kj) can be constructed
                    # from the lower-triangular block at (-kj, -ki).
                    # The indices corresponding to -kj and -ki are obtained via
                    # conj_mapping[kj] and conjugate[ki]. kj indices are
                    # arranged in a continuous order in the `out` array. kj_idx
                    # must be sorted to match this ordering. The corresponding
                    # ki indices is reordered accordingly, as ki_idx[kj_idx.argsort()].
                    # The k <-> -k mapping for each ki in this reordered
                    # sequence is conj_mapping[ki_idx[kj_idx.argsort()]],
                    # which is stored in `conj_mapping_ki`.
                    conj_mapping_ki = cp.empty(nkpts, dtype=np.int32)
                    conj_mapping_ki[kj_idx] = conj_mapping
                    _symmetrize_ft(out, conj_mapping_ki)
            if transform_ao:
                out = cell.apply_CT_dot(out, axis=1)
                out = cell.apply_CT_dot(out, axis=2, out=output_buffer)
            out = out.transpose(0,3,1,2)
            if is_single_kpt:
                out = out[0]
            return out
        return ft_kernel

    def contract_dm(self, dm, Gv, kpts=None):
        assert kpts is None
        # dm must be transformed into the sorted Cartesian GTOs
        assert dm.shape[-1] == self.cell.nao
        eval_ft = self.ft_evaluator(
            compressing=True)[0]
        pair_addresses, diag_idx = self.pair_and_diag_indices(
            cart=True, original_ao_order=False)
        dm_tril = dm.ravel()[pair_addresses]
        if self.permutation_symmetry:
            dm_tril[diag_idx] *= .5
            dm_tril *= 2

        ngrids = len(Gv)
        mem_avail = cp.cuda.runtime.memGetInfo()[0]
        nao_pair = len(dm_tril)
        blksize = int(mem_avail//(nao_pair*16))//32*32
        blksize = min(blksize, ngrids)

        rhoG = cp.empty(ngrids, dtype=np.complex128)
        buf = cp.empty(nao_pair*blksize, dtype=np.complex128)
        for p0, p1 in lib.prange(0, ngrids, blksize):
            # conj((r|G)^{[0]}) (ij|G)^{[0]}
            pqG = eval_ft(Gv[p0:p1], out=buf)
            rhoGz = cp.einsum('pG,p->G', pqG.view(np.float64), dm_tril)
            rhoG[p0:p1] = rhoGz.view(np.complex128)
        return rhoG

    def contract_rhoG(self, rhoG, Gv, kpts=None, sort_output=True):
        '''Contract to AO matrices.

        kpts follows the PySCF kpts convention; see
        gpu4pyscf.pbc.lib.kpts_helper._normalize_kpts.
        '''
        kpts, is_single_kpt = _normalize_kpts(self.cell, kpts)
        is_gamma_point = kpts.is_gamma_only()
        kpts = kpts.kpts
        cell = self.cell
        nsp_per_block, gout_stride, shm_size = ft_ao_scheme(nGv_per_block=16)
        lmax = cell.uniq_l_ctr[:,0].max()
        shm_size_max = shm_size[:lmax+1,:lmax+1].max()
        bas_ij_idx, shl_pair_offsets = cell.aggregate_shl_pairs(self.bas_ij_cache, 16)

        kern = libpbc.contract_ft_aopair
        aft_envs = self.aft_envs
        img_idx = cp.asarray(self.img_idx)
        img_offsets = cp.asarray(self.img_offsets)
        head = cp.empty(1, dtype=np.int32)
        bvk_ncells = len(self.bvkmesh_Ls)
        nao = cell.nao

        vj = cp.zeros((nao, bvk_ncells, nao))
        ngrids = len(Gv)
        GvT = cp.asarray(Gv.T.ravel())
        pair_blocks = len(shl_pair_offsets) - 1
        compressing = 0
        err = kern(
            ctypes.cast(vj.data.ptr, ctypes.c_void_p),
            ctypes.cast(rhoG.data.ptr, ctypes.c_void_p),
            ctypes.byref(aft_envs),
            ctypes.cast(head.data.ptr, ctypes.c_void_p),
            ctypes.c_int(shm_size_max),
            ctypes.c_int(pair_blocks),
            ctypes.cast(shl_pair_offsets.data.ptr, ctypes.c_void_p),
            ctypes.cast(bas_ij_idx.data.ptr, ctypes.c_void_p),
            ctypes.cast(img_idx.data.ptr, ctypes.c_void_p),
            ctypes.cast(img_offsets.data.ptr, ctypes.c_void_p),
            ctypes.cast(gout_stride.data.ptr, ctypes.c_void_p),
            ctypes.cast(GvT.data.ptr, ctypes.c_void_p),
            ctypes.c_int(ngrids),
            ctypes.c_int(compressing),
            ctypes.c_void_p(cp.cuda.get_current_stream().ptr))
        if err != 0:
            raise RuntimeError('contract_ft_pdotp kernel failed')

        if self.permutation_symmetry:
            pair_addresses, diag_idx = self.pair_and_diag_indices(
                cart=True, original_ao_order=False)
            vj.reshape(-1)[pair_addresses[diag_idx]] *= .5
        if is_gamma_point:
            if bvk_ncells != 1:
                vj = vj.sum(axis=1)[None]
            else:
                vj = vj.transpose(1,0,2)
        else:
            nkpts = len(kpts)
            expLk = cp.exp(1j*asarray(self.bvkmesh_Ls).dot(asarray(kpts).T))
            expLkz = expLk.view(np.float64).reshape(bvk_ncells,nkpts,2)
            vj = contract('Lkz,pLq->kpqz', expLkz, vj)
            vj = vj.view(np.complex128)[:,:,:,0]
        if self.permutation_symmetry:
            vj = transpose_sum(vj)
        if sort_output:
            vj = cell.apply_CT_mat_C(vj)
        if is_single_kpt:
            vj = vj[0]
        return vj

def ft_ao_scheme(shm_size=SHM_SIZE, gout_width=GOUT_WIDTH, deriv=None,
                 nGv_per_block=32, cache_cart_idx=False):
    if deriv is None:
        deriv = (0, 0)
    i_inc, j_inc = deriv

    li = np.arange(LMAX+1)[:,None]
    lj = np.arange(LMAX+1)
    nfi = (li + 1) * (li + 2) // 2
    nfj = (lj + 1) * (lj + 2) // 2
    gout_size = nfi * nfj
    gout_stride = (gout_size + gout_width-1) // gout_width
    # Round up to the next 2^n
    gout_stride = _nearest_power2(gout_stride, return_leq=False)

    rem_threads = THREADS // nGv_per_block
    nsp_max = rem_threads // gout_stride
    assert np.all(nsp_max > 0)
    g_size = (li+1+i_inc)*(lj+1+j_inc)
    unit = g_size*3
    nsp_per_block = _nearest_power2(shm_size // (nGv_per_block*(unit*16)))
    nsp_per_block = np.minimum(nsp_per_block, nsp_max)
    gout_stride = cp.asarray(rem_threads // nsp_per_block, dtype=np.int32)
    shm_size = nGv_per_block * nsp_per_block * (unit*16)
    shm_size += nsp_per_block * 3 * 8
    if cache_cart_idx:
        shm_size += (nfi + nfj) * 3 * 4
    return nsp_per_block, gout_stride, shm_size


def _symmetrize_ft(out, mapping, bvk_axis=0):
    """Add exchanged AO and image/momentum entries in place."""
    if bvk_axis == 1:
        nao, nkpts, _, nGv = out.shape
        kern = libpbc.symmetrize_ft_bvk
    else:
        nkpts, nao, _, nGv = out.shape
        kern = libpbc.symmetrize_cderi
    err = kern(
        ctypes.c_void_p(out.data.ptr), ctypes.c_void_p(mapping.data.ptr),
        ctypes.c_int(nkpts), ctypes.c_int(nao), ctypes.c_int(nGv*2),
        ctypes.c_void_p(cp.cuda.get_current_stream().ptr))
    if err != 0:
        raise RuntimeError('FT symmetry completion failed')
