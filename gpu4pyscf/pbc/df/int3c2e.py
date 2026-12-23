# Copyright 2024-2026 The PySCF Developers. All Rights Reserved.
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
Periodic 3-center 2-electron short-range Coulomb integral helper functions
'''

import ctypes
import math
import numpy as np
import cupy as cp
from pyscf.gto import (
    ATOM_OF, ANG_OF, NPRIM_OF, NCTR_OF, PTR_COEFF, PTR_EXP, PTR_COORD,
    conc_env, cart2sph)
from pyscf.pbc import tools as pbctools
from pyscf.pbc.tools.k2gamma import translation_vectors_for_kmesh
from gpu4pyscf.lib.rys import _get_rys_table
from gpu4pyscf.lib import logger
from gpu4pyscf.lib.cupy_helper import (
    contract, asarray, transpose_sum, ndarray, empty_aligned,
    get_avail_mem)
from gpu4pyscf.lib.utils import nearest_power2
from gpu4pyscf.gto.mole import (
    groupby, PTR_BAS_COORD, extract_pgto_params, SortedCell,
    PBCIntEnvVars, _scale_sp_ctr_coeff)
from gpu4pyscf.df.int3c2e_bdiv import (
    get_ao_pair_loc, contraction_group_pair_offsets, argsort_aux,
    _split_l_ctr_pattern, libvhf_rys, _recontract_cderi_gpu,
    int3c2e_scheme as mol_int3c2e_scheme)
from gpu4pyscf.pbc.df.ft_ao import (
    libpbc, most_diffuse_pgto, FTOpt, ft_ao_scheme)
from gpu4pyscf.pbc.df.int2c2e import _estimate_sr_2c2e_rcut
from gpu4pyscf.pbc.tools.k2gamma import double_translation_indices
from gpu4pyscf.pbc.lib.kpts_helper import (
    kpts_to_bvkmesh, conj_images_in_bvk_cell, conjugate_kmesh_indices, _normalize_kpts, _get_kmesh,
    _as_kpts_array)
from gpu4pyscf import __config__
from gpu4pyscf.__config__ import props as gpu_specs

__all__ = [
    'sr_aux_e2', 'SRInt3c2eOpt'
]

libpbc.bvk_ovlp_img_counts.restype = ctypes.c_int
libpbc.bvk_ovlp_img_idx.restype = ctypes.c_int
libpbc.PBCsr_int3c2e_latsum23.restype = ctypes.c_int
libpbc.PBCcontract_int3c2e_dm.restype = ctypes.c_int
libpbc.PBCcontract_int3c2e_auxvec.restype = ctypes.c_int
libpbc.PBCpair_recontraction_info.restype = ctypes.c_int

LMAX = 4
L_AUX_MAX = 6
THREADS = 256
POOL_SIZE = 16384
MAX_IMGS_PER_TASK = 31
GOUT_WIDTH = 54
SHM_SIZE = __config__.shm_size - 1024

def sr_aux_e2(cell, auxcell, omega, kpts=None, bvkmesh=None, j_only=False,
              *, estimator_scale=None, angular_cache='direct', aux_contraction=False,
              lattice_tail=None):
    r'''
    Short-range 3-center integrals (ij|k). The auxiliary basis functions are
    placed at the second electron.

    estimator_scale : float or None
        None retains the production screen. A positive value opts into the
        experimental direct SR estimator (1 for the raw formula, 3 for a 3x
        cushion). This is NOT a certified error bound or a performance option:
        it evaluates angular factors per image and can violate cell.precision
        after reconstruction. It leaves the lattice penalty and image lists
        unchanged. Direct density/auxiliary contractions use the legacy screen.
    angular_cache : str
        'direct' evaluates the proposed angular expression per image. The cached
        research modes 'threshold', 'fixed', 'refine1', 'refine2' instead use the
        original angular expression, evaluated once per shell task. Only the
        setup radius differs: legacy threshold seed, 6/sqrt(theta), or one/two
        complete-estimator fixed-point updates of the threshold seed. All use
        the same prefactor and radial denominator; none is a certified bound.
    aux_contraction : bool
        Cached estimators only. If True, account for contracted auxiliary s shells
        with a setup-only absolute primitive-prefactor sum and their true minimum
        exponent. Higher-l auxiliary shells and the overlap screen are unchanged.
        This is an experimental sss-derived allowance, not a bound for higher-l
        bra functions, rational radial interpolation, or final lattice sums.
    lattice_tail : str or None
        Gamma-only experimental 'leading' or 'envelope' conditional-tail budget.
        Requires angular_cache='fixed' and estimator_scale. Uses actual absolute
        reconstruction weights, without an added S0 or an S0 threshold cap.
        'envelope' solves a continuum upper estimate including wholly discarded
        bra rows; neither mode bounds the discrete lattice or earlier omissions.
        'leading_radius' uses the same leading-T threshold but brackets the full
        rational radial cutoff once per bra image; the image loop then only
        compares squared distances. It does not freeze the radial denominator.
    '''
    from gpu4pyscf.pbc.df.rsdf_builder import _unpack_cderi_v2
    input_kpts = kpts
    kpts, is_single_kpt = _normalize_kpts(cell, kpts)
    is_gamma_point = kpts.is_gamma_only()
    if is_single_kpt:
        assert is_gamma_point

    if bvkmesh is None:
        bvkmesh = kpts_to_bvkmesh(cell, kpts, rcut=cell.rcut*10)

    if not is_gamma_point:
        kmesh, with_gamma_point = _get_kmesh(cell, kpts.kpts, bvkmesh)
        assert kmesh is not None, "A complete MP mesh in cell.make_kpts ordering is required"

    nao = cell.nao
    int3c2e_opt = SRInt3c2eOpt(cell, auxcell, omega, bvkmesh).build()
    cell = int3c2e_opt.cell
    auxcell = int3c2e_opt.auxcell
    bvk_ncells = len(int3c2e_opt.bvkmesh_Ls)

    eval_j3c, batches, _ = int3c2e_opt.int3c2e_evaluator(
        estimator_scale=estimator_scale, angular_cache=angular_cache,
        aux_contraction=aux_contraction, lattice_tail=lattice_tail)
    recontract_params, pair_address, _ = _pair_recontraction_info(
        cell, batches, cell.cell.cart, bvk_ncells)
    inp_idx, offsets, coef, output_ids = recontract_params[0]
    pair_address = pair_address[output_ids]
    aux_coeff = auxcell.ctr_coeff
    naux_cart, naux = aux_coeff.shape
    j3c = eval_j3c()
    if is_gamma_point or j_only:
        j3c = j3c.sum(axis=1)
        cderi = np.zeros((naux, len(pair_address)))
    else:
        cderi = np.zeros((bvk_ncells*naux, len(pair_address)))
    npair = j3c.shape[0]
    j3c = j3c.reshape(-1, naux_cart).dot(aux_coeff)
    host_j3c = j3c.reshape(npair, -1).get()
    _recontract_cderi_cpu(cderi, host_j3c, inp_idx, offsets, coef)
    j3c = cp.asarray(cderi)
    cderi = None
    if is_gamma_point:
        out = cp.zeros((nao, nao, naux))
        i, j = divmod(pair_address, nao*bvk_ncells)
        out[i, j] = j3c.T
        out[j, i] += j3c.T

    elif j_only:
        bvkmesh_Ls = cp.asarray(int3c2e_opt.bvkmesh_Ls)
        kpts = cp.asarray(kpts.kpts)
        expLk = cp.exp(1j*bvkmesh_Ls.dot(kpts.T))
        conj_mapping = cp.asarray(
            conjugate_kmesh_indices(kmesh, with_gamma_point), dtype=np.int32)
        nkpts = len(kpts)
        out = _unpack_cderi_v2(j3c, pair_address, np.arange(nkpts),
                               conj_mapping, expLk, nao, axis=1)
        out = out.transpose(0,2,3,1)

    else:
        j3c = j3c.reshape(bvk_ncells, naux, len(pair_address))
        bvkmesh_Ls = cp.asarray(int3c2e_opt.bvkmesh_Ls)
        kpts = cp.asarray(kpts.kpts)
        expLk = cp.exp(1j*bvkmesh_Ls.dot(kpts.T))
        nL, nkpts = expLk.shape
        conj_mapping = cp.asarray(
            conjugate_kmesh_indices(kmesh, with_gamma_point), dtype=np.int32)

        axis = 0 # Transform index i
        # Auxiliary momentum q = kj - ki. It includes Gamma even when the
        # orbital kpoints mesh is shifted. bvkmesh is the larger BvK mesh.
        # len(bvkmesh_Ls) != len(qpts) for off-gamma kpts
        qpts = cp.asarray(_as_kpts_array(
            auxcell.make_kpts(kmesh, with_gamma_point=True)))
        expLq_conj = cp.exp(-1j*bvkmesh_Ls.dot(qpts.T))
        expLq_conjz = expLq_conj.view(np.float64).reshape(nL,nkpts,2)
        j3c = contract('Lqt,LKz->Kqtz', j3c, expLq_conjz)
        j3c = j3c.view(np.complex128)[...,0]
        out = cp.empty((nkpts,nkpts,naux,nao,nao), dtype=np.complex128)
        kk_conserv = double_translation_indices(kmesh)
        for k in range(nkpts):
            ki_idx, kj_idx = cp.where(kk_conserv == k)
            out[k] = _unpack_cderi_v2(j3c[k], pair_address, kj_idx,
                                      conj_mapping, expLk, nao, axis)
        j3c = expLq_conj = expLq_conjz = None

        # k=ijk_conserv[i,j] provides: -i + j - k = 2n\pi
        # therefore, i=ijk_conserv[k,j]
        ijk_conserv = kk_conserv
        if axis == 0:
            #for ki in range(nkpts):
            #    for kj in range(nkpts):
            #        out[ki,kj] += j3c[ijk_conserv[ki,kj],ki]
            #        => order_KI = ijk_conserv[ki,kj] * nkpts + ki
            order = (ijk_conserv * nkpts + cp.arange(nkpts)[:,None]).ravel()
        else:
            #for ki in range(nkpts):
            #    for kj in range(nkpts):
            #        out[ki,kj] = j3c[ijk_conserv[ki,kj],kj]
            #        => order_KJ = ijk_conserv[ki,kj] * nkpts + kj
            order = (ijk_conserv * nkpts + cp.arange(nkpts)).ravel()
        out = out.reshape(nkpts**2, -1)[order]
        out = out.reshape(nkpts, nkpts, naux, nao, nao).transpose(0,1,3,4,2)

    if is_gamma_point and input_kpts is not None:
        if j_only:
            out = out[None]
        else:
            out = out[None,None]
    return out

def fill_triu_bvk(a, nao, bvkmesh, pair_address=None, conj_mapping=None, bvk_axis=0):
    '''Perform
    a[j,conj_mapping[L],i] = a[i,L,j]
    or
    a[conj_mapping[L],j,i] = a[L,i,j]
    '''
    assert a.flags.c_contiguous
    assert a.dtype == np.float64

    if conj_mapping is None:
        conj_mapping = conj_images_in_bvk_cell(bvkmesh)
    conj_mapping = cp.asarray(conj_mapping, dtype=np.int32)
    bvk_ncells = np.prod(bvkmesh)

    if bvk_axis == 0:
        assert a.size == nao*bvk_ncells*nao
        assert pair_address is None
        err = libpbc.fill_bvk_triu_axis0(
            ctypes.cast(a.data.ptr, ctypes.c_void_p),
            ctypes.cast(conj_mapping.data.ptr, ctypes.c_void_p),
            ctypes.c_int(nao), ctypes.c_int(bvk_ncells),
            ctypes.c_void_p(cp.cuda.get_current_stream().ptr))
        if err != 0:
            raise RuntimeError('fill_bvk_triu failed')
    else:
        assert bvk_axis == 1
        assert pair_address is not None
        if a.ndim == 1:
            naux = 1
            a = a[:,None]
        else:
            naux = a.shape[-1]
            a = a.reshape(-1, naux)
        assert a.shape[0] == nao*bvk_ncells*nao
        err = libpbc.fill_bvk_triu(
            ctypes.cast(a.data.ptr, ctypes.c_void_p),
            ctypes.cast(pair_address.data.ptr, ctypes.c_void_p),
            ctypes.cast(conj_mapping.data.ptr, ctypes.c_void_p),
            ctypes.c_int(len(pair_address)),
            ctypes.c_int(bvk_ncells), ctypes.c_int(nao), ctypes.c_int(naux),
            ctypes.c_void_p(cp.cuda.get_current_stream().ptr))
        if err != 0:
            raise RuntimeError('fill_bvk_triu failed')
    return a

class SRInt3c2eOpt:
    """Short-range three-center pairs with shell-level permutation symmetry.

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
    def __init__(self, cell, auxcell, omega, bvkmesh=None, *, pair_symmetry_level='recontracted_shell'):
        if pair_symmetry_level not in ('recontracted_shell', 'sorted_shell'):
            raise ValueError(f'Unknown pair symmetry level: {pair_symmetry_level}')
        self.pair_symmetry_level = pair_symmetry_level
        self.omega = abs(omega)
        self.cell = cell
        self.auxcell = auxcell

        if bvkmesh is None:
            bvkmesh = np.ones(3, dtype=int)
        self.bvkmesh = bvkmesh

        self.rcut = None
        self._mesh = None
        self._int3c2e_envs = None
        self.bvkcell = None
        self.bvkmesh_Ls = None
        self.bvk_auxcell = None
        self.bas_ij_cache = None
        self.img_idx = None
        self.img_offsets = None
        self.dd_ft_opt = None

    def build(self, separate_dd=False, contraction_group_size=None):
        """Build pair and image lists, optionally separating diffuse pairs.

        separate_dd:
            With separate_dd=True, the SR evaluator contains only compact pairs;
            dd_ft_opt holds the complementary Fourier-transform pair list.

        contraction_group_size : int, optional
            Maximum number of Cartesian orbital AOs per contraction group.
            Primitive contributions belonging to one contracted shell remain
            together. If omitted, estimate the group size from available GPU
            memory, the auxiliary basis size, and the BvK cell count.
        """
        assert not self.cell.space_group_symmetry
        auxcell = self.auxcell = SortedCell.from_cell(self.auxcell)
        cell = self.cell = SortedCell.from_cell(
            self.cell, group_size=contraction_group_size, decontract=True,
            diffuse_cutoff=0.25)
        assert cell.uniq_l_ctr[:,0].max() <= LMAX
        assert auxcell.uniq_l_ctr[:,0].max() <= L_AUX_MAX

        bvkmesh = self.bvkmesh
        bvk_ncells = np.prod(bvkmesh)

        omega = self.omega
        cell.omega = -omega
        auxcell.omega = -omega
        # Adjust the rcut because the default cell.rcut is estimated based on
        # overlap integrals
        self.auxcell.rcut = _estimate_sr_2c2e_rcut(auxcell, -omega, cell.precision*1e-3)

        self.bvkmesh_Ls = translation_vectors_for_kmesh(cell, bvkmesh, True)
        if np.prod(bvkmesh) == 1:
            bvkcell = cell
            bvk_auxcell = auxcell
        else:
            bvkcell = pbctools.super_cell(cell, bvkmesh, wrap_around=True)
            # PTR_BAS_COORD was not initialized in pbctools.supe_rcell
            bvkcell._bas[:,PTR_BAS_COORD] = bvkcell._atm[bvkcell._bas[:,ATOM_OF],PTR_COORD]
            bvk_auxcell = pbctools.super_cell(auxcell, bvkmesh, wrap_around=True)
            bvk_auxcell._bas[:,PTR_BAS_COORD] = bvk_auxcell._atm[bvk_auxcell._bas[:,ATOM_OF],PTR_COORD]
        self.bvkcell = bvkcell
        self.bvk_auxcell = bvk_auxcell

        if self.rcut is None:
            rcut = max(estimate_rcut(cell, auxcell, -omega).max(), cell.rcut)
            self.rcut = rcut
        Ls = asarray(bvkcell.get_lattice_Ls(rcut=self.rcut))
        Ls = Ls[cp.linalg.norm(Ls-.5, axis=1).argsort()]
        nimgs = len(Ls)
        logger.debug(cell, 'int3c2e_kernel omega = %g, rcut = %g, nimgs = %d',
                     omega, self.rcut, nimgs)

        _atm, _bas, _env = conc_env(
            bvkcell._atm, bvkcell._bas, _scale_sp_ctr_coeff(bvkcell),
            bvk_auxcell._atm, bvk_auxcell._bas, _scale_sp_ctr_coeff(bvk_auxcell))
        #NOTE: PTR_BAS_COORD is not updated in conc_env()
        off = _bas[bvkcell.nbas,PTR_EXP] - bvk_auxcell._bas[0,PTR_EXP]
        _bas[bvkcell.nbas:,PTR_BAS_COORD] += off
        ao_loc = bvkcell.ao_loc
        aux_loc = bvk_auxcell.ao_loc_nr(cart=True)
        ao_loc = cp.asarray(_conc_locs(ao_loc, aux_loc), dtype=np.int32)
        self._int3c2e_envs = PBCIntEnvVars.new(
            cell.natm, cell.nbas, bvk_ncells, nimgs, _atm, _bas, _env, ao_loc, Ls)

        exps, coef = extract_pgto_params(bvkcell, 'diffuse')
        aux_exps, aux_coef = extract_pgto_params(bvk_auxcell, 'diffuse')
        self.diffuse_exps = cp.asarray(np.append(exps, aux_exps), dtype=np.float32)
        self.diffuse_coefs = cp.asarray(np.append(coef, aux_coef), dtype=np.float32)
        log_c = cp.log(self.diffuse_coefs)

        self.cutoff = cutoff = self.estimate_cutoff_with_penalty()
        log_cutoff = math.log(cutoff)

        nbas = cell.nbas
        img_counts = cp.zeros((nbas*bvk_ncells*nbas), dtype=np.uint32)
        recontract_symmetry = self.pair_symmetry_level == 'recontracted_shell'
        parent_shell = cp.asarray(cell.shell_to_recontract_bas) if recontract_symmetry else None
        contraction_group = cp.asarray(np.repeat(
            cell.contraction_group_ids, cell.l_ctr_counts), dtype=np.int32)
        symmetric = 1
        stream = cp.cuda.get_current_stream()
        libpbc.bvk_ovlp_img_counts(
            ctypes.cast(img_counts.data.ptr, ctypes.c_void_p),
            ctypes.byref(self._int3c2e_envs),
            ctypes.cast(self.diffuse_exps.data.ptr, ctypes.c_void_p),
            ctypes.cast(log_c.data.ptr, ctypes.c_void_p),
            ctypes.c_float(log_cutoff), ctypes.c_int(symmetric),
            ctypes.c_void_p(parent_shell.data.ptr if recontract_symmetry else 0),
            ctypes.c_void_p(contraction_group.data.ptr),
            ctypes.c_void_p(stream.ptr))

        mask = img_counts > 0
        dd_bas_ij_cache = {}
        if separate_dd:
            # Needs more tests to determine which scheme to use
            if 1:
                from gpu4pyscf.pbc.scf.rsjk import _search_diffuse_pairs
                mask = mask.reshape(nbas, bvk_ncells, nbas)
                pair_mask = _search_diffuse_pairs(cell, self.mesh)
                dd_mask = mask & pair_mask[:,None,:]
                # Exclude diffuse pairs from bas_ij_cache
                mask &= ~pair_mask[:,None,:]
            else:
                from gpu4pyscf.pbc.tools.pbc import mesh_to_ke
                exps, coef = extract_pgto_params(cell, 'compact')
                exps = cp.asarray(exps, dtype=np.float32)
                coef = cp.asarray(coef, dtype=np.float32)
                bas_ij_idx = cp.asarray(cp.where(mask.ravel())[0], dtype=cp.int64)
                npairs = len(bas_ij_idx)
                dressed_precision = cell.precision * max(1, 1e-2*cell.vol)
                Ecut = cp.empty(npairs, dtype=np.float32)
                err = libpbc.estimate_aft_Ecut1(
                    ctypes.cast(Ecut.data.ptr, ctypes.c_void_p),
                    ctypes.cast(bas_ij_idx.data.ptr, ctypes.c_void_p),
                    ctypes.byref(self._int3c2e_envs),
                    ctypes.cast(exps.data.ptr, ctypes.c_void_p),
                    ctypes.cast(coef.data.ptr, ctypes.c_void_p),
                    ctypes.c_int(npairs),
                    ctypes.c_float(math.log(dressed_precision)),
                    ctypes.c_void_p(stream.ptr))
                if err != 0:
                    raise RuntimeError('estimate_aft_Ecut kernel failed')
                ke_cutoff = mesh_to_ke(cell.lattice_vectors(), self.mesh).min()
                dd_mask = mask.copy()
                mask[bas_ij_idx[Ecut <= ke_cutoff]] = False
                dd_mask[bas_ij_idx[Ecut > ke_cutoff]] = False
                dd_mask = dd_mask.reshape(nbas, bvk_ncells, nbas)

        mask = mask.reshape(nbas, bvk_ncells, nbas)

        self.bas_ij_cache = bas_ij_cache = {}
        group_ids = cell.contraction_group_ids
        groups = len(group_ids)
        l_ctr_offsets = _counts_to_offsets(cell.l_ctr_counts)
        img = cp.arange(bvk_ncells, dtype=np.uint32) * nbas
        # Parent diagonals may span multiple contraction patterns.
        if recontract_symmetry:
            ij_tasks = [(i, j) for i in range(groups) for j in range(groups)
                        if group_ids[i] >= group_ids[j]]
        else:
            ij_tasks = [(i, j) for i in range(groups) for j in range(i+1)]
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
            if separate_dd:
                sub_mask = dd_mask[ish0:ish1,:,jsh0:jsh1]
                dd_bas_ij_cache[i, j] = bas_ij[sub_mask]

        self.bas_ij_cache = bas_ij_cache = dict(cell.iter_pair_by_contraction_group(bas_ij_cache))
        dd_bas_ij_cache = dict(cell.iter_pair_by_contraction_group(dd_bas_ij_cache))
        bas_ij_idx = cp.hstack(list(bas_ij_cache.values()), dtype=np.uint32)
        img_offsets = cp.empty(bas_ij_idx.size+1, dtype=np.uint32)
        img_counts[bas_ij_idx].cumsum(out=img_offsets[1:])
        img_offsets[0] = 0
        img_idx_size = img_offsets[-1].get()
        assert img_idx_size < 2**32
        img_idx = cp.zeros(img_idx_size, dtype=np.int32)
        if len(bas_ij_idx) > 0:
            libpbc.bvk_ovlp_img_idx(
                ctypes.cast(img_idx.data.ptr, ctypes.c_void_p),
                ctypes.cast(img_offsets.data.ptr, ctypes.c_void_p),
                ctypes.cast(bas_ij_idx.data.ptr, ctypes.c_void_p),
                ctypes.c_int(len(bas_ij_idx)),
                ctypes.byref(self._int3c2e_envs),
                ctypes.cast(self.diffuse_exps.data.ptr, ctypes.c_void_p),
                ctypes.cast(log_c.data.ptr, ctypes.c_void_p),
                ctypes.c_float(log_cutoff),
                ctypes.c_void_p(stream.ptr))
        self.img_idx = img_idx
        self.img_offsets = img_offsets

        self.dd_ft_opt = None
        if separate_dd:
            bas_ij_idx = cp.hstack(list(dd_bas_ij_cache.values()), dtype=np.uint32)
            if len(bas_ij_idx) > 0:
                img_offsets = cp.empty(bas_ij_idx.size+1, dtype=np.uint32)
                img_counts[bas_ij_idx].cumsum(out=img_offsets[1:])
                img_offsets[0] = 0
                img_idx_size = img_offsets[-1].get()
                assert img_idx_size < 2**32
                img_idx = cp.zeros(img_idx_size, dtype=np.int32)
                libpbc.bvk_ovlp_img_idx(
                    ctypes.cast(img_idx.data.ptr, ctypes.c_void_p),
                    ctypes.cast(img_offsets.data.ptr, ctypes.c_void_p),
                    ctypes.cast(bas_ij_idx.data.ptr, ctypes.c_void_p),
                    ctypes.c_int(len(bas_ij_idx)),
                    ctypes.byref(self._int3c2e_envs),
                    ctypes.cast(self.diffuse_exps.data.ptr, ctypes.c_void_p),
                    ctypes.cast(log_c.data.ptr, ctypes.c_void_p),
                    ctypes.c_float(log_cutoff),
                    ctypes.c_void_p(stream.ptr))
                self.dd_ft_opt = dd_ft_opt = FTOpt.from_intopt(self)
                dd_ft_opt.bas_ij_cache = dd_bas_ij_cache
                dd_ft_opt.img_idx = img_idx
                dd_ft_opt.img_offsets = img_offsets
                logger.debug(cell, 'Separated %d diffuse shell pairs', len(bas_ij_idx))
        return self

    @property
    def int3c2e_envs(self):
        _int3c2e_envs = self._int3c2e_envs
        if _int3c2e_envs is None or cp.cuda.device.get_device_id() == _int3c2e_envs.device:
            return self._int3c2e_envs
        return _int3c2e_envs.copy()
    @property
    def rys_envs(self):
        return self.int3c2e_envs

    @property
    def mesh(self):
        from gpu4pyscf.pbc.df.rsdf_builder import estimate_ke_cutoff_for_omega
        if self._mesh is not None:
            return self._mesh
        cell = self.cell
        omega = self.omega
        ke_cutoff = estimate_ke_cutoff_for_omega(cell, omega)
        mesh = cell.cutoff_to_mesh(ke_cutoff)
        mesh = cell.symmetrize_mesh(mesh)
        return mesh
    @mesh.setter
    def mesh(self, x):
        self._mesh = x

    def estimate_cutoff_with_penalty(self):
        cell = self.cell.cell
        auxcell = self.auxcell.cell
        vol = self.bvkcell.vol
        omega = self.omega
        aux_exp, _, aux_l = most_diffuse_pgto(auxcell)
        cell_exp, _, cell_l = most_diffuse_pgto(cell)
        if omega == 0:
            theta = 1./(1./(cell_exp*2) + 1./aux_exp)
        else:
            theta = 1./(1./(cell_exp*2) + 1./aux_exp + omega**-2)
        rcut = self.rcut
        lsum = cell_l * 2 + aux_l + 1
        rad = vol**(-1./3) * rcut + 1
        surface = 4*np.pi * rad**2
        lattice_sum_factor = 2*np.pi*rcut*lsum/(vol*theta) + surface
        cutoff = cell.precision / lattice_sum_factor
        logger.debug1(cell, 'int3c_kernel integral omega=%g theta=%g cutoff=%g',
                      omega, theta, cutoff)
        return cutoff

    def _split_bas_ij_idx(self, batch_size, pair_per_block, bas_ij_cache=None):
        """Batch complete contraction-group pairs within a Cartesian AO limit.

        bas_ij_cache defaults to the compact SR pairs; pass the DD cache to
        use the same partitioning for its Fourier-transform batches.
        """
        cell = self.cell
        if bas_ij_cache is None:
            bas_ij_cache = self.bas_ij_cache
        if batch_size is None or _cart_ao_pairs(cell, bas_ij_cache) <= batch_size:
            return [cell.aggregate_shl_pairs(bas_ij_cache, pair_per_block)]

        batch_offsets = contraction_group_pair_offsets(
            bas_ij_cache, cell.contraction_group_ids)
        bas_ij_idx, shl_pair_offsets = cell.aggregate_shl_pairs(
            bas_ij_cache, pair_per_block)
        ao_pair_loc = get_ao_pair_loc(cell.uniq_l_ctr[:,0], bas_ij_cache, cart=True)
        counts = np.diff(ao_pair_loc[cp.asarray(batch_offsets)].get())
        assert counts.max(initial=0) <= batch_size
        block_offsets = shl_pair_offsets.get()
        assert np.isin(batch_offsets, block_offsets).all()
        block_splits = np.searchsorted(block_offsets, batch_offsets)
        batches = []
        for p0, p1, b0, b1 in zip(batch_offsets[:-1], batch_offsets[1:],
                                  block_splits[:-1], block_splits[1:]):
            batches.append((bas_ij_idx[p0:p1], shl_pair_offsets[b0:b1+1]-int(p0)))
        return batches

    def int3c2e_evaluator(self, ao_pair_batch_size=None, aux_batch_size=None,
                        *, estimator_scale=None, angular_cache='direct', aux_contraction=False,
                        _screening_profile=None, lattice_tail=None, _tail_budget_scale=1.):
        '''Return the SR evaluator, primitive shell-pair batches and aux offsets.

        evaluate_j3c(shl_pair_batch_id, aux_batch_id, out=None) returns a
        GPU [Cartesian primitive pair, image, aux] buffer for the selected batches.
        aux_offsets delimit each auxiliary batch in the sorted auxiliary basis.
        aux_batch_size limits Cartesian auxiliary AOs, keeping shells whole.
        Pair recontraction is set up separately with _pair_recontraction_info.
        estimator_scale optionally enables the unvalidated direct SR screen;
        see sr_aux_e2. None preserves the legacy kernel and its task allocation.
        '''
        _tail_budget_scale = float(_tail_budget_scale)
        if not math.isfinite(_tail_budget_scale) or _tail_budget_scale <= 0:
            raise ValueError('tail budget scale must be finite and positive')
        if lattice_tail is None and _tail_budget_scale != 1.:
            raise ValueError('tail budget scale requires lattice_tail')
        if lattice_tail not in (None, 'leading', 'envelope', 'leading_radius'):
            raise ValueError('unknown lattice_tail')
        if lattice_tail is not None and (angular_cache != 'fixed' or estimator_scale is None):
            raise ValueError('lattice_tail requires the fixed cached estimator')
        if lattice_tail is not None and np.prod(self.bvkmesh) != 1:
            raise ValueError('lattice_tail currently supports Gamma BvK only')
        cache_modes = {'direct': 0, 'threshold': 1, 'fixed': 2, 'refine1': 3, 'refine2': 4}
        if angular_cache not in cache_modes:
            raise ValueError(f'unknown angular_cache: {angular_cache}')
        cache_mode = cache_modes[angular_cache]
        if aux_contraction and not cache_mode:
            raise ValueError('aux_contraction requires a cached angular estimator')
        if aux_contraction:
            cache_mode += 4
        if cache_mode and estimator_scale is None:
            raise ValueError('cached angular estimators require estimator_scale')
        if _screening_profile not in (None, 'setup', 'screen'):
            raise ValueError('unknown screening profile')
        if _screening_profile is not None and not cache_mode and estimator_scale is not None:
            raise ValueError('screening profiles require legacy or cached screening')
        if estimator_scale is not None:
            estimator_scale = float(estimator_scale)
            if not math.isfinite(estimator_scale) or estimator_scale <= 0:
                raise ValueError('estimator_scale must be finite and positive')
            if not math.isfinite(self.omega) or self.omega == 0:
                raise ValueError('the experimental SR estimator requires nonzero omega')
        if self.bvkmesh_Ls is None:
            self.build()

        cell = self.cell
        auxcell = self.auxcell
        bvk_ncells = np.prod(self.bvkmesh)

        nsp_per_block, gout_stride, shm_size = int3c2e_scheme(
            gout_width=GOUT_WIDTH, cache_cart_idx=True)
        lmax = cell.uniq_l_ctr[:,0].max()
        laux = auxcell.uniq_l_ctr[:,0].max()
        shm_size_max = shm_size[:laux+1,:lmax+1,:lmax+1].max()

        uniq_l_ctr_aux = auxcell.uniq_l_ctr
        l_ctr_aux_offsets = _counts_to_offsets(auxcell.l_ctr_counts)
        # Split auxbasis in the unit cell. A large aux_batch can overflow the POOL_SIZE
        _aux_batch_size = POOL_SIZE // bvk_ncells // 8
        if aux_batch_size is not None:
            _aux_batch_size = min(aux_batch_size, _aux_batch_size)
        l_ctr_aux_offsets, uniq_l_ctr_aux = _split_l_ctr_pattern(
            l_ctr_aux_offsets, uniq_l_ctr_aux, _aux_batch_size)

        aux_loc = auxcell.ao_loc
        aux_groups, aux_offsets = _group_ksh_batches(
            l_ctr_aux_offsets, uniq_l_ctr_aux, aux_loc, aux_batch_size)

        pair_per_block = _get_shl_pair_per_block(np.diff(l_ctr_aux_offsets), bvk_ncells)
        bas_ij_batches = self._split_bas_ij_idx(
            ao_pair_batch_size, pair_per_block)
        shl_pair_batch_offsets = _counts_to_offsets(
            np.asarray([len(pairs) for pairs, _ in bas_ij_batches], dtype=np.int64))
        ao_pair_counts = _count_ao_pairs(cell, bas_ij_batches, True, bvk_ncells)

        l = cp.asarray(cell._bas[:,ANG_OF], dtype=np.int32)
        nf = (l + 1) * (l + 2) // 2

        logger.debug1(self.cell, 'sp_batches = %d, ksh_batches = %d',
                      len(bas_ij_batches), len(aux_groups))
        diffuse_exps = cp.asarray(self.diffuse_exps)
        diffuse_coefs = cp.asarray(self.diffuse_coefs)
        log_cutoff = math.log(self.cutoff)

        workers = gpu_specs['multiProcessorCount']
        pool = cp.empty(workers * POOL_SIZE*(MAX_IMGS_PER_TASK+2) + 1, dtype=np.uint32)
        head = pool[-1:]
        task_pool = empty_aligned((workers, POOL_SIZE*16), np.int32, alignment=128)
        int3c2e_envs = self.int3c2e_envs
        rys = _get_rys_table(lmax + laux // 2 + 1, -self.omega)
        img_idx = cp.asarray(self.img_idx)
        img_offsets = cp.asarray(self.img_offsets)
        kern = libpbc.PBCsr_int3c2e_latsum23
        estimator_args = []
        cached_pool = profile_stats = None
        if cache_mode:
            kern = libpbc.PBCsr_int3c2e_latsum23_cached
            kern.restype = ctypes.c_int
            # Seven double-sized words per task, including persistent bra-row cutoff.
            cached_pool = cp.empty((workers, POOL_SIZE, 7), dtype=np.float64)
            profile_stats = cp.zeros(3, dtype=np.uint64)
            profile_mode = {None: 0, 'setup': 1, 'screen': 2}[_screening_profile]
            estimator_args = [ctypes.c_double(estimator_scale), ctypes.c_int(cache_mode),
                              ctypes.c_int(profile_mode),
                              ctypes.c_void_p(cached_pool.data.ptr),
                              ctypes.c_void_p(profile_stats.data.ptr)]
            if lattice_tail is not None:
                # Absolute column sums bound reconstruction in the original AO
                # tensor. Factor two covers the explicit transpose accumulation.
                orbital_gain = float(cp.abs(cell.ctr_coeff).sum(axis=0).max().get())
                aux_gain = float(cp.abs(auxcell.ctr_coeff).sum(axis=0).max().get())
                gain = max(1., 2*orbital_gain**2*aux_gain)
                # Research-only budget relaxation; never changes cell.precision,
                # global images, overlap epsilon, or the old epsilon that seeds T.
                tail_budget = _tail_budget_scale*min(cell.precision, auxcell.precision)/gain
                self.tail_reconstruction_gain = gain
                self.tail_native_budget = tail_budget
                kern = libpbc.PBCsr_int3c2e_latsum23_tail
                kern.restype = ctypes.c_int
                estimator_args += [ctypes.c_int({'leading': 1, 'envelope': 2, 'leading_radius': 3}[lattice_tail]),
                                   ctypes.c_double(tail_budget), ctypes.c_double(cell.vol)]
        elif estimator_scale is not None:
            kern = libpbc.PBCsr_int3c2e_latsum23_estimator
            kern.restype = ctypes.c_int
            estimator_args = [ctypes.c_double(estimator_scale)]
        elif _screening_profile is not None:
            kern = libpbc.PBCsr_int3c2e_latsum23_profile
            kern.restype = ctypes.c_int
            profile_stats = cp.zeros(3, dtype=np.uint64)
            estimator_args = [ctypes.c_int({'setup': 1, 'screen': 2}[_screening_profile]),
                              ctypes.c_void_p(profile_stats.data.ptr)]

        def evaluate_j3c(shl_pair_batch_id=0, aux_batch_id=0, out=None):
            bas_ij_idx, shl_pair_offsets = bas_ij_batches[shl_pair_batch_id]
            i, j = divmod(bas_ij_idx, cell.nbas*bvk_ncells)
            j = j % cell.nbas
            ao_pair_loc = _counts_to_offsets(nf[i] * nf[j])
            nao_pair = ao_pair_counts[shl_pair_batch_id]

            # Indexing the aux-basis within the first cell
            aux_group = aux_groups[aux_batch_id]
            aux_ao_offset = aux_group.ao_range[0]
            naux = aux_group.ao_range[1] - aux_ao_offset
            # Private benchmark mode returns [tasks, candidate images, survivors].
            # Setup profile executes task scheduling/initialization only; screen
            # profile additionally scans images, without evaluating any integrals.
            if _screening_profile is None:
                out = ndarray((nao_pair, bvk_ncells, naux), buffer=out)
            else:
                out = cp.zeros(1)
            # The output buffer must be initialized because integral screening
            # based on SR integrals is performed in the kernel, and certain ~0
            # shell-tritets are not evaluated, leaving the output buffer untouched
            out.fill(0.)
            if out.size == 0:
                return out
            p0, p1 = shl_pair_batch_offsets[shl_pair_batch_id:shl_pair_batch_id+2]
            # The batch is contiguous in cache order. Keep absolute offsets
            # into the shared image array; no image copying is needed.
            batch_img_offsets = img_offsets[p0:p1+1]
            err = kern(
                ctypes.cast(out.data.ptr, ctypes.c_void_p),
                ctypes.byref(int3c2e_envs), ctypes.byref(rys),
                ctypes.cast(pool.data.ptr, ctypes.c_void_p),
                ctypes.cast(task_pool.data.ptr, ctypes.c_void_p),
                ctypes.cast(head.data.ptr, ctypes.c_void_p),
                ctypes.c_int(shm_size_max),
                ctypes.c_int(len(shl_pair_offsets) - 1),
                ctypes.c_int(len(aux_group.sub_batch_offsets) - 1),
                ctypes.cast(bas_ij_idx.data.ptr, ctypes.c_void_p),
                ctypes.cast(shl_pair_offsets.data.ptr, ctypes.c_void_p),
                ctypes.cast(aux_group.sub_batch_offsets.data.ptr, ctypes.c_void_p),
                ctypes.cast(img_idx.data.ptr, ctypes.c_void_p),
                ctypes.cast(batch_img_offsets.data.ptr, ctypes.c_void_p),
                ctypes.cast(gout_stride.data.ptr, ctypes.c_void_p),
                ctypes.cast(ao_pair_loc.data.ptr, ctypes.c_void_p),
                ctypes.c_int(0), ctypes.c_int(aux_ao_offset),
                ctypes.c_int(auxcell.nbas), ctypes.c_int(naux),
                ctypes.cast(diffuse_exps.data.ptr, ctypes.c_void_p),
                ctypes.cast(diffuse_coefs.data.ptr, ctypes.c_void_p),
                ctypes.c_float(log_cutoff),
                *estimator_args,
                ctypes.c_void_p(cp.cuda.get_current_stream().ptr))
            if err != 0:
                raise RuntimeError('fill_int3c2e kernel')
            # Keep cached_pool alive for every asynchronous kernel invocation.
            if cached_pool is not None:
                assert cached_pool.shape == (workers, POOL_SIZE, 7)
            return out if _screening_profile is None else profile_stats

        return evaluate_j3c, bas_ij_batches, aux_offsets

    pair_and_diag_indices = FTOpt.pair_and_diag_indices

    def contract_dm(self, dm, kpts=None, hermi=0, sort_output=True):
        assert self.pair_symmetry_level == 'recontracted_shell'
        input_kpts = kpts
        kpts, _ = _normalize_kpts(self.cell, kpts)
        assert dm.shape[1] == self.cell.nao
        if self.bvkmesh_Ls is None:
            self.build()

        if hermi != 1:
            dm = transpose_sum(dm, inplace=False)
        if input_kpts is None:
            assert dm.dtype == np.float64
        elif kpts.is_gamma_only():
            dm = cp.asarray(dm.real, order='C')
        else:
            expLk = cp.exp(1j*asarray(self.bvkmesh_Ls).dot(asarray(kpts.kpts).T))
            dm = contract('Lk,kpq->Lpq', expLk, dm)
            dm = cp.asarray(dm.real, order='C')
            dm *= 1./len(kpts)
        assert dm.dtype == np.float64
        assert dm.flags.c_contiguous
        dm = _scale_diagonal(
            dm.copy(), self.cell.p_ao_loc, self.cell.shell_to_recontract_bas)

        cell = self.cell
        auxcell = self.auxcell
        bvk_ncells = np.prod(self.bvkmesh)

        l_ctr_aux_offsets = _counts_to_offsets(auxcell.l_ctr_counts)
        # Split auxbasis in the unit cell. A large aux_batch can overflow the POOL_SIZE
        aux_batch_size = POOL_SIZE // bvk_ncells // 8
        l_ctr_aux_offsets, _ = _split_l_ctr_pattern(
            l_ctr_aux_offsets, auxcell.uniq_l_ctr, aux_batch_size)

        nsp_per_block, gout_stride, shm_size = int3c2e_scheme(
            cache_cart_idx=True, gout_width=28, gout_ndim='k')
        lmax = cell.uniq_l_ctr[:,0].max()
        laux = auxcell.uniq_l_ctr[:,0].max()
        shm_size_max = shm_size[:laux+1,:lmax+1,:lmax+1].max()
        bvk_ncells = len(self.bvkmesh_Ls)
        pair_per_block = _get_shl_pair_per_block(np.diff(l_ctr_aux_offsets), bvk_ncells)
        bas_ij_idx, shl_pair_offsets = cell.aggregate_shl_pairs(
            self.bas_ij_cache, pair_per_block)

        diffuse_exps = cp.asarray(self.diffuse_exps)
        diffuse_coefs = cp.asarray(self.diffuse_coefs)
        log_cutoff = math.log(self.cutoff)

        workers = gpu_specs['multiProcessorCount']
        pool = cp.empty(workers * POOL_SIZE*(MAX_IMGS_PER_TASK+2) + 1, dtype=np.uint32)
        head = pool[-1:]
        task_pool = empty_aligned((workers, POOL_SIZE*16), np.int32, alignment=128)
        int3c2e_envs = self.int3c2e_envs
        rys = _get_rys_table(lmax + laux // 2 + 1, -self.omega)
        img_idx = cp.asarray(self.img_idx)
        img_offsets = cp.asarray(self.img_offsets)

        naux = auxcell.nao
        vj_aux = cp.zeros(naux)
        err = libpbc.PBCcontract_int3c2e_dm(
            ctypes.cast(vj_aux.data.ptr, ctypes.c_void_p),
            ctypes.cast(dm.data.ptr, ctypes.c_void_p),
            ctypes.byref(int3c2e_envs), ctypes.byref(rys),
            ctypes.cast(pool.data.ptr, ctypes.c_void_p),
            ctypes.cast(task_pool.data.ptr, ctypes.c_void_p),
            ctypes.cast(head.data.ptr, ctypes.c_void_p),
            ctypes.c_int(shm_size_max),
            ctypes.c_int(len(shl_pair_offsets) - 1),
            ctypes.c_int(auxcell.nbas),
            ctypes.cast(bas_ij_idx.data.ptr, ctypes.c_void_p),
            ctypes.cast(shl_pair_offsets.data.ptr, ctypes.c_void_p),
            ctypes.cast(img_idx.data.ptr, ctypes.c_void_p),
            ctypes.cast(img_offsets.data.ptr, ctypes.c_void_p),
            ctypes.cast(gout_stride.data.ptr, ctypes.c_void_p),
            ctypes.cast(diffuse_exps.data.ptr, ctypes.c_void_p),
            ctypes.cast(diffuse_coefs.data.ptr, ctypes.c_void_p),
            ctypes.c_float(log_cutoff),
            ctypes.c_void_p(cp.cuda.get_current_stream().ptr))
        if err != 0:
            raise RuntimeError('contract_int3c2e_dm failed')
        if hermi == 1:
            vj_aux *= 2
        if sort_output:
            vj_aux = auxcell.apply_CT_dot(vj_aux)
        return vj_aux

    def contract_auxvec(self, auxvec, kpts=None, sort_output=True):
        """Contract to AO matrices.

        kpts follows the PySCF kpts convention; see
        gpu4pyscf.pbc.lib.kpts_helper._normalize_kpts.
        """
        assert self.pair_symmetry_level == 'recontracted_shell'
        kpts, is_single_kpt = _normalize_kpts(self.cell, kpts)
        is_gamma_point = kpts.is_gamma_only()
        assert auxvec.dtype == np.float64
        assert auxvec.ndim == 1
        assert len(auxvec) == self.auxcell.nao
        auxvec = cp.asarray(auxvec)
        if self.bvkmesh_Ls is None:
            self.build()

        cell = self.cell
        auxcell = self.auxcell
        bvk_ncells = len(self.bvkmesh_Ls)

        l_ctr_aux_offsets = _counts_to_offsets(auxcell.l_ctr_counts)
        # Split auxbasis in the unit cell. A large aux_batch can overflow the POOL_SIZE
        aux_batch_size = POOL_SIZE // bvk_ncells // 8
        l_ctr_aux_offsets, _ = _split_l_ctr_pattern(
            l_ctr_aux_offsets, auxcell.uniq_l_ctr, aux_batch_size)

        nsp_per_block, gout_stride, shm_size = int3c2e_scheme(
            cache_cart_idx=True, gout_width=29, gout_ndim='ij')
        lmax = cell.uniq_l_ctr[:,0].max()
        laux = auxcell.uniq_l_ctr[:,0].max()
        shm_size_max = shm_size[:laux+1,:lmax+1,:lmax+1].max()
        pair_per_block = _get_shl_pair_per_block(np.diff(l_ctr_aux_offsets), bvk_ncells)
        bas_ij_idx = cell.aggregate_shl_pairs(self.bas_ij_cache, pair_per_block)[0]

        l_ctr_aux_offsets = _counts_to_offsets(auxcell.l_ctr_counts)
        ksh_offsets = cp.asarray(l_ctr_aux_offsets, dtype=np.int32)

        diffuse_exps = cp.asarray(self.diffuse_exps)
        diffuse_coefs = cp.asarray(self.diffuse_coefs)
        log_cutoff = math.log(self.cutoff)

        workers = gpu_specs['multiProcessorCount']
        pool = cp.empty(workers * POOL_SIZE*(MAX_IMGS_PER_TASK+2) + 1, dtype=np.uint32)
        head = pool[-1:]
        task_pool = empty_aligned((workers, POOL_SIZE*16), np.int32, alignment=128)
        int3c2e_envs = self.int3c2e_envs
        rys = _get_rys_table(lmax + laux // 2 + 1, -self.omega)
        img_idx = cp.asarray(self.img_idx)
        img_offsets = cp.asarray(self.img_offsets)

        nao = cell.nao
        vj = cp.zeros((nao, bvk_ncells, nao))
        err = libpbc.PBCcontract_int3c2e_auxvec(
            ctypes.cast(vj.data.ptr, ctypes.c_void_p),
            ctypes.cast(auxvec.data.ptr, ctypes.c_void_p),
            ctypes.byref(int3c2e_envs), ctypes.byref(rys),
            ctypes.cast(pool.data.ptr, ctypes.c_void_p),
            ctypes.cast(task_pool.data.ptr, ctypes.c_void_p),
            ctypes.cast(head.data.ptr, ctypes.c_void_p),
            ctypes.c_int(shm_size_max),
            ctypes.c_int(len(bas_ij_idx)),
            ctypes.c_int(len(ksh_offsets) - 1),
            ctypes.c_int(auxcell.nbas),
            ctypes.cast(bas_ij_idx.data.ptr, ctypes.c_void_p),
            ctypes.cast(ksh_offsets.data.ptr, ctypes.c_void_p),
            ctypes.cast(img_idx.data.ptr, ctypes.c_void_p),
            ctypes.cast(img_offsets.data.ptr, ctypes.c_void_p),
            ctypes.cast(gout_stride.data.ptr, ctypes.c_void_p),
            ctypes.cast(diffuse_exps.data.ptr, ctypes.c_void_p),
            ctypes.cast(diffuse_coefs.data.ptr, ctypes.c_void_p),
            ctypes.c_float(log_cutoff),
            ctypes.c_void_p(cp.cuda.get_current_stream().ptr))
        if err != 0:
            raise RuntimeError('contract_int3c2e_auxvec failed')

        if is_gamma_point:
            vj = vj.sum(axis=1)
            vj = vj.reshape(1,nao,nao)
        else:
            nkpts = len(kpts)
            expLk = cp.exp(1j*asarray(self.bvkmesh_Ls).dot(asarray(kpts.kpts).T))
            expLkz = expLk.view(np.float64).reshape(bvk_ncells,nkpts,2)
            vj = contract('Lkz,pLq->kpqz', expLkz, vj)
            vj = vj.view(np.complex128)[:,:,:,0]
        _scale_diagonal(vj, cell.p_ao_loc, cell.shell_to_recontract_bas)
        vj = transpose_sum(vj)
        if sort_output:
            vj = cell.apply_CT_mat_C(vj)
        return vj[0] if is_single_kpt else vj

def _conc_locs(ao_loc1, ao_loc2):
    comp_loc = np.append(ao_loc1[:-1], ao_loc1[-1] + ao_loc2)
    return cp.array(comp_loc, dtype=np.int32)

def int3c2e_scheme(*, shm_size=SHM_SIZE, gout_width=None, gout_ndim='ijk',
                   deriv=None, cache_cart_idx=False):
    return mol_int3c2e_scheme(
        shm_size=shm_size, gout_width=gout_width,
        gout_ndim=gout_ndim, deriv=deriv, cache_cart_idx=cache_cart_idx)

# This modified rcut estimation function will be available in pyscf-2.8 or newer
# TODO: improve the rcut estimation for PBCsr_int3c2e_latsum23 kernel
def estimate_rcut(cell, auxcell, omega):
    '''Estimate rcut for 3c2e SR-integrals'''
    if cell.nbas == 0 or auxcell.nbas == 0:
        return np.zeros(1)

    if omega == 0:
        # No SR integrals in int3c2e if omega=0
        assert cell.dimension == 0
        return np.zeros(1)

    precision = cell.precision
    ak, ck, lk = most_diffuse_pgto(auxcell)

    # the most diffuse orbital basis
    cell_exps, cs = extract_pgto_params(cell, 'diffuse')
    ls = cell._bas[:,ANG_OF]
    r2_cell = np.log(cs**2 / precision * 10**ls + 1e-200) / cell_exps
    ai_idx = r2_cell.argmax()
    ai = cell_exps[ai_idx]
    aj = cell_exps
    li = ls[ai_idx]
    lj = ls
    ci = cs[ai_idx]
    cj = cs

    aij = ai + aj
    lij = li + lj
    l3 = lij + lk
    theta = 1./(omega**-2 + 1./aij + 1./ak)
    norm_ang = ((2*li+1)*(2*lj+1))**.5/(4*np.pi)
    c1 = ci * cj * ck * norm_ang
    sfac = aij*aj/(aij*aj + ai*theta)
    fl = 2
    fac = 2**li*np.pi**2.5*c1 * theta**(l3-.5)
    rad = cell.vol**(-1./3) * cell.rcut + 1
    surface = 4*np.pi * rad**2
    lattice_sum_factor = 2*np.pi*cell.rcut/(cell.vol*theta) + surface
    fac *= lattice_sum_factor
    fac /= aij**(li+1.5) * ak**(lk+1.5) * aj**lj
    fac *= fl / precision

    r0 = cell.rcut  # initial guess
    r0 = (np.log(fac * (sfac*r0+1e-200)**(l3-1) + 1.) / (sfac*theta))**.5
    r0 = (np.log(fac * (sfac*r0+1e-200)**(l3-1) + 1.) / (sfac*theta))**.5
    rcut = r0
    return rcut

def _get_shl_pair_per_block(nksh_per_block, bvk_ncells):
    '''Add the BvK-cell constraint to the maximum number of shell pairs.'''
    max_nksh = int(nksh_per_block.max())
    max_pairs = POOL_SIZE // (max_nksh * bvk_ncells)
    if max_pairs < 1:
        raise RuntimeError(
            f'CUDA task pool is too small: POOL_SIZE={POOL_SIZE}, '
            f'max_nksh={max_nksh}, bvk_ncells={bvk_ncells}')
    # Limit to 8 triplets per block for better load balance
    return min(8, nearest_power2(max_pairs))

class _GroupedBatch:
    batch_range = None
    shl_range = None
    ao_range = None
    sub_batch_offsets = None
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)

def _group_ksh_batches(l_ctr_offsets, uniq_l_ctr, aux_loc, aux_batch_size=None):
    if aux_batch_size is None:
        aux_groups = [
            _GroupedBatch(
                batch_range = (0, len(l_ctr_offsets)-1),
                shl_range = (0, len(aux_loc) - 1),
                ao_range = (0, aux_loc[-1])
            )
        ]
        aux_offsets = np.array(aux_groups[0].ao_range)
    else:
        aux_loc_for_group = aux_loc[l_ctr_offsets]
        # Regroup aux batch into batches. So each kernel launch can handle more aux batches
        #TODO: group_splits = splits_by_blocksize(aux_loc_for_group, aux_batch_size)
        group_splits = range(len(l_ctr_offsets))
        aux_offsets = aux_loc_for_group[group_splits]
        aux_groups = [
            _GroupedBatch(
                batch_range = (i0, i1),
                shl_range = (l_ctr_offsets[i0], l_ctr_offsets[i1]),
                ao_range = (aux_loc_for_group[i0], aux_loc_for_group[i1])
            ) for i0, i1 in zip(group_splits[:-1], group_splits[1:])
        ]
    l_ctr_offsets = asarray(l_ctr_offsets, dtype=np.int32)
    for group in aux_groups:
        batch0, batch1 = group.batch_range
        sub_batches = l_ctr_offsets[batch0:batch1+1]
        group.sub_batch_offsets = sub_batches
    return aux_groups, aux_offsets

def _counts_to_offsets(counts):
    if isinstance(counts, cp.ndarray):
        out = cp.empty(len(counts)+1, dtype=counts.dtype)
    else:
        out = np.empty(len(counts)+1, dtype=counts.dtype)
    counts.cumsum(out=out[1:])
    out[0] = 0
    return out

def _scale_diagonal(a, ao_loc, shell_ids=None, *, aux_axis=None):
    """Half-weight shell-diagonal blocks in place.

    aux_axis=None selects [*, nao, nao]; aux_axis=-1 selects
    [*, nao, nao, naux]. The array must be contiguous.
    """
    assert aux_axis in (None, -1)
    assert a.dtype in (np.float64, np.complex128)
    assert a.flags.c_contiguous
    if a.size == 0:
        return a
    if shell_ids is None:
        shell_ids = np.arange(len(ao_loc) - 1)
    ids = cp.asarray(np.repeat(shell_ids, np.diff(ao_loc)), dtype=np.int32)
    nao = a.shape[-1] if aux_axis is None else a.shape[-2]
    naux = 1 if aux_axis is None else a.shape[-1]
    if aux_axis == -1 or a.dtype == np.complex128:
        # Complex values occupy two doubles on the last axis.
        err = libpbc.scale_tensor_diagonal(
            ctypes.c_void_p(a.data.ptr), ctypes.c_void_p(ids.data.ptr),
            ctypes.c_int(nao), ctypes.c_int(naux * (a.dtype.itemsize // 8)),
            ctypes.c_size_t(a.size // (nao**2 * naux)),
            ctypes.c_void_p(cp.cuda.get_current_stream().ptr))
    else:
        err = libpbc.scale_matrix_diagonal(
            ctypes.c_void_p(a.data.ptr), ctypes.c_void_p(ids.data.ptr),
            ctypes.c_int(nao), ctypes.c_size_t(a.size),
            ctypes.c_void_p(cp.cuda.get_current_stream().ptr))
    if err != 0:
        raise RuntimeError('Shell-diagonal scaling failed')
    return a


def _pair_recontraction_info(cell, bas_ij_batches, cart, bvk_ncells=1):
    """Build per-output gather metadata and contracted addresses in cache order.

    Input pairs are Cartesian. For cart=False, fuse Cartesian-to-spherical
    conversion with primitive contraction.

    Returns:
        recontraction_params: List of (inp_idx, offsets, coef, output_ids)
            NumPy arrays, one tuple per input batch. For batch-local contracted
            pair p, offsets[p]:offsets[p+1] selects its entries in inp_idx and
            coef. inp_idx contains primitive-pair row indices local to the
            batch; coef contains their recontraction weights. Only contributing
            output pairs are included. output_ids maps these local pairs to
            pair_addresses, for copying or adding the recontracted result.
        pair_addresses: Contracted-pair addresses, encoded as
            (i*bvk_ncells + image)*nao + j in the original contracted AO basis.
        pair_offsets: Records the output-pair offsets for each batch. DD batches
            can also contribute to previously registered output pairs.
    """
    lmax = int(cell._bas[:,ANG_OF].max())
    if cart:
        transforms = [np.eye((l+1)*(l+2)//2).ravel() for l in range(lmax+1)]
    else:
        # Primitive s and p components are already normalized.
        transforms = [cart2sph(l, normalized='sp').ravel() for l in range(lmax+1)]
    c2s_offsets = _counts_to_offsets(
        np.array([x.size for x in transforms], dtype=np.int32))
    c2s_data = np.concatenate(transforms)
    angular_nnz = np.array([np.count_nonzero(x) for x in transforms],
                           dtype=np.int32)
    recontract_bas = cp.asnumpy(cell.recontract_bas)
    recontract_coef = cp.asnumpy(cell.recontract_coef)
    recontraction_idx = cp.asnumpy(cell.recontraction_idx)

    nprims = recontract_bas[:,NPRIM_OF]
    prim_offsets = _counts_to_offsets(nprims)
    recon_shell_idx = cell.shell_to_recontract_bas
    prim_id_within_shell = np.empty(cell.nbas, dtype=np.int32)
    prim_id_within_shell[recontraction_idx] = (
        np.arange(cell.nbas) - np.repeat(prim_offsets[:-1], nprims))

    l_ctr = recontract_bas[:,ANG_OF]
    if cart:
        nf_ctr = (l_ctr + 1) * (l_ctr + 2) // 2
    else:
        nf_ctr = l_ctr * 2 + 1
    nf_ctr = nf_ctr * recontract_bas[:,NCTR_OF]

    ao_loc = np.asarray(_counts_to_offsets(nf_ctr), dtype=np.int32)
    nao = int(ao_loc[-1])

    NOT_INITIALIZED = -1
    output_lut = np.full(nao**2*bvk_ncells, NOT_INITIALIZED, dtype=np.int32)
    pair_addresses = np.empty(nao**2*bvk_ncells, dtype=np.int32)

    nctr_max = recontract_bas[:,NCTR_OF].max()
    primitive_nnz = cp.asarray(angular_nnz[cell._bas[:,ANG_OF]], dtype=np.int64)
    size = []
    for bas_ij_idx, _ in bas_ij_batches:
        i = bas_ij_idx // (cell.nbas*bvk_ncells)
        j = bas_ij_idx % cell.nbas
        size.append(int((primitive_nnz[i]*primitive_nnz[j]).sum()))
    size = max(size) * int(nctr_max)**2
    inp_idx = np.empty(size, dtype=np.int32)
    coef = np.empty(size, dtype=np.float64)
    offsets = np.empty(len(pair_addresses)+1, dtype=np.int32)
    offsets[0] = 0

    recontraction_params = []
    pair_offsets = [0]

    cderi_npairs = ctypes.c_int(0)
    for batch_id, (bas_ij_idx, _) in enumerate(bas_ij_batches):
        bas_ij_idx = cp.asnumpy(bas_ij_idx)

        out_count = libpbc.PBCpair_recontraction_info(
            inp_idx.ctypes, offsets.ctypes, coef.ctypes,
            pair_addresses.ctypes, output_lut.ctypes,
            ctypes.byref(cderi_npairs),
            bas_ij_idx.ctypes, ctypes.c_int(len(bas_ij_idx)),
            recon_shell_idx.ctypes, prim_id_within_shell.ctypes,
            recontract_bas.ctypes, recontract_coef.ctypes,
            ao_loc.ctypes,
            ctypes.c_int(cell.nbas), ctypes.c_int(bvk_ncells),
            ctypes.c_int(nao), ctypes.c_int(cart),
            c2s_data.ctypes, c2s_offsets.ctypes, angular_nnz.ctypes)

        pair_offsets.append(cderi_npairs.value)
        # The native metadata uses the shared address table. Keep only pairs
        # touched by this batch so recontraction always writes a local buffer.
        counts = np.diff(offsets[:cderi_npairs.value+1])
        output_ids = np.nonzero(counts)[0].astype(np.int32)
        local_offsets = _counts_to_offsets(counts[output_ids])
        recontraction_params.append(
            (inp_idx[:out_count].copy(), local_offsets,
             coef[:out_count].copy(), output_ids))

    pair_addresses = pair_addresses[:cderi_npairs.value].copy()
    return recontraction_params, pair_addresses, np.asarray(pair_offsets, dtype=np.int32)

def _recontract_cderi_cpu(cderi, j3c, inp_idx, offsets, coef, pair_start=0):
    """Gather host [primitive_pair, aux] into batch-local [aux, contracted_pair].

    inp_idx, offsets and coef use the same gather format as the GPU path.
    pair_start locates the input slice within its full primitive-pair batch.
    """
    assert j3c.dtype == cderi.dtype
    npair, naux = j3c.shape
    assert len(offsets) == cderi.shape[1] + 1
    assert cderi.shape[0] == naux
    if j3c.dtype == np.float64:
        kern = libpbc.PBCrecontract_cderi
    else:
        kern = libpbc.PBCzrecontract_cderi
    kern(cderi.ctypes, j3c.ctypes,
         inp_idx.ctypes, offsets.ctypes, coef.ctypes,
         ctypes.c_int(naux), ctypes.c_int(cderi.shape[1]),
         ctypes.c_int(npair), ctypes.c_int(pair_start))
    return cderi

def _cart_ao_pairs(cell, bas_ij_cache):
    """Count Cartesian AO pairs in a compact or diffuse shell-pair cache."""
    l = cell.uniq_l_ctr[:,0]
    nf = (l + 1) * (l + 2) // 2
    return sum(len(pairs) * int(nf[i]) * int(nf[j])
               for (i, j), pairs in bas_ij_cache.items())

def _count_ao_pairs(cell, bas_ij_batches, cart, ncells=1):
    l = cp.asarray(cell._bas[:,ANG_OF])
    if cart:
        nf = (l + 1) * (l + 2) // 2
    else:
        nf = l * 2 + 1
    bvk_nbas = cell.nbas * ncells
    sizes = []
    for bas_ij_idx, _ in bas_ij_batches:
        i = bas_ij_idx // bvk_nbas
        j = bas_ij_idx % cell.nbas
        sizes.append(int((nf[i]*nf[j]).sum()))
    return cp.array(sizes, dtype=np.int32).get()
