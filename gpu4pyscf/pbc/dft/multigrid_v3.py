#!/usr/bin/env python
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
MultiGrid numerical integration for computing XC matrices

In the current implementation, the memory required by Vxc integrals are
       RKS     UKS
LDA    5*N^3   8*N^3
GGA    8*N^3   14*N^3
MGGA   9*N^3   18*N^3

For 80 GB memory, the upper limits of mesh are approximately
       RKS     UKS
LDA    1200    1000
GGA    1000    850
MGGA   1000    800
'''

import math
import ctypes
import numpy as np
import cupy as cp
import cupyx.scipy.fft as fft
from pyscf import lib
from pyscf.gto import ANG_OF, ATOM_OF, PTR_COORD, PTR_EXP, PTR_COEFF, gto_norm
from pyscf.pbc.lib.kpts import KPoints
from pyscf.pbc.lib.kpts_helper import is_zero
from pyscf.pbc.tools.pbc import super_cell
from pyscf.pbc.tools.k2gamma import translation_vectors_for_kmesh
from gpu4pyscf import BACKEND
from gpu4pyscf.lib import logger
from gpu4pyscf.lib.cupy_helper import (
    contract, transpose_sum, ndarray, asarray, tag_array, load_library,
    get_avail_mem, vec_dot)
from gpu4pyscf.lib.utils import nearest_power2
from gpu4pyscf.__config__ import props as gpu_specs
from gpu4pyscf.lib import multi_gpu
from gpu4pyscf.dft import numint
from gpu4pyscf.pbc import tools
from gpu4pyscf.pbc.tools import get_coulG, ke_to_mesh, mesh_to_ke
from gpu4pyscf.pbc.lib.kpts import KPointSampling
from gpu4pyscf.pbc.lib.kpts_helper import (
    kpts_to_bvkmesh, fft_matrix, _normalize_kpts, _get_kmesh, _as_kpts_array)
from gpu4pyscf.pbc.df.fft_jk import _format_dms, _format_jks
from gpu4pyscf.pbc.df.aft import _get_ZSI
from gpu4pyscf.gto.mole import (
    PTR_BAS_COORD, SortedGTO, SortedCell, PBCIntEnvVars, _scale_sp_ctr_coeff)
from gpu4pyscf.pbc.gto.pseudo.pp_int import get_pp_nl
from gpu4pyscf.pbc.dft import multigrid as multigrid_v1

libmgrid = load_library('libmgrid_v3')
NBAS_MAX = 16777216
LMAX = 4

_kernel_registery = {}

def _is_orthogonal_lattice(a):
    return abs(a - np.diag(a.diagonal())).max() < 1e-5

def _aft_eval_density(ni, dm_sc, kpts=None, with_tau=False):
    cell = ni.sorted_cell
    bvkcell = ni.bvkcell

    a = bvkcell.lattice_vectors()
    assert _is_orthogonal_lattice(a), 'Must be orthogonal lattice'
    b = cell.reciprocal_vectors()

    weight = 1.

    rhoG = cp.zeros(ni.mesh, dtype=np.complex128)
    kern = libmgrid.orth_contract_aopair_dm
    tauG = None
    if with_tau:
        tauG = cp.zeros(ni.mesh, dtype=np.complex128)
        kern = libmgrid.orth_contract_ft_tau_dm

    for bucket in ni.aft_buckets:
        mesh = bucket['mesh']
        mesh_cum = cp.array(np.append(0, np.cumsum(mesh)), dtype=np.int32)
        nimgs = bucket['nimgs']
        nimgs_cum = cp.array(np.append(0, np.cumsum(nimgs*2+1)), dtype=np.int32)
        Gx, Gy, Gz = _get_Gv_bases(mesh, b)
        G_bases = cp.hstack([Gx[0], Gy[1], Gz[2]])
        L_bases = _get_L_bases(nimgs, a)

        # To reduce the overhead of atomicAdd, process multiple pairs for each
        # cuda block.
        pairs_per_block = 100
        shl_pair_offsets = bucket['shl_pair_offsets']
        offsets = []
        for p0, p1 in zip(shl_pair_offsets[:-1], shl_pair_offsets[1:]):
            offsets.append(cp.arange(p0, p1, pairs_per_block, dtype=np.int32))
        offsets.append(np.int32(shl_pair_offsets[-1]))
        shl_pair_offsets = cp.hstack(offsets, dtype=np.int32)
        nbatches_shl_pair = len(shl_pair_offsets) - 1

        rhoR = cp.zeros(mesh)
        rhoI = cp.zeros(mesh)
        tauR = tauI = rhoR
        if with_tau:
            tauR = cp.zeros(mesh)
            tauI = cp.zeros(mesh)
        err = kern(
            ctypes.cast(rhoR.data.ptr, ctypes.c_void_p),
            ctypes.cast(rhoI.data.ptr, ctypes.c_void_p),
            ctypes.cast(tauR.data.ptr, ctypes.c_void_p),
            ctypes.cast(tauI.data.ptr, ctypes.c_void_p),
            ctypes.cast(dm_sc.data.ptr, ctypes.c_void_p),
            ctypes.byref(ni.mg_envs),
            ctypes.cast(shl_pair_offsets.data.ptr, ctypes.c_void_p),
            ctypes.cast(bucket['bas_ij_idx'].data.ptr, ctypes.c_void_p),
            ctypes.cast(G_bases.data.ptr, ctypes.c_void_p),
            ctypes.cast(L_bases.data.ptr, ctypes.c_void_p),
            ctypes.cast(mesh_cum.data.ptr, ctypes.c_void_p),
            ctypes.cast(nimgs_cum.data.ptr, ctypes.c_void_p),
            (ctypes.c_int*3)(*mesh),
            ctypes.c_int(nbatches_shl_pair),
            ctypes.c_double(weight),
            ctypes.c_void_p(cp.cuda.get_current_stream().ptr))
        if err != 0:
            raise RuntimeError('contract_orth_aopair_dm kernel failed')
        _inv_take_fft_submesh(rhoG, (rhoR, rhoI), mesh)
        if with_tau:
            _inv_take_fft_submesh(tauG, (tauR, tauI), mesh)
    return rhoG, tauG

def _aft_eval_xc_matrix(ni, vxcG, out=None):
    cell = ni.sorted_cell
    bvkcell = ni.bvkcell

    a = bvkcell.lattice_vectors()
    b = cell.reciprocal_vectors()

    if isinstance(vxcG, cp.ndarray):
        vrhoG = vxcG.reshape(ni.mesh)
        vtauG = None
        kern = libmgrid.orth_aft_lda_mat
    else:
        vrhoG, vtauG = vxcG
        vrhoG = vrhoG.reshape(ni.mesh)
        vtauG = vtauG.reshape(ni.mesh)
        kern = libmgrid.orth_aft_mgga_mat

    nao = cell.nao
    nkpts = len(ni.bvkmesh_Ls)
    vxc_mat = ndarray((nkpts, nao, nao), dtype=np.float64, buffer=out)
    vxc_mat.fill(0.)

    for bucket in ni.aft_buckets:
        mesh = bucket['mesh']
        mesh_cum = cp.array(np.append(0, np.cumsum(mesh)), dtype=np.int32)
        nimgs = bucket['nimgs']
        nimgs_cum = cp.array(np.append(0, np.cumsum(nimgs*2+1)), dtype=np.int32)
        # In real space formula, VxcG in reciprocal space is first IFFT to real
        # space. Here, AFT integrals for -G are identical to the inverse FT.
        Gx, Gy, Gz = _get_Gv_bases(mesh, b)
        G_bases = -cp.hstack([Gx[0], Gy[1], Gz[2]])
        L_bases = _get_L_bases(nimgs, a)

        bas_ij_idx = bucket['bas_ij_idx']

        sub_vrhoG = _take_fft_submesh(vrhoG, mesh)
        sub_vtauG = sub_vrhoG
        if vtauG is not None:
            sub_vtauG = _take_fft_submesh(vtauG, mesh)
        err = kern(
            ctypes.cast(vxc_mat.data.ptr, ctypes.c_void_p),
            ctypes.cast(sub_vrhoG.data.ptr, ctypes.c_void_p),
            ctypes.cast(sub_vtauG.data.ptr, ctypes.c_void_p),
            ctypes.byref(ni.mg_envs),
            ctypes.cast(bas_ij_idx.data.ptr, ctypes.c_void_p),
            ctypes.cast(G_bases.data.ptr, ctypes.c_void_p),
            ctypes.cast(L_bases.data.ptr, ctypes.c_void_p),
            ctypes.cast(mesh_cum.data.ptr, ctypes.c_void_p),
            ctypes.cast(nimgs_cum.data.ptr, ctypes.c_void_p),
            (ctypes.c_int*3)(*mesh),
            ctypes.c_int(len(bas_ij_idx)),
            ctypes.c_void_p(cp.cuda.get_current_stream().ptr))
        if err != 0:
            raise RuntimeError('contract_orth_aopair_coulG kernel failed')

    weight = abs(np.linalg.det(b)) / (2*np.pi)**3 # = get_Gv_weights
    vxc_mat *= weight
    return vxc_mat

def _eval_density_v2(ni, dm_sc, kpts=None, with_tau=False):
    cell = ni.sorted_cell
    if ni.aft_buckets is not None:
        rhoG, tauG = _aft_eval_density(ni, dm_sc, kpts, with_tau)
    else:
        rhoG = cp.zeros(ni.mesh, dtype=np.complex128)
        tauG = None
        if with_tau:
            tauG = cp.zeros(ni.mesh, dtype=np.complex128)

    a = cell.lattice_vectors()
    vol = np.linalg.det(a)

    work = cp.empty_like(rhoG)
    if not with_tau:
        kern = libmgrid.evaluate_density_v2
    else:
        kern = libmgrid.evaluate_tau_v2
        work1 = cp.empty_like(rhoG)
    mg_envs = ni.mg_envs

    fft_buckets = ni.fft_buckets or []
    stream = cp.cuda.get_current_stream()
    for bucket in fft_buckets:
        mesh = bucket['mesh']
        ngrids = np.prod(mesh)
        weight = vol / ngrids

        dxyz_dabc = bucket['dxyz_dabc']
        libmgrid.update_dxyz_dabc(dxyz_dabc.ctypes, ctypes.c_void_p(stream.ptr))

        rhoR = ndarray(mesh, dtype=np.complex128, buffer=work)
        rhoR.fill(0)
        tauR = rhoR # placeholder
        if with_tau:
            tauR = ndarray(mesh, dtype=np.complex128, buffer=work1)
            tauR.fill(0)

        for (li, lj), bas_ij_idx, atom_grid_ranges, shl_pair_offsets, atom_mesh in zip(
                bucket['lij_patterns'], bucket['bas_ij_cache'],
                bucket['atom_grid_ranges'], bucket['atom_seg_offsets'],
                bucket['atom_mesh_max']):
            if len(bas_ij_idx) == 0: continue

            err = kern(
                ctypes.cast(rhoR.data.ptr, ctypes.c_void_p),
                ctypes.cast(tauR.data.ptr, ctypes.c_void_p),
                ctypes.cast(dm_sc.data.ptr, ctypes.c_void_p),
                ctypes.byref(mg_envs),
                dxyz_dabc.ctypes,
                ctypes.c_int(li), ctypes.c_int(lj),
                ctypes.cast(shl_pair_offsets.data.ptr, ctypes.c_void_p),
                ctypes.cast(bas_ij_idx.data.ptr, ctypes.c_void_p),
                ctypes.cast(atom_grid_ranges.data.ptr, ctypes.c_void_p),
                ctypes.c_int(len(shl_pair_offsets) - 1),
                (ctypes.c_int*3)(*atom_mesh),
                (ctypes.c_int*3)(*mesh),
                ctypes.c_double(weight),
                ctypes.c_double(bucket['negligible']),
                ctypes.c_void_p(stream.ptr))
            if err != 0:
                raise RuntimeError('evaluate_density kernel failed')

        _inv_take_fft_submesh(rhoG, fft_in_place(rhoR).reshape(mesh), mesh)
        if with_tau:
            _inv_take_fft_submesh(tauG, fft_in_place(tauR).reshape(mesh), mesh)

    return rhoG, tauG

# An alternative implementation, based on multigrid_v2
# This version is slower than _eval_density in most scenarios
def _eval_density_v1(ni, dm_sc, kpts=None, with_tau=False):
    cell = ni.sorted_cell
    if ni.aft_buckets is not None:
        rhoG, tauG = _aft_eval_density(ni, dm_sc, kpts, with_tau)
    else:
        rhoG = cp.zeros(ni.mesh, dtype=np.complex128)
        tauG = None
        if with_tau:
            tauG = cp.zeros(ni.mesh, dtype=np.complex128)

    a = cell.lattice_vectors()
    vol = np.linalg.det(a)

    nimgs = cell.nimgs
    Tx = np.arange(-nimgs[0], nimgs[0]+1, dtype=np.float64)
    Ty = np.arange(-nimgs[1], nimgs[1]+1, dtype=np.float64)
    Tz = np.arange(-nimgs[2], nimgs[2]+1, dtype=np.float64)
    supmol_img_coords = cp.asarray(lib.cartesian_prod([Tx, Ty, Tz]).dot(a))

    work = cp.empty_like(rhoG)
    if not with_tau:
        kern = libmgrid.evaluate_density
    else:
        kern = libmgrid.evaluate_tau
        work1 = cp.empty_like(rhoG)

    mg_envs = ni.mg_envs

    fft_buckets = ni.fft_buckets or []
    tile_info = _grid_range_to_tile_info_converter(fft_buckets, cell)

    stream = cp.cuda.get_current_stream()
    for bucket in fft_buckets:
        mesh = bucket['mesh']
        ngrids = np.prod(mesh)
        weight = vol / ngrids

        dxyz_dabc = bucket['dxyz_dabc']
        libmgrid.update_dxyz_dabc(dxyz_dabc.ctypes, ctypes.c_void_p(stream.ptr))

        rhoR = ndarray(mesh, dtype=np.complex128, buffer=work)
        rhoR.fill(0)
        tauR = rhoR # placeholder
        if with_tau:
            tauR = ndarray(mesh, dtype=np.complex128, buffer=work1)
            tauR.fill(0)

        for n, (li, lj) in enumerate(bucket['lij_patterns']):
            grid_tile_idx, dressed_bas_ij, shl_pair_offsets = tile_info(
                bucket['bas_ij_cache'][n], bucket['grid_ranges_cache'][n], mesh)

            if len(dressed_bas_ij) == 0: continue
            ntiles = len(grid_tile_idx)
            tiles_per_block = min(100, max(1, ntiles // 1000))
            err = kern(
                ctypes.cast(rhoR.data.ptr, ctypes.c_void_p),
                ctypes.cast(tauR.data.ptr, ctypes.c_void_p),
                ctypes.cast(dm_sc.data.ptr, ctypes.c_void_p),
                ctypes.byref(mg_envs),
                dxyz_dabc.ctypes,
                ctypes.cast(supmol_img_coords.data.ptr, ctypes.c_void_p),
                ctypes.c_int(li), ctypes.c_int(lj),
                ctypes.c_int(tiles_per_block),
                ctypes.cast(shl_pair_offsets.data.ptr, ctypes.c_void_p),
                ctypes.cast(dressed_bas_ij.data.ptr, ctypes.c_void_p),
                ctypes.cast(grid_tile_idx.data.ptr, ctypes.c_void_p),
                ctypes.c_int(ntiles),
                (ctypes.c_int*3)(*mesh),
                ctypes.c_double(weight),
                ctypes.c_double(bucket['negligible']),
                ctypes.c_void_p(stream.ptr))
            if err != 0:
                raise RuntimeError('evaluate_density kernel failed')

        _inv_take_fft_submesh(rhoG, fft_in_place(rhoR).reshape(mesh), mesh)
        if with_tau:
            _inv_take_fft_submesh(tauG, fft_in_place(tauR).reshape(mesh), mesh)

    return rhoG, tauG

_eval_density = _eval_density_v2

# This function is not used by the current implementation. It is provided
# to maintain compatibility with the multigrid_v2 implementation.
def _eval_rhoG(ni, dm_kpts, hermi=1, kpts=None, xctype='LDA'):
    assert xctype == 'LDA'
    assert not ni.allow_mesh_reduction
    dm_sc = _wannier_transform_dm(ni, dm_kpts, kpts, hermi=1)
    n_dm, nkpts, nao = dm_sc.shape[:3]
    rhoG = cp.array([_eval_density(ni, dm_sc[i])[0] for i in range(n_dm)])
    return rhoG

def _eval_xc_mat_v2(ni, vxcG, out=None, work=None):
    '''Note, contents of vxcG will be destroyed in this function
    '''
    cell = ni.sorted_cell
    if ni.aft_buckets is not None:
        vxc_mat = _aft_eval_xc_matrix(ni, vxcG, out)
    else:
        nkpts = len(ni.bvkmesh_Ls)
        nao = cell.nao
        vxc_mat = ndarray((nkpts, nao, nao), dtype=np.float64, buffer=out)
        vxc_mat.fill(0.)

    if isinstance(vxcG, cp.ndarray):
        vrhoG = vxcG.reshape(ni.mesh)
        vtauG = None
        work = ndarray((3,vrhoG.size), dtype=np.float64, buffer=work)
        kern = libmgrid.evaluate_lda_mat_v2
    else:
        vrhoG, vtauG = vxcG
        vrhoG = vrhoG.reshape(ni.mesh)
        vtauG = vtauG.reshape(ni.mesh)
        work = ndarray((4,vrhoG.size), dtype=np.float64, buffer=work)
        kern = libmgrid.evaluate_mgga_mat_v2

    mg_envs = ni.mg_envs

    fft_buckets = ni.fft_buckets or []
    stream = cp.cuda.get_current_stream()
    for bucket in fft_buckets:
        mesh = bucket['mesh']
        dxyz_dabc = bucket['dxyz_dabc']
        libmgrid.update_dxyz_dabc(dxyz_dabc.ctypes, ctypes.c_void_p(stream.ptr))

        sub_vrhoG = _take_fft_submesh(vrhoG, mesh, work[:2])
        sub_vrhoR = ndarray(mesh, dtype=np.float64, buffer=work[2])
        sub_vrhoR[:] = ifft_in_place(sub_vrhoG).real # Henry 20260902: If you got an illegal memory access error here, make sure your cupy version >= 14.2.0
        sub_vtauR = sub_vrhoR # placeholder

        if vtauG is not None:
            sub_vtauG = _take_fft_submesh(vtauG, mesh, work[:2])
            sub_vtauR = ndarray(mesh, dtype=np.float64, buffer=work[3])
            sub_vtauR[:] = ifft_in_place(sub_vtauG).real

        for (li, lj), bas_ij_idx, grid_frac_ranges in zip(
                bucket['lij_patterns'], bucket['bas_ij_cache'],
                bucket['grid_ranges_cache']):
            if len(bas_ij_idx) == 0: continue
            err = kern(
                ctypes.cast(vxc_mat.data.ptr, ctypes.c_void_p),
                ctypes.cast(sub_vrhoR.data.ptr, ctypes.c_void_p),
                ctypes.cast(sub_vtauR.data.ptr, ctypes.c_void_p),
                ctypes.byref(mg_envs),
                dxyz_dabc.ctypes,
                ctypes.c_int(li),
                ctypes.c_int(lj),
                ctypes.cast(bas_ij_idx.data.ptr, ctypes.c_void_p),
                ctypes.cast(grid_frac_ranges.data.ptr, ctypes.c_void_p),
                (ctypes.c_int*3)(*mesh),
                ctypes.c_int(len(bas_ij_idx)),
                ctypes.c_double(bucket['negligible']),
                ctypes.c_void_p(stream.ptr))
            if err != 0:
                raise RuntimeError('evaluate_xc_mat kernel failed')
    return vxc_mat

# An alternative implementation, based on multigrid_v2.
# This version is slower than _eval_xc_mat in most scenarios
def _eval_xc_mat_v1(ni, vxcG, out=None, work=None):
    '''Note, contents of vxcG will be destroyed in this function
    '''
    cell = ni.sorted_cell
    if ni.aft_buckets is not None:
        vxc_mat = _aft_eval_xc_matrix(ni, vxcG, out)
    else:
        nkpts = len(ni.bvkmesh_Ls)
        nao = cell.nao
        vxc_mat = ndarray((nkpts, nao, nao), dtype=np.float64, buffer=out)
        vxc_mat.fill(0.)

    a = cell.lattice_vectors()
    nimgs = cell.nimgs
    Tx = np.arange(-nimgs[0], nimgs[0]+1, dtype=np.float64)
    Ty = np.arange(-nimgs[1], nimgs[1]+1, dtype=np.float64)
    Tz = np.arange(-nimgs[2], nimgs[2]+1, dtype=np.float64)
    supmol_img_coords = cp.asarray(lib.cartesian_prod([Tx, Ty, Tz]).dot(a))

    if isinstance(vxcG, cp.ndarray):
        vrhoG = vxcG.reshape(ni.mesh)
        vtauG = None
        work = ndarray((3,vrhoG.size), dtype=np.float64, buffer=work)
        kern = libmgrid.evaluate_lda_mat
    else:
        vrhoG, vtauG = vxcG
        vrhoG = vrhoG.reshape(ni.mesh)
        vtauG = vtauG.reshape(ni.mesh)
        work = ndarray((4,vrhoG.size), dtype=np.float64, buffer=work)
        kern = libmgrid.evaluate_mgga_mat

    mg_envs = ni.mg_envs

    fft_buckets = ni.fft_buckets or []
    stream = cp.cuda.get_current_stream()
    for bucket in fft_buckets:
        assert bucket['grid_tile_cache'] is not None
        mesh = bucket['mesh']
        dxyz_dabc = bucket['dxyz_dabc']
        libmgrid.update_dxyz_dabc(dxyz_dabc.ctypes, ctypes.c_void_p(stream.ptr))

        sub_vrhoG = _take_fft_submesh(vrhoG, mesh, work[:2])
        sub_vrhoR = ndarray(mesh, dtype=np.float64, buffer=work[2])
        sub_vrhoR[:] = ifft_in_place(sub_vrhoG).real
        sub_vtauR = sub_vrhoR # placeholder

        if vtauG is not None:
            sub_vtauG = _take_fft_submesh(vtauG, mesh, work[:2])
            sub_vtauR = ndarray(mesh, dtype=np.float64, buffer=work[3])
            sub_vtauR[:] = ifft_in_place(sub_vtauG).real

        for ((li, lj), (grid_tile_idx, dressed_bas_ij, shl_pair_offsets)) \
                in zip(bucket['lij_patterns'], bucket['grid_tile_cache']):
            if len(dressed_bas_ij) == 0: continue
            ntiles = len(grid_tile_idx)
            tiles_per_block = min(100, max(1, ntiles // 10000))
            err = kern(
                ctypes.cast(vxc_mat.data.ptr, ctypes.c_void_p),
                ctypes.cast(sub_vrhoR.data.ptr, ctypes.c_void_p),
                ctypes.cast(sub_vtauR.data.ptr, ctypes.c_void_p),
                ctypes.byref(mg_envs),
                dxyz_dabc.ctypes,
                ctypes.cast(supmol_img_coords.data.ptr, ctypes.c_void_p),
                ctypes.c_int(li), ctypes.c_int(lj),
                ctypes.c_int(tiles_per_block),
                ctypes.cast(shl_pair_offsets.data.ptr, ctypes.c_void_p),
                ctypes.cast(dressed_bas_ij.data.ptr, ctypes.c_void_p),
                ctypes.cast(grid_tile_idx.data.ptr, ctypes.c_void_p),
                ctypes.c_int(len(grid_tile_idx)),
                (ctypes.c_int*3)(*mesh),
                ctypes.c_double(bucket['negligible']),
                ctypes.c_void_p(stream.ptr))
            if err != 0:
                raise RuntimeError('evaluate_xc_mat kernel failed')
    return vxc_mat

_eval_xc_mat = _eval_xc_mat_v2

def _eval_gradients(ni, dm_sc, vxcG, fft_buckets, work=None):
    '''
    Evaluate nuclear gradients and strain gradients together.

    Note, contents of vxcG will be destroyed in this function
    '''
    cell = ni.sorted_cell
    grad_sigma = cp.zeros([cell.natm+3, 3])

    if isinstance(vxcG, cp.ndarray):
        vrhoG = vxcG.reshape(ni.mesh)
        vtauG = None
        work = ndarray((3,vrhoG.size), dtype=np.float64, buffer=work)
        kern = libmgrid.evaluate_lda_grad
    else:
        vrhoG, vtauG = vxcG
        vrhoG = vrhoG.reshape(ni.mesh)
        vtauG = vtauG.reshape(ni.mesh)
        work = ndarray((4,vrhoG.size), dtype=np.float64, buffer=work)
        kern = libmgrid.evaluate_mgga_grad

    weight = 1.

    mg_envs = ni.mg_envs

    stream = cp.cuda.get_current_stream()
    for bucket in fft_buckets:
        mesh = bucket['mesh']
        dxyz_dabc = bucket['dxyz_dabc']
        libmgrid.update_dxyz_dabc(dxyz_dabc.ctypes, ctypes.c_void_p(stream.ptr))

        sub_vrhoG = _take_fft_submesh(vrhoG, mesh, work[:2])
        sub_vrhoR = ndarray(mesh, dtype=np.float64, buffer=work[2])
        sub_vrhoR[:] = ifft_in_place(sub_vrhoG).real
        sub_vtauR = sub_vrhoR # placeholder

        if vtauG is not None:
            sub_vtauG = _take_fft_submesh(vtauG, mesh, work[:2])
            sub_vtauR = ndarray(mesh, dtype=np.float64, buffer=work[3])
            sub_vtauR[:] = ifft_in_place(sub_vtauG).real

        for (li, lj), bas_ij_idx, grid_frac_ranges in zip(
                bucket['lij_patterns'], bucket['bas_ij_cache'],
                bucket['grid_ranges_cache']):
            if len(bas_ij_idx) == 0: continue
            err = kern(
                ctypes.cast(grad_sigma[:-3].data.ptr, ctypes.c_void_p),
                ctypes.cast(grad_sigma[-3:].data.ptr, ctypes.c_void_p),
                ctypes.cast(dm_sc.data.ptr, ctypes.c_void_p),
                ctypes.cast(sub_vrhoR.data.ptr, ctypes.c_void_p),
                ctypes.cast(sub_vtauR.data.ptr, ctypes.c_void_p),
                ctypes.byref(mg_envs),
                dxyz_dabc.ctypes,
                ctypes.c_int(li),
                ctypes.c_int(lj),
                ctypes.cast(bas_ij_idx.data.ptr, ctypes.c_void_p),
                ctypes.cast(grid_frac_ranges.data.ptr, ctypes.c_void_p),
                (ctypes.c_int*3)(*mesh),
                ctypes.c_int(len(bas_ij_idx)),
                ctypes.c_double(weight),
                ctypes.c_double(bucket['negligible']),
                ctypes.c_void_p(stream.ptr))
            if err != 0:
                raise RuntimeError('evaluate_xc_grad kernel failed')
    return grad_sigma

def _get_Gv_bases(mesh, b):
    Gx = cp.array(np.fft.fftfreq(mesh[0], 1./mesh[0]) * b[0,:,None])
    Gy = cp.array(np.fft.fftfreq(mesh[1], 1./mesh[1]) * b[1,:,None])
    Gz = cp.array(np.fft.fftfreq(mesh[2], 1./mesh[2]) * b[2,:,None])
    return (Gx, Gy, Gz)

def _get_L_bases(nimgs, a):
    Tx = np.arange(-nimgs[0], nimgs[0]+1) * a[0,0]
    Ty = np.arange(-nimgs[1], nimgs[1]+1) * a[1,1]
    Tz = np.arange(-nimgs[2], nimgs[2]+1) * a[2,2]
    L_bases = cp.array(np.hstack([Tx, Ty, Tz]))
    return L_bases

def _estimate_Ecut_and_grid_ranges(ni, bas_ij_idx, precision, xctype):
    '''Estimate the FFT energy cutoff and the spread of each orbital pair
    in real space'''
    cell = ni.sorted_cell
    Ecut_by_shell = _estimate_fft_Ecut_per_shell(cell, precision)
    Ecut_by_shell = cp.asarray(Ecut_by_shell, dtype=np.float32)

    npairs = len(bas_ij_idx)
    pair_ke = cp.empty(npairs, dtype=np.float32)
    grid_frac_ranges = cp.empty((3,npairs,2), dtype=np.float32)
    primary_atoms = cp.empty(npairs, dtype=np.int32)

    li_inc = lj_inc = 0
    if xctype == 'MGGA':
        li_inc = lj_inc = 1

    # Higher resolution is required for orbitals centered on the same atom.
    # The ke_cut estimated from cell.precision is sufficient for converging the
    # Coulomb integrals. However, XC potential is not as smooth near the core
    # region. Apply an additional penalty to improve the accuracy of XC integrals.
    undressed_threshold = cell.precision / 3

    err = libmgrid.gaussian_prod_grid_ranges(
        ctypes.cast(grid_frac_ranges.data.ptr, ctypes.c_void_p),
        ctypes.cast(pair_ke.data.ptr, ctypes.c_void_p),
        ctypes.cast(Ecut_by_shell.data.ptr, ctypes.c_void_p),
        ctypes.cast(primary_atoms.data.ptr, ctypes.c_void_p),
        ctypes.byref(ni.mg_envs),
        ctypes.cast(bas_ij_idx.data.ptr, ctypes.c_void_p),
        ctypes.c_int(npairs),
        ctypes.c_int(li_inc), ctypes.c_int(lj_inc),
        ctypes.c_float(math.log(precision/3)),
        ctypes.c_float(undressed_threshold),
        ctypes.c_void_p(cp.cuda.get_current_stream().ptr))
    if err != 0:
        raise RuntimeError('grid range kernel failed')
    return pair_ke, grid_frac_ranges, primary_atoms

def _estimate_fft_Ecut_per_shell(cell, precision):
    # To accurately describe the orbital in real space, the resolution for
    # real-space grid cannot be reduced, even a small normalized function is
    # associated with the orbital. The resolution is estimated in terms of the
    # energy cutoff for orbitals with standard normalization.
    ai = cell._env[cell._bas[:,PTR_EXP]]
    li = cell._bas[:,ANG_OF]
    ci = gto_norm(li, ai)

    # Ecut ~ ci * (Ecut/2/ai**2)**(li/2) * exp(-Ecut/(2*ai))
    #      = ci / ai**li * E2**(li/2) * exp(-E2/ai), where E2 = Ecut/2
    log_fac = np.log(ci) + 1.717 - (li+1.5)*np.log(ai) - np.log(precision)
    log_fac[log_fac <= 0] = 1e-9
    E2 = log_fac * ai
    E2 = (log_fac + .5 * li * np.log(E2)) * ai
    Ecut = E2 * 2
    return Ecut

def _partition_ke_for_aft(ni, pair_idx, pair_ke, init_ke, ke_max, xctype, log):
    cell = ni.sorted_cell
    bvkcell = ni.bvkcell
    a = cell.lattice_vectors()

    ang_by_shell = cp.array(bvkcell._bas[:,ANG_OF])
    nimgs = np.asarray(bvkcell.nimgs, dtype=np.int32)

    ke_upper = float(pair_ke.max().get())
    ke_upper = min(ke_upper, float(ke_max))
    mesh = mesh_max = np.minimum(ke_to_mesh(a, ke_upper), ni.mesh)
    ke_lower = ke_upper * 0.6

    buckets = []
    while ke_upper > 0:
        if ke_lower < init_ke:
            ke_lower = 0 # To include all remaining diffuse orbital pairs
        # Compare in pair_ke's dtype (float32): pairs clamped at a
        # float32-rounded Ecut_max would otherwise fall out of every bucket.
        lo = pair_ke.dtype.type(ke_lower)
        hi = pair_ke.dtype.type(ke_upper)
        filtered_pairs = pair_idx[(lo < pair_ke) & (pair_ke <= hi)]
        if len(filtered_pairs) > 0:
            ish, jsh = divmod(filtered_pairs, NBAS_MAX)
            lij = ang_by_shell[ish] * 6 + ang_by_shell[jsh]
            idx = cp.argsort(lij)
            filtered_pairs = filtered_pairs[idx]
            lij = lij[idx]
            shl_pair_offsets = _segment_offsets(lij).get()

            # TODO: nimgs can be reduced for large Ecut
            # filtered_pairs -> rcut_for_each_pair -> max_rcut -> nimgs

            buckets.append({
                'ke_cutoff': ke_upper,
                'mesh': np.asarray(mesh, dtype=np.int32),
                'nimgs': nimgs,
                'bas_ij_idx': filtered_pairs,
                'shl_pair_offsets': shl_pair_offsets,
            })
            log.debug('Add aft bucket: ke=%g mesh=%s, shl_pairs=%d', ke_upper,
                      mesh, len(filtered_pairs))

        ke_lower, ke_upper = ke_lower*0.6, ke_lower
        mesh = ke_to_mesh(a, ke_upper)
        mesh = np.minimum(mesh, mesh_max)
    return buckets

def _partition_ke_for_fft(ni, pair_idx, init_ke, ke_max, precision, xctype, log):
    cell = ni.sorted_cell
    bvkcell = ni.bvkcell
    supmol_natm = bvkcell.natm * ni.mg_envs.nimgs

    a = cell.lattice_vectors()
    mesh_final = ni.mesh

    # angular momemtum for each shell in cell
    ang_by_shell = cp.array(cell._bas[:,ANG_OF])

    supmol_bas_ij_idx = _bvk_pairs_to_supmol_pairs(
        ni, pair_idx, precision, xctype)

    pair_ke, grid_frac_ranges, primary_atoms = _estimate_Ecut_and_grid_ranges(
        ni, supmol_bas_ij_idx, precision, xctype)

    atom_grid_ranges_kern = libmgrid.atom_grid_ranges

    ke_upper = float(pair_ke.max().get())
    mesh = ke_to_mesh(a, ke_upper)
    log.debug1('Largest Ecut=%f mesh=%s', ke_upper, mesh)
    mesh = np.minimum(mesh, mesh_final)

    # Some orbital pairs may require high Ecut, sometimes higher than ke_max.
    ke_lower = min(ke_upper, ke_max) * 0.7

    buckets = []
    while ke_upper > 0:
        if ke_lower < init_ke:
            ke_lower = 0 # To include all remaining diffuse orbital pairs
        idx = cp.where((ke_lower < pair_ke) & (pair_ke <= ke_upper))[0]
        if len(idx) > 0:
            filtered_pairs = supmol_bas_ij_idx[idx]
            filtered_grid_ranges = grid_frac_ranges[:,idx]
            filtered_p_atoms = primary_atoms[idx]

            ish, jsh = divmod(filtered_pairs, NBAS_MAX)
            lij = ang_by_shell[ish] * 6 + ang_by_shell[jsh % cell.nbas]
            # For each li-lj subgroup, sort for locality based on primary_atoms
            idx = cp.argsort(lij * supmol_natm + filtered_p_atoms)
            lij = lij[idx]
            split_points = (cp.where(lij[1:] != lij[:-1])[0] + 1).get()

            #TODO: to avoid too many bas_ij in each sub-bucket, Add more
            # split_points and divide idx into more segments.

            # Group bas_ij_idx and grid_frac_ranges by (li, lj) patterns
            idx_by_pattern = cp.split(idx, split_points)
            lilj_patterns = np.append(lij[0].get(), lij[split_points].get())
            lilj_patterns = [divmod(x, 6) for x in lilj_patterns.tolist()]

            bas_ij_cache = []
            grid_ranges_cache = []
            atom_seg_offsets = []
            atom_grid_ranges_cache = []
            atom_mesh_max = []
            for idx in idx_by_pattern:
                assert len(idx) > 0
                bas_ij_idx = filtered_pairs[idx]
                bas_ij_cache.append(bas_ij_idx)
                grid_ranges = filtered_grid_ranges[:,idx]
                grid_ranges_cache.append(grid_ranges)

                p_atoms = cp.empty(len(idx) + 2, dtype=np.int32)
                p_atoms[0] = -1 # boundary sentinels
                p_atoms[-1] = 2**30
                cp.take(filtered_p_atoms, idx, out=p_atoms[1:-1])
                shl_pair_offsets = cp.asarray(cp.where(p_atoms[1:] != p_atoms[:-1])[0], dtype=np.int32)
                atom_seg_offsets.append(shl_pair_offsets)

                nseg = len(shl_pair_offsets) - 1
                atom_grid_ranges = cp.empty((3,nseg,2), dtype=np.float32)
                err = atom_grid_ranges_kern(
                    ctypes.cast(atom_grid_ranges.data.ptr, ctypes.c_void_p),
                    ctypes.cast(grid_ranges.data.ptr, ctypes.c_void_p),
                    ctypes.cast(shl_pair_offsets.data.ptr, ctypes.c_void_p),
                    ctypes.c_int(len(bas_ij_idx)),
                    ctypes.c_int(nseg),
                    ctypes.c_void_p(cp.cuda.get_current_stream().ptr))
                if err != 0:
                    raise RuntimeError('atom_grid_ranges kernel failed')
                atom_grid_ranges_cache.append(atom_grid_ranges)

                atom_range = cp.ceil(atom_grid_ranges * cp.array(mesh[:,None,None]))
                atom_mesh = atom_range[:,:,1] - atom_range[:,:,0]
                # Cover the float32 tau bounds as well as the float64 density bounds.
                atom_range_f = cp.ceil(atom_grid_ranges * cp.asarray(mesh[:,None,None], dtype=np.float32))
                atom_mesh = cp.maximum(atom_mesh, atom_range_f[:,:,1] - atom_range_f[:,:,0])
                atom_mesh = atom_mesh.max(axis=1).get().astype(np.int32)
                log.debug2('atom_mesh %s', atom_mesh)
                atom_mesh_max.append(atom_mesh)

            # * bas_ij_cache[key] are shell-pairs (one shell in the unit cell,
            #   the other in supmol)
            # * grid_ranges_cache[key] = grid_frac_ranges[3,N,2]
            #   For each shell pair in bas_ij_idx, stores the fractional-coordinate
            #   bounds of the real-space grids that are not negligible.
            # * grid_tile_cache[key] = (grid_tile_idx, supmol_pair_idx, shl_pair_offsets)
            #   - grid_tile_idx:
            #     Unique grid tile indices that contributes to the density.
            #   - dressed_pair_idx:
            #     Shell-pair indices contributing to the tiles in grid_tile_idx.
            #   - shl_pair_offsets:
            #     Partition the shell pairs in supmol_pair_idx by grid tile.
            ao_val_threshold = precision * 1e-6
            buckets.append({
                'ke_cutoff': ke_upper,
                'mesh': np.asarray(mesh, dtype=np.int32),
                'dxyz_dabc': a / mesh[:,None],
                'lij_patterns': lilj_patterns,
                'bas_ij_cache': bas_ij_cache,
                'grid_ranges_cache': grid_ranges_cache,
                'grid_tile_cache': None,
                'negligible': ao_val_threshold,
                'atom_seg_offsets': atom_seg_offsets,
                'atom_grid_ranges': atom_grid_ranges_cache,
                'atom_mesh_max': atom_mesh_max,
            })
            log.debug('Add fft bucket: ke=%g mesh=%s, shl_pairs=%d',
                      ke_upper, mesh, len(filtered_pairs))

        # Preferred to add buckets from high Ecut to low Ecut. When lattice is
        # changed in a geometry optimization workflow, it's preferrable to fix
        # mesh in each bucket. These sub-meshs are more stable in the high->low
        # scan order.
        ke_lower, ke_upper = ke_lower*0.7, ke_lower
        mesh = ke_to_mesh(a, ke_upper)
        mesh = np.minimum(mesh, mesh_final)
    return buckets

def _non_trivial_bvk_pairs(ni, precision):
    '''Search non-negligible pairs for <cell0|bvk-cell> overlaps'''
    cell = ni.sorted_cell
    bvkcell = ni.bvkcell
    if isinstance(cell, SortedCell):
        a = bvkcell.lattice_vectors()
        Ls = cp.asarray(lib.cartesian_prod([np.array([0., -1., 1.])]*3).dot(a))
    else:
        Ls = cp.zeros((1, 3))
    nimgs = len(Ls)

    nbas = cell.nbas
    bvk_nbas = bvkcell.nbas
    ovlp_mask = cp.zeros((nbas, bvk_nbas), dtype=bool)
    err = libmgrid.bvk_ovlp_mask_estimation(
        ctypes.cast(ovlp_mask.data.ptr, ctypes.c_void_p),
        ctypes.byref(ni.mg_envs),
        ctypes.cast(Ls.data.ptr, ctypes.c_void_p),
        ctypes.c_int(nimgs),
        ctypes.c_float(math.log(precision)),
        ctypes.c_void_p(cp.cuda.get_current_stream().ptr))
    if err != 0:
        raise RuntimeError('bvk_ovlp_mask_estimation kernel failed')

    ish, jsh = cp.where(ovlp_mask)
    bas_ij = ish * NBAS_MAX + jsh
    return bas_ij

def _bvk_pairs_to_supmol_pairs(ni, bas_ij_idx, precision, xctype):
    # The bas_ij_idx stores the effective shells in bvkcell. Each of these
    # shells involve multiple primitive shells in supmol. Unpack the bvk-shells
    # and provide the primitive pair indices in supmol.
    nimgs = ni.mg_envs.nimgs
    npairs = len(bas_ij_idx)
    supmol_bas_ij_idx = cp.empty(npairs * nimgs, dtype=np.int64)
    is_mgga = 1 if xctype == 'MGGA' else 0
    counts = cp.empty(1, dtype=np.int32)
    err = libmgrid.supmol_non_trivial_pairs(
        ctypes.cast(supmol_bas_ij_idx.data.ptr, ctypes.c_void_p),
        ctypes.cast(bas_ij_idx.data.ptr, ctypes.c_void_p),
        ctypes.byref(ni.mg_envs),
        ctypes.c_int(npairs),
        ctypes.c_float(math.log(precision)),
        ctypes.c_int(is_mgga),
        ctypes.cast(counts.data.ptr, ctypes.c_void_p),
        ctypes.c_void_p(cp.cuda.get_current_stream().ptr))
    if err != 0:
        raise RuntimeError('bvk_ovlp_mask_estimation kernel failed')
    supmol_bas_ij_idx = supmol_bas_ij_idx[:int(counts[0].get())]
    return supmol_bas_ij_idx

def _aft_Ecut_estimation(ni, bas_ij_idx, ke_max, precision, xctype='LDA'):
    bvkcell = ni.bvkcell
    if isinstance(bvkcell, SortedCell):
        a = bvkcell.lattice_vectors()
        Ls = cp.asarray(lib.cartesian_prod([np.array([0., -1., 1.])]*3).dot(a))
    else:
        Ls = cp.zeros((1, 3))
    nimgs = len(Ls)
    npairs = len(bas_ij_idx)
    is_mgga = 1 if xctype == 'MGGA' else 0

    Ecut = cp.empty(npairs, dtype=np.float32)
    err = libmgrid.estimate_aft_Ecut(
        ctypes.cast(Ecut.data.ptr, ctypes.c_void_p),
        ctypes.cast(bas_ij_idx.data.ptr, ctypes.c_void_p),
        ctypes.byref(ni.mg_envs),
        ctypes.cast(Ls.data.ptr, ctypes.c_void_p),
        ctypes.c_int(nimgs),
        ctypes.c_int(npairs),
        ctypes.c_float(math.log(precision)),
        # Set the upper limit of Ecut. This ensures all high-Ecut orbital pairs
        # are handled by the last bucket in fft_buckets
        ctypes.c_float(ke_max),
        ctypes.c_int(is_mgga),
        ctypes.c_void_p(cp.cuda.get_current_stream().ptr))
    if err != 0:
        raise RuntimeError('Ecut kernel failed')
    return Ecut

def _grid_range_to_tile_info_converter(fft_buckets, cell):
    buf_size = 0
    for bucket in fft_buckets:
        tiles_per_cell = cp.asarray((bucket['mesh']+3) / 4, dtype=np.float32)
        for (bas_ij, grid_range) in zip(
                bucket['bas_ij_cache'], bucket['grid_ranges_cache']):
            raw_tiles = grid_range[:,:,1] - grid_range[:,:,0]
            raw_tiles *= tiles_per_cell[:,None]
            raw_tiles = cp.ceil(raw_tiles)
            raw_tiles += 2 # penalty for rounding on the boundary
            n = (raw_tiles[0] * raw_tiles[1] * raw_tiles[2]).sum().get()
            buf_size = max(buf_size, int(n))

    # temporary space to store grid_tile_idx
    work = cp.empty(buf_size+1, dtype=np.int32)
    # temporary space to store dressed_bas_ij
    work1 = cp.empty(buf_size, dtype=np.int64)

    nimgs = cell.nimgs
    nbas = cell.nbas

    def tile_info(bas_ij_idx, grid_range, mesh):
        npairs = len(bas_ij_idx)
        assert npairs > 0
        tile_counts = work[-1:]
        err = libmgrid.grid_range_to_tiles(
            ctypes.cast(work.data.ptr, ctypes.c_void_p),
            ctypes.cast(work1.data.ptr, ctypes.c_void_p),
            ctypes.cast(bas_ij_idx.data.ptr, ctypes.c_void_p),
            ctypes.cast(grid_range.data.ptr, ctypes.c_void_p),
            (ctypes.c_int*3)(*nimgs),
            (ctypes.c_int*3)(*mesh),
            ctypes.c_int(npairs),
            ctypes.c_int(nbas),
            ctypes.cast(tile_counts.data.ptr, ctypes.c_void_p),
            ctypes.c_void_p(cp.cuda.get_current_stream().ptr))
        if err != 0:
            raise RuntimeError('grid_range_to_tiles failed')
        n = int(tile_counts[0].get())
        assert n < 2**31, 'int32 indexing in shl_pair_offsets'

        sorted_idx = cp.argsort(work[:n])
        grid_tile_idx = work[sorted_idx]
        shl_pair_offsets = _segment_offsets(grid_tile_idx)

        # TODO: Partition large segments in shell_pair_offsets for better load
        # balance.

        # Store only the unique grid tile ids.
        grid_tile_idx = grid_tile_idx[shl_pair_offsets[:-1]]

        dressed_bas_ij = work1[sorted_idx]
        return grid_tile_idx, dressed_bas_ij, shl_pair_offsets

    return tile_info

def fft_in_place(x):
    return fft.fftn(x, axes=(-3, -2, -1), overwrite_x=True)

def ifft_in_place(x):
    return fft.ifftn(x, axes=(-3, -2, -1), overwrite_x=True)

def _take_fft_submesh(a, mesh, out=None):
    assert a.dtype == np.complex128
    assert a.ndim >= 3
    out_shape = mesh = tuple(mesh)
    inp_shape = a.shape
    counts = 1
    if a.ndim == 4:
        counts, inp_shape = inp_shape[0], inp_shape[1:]
        out_shape = (counts,) + mesh
    out = ndarray(out_shape, dtype=np.complex128, buffer=out)
    err = libmgrid.fft_take(
        ctypes.cast(out.data.ptr, ctypes.c_void_p),
        ctypes.cast(a.data.ptr, ctypes.c_void_p),
        (ctypes.c_int*3)(*mesh),
        (ctypes.c_int*3)(*inp_shape),
        ctypes.c_int(counts),
        ctypes.c_void_p(cp.cuda.get_current_stream().ptr))
    if err != 0:
        raise RuntimeError('fft_take kernel failed')
    return out

def _inv_take_fft_submesh(out, a, mesh):
    if isinstance(a, cp.ndarray):
        assert a.dtype == np.complex128
    else:
        aR, aI = a
        a = cp.empty(aR.shape, dtype=np.complex128)
        a.real = aR
        a.imag = aI
    assert out.dtype == np.complex128
    assert out.ndim == a.ndim
    mesh = tuple(mesh)
    assert a.shape[-3:] == mesh
    out_shape = out.shape
    counts = 1
    if out.ndim == 4:
        counts, out_shape = out_shape[0], out_shape[1:]
    assert all(x <= y for x, y in zip(mesh, out_shape)), \
            'folding frequency down unsupported'
    err = libmgrid.fft_takebak(
        ctypes.cast(out.data.ptr, ctypes.c_void_p),
        ctypes.cast(a.data.ptr, ctypes.c_void_p),
        (ctypes.c_int*3)(*out_shape),
        (ctypes.c_int*3)(*mesh),
        ctypes.c_int(counts),
        ctypes.c_void_p(cp.cuda.get_current_stream().ptr))
    if err != 0:
        raise RuntimeError('fft_takebak kernel failed')
    return out

def _segment_offsets(label, dtype=np.int32):
    split_points = cp.nonzero(label[:-1] != label[1:])[0] + 1
    offsets = cp.empty(len(split_points)+2, dtype=dtype)
    offsets[0] = 0
    offsets[1:-1] = split_points
    offsets[-1] = len(label)
    return offsets

def _conj_dot(a, b):
    '''a.conj().dot(b).real'''
    return vec_dot(a.view(np.float64), b.view(np.float64))

def _apply_Gv_1j(rhoG, Gx, Gy, Gz, out=None):
    '''einsum('g,g->g', rhoG, Gv[:,n]*1j), n is 0, 1 or 2'''
    fn_name = 'apply_Gv_1j'
    if fn_name not in _kernel_registery:
        kernel_code = ('''\
extern "C" __global__
void ''' + fn_name + r'''(double2* __restrict__ out, double2 *rhoG,
    double *Gx, double *Gy, double *Gz, long long nx, long long ny, long long nz) {
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    size_t nyz = ny * nz;
    size_t ng = nx * nyz;
    for (size_t g = idx; g < ng; g += stride) {
        int ix = g / nyz;
        int iyz = g - nyz * ix;
        int iy = iyz / nz;
        int iz = iyz - nz * iy;
        double2 rho = rhoG[g];
        double Gv = Gx[ix] + Gy[iy] + Gz[iz];
        out[g] = {-Gv * rho.y, Gv * rho.x};
    }
}''')
        _kernel_registery[fn_name] = cp.RawKernel(kernel_code, fn_name)

    kernel = _kernel_registery[fn_name]
    out = ndarray(rhoG.shape, buffer=out, dtype=np.complex128)
    workers = gpu_specs['multiProcessorCount']
    kernel((workers*2,), (1024,), (out, rhoG, Gx, Gy, Gz, len(Gx), len(Gy), len(Gz)))
    return out

def _contract_Gv_1j(out, xc, Gx, Gy, Gz):
    '''out += einsum('g,g->g', xc[n], Gv[:,n]*-1j), n is 0, 1 or 2'''
    fn_name = 'contract_Gv_1j'
    if fn_name not in _kernel_registery:
        kernel_code = ('''\
extern "C" __global__
void ''' + fn_name + r'''(double2* __restrict__ out, double2 *vxcG,
    double *Gx, double *Gy, double *Gz, long long nx, long long ny, long long nz) {
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    size_t nyz = ny * nz;
    size_t ng = nx * nyz;
    for (size_t g = idx; g < ng; g += stride) {
        int ix = g / nyz;
        int iyz = g - nyz * ix;
        int iy = iyz / nz;
        int iz = iyz - nz * iy;
        // (-i Gv) * v
        double Gv = Gx[ix] + Gy[iy] + Gz[iz];
        double2 res = out[g];
        double2 v = vxcG[g];
        out[g] = {res.x + Gv * v.y, res.y - Gv * v.x};
    }
}''')
        _kernel_registery[fn_name] = cp.RawKernel(kernel_code, fn_name)

    kernel = _kernel_registery[fn_name]
    workers = gpu_specs['multiProcessorCount']
    kernel((workers*2,), (1024,), (out, xc, Gx, Gy, Gz, len(Gx), len(Gy), len(Gz)))
    return out

def _get_coulomb_in_place(cell, rhoG, Gv_bases, omega=0):
    '''
    Computes
        Ecoul = rhoG.conj().dot(rhoG * coulG)
        rhoG *= coulG
    where
        coulG = 4pi/G^2 for full-range Coulomb potential or
        coulG = 4pi/G^2*exp(-G^2/(4*omega^2)) for long-range potential
    Passing a 2D cell uses its truncated kernel, including the finite G=0
    term. 3D cells retain the optimized implementation.
    '''
    if cell.dimension == 2:
        assert cell.low_dim_ft_type != 'inf_vacuum'
        mesh = tuple(x.shape[1] for x in Gv_bases)
        coulG = get_coulG(cell, mesh=mesh, omega=omega).reshape(rhoG.shape)
        ecoul = cp.vdot(rhoG, rhoG * coulG).real
        rhoG *= coulG
        return ecoul, rhoG
    fn_name = 'get_coulG'
    if fn_name not in _kernel_registery:
        kernel_code = ('''\
extern "C" __global__
void ''' + fn_name + r'''(double *energy, double2* __restrict__ rhoG,
    double *Gx, double *Gy, double *Gz, double omega,
    long long nx, long long ny, long long nz) {
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;
    int stride = gridDim.x * blockDim.x;
    size_t nyz = ny * nz;
    size_t ng = nx * nyz;
    double omega2_inv = .25 / (omega * omega);
    double Ecoul = 0;
    for (size_t g = idx; g < ng; g += stride) {
        int ix = g / nyz;
        int iyz = g - nyz * ix;
        int iy = iyz / nz;
        int iz = iyz - nz * iy;
        double GG = 0;
        for (int n = 0; n < 3; ++n) {
            double Gv = Gx[n*nx+ix] + Gy[n*ny+iy] + Gz[n*nz+iz];
            GG += Gv * Gv;
        }
        double2 coul = {0., 0.};
        if (GG != 0) {
            double coulG = 12.566370614359172 / GG;
            if (omega != 0) coulG *= exp(-omega2_inv * GG);
            double2 rho = rhoG[g];
            coul.x = coulG * rho.x;
            coul.y = coulG * rho.y;
            Ecoul += coul.x * rho.x + coul.y * rho.y;
        }
        rhoG[g] = coul;
    }
    // __activemask() has HIP's 64-bit mask type; width 32 keeps logical warps.
    for (int offset = 16; offset > 0; offset >>= 1) {
        Ecoul += __shfl_down_sync(__activemask(), Ecoul, offset, 32);
    }
    __shared__ double swap[32];
    int lane = tid % 32;
    int warp = tid / 32;
    if (lane == 0) swap[warp] = Ecoul;
    __syncthreads();
    int num_warps = blockDim.x / 32;
    if (warp == 0) {
        Ecoul = (lane < num_warps) ? swap[lane] : 0.;
        for (int offset = 16; offset > 0; offset >>= 1) {
            Ecoul += __shfl_down_sync(__activemask(), Ecoul, offset, 32);
        }
    }
    if (tid == 0) atomicAdd(energy, Ecoul);
}''')
        _kernel_registery[fn_name] = cp.RawKernel(kernel_code, fn_name)

    kernel = _kernel_registery[fn_name]
    nx, ny, nz = [x.shape[1] for x in Gv_bases]
    ng = nx * ny * nz
    assert rhoG.size == ng
    coul_energy = cp.zeros(1)
    workers = gpu_specs['multiProcessorCount']
    kernel((workers*2,), (1024,),
           (coul_energy, rhoG, Gv_bases[0], Gv_bases[1], Gv_bases[2],
            cp.float64(omega), nx, ny, nz))
    return coul_energy[0], rhoG

def _coulomb_strain_derivatives(cell, mesh, rhoG, Gv_bases):
    assert cell.dimension == 3
    fn_name = 'coulomb_strain_derivatives'
    if fn_name not in _kernel_registery:
        kernel_code = r'''
#include <cupy/complex.cuh>
extern "C" __global__
void ''' + fn_name + '''(
double *out, double *Gx, double *Gy, double *Gz,
complex<double> *rhoG,
int nx, int ny, int nz)
{
    int tid = threadIdx.x;
    int idx = blockDim.x * blockIdx.x + tid;
    int stride = gridDim.x * blockDim.x;
    size_t nyz = ny * nz;
    size_t ng = nx * nyz;
    double sigma[9] = {};
    for (size_t i_grid = idx; i_grid < ng; i_grid += stride) {
        int ix = i_grid / nyz;
        int iyz = i_grid - nyz * ix;
        int iy = iyz / nz;
        int iz = iyz - nz * iy;
        double Gv[3];
        double G2 = 0;
        for (int n = 0; n < 3; n++) {
            Gv[n] = Gx[nx*n+ix] + Gy[ny*n+iy] + Gz[nz*n+iz];
            G2 += Gv[n] * Gv[n];
        }
        double prod = 0.;
        if (G2 != 0) prod = 12.566370614359172 * 2 / (G2 * G2);
        complex<double> r = rhoG[i_grid];
        prod *= r.real() * r.real() + r.imag() * r.imag();
        for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            sigma[i*3+j] += prod * Gv[i] * Gv[j];
        } }
    }
    __shared__ double swap[32];
    int lane = tid % 32;
    int warp = tid / 32;
    int num_warps = blockDim.x / 32;
    for (int n = 0; n < 9; n++) {
        for (int offset = 16; offset > 0; offset >>= 1) {
            sigma[n] += __shfl_down_sync(__activemask(), sigma[n], offset, 32);
        }
        if (lane == 0) swap[warp] = sigma[n];
        __syncthreads();
        if (warp == 0) {
            sigma[n] = (lane < num_warps) ? swap[lane] : 0.;
            for (int offset = num_warps/2; offset > 0; offset >>= 1) {
                sigma[n] += __shfl_down_sync(__activemask(), sigma[n], offset, 32);
            }
        }
        __syncthreads();
        if (tid == 0) atomicAdd(out+n, sigma[n]);
        __syncthreads(); // Finish reading swap before the next component writes it.
    }
}'''
        _kernel_registery[fn_name] = cp.RawKernel(kernel_code, fn_name)
    kernel = _kernel_registery[fn_name]

    nx, ny, nz = [x.shape[1] for x in Gv_bases]
    assert rhoG.size == nx * ny * nz

    out = cp.zeros((3, 3))

    workers = gpu_specs['multiProcessorCount']
    kernel((workers*4,), (512,),
           [out, Gv_bases[0], Gv_bases[1], Gv_bases[2], rhoG,
            cp.int32(mesh[0]), cp.int32(mesh[1]), cp.int32(mesh[2])])

    out /= cell.vol
    return out

def _pploc_derivatives(cell, rhoG, Gv_bases):
    assert cell.dimension == 3
    nx, ny, nz = [x.shape[1] for x in Gv_bases]
    assert rhoG.size == nx * ny * nz

    coords = cp.asarray(cell.atom_coords())
    SIx = cp.exp(-1j * coords.dot(Gv_bases[0]))
    SIy = cp.exp(-1j * coords.dot(Gv_bases[1]))
    SIz = cp.exp(-1j * coords.dot(Gv_bases[2]))

    charges = cell.atom_charges()
    charges_gpu = cp.array(charges, dtype=np.float64)

    fn_name = 'pploc_derivatives'
    if fn_name not in _kernel_registery:
        kernel_code = r'''
#include <cupy/complex.cuh>
extern "C" __global__
void ''' + fn_name + '''(
double *grad, double *strain, double *Gx, double *Gy, double *Gz,
complex<double> *SIx, complex<double> *SIy, complex<double> *SIz,
complex<double> *rhoG,
int nx, int ny, int nz, int atom_batch_size,
int *atom_ids, double *charges, double rloc, int nexp,
double cexp0, double cexp1, double cexp2, double cexp3)
{
    int tid = threadIdx.x;
    int idx = blockDim.x * blockIdx.x + tid;
    int stride = gridDim.x * blockDim.x;
    size_t nyz = ny * nz;
    size_t ng = nx * nyz;
    int lane = tid % 32;
    int warp = tid / 32;
    constexpr int block = 8;
    double sigma[9] = {};
    for (int ia0 = 0; ia0 < atom_batch_size; ia0 += block) {
        double de[block*3] = {};
        for (size_t i_grid = idx; i_grid < ng; i_grid += stride) {
            int ix = i_grid / nyz;
            int iyz = i_grid - nyz * ix;
            int iy = iyz / nz;
            int iz = iyz - nz * iy;
            double Gv[3];
            double G2 = 0;
            for (int n = 0; n < 3; n++) {
                Gv[n] = Gx[nx*n+ix] + Gy[ny*n+iy] + Gz[nz*n+iz];
                G2 += Gv[n] * Gv[n];
            }
            double rloc2 = rloc * rloc;
            double rloc3 = rloc2 * rloc;
            double G2_red = G2 * rloc2;
            double expx = exp(-0.5 * G2_red);
            double coef1 = 0.;
            double coulG = 0;
            if (G2 != 0) {
                coulG = 12.566370614359172 / G2;
                coef1 = coulG * (2 / G2 + rloc2);
            }
            double cfacs = 0;
            double dcfacs = 0;
            if (nexp >= 1) cfacs += cexp0;
            if (nexp >= 2) {
                cfacs += cexp1 * (3 - G2_red);
                dcfacs -= cexp1;
            }
            if (nexp >= 3) {
                cfacs += cexp2 * (15 + G2_red * (G2_red - 10));
                dcfacs += cexp2 * (-10 + 2*G2_red);
            }
            if (nexp >= 4) {
                cfacs += cexp3 * (105 + G2_red * (G2_red * (21 - G2_red) - 105));
                dcfacs += cexp3 * (-105 + 42*G2_red - 3*G2_red*G2_red);
            }
            double coef2 = 15.749609945722419 * rloc2 * rloc3 * (cfacs - 2 * dcfacs);
            complex<double> density = rhoG[i_grid];
            double vlocG0 = 2 * 3.141592653589793 * rloc2;
            vlocG0 *= density.imag();
            double cfacs1 = 15.749609945722419 * rloc3 * cfacs;
            for (int ia = 0; ia < block; ++ia) {
                if (ia0 + ia >= atom_batch_size) break;
                int i_atom = atom_ids[ia0+ia];
                double charge = charges[i_atom];
                complex<double> SI_x = SIx[i_atom * nx + ix];
                complex<double> SI_y = SIy[i_atom * ny + iy];
                complex<double> SI_z = SIz[i_atom * nz + iz];
                complex<double> SI = SI_x * SI_y * SI_z * expx;
                double prod = density.real() * SI.real() + density.imag() * SI.imag();
                prod *= -charge * coef1 + coef2;
                for (int i = 0; i < 3; i++) {
                for (int j = 0; j < 3; j++) {
                    sigma[i*3+j] += prod * Gv[i] * Gv[j];
                } }
                // -1j*Gv.T*rhoG.conj().dot(-Z*coulG*SI)
                prod = density.real() * SI.imag() - density.imag() * SI.real();
                if (G2 == 0) {
                    prod = prod * cfacs1 - charge * vlocG0;
                } else {
                    prod *= cfacs1 - charge * coulG;
                }
                de[ia*3+0] += prod * Gv[0];
                de[ia*3+1] += prod * Gv[1];
                de[ia*3+2] += prod * Gv[2];
            }
        }
        for (int ia = 0; ia < block; ++ia) {
            if (ia0 + ia >= atom_batch_size) break;
            for (int offset = 16; offset > 0; offset >>= 1) {
                de[ia*3+0] += __shfl_down_sync(__activemask(), de[ia*3+0], offset, 32);
                de[ia*3+1] += __shfl_down_sync(__activemask(), de[ia*3+1], offset, 32);
                de[ia*3+2] += __shfl_down_sync(__activemask(), de[ia*3+2], offset, 32);
            }
            if (lane == 0) {
                int i_atom = atom_ids[ia0+ia];
                for (int n = 0; n < 3; n++) atomicAdd(grad+i_atom*3+n, de[ia*3+n]);
            }
        }
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        for (int n = 0; n < 9; n++) {
            sigma[n] += __shfl_down_sync(__activemask(), sigma[n], offset, 32);
        }
    }
    if (lane == 0) {
        for (int n = 0; n < 9; n++) atomicAdd(strain+n, sigma[n]);
    }
}'''
        _kernel_registery[fn_name] = cp.RawKernel(kernel_code, fn_name)
    kernel = _kernel_registery[fn_name]
    workers = gpu_specs['multiProcessorCount']

    grad_sigma = cp.zeros([cell.natm+3, 3])

    elements = np.array([cell.atom_symbol(ia) for ia in range(cell.natm)])
    uniq_elements, inv_idx, counts = np.unique(
        elements, return_inverse=True, return_counts=True)
    idx = np.argsort(inv_idx)
    idx_gpu = cp.array(idx, dtype=np.int32)
    splits = np.append(0, counts).cumsum()

    for ii, (i0, i1) in enumerate(zip(splits[:-1], splits[1:])):
        symb = uniq_elements[ii]
        if symb not in cell._pseudo:
            continue

        pp = cell._pseudo[symb]
        rloc, nexp, cexp = pp[1:3+1]
        cexp = [cp.float64(x) for x in cexp] + [cp.float64(0.)] * 4

        kernel((workers*4,), (256,), [
            grad_sigma, grad_sigma[-3:], Gv_bases[0], Gv_bases[1], Gv_bases[2],
            SIx, SIy, SIz, rhoG, cp.int32(nx), cp.int32(ny), cp.int32(nz),
            cp.int32(i1-i0), idx_gpu[i0:i1], charges_gpu, cp.float64(rloc),
            cp.int32(nexp)] + cexp[:4])

    grad_sigma /= cell.vol
    return grad_sigma

def _ne_derivatives(cell, rhoG, Gv_bases, omega=0):
    '''Contributions of nuclus-electron interactions with full-range or
    long-range Coulomb potential'''
    assert cell.dimension == 3
    fn_name = 'ne_derivatives'
    if fn_name not in _kernel_registery:
        kernel_code = r'''
#include <cupy/complex.cuh>
extern "C" __global__
void ''' + fn_name + '''(
double *grad, double *strain, double *Gx, double *Gy, double *Gz,
complex<double> *SIx, complex<double> *SIy, complex<double> *SIz,
complex<double> *rhoG, double *charges, double omega,
int nx, int ny, int nz, int natm)
{
    int tid = threadIdx.x;
    int lane = tid % 32;
    int warp = tid / 32;
    int num_warps = blockDim.x / 32;
    int idx = 32 * blockIdx.x + lane;
    int stride = gridDim.x * 32;
    size_t nyz = ny * nz;
    size_t ng = nx * nyz;
    double sigma[9] = {};
    double omega2_inv = .25 / (omega * omega);
    for (int i_atom = warp; i_atom < natm; i_atom += num_warps) {
        double charge = charges[i_atom];
        double de[3] = {};
        for (size_t i_grid = idx; i_grid < ng; i_grid += stride) {
            int ix = i_grid / nyz;
            int iyz = i_grid - nyz * ix;
            int iy = iyz / nz;
            int iz = iyz - nz * iy;
            double Gv[3];
            double G2 = 0;
            for (int n = 0; n < 3; n++) {
                Gv[n] = Gx[nx*n+ix] + Gy[ny*n+iy] + Gz[nz*n+iz];
                G2 += Gv[n] * Gv[n];
            }
            double coulG = 0;
            if (G2 != 0) coulG = 12.566370614359172 / G2 * -charge;
            if (omega != 0) coulG *= exp(-omega2_inv * G2);
            complex<double> SI_x = SIx[i_atom * nx + ix];
            complex<double> SI_y = SIy[i_atom * ny + iy];
            complex<double> SI_z = SIz[i_atom * nz + iz];
            complex<double> SI = SI_x * SI_y * SI_z;
            complex<double> density = rhoG[i_grid];
            double prodR = density.real() * SI.real() + density.imag() * SI.imag();
            prodR *= coulG;
            double fac = 0;
            if (G2 != 0) fac = 2 / G2;
            if (omega != 0) fac += 2 * omega2_inv;
            prodR *= fac;
            for (int i = 0; i < 3; i++) {
            for (int j = 0; j < 3; j++) {
                sigma[i*3+j] += prodR * Gv[i] * Gv[j];
            } }
            // -1j*Gv.T*rhoG.conj().dot(coulG*SI)
            double prodI = density.real() * SI.imag() - density.imag() * SI.real();
            prodI *= coulG;
            de[0] += prodI * Gv[0];
            de[1] += prodI * Gv[1];
            de[2] += prodI * Gv[2];
        }
        for (int offset = 16; offset > 0; offset >>= 1) {
            for (int n = 0; n < 3; n++) {
                de[n] += __shfl_down_sync(__activemask(), de[n], offset, 32);
            }
        }
        if (lane == 0) {
            for (int n = 0; n < 3; n++) atomicAdd(grad+i_atom*3+n, de[n]);
        }
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        for (int n = 0; n < 9; n++) {
            sigma[n] += __shfl_down_sync(__activemask(), sigma[n], offset, 32);
        }
    }
    if (lane == 0) {
        for (int n = 0; n < 9; n++) atomicAdd(strain+n, sigma[n]);
    }
}'''
        _kernel_registery[fn_name] = cp.RawKernel(kernel_code, fn_name)
    kernel = _kernel_registery[fn_name]

    nx, ny, nz = [x.shape[1] for x in Gv_bases]
    assert rhoG.size == nx * ny * nz

    coords = cp.asarray(cell.atom_coords())
    SIx = cp.exp(-1j * coords.dot(Gv_bases[0]))
    SIy = cp.exp(-1j * coords.dot(Gv_bases[1]))
    SIz = cp.exp(-1j * coords.dot(Gv_bases[2]))

    charges = cp.asarray(cell.atom_charges(), dtype=np.float64)
    natm = len(charges)

    grad_sigma = cp.zeros([cell.natm+3, 3])

    workers = gpu_specs['multiProcessorCount']
    kernel((workers*4,), (256,),
           [grad_sigma, grad_sigma[-3:], Gv_bases[0], Gv_bases[1], Gv_bases[2],
            SIx, SIy, SIz, rhoG, charges, cp.float64(omega),
            cp.int32(nx), cp.int32(ny), cp.int32(nz), cp.int32(natm)])

    grad_sigma /= cell.vol
    return grad_sigma

def _xc_var_length(xctype):
    if xctype == 'LDA' or xctype == 'HF':
        nvar = 1
    elif xctype == 'GGA':
        nvar = 4
    elif xctype == 'MGGA':
        nvar = 5
    else:
        raise RuntimeError(f'{xctype} not supported')
    return nvar

def _density_to_real_space(rhoG, tauG, Gv_bases, xctype, out=None):
    '''
    Perform
        stack(ifft(rhoG), cp.einsum('g,gx->xg', rhoG, 1j*Gv), ifft(tauG)).real
    with reduced memory footprint.

    Note, this function will use tauG as workspace and the contents of tauG will
    be destroyed
    '''
    assert rhoG.ndim == 3
    mesh = rhoG.shape

    nvar = _xc_var_length(xctype)
    out = ndarray((nvar, *mesh), dtype=np.float64, buffer=out)
    if xctype == 'MGGA':
        assert tauG is not None
        tauR = ifft_in_place(tauG.reshape(mesh))
        out[4] = tauR.real
        work = tauG
    else:
        work = ndarray(mesh, dtype=np.complex128, buffer=tauG)

    if xctype == 'GGA' or xctype == 'MGGA':
        Gx, Gy, Gz = Gv_bases
        for n in range(3):
            work = _apply_Gv_1j(rhoG, Gx[n], Gy[n], Gz[n], work)
            out[n+1] = ifft_in_place(work).real

    work[:] = rhoG
    out[0] = ifft_in_place(work).real
    return out.reshape(nvar, -1)

def get_xc_gradient_translational_invariance_error(rhoG_spin_list, tauG_spin_list, vxc_spin_list, Gv_bases, weight):
    '''Compute max_d |sum_A dE_xc/dR_{A,d}| in G-space using O(ni.mesh) memory.'''
    Gx, Gy, Gz = Gv_bases
    assert len(rhoG_spin_list) == len(tauG_spin_list) == len(vxc_spin_list)
    n_spin = len(rhoG_spin_list)
    assert n_spin in (1,2)
    ngrids = rhoG_spin_list[0].size

    total_gradient_error = cp.zeros(3, dtype=np.float64)
    for s in range(n_spin):
        rhoG = rhoG_spin_list[s]
        tauG = tauG_spin_list[s]
        vxc = vxc_spin_list[s]
        if isinstance(vxc, tuple):
            vrhoG, vtauG = vxc
        else:
            vrhoG, vtauG = vxc, None

        real_minus_i_rhoG_vrhoG = (vrhoG.conj() * rhoG).imag
        total_gradient_error += Gx @ real_minus_i_rhoG_vrhoG.sum(axis=(1, 2)) + Gy @ real_minus_i_rhoG_vrhoG.sum(axis=(0, 2)) + Gz @ real_minus_i_rhoG_vrhoG.sum(axis=(0, 1))

        if tauG is not None and vtauG is not None:
            real_minus_i_tauG_vtauG = (vtauG.conj() * tauG).imag
            total_gradient_error += Gx @ real_minus_i_tauG_vtauG.sum(axis=(1, 2)) + Gy @ real_minus_i_tauG_vtauG.sum(axis=(0, 2)) + Gz @ real_minus_i_tauG_vtauG.sum(axis=(0, 1))

    total_gradient_error = cp.max(cp.abs(total_gradient_error)).get()
    # The factor of 1/ngrids coming from unnormalized FFT factor
    # The factor of 1/weight coming from the fact that both rhoG and vrhoG are scaled by weight already
    total_gradient_error *= 1.0 / (ngrids * weight)
    return float(total_gradient_error)

def eval_xc_on_shifted_subgrids(ni, xc_code, xctype, spin, rhoG_spin_list, tauG_spin_list,
                                Gv_bases, weight, oversample_factor, with_stress=False):
    '''
    Evaluate XC energy, potential (in G-space), and optional stress on
    oversample_factor^3 phase-shifted copies of ni.mesh. Mathematically identical to
    an oversampled uniform XC grid, using only O(ni.mesh) memory.
    '''
    n_dm = len(rhoG_spin_list)
    assert spin in (0,1)
    assert n_dm == spin + 1
    mesh = rhoG_spin_list[0].shape
    ngrids = int(np.prod(mesh))
    nvar = _xc_var_length(xctype)
    oversampled_weight = weight / (oversample_factor ** 3)

    gx = cp.fft.fftfreq(mesh[0], 1. / mesh[0])
    gy = cp.fft.fftfreq(mesh[1], 1. / mesh[1])
    gz = cp.fft.fftfreq(mesh[2], 1. / mesh[2])

    density = cp.empty((n_dm, nvar, ngrids), dtype=np.float64)
    rho_sf = cp.empty(ngrids, dtype=np.float64)
    shifted_rho = cp.empty(mesh, dtype=np.complex128)
    shifted_tau = cp.empty(mesh, dtype=np.complex128) if xctype == 'MGGA' else None
    workspace_vxc = cp.empty(mesh, dtype=np.complex128)
    phase = cp.empty(mesh, dtype=np.complex128)
    vrhoG_accumulated = [cp.zeros(mesh, dtype=np.complex128) for _ in range(n_dm)]
    vtauG_accumulated = [cp.zeros(mesh, dtype=np.complex128) for _ in range(n_dm)] if xctype == 'MGGA' else None

    xc_energy_sum = 0.0
    sigma = cp.zeros((3, 3), dtype=np.float64) if with_stress else None

    for i_x in range(oversample_factor):
        phase_x = cp.exp((2j * np.pi * i_x / (oversample_factor * mesh[0])) * gx)
        for i_y in range(oversample_factor):
            phase_y = cp.exp((2j * np.pi * i_y / (oversample_factor * mesh[1])) * gy)
            phase_xy = phase_x[:, None] * phase_y[None, :]
            for i_z in range(oversample_factor):
                phase_z = cp.exp((2j * np.pi * i_z / (oversample_factor * mesh[2])) * gz)
                cp.multiply(phase_xy[:, :, None], phase_z[None, None, :], out=phase)

                for s in range(n_dm):
                    cp.multiply(rhoG_spin_list[s], phase, out=shifted_rho)
                    if xctype == 'MGGA':
                        cp.multiply(tauG_spin_list[s], phase, out=shifted_tau)
                    _density_to_real_space(shifted_rho, shifted_tau, Gv_bases, xctype, out=density[s])

                density *= 1.0 / weight
                rho_sf[:] = density[0,0].real
                if n_dm == 2:
                    rho_sf[:] += density[1,0].real

                exc, vxc = ni.eval_xc_eff(
                    xc_code, density if n_dm == 2 else density[0],
                    deriv=1, xctype=xctype, spin=spin, inplace=not with_stress
                )[:2]
                xc_energy_sub = float(vec_dot(rho_sf, exc.ravel()).get()) * oversampled_weight
                xc_energy_sum += xc_energy_sub
                vxc *= oversampled_weight

                if with_stress:
                    sigma += xc_energy_sub * cp.eye(3)

                    if xctype == 'GGA' or xctype == 'MGGA':
                        # The response of grids wrt the lattice vectors introduces an
                        # extra term r_t in the Vxc integral:
                        #     integrate[(\nabla_s rho) Vxc[r] r_t] .
                        # When applying _vxc_to_reciprocal_space to Vxc, the Fourier
                        # transform also needs to be performed on r_t, leading to an
                        # additional term in the integral:
                        #     sigma_st ~ \sum_i (nabla_s rho) Vxc[r]_i \nabla_i r_t
                        #                 = (nabla_s rho) Vxc[r]_t
                        vxc = vxc.reshape(n_dm, nvar, ngrids)
                        for s in range(n_dm):
                            sigma -= cp.einsum('xg,yg->xy', density[s,1:4], vxc[s,1:4])

                vxc = vxc.reshape(n_dm, nvar, *mesh)
                cp.conj(phase, out=phase)
                for s in range(n_dm):
                    workspace_vxc.fill(0)
                    vxc_sub = _vxc_to_reciprocal_space(vxc[s], workspace_vxc, Gv_bases, work=shifted_tau)
                    if xctype == 'MGGA':
                        vrhoG_accumulated[s] += vxc_sub[0] * phase
                        vtauG_accumulated[s] += vxc_sub[1] * phase
                    else:
                        vrhoG_accumulated[s] += vxc_sub * phase

    if xctype == 'MGGA':
        vxc_out = [(vrhoG_accumulated[s], vtauG_accumulated[s]) for s in range(n_dm)]
    else:
        vxc_out = vrhoG_accumulated
    return xc_energy_sum, vxc_out, sigma

def eval_xc_on_adaptive_grid(ni, xc_code, xctype, spin, rhoG_spin_list, tauG_spin_list,
                             Gv_bases, weight, with_stress=False, log=None):
    '''
    Adaptively choose the phase-shifted sub-grid oversample factor using the exact
    G-space translational-invariance residual, keeping O(ni.mesh) GPU memory.
    '''
    if not ni.adaptive_xc_oversample:
        return eval_xc_on_shifted_subgrids(
            ni, xc_code, xctype, spin, rhoG_spin_list, tauG_spin_list,
            Gv_bases, weight, 1, with_stress=with_stress
        )

    translational_invariance_threshold = ni.cell.precision

    max_oversample_factor = max(1, int(ni.max_xc_oversample_factor))
    start_oversample_factor = min(max(1, int(getattr(ni, '_adaptive_xc_oversample_factor', 1))), max_oversample_factor)

    success = False
    for oversample_factor in range(start_oversample_factor, max_oversample_factor + 1):
        xc_energy_sum, vxc_spin_list, sigma = eval_xc_on_shifted_subgrids(
            ni, xc_code, xctype, spin, rhoG_spin_list, tauG_spin_list,
            Gv_bases, weight, oversample_factor, with_stress=with_stress
        )
        translational_invariance_error = get_xc_gradient_translational_invariance_error(
            rhoG_spin_list, tauG_spin_list, vxc_spin_list, Gv_bases, weight
        )
        if log is not None:
            log.debug('Adaptive XC subgrid: factor=%d, translational_invariance_error=%.3e (tol=%.3e)',
                      oversample_factor, translational_invariance_error, translational_invariance_threshold)
        ni._adaptive_xc_oversample_factor = oversample_factor
        if translational_invariance_error <= translational_invariance_threshold:
            success = True
            break

    if not success:
        raise RuntimeError(
            f'Adaptive XC oversampling reached max_xc_oversample_factor={max_oversample_factor} '
            f'with translational_invariance_error={translational_invariance_error:.3e} > '
            f'threshold={translational_invariance_threshold:.3e}'
        )
    return xc_energy_sum, vxc_spin_list, sigma

def _vxc_to_reciprocal_space(vxc, out, Gv_bases=None, work=None):
    '''
    Perform
        out += fft(vxc[0]) + cp.einsum('xg,gx->g', fft(vxc[0]), -1j*Gv)
    with reduced memory footprint
    '''
    assert vxc.ndim == 4
    mesh = vxc.shape[1:]

    work = ndarray(mesh, dtype=np.complex128, buffer=work)

    work.real = vxc[0]
    work.imag.fill(0.)
    fft_in_place(work)
    out += work

    if len(vxc) >= 4: # GGA or MGGA
        Gx, Gy, Gz = Gv_bases
        for n in range(3):
            work.real = vxc[n+1]
            work.imag.fill(0.)
            _contract_Gv_1j(out, fft_in_place(work), Gx[n], Gy[n], Gz[n])

    if len(vxc) == 5: # MGGA
        work.real = vxc[4]
        work.imag.fill(0.)
        vxcG_tau = fft_in_place(work)
        return out, vxcG_tau
    else:
        return out

def _wannier_transform_dm(ni, dm_kpts, kpts, hermi=1, xctype='LDA', out=None):
    sampling, _ = _normalize_kpts(ni.cell, kpts)
    kpts = sampling.kpts
    # A single non-Gamma point can produce a complex image-space density.
    # The current real-valued multigrid kernels do not support.
    assert len(kpts) > 1 or is_zero(kpts), \
        'Single non-Gamma k-point sampling is not supported by multigrid'

    ni._ensure_initialized(kpts, xctype)

    cell = ni.sorted_cell
    dm_kpts = cp.asarray(dm_kpts, order='C')
    dms = _format_dms(dm_kpts, kpts)
    n_dm, nkpts, nao = dms.shape[:3]

    phase = _wrap_phase(ni, kpts)
    if phase is not None:
        dms = phase.conj()[:,:,None] * dms * phase[:,None,:]

    if hermi != 1:
        # the integral kernel only processes tril part of orbital-pairs.
        # Due to the symmetry in integrals, the triu contributions can be folded
        # into the tril part.
        dms = cp.array(dms, copy=True).reshape(n_dm*nkpts,nao,nao)
        dms = transpose_sum(dms).reshape(n_dm, nkpts, nao, nao)

    bvk_ncells = len(ni.bvkmesh_Ls)
    if bvk_ncells == 1:
        dm_sc = dms
    else:
        kmesh, with_gamma_point = _get_kmesh(ni.cell, kpts, ni.bvkmesh)
        assert kmesh is not None, "A complete MP mesh in cell.make_kpts ordering is required"
        expLk = fft_matrix(kmesh, with_gamma_point)
        dm_sc = contract('nkpq,Lk->nLqp', dms, expLk)
        # faster than absmax(dm_sc.imag), avoids slow strided reduction
        if sampling.time_reversal:
            assert abs(dm_sc.imag).max() < cell.precision*5e2
    dm_sc = cp.asarray(dm_sc.real, order='C')

    dm_sc = cell.apply_C_mat_CT(dm_sc.reshape(-1,nao,nao), out=out)

    # Include the normalization when transforming to super-cell gamma-point dm
    dm_sc *= 1. / nkpts
    if hermi == 1:
        dm_sc *= 2

    nao = dm_sc.shape[-1]
    dm_sc = dm_sc.reshape(n_dm, -1, nao, nao)
    return dm_sc

def _inverse_wannier_transform_fock(ni, veff, kpts):
    veff = ni.sorted_cell.apply_CT_mat_C(veff)

    bvk_ncells = len(ni.bvkmesh_Ls)
    if bvk_ncells != 1:
        if (isinstance(kpts, KPointSampling) and
            kpts.kmesh is not None and kpts.scaled_center is None):
            assert kpts.with_gamma_point is not None
            kmesh, with_gamma_point = kpts.kmesh, kpts.with_gamma_point
        else:
            kpts = _as_kpts_array(kpts)
            kmesh, with_gamma_point = _get_kmesh(ni.cell, kpts, ni.bvkmesh)
        if kmesh is not None:
            expLk = fft_matrix(kmesh, with_gamma_point)
        else:
            # veff might be evaluated at arbitrary band points
            expLk = cp.exp(1j * cp.asarray(ni.bvkmesh_Ls).dot(cp.asarray(kpts).T))
        nkpts = len(kpts)
        expLkz = expLk.view(np.float64).reshape(bvk_ncells, nkpts, 2)
        veff = contract('Lpq,Lkz->kpqz', veff, expLkz)
        veff = veff.view(np.complex128)[:,:,:,0]
        phase = _wrap_phase(ni, kpts)
        if phase is not None:
            veff *= phase[:,:,None]
            veff *= phase.conj()[:,None,:]

    veff = transpose_sum(veff)
    return veff

def get_rho(ni, dm_kpts, kpts=None):
    '''Density in real space

    Args:
        ni:
            MultiGridNumInt instance
        dm:
            density matrix at a single k-point or density matrices for k-sampling

    Kwargs:
        kpts: (N, 3) ndarray
            k points. If not specified, gamma point is assumed
    '''
    assert dm_kpts.ndim < 4
    cell = ni.cell
    mesh = ni.mesh

    dm_sc = _wannier_transform_dm(ni, dm_kpts, kpts, hermi=1)
    n_dm, nkpts, nao = dm_sc.shape[:3]
    assert n_dm == 1
    dm_sc = dm_sc[0]

    rhoG = _eval_density(ni, dm_sc)[0]
    rhoR = ifft_in_place(rhoG.reshape(mesh)).real.ravel()
    weight = cell.vol / np.prod(mesh)
    rhoR *= 1./weight
    return rhoR

def get_nuc(ni, kpts=None):
    """Get the periodic nuc-el AO matrix, with G=0 removed.

    kpts follows the PySCF kpts convention; see
    gpu4pyscf.pbc.lib.kpts_helper._normalize_kpts.
    """
    cell = ni.cell
    kpts, is_single_kpt = _normalize_kpts(ni.cell, kpts)

    ni._ensure_initialized(kpts, 'LDA')

    mesh = ni.mesh
    if cell.dimension == 2:
        vneG = multigrid_v1.eval_nucG(cell, mesh).reshape(mesh)
    else:
        ZSI = _get_ZSI(cell, mesh)
        Gv_bases = _get_Gv_bases(mesh, cell.reciprocal_vectors())
        vneG = _get_coulomb_in_place(cell, ZSI, Gv_bases)[1]

    vne = _eval_xc_mat(ni, vneG)
    vne = _inverse_wannier_transform_fock(ni, vne, kpts)
    if is_single_kpt:
        vne = vne[0]
    return vne

def get_pp(ni, kpts=None):
    """Get the periodic pseudopotential nuc-el AO matrix, with G=0 removed.

    kpts follows the PySCF kpts convention; see
    gpu4pyscf.pbc.lib.kpts_helper._normalize_kpts.
    """
    cell = ni.cell
    log = logger.new_logger(cell)
    t0 = log.init_timer()

    kpts, is_single_kpt = _normalize_kpts(ni.cell, kpts)
    is_gamma_point = kpts.is_gamma_only()

    ni._ensure_initialized(kpts, 'LDA')

    mesh = ni.mesh
    # Compute the vpplocG as
    # -einsum('ij,ij->j', pseudo.get_vlocG(cell, Gv), cell.get_SI(Gv))
    vpplocG = multigrid_v1.eval_vpplocG(cell, mesh)
    vpp = _eval_xc_mat(ni, vpplocG)
    vpp = _inverse_wannier_transform_fock(ni, vpp, kpts)
    t1 = log.timer_debug1("vpploc", *t0)

    vppnl = get_pp_nl(cell, kpts)
    if is_gamma_point:
        vpp += vppnl.real
    else:
        vpp += vppnl

    if is_single_kpt:
        vpp = vpp[0]
    log.timer_debug1("vppnl", *t1)
    log.timer("get_pp", *t0)
    return vpp

def get_j_kpts(ni, dm_kpts, hermi=1, kpts=None, kpts_band=None):
    '''Get the Coulomb (J) AO matrix at sampled k-points.

    Args:
        dm_kpts : (*, nkpts, nao, nao) ndarray or a list of (nkpts,nao,nao) ndarray
            Density matrix at each k-point.  If a list of k-point DMs, eg,
            UHF alpha and beta DM, the alpha and beta DMs are contracted
            separately.
        kpts : (nkpts, 3) ndarray

    Kwargs:
        kpts_band : ``(3,)`` ndarray or ``(*,3)`` ndarray
            A list of arbitrary "band" k-points at which to evalute the matrix.

    Returns:
        vj : (*, nkpts, nao, nao) ndarray
        or list of vj if the input dm_kpts is a list of DMs
    '''
    assert dm_kpts.ndim < 4
    return nr_rks(ni, ni.cell, None, 'HF', dm_kpts, hermi=hermi,
                  kpts=kpts, kpts_band=kpts_band, with_j=True)[2]

def nr_rks(ni, cell, grids, xc_code, dm_kpts, relativity=0, hermi=1,
           kpts=None, kpts_band=None, with_j=False, verbose=None):
    '''Compute the XC energy and RKS XC matrix at sampled k-points.
    multigrid version of function pbc.dft.numint.nr_rks.

    Args:
        dm_kpts : (nkpts, nao, nao) ndarray or a list of (nkpts,nao,nao) ndarray
            Density matrix at each k-point.
        kpts : None, (3,) or (nkpts, 3) ndarray, or KPoints
            Follows the PySCF kpts convention; see
            gpu4pyscf.pbc.lib.kpts_helper._normalize_kpts.
            Without kpts_band, the output matrix retains the shape of dm_kpts.

    Kwargs:
        kpts_band : ``(3,)`` ndarray or ``(*,3)`` ndarray
            A list of arbitrary "band" k-points at which to evalute the matrix.
        with_j : bool
            Whether to add the Coulomb matrix into the XC matrix.

    Returns:
        exc : XC energy
        nelec : number of electrons obtained from the numerical integration
        veff : (nkpts, nao, nao) ndarray
            or list of veff if the input dm_kpts is a list of DMs
    '''
    log = logger.new_logger(cell, verbose)
    t0 = log.init_timer()

    input_kpts = kpts
    input_band = kpts_band
    kpts, _ = _normalize_kpts(cell, kpts)

    xctype = ni._xc_type(xc_code)
    nvar = _xc_var_length(xctype)

    dm_sc = _wannier_transform_dm(ni, dm_kpts, kpts, hermi, xctype)
    assert len(dm_sc) == 1
    dm_sc = dm_sc[0]

    cell = ni.cell
    mesh = ni.mesh
    ngrids = np.prod(mesh)
    vol = cell.vol
    weight = vol / ngrids
    Gv_bases = _get_Gv_bases(mesh, cell.reciprocal_vectors())

    rhoG, tauG = _eval_density(ni, dm_sc, with_tau=xctype=='MGGA')
    n_electrons = float(rhoG[0,0,0].real.get())

    if xctype == 'HF':
        assert with_j
        ecoul, coulomb_on_g_mesh = _get_coulomb_in_place(cell, rhoG, Gv_bases)
        ecoul = (.5 / vol) * float(ecoul.get())
        xc_for_fock = coulomb_on_g_mesh
        log.debug('Multigrid Coulomb energy %s', ecoul)
        rhoG = coulomb_on_g_mesh = None
        xc_energy_sum = None

    else:
        # dm_sc is represented in primitive bases (by sorted_cell). Its size can be
        # much larger than the input dm_kpts. Release its memory if remaining memory
        # is insufficient.
        if (nvar+4)*ngrids*10 > get_avail_mem():
            dm_sc = None

        xc_energy_sum, vxc_spin_list, _ = eval_xc_on_adaptive_grid(
            ni, xc_code, xctype, 0, [rhoG], [tauG],
            Gv_bases, weight, with_stress=False, log=log)
        xc_for_fock = vxc_spin_list[0]
        tauG = None
        log.debug("Multigrid exc %s  nelec %s", xc_energy_sum, n_electrons)
        t0 = log.timer_debug1("eval_xc_eff", *t0)

        if with_j:
            ecoul, coulomb_on_g_mesh = _get_coulomb_in_place(cell, rhoG, Gv_bases)
            ecoul = (.5 / vol) * float(ecoul.get())
            log.debug('Multigrid Coulomb energy %s', ecoul)
            if isinstance(xc_for_fock, tuple): # rho and tau
                xc_for_fock[0][:] += coulomb_on_g_mesh
            else:
                xc_for_fock += coulomb_on_g_mesh
            coulomb_on_g_mesh = None
        else:
            ecoul = None
        rhoG = None

    if kpts_band is None:
        veff = _eval_xc_mat(ni, xc_for_fock, out=dm_sc)
        veff = _inverse_wannier_transform_fock(ni, veff, kpts)
    else:
        kpts_band = np.asarray(kpts_band).reshape(-1, 3)
        bvkmesh = kpts_to_bvkmesh(cell, kpts_band, bound_by_supmol=True)
        ni = ni.copy().reset().build(bvkmesh=bvkmesh, xctype=xctype)
        # ni.build may alter the mesh. vxc was created with mesh different to
        # this new mesh.
        ni.mesh = mesh
        veff = _eval_xc_mat(ni, xc_for_fock)
        veff = _inverse_wannier_transform_fock(ni, veff, kpts_band)

    veff = _format_jks(veff, dm_kpts, input_band, input_kpts)
    veff = tag_array(veff, ecoul=ecoul, exc=xc_energy_sum, exx=0, enlc=0)
    t0 = log.timer_debug1("xc matrix", *t0)
    return n_electrons, xc_energy_sum, veff

def nr_uks(ni, cell, grids, xc_code, dm_kpts, relativity=0, hermi=1,
           kpts=None, kpts_band=None, with_j=False, verbose=None):
    '''Compute the XC energy and UKS XC matrix at sampled k-points.
    multigrid version of function pbc.dft.numint.nr_rks.

    Args:
        dm_kpts : (nkpts, nao, nao) ndarray or a list of (nkpts,nao,nao) ndarray
            Density matrix at each k-point.
        kpts : None, (3,) or (nkpts, 3) ndarray, or KPoints
            Follows the PySCF kpts convention; see
            gpu4pyscf.pbc.lib.kpts_helper._normalize_kpts.
            Without kpts_band, the output matrix retains the shape of dm_kpts.

    Kwargs:
        kpts_band : ``(3,)`` ndarray or ``(*,3)`` ndarray
            A list of arbitrary "band" k-points at which to evalute the matrix.
        with_j : bool
            Whether to add the Coulomb matrix into the XC matrix.

    Returns:
        exc : XC energy
        nelec : number of electrons obtained from the numerical integration
        veff : (nkpts, nao, nao) ndarray
            or list of veff if the input dm_kpts is a list of DMs
    '''
    log = logger.new_logger(cell, verbose)
    t0 = log.init_timer()

    input_kpts = kpts
    input_band = kpts_band
    kpts, _ = _normalize_kpts(cell, kpts)

    xctype = ni._xc_type(xc_code)
    nvar = _xc_var_length(xctype)
    if xctype == 'HF':
        if with_j:
            vj = ni.get_j(dm_kpts[0]+dm_kpts[1], hermi, input_kpts, kpts_band)
            veff = cp.stack([vj, vj])
            return tag_array(veff, ecoul=vj.ecoul, exc=0, exx=0, enlc=0)
        else:
            veff = cp.zeros_like(dm_kpts)
            return tag_array(veff, ecoul=0, exc=0, exx=0, enlc=0)

    dm_sc = _wannier_transform_dm(ni, dm_kpts, kpts, hermi, xctype)
    assert len(dm_sc) == 2

    cell = ni.cell
    mesh = ni.mesh
    ngrids = np.prod(mesh)
    vol = cell.vol
    weight = vol / ngrids

    Gv_bases = _get_Gv_bases(mesh, cell.reciprocal_vectors())

    rhoG , tauG  = _eval_density(ni, dm_sc[0], with_tau=xctype=='MGGA')
    rhoGb, tauGb = _eval_density(ni, dm_sc[1], with_tau=xctype=='MGGA')
    n_electrons_a = rhoG[0,0,0].real.get()
    n_electrons_b = rhoGb[0,0,0].real.get()
    n_electrons = np.array([n_electrons_a, n_electrons_b])

    # dm_sc is represented in primitive bases (by sorted_cell). Its size can be
    # much larger than the input dm_kpts. Release its memory if remaining memory
    # is insufficient.
    if (2*nvar+4)*ngrids*10 > get_avail_mem():
        dm_sc = [None, None]

    xc_energy_sum, (vxc_a, vxc_b), _ = eval_xc_on_adaptive_grid(
        ni, xc_code, xctype, 1, [rhoG, rhoGb], [tauG, tauGb],
        Gv_bases, weight, with_stress=False, log=log)
    rhoG += rhoGb
    rhoGb = tauG = tauGb = None
    log.debug("Multigrid exc %s  nelec %s", xc_energy_sum, n_electrons)
    t0 = log.timer_debug1("eval_xc_eff", *t0)

    if with_j:
        ecoul, coulomb_a = _get_coulomb_in_place(cell, rhoG, Gv_bases)
        ecoul = (.5 / vol) * float(ecoul.get())
        log.debug('Multigrid Coulomb energy %s', ecoul)
        if isinstance(vxc_a, tuple): # rho and tau
            vxc_a[0][:] += coulomb_a
            vxc_b[0][:] += coulomb_a
        else:
            vxc_a += coulomb_a
            vxc_b += coulomb_a
        coulomb_a = None
    else:
        ecoul = None
    rhoG = None

    if kpts_band is None:
        # dm_sc and the output have the shape shape. Reuse its memory.
        veff_a = _eval_xc_mat(ni, vxc_a, out=dm_sc[0])
        veff_b = _eval_xc_mat(ni, vxc_b, out=dm_sc[1])
        veff = cp.stack([
            _inverse_wannier_transform_fock(ni, veff_a, kpts),
            _inverse_wannier_transform_fock(ni, veff_b, kpts)])

    else:
        kpts_band = np.asarray(kpts_band).reshape(-1, 3)
        bvkmesh = kpts_to_bvkmesh(cell, kpts_band, bound_by_supmol=True)
        ni = ni.copy().reset().build(bvkmesh=bvkmesh, xctype=xctype)
        # ni.build may alter the mesh. vxc was created with mesh different to
        # this new mesh.
        ni.mesh = mesh
        veff_a = _eval_xc_mat(ni, vxc_a)
        veff_b = _eval_xc_mat(ni, vxc_b)
        veff = cp.stack([
            _inverse_wannier_transform_fock(ni, veff_a, kpts_band),
            _inverse_wannier_transform_fock(ni, veff_b, kpts_band)])

    veff = _format_jks(veff, dm_kpts, input_band, input_kpts)
    veff = tag_array(veff, ecoul=ecoul, exc=xc_energy_sum, exx=0, enlc=0)
    t0 = log.timer_debug1("xc matrix", *t0)
    return n_electrons, xc_energy_sum, veff

def get_veff_ip1(
    ni,
    xc_code,
    dm_kpts,
    hermi=1,
    kpts=None,
    with_j=True,
    with_pseudo_vloc_orbital_derivative=True,
    verbose=None,
):
    raise DeprecationWarning
    nkpts = len(kpts) if kpts is not None else 1
    grad = ni.energy_nuclear_gradient(
        xc_code, dm_kpts, kpts, with_j, with_pseudo_vloc_orbital_derivative)
    return grad * nkpts

def _get_wrap_Ls(cell):
    a = cell.lattice_vectors()
    coords = cell.atom_coords()
    shift = np.floor(coords.dot(np.linalg.inv(a)) + 1e-9)
    shift[:,cell.dimension:] = 0
    if not shift.any():
        return None
    wrap_Ls = shift.dot(a)
    return wrap_Ls

def _wrap_phase(ni, kpts):
    wrap_Ls = ni._wrap_Ls
    if wrap_Ls is None or kpts is None or is_zero(kpts):
        return None
    cell = ni.cell
    kpts = np.asarray(kpts).reshape(-1, 3)
    ao_loc = cell.ao_loc
    ao_atom = np.repeat(cell._bas[:,ATOM_OF], ao_loc[1:] - ao_loc[:-1])
    return cp.asarray(np.exp(1j * kpts.dot(wrap_Ls.T))[:,ao_atom])

class MultiGridNumInt(multigrid_v1.MultiGridNumIntBase):
    # Enable analytical Fourier transforms (AFT), which are typically more
    # efficient for small unit cells.
    enable_aft = True

    # Mesh in the final bucket can be smaller the estimated cell.mesh.
    # Allow the overall mesh to be reduced to the one in the final bucket.
    # - For energy and nuclear gradients computation, this setting can
    #   potentially introduce errors.
    # - Stain derivatives are very sensitive to the integration mesh. During
    #   geometry or lattice optimization, self.mesh should be fixed throughout the
    #   optimization to avoid discontinuities in the computed forces and stress.
    allow_mesh_reduction = False

    # Adaptively oversample the real-space XC evaluation via phase-shifted
    # sub-grids when the G-space translational-invariance residual exceeds
    # cell.precision. Disabled by default to match standard uniform-grid behavior.
    adaptive_xc_oversample = False
    max_xc_oversample_factor = 4

    def __init__(self, cell):
        self.reset(cell)
        self._mesh = None

    @property
    def mesh(self):
        # Follow the current cell unless a DF mesh was explicitly assigned.
        if self._mesh is None:
            return self.cell.mesh
        return self._mesh
    @mesh.setter
    def mesh(self, value):
        self._mesh = value

    def reset(self, cell=None):
        if cell is not None:
            self.cell = cell
        self.bvkcell = None
        self.mg_envs = None
        self.aft_buckets = None
        self.fft_buckets = None
        self.xctype = None
        self._wrap_Ls = None
        self._lattice_vectors = None
        self._reciprocal_lattice_vectors = None
        self._adaptive_xc_oversample_factor = 1
        return self

    def build(self, bvkmesh=None, xctype='MGGA'):
        log = logger.new_logger(self.cell)
        t0 = log.init_timer()
        cell = self.sorted_cell = SortedGTO.from_cell(
            self.cell, decontract=True, diffuse_cutoff=1e200)
        assert cell.uniq_l_ctr[:,0].max() <= LMAX
        self._wrap_Ls = _get_wrap_Ls(cell)
        if self._wrap_Ls is not None:
            coords = cell.atom_coords() - self._wrap_Ls
            ptr = cell._atm[:,PTR_COORD]
            cell._env[ptr[:,None] + np.arange(3)] = coords

        self.xctype = xctype
        self.bvkmesh = bvkmesh
        if bvkmesh is None:
            bvkcell = cell
            bvkmesh_Ls = np.zeros((1, 3))
        else:
            bvkcell = super_cell(cell, bvkmesh, wrap_around=True)
            # PTR_BAS_COORD was not initialized in the super_cell function
            bvkcell._bas[:,PTR_BAS_COORD] = bvkcell._atm[bvkcell._bas[:,ATOM_OF],PTR_COORD]
            bvkmesh_Ls = translation_vectors_for_kmesh(cell, bvkmesh, wrap_around=True)
        self.bvkcell = bvkcell
        self.bvkmesh_Ls = bvkmesh_Ls
        bvk_ncells = len(bvkmesh_Ls)

        Ls = cp.asarray(bvkcell.get_lattice_Ls())
        Ls = Ls[cp.linalg.norm(Ls-.5, axis=1).argsort()]
        nimgs = len(Ls)
        log.debug1('ft_ao bvk_ncells=%d, nimgs=%d', bvk_ncells, nimgs)
        _env = _scale_sp_ctr_coeff(bvkcell)
        ao_loc = bvkcell.ao_loc
        self.mg_envs = PBCIntEnvVars.new(
            cell.natm, cell.nbas, bvk_ncells, nimgs,
            bvkcell._atm, bvkcell._bas, _env, ao_loc, Ls)

        # Retain the host sources for asynchronous symbol copies.
        a = self._lattice_vectors = cell.lattice_vectors()
        b = self._reciprocal_lattice_vectors = cell.reciprocal_vectors(norm_to=1)
        libmgrid.update_lattice_vectors(
            a.ctypes, b.ctypes, ctypes.c_void_p(cp.cuda.get_current_stream().ptr))

        # a penalty to encounter for lattice sum
        rad = cell.rcut / bvkcell.vol**(1./3) + 1
        surface = 4*np.pi * rad**2
        # Consider two layers near the surface
        lattice_sum_factor = surface * 2
        log.debug1('lattice_sum_factor = %g', lattice_sum_factor)
        precision = cell.precision / lattice_sum_factor
        bas_ij_idx = _non_trivial_bvk_pairs(self, precision)

        # Initialize buckets
        is_orth_lattice = _is_orthogonal_lattice(
            bvkcell.lattice_vectors())
        self.aft_buckets = None
        self.fft_buckets = None

        mesh = self.mesh
        ke_cutoff = self.ke_cutoff = max(0.1, mesh_to_ke(a, mesh).min())

        init_ke = mesh_to_ke(a, [8]*3).max()
        log.debug1('initial ke_cutoff = %g', init_ke)

        if self.enable_aft and is_orth_lattice and nimgs > 20:
            # Estimate Ecut for AFT integrals. These can be potentially handled by
            # aft_eval_* functions.
            # Use ke_cutoff to limit the highest Ecut. This ensures to handle
            # shell-pairs even if their Ecuts are higher than ke_cutoff.
            aft_Ecut = _aft_Ecut_estimation(
                self, bas_ij_idx, ke_cutoff, precision, xctype)

            # aft_final_ke based on system size
            final_ke_fac = max(nimgs / 20, 1.)
            aft_final_ke = min(init_ke * final_ke_fac, ke_cutoff)
            log.debug1('aft init_ke_cutoff = %g, final_ke_cutoff = %g (%.2fx)',
                       init_ke, aft_final_ke, final_ke_fac)
            self.aft_buckets = _partition_ke_for_aft(
                self, bas_ij_idx, aft_Ecut, init_ke, aft_final_ke, xctype, log)

            # Filter shell pairs that are not handled by AFT. Using FFT code for
            # the remaining pairs.
            if self.aft_buckets:
                aft_ke_max = self.aft_buckets[0]['ke_cutoff']
                if aft_ke_max < ke_cutoff:
                    bas_ij_idx = bas_ij_idx[aft_Ecut > aft_ke_max]
                else:
                    bas_ij_idx = None

            init_ke = aft_final_ke * 1.5

        if bas_ij_idx is not None and len(bas_ij_idx) > 0:
            # bas_ij_idx are the effective paris between cell0 and bvkcell.
            # The FFT-MultiGrid code operates on cell0-supmol paris.
            # Every bvkcell shell in bas_ij_idx needs to be unpacked to several
            # primitive shells in supmol.
            self.fft_buckets = _partition_ke_for_fft(
                self, bas_ij_idx, init_ke, ke_cutoff, precision, xctype, log)

        if self.allow_mesh_reduction:
            mesh = self.mesh
            if self.fft_buckets:
                self.mesh = self.fft_buckets[0]['mesh']
            else:
                self.mesh = self.aft_buckets[-1]['mesh']
            log.info('Reduce MultiGrid maximum mesh %s to %s', mesh, self.mesh)
        t0 = log.timer_debug1('Initialize buckets', *t0)
        return self

    def _ensure_initialized(self, kpts, xctype):
        bvkmesh = kpts_to_bvkmesh(self.cell, kpts, bound_by_supmol=True)
        if (self.bvkcell is None or
            any(self.bvkmesh != bvkmesh) or
            # LDA and GGA share the same initialization parameters.
            # MGGA requires a little bit higher energy cutoff and rcut
            (xctype == 'MGGA' and self.xctype != xctype)):
            self.build(bvkmesh, xctype)
        return self

    get_nuc = get_nuc
    get_pp = get_pp

    get_rho = get_rho

    get_j = get_j_kpts
    nr_rks = nr_rks
    nr_uks = nr_uks

    def get_vxc(self, cell, grids, xc_code, dm_kpts, spin=0, hermi=1,
                kpts=None, kpts_band=None, with_j=False, verbose=None):
        fn = self.nr_rks if spin == 0 else self.nr_uks
        return fn(cell, grids, xc_code, dm_kpts, spin, hermi=hermi,
                  kpts=kpts, kpts_band=kpts_band, with_j=with_j, verbose=verbose)
    nr_vxc = get_vxc

    eval_xc_eff = numint.NumInt.eval_xc_eff
    _init_xcfuns = numint.NumInt._init_xcfuns

    def nr_rks_fxc(self, cell, grids, xc_code, dm0, dms, hermi=0, fxc=None,
                   kpts=None, with_j=False):
        kpts, _ = _normalize_kpts(cell, kpts)
        assert isinstance(kpts, KPointSampling)

        assert dms.ndim == 4
        n_dm, nkpts, nao = dms.shape[:3]

        xctype = self._xc_type(xc_code)
        nvar = _xc_var_length(xctype)
        if xctype == 'HF':
            return cp.zeros_like(dms)

        if fxc is None:
            spin = 0
            fxc = self.cache_xc_kernel1(cell, grids, xc_code, dm0, spin, kpts, is_rhf=True)[2]

        out = cp.empty_like(dms)

        cell = self.cell
        mesh = self.mesh
        Gv_bases = _get_Gv_bases(mesh, cell.reciprocal_vectors())
        mem = get_avail_mem()

        for i_dm in range(n_dm):
            dm_sc = _wannier_transform_dm(self, dms[i_dm], kpts, hermi, xctype)
            rhoG, tauG = _eval_density(self, dm_sc, with_tau=xctype=='MGGA')
            rho1 = _density_to_real_space(rhoG, tauG, Gv_bases, xctype)
            if dm_sc.nbytes * 10 > mem:
                dm_sc = None

            # rho1 has been scaled by (ngrids/cell.vol)
            wv = cp.einsum('xg,xyg->yg', rho1, fxc).reshape(nvar, *mesh)
            rho1 = None

            if with_j:
                coulomb = _get_coulomb_in_place(cell, rhoG, Gv_bases)[1]
            else:
                coulomb = rhoG
                coulomb.fill(0.)
            wv = _vxc_to_reciprocal_space(wv, coulomb, Gv_bases, work=tauG)
            rhoG = tauG = coulomb = None

            veff = _eval_xc_mat(self, wv, out=dm_sc)
            out[i_dm] = _inverse_wannier_transform_fock(self, veff, kpts)
            veff = dm_sc = wv = None

        return out.reshape(dms.shape)

    def nr_rks_fxc_st(self, cell, grids, xc_code, dm0, dms, hermi=0, singlet=True,
                      fxc=None, kpts=None, with_j=False):
        if fxc is None:
            spin = 1
            fxc = self.cache_xc_kernel1(cell, grids, xc_code, dm0, spin, kpts,
                                        is_rhf=True)[2]
        if singlet:
            fxc = fxc[0,:,0] + fxc[0,:,1]
        else:
            fxc = fxc[0,:,0] - fxc[0,:,1]
        return self.nr_rks_fxc(cell, grids, xc_code, dm0, dms, hermi, fxc, kpts, with_j)

    def nr_uks_fxc(self, cell, grids, xc_code, dm0, dms, hermi=0, fxc=None,
                   kpts=None, with_j=False):
        kpts, _ = _normalize_kpts(cell, kpts)
        assert isinstance(kpts, KPointSampling)

        assert dms.ndim == 5
        n_dm, nkpts, nao = dms.shape[1:4]

        xctype = self._xc_type(xc_code)
        nvar = _xc_var_length(xctype)
        if xctype == 'HF':
            return cp.zeros_like(dms)

        if fxc is None:
            spin = 1
            fxc = self.cache_xc_kernel1(cell, grids, xc_code, dm0, spin, kpts, is_rhf=False)[2]

        out = cp.empty_like(dms)

        cell = self.cell
        mesh = self.mesh
        ngrids = np.prod(mesh)
        Gv_bases = _get_Gv_bases(mesh, cell.reciprocal_vectors())
        mem = get_avail_mem()

        for i_dm in range(n_dm):
            dm_sc = _wannier_transform_dm(self, dms[:,i_dm], kpts, hermi, xctype)
            rhoG , tauG  = _eval_density(self, dm_sc[0], with_tau=xctype=='MGGA')
            rhoGb, tauGb = _eval_density(self, dm_sc[1], with_tau=xctype=='MGGA')
            rho1 = cp.empty((2, nvar, ngrids))
            _density_to_real_space(rhoG , tauG , Gv_bases, xctype, out=rho1[0])
            _density_to_real_space(rhoGb, tauGb, Gv_bases, xctype, out=rho1[1])
            rhoG += rhoGb
            tauG = tauGb = None # release memory
            if dm_sc.nbytes * 10 > mem:
                # Keep one optional output buffer per spin after releasing the DM.
                dm_sc = [None, None]

            wv = cp.einsum('axg,axbyg->byg', rho1, fxc).reshape(2, nvar, *mesh)
            rho1 = None

            coulomb_a, coulomb_b = rhoG, rhoGb
            if with_j:
                coulomb_a = _get_coulomb_in_place(cell, rhoG, Gv_bases)[1]
                coulomb_b[:] = coulomb_a
            else:
                coulomb_a.fill(0)
                coulomb_b.fill(0)
            rhoG = rhoGb = None

            wv_a = _vxc_to_reciprocal_space(wv[0], coulomb_a, Gv_bases)
            wv_b = _vxc_to_reciprocal_space(wv[1], coulomb_b, Gv_bases)
            coulomb_a = coulomb_b = wv = None

            veff = _eval_xc_mat(self, wv_a, out=dm_sc[0])
            out[0,i_dm] = _inverse_wannier_transform_fock(self, veff, kpts)
            veff = _eval_xc_mat(self, wv_b, out=dm_sc[1])
            out[1,i_dm] = _inverse_wannier_transform_fock(self, veff, kpts)
            veff = dm_sc = wv_a = wv_b = None

        return out.reshape(dms.shape)

    def cache_xc_kernel1(self, cell, grids, xc_code, dm, spin=0, kpts=None, is_rhf=None):
        kpts, _ = _normalize_kpts(cell, kpts)
        assert isinstance(kpts, KPointSampling)

        xctype = self._xc_type(xc_code)
        nvar = _xc_var_length(xctype)

        dm_sc = _wannier_transform_dm(self, dm, kpts, 1, xctype)

        if is_rhf is None:
            is_rhf = len(dm_sc) == 1
        elif is_rhf:
            assert len(dm_sc) == 1
        else:
            assert spin == 1
            assert len(dm_sc) == 2

        mesh = self.mesh
        ngrids = np.prod(mesh)
        Gv_bases = _get_Gv_bases(mesh, cell.reciprocal_vectors())

        if is_rhf:
            rhoG, tauG = _eval_density(self, dm_sc, with_tau=xctype=='MGGA')
            if spin == 1:
                density = cp.empty((2, nvar, ngrids))
                _density_to_real_space(rhoG, tauG, Gv_bases, xctype, out=density[0])
                density[0] *= .5
                density[1] = density[0]
            else:
                density = _density_to_real_space(rhoG, tauG, Gv_bases, xctype)
        else:
            density = cp.empty((2, nvar, ngrids))
            rhoG, tauG = _eval_density(self, dm_sc[0], with_tau=xctype=='MGGA')
            _density_to_real_space(rhoG, tauG, Gv_bases, xctype, out=density[0])
            rhoG, tauG = _eval_density(self, dm_sc[1], with_tau=xctype=='MGGA')
            _density_to_real_space(rhoG, tauG, Gv_bases, xctype, out=density[1])
        rhoG = tauG = None

        weight = cell.vol / ngrids
        density *= 1./weight
        vxc, fxc = self.eval_xc_eff(xc_code, density, deriv=2, xctype=xctype,
                                    spin=spin, inplace=True)[1:3]
        return None, vxc, fxc

    cache_xc_kernel = NotImplemented

    def energy_nuclear_gradient(self, xc_code, dm_kpts, kpts=None, spin=None,
                                with_j=False, with_nuc=False):
        '''Computes the nuclear gradients of Exc along with additional
        contributions from the Coulomb and pseudopotential terms.

        Kwargs:
            with_j :
                Whether to include the electron-electron Coulomb interactions
            with_nuc :
                Whether to include the contribution from the local part of
                pseudo-potential or electron-nuclear Coulomb interactions
        '''
        return self.energy_derivatives(xc_code, dm_kpts, kpts, spin, with_j,
                                       with_nuc)[:-3]

    def energy_strain_gradient(self, xc_code, dm_kpts, kpts=None, spin=None,
                               with_j=False, with_nuc=False):
        '''Computes the strain derivatives of Exc along with additional
        contributions from the Coulomb and pseudopotential terms.

        Kwargs:
            with_j :
                Whether to include the electron-electron Coulomb interactions
            with_nuc :
                Whether to include the contribution from the local part of
                pseudo-potential or electron-nuclear Coulomb interactions
        '''
        return self.energy_derivatives(xc_code, dm_kpts, kpts, spin, with_j,
                                       with_nuc)[-3:]

    def energy_derivatives(self, xc_code, dm_kpts, kpts=None, spin=None,
                           with_j=False, with_nuc=False):
        '''Computes the nuclear gradients and strain derivatives of Exc
        along with additional contributions from the Coulomb and pseudopotential
        terms.

        Kwargs:
            with_j :
                Whether to include the electron-electron Coulomb interactions
            with_nuc :
                Whether to include the contribution from the local part of
                pseudo-potential or electron-nuclear Coulomb interactions
        '''
        cell = self.cell
        log = logger.new_logger(cell)
        t0 = log.init_timer()

        xctype = self._xc_type(xc_code)
        nvar = _xc_var_length(xctype)

        dm_sc = _wannier_transform_dm(self, dm_kpts, kpts, 1, xctype)
        n_dm = len(dm_sc)

        mesh = self.mesh
        ngrids = np.prod(mesh)
        vol = cell.vol
        weight = vol / ngrids

        Gv_bases = _get_Gv_bases(mesh, cell.reciprocal_vectors())

        vxc_spin_list = None
        grad_sigma = cp.zeros([cell.natm+3, 3])
        sigma = grad_sigma[-3:]
        if xctype == 'HF':
            if n_dm == 2:
                # XC contribution = 0. Only needs to consider Coulomb energy
                dm_sc = dm_sc[0] + dm_sc[1]
                n_dm = 1
            rhoG, tauG = _eval_density(self, dm_sc)
            vxc = cp.zeros((1, 1, *mesh))
        else:
            if n_dm == 1:
                assert spin is None or spin == 0
                rhoG, tauG = _eval_density(self, dm_sc, with_tau=xctype=='MGGA')
                spin = 0
                _, vxc_spin_list, sigma_xc = eval_xc_on_adaptive_grid(
                    self, xc_code, xctype, spin, [rhoG], [tauG],
                    Gv_bases, weight, with_stress=True, log=log
                )
            else:
                assert spin is None or spin == 1
                rhoG , tauG  = _eval_density(self, dm_sc[0], with_tau=xctype=='MGGA')
                rhoGb, tauGb = _eval_density(self, dm_sc[1], with_tau=xctype=='MGGA')
                spin = 1
                _, vxc_spin_list, sigma_xc = eval_xc_on_adaptive_grid(
                    self, xc_code, xctype, spin, [rhoG, rhoGb], [tauG, tauGb],
                    Gv_bases, weight, with_stress=True, log=log
                )
                rhoG += rhoGb
                rhoGb = tauGb = None
            sigma += sigma_xc
            t0 = log.timer_debug1("eval_xc_eff", *t0)

        coulomb_on_g_mesh = cp.zeros_like(rhoG)
        if with_nuc:
            if cell._pseudo:
                coulomb_on_g_mesh = multigrid_v1.eval_vpplocG(cell, mesh, out=tauG).reshape(mesh)
                grad_sigma += _pploc_derivatives(cell, rhoG, Gv_bases)
            else:
                grad_sigma += _ne_derivatives(cell, rhoG, Gv_bases)
                ZSI = _get_ZSI(cell, mesh, out=tauG)
                vneG = _get_coulomb_in_place(cell, ZSI, Gv_bases)[1]
                coulomb_on_g_mesh = vneG.reshape(mesh)
                ZSI = vneG = None

        if with_j:
            sigma += _coulomb_strain_derivatives(cell, mesh, rhoG, Gv_bases) * 0.5
            # rhoG will be overwritten by _get_coulomb_in_place. Must be called
            # after other operations.
            ecoul, coulomb_on_g_mesh1 = _get_coulomb_in_place(cell, rhoG, Gv_bases)
            ecoul = (.5 / vol) * ecoul
            # grid weight response
            sigma += ecoul * cp.eye(3)
            coulomb_on_g_mesh += coulomb_on_g_mesh1
            coulomb_on_g_mesh1 = None
        rhoG = tauG = None
        t0 = log.timer_debug1("with_j and with_nuc", *t0)

        # Reconstruct fft_buckets if aft_buckets is initialized. In this case,
        # self.fft_buckets miss orbital pairs with low Ecut.
        if self.aft_buckets is None:
            fft_buckets = self.fft_buckets
        else:
            rad = cell.rcut / self.bvkcell.vol**(1./3) + 1
            surface = 4*np.pi * rad**2
            lattice_sum_factor = surface
            log.debug1('lattice_sum_factor = %g', lattice_sum_factor)
            precision = cell.precision / lattice_sum_factor
            bas_ij_idx = _non_trivial_bvk_pairs(self, precision)
            init_ke = mesh_to_ke(cell.lattice_vectors(), [8]*3).max()
            fft_buckets = _partition_ke_for_fft(
                self, bas_ij_idx, init_ke, self.ke_cutoff, precision, xctype, log)

        if vxc_spin_list is not None:
            if n_dm == 1:
                vxc = vxc_spin_list[0]
                if isinstance(vxc, tuple): # rho and tau
                    vxc[0][:] += coulomb_on_g_mesh
                else:
                    vxc += coulomb_on_g_mesh
                coulomb_on_g_mesh = None
                grad_sigma += _eval_gradients(self, dm_sc, vxc, fft_buckets)
            else:
                vxc_a, vxc_b = vxc_spin_list
                if isinstance(vxc_a, tuple): # rho and tau
                    vxc_a[0][:] += coulomb_on_g_mesh
                    vxc_b[0][:] += coulomb_on_g_mesh
                else:
                    vxc_a += coulomb_on_g_mesh
                    vxc_b += coulomb_on_g_mesh
                coulomb_on_g_mesh = None
                grad_sigma += _eval_gradients(self, dm_sc[0], vxc_a, fft_buckets)
                grad_sigma += _eval_gradients(self, dm_sc[1], vxc_b, fft_buckets)
        elif n_dm == 1: # RHF
            vxc = _vxc_to_reciprocal_space(vxc[0], coulomb_on_g_mesh, Gv_bases)
            grad_sigma += _eval_gradients(self, dm_sc, vxc, fft_buckets)
        else:
            vxc_a, coulomb_on_g_mesh = coulomb_on_g_mesh, None
            vxc_b = vxc_a.copy()
            vxc_a = _vxc_to_reciprocal_space(vxc[0], vxc_a, Gv_bases)
            vxc_b = _vxc_to_reciprocal_space(vxc[1], vxc_b, Gv_bases)
            vxc = None
            grad_sigma += _eval_gradients(self, dm_sc[0], vxc_a, fft_buckets)
            grad_sigma += _eval_gradients(self, dm_sc[1], vxc_b, fft_buckets)

        t0 = log.timer("xc integration", *t0)
        return grad_sigma.get()

    if BACKEND == 'hip':
        def to_cpu(self):
            # No GPU libXC on HIP: the XC-on-CPU fallback in gpu4pyscf/dft/numint.py
            # calls to_cpu().eval_xc_eff(...). Supply a CPU numint for that without
            # converting the multigrid machinery. On CUDA the integrator keeps
            # upstream's behaviour and does not support conversion to CPU.
            from pyscf.pbc.dft import numint as numint_cpu
            return numint_cpu.NumInt()
    else:
        to_cpu = NotImplemented

    to_gpu = NotImplemented
