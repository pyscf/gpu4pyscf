# Copyright 2021-2024 The PySCF Developers. All Rights Reserved.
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

import ctypes
import itertools
import contextlib
import warnings
from enum import Enum
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import cupy
from pyscf import gto, lib
from pyscf.dft import libxc as libxc_cpu
from pyscf.dft import numint
from pyscf.gto.eval_gto import NBINS, CUTOFF
from gpu4pyscf.gto.mole import basis_seg_contraction
from gpu4pyscf.lib.cupy_helper import (
    contract, get_avail_mem, load_library, add_sparse, release_gpu_stack, transpose_sum,
    grouped_dot, grouped_gemm, reduce_to_device, take_last2d, ndarray,
    batched_vec_norm2, batched_vec_dot, MEMPOOL_THRESHOLD)
from gpu4pyscf.dft import xc_deriv, libxc
from gpu4pyscf.lib import logger
from gpu4pyscf.lib.multi_gpu import lru_cache
from gpu4pyscf import __config__
from gpu4pyscf.__config__ import num_devices

LMAX_ON_GPU = 8
BAS_ALIGNED = 1
MIN_BLK_SIZE = getattr(__config__, 'min_grid_blksize', 4096)
ALIGNED = getattr(__config__, 'grid_aligned', 16*16)
AO_ALIGNMENT = getattr(__config__, 'ao_aligned', 16)
AO_THRESHOLD = 1e-10
GB = 1024*1024*1024
NLC_REMOVE_ZERO_RHO_GRID_THRESHOLD = 1e-10

# Should we release the cupy cache?
FREE_CUPY_CACHE = False

libgdft = load_library('libgdft')
libgdft.GDFTeval_gto.restype = ctypes.c_int
libgdft.GDFTcontract_rho.restype = ctypes.c_int
libgdft.GDFTscale_ao.restype = ctypes.c_int
libgdft.GDFTdot_ao_dm_sparse.restype = ctypes.c_int
libgdft.GDFTdot_ao_ao_sparse.restype = ctypes.c_int
libgdft.GDFTdot_aow_ao_sparse.restype = ctypes.c_int

libgdft.VXC_vv10nlc_fock_eval_UWE_emulated_workspace_nbytes.restype = ctypes.c_size_t
libgdft.VXC_vv10nlc_fock_eval_UWE_emulated.restype = ctypes.c_int

libgdft.GDFTcontract_rho4_to_fock_emulated_workspace_max_nbytes.restype = ctypes.c_size_t
libgdft.GDFTcontract_rho4_to_fock_emulated_workspace_min_nbytes.restype = ctypes.c_size_t
libgdft.GDFTcontract_tau_to_fock_emulated_workspace_max_nbytes.restype = ctypes.c_size_t
libgdft.GDFTcontract_tau_to_fock_emulated_workspace_min_nbytes.restype = ctypes.c_size_t
libgdft.GDFTcontract_rho4_to_fock_emulated.restype = ctypes.c_int
libgdft.GDFTcontract_tau_to_fock_emulated.restype = ctypes.c_int

class VV10EmulationMode(Enum):
    FULL_DOUBLE = 0
    FFLOAT_CONSERVATIVE = 1 # SCF energy (per step) error down to 1e-10 guaranteed

class XCAOContractionEmulationMode(Enum):
    FULL_DOUBLE = 0
    OZAKI2_AGGRESSIVE = 7
    OZAKI2_CONSERVATIVE = 15

def eval_ao(mol, coords, deriv=0, shls_slice=None, nao_slice=None, ao_loc_slice=None,
            non0tab=None, out=None, verbose=None, ctr_offsets_slice=None, gdftopt=None,
            transpose=True, screening_info=None):
    '''Evaluate AO values on the given coordinates.

    Args:
        mol: regular mol object or gdftopt._sorted_mol.

    Kwargs:
        shls_slice: Not supported.
        nao_slice, ao_loc_slice, ctr_offsets_slice:
            Unused legacy arguments
        screening_info: Internal grid-screening metadata.

    Returns:
        ao (out): comp x nao_slice x ngrids, ao is in C-contiguous.
            comp x ngrids x nao_slice if tranpose, be compatiable with PySCF.
            The order of AO values is the AO direction is consistent with mol.
    '''
    if shls_slice is not None:
        raise NotImplementedError('shls_slice is not supported by GPU eval_ao')

    if gdftopt is None:
        gdftopt = _GDFTOpt.from_mol(mol)

    opt = gdftopt
    if mol not in [opt.mol, opt._sorted_mol]:
        raise RuntimeError("mol object is not compatible with gdftopt.")

    _sorted_mol = opt._sorted_mol

    if screening_info is None:
        shls_idx = cupy.arange(_sorted_mol.nbas, dtype=np.int32)
        ctr_offsets = opt.l_ctr_offsets
        ctr_offsets_slice = opt.l_ctr_offsets
        ao_loc_slice = cupy.asarray(_sorted_mol.ao_loc_nr())
        nao_slice = _sorted_mol.nao
    else:
        assert mol is gdftopt._sorted_mol
        nao_slice, shls_idx, ao_loc_slice, ctr_offsets_slice = screening_info
        ctr_offsets = opt.l_ctr_offsets

    nctr = ctr_offsets.size - 1
    ngrids = coords.shape[0]
    coords = cupy.asarray(coords, order='F')
    comp = (deriv+1)*(deriv+2)*(deriv+3)//6
    stream = cupy.cuda.get_current_stream()

    out = ndarray((comp, nao_slice, ngrids), buffer=out)

    err = libgdft.GDFTeval_gto(
        ctypes.cast(out.data.ptr, ctypes.c_void_p),
        ctypes.c_int(deriv), ctypes.c_int(_sorted_mol.cart),
        ctypes.cast(coords.data.ptr, ctypes.c_void_p), ctypes.c_int(ngrids),
        ctypes.cast(shls_idx.data.ptr, ctypes.c_void_p),
        ctypes.cast(ao_loc_slice.data.ptr, ctypes.c_void_p),
        ctypes.c_int(nao_slice),
        ctr_offsets.ctypes.data_as(ctypes.c_void_p), ctypes.c_int(nctr),
        ctr_offsets_slice.ctypes.data_as(ctypes.c_void_p),
        _sorted_mol._bas.ctypes.data_as(ctypes.c_void_p),
        ctypes.byref(opt.envs_cache),
        ctypes.cast(stream.ptr, ctypes.c_void_p))

    if err != 0:
        raise RuntimeError('CUDA Error in evaluating AO')

    if mol is not _sorted_mol:
        # mol is identical _sorted_mol if eval_ao is evaluated within the
        # NumInt.block_loop. AO sorting will be executed either on the density
        # matrix or the final output of the Vxc matrix only.
        # To allow eval_ao working with a general case, AOs are sorted for
        # general mol objects.
        coeff = cupy.asarray(opt.coeff)
        out = contract('nig,ij->njg', out, coeff)

    if transpose:
        out = out.transpose(0,2,1)

    if deriv == 0:
        out = out[0]
    return out

def eval_rho(mol, ao, dm, non0tab=None, xctype='LDA', hermi=0,
             with_lapl=False, verbose=None, buf=None):
    xctype = xctype.upper()
    if xctype in ('LDA', 'HF'):
        nao, ngrids = ao.shape
    else:
        nao, ngrids = ao[0].shape

    dm = cupy.asarray(dm)
    if buf is not None:
        buf = cupy.ndarray((nao,ngrids), dtype=dm.dtype, memptr=buf.data)
    if xctype in ('LDA', 'HF'):
        c0 = dm.dot(ao, out=buf)
        rho = _contract_rho(c0, ao)
    elif xctype in ('GGA', 'NLC'):
        rho = cupy.empty((4,ngrids))
        c0 = dm.dot(ao[0], out=buf)
        rho[0] = _contract_rho(c0, ao[0])
        for i in range(1, 4):
            _contract_rho(c0, ao[i], rho=rho[i])
        if hermi:
            rho[1:4] *= 2  # *2 for + einsum('pi,ij,pj->p', ao[i], dm, ao[0])
        else:
            c0 = dm.T.dot(ao[0], out=c0)
            for i in range(1, 4):
                rho[i] += _contract_rho(ao[i], c0)
    else:  # meta-GGA
        assert not with_lapl
        rho = cupy.empty((5,ngrids))
        tau_idx = 4
        c0 = dm.dot(ao[0], out=buf)
        rho[0] = _contract_rho(c0, ao[0])

        rho[tau_idx] = 0
        for i in range(1, 4):
            _contract_rho(c0, ao[i], rho=rho[i])
        for i in range(1, 4):
            c1 = dm.dot(ao[i], out=c0)
            rho[tau_idx] += _contract_rho(c1, ao[i])
            if hermi:
                rho[i] *= 2
            else:
                rho[i] += _contract_rho(c1, ao[0])
        rho[tau_idx] *= .5  # tau = 1/2 (\nabla f)^2

    return rho

def eval_rho1(mol, ao, mo_coeff, mo_occ, non0tab=None, xctype='LDA',
              with_lapl=False, verbose=None):
    raise NotImplementedError

def _eval_rho2(ao, cpos, xctype, with_lapl=False, buf=None, rho=None):
    if xctype == 'LDA' or xctype == 'HF':
        _, ngrids = ao.shape
        nvar = 1
    else:
        _, ngrids = ao[0].shape
        nvar = 2

    nmo = cpos.shape[1]
    buf = ndarray((nvar,nmo,ngrids), dtype=cpos.dtype, buffer=buf)
    if rho is None:
        if xctype == 'LDA' or xctype == 'HF':
            rho = cupy.empty((ngrids))
        elif xctype in ('GGA', 'NLC'):
            rho = cupy.empty((4,ngrids))
        else:   ## meta-GGA
            rho = cupy.empty((5,ngrids))

    if xctype == 'LDA' or xctype == 'HF':
        c0 = cupy.dot(cpos.T, ao, out=buf[0])
        _contract_rho(c0, c0, rho=rho)
    elif xctype in ('GGA', 'NLC'):
        c0 = cupy.dot(cpos.T, ao[0], out=buf[0])
        _contract_rho(c0, c0, rho=rho[0])
        for i in range(1, 4):
            c1 = cupy.dot(cpos.T, ao[i], out=buf[1])
            _contract_rho(c0, c1, rho=rho[i])
        rho[1:] *= 2
    else: # meta-GGA
        assert not with_lapl
        tau_idx = 4
        c0 = cupy.dot(cpos.T, ao[0], out=buf[0])
        _contract_rho(c0, c0, rho=rho[0])
        rho[tau_idx] = 0
        for i in range(1, 4):
            c1 = cupy.dot(cpos.T, ao[i], out=buf[1])
            rho[i] = _contract_rho(c0, c1)
            rho[tau_idx] += _contract_rho(c1, c1)

        rho[1:4] *= 2
        rho[tau_idx] *= .5
    return rho

def eval_rho2(mol, ao, mo_coeff, mo_occ, non0tab=None, xctype='LDA',
              with_lapl=False, verbose=None, buf=None, out=None):
    xctype = xctype.upper()
    cpos = mo_coeff[:,mo_occ>0]
    cpos *= mo_occ[mo_occ>0]**.5
    return _eval_rho2(ao, cpos, xctype, with_lapl, buf=buf, rho=out)

def eval_rho3(mol, ao, c0, mo1, non0tab=None, xctype='LDA',
              with_lapl=False, verbose=None):  # pragma: no cover
    warnings.warn(
        'eval_rho3 is deprecated. Use '
        'eval_rho4(mol, ao, mo0, mo1[None], xctype=xctype, hermi=1)[0].',
        DeprecationWarning, stacklevel=2)
    xctype = xctype.upper()
    if xctype == 'LDA' or xctype == 'HF':
        _, ngrids = ao.shape
    else:
        _, ngrids = ao[0].shape
    shls_slice = (0, mol.nbas)
    ao_loc = None #mol.ao_loc_nr()

    cpos1= mo1
    if xctype == 'LDA' or xctype == 'HF':
        c_0 = _dot_ao_dm(mol, ao, cpos1, non0tab, shls_slice, ao_loc)
        rho = _contract_rho(c0, c_0)
        rho *= 2.0
    elif xctype in ('GGA', 'NLC'):
        rho = cupy.empty((4,ngrids))
        c_0 = contract('nig,io->nog', ao, cpos1)
        _contract_rho(c0[0], c_0[0], rho=rho[0])
        for i in range(1, 4):
            _contract_rho(c_0[0], c0[i], rho=rho[i])
            rho[i] += _contract_rho(c0[0], c_0[i])
        rho *= 2.0
    else: # meta-GGA
        assert not with_lapl
        rho = cupy.empty((5,ngrids))
        tau_idx = 4
        c_0 = contract('nig,io->nog', ao, cpos1)
        #:rho[0] = numpy.einsum('pi,pi->p', c0, c0)
        rho[0] = _contract_rho(c0[0], c_0[0])
        rho[tau_idx] = 0
        for i in range(1, 4):
            #:rho[i] = numpy.einsum('pi,pi->p', c0, c1) * 2 # *2 for +c.c.
            #:rho[5] += numpy.einsum('pi,pi->p', c1, c1)
            rho[i] = _contract_rho(c_0[0], c0[i])
            rho[i]+= _contract_rho(c0[0], c_0[i])
            rho[tau_idx] += _contract_rho(c_0[i], c0[i])
        rho *= 2.0
        rho[tau_idx] *= .5
    return rho

def eval_rho4(mol, ao, mo0, mo1, non0tab=None, xctype='LDA', hermi=0,
              with_lapl=False, verbose=None, out=None):
    '''Evaluate density using first order orbitals. This density is typically
    derived from the non-symmetric density matrix (hermi=0) in TDDFT
    dm[i] = mo0.dot(mo1[i].T) and symmetric density matrix (hermi=1) in CPHF
    dm[i] = mo0.dot(mo1[i].T) + mo1[i].dot(mo0.T)

    ao: nd x nao x ng
    mo0: nao x nocc
    mo1: na x nao x nocc
    '''
    log = logger.new_logger(mol, verbose)
    t0 = log.init_timer()
    xctype = xctype.upper()
    nocc = mo0.shape[1]
    na = mo1.shape[0]
    if xctype == 'LDA' or xctype == 'HF':
        _, ngrids = ao.shape
    else:
        _, ngrids = ao[0].shape
    if xctype == 'LDA':
        ncomp = 1
    elif xctype == 'GGA':
        ncomp = 4
    else:
        ncomp = 5

    rho = ndarray([na, ncomp, ngrids], buffer=out)

    if xctype == 'LDA' or xctype == 'HF':
        c0_buf = cupy.empty((nocc,ngrids))
        c_0_buf = cupy.empty((nocc,ngrids))
        c0 = cupy.dot(mo0.T, ao, out=c0_buf)
        for i in range(na):
            c_0 = contract('io,ig->og', mo1[i], ao, out=c_0_buf)
            _contract_rho(c0, c_0, rho=rho[i][0])
    elif xctype in ('GGA', 'NLC'):
        c0_buf = cupy.empty((ao.shape[0],nocc,ngrids))
        c_0_buf = cupy.empty((ao.shape[0],nocc,ngrids))
        c0 = contract('nig,io->nog', ao, mo0, out=c0_buf)
        for i in range(na):
            c_0 = contract('nig,io->nog', ao, mo1[i], out=c_0_buf)
            _contract_rho_gga(c0, c_0, rho=rho[i])
    else: # meta-GGA
        c0_buf = cupy.empty((ao.shape[0],nocc,ngrids))
        c_0_buf = cupy.empty((ao.shape[0],nocc,ngrids))
        assert not with_lapl
        c0 = contract('nig,io->nog', ao, mo0, out=c0_buf)
        for i in range(na):
            c_0 = contract('nig,io->nog', ao, mo1[i], out=c_0_buf)
            _contract_rho_mgga(c0, c_0, rho=rho[i])
    if hermi:
        # corresponding to the density of ao * mo1[i].dot(mo0.T) * ao
        rho *= 2.
    t0 = log.timer_debug2('contract rho', *t0)
    return rho

def _vv10nlc(rho_drho, coords, weights, nlc_pars, vv10_emulation_mode=VV10EmulationMode.FULL_DOUBLE):
    assert isinstance(vv10_emulation_mode, VV10EmulationMode)

    kappa_prefactor = nlc_pars[0] * 1.5 * np.pi * (9 * np.pi)**(-1.0/6.0)
    C_in_omega = nlc_pars[1]
    beta = 0.03125 * (3.0 / nlc_pars[0]**2)**0.75

    ngrids_full = coords.shape[0]
    assert rho_drho.shape == (4, ngrids_full)
    assert coords.shape == (ngrids_full, 3)
    assert weights.shape == (ngrids_full,)

    rho_i = rho_drho[0]

    rho_nonzero_mask = cupy.where(cupy.logical_and(
        rho_i >= NLC_REMOVE_ZERO_RHO_GRID_THRESHOLD,
        cupy.abs(weights) > 1e-14,
    ))[0]

    rho_i = rho_i[rho_nonzero_mask]
    coords = cupy.ascontiguousarray(coords[rho_nonzero_mask])
    weights = weights[rho_nonzero_mask]
    ngrids = coords.shape[0]
    assert ngrids > 0

    nabla_rho_i = rho_drho[1:4, rho_nonzero_mask]
    gamma_i = batched_vec_norm2(nabla_rho_i.T)
    del nabla_rho_i

    omega_i         = cupy.empty(ngrids)
    domega_drho_i   = cupy.empty(ngrids)
    domega_dgamma_i = cupy.empty(ngrids)
    stream = cupy.cuda.get_current_stream()
    err = libgdft.VXC_vv10nlc_fock_eval_omega_derivative(
        ctypes.cast(omega_i.data.ptr, ctypes.c_void_p),
        ctypes.cast(domega_drho_i.data.ptr, ctypes.c_void_p),
        ctypes.cast(domega_dgamma_i.data.ptr, ctypes.c_void_p),
        ctypes.cast(rho_i.data.ptr, ctypes.c_void_p),
        ctypes.cast(gamma_i.data.ptr, ctypes.c_void_p),
        ctypes.c_double(C_in_omega),
        ctypes.c_int(ngrids),
        ctypes.cast(stream.ptr, ctypes.c_void_p),
    )
    if err != 0:
        raise RuntimeError('CUDA Error in vv10 Fock kernel')
    kappa_i = kappa_prefactor * rho_i**(1.0/6.0)
    dkappa_drho_i = kappa_prefactor * (1.0/6.0) * rho_i**(-5.0/6.0)

    rho_weight_i = rho_i * weights

    U_i = cupy.empty(ngrids)
    W_i = cupy.empty(ngrids)
    E_i = cupy.empty(ngrids)
    if vv10_emulation_mode == VV10EmulationMode.FULL_DOUBLE:
        err = libgdft.VXC_vv10nlc_fock_eval_UWE(
            ctypes.cast(U_i.data.ptr, ctypes.c_void_p),
            ctypes.cast(W_i.data.ptr, ctypes.c_void_p),
            ctypes.cast(E_i.data.ptr, ctypes.c_void_p),
            ctypes.cast(coords.data.ptr, ctypes.c_void_p),
            ctypes.cast(rho_weight_i.data.ptr, ctypes.c_void_p),
            ctypes.cast(omega_i.data.ptr, ctypes.c_void_p),
            ctypes.cast(kappa_i.data.ptr, ctypes.c_void_p),
            ctypes.c_int(ngrids),
            ctypes.cast(stream.ptr, ctypes.c_void_p),
        )
    elif vv10_emulation_mode == VV10EmulationMode.FFLOAT_CONSERVATIVE:
        workspace_nbytes = libgdft.VXC_vv10nlc_fock_eval_UWE_emulated_workspace_nbytes(
            ctypes.c_int(ngrids)
        )
        workspace = cupy.empty(workspace_nbytes, dtype=cupy.uint8)
        err = libgdft.VXC_vv10nlc_fock_eval_UWE_emulated(
            ctypes.cast(U_i.data.ptr, ctypes.c_void_p),
            ctypes.cast(W_i.data.ptr, ctypes.c_void_p),
            ctypes.cast(E_i.data.ptr, ctypes.c_void_p),
            ctypes.cast(coords.data.ptr, ctypes.c_void_p),
            ctypes.cast(rho_weight_i.data.ptr, ctypes.c_void_p),
            ctypes.cast(omega_i.data.ptr, ctypes.c_void_p),
            ctypes.cast(kappa_i.data.ptr, ctypes.c_void_p),
            ctypes.c_int(ngrids),
            ctypes.cast(stream.ptr, ctypes.c_void_p),
            ctypes.cast(workspace.data.ptr, ctypes.c_void_p),
            ctypes.c_size_t(workspace_nbytes),
        )
    else:
        raise ValueError(f"Unknown vv10_emulation_mode = {vv10_emulation_mode}")
    if err != 0:
        raise RuntimeError('CUDA Error in vv10 Fock kernel')

    #output
    exc = cupy.zeros(ngrids_full)
    vxc = cupy.zeros([2, ngrids_full])

    # exc is multiplied by rho later
    exc[rho_nonzero_mask] = beta + 0.5 * E_i
    vxc[0, rho_nonzero_mask] = beta + E_i + rho_i * (dkappa_drho_i * U_i + domega_drho_i * W_i)
    vxc[1, rho_nonzero_mask] = rho_i * domega_dgamma_i * W_i
    return exc, vxc

def gen_grid_range(ngrids, device_id, blksize=MIN_BLK_SIZE):
    '''
    Calculate the range of grids assigned the given device
    '''
    ngrids_per_device = (ngrids + num_devices - 1) // num_devices
    ngrids_per_device = (ngrids_per_device + blksize - 1) // blksize * blksize
    grid_start = device_id * ngrids_per_device
    if grid_start < ngrids:
        grid_end = min(grid_start + ngrids_per_device, ngrids)
    else:
        grid_end = grid_start
    return grid_start, grid_end

def allocate_xc_fock_emulation_workspace(xctype, ozaki2_moduli, max_block_ngrids, nao, ngrids):
    assert xctype in ("GGA", "MGGA")

    rho4_max_workspace_nbytes = libgdft.GDFTcontract_rho4_to_fock_emulated_workspace_max_nbytes(
        ctypes.c_int(nao),
        ctypes.c_int(max_block_ngrids),
        ctypes.c_int(ozaki2_moduli),
    )
    rho4_min_workspace_nbytes = libgdft.GDFTcontract_rho4_to_fock_emulated_workspace_min_nbytes(
        ctypes.c_int(nao),
        ctypes.c_int(ozaki2_moduli),
    )
    if xctype == 'MGGA':
        tau_max_workspace_nbytes = libgdft.GDFTcontract_tau_to_fock_emulated_workspace_max_nbytes(
            ctypes.c_int(nao),
            ctypes.c_int(max_block_ngrids),
            ctypes.c_int(ozaki2_moduli),
        )
        tau_min_workspace_nbytes = libgdft.GDFTcontract_tau_to_fock_emulated_workspace_min_nbytes(
            ctypes.c_int(nao),
            ctypes.c_int(max_block_ngrids),
            ctypes.c_int(ozaki2_moduli),
        )
        max_workspace_nbytes = max(rho4_max_workspace_nbytes, tau_max_workspace_nbytes)
        min_workspace_nbytes = max(rho4_min_workspace_nbytes, tau_min_workspace_nbytes)
    else:
        max_workspace_nbytes = rho4_max_workspace_nbytes
        min_workspace_nbytes = rho4_min_workspace_nbytes

    heuristic_nbytes = max(nao * nao, 3 * ngrids) * 8
    workspace_nbytes = min(heuristic_nbytes, max_workspace_nbytes)
    workspace_nbytes = max(workspace_nbytes, min_workspace_nbytes)

    workspace = cupy.empty(workspace_nbytes, dtype=cupy.uint8)

    return workspace, workspace_nbytes

def _nr_rks_task(ni, mol, grids, xc_code, dm, mo_coeff, mo_occ,
                 verbose=None, with_lapl=False, device_id=0, hermi=1,
                 xc_ao_contraction_emulation_mode=XCAOContractionEmulationMode.FULL_DOUBLE):
    ''' nr_rks task on given device
    '''
    with cupy.cuda.Device(device_id):
        assert isinstance(xc_ao_contraction_emulation_mode, XCAOContractionEmulationMode)
        if isinstance(dm, cupy.ndarray):
            assert dm.ndim == 2
            # Ensure dm allocated on each device
            dm = cupy.asarray(dm)
        if mo_coeff is not None: mo_coeff = cupy.asarray(mo_coeff)
        if mo_occ is not None: mo_occ = cupy.asarray(mo_occ)
        assert isinstance(verbose, int)
        log = logger.new_logger(mol, verbose)
        t0 = log.init_timer()
        xctype = ni._xc_type(xc_code)
        opt = ni.gdftopt
        _sorted_mol = opt._sorted_mol
        nao = _sorted_mol.nao
        if xctype in ['LDA', 'HF']:
            ao_deriv = 0
        else:
            ao_deriv = 1

        ngrids_glob = grids.coords.shape[0]
        grid_start, grid_end = gen_grid_range(ngrids_glob, device_id)
        ngrids_local = grid_end - grid_start
        log.debug1(f"{ngrids_local} grids on Device {device_id}")
        if ngrids_local <= 0:
            return cupy.zeros((nao, nao)), 0, 0

        weights = cupy.empty([ngrids_local])
        if xctype == 'LDA':
            rho_tot = cupy.empty([1,ngrids_local])
        elif xctype == 'GGA':
            rho_tot = cupy.empty([4,ngrids_local])
        else:
            rho_tot = cupy.empty([5,ngrids_local])

        if mo_coeff is None:
            buf = cupy.empty(MIN_BLK_SIZE * nao)
            dm_mask_buf = cupy.empty(nao*nao)
        else:
            mo_coeff = cupy.asarray(mo_coeff[:,mo_occ>0], order='C')
            mo_coeff *= mo_occ[mo_occ>0]**.5
            nocc = mo_coeff.shape[1]
            mo_buf = cupy.empty(nao*nocc)
            buf = cupy.empty(MIN_BLK_SIZE * max(2*nocc, nao))

        p0 = p1 = 0
        for ao_mask, idx, weight, _ in ni.block_loop(
                _sorted_mol, grids, nao, ao_deriv, max_memory=None,
                grid_range=(grid_start, grid_end)):
            p0, p1 = p1, p1 + weight.size
            nao_sub = len(idx)
            #TODO: If AO is sparse enough, use density matrix to calculate rho
            if mo_coeff is None:
                dm_mask = dm_mask_buf[:nao_sub**2].reshape(nao_sub,nao_sub)
                dm_mask = take_last2d(dm, idx, out=dm_mask)
                rho_tot[:,p0:p1] = eval_rho(_sorted_mol, ao_mask, dm_mask,
                                            xctype=xctype, hermi=hermi,
                                            with_lapl=with_lapl, buf=buf)
            else:
                assert hermi == 1
                cpos = mo_buf[:nao_sub*nocc].reshape(nao_sub,nocc)
                cpos = cupy.take(mo_coeff, idx, axis=0, out=cpos)
                rho_tot[:,p0:p1] = _eval_rho2(ao_mask, cpos, xctype, with_lapl, buf=buf)
        t0 = log.timer_debug1(f'eval rho on Device {device_id}', *t0)
        dm_mask_buf = mo_buf = mo_coeff = None

        weights = cupy.asarray(grids.weights[grid_start:grid_end])
        excsum = 0.0
        den = rho_tot[0] * weights
        nelec = float(den.sum())
        # libxc calls are still running on default stream
        if xctype != 'HF':
            exc, vxc = ni.eval_xc_eff(xc_code, rho_tot, deriv=1, xctype=xctype, spin=0)[:2]
            vxc = cupy.asarray(vxc, order='C')
            exc = cupy.asarray(exc, order='C')
            excsum = float(cupy.dot(den, exc).get())
            wv = vxc
            wv *= weights
            if xctype == 'GGA':
                wv[0] *= .5
            if xctype == 'MGGA':
                wv[[0,4]] *= .5
        exc = den = vxc = rho_tot = weights = None
        t0 = log.timer_debug1(f'eval vxc on Device {device_id}', *t0)

        vmat = cupy.zeros((nao, nao))
        if xc_ao_contraction_emulation_mode != XCAOContractionEmulationMode.FULL_DOUBLE:
            ozaki2_moduli = xc_ao_contraction_emulation_mode.value
            workspace, workspace_nbytes = allocate_xc_fock_emulation_workspace(xctype, ozaki2_moduli, MIN_BLK_SIZE, nao, ngrids_local)
            stream = cupy.cuda.get_current_stream()

            if xctype == 'LDA':
                raise NotImplementedError('LDA is not supported for XC AO contraction emulation')
            elif xctype == 'GGA':
                p0 = p1 = 0
                for ao_mask, idx, weight, _ in ni.block_loop(
                        _sorted_mol, grids, nao, ao_deriv, max_memory=None,
                        grid_range=(grid_start, grid_end)):
                    p1 = p0 + weight.size
                    nao_sub = len(idx)
                    ngrids_block = int(weight.size)
                    idx = cupy.asarray(idx, dtype=cupy.int32)
                    assert vmat.dtype == cupy.float64 and vmat.shape == (nao, nao) and vmat.flags.c_contiguous
                    assert wv.dtype == cupy.float64 and wv.shape == (4, ngrids_local) and wv.flags.c_contiguous
                    assert workspace.dtype == cupy.uint8 and workspace.flags.c_contiguous
                    assert ao_mask.dtype == cupy.float64 and ao_mask.shape == (4, nao_sub, ngrids_block) and ao_mask.flags.c_contiguous
                    assert idx.dtype == cupy.int32 and idx.shape == (nao_sub,) and idx.flags.c_contiguous

                    err = libgdft.GDFTcontract_rho4_to_fock_emulated(
                        ctypes.cast(vmat.data.ptr, ctypes.c_void_p),
                        ctypes.cast(ao_mask.data.ptr, ctypes.c_void_p),
                        ctypes.cast(wv.data.ptr + p0 * 8, ctypes.c_void_p),
                        ctypes.cast(idx.data.ptr, ctypes.c_void_p),
                        ctypes.c_int(nao),
                        ctypes.c_int(ngrids_local),
                        ctypes.c_int(nao_sub),
                        ctypes.c_int(ngrids_block),
                        ctypes.c_int(ozaki2_moduli),
                        ctypes.cast(stream.ptr, ctypes.c_void_p),
                        ctypes.cast(workspace.data.ptr, ctypes.c_void_p),
                        ctypes.c_size_t(workspace_nbytes),
                    )
                    if err != 0:
                        raise RuntimeError('CUDA Error in GDFTcontract_rho4_to_fock_emulated')
                    p0 = p1
                assert p0 == ngrids_local

            elif xctype == 'NLC':
                raise NotImplementedError('NLC')
            elif xctype == 'MGGA':
                p0 = p1 = 0
                for ao_mask, idx, weight, _ in ni.block_loop(
                        _sorted_mol, grids, nao, ao_deriv, max_memory=None,
                        grid_range=(grid_start, grid_end)):
                    p1 = p0 + weight.size
                    nao_sub = len(idx)
                    ngrids_block = int(weight.size)
                    idx = cupy.asarray(idx, dtype=cupy.int32)
                    assert vmat.dtype == cupy.float64 and vmat.shape == (nao, nao) and vmat.flags.c_contiguous
                    assert wv.dtype == cupy.float64 and wv.shape == (5, ngrids_local) and wv.flags.c_contiguous
                    assert workspace.dtype == cupy.uint8 and workspace.flags.c_contiguous
                    assert ao_mask.dtype == cupy.float64 and ao_mask.shape == (4, nao_sub, ngrids_block) and ao_mask.flags.c_contiguous
                    assert idx.dtype == cupy.int32 and idx.shape == (nao_sub,) and idx.flags.c_contiguous

                    err = libgdft.GDFTcontract_rho4_to_fock_emulated(
                        ctypes.cast(vmat.data.ptr, ctypes.c_void_p),
                        ctypes.cast(ao_mask.data.ptr, ctypes.c_void_p),
                        ctypes.cast(wv.data.ptr + p0 * 8, ctypes.c_void_p),
                        ctypes.cast(idx.data.ptr, ctypes.c_void_p),
                        ctypes.c_int(nao),
                        ctypes.c_int(ngrids_local),
                        ctypes.c_int(nao_sub),
                        ctypes.c_int(ngrids_block),
                        ctypes.c_int(ozaki2_moduli),
                        ctypes.cast(stream.ptr, ctypes.c_void_p),
                        ctypes.cast(workspace.data.ptr, ctypes.c_void_p),
                        ctypes.c_size_t(workspace_nbytes),
                    )
                    if err != 0:
                        raise RuntimeError('CUDA Error in GDFTcontract_rho4_to_fock_emulated')
                    err = libgdft.GDFTcontract_tau_to_fock_emulated(
                        ctypes.cast(vmat.data.ptr, ctypes.c_void_p),
                        ctypes.cast(ao_mask.data.ptr, ctypes.c_void_p),
                        ctypes.cast(wv[4].data.ptr + p0 * 8, ctypes.c_void_p),
                        ctypes.cast(idx.data.ptr, ctypes.c_void_p),
                        ctypes.c_int(nao),
                        ctypes.c_int(nao_sub),
                        ctypes.c_int(ngrids_block),
                        ctypes.c_int(ozaki2_moduli),
                        ctypes.cast(stream.ptr, ctypes.c_void_p),
                        ctypes.cast(workspace.data.ptr, ctypes.c_void_p),
                        ctypes.c_size_t(workspace_nbytes),
                    )
                    if err != 0:
                        raise RuntimeError('CUDA Error in GDFTcontract_tau_to_fock_emulated')
                    p0 = p1
                assert p0 == ngrids_local

            elif xctype == 'HF':
                pass
            else:
                raise NotImplementedError(f'numint.nr_rks for functional {xc_code}')
        else:
            vtmp_buf = cupy.empty(nao*nao)
            p0 = p1 = 0
            for ao_mask, idx, weight, _ in ni.block_loop(
                    _sorted_mol, grids, nao, ao_deriv, max_memory=None,
                    grid_range=(grid_start, grid_end)):
                p1 = p0 + weight.size
                nao_sub = len(idx)
                vtmp = cupy.ndarray((nao_sub, nao_sub), memptr=vtmp_buf.data)
                if xctype == 'LDA':
                    aow = _scale_ao(ao_mask, wv[0,p0:p1], out=buf)
                    add_sparse(vmat, ao_mask.dot(aow.T, out=vtmp), idx)
                elif xctype == 'GGA':
                    aow = _scale_ao(ao_mask, wv[:,p0:p1], out=buf)
                    add_sparse(vmat, ao_mask[0].dot(aow.T, out=vtmp), idx)
                elif xctype == 'NLC':
                    raise NotImplementedError('NLC')
                elif xctype == 'MGGA':
                    vtmp = _tau_dot(ao_mask, ao_mask, wv[4,p0:p1], buf=buf, out=vtmp)
                    aow = _scale_ao(ao_mask, wv[:4,p0:p1], out=buf)
                    vtmp = contract('ig,jg->ij', ao_mask[0], aow, beta=1., out=vtmp)
                    add_sparse(vmat, vtmp, idx)
                elif xctype == 'HF':
                    pass
                else:
                    raise NotImplementedError(f'numint.nr_rks for functional {xc_code}')
                p0 = p1
        t0 = log.timer_debug1(f'eval integration on {device_id}', *t0)
    return vmat, nelec, excsum


def nr_rks(ni, mol, grids, xc_code, dms, relativity=0, hermi=1,
           max_memory=2000, verbose=None, xc_ao_contraction_emulation_mode=None):
    log = logger.new_logger(mol, verbose)
    t0 = log.init_timer()

    if xc_ao_contraction_emulation_mode is None:
        xc_ao_contraction_emulation_mode = XCAOContractionEmulationMode.FULL_DOUBLE
        if ni.mixed_precision and __config__.BACKEND == 'cuda':
            xc_ao_contraction_emulation_mode = XCAOContractionEmulationMode.OZAKI2_CONSERVATIVE

    xctype = ni._xc_type(xc_code)
    opt = getattr(ni, 'gdftopt', None)
    if opt is None:
        ni.build(mol, grids.coords)
        opt = ni.gdftopt
    mo_coeff = getattr(dms, 'mo_coeff', None)
    mo_occ = getattr(dms,'mo_occ', None)

    if mo_coeff is not None:
        mo_coeff = opt.sort_orbitals(mo_coeff, axis=[0])
    else:
        assert dms.ndim == 2
        dms = cupy.asarray(dms)
        dms = opt.sort_orbitals(dms, axis=[0,1])

    release_gpu_stack()
    cupy.cuda.get_current_stream().synchronize()
    futures = []
    with ThreadPoolExecutor(max_workers=num_devices) as executor:
        for device_id in range(num_devices):
            future = executor.submit(
                _nr_rks_task,
                ni, mol, grids, xc_code, dms, mo_coeff, mo_occ,
                verbose=log.verbose, device_id=device_id, hermi=hermi,
                xc_ao_contraction_emulation_mode=xc_ao_contraction_emulation_mode)
            futures.append(future)
    dms = mo_coeff = mo_occ = None
    vmat_dist = []
    nelec_dist = []
    excsum_dist = []
    for future in futures:
        v, n, e = future.result()
        vmat_dist.append(v)
        nelec_dist.append(n)
        excsum_dist.append(e)
    vmat = reduce_to_device(vmat_dist, inplace=True)
    vmat_dist = None
    vmat = opt.unsort_orbitals(vmat, axis=[0,1])
    nelec = sum(nelec_dist)
    excsum = sum(excsum_dist)

    if xctype != 'LDA':
        transpose_sum(vmat)

    if FREE_CUPY_CACHE:
        cupy.get_default_memory_pool().free_all_blocks()

    t0 = log.timer_debug1('nr_rks', *t0)
    return nelec, excsum, vmat

def eval_rho_group(mol, ao_group, mo_coeff_group, mo_occ,
                   non0tab=None, xctype='LDA',
                   with_lapl=False, verbose=None, out=None):
    groups = len(ao_group)
    xctype = xctype.upper()
    if xctype == 'LDA' or xctype == 'HF':
        ngrids_group = []
        for ao in ao_group:
            _, ngrids = ao.shape
            ngrids_group.append(ngrids)
    else:
        ngrids_group = []
        for ao in ao_group:
            _, ngrids = ao[0].shape
            ngrids_group.append(ngrids)

    shls_slice = (0, mol.nbas)
    ao_loc = mol.ao_loc_nr()

    cpos_group = []
    for groups_idx in range(groups):
        cpos = (mo_coeff_group[groups_idx] * mo_occ**0.5)[:,mo_occ>0]
        cpos_group.append(cpos)
    if xctype == 'LDA' or xctype == 'HF':
        c0_group = grouped_gemm(cpos_group, ao_group)
        rho_group = []
        for c0 in c0_group:
            rho = _contract_rho(c0, c0)
            rho_group.append(rho)
    elif xctype in ('GGA', 'NLC'):
        c0_group = []
        cpos_group4 = []
        ao_group4 = []
        for ao, cpos in zip(ao_group, cpos_group):
            for i in range(4):
                cpos_group4.append(cpos)
                ao_group4.append(ao[i])
        c0_group = grouped_gemm(cpos_group4, ao_group4)

        rho_group = []
        for groups_idx in range(groups):
            rho = cupy.empty((4, ngrids_group[groups_idx]))
            c0 = c0_group[4*groups_idx:4*(groups_idx+1)]
            _contract_rho(c0[0], c0[0], rho=rho[0])
            for i in range(1, 4):
                _contract_rho(c0[0], c0[i], rho=rho[i])
            rho[1:] *= 2
            rho_group.append(rho)
    else: # meta-GGA
        assert not with_lapl
        c0_group = []
        cpos_group4 = []
        ao_group4 = []
        for ao, cpos in zip(ao_group, cpos_group):
            for i in range(4):
                cpos_group4.append(cpos)
                ao_group4.append(ao[i])
        c0_group = grouped_gemm(cpos_group4, ao_group4)

        rho_group = []
        for groups_idx in range(groups):
            ngrids = ngrids_group[groups_idx]
            c0 = c0_group[4*groups_idx:4*(groups_idx+1)]
            if with_lapl:
                rho = cupy.empty((6, ngrids))
                tau_idx = 5
            else:
                rho = cupy.empty((5, ngrids))
                tau_idx = 4
            _contract_rho(c0[0], c0[0], rho=rho[0])
            rho[tau_idx] = 0
            for i in range(1, 4):
                _contract_rho(c0[0], c0[i], rho[i])
                rho[tau_idx] += _contract_rho(c0[i], c0[i])

            if with_lapl:
                ao = ao_group[groups_idx]
                if ao.shape[0] > 4:
                    XX, YY, ZZ = 4, 7, 9
                    ao2 = ao[XX] + ao[YY] + ao[ZZ]
                    c1 = _dot_ao_dm(mol, ao2, cpos, non0tab, shls_slice, ao_loc)
                    rho[4] = _contract_rho(c0[0], c1)
                    rho[4] += rho[5]
                    rho[4] *= 2
                else:
                    rho[4] = 0
            rho[1:4] *= 2
            rho[tau_idx] *= .5
            rho_group.append(rho)
    return rho_group

def nr_rks_group(ni, mol, grids, xc_code, dms, relativity=0, hermi=1,
           max_memory=2000, verbose=None):
    '''LDA/GGA/MGGA RKS quadrature using grouped matrix products.

    Accept a single DM (optionally tagged with MO metadata), or an untagged DM batch.
    '''
    log = logger.new_logger(mol, verbose)
    xctype = ni._xc_type(xc_code)
    opt = getattr(ni, 'gdftopt', None)
    if opt is None:
        ni.build(mol, grids.coords)
        opt = ni.gdftopt

    mo_coeff = getattr(dms, 'mo_coeff', None)
    mo_occ = getattr(dms,'mo_occ', None)

    _sorted_mol = opt._sorted_mol
    mol = None

    if mo_coeff is not None:
        nao = nao0 = mo_coeff.shape[0]
        mo_coeff = opt.sort_orbitals(mo_coeff, axis=[0])
        dm_shape = dms.shape
        nset = 1
    else:
        nao = nao0 = dms.shape[-1]
        dms = cupy.asarray(dms)
        dm_shape = dms.shape
        dms = opt.sort_orbitals(dms.reshape(-1,nao0,nao0), axis=[1,2])
        nset = len(dms)

    nelec = cupy.zeros(nset)
    excsum = cupy.zeros(nset)
    vmat = cupy.zeros((nset, nao, nao))

    release_gpu_stack()
    if xctype == 'LDA':
        ao_deriv = 0
    else:
        ao_deriv = 1
    ngrids = grids.weights.size
    if xctype == 'LDA':
        rho_tot = cupy.empty([nset,1,ngrids])
    elif xctype == 'GGA':
        rho_tot = cupy.empty([nset,4,ngrids])
    else:
        rho_tot = cupy.empty([nset,5,ngrids])
    p0 = p1 = 0
    t1 = t0 = log.init_timer()
    for ao_mask, idx, weight, _ in ni.block_loop(_sorted_mol, grids, nao, ao_deriv,
                                                 max_memory=max_memory):
        p1 = p0 + weight.size
        for i in range(nset):
            if mo_coeff is None:
                rho_tot[i,:,p0:p1] = eval_rho(
                    _sorted_mol, ao_mask, dms[i][idx[:,None],idx],
                    xctype=xctype, hermi=hermi)
            else:
                assert hermi == 1
                mo_coeff_mask = mo_coeff[idx,:]
                rho_tot[i,:,p0:p1] = eval_rho2(_sorted_mol, ao_mask, mo_coeff_mask,
                                               mo_occ, None, xctype)
        p0 = p1
        t1 = log.timer_debug2('eval rho slice', *t1)
    t0 = log.timer_debug1('eval rho', *t0)

    wv = []
    for i in range(nset):
        exc, vxc = ni.eval_xc_eff(xc_code, rho_tot[i], deriv=1, xctype=xctype, spin=0)[:2]
        vxc = cupy.asarray(vxc, order='C')
        exc = cupy.asarray(exc, order='C')
        den = rho_tot[i][0] * grids.weights
        nelec[i] = den.sum()
        excsum[i] = cupy.sum(den * exc)
        wv.append(vxc * grids.weights)
        if xctype == 'GGA':
            wv[i][0] *= .5
        if xctype == 'MGGA':
            wv[i][[0,4]] *= .5
    t0 = log.timer_debug1('eval vxc', *t0)

    t1 = t0
    p0 = p1 = 0
    for ao_mask_group, idx_group, weight_group, _ in _grouped_block_loop(
            ni, _sorted_mol, grids, nao, ao_deriv):
        p0_raw = p0
        for i in range(nset):
            p0 = p0_raw
            if xctype == 'LDA':
                aow_group = []
                for weight, ao_mask in zip(weight_group, ao_mask_group):
                    p1 = p0 + weight.size
                    aow = _scale_ao(ao_mask, wv[i][0,p0:p1])
                    p0 = p1
                    aow_group.append(aow)
                dot_res_group = grouped_dot(ao_mask_group, aow_group)
                for dot_res, idx in zip(dot_res_group, idx_group):
                    add_sparse(vmat[i], dot_res, idx)
            elif xctype == 'GGA':
                aow_group = []
                ao0_mask_group = []
                for weight, ao_mask in zip(weight_group, ao_mask_group):
                    p1 = p0 + weight.size
                    aow = _scale_ao(ao_mask, wv[i][:,p0:p1])
                    p0 = p1
                    aow_group.append(aow)
                    ao0_mask_group.append(ao_mask[0])
                vmat_group = grouped_dot(ao0_mask_group, aow_group)
                for vmat_tmp, idx in zip(vmat_group, idx_group):
                    add_sparse(vmat[i], vmat_tmp, idx)
            elif xctype == 'NLC':
                raise NotImplementedError('NLC')
            elif xctype == 'MGGA':
                aow_group = []
                ao0_mask_group = []
                p0_tmp = p0
                for weight, ao_mask in zip(weight_group, ao_mask_group):
                    p1 = p0 + weight.size
                    aow = _scale_ao(ao_mask, wv[i][:4,p0:p1])
                    p0 = p1
                    aow_group.append(aow)
                    ao0_mask_group.append(ao_mask[0])
                vmat_group = grouped_dot(ao0_mask_group, aow_group)
                p0 = p0_tmp
                for weight, vmat_tmp, ao_mask, idx in zip(weight_group, vmat_group, ao_mask_group, idx_group):
                    p1 = p0 + weight.size
                    vmat_tmp += _tau_dot(ao_mask, ao_mask, wv[i][4,p0:p1])
                    add_sparse(vmat[i], vmat_tmp, idx)
                    p0 = p1
            elif xctype == 'HF':
                pass
            else:
                raise NotImplementedError(f'numint.nr_rks for functional {xc_code}')
        t1 = log.timer_debug2('integration', *t1)
    t0 = log.timer_debug1('vxc integration', *t0)
    vmat = opt.unsort_orbitals(vmat, axis=[1,2])

    if xctype != 'LDA':
        transpose_sum(vmat)

    if FREE_CUPY_CACHE:
        dms = None
        cupy.get_default_memory_pool().free_all_blocks()

    if len(dm_shape) == 2:
        nelec = nelec[0]
        excsum = excsum[0]
        vmat = vmat[0]

    return nelec, excsum, vmat

def _nr_uks_task(ni, mol, grids, xc_code, dms, mo_coeff, mo_occ,
                verbose=None, with_lapl=False, device_id=0, hermi=1,
                xc_ao_contraction_emulation_mode=XCAOContractionEmulationMode.FULL_DOUBLE):
    ''' nr_uks task on one device
    '''
    with cupy.cuda.Device(device_id):
        assert isinstance(xc_ao_contraction_emulation_mode, XCAOContractionEmulationMode)
        if dms is not None:
            dma, dmb = dms
            dma = cupy.asarray(dma)
            dmb = cupy.asarray(dmb)
        if mo_coeff is not None: mo_coeff = cupy.asarray(mo_coeff)
        if mo_occ is not None: mo_occ = cupy.asarray(mo_occ)
        assert isinstance(verbose, int)
        log = logger.new_logger(mol, verbose)
        t0 = log.init_timer()
        xctype = ni._xc_type(xc_code)
        opt = ni.gdftopt
        _sorted_mol = opt._sorted_mol
        nao = _sorted_mol.nao

        nset = dma.shape[0]
        if xctype in ['LDA', 'HF']:
            ao_deriv = 0
        else:
            ao_deriv = 1

        ngrids_glob = grids.coords.shape[0]
        grid_start, grid_end = gen_grid_range(ngrids_glob, device_id)
        ngrids_local = grid_end - grid_start

        log.debug(f"{ngrids_local} grids on Device {device_id}")
        if ngrids_local <= 0:
            return np.zeros((2,1)), np.zeros(1), cupy.zeros((2, nset, nao, nao))

        weights = cupy.empty([ngrids_local])
        if xctype == 'LDA':
            rho_tot = cupy.empty([2, nset, 1, ngrids_local])
        elif xctype == 'GGA':
            rho_tot = cupy.empty([2, nset, 4, ngrids_local])
        else:
            rho_tot = cupy.empty([2, nset, 5, ngrids_local])

        if mo_coeff is None:
            buf = cupy.empty(MIN_BLK_SIZE * nao)
            dm_mask_buf = cupy.empty(nao*nao)
        else:
            mo_coeff_alpha = cupy.asarray(mo_coeff[0][:, mo_occ[0]>0], order='C')
            mo_coeff_beta = cupy.asarray(mo_coeff[1][:, mo_occ[1]>0], order='C')
            mo_coeff_alpha *= mo_occ[0, mo_occ[0]>0]**.5
            mo_coeff_beta *= mo_occ[1, mo_occ[1]>0]**.5
            nocc_alpha = mo_coeff_alpha.shape[1]
            nocc_beta = mo_coeff_beta.shape[1]
            mo_buf = cupy.empty(nao*max(nocc_alpha, nocc_beta))
            buf= cupy.empty(MIN_BLK_SIZE * max(2*nocc_alpha, 2*nocc_beta, nao))

        p0 = p1 = 0
        for ao_mask, idx, weight, _ in ni.block_loop(_sorted_mol, grids, nao, ao_deriv,
                                                     max_memory=None,
                                                     grid_range=(grid_start, grid_end)):
            p0, p1 = p1, p1 + weight.size
            nao_sub = len(idx)
            for i in range(nset):
                t0 = log.init_timer()
                if mo_coeff is None:
                    dm_mask = dm_mask_buf[:nao_sub**2].reshape(nao_sub,nao_sub)
                    dm_mask = take_last2d(dma[i], idx, out=dm_mask)
                    rho_tot[0, i, :, p0:p1] = eval_rho(_sorted_mol, ao_mask, dm_mask,
                                     xctype=xctype, hermi=hermi,
                                     with_lapl=with_lapl, buf=buf)
                    dm_mask = take_last2d(dmb[i], idx, out=dm_mask)
                    rho_tot[1, i, :, p0:p1] = eval_rho(_sorted_mol, ao_mask, dm_mask,
                                     xctype=xctype, hermi=hermi,
                                     with_lapl=with_lapl, buf=buf)
                else:
                    assert hermi == 1
                    cpos_alpha = cupy.ndarray((nao_sub, nocc_alpha) , memptr=mo_buf.data)
                    cpos_alpha = cupy.take(mo_coeff_alpha, idx, axis=0, out=cpos_alpha)
                    _eval_rho2(ao_mask, cpos_alpha, xctype, with_lapl, buf=buf, rho=rho_tot[0, i, :, p0:p1])
                    cpos_beta = cupy.ndarray((nao_sub, nocc_beta) , memptr=mo_buf.data)
                    cpos_beta = cupy.take(mo_coeff_beta, idx, axis=0, out=cpos_beta)
                    _eval_rho2(ao_mask, cpos_beta, xctype, with_lapl, buf=buf, rho=rho_tot[1, i, :, p0:p1])
        t0 = log.timer_debug1(f'eval rho on Device {device_id}', *t0)
        dm_mask_buf = mo_buf = mo_coeff = None
        weights = cupy.asarray(grids.weights[grid_start:grid_end])
        nelec = rho_tot[:,:,0].dot(weights).get() # 'sng,g->sn'
        exc = cupy.empty((nset, ngrids_local))
        if xctype == 'LDA':
            vxc = cupy.zeros((nset, 2, 1,  ngrids_local))
        elif xctype == 'GGA':
            vxc = cupy.zeros((nset, 2, 4, ngrids_local))
        else:
            vxc = cupy.zeros((nset, 2, 5, ngrids_local))
        if xctype != 'HF':
            for i in range(nset):
                exc[i], vxc[i] = ni.eval_xc_eff(xc_code, rho_tot[:,i,:,:],
                                                deriv=1, xctype=xctype, spin=1)[:2]
            excsum = cupy.einsum('ijg,g,jg->j', rho_tot[:,:,0], weights, exc).get()
            wv = vxc * weights
            if xctype == 'GGA':
                wv[:,:,0] *= .5
            if xctype == 'MGGA':
                wv[:,:,[0,4]] *= .5
        else:
            excsum = np.zeros(nset)
        exc = vxc = rho_tot = weights = None
        t0 = log.timer_debug1(f'eval vxc on Device {device_id}', *t0)
        vmata = cupy.zeros((nset, nao, nao))
        vmatb = cupy.zeros((nset, nao, nao))
        if xc_ao_contraction_emulation_mode != XCAOContractionEmulationMode.FULL_DOUBLE:
            ozaki2_moduli = xc_ao_contraction_emulation_mode.value
            workspace, workspace_nbytes = allocate_xc_fock_emulation_workspace(xctype, ozaki2_moduli, MIN_BLK_SIZE, nao, ngrids_local)
            stream = cupy.cuda.get_current_stream()

            if xctype == 'LDA':
                raise NotImplementedError('LDA is not supported for XC AO contraction emulation')
            elif xctype == 'GGA':
                p0 = p1 = 0
                for ao_mask, idx, weight, _ in ni.block_loop(
                        _sorted_mol, grids, nao, ao_deriv, max_memory=None,
                        grid_range=(grid_start, grid_end)):
                    p1 = p0 + weight.size
                    nao_sub = len(idx)
                    ngrids_block = int(weight.size)
                    idx = cupy.asarray(idx, dtype=cupy.int32)

                    assert workspace.dtype == cupy.uint8 and workspace.flags.c_contiguous
                    assert ao_mask.dtype == cupy.float64 and ao_mask.shape == (4, nao_sub, ngrids_block) and ao_mask.flags.c_contiguous
                    assert idx.dtype == cupy.int32 and idx.shape == (nao_sub,) and idx.flags.c_contiguous

                    for i_set in range(nset):
                        assert vmata[i_set].dtype == cupy.float64 and vmata[i_set].shape == (nao, nao) and vmata[i_set].flags.c_contiguous
                        assert wv[i_set, 0].dtype == cupy.float64 and wv[i_set, 0].shape == (4, ngrids_local) and wv[i_set, 0].flags.c_contiguous
                        err = libgdft.GDFTcontract_rho4_to_fock_emulated(
                            ctypes.cast(vmata[i_set].data.ptr, ctypes.c_void_p),
                            ctypes.cast(ao_mask.data.ptr, ctypes.c_void_p),
                            ctypes.cast(wv[i_set, 0].data.ptr + p0 * 8, ctypes.c_void_p),
                            ctypes.cast(idx.data.ptr, ctypes.c_void_p),
                            ctypes.c_int(nao),
                            ctypes.c_int(ngrids_local),
                            ctypes.c_int(nao_sub),
                            ctypes.c_int(ngrids_block),
                            ctypes.c_int(ozaki2_moduli),
                            ctypes.cast(stream.ptr, ctypes.c_void_p),
                            ctypes.cast(workspace.data.ptr, ctypes.c_void_p),
                            ctypes.c_size_t(workspace_nbytes),
                        )
                        if err != 0:
                            raise RuntimeError('CUDA Error in GDFTcontract_rho4_to_fock_emulated')

                        assert vmatb[i_set].dtype == cupy.float64 and vmatb[i_set].shape == (nao, nao) and vmatb[i_set].flags.c_contiguous
                        assert wv[i_set, 1].dtype == cupy.float64 and wv[i_set, 1].shape == (4, ngrids_local) and wv[i_set, 1].flags.c_contiguous
                        err = libgdft.GDFTcontract_rho4_to_fock_emulated(
                            ctypes.cast(vmatb[i_set].data.ptr, ctypes.c_void_p),
                            ctypes.cast(ao_mask.data.ptr, ctypes.c_void_p),
                            ctypes.cast(wv[i_set, 1].data.ptr + p0 * 8, ctypes.c_void_p),
                            ctypes.cast(idx.data.ptr, ctypes.c_void_p),
                            ctypes.c_int(nao),
                            ctypes.c_int(ngrids_local),
                            ctypes.c_int(nao_sub),
                            ctypes.c_int(ngrids_block),
                            ctypes.c_int(ozaki2_moduli),
                            ctypes.cast(stream.ptr, ctypes.c_void_p),
                            ctypes.cast(workspace.data.ptr, ctypes.c_void_p),
                            ctypes.c_size_t(workspace_nbytes),
                        )
                        if err != 0:
                            raise RuntimeError('CUDA Error in GDFTcontract_rho4_to_fock_emulated')
                    p0 = p1
                assert p0 == ngrids_local

            elif xctype == 'NLC':
                raise NotImplementedError('NLC')
            elif xctype == 'MGGA':
                p0 = p1 = 0
                for ao_mask, idx, weight, _ in ni.block_loop(
                        _sorted_mol, grids, nao, ao_deriv, max_memory=None,
                        grid_range=(grid_start, grid_end)):
                    p1 = p0 + weight.size
                    nao_sub = len(idx)
                    ngrids_block = int(weight.size)
                    idx = cupy.asarray(idx, dtype=cupy.int32)

                    assert workspace.dtype == cupy.uint8 and workspace.flags.c_contiguous
                    assert ao_mask.dtype == cupy.float64 and ao_mask.shape == (4, nao_sub, ngrids_block) and ao_mask.flags.c_contiguous
                    assert idx.dtype == cupy.int32 and idx.shape == (nao_sub,) and idx.flags.c_contiguous

                    for i_set in range(nset):
                        assert vmata[i_set].dtype == cupy.float64 and vmata[i_set].shape == (nao, nao) and vmata[i_set].flags.c_contiguous
                        assert wv[i_set, 0].dtype == cupy.float64 and wv[i_set, 0].shape == (5, ngrids_local) and wv[i_set, 0].flags.c_contiguous
                        err = libgdft.GDFTcontract_rho4_to_fock_emulated(
                            ctypes.cast(vmata[i_set].data.ptr, ctypes.c_void_p),
                            ctypes.cast(ao_mask.data.ptr, ctypes.c_void_p),
                            ctypes.cast(wv[i_set, 0].data.ptr + p0 * 8, ctypes.c_void_p),
                            ctypes.cast(idx.data.ptr, ctypes.c_void_p),
                            ctypes.c_int(nao),
                            ctypes.c_int(ngrids_local),
                            ctypes.c_int(nao_sub),
                            ctypes.c_int(ngrids_block),
                            ctypes.c_int(ozaki2_moduli),
                            ctypes.cast(stream.ptr, ctypes.c_void_p),
                            ctypes.cast(workspace.data.ptr, ctypes.c_void_p),
                            ctypes.c_size_t(workspace_nbytes),
                        )
                        if err != 0:
                            raise RuntimeError('CUDA Error in GDFTcontract_rho4_to_fock_emulated')

                        err = libgdft.GDFTcontract_tau_to_fock_emulated(
                            ctypes.cast(vmata[i_set].data.ptr, ctypes.c_void_p),
                            ctypes.cast(ao_mask.data.ptr, ctypes.c_void_p),
                            ctypes.cast(wv[i_set, 0, 4].data.ptr + p0 * 8, ctypes.c_void_p),
                            ctypes.cast(idx.data.ptr, ctypes.c_void_p),
                            ctypes.c_int(nao),
                            ctypes.c_int(nao_sub),
                            ctypes.c_int(ngrids_block),
                            ctypes.c_int(ozaki2_moduli),
                            ctypes.cast(stream.ptr, ctypes.c_void_p),
                            ctypes.cast(workspace.data.ptr, ctypes.c_void_p),
                            ctypes.c_size_t(workspace_nbytes),
                        )
                        if err != 0:
                            raise RuntimeError('CUDA Error in GDFTcontract_tau_to_fock_emulated')

                        assert vmatb[i_set].dtype == cupy.float64 and vmatb[i_set].shape == (nao, nao) and vmatb[i_set].flags.c_contiguous
                        assert wv[i_set, 1].dtype == cupy.float64 and wv[i_set, 1].shape == (5, ngrids_local) and wv[i_set, 1].flags.c_contiguous
                        err = libgdft.GDFTcontract_rho4_to_fock_emulated(
                            ctypes.cast(vmatb[i_set].data.ptr, ctypes.c_void_p),
                            ctypes.cast(ao_mask.data.ptr, ctypes.c_void_p),
                            ctypes.cast(wv[i_set, 1].data.ptr + p0 * 8, ctypes.c_void_p),
                            ctypes.cast(idx.data.ptr, ctypes.c_void_p),
                            ctypes.c_int(nao),
                            ctypes.c_int(ngrids_local),
                            ctypes.c_int(nao_sub),
                            ctypes.c_int(ngrids_block),
                            ctypes.c_int(ozaki2_moduli),
                            ctypes.cast(stream.ptr, ctypes.c_void_p),
                            ctypes.cast(workspace.data.ptr, ctypes.c_void_p),
                            ctypes.c_size_t(workspace_nbytes),
                        )
                        if err != 0:
                            raise RuntimeError('CUDA Error in GDFTcontract_rho4_to_fock_emulated')

                        err = libgdft.GDFTcontract_tau_to_fock_emulated(
                            ctypes.cast(vmatb[i_set].data.ptr, ctypes.c_void_p),
                            ctypes.cast(ao_mask.data.ptr, ctypes.c_void_p),
                            ctypes.cast(wv[i_set, 1, 4].data.ptr + p0 * 8, ctypes.c_void_p),
                            ctypes.cast(idx.data.ptr, ctypes.c_void_p),
                            ctypes.c_int(nao),
                            ctypes.c_int(nao_sub),
                            ctypes.c_int(ngrids_block),
                            ctypes.c_int(ozaki2_moduli),
                            ctypes.cast(stream.ptr, ctypes.c_void_p),
                            ctypes.cast(workspace.data.ptr, ctypes.c_void_p),
                            ctypes.c_size_t(workspace_nbytes),
                        )
                        if err != 0:
                            raise RuntimeError('CUDA Error in GDFTcontract_tau_to_fock_emulated')
                    p0 = p1
                assert p0 == ngrids_local

            elif xctype == 'HF':
                pass
            else:
                raise NotImplementedError(f'numint.nr_uks for functional {xc_code}')
        else:
            vtmp_buf = cupy.empty(nao*nao)
            p0 = p1 = 0
            for ao_mask, idx, weight, _ in ni.block_loop(_sorted_mol, grids, nao, ao_deriv,
                                                         max_memory=None,
                                                         grid_range=(grid_start, grid_end)):
                p0, p1 = p1, p1 + weight.size
                nao_sub = len(idx)
                vtmp = cupy.ndarray((nao_sub, nao_sub), memptr=vtmp_buf.data)
                for i in range(nset):
                    if xctype == 'LDA':
                        aow_alpha = _scale_ao(ao_mask, wv[i,0,0,p0:p1], out=buf)
                        add_sparse(vmata[i], ao_mask.dot(aow_alpha.T, out=vtmp), idx)
                        aow_beta = _scale_ao(ao_mask, wv[i,1,0,p0:p1], out=buf)
                        add_sparse(vmatb[i], ao_mask.dot(aow_beta.T, out=vtmp), idx)
                    elif xctype == 'GGA':
                        aow_alpha = _scale_ao(ao_mask, wv[i,0,:,p0:p1], out=buf)
                        add_sparse(vmata[i], ao_mask[0].dot(aow_alpha.T, out=vtmp), idx)
                        aow_beta = _scale_ao(ao_mask, wv[i,1,:,p0:p1], out=buf)
                        add_sparse(vmatb[i], ao_mask[0].dot(aow_beta.T, out=vtmp), idx)
                    elif xctype == 'NLC':
                        raise NotImplementedError('NLC')
                    elif xctype == 'MGGA':
                        va = _tau_dot(ao_mask, ao_mask, wv[i,0,4, p0:p1], out=vtmp)
                        aow_alpha = _scale_ao(ao_mask[:4], wv[i,0,:4,p0:p1], out=buf)
                        va = contract('ig,jg->ij', ao_mask[0],aow_alpha, beta=1, out=va)
                        add_sparse(vmata[i], va, idx)
                        vb = _tau_dot(ao_mask, ao_mask, wv[i,1,4, p0:p1], out=vtmp)
                        aow_beta = _scale_ao(ao_mask[:4], wv[i,1,:4,p0:p1], out=buf)
                        vb = contract('ig,jg->ij', ao_mask[0],aow_beta, beta=1, out=vb)
                        add_sparse(vmatb[i], vb, idx)
                    elif xctype == 'HF':
                        pass
                    else:
                        raise NotImplementedError(f'numint.nr_uks for functional {xc_code}')
        t0 = log.timer_debug1(f'eval integration on {device_id}', *t0)
    return nelec, excsum, (vmata, vmatb)


def nr_uks(ni, mol, grids, xc_code, dms, relativity=0, hermi=1,
           max_memory=2000, verbose=None, xc_ao_contraction_emulation_mode=None):
    log = logger.new_logger(mol, verbose)
    t0 = log.init_timer()

    if xc_ao_contraction_emulation_mode is None:
        xc_ao_contraction_emulation_mode = XCAOContractionEmulationMode.FULL_DOUBLE
        if ni.mixed_precision and __config__.BACKEND == 'cuda':
            xc_ao_contraction_emulation_mode = XCAOContractionEmulationMode.OZAKI2_CONSERVATIVE

    xctype = ni._xc_type(xc_code)
    opt = getattr(ni, 'gdftopt', None)
    if opt is None:
        ni.build(mol, grids.coords)
        opt = ni.gdftopt

    mo_coeff = getattr(dms, 'mo_coeff', None)
    mo_occ = getattr(dms,'mo_occ', None)
    dma, dmb = dms
    dm_shape = dma.shape
    nao = dm_shape[-1]
    dma = cupy.asarray(dma).reshape(-1,nao,nao)
    dmb = cupy.asarray(dmb).reshape(-1,nao,nao)
    dma = opt.sort_orbitals(dma, axis=[1,2])
    dmb = opt.sort_orbitals(dmb, axis=[1,2])
    nset = len(dma)

    if mo_coeff is not None:
        mo_coeff = opt.sort_orbitals(mo_coeff, axis=[1])

    release_gpu_stack()
    cupy.cuda.get_current_stream().synchronize()
    futures = []
    with ThreadPoolExecutor(max_workers=num_devices) as executor:
        for device_id in range(num_devices):
            future = executor.submit(
                _nr_uks_task,
                ni, mol, grids, xc_code, (dma,dmb), mo_coeff, mo_occ,
                verbose=log.verbose, device_id=device_id, hermi=hermi,
                xc_ao_contraction_emulation_mode=xc_ao_contraction_emulation_mode)
            futures.append(future)

    dma = dmb = mo_coeff = mo_occ = None
    vmata_dist = []
    vmatb_dist = []
    nelec_dist = []
    excsum_dist = []
    for future in futures:
        n, e, v = future.result()
        vmata_dist.append(v[0])
        vmatb_dist.append(v[1])
        nelec_dist.append(n)
        excsum_dist.append(e)

    vmata = reduce_to_device(vmata_dist, inplace=True)
    vmatb = reduce_to_device(vmatb_dist, inplace=True)
    vmata = opt.unsort_orbitals(vmata, axis=[1,2])
    vmatb = opt.unsort_orbitals(vmatb, axis=[1,2])
    vmata_dist = vmatb_dist = None

    nelec = np.sum(nelec_dist, axis=0)
    excsum = np.sum(excsum_dist, axis=0)

    if xctype != 'LDA':
        for i in range(nset):
            vmata[i] = vmata[i] + vmata[i].T
            vmatb[i] = vmatb[i] + vmatb[i].T

    if FREE_CUPY_CACHE:
        cupy.get_default_memory_pool().free_all_blocks()

    if len(dm_shape) == 2:
        nelec = nelec.reshape(2)
        excsum = excsum[0]
        vmata = vmata[0]
        vmatb = vmatb[0]
    vmat = cupy.asarray([vmata, vmatb])
    t0 = log.timer_debug1('nr_uks', *t0)
    return nelec, excsum, vmat


def get_rho(ni, mol, dm, grids, max_memory=2000, verbose=None):
    opt = getattr(ni, 'gdftopt', None)
    if opt is None:
        ni.build(mol, grids.coords)
        opt = ni.gdftopt
    mol = None
    _sorted_mol = opt._sorted_mol
    log = logger.new_logger(opt.mol, verbose)

    mo_coeff = getattr(dm, 'mo_coeff', None)
    mo_occ = getattr(dm,'mo_occ', None)

    nao = _sorted_mol.nao
    assert dm.shape[-2:] == (nao, nao)
    if mo_coeff is not None:
        mo_coeff = opt.sort_orbitals(mo_coeff, axis=[0])
    else:
        assert dm.ndim == 2
        dm = cupy.asarray(dm)
        dm = opt.sort_orbitals(dm, axis=[0,1])

    ao_deriv = 0
    ngrids = grids.weights.size
    rho = cupy.zeros(ngrids)

    t1 = t0 = log.init_timer()
    p0 = p1 = 0
    for ao, idx, weight, _ in ni.block_loop(_sorted_mol, grids, nao, ao_deriv):
        p0, p1 = p1, p1 + weight.size
        if mo_coeff is None:
            dm_mask = dm[idx[:,None],idx]
            rho[p0:p1] = eval_rho(_sorted_mol, ao, dm_mask, xctype='LDA', hermi=1)
        else:
            mo_coeff_mask = mo_coeff[idx,:]
            rho[p0:p1] = eval_rho2(_sorted_mol, ao, mo_coeff_mask, mo_occ, None, 'LDA')
        t1 = log.timer_debug2('eval rho slice', *t1)
    assert p1 == ngrids
    t0 = log.timer_debug1('eval rho', *t0)

    if FREE_CUPY_CACHE:
        dm = mo_coeff = None
        cupy.get_default_memory_pool().free_all_blocks()
    return rho

def get_rho_naive(mol, dm, grids):
    # No cache, no sparsity, no reordering, no gpu acceleration, just use the most naive way, to get a correct rho result
    import pyscf
    ni = pyscf.dft.numint.NumInt()

    if dm.ndim == 2:
        dm = dm[None, :, :]
    nset = dm.shape[0]
    assert nset in (1, 2)
    assert dm.shape == (nset, mol.nao, mol.nao)
    if isinstance(dm, cupy.ndarray):
        dm = dm.get()
    dm = dm.copy() # Remove all attached fields like mo_coeff

    grids_coords = grids.coords
    assert grids_coords is not None
    ngrids = grids_coords.shape[0]
    if isinstance(grids_coords, cupy.ndarray):
        grids_coords = grids_coords.get()

    rho_tot = np.zeros([nset, ngrids])

    ngrids_per_batch = 4096
    for g0 in range(0, ngrids, ngrids_per_batch):
        g1 = min(g0 + ngrids_per_batch, ngrids)
        ao = ni.eval_ao(mol, grids_coords[g0:g1, :], deriv = 0)
        for i_dm in range(nset):
            rho_tot[i_dm, g0:g1] = np.einsum("gi,gj,ij->g", ao, ao, dm[i_dm])
    assert g1 == ngrids

    rho_tot = np.sum(rho_tot, axis = 0)
    return rho_tot

def get_rho_with_derivatives(ni, mol, dm, grids, xc = "r2scan", max_memory=2000, verbose=None):
    opt = getattr(ni, 'gdftopt', None)
    if opt is None:
        ni.build(mol, grids.coords)
        opt = ni.gdftopt
    mol = None
    _sorted_mol = opt._sorted_mol
    log = logger.new_logger(opt.mol, verbose)

    mo_coeff = getattr(dm, 'mo_coeff', None)
    mo_occ = getattr(dm,'mo_occ', None)

    nao = _sorted_mol.nao
    assert dm.shape[-2:] == (nao, nao)
    if mo_coeff is not None:
        if mo_coeff.ndim == 2:
            mo_coeff = mo_coeff[None, :, :]
            mo_occ = mo_occ[None, :]
        mo_coeff = opt.sort_orbitals(mo_coeff, axis=[1])
        nset = mo_coeff.shape[0]
    else:
        if dm.ndim == 2:
            dm = dm[None, :, :]
        dm = cupy.asarray(dm)
        dm = opt.sort_orbitals(dm, axis=[1,2])
        nset = dm.shape[0]

    xctype = ni._xc_type(xc)
    assert xctype in ['LDA', 'GGA', 'MGGA']

    if xctype == 'LDA':
        ao_deriv = 0
    else:
        ao_deriv = 1

    if xctype == 'LDA':
        rho_dim = 1
    elif xctype == 'GGA':
        rho_dim = 4
    else:
        rho_dim = 5

    ngrids = grids.coords.shape[0]
    rho_tot = cupy.zeros([nset, rho_dim, ngrids])

    t1 = t0 = log.init_timer()
    p0 = p1 = 0
    for ao, idx, weight, _ in ni.block_loop(_sorted_mol, grids, nao, ao_deriv):
        p0, p1 = p1, p1 + weight.size
        for i_dm in range(nset):
            if mo_coeff is None:
                dm_mask = dm[i_dm][idx[:,None],idx]
                rho_tot[i_dm, :, p0:p1] = eval_rho(_sorted_mol, ao, dm_mask, xctype=xctype, hermi=1)
            else:
                mo_coeff_mask = mo_coeff[i_dm][idx,:]
                rho_tot[i_dm, :, p0:p1] = eval_rho2(_sorted_mol, ao, mo_coeff_mask, mo_occ[i_dm], None, xctype)

        t1 = log.timer_debug2('eval rho slice', *t1)
    assert p1 == ngrids
    t0 = log.timer_debug1('eval rho', *t0)

    if FREE_CUPY_CACHE:
        dm = mo_coeff = None
        cupy.get_default_memory_pool().free_all_blocks()
    return rho_tot

def get_rho_with_derivatives_naive(mol, dm, grids, xc = "r2scan"):
    # No cache, no sparsity, no reordering, no gpu acceleration, just use the most naive way, to get a correct rho result
    import pyscf
    ni = pyscf.dft.numint.NumInt()
    xctype = ni._xc_type(xc)
    assert xctype in ['LDA', 'GGA', 'MGGA']

    if dm.ndim == 2:
        dm = dm[None, :, :]
    nset = dm.shape[0]
    assert nset in (1, 2)
    if isinstance(dm, cupy.ndarray):
        dm = dm.get()
    dm = dm.copy() # Remove all attached fields like mo_coeff

    grids_coords = grids.coords
    assert grids_coords is not None
    ngrids = grids_coords.shape[0]
    if isinstance(grids_coords, cupy.ndarray):
        grids_coords = grids_coords.get()

    if xctype == 'LDA':
        ao_deriv = 0
    else:
        ao_deriv = 1

    if xctype == 'LDA':
        rho_dim = 1
    elif xctype == 'GGA':
        rho_dim = 4
    else:
        rho_dim = 5
    rho_tot = np.zeros([nset, rho_dim, ngrids])

    ngrids_per_batch = 4096
    for g0 in range(0, ngrids, ngrids_per_batch):
        g1 = min(g0 + ngrids_per_batch, ngrids)
        ao = ni.eval_ao(mol, grids_coords[g0:g1, :], deriv = ao_deriv)
        for i_dm in range(nset):
            rho = ni.eval_rho(mol, ao, dm[i_dm], xctype = xctype, hermi = 1, with_lapl = False)
            rho_tot[i_dm, :, g0:g1] = rho
    assert g1 == ngrids

    return rho_tot

def _nr_rks_fxc_task(ni, mol, grids, xc_code, fxc, dms, mo1, occ_coeff,
                     verbose=None, hermi=1, device_id=0):
    with cupy.cuda.Device(device_id):
        if dms is not None: dms = cupy.asarray(dms)
        if mo1 is not None: mo1 = cupy.asarray(mo1)
        if occ_coeff is not None: occ_coeff = cupy.asarray(occ_coeff)
        if fxc is not None: fxc = cupy.asarray(fxc)
        assert isinstance(verbose, int)
        log = logger.new_logger(mol, verbose)
        xctype = ni._xc_type(xc_code)
        opt = getattr(ni, 'gdftopt', None)

        _sorted_mol = opt.mol
        nao = dms.shape[-1]
        dms = cupy.asarray(dms)
        if occ_coeff is None:
            nset = len(dms)
        else:
            nset = mo1.shape[0]
        vmat = cupy.zeros((nset, nao, nao))

        if xctype == 'LDA':
            ao_deriv = 0
        else:
            ao_deriv = 1

        ngrids_glob = grids.coords.shape[0]
        ngrids_per_device = (ngrids_glob + num_devices - 1) // num_devices
        ngrids_per_device = (ngrids_per_device + MIN_BLK_SIZE - 1) // MIN_BLK_SIZE * MIN_BLK_SIZE
        grid_start = min(device_id * ngrids_per_device, ngrids_glob)
        grid_end = min((device_id + 1) * ngrids_per_device, ngrids_glob)
        ngrids_local = grid_end - grid_start
        log.debug(f"{ngrids_local} on Device {device_id}")
        if ngrids_local <= 0:
            return cupy.zeros((nset, nao, nao))
        if xctype == 'LDA':
            ncomp = 1
        elif xctype == 'GGA':
            ncomp = 4
        else:
            ncomp = 5
        rho1_buf = cupy.empty(nset*ncomp*MIN_BLK_SIZE)
        buf = cupy.empty(MIN_BLK_SIZE * nao)
        if occ_coeff is None:
            dm_mask_buf = cupy.empty(nao*nao)

        fxc_w_buf = cupy.empty(ncomp*ncomp*MIN_BLK_SIZE)
        vtmp_buf = cupy.empty(nao*nao)

        p0 = p1 = grid_start
        t1 = t0 = log.init_timer()
        for ao, mask, weights, coords in ni.block_loop(_sorted_mol, grids, nao, ao_deriv,
                                                       max_memory=None, blksize=None,
                                                       grid_range=(grid_start, grid_end)):
            blk_size = len(weights)
            p0, p1 = p1, p1+blk_size
            nao_sub = len(mask)

            rho1 = cupy.ndarray((nset, ncomp, blk_size), memptr=rho1_buf.data)
            fxc_w = cupy.ndarray((ncomp, ncomp, blk_size), memptr=fxc_w_buf.data)
            vtmp = cupy.ndarray((nao_sub, nao_sub), memptr=vtmp_buf.data)

            # precompute molecular orbitals
            if occ_coeff is not None:
                occ_coeff_mask = occ_coeff[mask]
                rho1 = eval_rho4(_sorted_mol, ao, occ_coeff_mask, mo1[:,mask],
                                 xctype=xctype, hermi=hermi,out=rho1)
            else:
                # slow version
                for i in range(nset):
                    dm_mask = dm_mask_buf[:nao_sub*nao_sub].reshape(nao_sub,nao_sub)
                    dm_mask = take_last2d(dms[i], mask, out=dm_mask)
                    rho1[i] = eval_rho(_sorted_mol, ao, dm_mask,
                                    xctype=xctype, hermi=hermi, buf=buf)

            t1 = log.timer_debug2('eval rho1', *t1)

            fxc_w = cupy.multiply(fxc[:,:,p0:p1], weights, out=fxc_w)
            wvs = _contract_rho1_fxc(rho1, fxc_w)

            for i in range(nset):
                wv = wvs[i]
                if xctype == 'LDA':
                    aow = _scale_ao(ao, wv[0], out=buf)
                    add_sparse(vmat[i], ao.dot(aow.T, out=vtmp), mask)
                elif xctype == 'GGA':
                    wv[0] *= .5
                    aow = _scale_ao(ao, wv, out=buf)
                    add_sparse(vmat[i], ao[0].dot(aow.T, out=vtmp), mask)
                elif xctype == 'NLC':
                    raise NotImplementedError('NLC')
                else:
                    wv[0] *= .5
                    wv[4] *= .5
                    vtmp = _tau_dot(ao, ao, wv[4], buf=buf, out=vtmp)
                    aow = _scale_ao(ao[:4], wv[:4], out=buf)
                    vtmp = contract('ig, jg->ij', ao[0], aow, beta=1, out=vtmp)
                    add_sparse(vmat[i], vtmp, mask)
            t1 = log.timer_debug2('integration', *t1)
        t0 = log.timer_debug1('vxc', *t0)
    return vmat

def nr_rks_fxc(ni, mol, grids, xc_code, dm0=None, dms=None, relativity=0, hermi=0,
               rho0=None, vxc=None, fxc=None, max_memory=2000, verbose=None):
    log = logger.new_logger(mol, verbose)
    t0 = log.init_timer()
    if fxc is None:
        raise RuntimeError('fxc was not initialized')
    xctype = ni._xc_type(xc_code)
    opt = getattr(ni, 'gdftopt', None)
    if opt is None or mol not in [opt.mol, opt._sorted_mol]:
        ni.build(mol, grids.coords)
        opt = ni.gdftopt

    with_mocc = hasattr(dms, 'mo1')
    mo1 = occ_coeff = None
    if with_mocc:
        mo1 = opt.sort_orbitals(dms.mo1, axis=[1])
        occ_coeff = opt.sort_orbitals(dms.occ_coeff, axis=[0]) * 2.0

    dms = cupy.asarray(dms)
    dm_shape = dms.shape
    nao = dm_shape[-1]
    # AO basis -> gdftopt AO basis
    dms = opt.sort_orbitals(dms.reshape(-1,nao,nao), axis=[1,2])

    futures = []
    cupy.cuda.get_current_stream().synchronize()
    with ThreadPoolExecutor(max_workers=num_devices) as executor:
        for device_id in range(num_devices):
            future = executor.submit(
                _nr_rks_fxc_task,
                ni, mol, grids, xc_code, fxc, dms, mo1, occ_coeff,
                verbose=log.verbose, hermi=hermi, device_id=device_id)
            futures.append(future)
    vmat_dist = []
    for future in futures:
        vmat_dist.append(future.result())
    vmat = reduce_to_device(vmat_dist, inplace=True)
    vmat = opt.unsort_orbitals(vmat, axis=[1,2])
    if xctype != 'LDA':
        transpose_sum(vmat)

    if FREE_CUPY_CACHE:
        dms = None
        cupy.get_default_memory_pool().free_all_blocks()

    if len(dm_shape) == 2 and not with_mocc:
        vmat = vmat[0]
    t0 = log.timer_debug1('nr_rks_fxc', *t0)
    return cupy.asarray(vmat)

def nr_rks_fxc_st(ni, mol, grids, xc_code, dm0=None, dms_alpha=None,
                  relativity=0, singlet=True, rho0=None, vxc=None, fxc=None,
                  max_memory=2000, verbose=None):
    if fxc is None:
        raise RuntimeError('fxc was not initialized')
    if singlet:
        fxc = fxc[0,:,0] + fxc[0,:,1]
    else:
        fxc = fxc[0,:,0] - fxc[0,:,1]
    return nr_rks_fxc(ni, mol, grids, xc_code, dm0, dms_alpha, hermi=0, fxc=fxc,
                      max_memory=max_memory, verbose=verbose)

def _nr_uks_fxc_task(ni, mol, grids, xc_code, fxc, dms, mo1, occ_coeff,
                     verbose=None, hermi=1, device_id=0):
    with cupy.cuda.Device(device_id):
        if dms is not None:
            dma, dmb = dms
            dma = cupy.asarray(dma)
            dmb = cupy.asarray(dmb)
        if mo1 is not None:
            mo1a, mo1b = mo1
            mo1a = cupy.asarray(mo1a)
            mo1b = cupy.asarray(mo1b)

        if occ_coeff is not None:
            occ_coeff_a, occ_coeff_b = occ_coeff
            occ_coeff_a = cupy.asarray(occ_coeff_a)
            occ_coeff_b = cupy.asarray(occ_coeff_b)

        if fxc is not None: fxc = cupy.asarray(fxc)
        assert isinstance(verbose, int)
        log = logger.new_logger(mol, verbose)
        xctype = ni._xc_type(xc_code)
        opt = getattr(ni, 'gdftopt', None)

        _sorted_mol = opt.mol
        nao = _sorted_mol.nao
        if occ_coeff is None:
            nset = len(dma)
        else:
            nset = mo1a.shape[0]

        nspin = 2
        vmata = cupy.zeros((nset, nao, nao))
        vmatb = cupy.zeros((nset, nao, nao))

        if xctype == 'LDA':
            ao_deriv = 0
        else:
            ao_deriv = 1

        ngrids_glob = grids.coords.shape[0]
        ngrids_per_device = (ngrids_glob + num_devices - 1) // num_devices
        ngrids_per_device = (ngrids_per_device + MIN_BLK_SIZE - 1) // MIN_BLK_SIZE * MIN_BLK_SIZE
        grid_start = min(device_id * ngrids_per_device, ngrids_glob)
        grid_end = min((device_id + 1) * ngrids_per_device, ngrids_glob)
        ngrids_local = grid_end - grid_start
        log.debug(f"{ngrids_local} on Device {device_id}")
        if ngrids_local <= 0:
            return vmata, vmatb
        if xctype == 'LDA':
            ncomp = 1
        elif xctype == 'GGA':
            ncomp = 4
        else:
            ncomp = 5
        rho1_buf = cupy.empty(2*nset*ncomp*MIN_BLK_SIZE)
        buf = cupy.empty(MIN_BLK_SIZE * nao)
        if occ_coeff is None:
            dm_mask_buf = cupy.empty(nao*nao)

        fxc_w_buf = cupy.empty(nspin*ncomp*nspin*ncomp*MIN_BLK_SIZE)
        vtmp_buf = cupy.empty(nao*nao)
        p0 = p1 = grid_start
        t1 = t0 = log.init_timer()
        for ao, mask, weights, _ in ni.block_loop(_sorted_mol, grids, nao, ao_deriv,
                                                  max_memory=None,
                                                  grid_range=(grid_start, grid_end)):
            if xctype == 'HF':
                continue
            t0 = log.init_timer()
            blk_size = len(weights)
            p0, p1 = p1, p1+len(weights)
            nao_sub = len(mask)
            rho1 = ndarray((2, nset, ncomp, blk_size), buffer=rho1_buf)
            rho1a, rho1b = rho1
            # precompute molecular orbitals
            if occ_coeff is not None:
                occ_coeff_a_mask = occ_coeff_a[mask]
                occ_coeff_b_mask = occ_coeff_b[mask]
                rho1a = eval_rho4(_sorted_mol, ao, occ_coeff_a_mask, mo1a[:,mask],
                                xctype=xctype, hermi=hermi, out=rho1a)   # .reshape(nset,-1,p1-p0)
                rho1b = eval_rho4(_sorted_mol, ao, occ_coeff_b_mask, mo1b[:,mask],
                                xctype=xctype, hermi=hermi, out=rho1b)   # .reshape(nset,-1,p1-p0)
            else: # slow version
                for i in range(nset):
                    dm_mask = dm_mask_buf[:nao_sub*nao_sub].reshape(nao_sub,nao_sub)
                    dma_mask = take_last2d(dma[i], mask, out=dm_mask)

                    rho1a[i] = eval_rho(_sorted_mol, ao, dma_mask,
                                    xctype=xctype, hermi=hermi, buf=buf)
                    dmb_mask = take_last2d(dmb[i], mask, out=dm_mask)

                    rho1b[i] = eval_rho(_sorted_mol, ao, dmb_mask,
                                    xctype=xctype, hermi=hermi, buf=buf)

            t0 = log.timer_debug1('rho', *t0)
            # precompute fxc_w
            fxc_w = cupy.ndarray((nspin, ncomp, nspin, ncomp, blk_size), memptr=fxc_w_buf.data)
            fxc_w = cupy.multiply(fxc[:, :, :, :, p0:p1], weights, out=fxc_w)

            vtmp = cupy.ndarray((nao_sub, nao_sub), memptr=vtmp_buf.data)

            for i in range(nset):
                wv_a, wv_b = _contract_rho1_fxc(rho1[:,i], fxc_w)
                if xctype == 'LDA':
                    aow_a = _scale_ao(ao, wv_a[0], out=buf)
                    add_sparse(vmata[i], ao.dot(aow_a.T, out=vtmp), mask)
                    aow_b = _scale_ao(ao, wv_b[0], out=buf)
                    add_sparse(vmatb[i], ao.dot(aow_b.T, out=vtmp), mask)
                elif xctype == 'GGA':
                    wv_a[0] *= .5 # for transpose_sum at the end
                    wv_b[0] *= .5
                    aow_a = _scale_ao(ao, wv_a, out=buf)
                    add_sparse(vmata[i], ao[0].dot(aow_a.T, out=vtmp), mask)
                    aow_b = _scale_ao(ao, wv_b, out=buf)
                    add_sparse(vmatb[i], ao[0].dot(aow_b.T, out=vtmp), mask)
                elif xctype == 'NLC':
                    raise NotImplementedError('NLC')
                else:
                    wv_a[[0,4]] *= .5
                    wv_b[[0,4]] *= .5
                    vtmp_a = _tau_dot(ao, ao, wv_a[4], buf=buf, out=vtmp)
                    aow_a = _scale_ao(ao[:4], wv_a[:4], out=buf)
                    vtmp_a = contract('ig, jg->ij', ao[0], aow_a, beta=1, out=vtmp)
                    add_sparse(vmata[i], vtmp_a, mask)
                    vtmp_b = _tau_dot(ao, ao, wv_b[4], buf=buf, out=vtmp)
                    aow_b = _scale_ao(ao[:4], wv_b[:4], out=buf)
                    vtmp_b = contract('ig, jg->ij', ao[0], aow_b, beta=1, out=vtmp)
                    add_sparse(vmatb[i], vtmp_b, mask)

            t1 = log.timer_debug2('integration', *t1)
        t0 = log.timer_debug1('vxc', *t0)
    return vmata, vmatb

def nr_uks_fxc(ni, mol, grids, xc_code, dm0=None, dms=None, relativity=0, hermi=0,
               rho0=None, vxc=None, fxc=None, max_memory=2000, verbose=None):
    if fxc is None:
        raise RuntimeError('fxc was not initialized')
    log = logger.new_logger(mol, verbose)
    xctype = ni._xc_type(xc_code)
    opt = getattr(ni, 'gdftopt', None)
    if opt is None or mol not in [opt.mol, opt._sorted_mol]:
        ni.build(mol, grids.coords)
        opt = ni.gdftopt

    dma, dmb = dms
    dm_shape = dma.shape
    nao = dm_shape[-1]
    with_mocc = hasattr(dms, 'mo1')
    mo1 = occ_coeff = None
    if with_mocc:
        mo1a, mo1b = dms.mo1
        occ_coeffa, occ_coeffb = dms.occ_coeff
        mo1a = opt.sort_orbitals(mo1a, axis=[1])
        mo1b = opt.sort_orbitals(mo1b, axis=[1])
        occ_coeff_a = opt.sort_orbitals(occ_coeffa, axis=[0])
        occ_coeff_b = opt.sort_orbitals(occ_coeffb, axis=[0])
        occ_coeff = (occ_coeff_a, occ_coeff_b)
        mo1 = (mo1a, mo1b)
    dma = cupy.asarray(dma).reshape(-1,nao,nao)
    dmb = cupy.asarray(dmb).reshape(-1,nao,nao)
    dma = opt.sort_orbitals(dma, axis=[1,2])
    dmb = opt.sort_orbitals(dmb, axis=[1,2])

    futures = []
    cupy.cuda.get_current_stream().synchronize()
    with ThreadPoolExecutor(max_workers=num_devices) as executor:
        for device_id in range(num_devices):
            future = executor.submit(
                _nr_uks_fxc_task,
                ni, mol, grids, xc_code, fxc, (dma, dmb), mo1, occ_coeff,
                verbose=log.verbose, hermi=hermi, device_id=device_id)
            futures.append(future)
    vmata_dist = []
    vmatb_dist = []
    for future in futures:
        vmata, vmatb = future.result()
        vmata_dist.append(vmata)
        vmatb_dist.append(vmatb)

    vmata = reduce_to_device(vmata_dist, inplace=True)
    vmatb = reduce_to_device(vmatb_dist, inplace=True)

    vmata = opt.unsort_orbitals(vmata, axis=[1,2])
    vmatb = opt.unsort_orbitals(vmatb, axis=[1,2])
    if xctype != 'LDA':
        # For real orbitals, K_{ia,bj} = K_{ia,jb}. It simplifies real fxc_jb
        # [(\nabla mu) nu + mu (\nabla nu)] * fxc_jb = ((\nabla mu) nu f_jb) + h.c.
        transpose_sum(vmata)
        transpose_sum(vmatb)

    if FREE_CUPY_CACHE:
        dma = dmb = None
        cupy.get_default_memory_pool().free_all_blocks()

    if len(dm_shape) == 2:
        vmata = vmata[0]
        vmatb = vmatb[0]
    vmat = cupy.asarray([vmata, vmatb])
    return vmat

def _contract_rho1_fxc(rho1, fxc):
    '''
    contract('nxg,yxg->nyg', nrho1, fxc) for RKS
    contract('nsxg,tysxg->ntyg', rho1, fxc) for UKS
    '''
    # The cutensor contract or einsum has high overhead for small tensors
    nvar, ngrids = fxc.shape[-2:]
    output_shape = rho1.shape
    if fxc.ndim == 3: # RKS
        rho1 = rho1.reshape(-1,1,nvar,ngrids)
    else:
        nv2 = nvar * 2
        rho1 = rho1.reshape(-1,1,nv2,ngrids)
        fxc = fxc.reshape(nv2,nv2,ngrids)
    out = (rho1 * fxc).sum(axis=2)
    return out.reshape(output_shape)

def nr_nlc_vxc(ni, mol, grids, xc_code, dms, relativity=0, hermi=1,
               max_memory=2000, verbose=None, vv10_emulation_mode=None):
    '''Calculate NLC functional and potential matrix on given grids

    Args:
        ni : an instance of :class:`NumInt`

        mol : an instance of :class:`Mole`

        grids : an instance of :class:`Grids`
            grids.coords and grids.weights are needed for coordinates and weights of meshgrids.
        xc_code : str
            XC functional description.
            See :func:`parse_xc` of pyscf/dft/libxc.py for more details.
        dm : 2D array
            Density matrix or multiple density matrices

    Kwargs:
        hermi : int
            Input density matrices symmetric or not. It also indicates whether
            the potential matrices in return are symmetric or not.
        max_memory : int or float
            The maximum size of cache to use (in MB).

        vv10_emulation_mode : VV10EmulationMode, optional
            Override ni.mixed_precision for this call.

    Returns:
        nelec, excsum, vmat.
        nelec is the number of electrons generated by numerical integration.
        excsum is the XC functional value.  vmat is the XC potential matrix in
        2D array of shape (nao,nao) where nao is the number of AO functions.
    '''
    if vv10_emulation_mode is None:
        vv10_emulation_mode = VV10EmulationMode.FULL_DOUBLE
        if ni.mixed_precision and __config__.BACKEND == 'cuda':
            vv10_emulation_mode = VV10EmulationMode.FFLOAT_CONSERVATIVE

    log = logger.new_logger(mol, verbose)
    t0 = log.init_timer()
    opt = getattr(ni, 'gdftopt', None)
    if opt is None or mol not in [opt.mol, opt._sorted_mol]:
        ni.build(mol, grids.coords)
        opt = ni.gdftopt

    mo_coeff = getattr(dms, 'mo_coeff', None)
    mo_occ = getattr(dms,'mo_occ', None)

    mol = None
    _sorted_mol = opt._sorted_mol
    nao = _sorted_mol.nao

    if mo_coeff is None:
        if dms.ndim == 3:
            dms = dms[0] + dms[1]
        dms = opt.sort_orbitals(dms, axis=[0,1])
    elif mo_coeff.ndim == 2:
        mo_coeff = opt.sort_orbitals(mo_coeff, axis=[0])
    else:
        assert mo_coeff.ndim == 3
        mo_coeff = opt.sort_orbitals(mo_coeff, axis=[1])

    ao_deriv = 1
    vvrho = []
    for ao, idx, weight, coords \
            in ni.block_loop(_sorted_mol, grids, nao, ao_deriv, max_memory=max_memory):
        if mo_coeff is None:
            rho = eval_rho(_sorted_mol, ao, dms[idx[:,None],idx], xctype='GGA', hermi=1)
        elif mo_coeff.ndim == 2:
            rho = eval_rho2(_sorted_mol, ao, mo_coeff[idx,:], mo_occ, None, 'GGA')
        else:
            rho  = eval_rho2(_sorted_mol, ao, mo_coeff[0,idx,:], mo_occ[0], None, 'GGA')
            rho += eval_rho2(_sorted_mol, ao, mo_coeff[1,idx,:], mo_occ[1], None, 'GGA')
        vvrho.append(rho)

    rho = cupy.hstack(vvrho)
    t1 = log.timer_debug1('eval rho', *t0)
    exc = 0
    vxc = 0
    nlc_coefs = ni.nlc_coeff(xc_code)
    for nlc_pars, fac in nlc_coefs:
        e, v = _vv10nlc(rho, grids.coords, grids.weights, nlc_pars, vv10_emulation_mode)
        exc += e * fac
        vxc += v * fac
    t1 = log.timer_debug1('eval vv on grids', *t1)

    den = rho[0] * grids.weights
    nelec = den.sum()
    excsum = float(cupy.dot(den, exc).get())
    vv_vxc = xc_deriv.transform_vxc(rho, vxc, 'GGA', spin=0)
    t1 = log.timer_debug1('transform vxc', *t1)

    vmat = cupy.zeros((nao,nao))
    p1 = 0
    for ao, mask, weight, coords \
            in ni.block_loop(_sorted_mol, grids, nao, ao_deriv, max_memory=max_memory):
        p0, p1 = p1, p1 + weight.size
        wv = vv_vxc[:,p0:p1] * weight
        wv[0] *= .5
        aow = _scale_ao(ao, wv)
        add_sparse(vmat, ao[0].dot(aow.T), mask)
    t1 = log.timer_debug1('integration', *t1)

    transpose_sum(vmat)
    vmat = opt.unsort_orbitals(vmat, axis=[0,1])
    log.timer_debug1('eval vv10', *t0)
    return nelec, excsum, vmat

def cache_xc_kernel(ni, mol, grids, xc_code, mo_coeff, mo_occ, spin=0,
                    max_memory=2000):
    '''Compute the 0th order density, Vxc and fxc. They can be used in TDDFT, DFT hessian module etc.'''
    log = logger.new_logger(mol, mol.verbose)
    xctype = ni._xc_type(xc_code)
    if xctype == 'GGA':
        ao_deriv = 1
    elif xctype == 'MGGA':
        ao_deriv = 1
    elif xctype == 'NLC':
        raise NotImplementedError('NLC')
    else:
        ao_deriv = 0
    opt = getattr(ni, 'gdftopt', None)
    if opt is None or mol not in [opt.mol, opt._sorted_mol]:
        ni.build(mol, grids.coords)
        opt = ni.gdftopt

    mol = None
    _sorted_mol = opt._sorted_mol
    mo_coeff = cupy.asarray(mo_coeff)
    nao = _sorted_mol.nao
    if mo_coeff.ndim == 2: # spin restricted
        mo_coeff = opt.sort_orbitals(mo_coeff, axis=[0])
        rho = []
        t1 = t0 = log.init_timer()
        for ao_mask, idx, weight, _ in ni.block_loop(_sorted_mol, grids, nao, ao_deriv,
                                                     max_memory=max_memory):
            mo_coeff_mask = mo_coeff[idx,:]
            rho_slice = eval_rho2(_sorted_mol, ao_mask, mo_coeff_mask, mo_occ, None, xctype)
            rho.append(rho_slice)
            t1 = log.timer_debug2('eval rho slice', *t1)
        rho = cupy.hstack(rho)
        if spin == 1: # RKS with nr_rks_fxc_st
            rho *= .5
            rho = cupy.repeat(rho[None], 2, axis=0)
        t0 = log.timer_debug1('eval rho in fxc', *t0)
    else:
        assert spin == 1
        mo_coeff = opt.sort_orbitals(mo_coeff, axis=[1])
        rhoa = []
        rhob = []
        t1 = t0 = log.init_timer()
        for ao_mask, idx, weight, _ in ni.block_loop(_sorted_mol, grids, nao, ao_deriv,
                                                     max_memory=max_memory):
            mo_coeff_mask = mo_coeff[:,idx,:]
            rhoa_slice = eval_rho2(_sorted_mol, ao_mask, mo_coeff_mask[0], mo_occ[0], None, xctype)
            rhob_slice = eval_rho2(_sorted_mol, ao_mask, mo_coeff_mask[1], mo_occ[1], None, xctype)
            rhoa.append(rhoa_slice)
            rhob.append(rhob_slice)
            t1 = log.timer_debug2('eval rho in fxc', *t1)
        #rho = (cupy.hstack(rhoa), cupy.hstack(rhob))
        rho = cupy.stack([cupy.hstack(rhoa), cupy.hstack(rhob)], axis=0)
        t0 = log.timer_debug1('eval rho in fxc', *t0)
    if xctype != 'HF':
        vxc, fxc = ni.eval_xc_eff(xc_code, rho, deriv=2, xctype=xctype, spin=spin)[1:3]
    else:
        vxc = 0
        fxc = 0
    t0 = log.timer_debug1('eval fxc', *t0)
    return rho, vxc, fxc

@cupy.fuse()
def batch_square(a):
    return a[0]**2 + a[1]**2 + a[2]**2

def eval_xc_eff(ni, xc_code, rho, deriv=1, omega=None, xctype=None,
                verbose=None, spin=None, work=None):
    '''
    Different from PySCF, this function employ cuda version libxc
    '''
    if omega is None: omega = ni.omega
    if xctype is None: xctype = ni._xc_type(xc_code)

    if spin is None:
        spin_polarized = rho.ndim >= 2 and rho.shape[0] == 2
        if spin_polarized:
            spin = 1
        else:
            spin = 0
    xcfuns = ni._init_xcfuns(xc_code, spin, omega)

    if len(xcfuns) == 0: # HF
        ngrids = rho.shape[-1]
        out = [None] * 4
        for m in range(deriv+1):
            if spin == 0: # RKS
                out[m] = cupy.zeros([1]*m + [ngrids])
            else: # UKS
                out[m] = cupy.zeros([2,1]*m + [ngrids])
        return out

    # Fall back to the libxc library provided by PySCF, evaluate xc on CPUs.
    # Either the functional has no device implementation, or the requested
    # derivative order is beyond what the device library supports (the SYCL
    # ExchCXX shim stops at fxc; CUDA libxc reports no limit).
    max_deriv = libxc.MAX_DERIV_ORDER
    if (not all(x.on_gpu for x, w in xcfuns)
            or (max_deriv is not None and deriv > max_deriv)):
        ni_cpu = ni.to_cpu()
        ret = ni_cpu.eval_xc_eff(xc_code, rho.get(), deriv, omega=omega, xctype=xctype)
        for i in range(deriv+1):
            ret[i] = cupy.asarray(ret[i])
        return ret

    buf = work
    inp = {}
    if spin == 0:
        assert rho.dtype == np.float64
        ngrids = rho.shape[-1]
        if xctype == 'LDA' or xctype == 'HF':
            inp['rho'] = rho.ravel()
        elif xctype in ['GGA', 'MGGA']:
            inp['rho'] = rho[0]
            inp['sigma'] = batched_vec_norm2(rho[1:4].T, out=buf)
            if xctype == 'MGGA':
                inp['tau'] = rho[-1]     # can be 4 (without laplacian) or 5 (with laplacian)
    else:
        assert rho.dtype == np.float64
        ngrids = rho.shape[-1]
        if xctype == 'LDA' or xctype == 'HF':
            inp['rho'] = rho2 = ndarray((ngrids, 2), buffer=buf)
            rho2[:] = rho.reshape(2, ngrids).T
        elif xctype == 'GGA':
            buf = ndarray((5, ngrids), buffer=buf)
            inp['rho'] = rho2 = ndarray((ngrids, 2), buffer=buf[:2])
            inp['sigma'] = sigma3 = ndarray((ngrids, 3), buffer=buf[2:])
            sigma3[:, 0] = batched_vec_norm2(rho[0, 1:4].T, out=buf)
            sigma3[:, 1] = batched_vec_dot(rho[0,1:4].T, rho[1,1:4].T, out=buf)
            sigma3[:, 2] = batched_vec_norm2(rho[1, 1:4].T, out=buf)
            rho2[:] = rho[:,0].T
        else: # MGGA
            buf = ndarray((7, ngrids), buffer=buf)
            inp['rho'] = rho2 = ndarray((ngrids, 2), buffer=buf[:2])
            inp['sigma'] = sigma3 = ndarray((ngrids, 3), buffer=buf[2:5])
            inp['tau'] = tau2 = ndarray((ngrids, 2), buffer=buf[5:])
            sigma3[:, 0] = batched_vec_norm2(rho[0, 1:4].T, out=buf)
            sigma3[:, 1] = batched_vec_dot(rho[0,1:4].T, rho[1,1:4].T, out=buf)
            sigma3[:, 2] = batched_vec_norm2(rho[1, 1:4].T, out=buf)
            rho2[:] = rho[:,0].T
            tau2[:] = rho[:,-1].T
    do_vxc = True
    do_fxc = deriv > 1
    do_kxc = deriv > 2

    vxc_labels = ["vrho", "vsigma", "vlapl", "vtau"]
    fxc_labels = ["v2rho2", "v2rhosigma", "v2sigma2", "v2lapl2", "v2tau2",
            "v2rholapl", "v2rhotau", "v2lapltau", "v2sigmalapl", "v2sigmatau"]
    kxc_labels = ["v3rho3", "v3rho2sigma", "v3rhosigma2", "v3sigma3",
           "v3rho2lapl", "v3rho2tau",
           "v3rhosigmalapl", "v3rhosigmatau",
           "v3rholapl2", "v3rholapltau","v3rhotau2",
           "v3sigma2lapl", "v3sigma2tau",
           "v3sigmalapl2", "v3sigmalapltau", "v3sigmatau2",
           "v3lapl3", "v3lapl2tau", "v3lapltau2", "v3tau3"]
    if len(xcfuns) == 1:
        xcfun, _ = xcfuns[0]
        xc_res = xcfun.compute(inp, do_exc=True, do_vxc=do_vxc, do_fxc=do_fxc, do_kxc=do_kxc)
        ret_full = xc_res
    else:
        ret_full = {}
        for xcfun, w in xcfuns:
            xc_res = xcfun.compute(inp, do_exc=True, do_vxc=do_vxc, do_fxc=do_fxc, do_kxc=do_kxc)
            for label, val in xc_res.items():
                val *= w
                if label in ret_full:
                    ret_full[label] += val
                else:
                    ret_full[label] = val
            val = None

    vxc = None
    fxc = None
    kxc = None

    exc = ret_full["zk"].ravel()
    vxc = [ret_full[label] for label in vxc_labels if label in ret_full]
    if do_fxc:
        fxc = [ret_full[label] for label in fxc_labels if label in ret_full]
    if do_kxc:
        kxc = [ret_full[label] for label in kxc_labels if label in ret_full]
    if do_kxc:
        kxc = xc_deriv.transform_kxc(rho, fxc, kxc, xctype, spin)
    if do_fxc:
        fxc = xc_deriv.transform_fxc(rho, vxc, fxc, xctype, spin, work)
    if deriv > 0:
        vxc = xc_deriv.transform_vxc(rho, vxc, xctype, spin, work)
    return exc, vxc, fxc, kxc

@lru_cache(10)
def _init_xcfuns(xc_code, spin, omega=None):
    xc_upper = xc_code.upper()
    # Note: libxc_cpu.parse_xc relies on pyscf.scf.dispersion.parse_dft. It does NOT use gpu4pyscf.scf.dispersion.parse_dft.
    hyb, xc_ids = libxc_cpu.parse_xc(xc_upper)
    # As in pyscf.dft.libxc.XCFunctionalCache: an explicit omega overrides the
    # one declared in xc_code, and zero leaves libxc's default in place.
    if omega is None:
        omega = hyb[2]
    if spin:
        spin_polarized = 'polarized'
    else:
        spin_polarized = 'unpolarized'
    xcfuns = []
    for xc, w in xc_ids:
        xcfun = libxc.XCfun(xc, spin_polarized, omega)
        xcfuns.append((xcfun,w))
        if libxc_cpu.needs_laplacian(xcfun.func_id):
            raise NotImplementedError()
    return xcfuns

def _sparse_index(mol, coords, l_ctr_offsets, ao_loc, opt=None):
    '''
    determine sparse AO indices
    '''
    if opt is None:
        opt = _GDFTOpt.from_mol(mol)
    assert mol is opt._sorted_mol

    log = logger.new_logger(mol, mol.verbose)
    t1 = log.init_timer()
    stream = cupy.cuda.get_current_stream()
    cutoff = AO_THRESHOLD
    ng = coords.shape[0]
    nctr = len(l_ctr_offsets) - 1
    nao = ao_loc[-1]
    nbas = len(ao_loc) - 1
    non0shl_mask = cupy.zeros(nbas, dtype=np.int32)
    coords = cupy.asarray(coords, order='F')

    libgdft.GDFTscreen_index_legacy(
        ctypes.cast(non0shl_mask.data.ptr, ctypes.c_void_p),
        ctypes.c_double(cutoff),
        ctypes.cast(coords.data.ptr, ctypes.c_void_p),
        ctypes.c_int(ng),
        l_ctr_offsets.ctypes.data_as(ctypes.c_void_p),
        ctypes.c_int(nctr),
        mol._bas.ctypes.data_as(ctypes.c_void_p),
        ctypes.byref(opt.envs_cache),
        ctypes.cast(stream.ptr, ctypes.c_void_p))
    non0shl_mask = non0shl_mask.get()

    # offset of contraction pattern, used in eval_ao
    cumsum = np.cumsum(non0shl_mask, dtype=np.int32)
    glob_ctr_offsets = l_ctr_offsets
    ctr_offsets_slice = cumsum[glob_ctr_offsets-1]
    ctr_offsets_slice[0] = 0

    non0shl_mask = non0shl_mask == 1
    non0shl_idx = np.where(non0shl_mask)[0]
    non0shl_idx = non0shl_idx.astype(np.int32)
    if len(non0shl_idx) == nbas:
        pad = 0
        idx = np.arange(nao, dtype=np.int32)
        ao_loc_slice = ao_loc
    elif len(non0shl_idx) > 0:
        ao_seg_idx = np.split(np.arange(nao, dtype=np.int32), ao_loc[1:-1])
        idx = np.hstack([ao_seg_idx[x] for x in non0shl_idx])
        zero_idx = np.hstack(list(itertools.compress(ao_seg_idx, ~non0shl_mask)))
        pad = 0#(len(idx) + AO_ALIGNMENT - 1) // AO_ALIGNMENT * AO_ALIGNMENT - len(idx)
        idx = np.hstack([idx, zero_idx[:pad]])
        pad = min(pad, len(zero_idx))
        ao_dims = ao_loc[1:] - ao_loc[:-1]
        ao_loc_slice = np.append(np.int32(0), ao_dims[non0shl_idx].cumsum(dtype=np.int32))
    else:
        pad = 0
        idx = np.zeros(0, dtype=np.int32)
        ao_loc_slice = np.zeros(1, dtype=np.int32)

    p0 = idx.size
    p1 = p0 + non0shl_idx.size
    p2 = p1 + ao_loc_slice.size
    buf = cupy.empty(p2, dtype=np.int32)
    buf[:p0].set(idx)
    buf[p0:p1].set(non0shl_idx)
    buf[p1:].set(ao_loc_slice)
    idx = buf[:p0]
    non0shl_idx = buf[p0:p1]
    ao_loc_slice = buf[p1:]
    t1 = log.timer_debug2('init ao sparsity', *t1)
    return pad, idx, non0shl_idx, ctr_offsets_slice, ao_loc_slice

def _block_loop(ni, mol, grids, nao=None, deriv=0, max_memory=2000,
                non0tab=None, blksize=None, buf=None, extra=0, grid_range=None,
                strict_grid_order=True):
    '''
    Generator loops over grids block-by-block.
    Kwargs:
        mol: regular pyscf mol or sorted mol.
            It has to be compatiable with ni.gdftopt if built
        non0tab: dummy argument for compatibility with PySCF
        blksize: if not given, it will be estimated with avail GPU memory.
        buf: dummy argument for compatibility with PySCF
        grid_range: loop [grid_start, grid_end] in grids only. Both values has to be multiple of MIN_BLK_SIZE.
        strict_grid_order: retained for callers such as Skala; grid order is
            now always preserved, including blocks with no active AOs.
    '''
    log = logger.new_logger(mol)
    if grids.coords is None:
        grids.build(with_non0tab=False, sort_grids=True)
    if nao is None:
        nao = mol.nao
    if blksize is not None:
        assert blksize == MIN_BLK_SIZE

    ngrids = grids.size
    if grid_range is None:
        grid_start, grid_end = 0, ngrids
    else:
        grid_start, grid_end = grid_range
    if grid_start >= grid_end:
        return

    assert grid_start % MIN_BLK_SIZE == 0
    block_start = grid_start // MIN_BLK_SIZE
    block_end = (grid_end + MIN_BLK_SIZE - 1) // MIN_BLK_SIZE

    device_id = cupy.cuda.Device().id
    log.debug1(f'{grid_start} - {grid_end} grids are calculated on Device {device_id}.')

    comp = (deriv+1)*(deriv+2)*(deriv+3)//6
    # a memory space of [comp,nao,blksize] is required
    if log.verbose >= logger.DEBUG1:
        mem_avail = log.print_mem_info()
        log.debug1(f'{mem_avail/1e6} MB memory is available on Device {device_id}, block_size {blksize}')

    opt = getattr(ni, 'gdftopt', None)
    if (opt is not None) and (mol not in [opt.mol, opt._sorted_mol]):
        raise RuntimeError("mol object is incompatiable with ni.gdftopt")

    if opt is None:
        ni.build(mol, grids.coords)
        opt = ni.gdftopt
    _sorted_mol = opt._sorted_mol

    non0ao_idx = grids.get_non0ao_idx(opt)
    nao_max = max(len(x[1]) for x in non0ao_idx[block_start:block_end])
    buf = cupy.empty((comp, nao_max, MIN_BLK_SIZE), order='C')

    for block_id in range(block_start, block_end):
        pad, idx, non0shl_idx, ctr_offsets_slice, ao_loc_slice = non0ao_idx[block_id]
        nao_sub = len(idx)

        ip0 = block_id * MIN_BLK_SIZE
        ip1 = min(ip0 + MIN_BLK_SIZE, ngrids)
        coords = cupy.asarray(grids.coords[ip0:ip1])
        weight = cupy.asarray(grids.weights[ip0:ip1])

        # Note: do NOT skip when nao_sub == 0, it'll mess up the grid order!

        ao_mask = eval_ao(
            _sorted_mol, coords, deriv,
            screening_info=(nao_sub, non0shl_idx, ao_loc_slice, ctr_offsets_slice),
            gdftopt=opt,
            transpose=False,
            out=cupy.ndarray((comp,nao_sub,ip1-ip0), memptr=buf.data))

        if pad > 0:
            if deriv == 0:
                ao_mask[-pad:,:] = 0.0
            else:
                ao_mask[:,-pad:,:] = 0.0
        yield ao_mask, idx, weight, coords

def _grouped_block_loop(ni, mol, grids, nao=None, deriv=0, max_memory=2000,
                non0tab=None, blksize=None, buf=None, extra=0):
    '''
    Define this macro to loop over grids by blocks.
    Sparsity is not implemented yet
    sorted_ao: by default ao_value is sorted for GPU
    '''
    if grids.coords is None:
        grids.build(with_non0tab=False, sort_grids=True)
    if nao is None:
        nao = mol.nao
    if blksize is not None:
        assert blksize == MIN_BLK_SIZE
    ngrids = grids.coords.shape[0]
    log = logger.new_logger(mol)

    opt = getattr(ni, 'gdftopt', None)
    if opt is None:
        ni.build(mol, grids.coords)
        opt = ni.gdftopt

    ao_mask_group = []
    idx_group = []
    weight_group = []
    coords_group = []
    total_used_bytes = 0
    mem_limit = get_avail_mem()

    non0ao_idx = grids.get_non0ao_idx(opt)
    _sorted_mol = opt._sorted_mol

    block_id = 0
    t1 = log.init_timer()
    for block_id, ip0 in enumerate(range(0, ngrids, MIN_BLK_SIZE)):
        ip1 = min(ip0 + MIN_BLK_SIZE, ngrids)
        coords = cupy.asarray(grids.coords[ip0:ip1])
        weight = cupy.asarray(grids.weights[ip0:ip1])
        pad, idx, non0shl_idx, ctr_offsets_slice, ao_loc_slice = non0ao_idx[block_id]

        ao_mask = eval_ao(
            _sorted_mol, coords, deriv,
            screening_info=(len(idx), non0shl_idx, ao_loc_slice, ctr_offsets_slice),
            gdftopt=opt,
            transpose=False
        )

        if pad > 0:
            if deriv == 0:
                ao_mask[-pad:,:] = 0.0
            else:
                ao_mask[:,-pad:,:] = 0.0
        total_used_bytes += ao_mask.nbytes
        ao_mask_group.append(ao_mask)
        idx_group.append(idx)
        weight_group.append(weight)
        coords_group.append(coords)
        if total_used_bytes > 0.2 * mem_limit:
            t1 = log.timer_debug2('evaluate ao slice', *t1)
            yield ao_mask_group, idx_group, weight_group, coords_group
            ao_mask_group = []
            idx_group = []
            weight_group = []
            coords_group = []
            total_used_bytes = 0
    if ao_mask_group:
        t1 = log.timer_debug2('evaluate ao slice', *t1)
        yield ao_mask_group, idx_group, weight_group, coords_group

class LibXCMixin:
    libxc = libxc
    omega = None
    to_cpu = NotImplemented
    eval_xc      = NotImplemented
    eval_xc_eff  = NotImplemented

    def hybrid_coeff(self, xc_code, spin=0):
        return libxc_cpu.hybrid_coeff(xc_code, spin)

    def nlc_coeff(self, xc_code):
        return libxc_cpu.nlc_coeff(xc_code)

    def rsh_coeff(sef, xc_code):
        return libxc_cpu.rsh_coeff(xc_code)

    def is_hybrid_xc(self, xc_code):
        if xc_code is None:
            return False
        if self.rsh_coeff(xc_code) != (0, 0, 0):
            return True
        if self.hybrid_coeff(xc_code) != 0:
            return True
        return False

    def is_nlc(self, xc_code):
        return self.libxc.is_nlc(xc_code)

    def _xc_type(self, xc_code):
        return libxc_cpu.xc_type(xc_code)

    rsh_and_hybrid_coeff = numint.LibXCMixin.rsh_and_hybrid_coeff

_NumIntMixin = LibXCMixin
from gpu4pyscf.lib import utils
class NumInt(lib.StreamObject, LibXCMixin):
    from gpu4pyscf.lib.utils import to_gpu, device

    _keys = {'screen_index', 'xcfuns', 'gdftopt', 'pair_mask', 'grid_blksize', 'non0ao_idx',
             'mixed_precision'}
    gdftopt      = None
    pair_mask    = None
    screen_index = None
    xcfuns       = None        # can be multiple xc functionals

    __getstate__, __setstate__ = lib.generate_pickle_methods(
        excludes=('gdftopt',))

    def __init__(self):
        self.mixed_precision = __config__.mixed_precision

    def build(self, mol, coords):
        self.gdftopt = _GDFTOpt.from_mol(mol)
        self.grid_blksize = None
        self.non0ao_idx = {}
        return self

    get_rho = get_rho
    get_rho_with_derivatives = get_rho_with_derivatives
    nr_rks = nr_rks
    nr_uks = nr_uks
    nr_nlc_vxc = nr_nlc_vxc
    nr_rks_fxc = nr_rks_fxc
    nr_uks_fxc = nr_uks_fxc
    nr_rks_fxc_st = nr_rks_fxc_st
    cache_xc_kernel = cache_xc_kernel

    # cannot patch this function
    block_loop = _block_loop
    eval_ao = staticmethod(eval_ao)
    eval_rho = staticmethod(eval_rho)
    eval_rho2 = staticmethod(eval_rho2)

    def to_cpu(self):
        ni = numint.NumInt()
        ni.omega = self.omega
        return ni

    def _init_xcfuns(self, xc_code, spin=0, omega=None):
        if omega is None:
            omega = self.omega
        return _init_xcfuns(xc_code, spin, omega)

    def reset(self):
        self.gdftopt      = None
        self.pair_mask    = None
        self.screen_index = None
        self.xcfuns       = None
        self.grid_blksize = None
        self.non0ao_idx = {}
        return self

    def eval_xc_eff(self, xc_code, rho, deriv=1, *, omega=None, xctype=None,
                    spin=None, work=None, inplace=False):
        if spin is None:
            if rho.ndim >= 2 and rho.shape[0] == 2:
                spin = 1
            else:
                spin = 0

        if xctype is None:
            xctype = self._xc_type(xc_code)

        if spin == 0:
            nvar = 1
        else:
            if xctype == 'LDA' or xctype == 'HF':
                nvar = 2
            elif xctype == 'GGA':
                nvar = 5
            else:
                nvar = 7
        if deriv == 3:
            nvar = 216
        elif deriv == 2:
            if spin == 1 and 'GGA' in xctype:
                nvar = 36
        elif deriv == 1:
            if spin == 1 and 'GGA' in xctype:
                nvar = 10

        ngrids = rho.shape[-1]
        if work is not None:
            blksize = int(work.nbytes / 8 / nvar)
            blksize = min(ngrids, blksize // 64 * 64)
            if blksize == 0:
                work = None # The input workspace is too small
        if work is None:
            blksize = int(MEMPOOL_THRESHOLD // 8 // nvar)
            blksize = min(ngrids, blksize // 64 * 64)
            work = cupy.empty((nvar, blksize))

        if xctype == 'LDA' or xctype == 'HF':
            nvar = 1
        elif xctype == 'GGA':
            nvar = 4
        else:
            nvar = 5

        out = [None] * 4
        for i in range(deriv+1):
            if i == 1 and inplace:
                out[i] = rho
            elif spin == 0:
                out[i] = cupy.empty([nvar] * i + [ngrids])
            else:
                out[i] = cupy.empty([2, nvar] * i + [ngrids])

        for p0, p1 in lib.prange(0, ngrids, blksize):
            rho_sub = cupy.asarray(rho[...,p0:p1], order='C')
            res = eval_xc_eff(self, xc_code, rho_sub, deriv=deriv, omega=omega,
                              xctype=xctype, spin=spin, work=work)
            for i in range(deriv+1):
                out[i][...,p0:p1] = res[i]
        return out

def _contract_rho(bra, ket, rho=None):
    nao, ngrids = bra.shape
    rho = ndarray((ngrids,), buffer=rho)
    if bra.flags.c_contiguous and ket.flags.c_contiguous:
        assert bra.shape == ket.shape
        stream = cupy.cuda.get_current_stream()
        err = libgdft.GDFTcontract_rho(
            ctypes.cast(rho.data.ptr, ctypes.c_void_p),
            ctypes.cast(bra.data.ptr, ctypes.c_void_p),
            ctypes.cast(ket.data.ptr, ctypes.c_void_p),
            ctypes.c_int(ngrids), ctypes.c_int(nao),
            ctypes.cast(stream.ptr, ctypes.c_void_p))
        if err != 0:
            raise RuntimeError('CUDA Error')
    else:
        contract('ig,ig->g', bra, ket, out=rho)
    return rho

def _contract_rho1(bra, ket, rho=None):
    ''' xip,ip->xp
    '''
    if bra.ndim == 2:
        bra = cupy.expand_dims(bra, axis=0)
    nvar, nao, ngrids = bra.shape
    rho = ndarray([nvar, ngrids], buffer=rho)

    if not (bra.flags.c_contiguous and ket.flags.c_contiguous):
        return contract('xig,ig->xg', bra, ket, out=rho)

    for i in range(nvar):
        stream = cupy.cuda.get_current_stream()
        err = libgdft.GDFTcontract_rho(
            ctypes.cast(rho[i].data.ptr, ctypes.c_void_p),
            ctypes.cast(bra[i].data.ptr, ctypes.c_void_p),
            ctypes.cast(ket.data.ptr, ctypes.c_void_p),
            ctypes.c_int(ngrids), ctypes.c_int(nao),
            ctypes.cast(stream.ptr, ctypes.c_void_p))
        if err != 0:
            raise RuntimeError('CUDA Error')
    return rho

def _contract_rho_gga(bra, ket, rho=None):
    ''' ig,nig->ng
    '''
    n, nao, ngrids = bra.shape
    assert n == 4
    rho = ndarray([4,ngrids], buffer=rho)
    stream = cupy.cuda.get_current_stream()
    err = libgdft.GDFTcontract_rho_gga(
        ctypes.cast(rho.data.ptr, ctypes.c_void_p),
        ctypes.cast(bra.data.ptr, ctypes.c_void_p),
        ctypes.cast(ket.data.ptr, ctypes.c_void_p),
        ctypes.c_int(ngrids), ctypes.c_int(nao),
        ctypes.cast(stream.ptr, ctypes.c_void_p))
    if err != 0:
        raise RuntimeError('CUDA Error')
    return rho

def _contract_rho_mgga(bra, ket, rho=None):
    ''' nig,nig->ng
    '''
    n, nao, ngrids = bra.shape
    assert n == 4
    rho = ndarray([5,ngrids], buffer=rho)
    stream = cupy.cuda.get_current_stream()
    err = libgdft.GDFTcontract_rho_mgga(
        ctypes.cast(rho.data.ptr, ctypes.c_void_p),
        ctypes.cast(bra.data.ptr, ctypes.c_void_p),
        ctypes.cast(ket.data.ptr, ctypes.c_void_p),
        ctypes.c_int(ngrids), ctypes.c_int(nao),
        ctypes.cast(stream.ptr, ctypes.c_void_p))
    if err != 0:
        raise RuntimeError('CUDA Error')
    return rho

def _dot_ao_dm(mol, ao, dm, non0tab, shls_slice, ao_loc, out=None):
    return cupy.dot(dm.T, ao)

def _dot_ao_ao(mol, ao1, ao2, non0tab, shls_slice, ao_loc, hermi=0):
    return cupy.dot(ao1, ao2.T)


def _dot_ao_dm_sparse(ao, dm, nbins, screen_index, pair_mask, ao_loc,
                      l_bas_offsets):  # pragma: no cover
    assert ao.flags.f_contiguous
    assert ao.dtype == dm.dtype == np.double
    ngrids, nao = ao.shape
    nbas = ao_loc.size - 1
    nsegs = l_bas_offsets.size - 1
    out = cupy.empty((nao, ngrids)).T
    err = libgdft.GDFTdot_ao_dm_sparse(
        ctypes.cast(out.data.ptr, ctypes.c_void_p),
        ctypes.cast(ao.data.ptr, ctypes.c_void_p),
        ctypes.cast(dm.data.ptr, ctypes.c_void_p),
        ctypes.c_int(dm.flags.f_contiguous),
        ctypes.c_int(ngrids), ctypes.c_int(nbas),
        ctypes.c_int(nbins), ctypes.c_int(nsegs),
        l_bas_offsets.ctypes.data_as(ctypes.c_void_p),
        screen_index.ctypes.data_as(ctypes.c_void_p),
        pair_mask.ctypes.data_as(ctypes.c_void_p),
        ao_loc.ctypes.data_as(ctypes.c_void_p),
        ctypes.c_void_p(cupy.cuda.get_current_stream().ptr))
    if err != 0:
        raise RuntimeError('CUDA Error')
    return out

def _dot_ao_ao_sparse(bra, ket, wv, nbins, screen_index, ao_loc,
                      bas_pair2shls, bas_pairs_locs, out):  # pragma: no cover
    assert bra.flags.c_contiguous
    assert ket.flags.c_contiguous
    assert bra.dtype == ket.dtype == np.double
    nao, ngrids = bra.shape
    nbas = ao_loc.size - 1
    npair_segs = bas_pairs_locs.size - 1
    if wv is None:
        err = libgdft.GDFTdot_ao_ao_sparse(
            ctypes.cast(out.data.ptr, ctypes.c_void_p),
            ctypes.cast(bra.data.ptr, ctypes.c_void_p),
            ctypes.cast(ket.data.ptr, ctypes.c_void_p),
            ctypes.c_int(ngrids), ctypes.c_int(nbas),
            ctypes.c_int(nbins), ctypes.c_int(npair_segs),
            bas_pairs_locs.ctypes.data_as(ctypes.c_void_p),
            bas_pair2shls.ctypes.data_as(ctypes.c_void_p),
            screen_index.ctypes.data_as(ctypes.c_void_p),
            ao_loc.ctypes.data_as(ctypes.c_void_p),
            ctypes.c_void_p(cupy.cuda.get_current_stream().ptr))
    else:
        err = libgdft.GDFTdot_aow_ao_sparse(
            ctypes.cast(out.data.ptr, ctypes.c_void_p),
            ctypes.cast(bra.data.ptr, ctypes.c_void_p),
            ctypes.cast(ket.data.ptr, ctypes.c_void_p),
            ctypes.cast(wv.data.ptr, ctypes.c_void_p),
            ctypes.c_int(ngrids), ctypes.c_int(nbas),
            ctypes.c_int(nbins), ctypes.c_int(npair_segs),
            bas_pairs_locs.ctypes.data_as(ctypes.c_void_p),
            bas_pair2shls.ctypes.data_as(ctypes.c_void_p),
            screen_index.ctypes.data_as(ctypes.c_void_p),
            ao_loc.ctypes.data_as(ctypes.c_void_p),
            ctypes.c_void_p(cupy.cuda.get_current_stream().ptr))

    if err != 0:
        raise RuntimeError('CUDA Error')
    return out

def _tau_dot_sparse(bra, ket, wv, nbins, screen_index, ao_loc,
                    bas_pair2shls, bas_pairs_locs, out):  # pragma: no cover
    '''1/2 <nabla i| v | nabla j>'''
    wv = .5 * wv
    _dot_ao_ao_sparse(bra[1], ket[1], wv, nbins, screen_index,
                      ao_loc, bas_pair2shls, bas_pairs_locs, out)
    _dot_ao_ao_sparse(bra[2], ket[2], wv, nbins, screen_index,
                      ao_loc, bas_pair2shls, bas_pairs_locs, out)
    _dot_ao_ao_sparse(bra[3], ket[3], wv, nbins, screen_index,
                      ao_loc, bas_pair2shls, bas_pairs_locs, out)
    return out

def _scale_ao(ao, wv, out=None):
    if wv.ndim == 1:
        nao, ngrids = ao.shape
        assert wv.size == ngrids
        out = ndarray((nao, ngrids), dtype=ao.dtype, buffer=out)
        return cupy.multiply(ao, wv, out=out)

    nvar, nao, ngrids = ao.shape
    assert wv.shape == (nvar, ngrids)
    out = ndarray((nao, ngrids), dtype=ao.dtype, buffer=out)
    if ao.size == 0:
        return out
    if not ao.flags.c_contiguous:
        return contract('nip,np->ip', ao, wv, out=out)

    is_real = ao.dtype == np.float64
    wv = cupy.asarray(wv, dtype=ao.dtype, order='C')

    err = libgdft.GDFTscale_ao(
        ctypes.cast(out.data.ptr, ctypes.c_void_p),
        ctypes.cast(ao.data.ptr, ctypes.c_void_p),
        ctypes.cast(wv.data.ptr, ctypes.c_void_p),
        ctypes.c_int(ngrids), ctypes.c_int(nao), ctypes.c_int(nvar),
        ctypes.c_int(is_real),
        ctypes.c_void_p(cupy.cuda.get_current_stream().ptr))
    if err != 0:
        raise RuntimeError('GDFTscale_ao failed')
    return out

def _tau_dot(bra, ket, wv, buf=None, out=None):
    '''1/2 <nabla i| v | nabla j>'''
    # einsum('g,xig,xjg->ij', .5*wv, bra[1:4], ket[1:4])
    wv = cupy.asarray(.5 * wv)
    out = contract('ig,jg->ij', bra[1], _scale_ao(ket[1], wv, out=buf), out=out)
    out = contract('ig,jg->ij', bra[2], _scale_ao(ket[2], wv, out=buf), beta=1., out=out)
    out = contract('ig,jg->ij', bra[3], _scale_ao(ket[3], wv, out=buf), beta=1., out=out)
    return out

class _GDFTOpt:
    def __init__(self, mol):
        self._envs_cache = {}
        self._sorted_mol = None       # sorted mol object based on contraction pattern
        self.mol = mol

    def build(self, mol=None):
        if mol is None:
            mol = self.mol
        else:
            self.mol = mol
        if hasattr(mol, '_decontracted') and mol._decontracted:
            raise RuntimeError('mol object is already decontracted')

        pmol, _ = basis_seg_contraction(mol, allow_replica=True, sparse_coeff=True)
        pmol.cart = mol.cart

        # Sort basis according to angular momentum and contraction patterns so
        # as to group the basis functions to blocks in GPU kernel.
        l_ctrs = pmol._bas[:,[gto.ANG_OF, gto.NPRIM_OF]]
        uniq_l_ctr, uniq_bas_idx, inv_idx, l_ctr_counts = np.unique(
            l_ctrs, return_index=True, return_inverse=True, return_counts=True, axis=0)

        if mol.verbose >= logger.DEBUG:
            logger.debug1(mol, 'Number of shells for each [l, nctr] group')
            for l_ctr, n in zip(uniq_l_ctr, l_ctr_counts):
                logger.debug(mol, '    %s : %s', l_ctr, n)

        if uniq_l_ctr[:,0].max() > LMAX_ON_GPU:
            raise ValueError(f'High angular basis (L>{LMAX_ON_GPU}) not supported')

        # Paddings to make basis aligned in each angular momentum group
        inv_idx_padding = []
        l_counts = []
        bas_to_pad = []
        for l in range(LMAX_ON_GPU+1):
            l_count = l_ctr_counts[uniq_l_ctr[:,0] == l].sum()
            if l_count == 0:
                continue
            padding_len = (-l_count) % BAS_ALIGNED
            if padding_len > 0:
                logger.debug(mol, 'Padding %d basis for l=%d', padding_len, l)
                l_ctr_type = np.where(uniq_l_ctr[:,0] == l)[0][-1]
                l_ctr_counts[l_ctr_type] += padding_len
                bas_idx_dup = np.where(inv_idx == l_ctr_type)[0][-1]
                bas_to_pad.extend([bas_idx_dup] * padding_len)
                inv_idx_padding.extend([l_ctr_type] * padding_len)

            l_counts.append(l_count + padding_len)

        # Padding inv_idx, pmol._bas
        if inv_idx_padding:
            inv_idx = np.append(inv_idx, inv_idx_padding)
            pmol._bas = np.vstack([pmol._bas, pmol._bas[bas_to_pad]])

        ao_loc = pmol.ao_loc_nr()
        nao = ao_loc[-1]
        sorted_idx = np.argsort(inv_idx.ravel())
        pmol._bas = np.asarray(pmol._bas[sorted_idx], dtype=np.int32)
        ao_idx = np.array_split(np.arange(nao), ao_loc[1:-1])
        ao_idx = np.hstack([ao_idx[i] for i in sorted_idx])
        assert pmol.nbas % BAS_ALIGNED == 0

        pmol._decontracted = True
        self._sorted_mol = pmol
        self._ao_idx = np.asarray(ao_idx, dtype=np.int32)

        self.l_ctr_offsets = np.append(0, np.cumsum(l_ctr_counts)).astype(np.int32)
        self.l_bas_offsets = np.append(0, np.cumsum(l_counts)).astype(np.int32)
        logger.debug2(mol, 'l_ctr_offsets = %s', self.l_ctr_offsets)
        logger.debug2(mol, 'l_bas_offsets = %s', self.l_bas_offsets)
        return self

    @property
    def coeff(self):
        nao = self.mol.nao
        coeff = cupy.eye(nao)      # without cart2sph transformation
        # Padding zeros to transformation coefficients
        if nao > coeff.shape[0]:
            paddings = nao - coeff.shape[0]
            coeff = cupy.vstack([coeff, cupy.zeros((paddings, coeff.shape[1]))])
        coeff = coeff[self._ao_idx]
        return coeff

    @classmethod
    def from_mol(cls, mol):
        return cls(mol).build()

    @property
    def envs_cache(self):
        device_id = cupy.cuda.Device().id
        if device_id not in self._envs_cache:
            _sorted_mol = self._sorted_mol

            bas_atom = cupy.asarray(_sorted_mol._bas[:,[gto.ATOM_OF]], dtype=np.int32)
            bas_exp = cupy.asarray(_sorted_mol._bas[:,[gto.PTR_EXP]], dtype=np.int32)
            bas_coeff = cupy.asarray(_sorted_mol._bas[:,[gto.PTR_COEFF]], dtype=np.int32)
            atom_coords = cupy.asarray(_sorted_mol.atom_coords(), dtype=np.double, order='F')
            env = cupy.asarray(_sorted_mol._env, dtype=np.double, order='C')
            data_holder = [bas_atom, bas_exp, bas_coeff, atom_coords, env]

            envs_cache = GTOValEnvVars(
                _sorted_mol.natm,
                _sorted_mol.nbas,
                bas_atom.data.ptr,
                bas_exp.data.ptr,
                bas_coeff.data.ptr,
                env.data.ptr,
                atom_coords.data.ptr,)

            self._envs_cache[device_id] = [envs_cache] + data_holder
        return self._envs_cache[device_id][0]

    def sort_orbitals(self, mat, axis=[]):
        ''' Transform given axis of a matrix into sorted AO
        '''
        assert all([dim >= 0 for dim in axis])
        idx = self._ao_idx
        shape_ones = (1,) * mat.ndim
        fancy_index = []
        for dim, n in enumerate(mat.shape):
            if dim in axis:
                assert n == len(idx)
                indices = idx
            else:
                indices = cupy.arange(n)
            idx_shape = shape_ones[:dim] + (-1,) + shape_ones[dim+1:]
            fancy_index.append(indices.reshape(idx_shape))
        return mat[tuple(fancy_index)]

    def unsort_orbitals(self, sorted_mat, axis=[], out=None):
        ''' Transform given axis of a matrix into original AO
        '''
        assert all([dim >= 0 for dim in axis])
        idx = self._ao_idx
        shape_ones = (1,) * sorted_mat.ndim
        fancy_index = []
        for dim, n in enumerate(sorted_mat.shape):
            if dim in axis:
                assert n == len(idx)
                indices = idx
            else:
                indices = cupy.arange(n)
            idx_shape = shape_ones[:dim] + (-1,) + shape_ones[dim+1:]
            fancy_index.append(indices.reshape(idx_shape))
        if out is None:
            out = cupy.empty_like(sorted_mat)
        out[tuple(fancy_index)] = sorted_mat
        return out
    

class GTOValEnvVars(ctypes.Structure):
    _fields_ = [
        ("natm", ctypes.c_int),
        ("nbas", ctypes.c_int),
        ("bas_atom", ctypes.c_void_p),
        ("bas_exp", ctypes.c_void_p),
        ("bas_coeff", ctypes.c_void_p),
        ("env", ctypes.c_void_p),
        ("atom_coordx", ctypes.c_void_p),
    ]
