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
#
# Author: Qiming Sun <osirpt.sun@gmail.com>
#
# modified by Xiaojie Wu <wxj6000@gmail.com>; Zhichen Pu <hoshishin@163.com>; Jiashu Liang <jsliang25@gmail.com>

"""
DIIS
"""

import numpy as np
import cupy as cp
import scipy.linalg
import scipy.optimize
import pyscf.scf.diis as cpu_diis
import gpu4pyscf.lib as lib
from gpu4pyscf.lib import logger
from gpu4pyscf.lib.cupy_helper import (
    contract, eigh, sandwich_dot, pack_tril, unpack_tril, get_avail_mem,
    asarray)

# J. Mol. Struct. 114, 31-34 (1984); DOI:10.1016/S0022-2860(84)87198-7
# PCCP, 4, 11 (2002); DOI:10.1039/B108658H
# GEDIIS, JCTC, 2, 835 (2006); DOI:10.1021/ct050275a
# C2DIIS, IJQC, 45, 31 (1993); DOI:10.1002/qua.560450106
# SCF-EDIIS, JCP 116, 8255 (2002); DOI:10.1063/1.1470195

def _is_unmodified_builtin_func(fn, mod_name, qualname):
    '''Return True only when ``fn`` is the original unmodified Python function
    defined in ``mod_name`` with ``qualname`` (immune to runtime class/module
    monkey-patching and ``@functools.wraps`` wrappers).'''
    if fn is None or hasattr(fn, '__wrapped__'):
        return False
    if getattr(fn, '__module__', None) != mod_name:
        return False
    code = getattr(fn, '__code__', None)
    if code is None or code.co_freevars not in ((), ('__class__',)):
        return False
    import os
    import sys
    mod = sys.modules.get(mod_name)
    mod_file = getattr(mod, '__file__', None) if mod is not None else None
    if not mod_file:
        return False
    p_fn = os.path.realpath(code.co_filename)
    p_mod = os.path.realpath(mod_file)
    if p_fn.endswith(('.pyc', '.pyo')):
        p_fn = p_fn[:-1]
    if p_mod.endswith(('.pyc', '.pyo')):
        p_mod = p_mod[:-1]
    if p_fn != p_mod:
        return False
    if getattr(fn, '__qualname__', None) == qualname:
        return True
    func_name = qualname.rsplit('.', 1)[-1]
    return (not qualname.startswith('SCFWithSolvent.')) and getattr(fn, '__qualname__', None) == func_name


# error vector = SDF-FDS
# error vector = F_ai ~ (S-SDS)*S^{-1}FDS = FDS - SDFDS ~ FDS-SDF in converge
class CDIIS(lib.diis.DIIS):
    incore = None

    def __init__(self, mf=None, filename=None):
        lib.diis.DIIS.__init__(self, mf, filename)
        self.rollback = False
        self.Corth = None
        self._corth_ref = None
        self._corth_obj = None
        self._corth_driver_owned = False
        self.space = 8
        self.damp = 0
        # Real Pulay weights keep complex Hermitian Fock diagonals strictly real
        # after pack_tril/unpack_tril (which conjugates only off-diagonals).
        self.real_coeff = True

    def _snapshot_corth(self, corth):
        '''Return an independent copy of Corth kept on host when offloaded
        (incore=False) or when Corth already resides on host (e.g. hf_lowmem),
        so caller mutations cannot alter _corth_ref without wasting GPU VRAM
        or PCIe transfers on a host-resident Corth.'''
        if isinstance(corth, np.ndarray):
            return corth.copy()
        if self.incore is False:
            arr = asarray(corth)
            return arr.get().copy() if hasattr(arr, 'get') else np.array(arr, copy=True)
        return asarray(corth).copy()

    @staticmethod
    def _corth_exact_equal(prev, curr):
        '''Exact coordinate equality between a stored Corth snapshot and the
        current Corth. Avoids default allclose (1e-5) that misses small-angle
        basis rotations amplified by large Pulay weights, and compares mixed
        host/device arrays in byte-bounded 2D slices so k-point Corth never
        triggers a full multi-GB download.'''
        if prev.shape != curr.shape:
            return False
        prev_is_host = isinstance(prev, np.ndarray)
        curr_is_host = isinstance(curr, np.ndarray)
        if prev_is_host and curr_is_host:
            return bool(np.array_equal(prev, curr))
        if prev_is_host != curr_is_host:
            host_arr, dev_arr = (prev, curr) if prev_is_host else (curr, prev)
            # WHY: Slice along leading k-point axes and AO rows directly without
            # reshaping a non-contiguous 3D device array (which would copy the
            # entire array first), and bound slice size using actual device
            # transfer itemsize so mixed host/device dtypes never exceed 8 MiB.
            chunk_bytes = 8 * (1024 ** 2)
            item_bytes = max(int(dev_arr.dtype.itemsize), int(host_arr.dtype.itemsize))
            if dev_arr.ndim <= 1:
                step = max(1, chunk_bytes // max(item_bytes, 1))
                n0 = int(dev_arr.shape[0]) if dev_arr.ndim == 1 else 1
                if dev_arr.ndim == 0:
                    blk_h = dev_arr.get() if hasattr(dev_arr, 'get') else np.asarray(dev_arr)
                    return bool(np.array_equal(host_arr, blk_h))
                for i0 in range(0, n0, step):
                    i1 = min(i0 + step, n0)
                    blk = dev_arr[i0:i1]
                    blk_h = blk.get() if hasattr(blk, 'get') else np.asarray(blk)
                    if not np.array_equal(host_arr[i0:i1], blk_h):
                        return False
                return True
            ncols = int(dev_arr.shape[-1])
            nrows = int(dev_arr.shape[-2])
            row_bytes = max(ncols * item_bytes, 1)
            step = max(1, chunk_bytes // row_bytes)
            for prefix in np.ndindex(dev_arr.shape[:-2]):
                h_plane = host_arr[prefix] if prefix else host_arr
                d_plane = dev_arr[prefix] if prefix else dev_arr
                for i0 in range(0, nrows, step):
                    i1 = min(i0 + step, nrows)
                    blk = d_plane[i0:i1]
                    blk_h = blk.get() if hasattr(blk, 'get') else np.asarray(blk)
                    if not np.array_equal(h_plane[i0:i1], blk_h):
                        return False
            return True
        return bool(cp.array_equal(asarray(prev), asarray(curr)))

    def _check_corth_gauge(self):
        '''Reset stale MO-basis Pulay error history if self.Corth was rebound,
        regenerated after Corth=None, rotated, or mutated in place.'''
        corth = self.Corth
        if corth is None:
            return
        # WHY: When the SCF driver owns a private DIIS instance with no user
        # callback, Corth is fixed for the entire SCF loop; skip per-cycle full
        # Corth D2H downloads (up to 4.6 GB/cycle on large offloaded k-point
        # runs) and duplicate GPU snapshot VRAM while still verifying any rebind.
        prev = getattr(self, '_corth_ref', None)
        if getattr(self, '_corth_driver_owned', False):
            corth_obj = getattr(self, '_corth_obj', None)
            if corth is corth_obj:
                return
            if corth_obj is None and not self._bookkeep:
                self._corth_obj = corth
                return
            # Corth was rebound to a different array: demote from driver-owned
            # fast path, release the obsolete _corth_obj reference immediately,
            # compare against it to reset stale MO-basis Pulay history, and
            # always establish _corth_ref so later in-place edits are caught.
            self._corth_driver_owned = False
            self._corth_obj = None
            curr_arr = corth if isinstance(corth, np.ndarray) else asarray(corth)
            if corth_obj is not None and not self._corth_exact_equal(corth_obj, curr_arr) and self._bookkeep:
                lib.diis.DIIS.reset(self)
            self._corth_ref = self._snapshot_corth(curr_arr)
            return
        # WHY: Keep already-on-host Corth (e.g., low-memory LRHF/LRKS) on CPU so
        # gauge verification does not upload and re-download the full AO matrix.
        curr_arr = corth if isinstance(corth, np.ndarray) else asarray(corth)
        if prev is not None:
            same = self._corth_exact_equal(prev, curr_arr)
            if not same:
                if self._bookkeep:
                    lib.diis.DIIS.reset(self)
                self._corth_ref = self._snapshot_corth(curr_arr)
                return
            if self.incore is False and not isinstance(prev, np.ndarray):
                self._corth_ref = self._snapshot_corth(curr_arr)
        else:
            self._corth_ref = self._snapshot_corth(curr_arr)

    def reset(self, mol=None):
        lib.diis.DIIS.reset(self, mol=mol)
        self._corth_ref = None
        self._corth_obj = None
        self._driver_corth_obj = None

    def update(self, s, d, f, *args, **kwargs):
        if cp.iscomplexobj(d) or cp.iscomplexobj(f):
            s = s.astype(cp.complex128, copy=False)
            d = d.astype(cp.complex128, copy=False)
            f = f.astype(cp.complex128, copy=False)
        errvec = self._sdf_err_vec(s, d, f)
        if self.incore is None:
            mem_avail = get_avail_mem()
            self.incore = errvec.nbytes*2 * (20+self.space) < mem_avail
            if not self.incore:
                logger.debug(self, 'Large system detected. DIIS intermediates '
                             'are saved in the host memory')
        # Check Corth AFTER _sdf_err_vec (catching Corth=None auto-regeneration)
        # and AFTER self.incore is decided (so offloaded snapshots stay on host).
        self._check_corth_gauge()
        if self.Corth.ndim == 3:
            nao, nmo = self.Corth.shape[-2:]
        else:
            assert self.Corth.ndim == 2
            nao, nmo = self.Corth.shape
        errvec = pack_tril(errvec.reshape(-1,nmo,nmo))
        f_prev = kwargs.get('f_prev', None)
        if not self.damp or abs(self.damp) < 1e-6 or f_prev is None:
            f_in = f
        else:
            if isinstance(f_prev, (tuple, list)):
                f_prev = cp.stack([asarray(x) for x in f_prev])
            else:
                f_prev = asarray(f_prev)
            f_in = f * (1 - self.damp) + f_prev * self.damp
        f_tril = pack_tril(f_in.reshape(-1,nao,nao))
        # Transfer ownership of freshly packed exclusive buffers when base
        # DIIS.update is unmodified; otherwise honor base-class @wraps hooks.
        if lib.diis.DIIS.update is lib.diis._ORIG_DIIS_UPDATE:
            xnew = lib.diis.DIIS._update_owned(self, f_tril, xerr=errvec, own_x=True, own_xerr=True)
        else:
            xnew = asarray(lib.diis.DIIS.update(self, f_tril, xerr=errvec))
        if self.rollback > 0 and len(self._bookkeep) == self.space:
            self._bookkeep = self._bookkeep[-self.rollback:]
        return unpack_tril(xnew).reshape(f.shape)

    def get_num_vec(self):
        if self.rollback:
            return self._head
        else:
            return len(self._bookkeep)

    def _sdf_err_vec(self, s, d, f):
        '''error vector = SDF - FDS'''
        if f.ndim == s.ndim+1: # UHF
            assert len(f) == 2
            if s.ndim == 2: # molecular SCF or single k-point
                if self.Corth is None:
                    self.Corth = eigh(f[0], s)[1]
                sdf = cp.empty_like(f)
                s.dot(d[0]).dot(f[0], out=sdf[0])
                s.dot(d[1]).dot(f[1], out=sdf[1])
                sdf = sandwich_dot(sdf, self.Corth)
                errvec = sdf - sdf.conj().transpose(0,2,1)
            else: # k-points
                if self.Corth is None:
                    self.Corth = cp.empty_like(s)
                    for k, (fk, sk) in enumerate(zip(f[0], s)):
                        self.Corth[k] = eigh(fk, sk)[1]
                Corth = asarray(self.Corth)
                assert f.ndim == 4
                nmo = Corth.shape[-1]
                sdf = cp.empty((f.shape[0], f.shape[1], nmo, nmo), dtype=f.dtype)
                tmp = contract('Kij,Kjk->Kik', d[0], f[0])
                sdf_a = contract('Kij,Kjk->Kik', s, tmp)
                tmp = contract('Kpq,Kqj->Kpj', sdf_a, Corth)
                contract('Kpj,Kpi->Kij', tmp, Corth.conj(), out=sdf[0])

                tmp = contract('Kij,Kjk->Kik', d[1], f[1])
                sdf_b = contract('Kij,Kjk->Kik', s, tmp)
                tmp = contract('Kpq,Kqj->Kpj', sdf_b, Corth)
                contract('Kpj,Kpi->Kij', tmp, Corth.conj(), out=sdf[1])
                errvec = sdf - sdf.conj().transpose(0,1,3,2)
        else: # RHF
            assert f.ndim == s.ndim
            if f.ndim == 2: # molecular SCF or single k-point
                if self.Corth is None:
                    self.Corth = eigh(f, s)[1]
                sdf = s.dot(d).dot(f)
                sdf = sandwich_dot(sdf, self.Corth)
                errvec = sdf - sdf.conj().T
            else: # k-points
                if self.Corth is None:
                    self.Corth = cp.empty_like(s)
                    for k, (fk, sk) in enumerate(zip(f, s)):
                        self.Corth[k] = eigh(fk, sk)[1]
                sd = contract('Kij,Kjk->Kik', s, d)
                sdf = contract('Kij,Kjk->Kik', sd, f)
                Corth = asarray(self.Corth)
                sdf = contract('Kpq,Kqj->Kpj', sdf, Corth)
                sdf = contract('Kpj,Kpi->Kij', sdf, Corth.conj())
                errvec = sdf - sdf.conj().transpose(0,2,1)
        return errvec.ravel()

SCFDIIS = SCF_DIIS = DIIS = CDIIS
