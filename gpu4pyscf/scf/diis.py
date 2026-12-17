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

def _as_fock_array(x):
    '''Convert a Fock/density matrix or (alpha, beta) tuple into a plain CuPy
    ndarray, stripping CPArrayWithTag views that break cupy.asarray on tuples.'''
    if isinstance(x, (tuple, list)):
        return cp.stack([asarray(xi) for xi in x], axis=0)
    return asarray(x)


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
            return arr.get() if hasattr(arr, 'get') else np.array(arr, copy=True)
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

class ODIIS(CDIIS):
    '''Optimal-Damping Accelerated DIIS (ODIIS) for molecular SCF.

    Algorithmic pipeline per SCF cycle (strictly 2D molecular overlap; k-point /
    3D overlaps, 1-electron ``HF1e``, fractional smearing, and custom ``get_occ``
    raise ``NotImplementedError``):
      1. Soft VRAM-aware window sizing: starts at ``default_space = 15`` and
         automatically caps down toward ``min_auto_space = 8`` if the packed
         history exceeds ``max_vram_fraction = 5%`` of free GPU memory (never
         overriding an explicit user ``mf.diis_space``).
      2. Energy-aware Cances-Le Bris ODA damping on large/uphill early errors
         (capped at 2 consecutive damped cycles; downhill cycles and Pulay
         fallbacks reset the streak), preserving the existing Pulay subspace
         across damped steps so multi-vector extrapolation is retained on
         oscillating systems.
      3. Standard Pulay extrapolation (from ``gpu4pyscf.lib.diis``)
         coupled with Barzilai-Borwein (BB2) damped Anderson mixing
         ``F_new = (1 - beta) * sum_i c_i F_in^(i) + beta * sum_i c_i F_out^(i)``
         to damp charge sloshing in the orthogonal complement of the DIIS
         subspace, turning off (``beta = 1``) once ``err_max <= 5e-4`` to
         preserve superlinear local convergence.
    '''

    _cpu_unsupported = True
    default_space = 15
    min_auto_space = 8
    max_vram_fraction = 0.05
    # Low-memory SCF packs h1e/vhf as 1D arrays and omits energy hooks.
    supports_lowmem = False

    def to_cpu(self):
        raise NotImplementedError('ODIIS is not implemented in CPU mode')

    def __init__(self, mf=None, filename=None):
        if mf is not None:
            from gpu4pyscf.scf.odiis import _validate_mf_odiis
            _validate_mf_odiis(mf)
        CDIIS.__init__(self, mf, filename)
        self.space = self.default_space
        self._auto_space = True
        self._init_odiis_state()

    def _adapt_default_space(self, slot_bytes, mem_avail):
        '''Reduce the automatic default ODIIS window (15 -> down to min_auto_space=8)
        toward a soft max_vram_fraction (5%) GPU memory target for the 3 packed
        buffers per slot (AO x, AO xin, MO e). Never overrides an explicit user
        space; the 8-slot floor may exceed 5% on extreme-AO systems (separate
        from the automatic incore/host-offload decision).'''
        if not getattr(self, '_auto_space', False):
            return
        if int(self.space) != int(self.default_space):
            self._auto_space = False
            return
        slot_bytes = max(int(slot_bytes), 1)
        budget_bytes = int(self.max_vram_fraction * max(int(mem_avail), 0))
        max_slots = budget_bytes // slot_bytes
        if max_slots < self.space:
            new_space = max(int(max_slots), int(self.min_auto_space))
            if new_space < self.space:
                logger.debug(
                    self,
                    'Large system / tight GPU memory: capping default ODIIS '
                    'space from %d to %d (slot=%.1f MiB, avail=%.1f GiB)',
                    self.space, new_space, slot_bytes / (1024.0 ** 2),
                    mem_avail / (1024.0 ** 3),
                )
                self.space = new_space
        self._auto_space = False

    def _configure_storage(self, f_tril_nbytes, e_tril_nbytes, aux_full_nbytes):
        '''Size automatic default space (soft 5% free-VRAM cap within [8, 15])
        and incore/host storage using BOTH AO Fock buffers and MO error buffers.

        WHY: Each DIIS slot stores 2 packed AO Fock arrays (output ``x`` and
        input ``xin``, ``2 * f_tril_nbytes``) plus 1 packed MO error array
        (``e_tril_nbytes``), alongside auxiliary ODA/BB2 history
        (``aux_full_nbytes + 3 * f_tril_nbytes + corth_bytes``), where
        ``aux_full_nbytes`` sums the actual resident shapes of ``_prev_d``,
        ``_prev_f_raw``, and optional ``_prev_oda_f`` (2 AO matrices on RHF,
        4 on UHF, 5 on ROHF) and ``corth_bytes`` accounts for the independent
        ``_corth_ref`` gauge snapshot retained on GPU when ``incore=True``.
        Accounting for all resident AO/MO buffers prevents underestimating
        VRAM when choosing ``incore``.'''
        if self.incore is None or getattr(self, '_auto_space', False):
            mem_avail = get_avail_mem()
            slot_bytes = 2 * int(f_tril_nbytes) + int(e_tril_nbytes)
            self._adapt_default_space(slot_bytes, mem_avail)
            if self.incore is None:
                # Exact ODIIS resident footprint (space slots + auxiliary ODA/BB2
                # buffers + independent _corth_ref snapshot when incore=True).
                corth_bytes = (
                    0
                    if getattr(self, '_corth_driver_owned', False)
                    else (
                        int(self.Corth.nbytes)
                        if (self.Corth is not None and hasattr(self.Corth, 'nbytes'))
                        else 0
                    )
                )
                aux_bytes = int(aux_full_nbytes) + 3 * int(f_tril_nbytes) + corth_bytes
                est_bytes = slot_bytes * int(self.space) + aux_bytes
                # WHY: Reserve conservative headroom (mirroring upstream CDIIS) so
                # ODIIS incore buffers never starve downstream contiguous GPU
                # allocations such as DF unpack work arrays (nao*nao*blksize*8B),
                # VXC grid buffers, or CuPy pool fragmentation on tight-VRAM GPUs.
                safety_margin = max(2 * (1024 ** 3), 2 * est_bytes)
                self.incore = (est_bytes + safety_margin) < mem_avail
                if not self.incore:
                    logger.debug(self, 'Large system detected. ODIIS intermediates '
                                 'are saved in the host memory')

    def _init_odiis_state(self):
        self._e0 = None
        self._e_curr = None
        self._prev_d = None
        self._prev_e = None
        self._prev_f_raw = None
        self._prev_oda_f = None
        self._prev_f_out = None
        self._bb_prev_fin = None
        self._bb_prev_res = None
        self._damp_streak = 0

    def begin_trajectory(self, e0=None):
        '''Reset transient per-run ODA/BB2 secant and damping state at the start
        of a new SCF kernel while preserving compatible Pulay subspace vectors.'''
        self._init_odiis_state()
        self._e0 = e0

    def _reset_pulay_subspace(self):
        # Clear Pulay vectors/Gram matrix when resetting stale or incompatible history.
        lib.diis.DIIS.reset(self)

    def reset(self, mol=None):
        CDIIS.reset(self, mol=mol)
        self.Corth = None
        self._init_odiis_state()

    def _store_aux(self, arr):
        return arr.copy() if self.incore else arr.get()

    def _resolve_energy(self, d, mf, h1e, vhf):
        # Track total energy e_tot uniformly across hf._kernel, ssscf_fast,
        # ssscf, and direct ODIIS.update calls so dE = e_tot - _prev_e never
        # mixes e_tot and e_elec (which differ by mf.energy_nuc()).
        if self._e_curr is not None:
            e_tot = self._e_curr
            self._e_curr = None
            return e_tot
        if (mf is not None and h1e is not None and vhf is not None
                and getattr(d, 'ndim', None) == getattr(vhf, 'ndim', None)):
            if getattr(mf, 'with_solvent', None) is not None and getattr(vhf, 'v_solvent', None) is None:
                return None
            return float(mf.energy_tot(d, h1e, vhf))
        return None

    def record_raw_fock(self, d, f_raw, mf=None, h1e=None, vhf=None,
                        oda_dm=None, oda_fock=None):
        '''Record unshifted (D, E_tot(D), F_raw(D)) on pre-DIIS cycles (cycle < diis_start_cycle).

        WHY:
          1. Cances-Le Bris ODA requires the raw unshifted Kohn-Sham/Fock matrix
             (or spin-resolved (F_a, F_b) on ROHF/ROKS) so s0 = Tr[(D - D_prev) F_raw(D_prev)]
             equals the exact directional derivative along (1 - lam)*D_prev + lam*D.
          2. Storing the unshifted pre-DIIS Fock in _prev_f_out prevents Cycle-1
             BB2 xin0 from falling back to level-shifted fock_last when mf.level_shift != 0.
        '''
        d_arr = _as_fock_array(oda_dm if oda_dm is not None else d)
        if d_arr.ndim < 2:
            return
        f_arr = _as_fock_array(f_raw)
        oda_f_arr = _as_fock_array(oda_fock) if oda_fock is not None else None
        nao_tmp = int(f_arr.shape[-1])
        nmat_tmp = int(f_arr.size // max(nao_tmp * nao_tmp, 1))
        f_tril_nbytes = nmat_tmp * (nao_tmp * (nao_tmp + 1) // 2) * int(f_arr.dtype.itemsize)
        aux_full_nbytes = (
            int(d_arr.nbytes) + int(f_arr.nbytes)
            + (int(oda_f_arr.nbytes) if oda_f_arr is not None else 0)
        )
        self._configure_storage(f_tril_nbytes, f_tril_nbytes, aux_full_nbytes)
        e_tot = self._resolve_energy(d_arr, mf, h1e, vhf)
        if e_tot is None and self._e0 is not None and self._prev_e is None:
            e_tot = self._e0
        nao = int(f_arr.shape[-1])
        self._damp_streak = 0
        self._bb_prev_fin = None
        self._bb_prev_res = None
        self._prev_d = self._store_aux(d_arr)
        self._prev_e = e_tot
        self._prev_f_raw = self._store_aux(f_arr)
        self._prev_oda_f = (
            self._store_aux(oda_f_arr) if oda_f_arr is not None else None
        )
        self._prev_f_out = self._store_aux(pack_tril(f_arr.reshape(-1, nao, nao)).ravel())

    def _oda_lambda(self, d, f_oda_curr, e_tot, f_oda_prev):
        '''Cances-Le Bris optimal damping factor along the secant D_prev -> D.

        WHY: Along D(lam) = (1 - lam) D_prev + lam D, the exact directional
        energy derivative at the endpoints is:
          - RHF/RKS:  s_0 = Re Tr[(D - D_prev)^H F_raw(D_prev)],
                      s_1 = Re Tr[(D - D_prev)^H F_raw(D)]
          - UHF/UKS & ROHF/ROKS (spin-resolved):
                      s_0 = Re Tr[dD_a^H F_a(D_prev) + dD_b^H F_b(D_prev)],
                      s_1 = Re Tr[dD_a^H F_a(D)      + dD_b^H F_b(D)].
        (ROHF must use spin-resolved (F_a, F_b) rather than the Roothaan
        effective Fock matrix, whose trace with dD_tot can flip sign on open
        shells.) Using raw unshifted Fock matrices ensures s_0 < 0, s_1 > 0
        yields the convex quadratic-secant minimizer capped from above at 0.75
        (without an uphill lower clamp). Only damps when total energy rose
        (dE > 0) so downhill steps stay undamped.
        '''
        if e_tot is None:
            return 1.0
        if self._prev_d is not None and self._prev_e is not None:
            dE = e_tot - self._prev_e
            if dE <= 0.0:
                return 1.0
            if f_oda_curr is not None and f_oda_prev is not None:
                prev_d_gpu = cp.asarray(self._prev_d)
                prev_f_gpu = cp.asarray(f_oda_prev)
                if d.shape == prev_d_gpu.shape and d.shape == f_oda_curr.shape == prev_f_gpu.shape:
                    dD_flat = (d - prev_d_gpu).ravel()
                    # Flatten to 1D and call cuBLAS cp.vdot (= sum(dD.conj() * F)).
                    s0 = float(cp.vdot(dD_flat, prev_f_gpu.ravel()).real)
                    s1 = float(cp.vdot(dD_flat, f_oda_curr.ravel()).real)
                    if s0 < -1e-12 and s1 > 1e-12:
                        # WHY: On a convex quadratic secant (s0 < 0 < s1), the
                        # interior minimizer lam* = -s0 / (s1 - s0) strictly
                        # lowers energy on (0, 2*lam*); enforcing a hard lower
                        # floor above 2*lam* can turn a descending ODA mix into
                        # an uphill step. Cap only from above at 0.75.
                        return float(min(-s0 / (s1 - s0), 0.75))
        return 1.0

    def _bb_beta(self, f_in_flat, f_out_flat, f_in_host=None):
        '''Barzilai-Borwein (BB2) spectral mixing step for damped Anderson/DIIS.

        WHY: Standard Pulay DIIS extrapolates the output Fock matrices with
        unit mixing (beta = 1), which leaves modes in the orthogonal complement
        of the DIIS subspace undamped and can trigger charge sloshing on small-
        gap or polarizable molecules. Computing the type-2 BB secant step
            beta = clip(-Re(<dF_in, dR>) / ||dR||^2, 0.25, 1.0)
        (with R = F_out - F_in) supplies damped Anderson mixing
            F_new = (1 - beta) sum_i c_i F_in^(i) + beta sum_i c_i F_out^(i)
        when the fixed-point map overshoots, returns beta = 1 on well-behaved
        steps, and is disabled for err_max <= 5e-4 to preserve superlinear
        asymptotic DIIS convergence.
        '''
        res = f_out_flat - f_in_flat
        beta = 1.0
        if self._bb_prev_fin is not None and self._bb_prev_res is not None:
            prev_fin = cp.asarray(self._bb_prev_fin)
            prev_res = cp.asarray(self._bb_prev_res)
            if prev_fin.shape == f_in_flat.shape and prev_res.shape == res.shape:
                df_in = f_in_flat - prev_fin
                dr = res - prev_res
                dr2 = float(cp.vdot(dr, dr).real)
                if dr2 > 1e-24:
                    num = -float(cp.vdot(df_in, dr).real)
                    if num > 1e-24:
                        beta = float(np.clip(num / dr2, 0.25, 1.0))
        # WHY: Reuse the already-resident host buffer when incore=False uploaded
        # _prev_f_out to GPU, avoiding a redundant full-tril D2H transfer.
        if (not self.incore) and f_in_host is not None:
            self._bb_prev_fin = f_in_host.copy()
        else:
            self._bb_prev_fin = self._store_aux(f_in_flat)
        self._bb_prev_res = self._store_aux(res)
        return beta

    def _seed_single(self, f_in_flat, f_tril, errvec):
        self._reset_pulay_subspace()
        if (
            self._bb_prev_fin is not None
            and getattr(self._bb_prev_fin, 'shape', None) == f_in_flat.shape
            and isinstance(self._bb_prev_fin, cp.ndarray) == bool(self.incore)
        ):
            self._buffer['xin0'] = self._bb_prev_fin
        else:
            self._store('xin0', f_in_flat)
        lib.diis.DIIS.update(self, f_tril, xerr=errvec)

    def _record_step(self, d_oda, e_tot, f_raw, f_oda_curr, f_ret, nao, f_ret_tril=None):
        self._prev_d = self._store_aux(d_oda)
        self._prev_e = e_tot
        # Keep raw Fock F(D) separate from the diagonalized/extrapolated f_ret
        # so next cycle's ODA slope s0 uses F_raw(D_prev) while BB2 uses f_ret.
        self._prev_f_raw = self._store_aux(f_raw)
        self._prev_oda_f = (
            self._store_aux(f_oda_curr) if (f_oda_curr is not None and f_oda_curr is not f_raw) else None
        )
        if f_ret_tril is None:
            f_ret_tril = pack_tril(f_ret.reshape(-1, nao, nao)).ravel()
        self._prev_f_out = self._store_aux(f_ret_tril.ravel())
        return f_ret

    def update(self, s, d, f, mf=None, h1e=None, vhf=None, *args, **kwargs):
        if mf is not None:
            from gpu4pyscf.scf.odiis import _validate_mf_odiis
            _validate_mf_odiis(mf)
        if s is None or getattr(s, 'ndim', None) != 2:
            raise NotImplementedError('ODIIS requires a 2D molecular overlap matrix')
        is_roothaan_only = (
            getattr(f, 'focka', None) is not None and kwargs.get('oda_dm', None) is None
        )
        if cp.iscomplexobj(d) or cp.iscomplexobj(f):
            s = s.astype(cp.complex128, copy=False)
            d = d.astype(cp.complex128, copy=False)
            f = f.astype(cp.complex128, copy=False)

        errvec = self._sdf_err_vec(s, d, f)
        nao, nmo = self.Corth.shape[-2:]
        f = _as_fock_array(f)
        d = _as_fock_array(d)
        nmat_f = int(f.size // max(nao * nao, 1))
        nmat_e = int(errvec.size // max(nmo * nmo, 1))
        f_tril_nbytes = nmat_f * (nao * (nao + 1) // 2) * int(f.dtype.itemsize)
        e_tril_nbytes = nmat_e * (nmo * (nmo + 1) // 2) * int(errvec.dtype.itemsize)

        oda_dm_kw = kwargs.get('oda_dm', None)
        oda_f_kw = kwargs.get('oda_fock', None)
        d_oda = _as_fock_array(oda_dm_kw) if oda_dm_kw is not None else d
        if cp.iscomplexobj(d) or cp.iscomplexobj(f):
            d_oda = d_oda.astype(cp.complex128, copy=False)

        if is_roothaan_only:
            f_oda_curr = None
        elif oda_f_kw is not None:
            f_oda_curr = _as_fock_array(oda_f_kw)
            if cp.iscomplexobj(f_oda_curr) or cp.iscomplexobj(d_oda):
                f_oda_curr = f_oda_curr.astype(cp.complex128, copy=False)
        else:
            f_oda_curr = f

        aux_full_nbytes = (
            int(d_oda.nbytes) + int(f.nbytes)
            + (int(f_oda_curr.nbytes) if (f_oda_curr is not None and f_oda_curr is not f) else 0)
        )
        self._configure_storage(f_tril_nbytes, e_tril_nbytes, aux_full_nbytes)
        # Check Corth AFTER _sdf_err_vec and _configure_storage so auto-rebuilt
        # Corth is verified against prior history and offloaded snapshots stay on host.
        self._check_corth_gauge()
        errvec = pack_tril(errvec.reshape(-1, nmo, nmo))
        f_tril = pack_tril(f.reshape(-1, nao, nao))

        err_flat = errvec.ravel()
        f_flat = f_tril.ravel()
        err_max = float(cp.max(cp.abs(err_flat)))
        e_tot = self._resolve_energy(d_oda, mf, h1e, vhf)

        # WHY: Defer loading offloaded previous Fock matrices and computing BB2
        # until residual/damping guards confirm they are needed, avoiding idle
        # host-to-GPU transfers and vdot syncs during final convergence cycles.
        oda_thresh = 0.05
        has_damp = bool(self.damp) and abs(self.damp) >= 1e-6
        ref_e_c1 = self._prev_e if self._prev_e is not None else self._e0
        need_c1_damp = (
            self.get_num_vec() == 0
            and ((ref_e_c1 is None) or (e_tot is None) or (e_tot > ref_e_c1))
        )
        # WHY: Gate full offloaded _prev_f_raw / _prev_oda_f H2D uploads on the
        # exact ODA eligibility conditions (uphill energy, streak < 2, prior
        # density available, non-Roothaan-only) so downhill large-error cycles
        # skip 576 MB host-to-GPU uploads on 6000-AO UHF systems.
        ref_e_oda = self._prev_e
        need_oda = (
            err_max > oda_thresh
            and (not is_roothaan_only)
            and self._damp_streak < 2
            and self._prev_d is not None
            and e_tot is not None
            and ref_e_oda is not None
            and e_tot > ref_e_oda
        )
        need_bb2 = (err_max > 5e-4)

        f_prev = kwargs.get('f_prev', None)
        f_raw_kw = kwargs.get('f_raw_prev', None)
        has_compat_prev_out = (
            self._prev_f_out is not None
            and getattr(self._prev_f_out, 'shape', None) == f_flat.shape
        )
        def _load_f_prev_raw():
            if f_raw_kw is not None:
                return _as_fock_array(f_raw_kw)
            if self._prev_f_raw is not None:
                cand_raw = _as_fock_array(self._prev_f_raw)
                return cand_raw if cand_raw.shape == f.shape else None
            if f_prev is not None:
                cand_prev = _as_fock_array(f_prev)
                return cand_prev if cand_prev.shape == f.shape else None
            return None

        # WHY: Only load full offloaded _prev_f_raw eagerly when ODA without
        # separate spin Fock (non-ROHF), Cycle-1 damping, or an explicit damp/
        # BB2 step lacking compatible packed _prev_f_out actually needs it;
        # ROHF ODA uploads the Roothaan Fock lazily only if lam < 1.0.
        need_f_prev_raw = (
            (need_oda and (oda_f_kw is None or not has_compat_prev_out))
            or need_c1_damp
            or (has_damp and not has_compat_prev_out)
            or (need_bb2 and not has_compat_prev_out)
        )
        f_prev_raw = _load_f_prev_raw() if need_f_prev_raw else None

        prev_out_gpu = None
        prev_out_host = (
            self._prev_f_out
            if (has_compat_prev_out and isinstance(self._prev_f_out, np.ndarray))
            else None
        )
        f_in_flat = f_flat
        if need_oda or need_c1_damp or need_bb2:
            if has_compat_prev_out:
                prev_out_gpu = asarray(self._prev_f_out)
                f_in_flat = prev_out_gpu
            elif f_prev_raw is not None and f_prev_raw.shape == f.shape:
                f_in_flat = pack_tril(f_prev_raw.reshape(-1, nao, nao)).ravel()
            elif f_prev is not None:
                cand_prev = _as_fock_array(f_prev)
                if cand_prev.shape == f.shape:
                    f_in_flat = pack_tril(cand_prev.reshape(-1, nao, nao)).ravel()

        if need_bb2:
            bb_beta = self._bb_beta(f_in_flat, f_flat, f_in_host=prev_out_host)
        else:
            bb_beta = 1.0
            # Reset BB2 secant pair while disabled so a later residual rebound
            # above 5e-4 starts cleanly with bb_beta=1.0 on the first rebound
            # step rather than mixing stale non-consecutive secant history.
            self._bb_prev_fin = None
            self._bb_prev_res = None

        # 1) Energy-aware ODA damping for large early errors (capped at 2
        # genuinely executed consecutive damped steps; non-damped downhill
        # cycles reset _damp_streak to 0 so a subsequent bounce can still damp).
        if need_oda:
            f_oda_prev = (
                (_as_fock_array(self._prev_oda_f) if self._prev_oda_f is not None else None)
                if oda_f_kw is not None
                else f_prev_raw
            )
            lam = self._oda_lambda(d_oda, f_oda_curr, e_tot, f_oda_prev)
            if lam < 1.0:
                if f_prev_raw is None:
                    f_prev_raw = _load_f_prev_raw()
                if f_prev_raw is not None:
                    self._damp_streak += 1
                    # INVARIANT: Never unconditionally clear Pulay history on ODA
                    # steps; with streak resets every 3rd cycle, clearing flushes
                    # multi-vector extrapolation on oscillating systems.
                    if self.get_num_vec() == 0:
                        self._seed_single(f_in_flat, f_tril, errvec)
                    f_damp = lam * f + (1.0 - lam) * f_prev_raw
                    return self._record_step(d_oda, e_tot, f, f_oda_curr, f_damp, nao)
            self._damp_streak = 0
        else:
            self._damp_streak = 0

        # 2) First-DIIS-cycle moderate-error damping only when the preceding
        # Roothaan step raised energy relative to the immediately previous cycle
        # (handles both default diis_start_cycle == 1 and diis_start_cycle > 1).
        if need_c1_damp and f_prev_raw is not None:
            ref_e = self._prev_e if self._prev_e is not None else self._e0
            if (ref_e is None) or (e_tot is None) or (e_tot > ref_e):
                self._damp_streak += 1
                self._seed_single(f_in_flat, f_tril, errvec)
                f_c1 = 0.5 * f + 0.5 * f_prev_raw
                return self._record_step(d_oda, e_tot, f, f_oda_curr, f_c1, nao)

        # 3) Pulay extrapolation (honoring self.damp = mf.diis_damp
        # against the unshifted previous Fock matrix) + BB2 spectral mixing.
        # Reuse prev_out_gpu when BB2 already uploaded _prev_f_out (1 H2D vs 3).
        if has_damp and has_compat_prev_out:
            f_prev_packed = prev_out_gpu if prev_out_gpu is not None else asarray(self._prev_f_out)
            f_prev_unshifted = unpack_tril(
                f_prev_packed.reshape(-1, f_tril.shape[-1])
            ).reshape(f.shape)
            f_pulay = f * (1.0 - self.damp) + f_prev_unshifted * self.damp
            f_pulay_tril = pack_tril(f_pulay.reshape(-1, nao, nao))
        elif has_damp and f_prev_raw is not None:
            f_pulay = f * (1.0 - self.damp) + f_prev_raw * self.damp
            f_pulay_tril = pack_tril(f_pulay.reshape(-1, nao, nao))
        else:
            f_pulay_tril = f_tril

        # Clear incompatible Pulay history BEFORE writing xin into slot 0 when
        # a caller reuses an external ODIIS across overlap-rank (nmo) or nao changes.
        if self._bookkeep:
            ref_slot = self._bookkeep[-1]
            x_old = self._buffer.get('x%d' % ref_slot)
            e_old = self._buffer.get('e%d' % ref_slot)
            if ((x_old is not None and int(np.size(x_old)) != int(f_pulay_tril.size))
                    or (e_old is not None and int(np.size(e_old)) != int(errvec.size))):
                self._reset_pulay_subspace()
        # WHY: Reconcile any cross-run diis.space expansion/shrink BEFORE
        # computing slot so xin{slot} stays aligned with _push_vec (and is not
        # wiped if shrinking space triggers _clear_history).
        self._sync_space_capacity()
        slot = self._next_slot()
        if need_bb2:
            if (
                self._bb_prev_fin is not None
                and getattr(self._bb_prev_fin, 'shape', None) == f_in_flat.shape
                and isinstance(self._bb_prev_fin, cp.ndarray) == bool(self.incore)
            ):
                # WHY: Reuse the fresh private buffer just stored in _bb_prev_fin
                # instead of keeping a duplicate packed Fock copy across get_veff.
                self._buffer['xin%d' % slot] = self._bb_prev_fin
            elif (not self.incore) and prev_out_host is not None and self._diisfile is None:
                self._buffer['xin%d' % slot] = prev_out_host.copy()
            else:
                self._store('xin%d' % slot, f_in_flat)
        elif has_compat_prev_out:
            # WHY: Keep this slot's true packed input directly in its existing
            # resident memory space (host when offloaded, 0 H2D upload) so later
            # residual rebounds can re-enable BB2 once a fresh secant forms.
            self._buffer['xin%d' % slot] = self._prev_f_out.copy()
        else:
            self._store('xin%d' % slot, f_flat)

        if lib.diis.DIIS.update is lib.diis._ORIG_DIIS_UPDATE:
            xnew = lib.diis.DIIS._update_owned(self, f_pulay_tril, xerr=errvec, own_x=True, own_xerr=True)
        else:
            xnew = asarray(lib.diis.DIIS.update(self, f_pulay_tril, xerr=errvec))

        # Apply BB2 mixing only when err_max > 5e-4 so asymptotic Pulay
        # superlinear convergence near the fixed point remains undamped.
        if (bb_beta < 1.0 and need_bb2
                and self._last_c is not None and len(self._last_slots) > 1
                and all(
                    ('xin%d' % s_i) in self._buffer
                    and self._buffer['xin%d' % s_i].shape == f_flat.shape
                    for s_i in self._last_slots
                )):
            f_in_mix = 0.0
            for s_idx, ci in zip(self._last_slots, self._last_c):
                if abs(ci) > 1e-15:
                    f_in_mix = f_in_mix + self._buffer['xin%d' % s_idx] * ci
            if hasattr(f_in_mix, 'dtype') and f_in_mix.dtype != xnew.dtype:
                if (not np.iscomplexobj(xnew)) and np.iscomplexobj(f_in_mix):
                    f_in_mix = f_in_mix.real
                f_in_mix = f_in_mix.astype(xnew.dtype, copy=False)
            xnew = ((1.0 - bb_beta) * cp.asarray(f_in_mix).reshape(xnew.shape) + bb_beta * xnew).astype(
                xnew.dtype, copy=False
            )

        if self.rollback > 0 and len(self._bookkeep) == self.space:
            self._bookkeep = self._bookkeep[-self.rollback:]
        f_ret = unpack_tril(xnew).reshape(f.shape)
        return self._record_step(d_oda, e_tot, f, f_oda_curr, f_ret, nao, xnew)


SCFDIIS = SCF_DIIS = DIIS = CDIIS
