# Copyright 2021-2026 The PySCF Developers. All Rights Reserved.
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
# Author: Jiashu Liang <jsliang25@gmail.com>
#

"""SSSCF_FAST: First-order hybrid ODIIS -> GDM SCF solver for molecular SCF.

Overview (strictly first-order; zero 2nd-order response / stability calls):
  1. Front-end: ``ODIIS`` (standard Pulay KKT, soft VRAM-capped
     ``space <= 15``, coupled Cances-Le Bris ODA + BB2 damped Anderson mixing).
  2. Optional Cycle-1 frontier symmetry-breaking rotation (``0.015 rad``,
     Lowdin ``S^{1/2} C`` atomic-IPR frontier selection, 0 extra ``get_veff``;
     disable via ``break_symmetry=False`` or ``symmetry_seed=0.0``).
  3. Three first-order switching triggers into shared ``gpu4pyscf.scf.gdm``
     continuation (with quadratic-curvature line-search reset and single-active-
     spin channel support):
       a. Cycle ceiling (``step_limit = 30``).
       b. Orbital-gradient stagnation (``stag_window = 10`` cycles without a 2x drop).
       c. Finite-history secant curvature estimate ``subh_lam4`` in the
          Grassmannian tangent space (``m = 4`` history, Grassmann chord-locality
          guard ``S2 <= 2 * T2``, 0 extra ``get_veff`` mid-run; plus an optional
          stationary Koopmans-Davidson check (up to 3 steps and 6 extra
          ``get_veff`` calls including central differences) when corresponding-
          orbital singlet stripping exposes an exchange-softened chord outside
          the secant span): when
          ``norm_gorb <= 0.015``, ``asym_ratio < 0.25``, and ``lam4 < lam_tol``
          (``-1.5e-4 Ha`` at stationarity, ``-max(2e-3, norm_gorb)`` mid-run),
          backtracks unitary kicks over ``(kick_angle, 0.20*kick_angle,
          0.003)`` rad (paired ``(+mag, -mag)`` at
          stationary saddles, ``+mag`` only when non-stationary) before GDM.
"""

from contextlib import contextmanager
import inspect
import math
import numpy as np
from scipy.linalg import expm
import cupy as cp
from pyscf.data.nist import HARTREE2EV
from pyscf.scf import chkfile
from gpu4pyscf.lib import logger, utils
from gpu4pyscf.lib.cupy_helper import (
    CPArrayWithTag, asarray, eigh as gpu_eigh, get_avail_mem, tag_array,
)
from gpu4pyscf.scf import diis as diis_mod

__all__ = ['SSSCF_FAST', 'ssscf_fast']

# Geometry-only PCM/SMD cavity matrices (O(N_grid^2) dense S, D, K_LU, etc.)
# are built once in PCM.build()/SMD.build() and never mutated in place by
# _get_vind(), which only rebinds 1D density-dependent vectors (q, q_sym, v_grids).
# Sharing references to fixed matrices avoids multi-GB GPU OOMs during trials.
_FIXED_SOLVENT_INTERMEDIATES = frozenset({
    'S', 'D', 'A', 'K_LU', 'K_LU_pivot', 'f_epsilon',
})


def _should_offload_to_host():
    """Return True when free GPU VRAM is below 4 GiB so secondary secant history
    (dm_hist, f_hist) and best_state snapshots are stored in CPU host memory
    (freeing ~450 MiB for contiguous DF/VXC work on VRAM-tight GPUs while
    imposing zero overhead on high-VRAM GPUs)."""
    return get_avail_mem() < 4 * (1024 ** 3)


def _copy_array_for_storage(arr, to_host=False):
    if arr is None:
        return None
    if isinstance(arr, tuple):
        return tuple(_copy_array_for_storage(x, to_host=to_host) for x in arr)
    if isinstance(arr, list):
        return [_copy_array_for_storage(x, to_host=to_host) for x in arr]
    if not hasattr(arr, 'copy'):
        return arr
    if to_host:
        return cp.asnumpy(arr) if isinstance(arr, cp.ndarray) else arr.copy()
    return arr.copy()


def _commit_physical_semicanonical_orbitals(mf, state, fock_raw):
    """Semi-canonicalize occupied and virtual subspaces on the undamped physical
    Fock matrix ``fock_raw`` at direct DIIS convergence exit (preserving density
    ``D`` identically) so ``mo_energy``, ``scf_summary['gap']``, ``callback``,
    and ``chkfile`` never report damped ``fock_in`` eigenvalues."""
    mo_coeff = state['mo_coeff']
    occ_np = state['occ_np']
    if mo_coeff is None or occ_np is None or fock_raw is None:
        return

    def _semi_one(c_sp, fk_sp, occ_1d):
        c_arr = cp.asarray(c_sp)
        fk_arr = cp.asarray(fk_sp)
        occ_mask = np.asarray(occ_1d) > 0.5
        vir_mask = ~occ_mask
        c_parts, e_parts, o_parts = [], [], []
        if np.any(occ_mask):
            co = c_arr[:, occ_mask]
            foo = co.conj().T @ (fk_arr @ co)
            eo, uo = gpu_eigh(0.5 * (foo + foo.conj().T))
            c_parts.append(co @ uo)
            e_parts.append(cp.real(eo))
            o_parts.append(np.asarray(occ_1d, dtype=np.float64)[occ_mask])
        if np.any(vir_mask):
            cv = c_arr[:, vir_mask]
            fvv = cv.conj().T @ (fk_arr @ cv)
            ev, uv = gpu_eigh(0.5 * (fvv + fvv.conj().T))
            c_parts.append(cv @ uv)
            e_parts.append(cp.real(ev))
            o_parts.append(np.asarray(occ_1d, dtype=np.float64)[vir_mask])
        return (
            cp.concatenate(c_parts, axis=1),
            cp.concatenate(e_parts, axis=0),
            np.concatenate(o_parts, axis=0),
        )

    if _is_uhf_coeff(mo_coeff):
        c0, e0, o0 = _semi_one(mo_coeff[0], fock_raw[0], occ_np[0])
        c1, e1, o1 = _semi_one(mo_coeff[1], fock_raw[1], occ_np[1])
        state['mo_coeff'] = cp.stack([c0, c1], axis=0)
        state['mo_energy'] = cp.stack([e0, e1], axis=0)
        occ_new = np.stack([o0, o1], axis=0)
    else:
        c0, e0, occ_new = _semi_one(mo_coeff, fock_raw, occ_np)
        state['mo_coeff'] = c0
        state['mo_energy'] = e0
    state['occ_np'] = occ_new
    state['mo_occ'] = cp.asarray(occ_new)
    _refresh_scf_summary_gap(mf, state['mo_energy'], occ_new)


def _restore_array_to_gpu(arr):
    if isinstance(arr, np.ndarray):
        return cp.asarray(arr)
    if isinstance(arr, tuple):
        return tuple(_restore_array_to_gpu(x) for x in arr)
    if isinstance(arr, list):
        return [_restore_array_to_gpu(x) for x in arr]
    return arr


def _copy_vhf_preserving_tags(vhf, to_host=False, _shared=None):
    """Copy a potential array while preserving ``CPArrayWithTag`` metadata
    (``.ecoul``, ``.vj``, ``.vk``, ``.exc``, ``.v_solvent``, ``.e_solvent``),
    which plain ``cupy.ndarray.copy()`` drops. When ``to_host=True``, stores
    both the array and nested tagged arrays in host NumPy memory so large
    VRAM-tight molecules do not pin extra AO matrices on GPU."""
    if vhf is None:
        return None
    if _shared is not None and id(vhf) in _shared:
        return _shared[id(vhf)]
    if isinstance(vhf, tuple):
        return tuple(_copy_vhf_preserving_tags(x, to_host=to_host, _shared=_shared) for x in vhf)
    if isinstance(vhf, list):
        return [_copy_vhf_preserving_tags(x, to_host=to_host, _shared=_shared) for x in vhf]
    if not hasattr(vhf, 'copy'):
        return vhf
    v_copy = _copy_array_for_storage(vhf, to_host=to_host)
    meta = getattr(vhf, '__dict__', None)
    if meta:
        copied_meta = {
            k: _copy_vhf_preserving_tags(val, to_host=to_host, _shared=_shared)
            for k, val in meta.items()
        }
        if to_host:
            return ('_host_vhf_tagged', v_copy, copied_meta)
        v_copy = tag_array(v_copy, **copied_meta)
    return v_copy


def _restore_vhf_to_gpu(vhf, _shared=None):
    """Restore a ``_copy_vhf_preserving_tags(..., to_host=True)`` snapshot back
    to a GPU ``CPArrayWithTag`` (no-op for already-on-GPU potentials)."""
    if _shared is not None and id(vhf) in _shared:
        return _shared[id(vhf)]
    if (
        isinstance(vhf, tuple)
        and len(vhf) == 3
        and isinstance(vhf[0], str)
        and vhf[0] == '_host_vhf_tagged'
    ):
        _, v_host, host_meta = vhf
        gpu_meta = {k: _restore_vhf_to_gpu(val, _shared=_shared) for k, val in host_meta.items()}
        return tag_array(cp.asarray(v_host), **gpu_meta)
    if isinstance(vhf, tuple):
        return tuple(_restore_vhf_to_gpu(x, _shared=_shared) for x in vhf)
    if isinstance(vhf, list):
        return [_restore_vhf_to_gpu(x, _shared=_shared) for x in vhf]
    if isinstance(vhf, np.ndarray):
        return cp.asarray(vhf)
    return vhf


def _snapshot_best_state(mf, mo_coeff, mo_energy, mo_occ, fock_raw, vhf, e_tot, to_host=False):
    copy_solv = True if to_host else (not _is_native_replacing_solvent(getattr(mf, 'with_solvent', None), mf=mf))
    mf_snap = _snapshot_mf_state(mf, to_host=to_host, copy_arrays=copy_solv)
    # Share the single copied solvent potential when vhf.v_solvent aliases
    # mf.with_solvent.v (native PCM/SMD contract), saving 288 MB copy/D2H.
    shared = None
    ws = getattr(mf, 'with_solvent', None)
    ws_v_orig = getattr(ws, 'v', None) if ws is not None else None
    if ws_v_orig is not None and mf_snap.get('ws_v') is not None:
        shared = {id(ws_v_orig): mf_snap['ws_v']}
    return (
        _copy_array_for_storage(mo_coeff, to_host=to_host),
        _copy_array_for_storage(mo_energy, to_host=to_host),
        _copy_array_for_storage(mo_occ, to_host=to_host),
        _copy_array_for_storage(fock_raw, to_host=to_host),
        _copy_vhf_preserving_tags(vhf, to_host=to_host, _shared=shared),
        float(e_tot),
        mf_snap,
    )


def _offload_best_state_to_host(best_state):
    """Move an on-GPU ``best_state`` snapshot (including independent solvent
    copies, while keeping fixed cavity-matrix aliases intact) to CPU host
    memory in a dedicated frame so unpacked GPU arrays are freed immediately."""
    if best_state is None or not isinstance(best_state[0], cp.ndarray):
        return best_state
    mc_b, me_b, mo_b, fk_b, vhf_b, e_b, snap_b = best_state
    shared = None
    if isinstance(snap_b, dict):
        fixed_keys = globals().get(
            '_FIXED_SOLVENT_INTERMEDIATES',
            ('S', 'D', 'A', 'K_LU', 'K_LU_pivot', 'f_epsilon'),
        )
        new_snap = dict(snap_b)
        off_keys = set(new_snap.get('_host_gpu_keys', ()))
        off_inter = set(new_snap.get('_host_gpu_inter_keys', ()))
        orig_ws_v = new_snap.get('ws_v')
        for field in ('ws_e', 'ws_v', 'ws_e_cds'):
            val = new_snap.get(field)
            if isinstance(val, cp.ndarray):
                new_snap[field] = _copy_array_for_storage(val, to_host=True)
                off_keys.add(field)
        if isinstance(orig_ws_v, cp.ndarray) and new_snap.get('ws_v') is not None:
            shared = {id(orig_ws_v): new_snap['ws_v']}
        inter = new_snap.get('ws_inter')
        if isinstance(inter, dict):
            new_inter = {}
            for k, v in inter.items():
                if (k not in fixed_keys) and isinstance(v, cp.ndarray):
                    new_inter[k] = _copy_array_for_storage(v, to_host=True)
                    off_inter.add(k)
                else:
                    new_inter[k] = v
            new_snap['ws_inter'] = new_inter
        if off_keys:
            new_snap['_host_gpu_keys'] = frozenset(off_keys)
        if off_inter:
            new_snap['_host_gpu_inter_keys'] = frozenset(off_inter)
        snap_out = new_snap
    else:
        snap_out = snap_b
    return (
        _copy_array_for_storage(mc_b, to_host=True),
        _copy_array_for_storage(me_b, to_host=True),
        _copy_array_for_storage(mo_b, to_host=True),
        _copy_array_for_storage(fk_b, to_host=True),
        _copy_vhf_preserving_tags(vhf_b, to_host=True, _shared=shared),
        e_b,
        snap_out,
    )


def _restore_best_state(mf, best_state):
    mc_s, me_s, mo_s, fk_s, vhf_s, e_s, best_snap = best_state
    _restore_mf_state(mf, best_snap)
    shared = None
    ws = getattr(mf, 'with_solvent', None)
    if (
        ws is not None
        and isinstance(best_snap, dict)
        and best_snap.get('ws_v') is not None
        and getattr(ws, 'v', None) is not None
    ):
        shared = {id(best_snap['ws_v']): ws.v}
    return (
        _restore_array_to_gpu(mc_s),
        _restore_array_to_gpu(me_s),
        _restore_array_to_gpu(mo_s),
        _restore_array_to_gpu(fk_s),
        _restore_vhf_to_gpu(vhf_s, _shared=shared),
        e_s,
    )


def _is_unmodified_builtin_func(fn, mod_name, qualname):
    return diis_mod._is_unmodified_builtin_func(fn, mod_name, qualname)


def _is_native_get_grad(mf):
    """Return True iff ``mf.get_grad`` resolves to unmodified built-in RHF/UHF ``get_grad``."""
    if 'get_grad' in getattr(mf, '__dict__', {}):
        return False
    for cls in type(mf).__mro__:
        if 'get_grad' in cls.__dict__:
            raw = cls.__dict__['get_grad']
            fn = raw.__func__ if isinstance(raw, staticmethod) else raw
            if mf.istype('UHF'):
                return _is_unmodified_builtin_func(fn, 'gpu4pyscf.scf.uhf', 'UHF.get_grad')
            return _is_unmodified_builtin_func(fn, 'gpu4pyscf.scf.hf', 'get_grad')
    return False


def _is_native_replacing_solvent(ws, mf=None):
    """Return True only when ``ws`` is an unmodified built-in GPU PCM/SMD object
    whose ``kernel``/``_get_vind`` strictly replace ``e``, ``v``, and
    ``_intermediates`` entries by assignment, AND (when ``mf`` is provided)
    ``mf`` uses unmodified built-in SCF/2e/energy hooks that cannot mutate
    ``ws`` buffers in place during trial evaluations."""
    if ws is None:
        return False
    import sys
    pcm_mod = sys.modules.get('gpu4pyscf.solvent.pcm')
    smd_mod = sys.modules.get('gpu4pyscf.solvent.smd')
    pcm_cls = getattr(pcm_mod, 'PCM', None) if pcm_mod is not None else None
    smd_cls = getattr(smd_mod, 'SMD', None) if smd_mod is not None else None
    ws_cls = type(ws)
    if ws_cls is None or (ws_cls is not pcm_cls and ws_cls is not smd_cls):
        return False
    ws_dict = getattr(ws, '__dict__', {})
    if 'kernel' in ws_dict or '_get_vind' in ws_dict:
        return False
    if not (
        _is_unmodified_builtin_func(getattr(ws_cls, 'kernel', None), 'gpu4pyscf.solvent.pcm', 'PCM.kernel')
        and _is_unmodified_builtin_func(getattr(ws_cls, '_get_vind', None), 'gpu4pyscf.solvent.pcm', 'PCM._get_vind')
    ):
        return False
    if mf is None:
        return True
    mf_dict = getattr(mf, '__dict__', {})
    if any(
        k in mf_dict
        for k in ('get_veff', 'get_fock', 'get_j', 'get_k', 'get_jk', 'energy_elec', 'energy_tot', 'energy_nuc', 'make_rdm1')
    ):
        return False
    wdf = getattr(mf, 'with_df', None)
    if wdf is not None:
        if 'get_jk' in getattr(wdf, '__dict__', {}) or not (
            _is_unmodified_builtin_func(getattr(type(wdf), 'get_jk', None), 'gpu4pyscf.df.df', 'DF.get_jk')
            or _is_unmodified_builtin_func(getattr(type(wdf), 'get_jk', None), 'pyscf.df.df', 'DF.get_jk')
        ):
            return False
    from gpu4pyscf.scf.hf import _is_native_get_fock
    if not _is_native_get_fock(mf):
        return False
    for attr_nm, specs_attr in (
        ('energy_tot', (('gpu4pyscf.scf.hf', 'energy_tot'), ('pyscf.scf.hf', 'energy_tot'))),
        ('energy_nuc', (('gpu4pyscf.scf.hf', 'SCF.energy_nuc'), ('pyscf.scf.hf', 'SCF.energy_nuc'))),
        (
            'make_rdm1',
            (
                ('gpu4pyscf.scf.hf', 'SCF.make_rdm1'),
                ('gpu4pyscf.scf.uhf', 'UHF.make_rdm1'),
                ('gpu4pyscf.scf.rohf', 'ROHF.make_rdm1'),
                ('pyscf.scf.hf', 'SCF.make_rdm1'),
                ('pyscf.scf.uhf', 'UHF.make_rdm1'),
                ('pyscf.scf.rohf', 'ROHF.make_rdm1'),
            ),
        ),
        (
            'get_j',
            (
                ('gpu4pyscf.df.df_jk', '_DFHF.get_j'),
                ('gpu4pyscf.scf.hf', 'SCF.get_j'),
                ('pyscf.df.df_jk', '_DFHF.get_j'),
                ('pyscf.scf.hf', 'SCF.get_j'),
            ),
        ),
        (
            'get_k',
            (
                ('gpu4pyscf.df.df_jk', '_DFHF.get_k'),
                ('gpu4pyscf.scf.hf', 'SCF.get_k'),
                ('pyscf.df.df_jk', '_DFHF.get_k'),
                ('pyscf.scf.hf', 'SCF.get_k'),
            ),
        ),
        (
            'get_jk',
            (
                ('gpu4pyscf.df.df_jk', '_DFHF.get_jk'),
                ('gpu4pyscf.scf.hf', 'SCF.get_jk'),
                ('gpu4pyscf.scf.rohf', 'ROHF.get_jk'),
                ('pyscf.df.df_jk', '_DFHF.get_jk'),
                ('pyscf.scf.hf', 'SCF.get_jk'),
                ('pyscf.scf.rohf', 'ROHF.get_jk'),
            ),
        ),
    ):
        for cls in type(mf).__mro__:
            if attr_nm in cls.__dict__:
                fn_a = cls.__dict__[attr_nm]
                if not any(_is_unmodified_builtin_func(fn_a, m, q) for m, q in specs_attr):
                    return False
                break
    veff_specs = (
        ('gpu4pyscf.df.df_jk', '_DFHF.get_veff'),
        ('gpu4pyscf.dft.rks', 'get_veff'),
        ('gpu4pyscf.dft.uks', 'get_veff'),
        ('gpu4pyscf.dft.roks', 'ROKS.get_veff'),
        ('gpu4pyscf.dft.rkspu', 'get_veff'),
        ('gpu4pyscf.dft.ukspu', 'get_veff'),
        ('gpu4pyscf.scf.hf', 'get_veff'),
        ('gpu4pyscf.scf.uhf', 'UHF.get_veff'),
        ('gpu4pyscf.scf.rohf', 'ROHF.get_veff'),
    )
    saw_solv_veff = False
    base_veff_ok = False
    for cls in type(mf).__mro__:
        if 'get_veff' in cls.__dict__:
            fn = cls.__dict__['get_veff']
            if not saw_solv_veff and _is_unmodified_builtin_func(
                fn, 'gpu4pyscf.solvent._attach_solvent', 'SCFWithSolvent.get_veff'
            ):
                saw_solv_veff = True
                continue
            base_veff_ok = saw_solv_veff and any(_is_unmodified_builtin_func(fn, m, q) for m, q in veff_specs)
            break
    if not base_veff_ok:
        return False
    eelec_specs = (
        ('gpu4pyscf.dft.rks', 'energy_elec'),
        ('gpu4pyscf.dft.uks', 'energy_elec'),
        ('gpu4pyscf.dft.rkspu', 'energy_elec'),
        ('gpu4pyscf.dft.ukspu', 'energy_elec'),
        ('gpu4pyscf.scf.hf', 'energy_elec'),
        ('gpu4pyscf.scf.uhf', 'energy_elec'),
        ('gpu4pyscf.scf.rohf', 'ROHF.energy_elec'),
    )
    saw_solv_ee = False
    for cls in type(mf).__mro__:
        if 'energy_elec' in cls.__dict__:
            fn = cls.__dict__['energy_elec']
            if not saw_solv_ee and _is_unmodified_builtin_func(
                fn, 'gpu4pyscf.solvent._attach_solvent', 'SCFWithSolvent.energy_elec'
            ):
                saw_solv_ee = True
                continue
            return saw_solv_ee and any(_is_unmodified_builtin_func(fn, m, q) for m, q in eelec_specs)
    return False


def _snapshot_mf_state(mf, to_host=False, copy_arrays=True):
    """Snapshot mutable ``scf_summary`` and density-dependent implicit-solvent
    state before uncommitted trial ``mf.get_veff`` calls without duplicating
    fixed cavity matrices. When ``copy_arrays=False`` (safe for native GPU
    PCM/SMD whose ``_get_vind`` strictly replaces attributes/dict entries),
    existing references are preserved without copying AO solvent matrices."""
    fixed_keys = globals().get(
        '_FIXED_SOLVENT_INTERMEDIATES',
        ('S', 'D', 'A', 'K_LU', 'K_LU_pivot', 'f_epsilon'),
    )
    snap = {}
    if hasattr(mf, 'scf_summary') and isinstance(mf.scf_summary, dict):
        snap['scf_summary'] = dict(mf.scf_summary)
    ws = getattr(mf, 'with_solvent', None)
    if ws is not None:
        off_keys = set()
        for field, attr in (('ws_e', 'e'), ('ws_v', 'v'), ('ws_e_cds', 'e_cds')):
            val = getattr(ws, attr, None)
            if val is None:
                snap[field] = None
            elif to_host and isinstance(val, cp.ndarray):
                snap[field] = _copy_array_for_storage(val, to_host=True)
                off_keys.add(field)
            elif copy_arrays and hasattr(val, 'copy'):
                snap[field] = val.copy()
            else:
                snap[field] = val
        if off_keys:
            snap['_host_gpu_keys'] = frozenset(off_keys)
        inter = getattr(ws, '_intermediates', None)
        if isinstance(inter, dict):
            off_inter = set()
            ws_inter = {}
            for k, v in inter.items():
                if k in fixed_keys:
                    ws_inter[k] = v
                elif to_host and isinstance(v, cp.ndarray):
                    ws_inter[k] = _copy_array_for_storage(v, to_host=True)
                    off_inter.add(k)
                elif copy_arrays and hasattr(v, 'copy'):
                    ws_inter[k] = v.copy()
                else:
                    ws_inter[k] = v
            snap['ws_inter'] = ws_inter
            if off_inter:
                snap['_host_gpu_inter_keys'] = frozenset(off_inter)
    return snap


def _restore_mf_state(mf, snap):
    if 'scf_summary' in snap:
        mf.scf_summary = dict(snap['scf_summary'])
    ws = getattr(mf, 'with_solvent', None)
    if ws is not None and 'ws_e' in snap:
        off_keys = snap.get('_host_gpu_keys', ())
        off_inter = snap.get('_host_gpu_inter_keys', ())
        ws.e = _restore_array_to_gpu(snap['ws_e']) if 'ws_e' in off_keys else snap['ws_e']
        ws.v = _restore_array_to_gpu(snap['ws_v']) if 'ws_v' in off_keys else snap['ws_v']
        if hasattr(ws, 'e_cds'):
            ws.e_cds = (
                _restore_array_to_gpu(snap['ws_e_cds'])
                if 'ws_e_cds' in off_keys
                else snap['ws_e_cds']
            )
        if 'ws_inter' in snap and isinstance(getattr(ws, '_intermediates', None), dict):
            ws._intermediates.clear()
            ws._intermediates.update({
                k: (_restore_array_to_gpu(v) if k in off_inter else v)
                for k, v in snap['ws_inter'].items()
            })


@contextmanager
def _preserve_mf_state(mf):
    copy_arr = not _is_native_replacing_solvent(getattr(mf, 'with_solvent', None), mf=mf)
    snap = _snapshot_mf_state(mf, copy_arrays=copy_arr)
    try:
        yield
    finally:
        _restore_mf_state(mf, snap)


def _refresh_scf_summary_gap(mf, mo_energy, mo_occ):
    """Refresh ``mf.scf_summary['gap']`` from occupied/virtual masks so empty
    spin channels (e.g. H2+ spin=-1) never report a virtual orbital as HOMO."""
    if not isinstance(getattr(mf, 'scf_summary', None), dict):
        return
    me_np = np.asarray(cp.asnumpy(mo_energy), dtype=np.float64)
    occ_mask = np.asarray(cp.asnumpy(mo_occ), dtype=np.float64) > 0.5
    vir_mask = ~occ_mask
    if np.any(occ_mask) and np.any(vir_mask):
        mf.scf_summary['gap'] = (
            float(np.min(me_np[vir_mask])) - float(np.max(me_np[occ_mask]))
        ) * HARTREE2EV


def _has_nonzero_level_shift(level_shift):
    """Return True when mf.level_shift specifies any nonzero shift."""
    if level_shift is None:
        return False
    if isinstance(level_shift, (tuple, list, np.ndarray)):
        return any(float(x) != 0.0 for x in level_shift)
    return float(level_shift) != 0.0


def _init_hybrid_diis(mf, diis_space, x_orth, e_tot, s1e=None):
    """Initialize or reuse ODIIS for hybrid SCF kernels.

    WHY: Respects caller-supplied external ODIIS instances (preserving their
    space and compatible warm-restart history across geometry steps); non-ODIIS
    mf.diis instances (e.g., CDIIS or custom subclasses) are replaced by an
    internal ODIIS front-end with owned_diis=True so its buffers can be safely
    released upon GDM handoff (mf.diis=False disables DIIS).
    """
    mf_diis = getattr(mf, 'diis', True)
    if not mf_diis:
        return None, False
    if isinstance(mf_diis, diis_mod.ODIIS):
        from gpu4pyscf.scf.hf import _refresh_diis_corth
        _refresh_diis_corth(mf_diis, x_orth, s1e)
        mf_diis.begin_trajectory(float(e_tot))
        return mf_diis, False
    from gpu4pyscf.scf.hf import _has_custom_diis_space
    diis_obj = diis_mod.ODIIS(mf, getattr(mf, 'diis_file', None))
    diis_obj.space = int(diis_space)
    diis_obj._auto_space = (
        (not _has_custom_diis_space(mf))
        and int(diis_space) == int(diis_mod.ODIIS.default_space)
    )
    diis_obj.rollback = getattr(mf, 'diis_space_rollback', False)
    diis_obj.damp = getattr(mf, 'diis_damp', 0)
    from gpu4pyscf.scf.hf import _can_own_diis_corth
    can_own_c = _can_own_diis_corth(mf, diis_obj, callback=getattr(mf, 'callback', None))
    diis_obj.Corth = x_orth if can_own_c else cp.asarray(x_orth).copy()
    if can_own_c:
        diis_obj._corth_driver_owned = True
        diis_obj._corth_obj = diis_obj.Corth
    diis_obj._e0 = float(e_tot)
    return diis_obj, True


def _reset_hybrid_diis(diis_obj, owned_diis, x_orth, e_tot):
    """Restart after an orbital jump without discarding caller-owned Pulay history."""
    if owned_diis:
        diis_obj.reset()
        # Hooks must not be able to mutate the eigensolver's orthogonalizer.
        if diis_obj._corth_driver_owned:
            diis_obj.Corth = diis_obj._corth_obj = x_orth
        else:
            diis_obj.Corth = x_orth.copy()
        diis_obj._e0 = float(e_tot)
    elif diis_obj is not None:
        diis_obj.begin_trajectory(float(e_tot))


def _release_owned_diis_buffers(diis_obj, owned_diis):
    """Release internal ODIIS AO/MO history buffers before GDM handoff on large
    systems without mutating caller-owned external mf.diis instances."""
    if (not owned_diis) or diis_obj is None:
        return
    if hasattr(diis_obj, '_buffer') and isinstance(diis_obj._buffer, dict):
        diis_obj._buffer.clear()
    for attr in (
        '_xprev', '_corth_ref', '_corth_obj', '_prev_d', '_prev_f_out',
        '_prev_f_raw', '_prev_oda_f', '_bb_prev_fin', '_bb_prev_res',
    ):
        if hasattr(diis_obj, attr):
            setattr(diis_obj, attr, None)
    if hasattr(diis_obj, '_bookkeep'):
        diis_obj._bookkeep = []
    if hasattr(diis_obj, '_head'):
        diis_obj._head = 0
    if hasattr(diis_obj, '_H'):
        diis_obj._H = None


def _build_kick_angles(kick_angle, at_stationary=True, init_sgn=1.0):
    """Build the shared 3-magnitude unitary escape ladder shared by
    ``SSSCF_FAST`` secant kicks and ``SSSCF`` stationary saddle escapes:
    macro (``kick_angle``), intermediate (``0.20 * kick_angle``, essential for
    shallow solvated/biradical walls), and micro (``0.003 rad``, needed for
    narrow quartic barriers such as O3/Mn3). Pairs ``(+mag, -mag)`` at
    stationary saddles so odd cubic asymmetry cancels. Setting ``kick_angle <= 0``
    explicitly disables all escape kicks.
    """
    if kick_angle <= 0.0:
        return []
    angles = []
    for mag in (kick_angle, 0.20 * kick_angle, 0.003):
        if mag > 0.0:
            if at_stationary:
                angles.extend((init_sgn * mag, -init_sgn * mag))
            else:
                angles.append(init_sgn * mag)
    return angles


def _try_secant_kick_gpu(
    mf, gdm_mod, mo_coeff, mo_energy, mo_occ, fock_raw, vhf, e_tot,
    x_neg_blocks, kick_angle, at_stationary_saddle, rotate_fn, eval_efv_fn
):
    """Backtracking unitary kick along a secant negative-curvature direction.

    WHY: Wraps all uncommitted trial get_veff evaluations in snapshot/restore
    so solvent/scf_summary state never leaks on exception or rejection. Uses
    ``_build_kick_angles`` so stationary saddles cancel odd cubic asymmetry
    pairwise while non-stationary kicks backtrack along +mag only.
    """
    copy_arr = not _is_native_replacing_solvent(getattr(mf, 'with_solvent', None), mf=mf)
    pre_kick_snap = _snapshot_mf_state(mf, copy_arrays=copy_arr)
    kick_accepted = False
    kick_descended = False
    mc_s, me_s, mo_s, fk_s, vhf_s, e_s = mo_coeff, mo_energy, mo_occ, fock_raw, vhf, float(e_tot)
    try:
        for ang in _build_kick_angles(kick_angle, at_stationary=at_stationary_saddle):
            mc_k = rotate_fn(mo_coeff, x_neg_blocks, angle_rad=ang)
            e_k, fk_k, vhf_k = eval_efv_fn(gdm_mod, mc_k, mo_occ)
            if e_k < e_tot:
                mc_s, me_s, mo_s, fk_s, vhf_s, e_s = mc_k, mo_energy, mo_occ, fk_k, vhf_k, float(e_k)
                kick_accepted = True
                kick_descended = True
                break
            mc_k = fk_k = vhf_k = None
    except Exception:
        _restore_mf_state(mf, pre_kick_snap)
        raise
    if not kick_accepted:
        _restore_mf_state(mf, pre_kick_snap)
    return mc_s, me_s, mo_s, fk_s, vhf_s, e_s, kick_accepted, kick_descended


def _eval_mf_efv_tagged(mf, gdm_mod, mc_eval, mo_eval, h1e, s1e):
    """Evaluate ``(e_tot, fock, vhf)`` while preserving genuine ``CPArrayWithTag``
    metadata on ``vhf`` both on the native ``gdm`` path and when a caller wraps
    or instruments ``gdm.get_energy_and_fock`` (including ``@functools.wraps``)."""
    ge_fn = getattr(gdm_mod, 'get_energy_and_fock', None)
    if ge_fn is None or _is_unmodified_builtin_func(ge_fn, 'gpu4pyscf.scf.gdm', 'get_energy_and_fock'):
        dm_t = mf.make_rdm1(mc_eval, mo_eval)
        vhf_t = mf.get_veff(mf.mol, dm_t)
        dm_arr = asarray(dm_t)
        e_t = mf.energy_tot(dm_arr, h1e, vhf_t)
        fk_t = mf.get_fock(h1e, s1e, vhf_t, dm_arr)
        return float(e_t), fk_t, vhf_t
    captured_vhf = [None]
    had_inst_veff = 'get_veff' in getattr(mf, '__dict__', {})
    orig_get_veff = mf.get_veff

    def _spy_get_veff(*args, **kwargs):
        res = orig_get_veff(*args, **kwargs)
        captured_vhf[0] = res
        return res

    mf.get_veff = _spy_get_veff
    try:
        e_t, fk_t = ge_fn(mf, mc_eval, mo_eval, h1e, s1e)
    finally:
        if had_inst_veff:
            mf.__dict__['get_veff'] = orig_get_veff
        else:
            mf.__dict__.pop('get_veff', None)
    if captured_vhf[0] is not None:
        return float(e_t), fk_t, captured_vhf[0]
    vhf_t = (
        cp.stack([asarray(fk_t[0]) - h1e, asarray(fk_t[1]) - h1e], axis=0)
        if isinstance(fk_t, (tuple, list))
        else (fk_t - h1e)
    )
    return float(e_t), fk_t, vhf_t


def _build_scf_hook_env(
    mf, mol, cycle, e_tot, last_hf_e, norm_gorb, norm_ddm, dm, dm_last,
    mo_energy, mo_coeff, mo_occ, fock, fock_last, vhf, h1e, s1e, x_orth,
    mf_diis, conv_tol, conv_tol_grad, dump_chk, t0, scf_conv=False, log=None,
):
    """Construct an upstream-compatible ``hf._kernel`` callback/convergence
    environment dictionary across DIIS, GDM, and level-shift stages."""
    return {
        'mf': mf,
        'mol': mol,
        'cycle': int(cycle),
        'e_tot': float(e_tot),
        'last_hf_e': float(last_hf_e),
        'norm_gorb': float(norm_gorb),
        'norm_ddm': float(norm_ddm),
        'dm': dm,
        'dm_last': dm_last,
        'mo_energy': mo_energy,
        'mo_coeff': mo_coeff,
        'mo_occ': mo_occ,
        'fock': fock,
        'fock_last': fock_last,
        'vhf': vhf,
        'h1e': h1e,
        's1e': s1e,
        'x_orth': x_orth,
        'mf_diis': mf_diis,
        'conv_tol': conv_tol,
        'conv_tol_grad': conv_tol_grad,
        'dump_chk': bool(dump_chk),
        'conv_check': bool(getattr(mf, 'conv_check', True)),
        'callback': mf.callback,
        'dm0': None,
        'log': log,
        'verbose': getattr(mf, 'verbose', 0),
        't0': t0,
        't1': t0,
        'kwargs': {},
        'scf_conv': bool(scf_conv),
    }


def _is_uhf_coeff(mo_coeff):
    return isinstance(mo_coeff, (tuple, list)) or (hasattr(mo_coeff, 'ndim') and mo_coeff.ndim == 3)


def _normalize_init_dm_gpu(mf, dm0):
    """Convert initial density ``dm0`` to GPU while preserving ``CPArrayWithTag``
    metadata and splitting 2D closed-shell guesses into ``(2, nao, nao)`` spin
    blocks for UHF/UKS before the first ``mf.get_veff``.

    WHY: ``UHF.get_veff`` and ``UKS.get_veff`` only split a 2D ``dm`` locally;
    leaving ``dm`` 2D in the outer loop causes direct-SCF ``uhf._trace_ecoul``
    (``einsum('nij,ji->', dm_last, vj)``) to fail on Cycle 1.
    """
    has_mo_tags = hasattr(dm0, 'mo_coeff') and hasattr(dm0, 'mo_occ')
    dm_gpu = dm0 if isinstance(dm0, cp.ndarray) else asarray(dm0)
    if mf.istype('UHF') and dm_gpu.ndim == 2:
        dm_half = 0.5 * asarray(dm_gpu)
        dm_3d = cp.stack((dm_half, dm_half), axis=0)
        if has_mo_tags:
            c0 = asarray(dm0.mo_coeff)
            o0 = asarray(dm0.mo_occ)
            if c0.ndim == 2 and o0.ndim == 1:
                return tag_array(
                    dm_3d,
                    mo_coeff=cp.stack((c0, c0), axis=0),
                    mo_occ=cp.stack((0.5 * o0, 0.5 * o0), axis=0),
                )
        return dm_3d
    if has_mo_tags and not isinstance(dm_gpu, CPArrayWithTag):
        return tag_array(
            asarray(dm_gpu),
            mo_coeff=asarray(dm0.mo_coeff),
            mo_occ=asarray(dm0.mo_occ),
        )
    return dm_gpu


def _validate_integer_occ(mo_occ, solver_name='SSSCF_FAST'):
    """Reject fractional occupations (e.g., thermal smearing) because both the
    Grassmannian subspace Hessian and fixed-occupation GDM require idempotent
    integer-occupied density matrices.
    """
    occ_np = np.asarray(cp.asnumpy(mo_occ), dtype=np.float64)
    tol = 1e-12
    if occ_np.ndim == 1 or (occ_np.ndim == 2 and occ_np.shape[0] == 2):
        occ_max = 2.0 if occ_np.ndim == 1 else 1.0
        ok = bool(np.all((np.abs(occ_np) < tol) | (np.abs(occ_np - occ_max) < tol)))
    else:
        ok = False
    if not ok:
        raise NotImplementedError(
            f'{solver_name} only supports integer molecular occupations (fractional smearing is not supported)'
        )
    return occ_np


def _gdm_uses_pbc_api(gdm_mod):
    """Detect whether ``gpu4pyscf.scf.gdm`` uses the multi-k signature with
    explicit ``nmo`` arguments or the molecular-only signature."""
    try:
        return 'nmo' in inspect.signature(gdm_mod.packed_apply_exp_U).parameters
    except (TypeError, ValueError):
        return hasattr(gdm_mod, 'get_nmo')


def _can_handoff_to_gdm(mo_occ, mo_coeff=None, fock_raw=None):
    """Check whether ``_continue_with_gdm`` supports the current occupation and dtype.

    Supports any molecular occupation with at least one active spin channel
    (``0 < nocc_s < nmo``), including partially empty (e.g., 1-electron ``H2+``
    with ``noccb == 0``) or partially full (e.g., ``N/STO-3G`` quartet with
    ``nocca == nmo``) UHF/UKS states via single-channel orbital rotations inside
    ``_continue_with_gdm`` without modifying upstream ``gdm.py``.
    """
    occ_np = (
        np.asarray(cp.asnumpy(mo_occ), dtype=np.float64)
        if hasattr(mo_occ, 'get')
        else np.asarray(mo_occ, dtype=np.float64)
    )
    nmo = int(occ_np.shape[-1])
    if occ_np.ndim == 1:
        nocc = int(np.sum(occ_np > 0.5))
        occ_ok = 0 < nocc < nmo
    else:
        nocca = int(np.sum(occ_np[0] > 0.5))
        noccb = int(np.sum(occ_np[1] > 0.5))
        occ_ok = (0 < nocca < nmo) or (0 < noccb < nmo)
    if not occ_ok:
        return False
    fock_cplx = False
    if fock_raw is not None:
        fock_cplx = (
            cp.iscomplexobj(fock_raw[0])
            if isinstance(fock_raw, (tuple, list))
            else cp.iscomplexobj(fock_raw)
        )
    is_cplx = (mo_coeff is not None and cp.iscomplexobj(mo_coeff)) or fock_cplx
    if is_cplx:
        from gpu4pyscf.scf import gdm as gdm_mod
        if not _gdm_uses_pbc_api(gdm_mod):
            return False
    return True


def _select_frontier_indices_ipr_gpu(
    c_gpu, oi, vi, k_front, mol, s1e, s_half_factors=None
):
    """Select ``(occ_sel, vir_sel)`` frontier indices of size ``(ko, kv)``.

    WHY: In large ligand-wrapped 3d/4f/5f complexes (e.g., metalloporphyrins
    or macrocycles), delocalized ligand pi orbitals can occupy the immediate
    HOMO/LUMO window and push active metal-centered orbitals below ``k_front``.
    Using the strictly non-negative Lowdin atomic Inverse Participation Ratio
    ``IPR_p = sum_A p_{A,p}^2`` with ``p_{A,p} = sum_{mu in A} |(S^{1/2} C)_{mu,p}|^2``
    normalized over an extended ``3 * k_front`` window (reusing a single
    Cycle-1 overlap eigendecomposition across spins when provided, zero extra
    ``get_veff``, element-agnostic), we keep the innermost ``k_front - 2``
    orbitals intact and promote the top 2 highest-IPR localized outer orbitals.
    """
    ko = min(int(k_front), len(oi))
    kv = min(int(k_front), len(vi))
    occ_default = oi[-ko:]
    vir_default = vi[:kv]
    if (
        mol is None
        or (s1e is None and s_half_factors is None)
        or int(k_front) <= 2
        or (len(oi) <= ko and len(vi) <= kv)
    ):
        return occ_default, vir_default

    ext_o = min(3 * int(k_front), len(oi))
    ext_v = min(3 * int(k_front), len(vi))
    oi_ext = oi[-ext_o:]
    vi_ext = vi[:ext_v]
    ext_idx = np.concatenate([oi_ext, vi_ext])
    c_ext = c_gpu[:, cp.asarray(ext_idx)]
    # WHY: Signed Mulliken populations suffer severe opposite-sign atomic
    # cancellation on diffuse Rydberg/anion virtuals (even clipped L1 Mulliken
    # can collapse [+3, -1, -1] to IPR=1.0). Symmetric Lowdin orthogonalization
    # y_p = S^{1/2} c_p gives strictly non-negative atomic weights
    # p_{A,p} = sum_{mu in A} |y_{mu,p}|^2 >= 0 summing to 1, guaranteeing
    # IPR = sum_A p_{A,p}^2 in [1/N_atom, 1] with zero sign cancellation.
    if s_half_factors is None:
        s_evals, s_evecs = gpu_eigh(s1e)
        s_sqrt = cp.sqrt(cp.maximum(s_evals, 0.0))
    else:
        s_sqrt, s_evecs = s_half_factors
    y_ext = s_evecs @ (s_sqrt[:, None] * (s_evecs.conj().T @ c_ext))
    w_ao = cp.asnumpy(
        (y_ext.real * y_ext.real + y_ext.imag * y_ext.imag)
        if cp.iscomplexobj(y_ext)
        else (y_ext * y_ext)
    )
    aoslices = mol.aoslice_by_atom()
    p_atoms = np.empty((len(aoslices), ext_idx.size), dtype=np.float64)
    for ia, (_, _, ao0, ao1) in enumerate(aoslices):
        p_atoms[ia] = np.sum(w_ao[ao0:ao1, :], axis=0)
    p_sum = np.maximum(np.sum(p_atoms, axis=0), 1.0e-15)
    p_atoms /= p_sum[None, :]
    ipr = np.sum(p_atoms * p_atoms, axis=0)
    ipr_o = ipr[:ext_o]
    ipr_v = ipr[ext_o:]

    def _pick_side(idx_ext, ipr_ext, k_tot, from_top):
        if idx_ext.size <= k_tot:
            return idx_ext
        k_core = k_tot - 2
        # Keep k_core innermost frontier orbitals plus the 2 most atom-localized
        # (highest Lowdin IPR) outer orbitals in the 3*k_front extended window,
        # without hard IPR thresholds that can blind symmetric delocalized rings.
        if from_top:
            core_idx = idx_ext[-k_core:]
            outer_idx = idx_ext[:-k_core]
            outer_ipr = ipr_ext[:-k_core]
        else:
            core_idx = idx_ext[:k_core]
            outer_idx = idx_ext[k_core:]
            outer_ipr = ipr_ext[k_core:]
        order = np.argsort(-outer_ipr, kind='mergesort')
        sel_outer = np.sort(outer_idx[order[:2]])
        return np.sort(np.concatenate([core_idx, sel_outer]))

    occ_sel = _pick_side(oi_ext, ipr_o, ko, from_top=True) if len(oi) > ko else occ_default
    vir_sel = _pick_side(vi_ext, ipr_v, kv, from_top=False) if len(vi) > kv else vir_default
    return occ_sel, vir_sel


def _apply_frontier_symmetry_seed_gpu(
    mo_coeff, mo_occ, angle_rad, k_front, mol=None, s1e=None, s_half_factors=None, mf=None, x_orth=None
):
    """Apply a tiny, deterministic, unified RHF/RKS & UHF/UKS unitary rotation
    in the frontier occ-virt subspace (top-ko occupied <-> bottom-kv virtual).

    WHY: Initial atomic guesses (e.g., MINAO / MINAO_HS) strictly preserve
    molecular point-group symmetry (C_s, C_2v, D_2h, D_3d, D_inf_h) and M_s=0
    spin-exchange symmetry (D_alpha = D_beta). Pulay DIIS is a root-finder for
    grad(E) = 0 rather than a minimizer, so any trajectory locked inside an
    invariant symmetry subspace S cannot expose orthogonal unstable eigenmodes
    v_- in S^perp to the secant curvature screen subh_lam4.
    Injecting a tiny deterministic seed (0.015 rad) once at Cycle 1 (before
    make_rdm1, costing 0 extra get_veff) decays rapidly on stable minima (~0
    extra iterations) while allowing unstable orthogonal modes to enter
    (dm_hist, f_hist) for automatic subh_lam4 detection and GDM escape.

    The small (ko+kv)x(ko+kv) (<=16x16) matrix exponential is evaluated on host
    and applied via GPU column gather/GEMM, preserving C^H S C = I.
    """
    if angle_rad <= 0.0 or k_front <= 0:
        return mo_coeff
    is_uhf = _is_uhf_coeff(mo_coeff)
    dt = np.complex128 if cp.iscomplexobj(mo_coeff) else np.float64
    if is_uhf:
        mo_list = [cp.asarray(mo_coeff[0]).copy(), cp.asarray(mo_coeff[1]).copy()]
    else:
        mo_list = [cp.asarray(mo_coeff).copy()]
    nspin = 2 if is_uhf else 1

    # Reuse caller-supplied s_half_factors (recovered in O(nao*nmo) from x_orth)
    # or factorize s1e at most once across alpha/beta spins when needed.
    for sp in range(nspin):
        occ_np = np.asarray(cp.asnumpy(mo_occ[sp] if is_uhf else mo_occ), dtype=np.float64)
        oi = np.where(occ_np > 0.5)[0]
        vi = np.where(occ_np <= 0.5)[0]
        ko = min(int(k_front), len(oi))
        kv = min(int(k_front), len(vi))
        if ko == 0 or kv == 0:
            continue
        if (
            s_half_factors is None
            and mol is not None
            and s1e is not None
            and int(k_front) > 2
            and (len(oi) > ko or len(vi) > kv)
        ):
            s_half_factors = _native_s_half_factors_from_x_orth(mf, x_orth)
            if s_half_factors is None:
                s_evals, s_evecs = gpu_eigh(s1e)
                s_half_factors = (cp.sqrt(cp.maximum(s_evals, 0.0)), s_evecs)
        occ_sel, vir_sel = _select_frontier_indices_ipr_gpu(
            mo_list[sp], oi, vi, k_front, mol, s1e, s_half_factors=s_half_factors
        )
        sub_idx = np.concatenate([occ_sel, vir_sel])
        if ko == 1 and kv == 1:
            # WHY: With a single active occ-vir pair per spin, equal-magnitude
            # opposite rotations (+1, -1) cancel the charge component (D_a+D_b)
            # and flip into pure charge under an independent beta MO sign flip.
            # Unequal amplitudes (+1.0, -0.5) keep both charge-singlet and
            # spin-triplet components strictly nonzero under any per-spin sign gauge.
            R = np.array([[1.0 if sp == 0 else -0.5]], dtype=np.float64)
        else:
            a_idx = np.arange(kv)[:, None]
            i_idx = np.arange(ko)[None, :]
            # WHY: Irrational-frequency deterministic weights with a +pi/2 quadrature
            # spin shift (sin(theta + pi/2) = cos(theta)) break all molecular
            # point-group symmetries across every frontier pair (C2v/D2h/D4h/D8h/D_inf_h)
            # while activating both charge-singlet and spin-triplet modes.
            R = np.sin(
                1.7320508075688772 * (a_idx + 1)
                + 2.23606797749979 * (ko - i_idx)
                + 1.5707963267948966 * sp
            )
            nrm = float(np.linalg.norm(R))
            if nrm < 1e-12:
                continue
            R /= nrm
        K = np.zeros((ko + kv, ko + kv), dtype=np.float64)
        K[ko:, :ko] = float(angle_rad) * R
        K[:ko, ko:] = -float(angle_rad) * R.T
        u_np = np.ascontiguousarray(expm(K), dtype=dt)

        # Rotate the <= 2*k_front selected frontier columns on GPU without
        # copying the full O(N_ao^2) MO matrix to host memory.
        c_sub = cp.empty((int(mo_list[sp].shape[0]), len(sub_idx)), dtype=dt)
        for j_col, src_col in enumerate(sub_idx):
            c_sub[:, j_col] = mo_list[sp][:, int(src_col)]
        c_rot = c_sub @ asarray(u_np)
        for j_col, dst_col in enumerate(sub_idx):
            mo_list[sp][:, int(dst_col)] = c_rot[:, j_col]

    if not is_uhf:
        return mo_list[0]
    if hasattr(mo_coeff, 'ndim') and mo_coeff.ndim == 3:
        return cp.concatenate([mo_list[0][None, ...], mo_list[1][None, ...]], axis=0)
    return tuple(mo_list)


def _gram_sinc_rotate_contiguous_gpu(c_gpu, nocc, a_vo_gpu):
    """Apply exact SVD-free unitary MO rotation ``C @ exp([[0, -A^H], [A, 0]])``
    on a contiguous ``[occ | vir]`` channel via the unified ``nocc x nocc``
    Hermitian ``A^H A`` eigendecomposition, analytic ``np.sinc``, and GEMMs.

    WHY (derivation): For skew-Hermitian ``K = [[0, -A^H], [A, 0]]``, writing
    ``A^H A = V diag(sigma^2) V^H`` yields the exact closed-form block
    exponential for all ``(nocc, nvir)`` (including ``nocc > nvir``, since
    nullspace modes satisfy ``cos(0) - 1 = 0`` and ``A v = 0`` identically)
    without forming an ``nvir x nocc`` SVD:
        ``exp(K)_oo = I + V diag(cos(sigma) - 1) V^H``
        ``exp(K)_vo = A V diag(sinc(sigma / pi)) V^H``
        ``exp(K)_ov = -exp(K)_vo^H``
        ``exp(K)_vv = I - (A W)(A W)^H,  W = V diag(sinc(sigma / (2 pi)) / sqrt(2))``
    Using ``cos - 1`` and ``np.sinc`` eliminates ``0/0`` cancellation as
    ``sigma -> 0`` while preserving machine-precision S-orthogonality.
    """
    nmo = int(c_gpu.shape[1])
    nvir = nmo - nocc
    if nocc <= 0 or nvir <= 0:
        return c_gpu.copy()
    # Promote both MO blocks and generator to their common real/complex dtype
    # so complex instability generators on real MOs preserve imaginary parts.
    is_cplx = bool(cp.iscomplexobj(c_gpu) or cp.iscomplexobj(a_vo_gpu))
    dt = np.complex128 if is_cplx else np.float64
    co = c_gpu[:, :nocc].astype(dt, copy=False)
    cv = c_gpu[:, nocc:].astype(dt, copy=False)
    a_vo = a_vo_gpu.astype(dt, copy=False)

    def _gram_sinc_factors(g_gpu):
        # Unified cuSOLVER GPU eigendecomposition across all matrix sizes;
        # only the 1D eigenvalue vector moves to host for analytic np.sinc.
        g_sym = 0.5 * (g_gpu + g_gpu.conj().T)
        lam_gpu, vec_gpu = gpu_eigh(g_sym)
        lam_np = np.asarray(cp.asnumpy(lam_gpu), dtype=np.float64)
        sig = np.sqrt(np.maximum(lam_np, 0.0))
        cos_m1 = asarray(np.cos(sig) - 1.0)
        sinc_s = asarray(np.sinc(sig / np.pi))
        hsinc = asarray(np.sinc(0.5 * sig / np.pi) / np.sqrt(2.0))
        m_cos = (vec_gpu * cos_m1[None, :]) @ vec_gpu.conj().T
        m_sinc = (vec_gpu * sinc_s[None, :]) @ vec_gpu.conj().T
        w_half = vec_gpu * hsinc[None, :]
        return m_cos, m_sinc, w_half

    # WHY: Factorize the smaller of A^H A (nocc x nocc) or A A^H (nvir x nvir)
    # so near-full channels (e.g., nocc >> nvir) avoid O(nocc^3) eigendecomposition
    # while sharing the exact same _gram_sinc_factors helper.
    if nocc <= nvir:
        m_oo, m_vo, w_half = _gram_sinc_factors(a_vo.conj().T @ a_vo)
        a_mvo = a_vo @ m_vo
        y_mat = a_vo @ w_half
        co_new = co + (co @ m_oo) + (cv @ a_mvo)
        cv_new = cv - ((cv @ y_mat) @ y_mat.conj().T) - ((co @ m_vo) @ a_vo.conj().T)
    else:
        m_vv, m_sinc, w_half = _gram_sinc_factors(a_vo @ a_vo.conj().T)
        m_vo_a = m_sinc @ a_vo
        z_mat = a_vo.conj().T @ w_half
        co_new = co - ((co @ z_mat) @ z_mat.conj().T) + (cv @ m_vo_a)
        cv_new = cv + (cv @ m_vv) - (co @ m_vo_a.conj().T)

    return cp.concatenate([co_new, cv_new], axis=1)


def apply_unitary_mo_rotation_gpu(mo_coeff, x_neg_blocks, angle_rad):
    """Apply exact S-orthogonal unitary MO rotation ``C_new = C @ exp(angle * K)``
    via Gram eigendecomposition + analytic ``sinc`` + GEMMs across real/complex
    and contiguous/non-contiguous occupations.
    """
    def _rot_one(C_gpu, occ_idx, vir_idx, x_vo_gpu):
        nocc = len(occ_idx)
        nvir = len(vir_idx)
        nmo = int(C_gpu.shape[1])
        if nocc == 0 or nvir == 0 or angle_rad == 0.0:
            return C_gpu.copy()
        # WHY: Skip two full-matrix cp.take copies and index H2D uploads on the
        # standard full-space Aufbau [0..nocc-1, nocc..nmo-1] occupation layout.
        if (
            nocc + nvir == nmo
            and np.array_equal(occ_idx, np.arange(nocc))
            and np.array_equal(vir_idx, np.arange(nocc, nocc + nvir))
        ):
            return _gram_sinc_rotate_contiguous_gpu(C_gpu, nocc, angle_rad * x_vo_gpu)
        perm = np.concatenate([np.asarray(occ_idx, dtype=np.int64), np.asarray(vir_idx, dtype=np.int64)])
        perm_gpu = asarray(perm)
        c_ord = cp.take(C_gpu, perm_gpu, axis=1)
        c_rot = _gram_sinc_rotate_contiguous_gpu(c_ord, nocc, angle_rad * x_vo_gpu)
        if nocc + nvir == nmo:
            return cp.take(c_rot, asarray(np.argsort(perm)), axis=1)
        c_out = C_gpu.copy()
        c_out[:, perm_gpu] = c_rot
        return c_out

    if _is_uhf_coeff(mo_coeff):
        rot_map = {sp: (occ_idx, vir_idx, x_vo_gpu) for sp, occ_idx, vir_idx, x_vo_gpu in x_neg_blocks}
        out = [
            _rot_one(cp.asarray(mo_coeff[s]), *rot_map[s]) if s in rot_map else cp.asarray(mo_coeff[s]).copy()
            for s in (0, 1)
        ]
        if hasattr(mo_coeff, 'ndim') and mo_coeff.ndim == 3:
            return cp.concatenate([out[0][None, ...], out[1][None, ...]], axis=0)
        return tuple(out)
    if not x_neg_blocks:
        return cp.asarray(mo_coeff).copy()
    _, occ_idx, vir_idx, x_vo_gpu = x_neg_blocks[0]
    return _rot_one(cp.asarray(mo_coeff), occ_idx, vir_idx, x_vo_gpu)


def _prepare_stationary_probe_seed(
    channels, u_blocks, u_list, t_orth, h_sym, s1e, mo_energy_p, mdh_f, asym_tol,
):
    """Build the singlet-stripped, Koopmans-preconditioned stationary probe seed
    for two-spin UHF/UKS states in an isolated stack frame so all intermediate MO
    slices (``co_a, cv_a, cv_b``) are freed upon return before trial ``get_veff``."""
    # WHY: Opposite-spin charge-singlet locking only occurs on two-channel
    # unrestricted wavefunctions with quasi-paired occupied shells.
    if len(channels) != 2:
        return None
    (_spa, oi_a, _via, co_a, cv_a, *_ra), (_spb, oi_b, _vib, _cob, cv_b, _fcb, sco_b, *_rb) = channels
    m_oo = co_a.conj().T @ sco_b
    delta_s2 = min(len(oi_a), len(oi_b)) - float(cp.vdot(m_oo, m_oo).real)
    if not (delta_s2 < asym_tol):
        return None

    mdh_safe = max(float(mdh_f), 1.0e-12)
    hd_parts = []
    ch_meta = []
    g_vo_0_list = []
    for sp, occ_idx, vir_idx, _co_c, cv_c, fc_c, _sco_c, f_oo_c, g_vo, _osc in channels:
        if mo_energy_p is not None:
            me_c = cp.real(cp.asarray(mo_energy_p[sp] if sp is not None else mo_energy_p))
            eo_c = me_c[occ_idx]
            ev_c = me_c[vir_idx]
        else:
            # WHY: Extract physical orbital energies directly from the converged
            # unshifted/undamped Fock matrix f_curr in bounded virtual-column
            # blocks (<= 1024 cols, saving ~460 MB peak VRAM at nao=6000) so DIIS
            # damping (fock_in) never compresses apparent gaps at convergence.
            eo_c = cp.real(cp.diag(f_oo_c))
            nvir_c = int(cv_c.shape[1])
            ev_c = cp.empty(nvir_c, dtype=cp.float64)
            v0_blk = 0
            while v0_blk < nvir_c:
                cv_blk = cv_c[:, v0_blk : v0_blk + 1024]
                ev_c[v0_blk : v0_blk + cv_blk.shape[1]] = cp.real(
                    cp.sum(cv_blk.conj() * (fc_c @ cv_blk), axis=0)
                )
                cv_blk = None
                v0_blk += 1024
        hd_c = cp.maximum(ev_c[:, None] - eo_c[None, :], mdh_safe)
        hd_parts.append(hd_c.ravel())
        ch_meta.append((sp, occ_idx, vir_idx, hd_c.shape))
        g_vo_0_list.append(g_vo)
    hd_flat = cp.concatenate(hd_parts)
    hd_parts = None

    # WHY: Solve the slot-order-invariant generalized eigenvalue problem
    # H_sym c = rho D_proj c across the k-chord secant span Q (k <= 4) so
    # earlier spin-locked frontier chords are not masked by a final symmetric
    # polishing step, while skipping modes already contained inside Q.
    k_u = len(u_list)
    d_gpu = cp.empty((k_u, k_u), dtype=cp.float64)
    for p_i in range(k_u):
        hu_p = hd_flat * u_list[p_i]
        for q_i in range(p_i, k_u):
            d_pq = cp.vdot(u_list[q_i], hu_p).real
            d_gpu[p_i, q_i] = d_pq
            if q_i != p_i:
                d_gpu[q_i, p_i] = d_pq
    d_raw = np.asarray(cp.asnumpy(d_gpu), dtype=np.float64)
    d_gpu = hu_p = None
    d_proj = 0.5 * (t_orth.T @ (d_raw + d_raw.T) @ t_orth)
    ed, vd = np.linalg.eigh(d_proj)
    w_d = vd / np.sqrt(np.maximum(ed, 1.0e-30))[None, :]
    gv, gc_w = np.linalg.eigh(0.5 * (w_d.T @ (h_sym + h_sym.T) @ w_d))
    gc = w_d @ gc_w

    for r_idx in range(len(gv)):
        if not (float(gv[r_idx]) < 0.5 * asym_tol):
            break
        c_raw = gc[:, r_idx]
        c_nrm = float(np.linalg.norm(c_raw))
        if c_nrm <= 1.0e-30:
            continue
        c_unit = c_raw / c_nrm
        d_u = float(c_unit @ (d_proj @ c_unit))
        coeff_u = t_orth @ c_unit
        xa = sum(float(coeff_u[j]) * u_blocks[j][0][3] for j in range(k_u))
        xb = sum(float(coeff_u[j]) * u_blocks[j][1][3] for j in range(k_u))
        pa = cv_a.conj().T @ (s1e @ (cv_b @ (xb @ m_oo.conj().T)))
        pb = cv_b.conj().T @ (s1e @ (cv_a @ (xa @ m_oo)))
        ta = 0.5 * (xa - pa)
        tb = 0.5 * (xb - pb)
        nrm2_t = float(cp.vdot(ta, ta).real + cp.vdot(tb, tb).real)
        if nrm2_t <= 0.5 * asym_tol:
            ta = 0.5 * (xa + pa)
            tb = -0.5 * (xb + pb)
        t_raw = cp.concatenate([ta.ravel(), tb.ravel()])
        t_vec = t_raw / hd_flat
        t_raw = None
        tnorm = float(cp.linalg.norm(t_vec))
        if tnorm <= 1.0e-12:
            continue
        q_cur = t_vec / tnorm
        t_vec = None
        proj_u = np.array([float(cp.vdot(up, q_cur).real) for up in u_list], dtype=np.float64)
        q_coord = t_orth.T @ proj_u
        if 1.0 - float(np.dot(q_coord, q_coord)) >= asym_tol:
            return q_cur, hd_flat, ch_meta, g_vo_0_list, d_u, mdh_safe
    return None


def subspace_hessian_ritz_gpu(
    mo_coeff, mo_occ, s1e, dm_curr, f_curr, dm_hist, f_hist, m_max,
    min_hist=2, neg_tol=None, asym_tol=None, stationary_probe=None,
):
    """Estimate the minimum curvature Ritz value inside the recent ``m``-step SCF
    trajectory via finite-history secant differences (with optional targeted
    stationary Koopmans-Davidson refinement when ``stationary_probe`` is supplied).

    Uses the exact non-canonical algebraic orbital-rotation term
        ``F_vv @ U_j - U_j @ F_oo``
    built from the current raw Fock matrix ``f_curr = F(D_k)``, combined with the
    finite-difference Fock secant ``Y_j = C_v^H (F_j - F_k) C_o``. Because ``Y_j``
    comes from finite historical steps, the projected ``m x m`` matrix is a secant
    curvature estimate rather than an exact differential 2nd-order Hessian. When
    ``stationary_probe`` is provided at a converged stationary point whose secant
    Ritz value is strongly softened relative to the Koopmans gap, strips any
    locked charge-singlet spin partner via ``O(nao * nocc)`` corresponding-orbital
    projection and refines novel out-of-subspace directions in up to 3 Davidson
    steps. Each direction uses one forward ``get_veff`` evaluation and at most
    one reverse evaluation near the threshold (up to 6 calls per refinement).

    Returns ``(lam_min, asym_ratio, x_neg_blocks_gpu)`` where ``x_neg_blocks_gpu``
    is unit Frobenius norm and sign-aligned downhill (``<g_vo, X_neg> <= 0``),
    or ``None`` when ``neg_tol`` / ``asym_tol`` early-exits.
    """
    n_avail = len(dm_hist)
    if n_avail < int(min_hist):
        return None, 1.0, None
    m = min(m_max, n_avail)
    dms = dm_hist[-m:]
    fs = f_hist[-m:]

    uhf = _is_uhf_coeff(mo_coeff)
    channels = []
    if uhf:
        for sp in range(2):
            mo = np.asarray(cp.asnumpy(mo_occ[sp])).ravel()
            occ_idx = np.where(mo > 0.5)[0]
            vir_idx = np.where(mo <= 0.5)[0]
            if len(occ_idx) == 0 or len(vir_idx) == 0:
                continue
            C = cp.asarray(mo_coeff[sp])
            Co = C[:, occ_idx]
            Cv = C[:, vir_idx]
            SCo = s1e @ Co
            fc = f_curr[sp]
            FCo = fc @ Co
            F_oo = Co.conj().T @ FCo
            g_vo = Cv.conj().T @ FCo
            channels.append((sp, occ_idx, vir_idx, Co, Cv, fc, SCo, F_oo, g_vo, 1.0))
    else:
        mo = np.asarray(cp.asnumpy(mo_occ)).ravel()
        occ_idx = np.where(mo > 0.5)[0]
        vir_idx = np.where(mo <= 0.5)[0]
        if len(occ_idx) > 0 and len(vir_idx) > 0:
            C = cp.asarray(mo_coeff)
            Co = C[:, occ_idx]
            Cv = C[:, vir_idx]
            SCo = s1e @ Co
            FCo = f_curr @ Co
            F_oo = Co.conj().T @ FCo
            g_vo = Cv.conj().T @ FCo
            channels.append((None, occ_idx, vir_idx, Co, Cv, f_curr, SCo, F_oo, g_vo, 2.0))
    C = Co = Cv = fc = SCo = FCo = F_oo = g_vo = None

    if not channels:
        return None, 1.0, None

    U_list = []
    W_list = []
    U_blocks = []
    for j in range(m):
        dj = cp.asarray(dms[j]) if isinstance(dms[j], np.ndarray) else dms[j]
        fj = cp.asarray(fs[j]) if isinstance(fs[j], np.ndarray) else fs[j]
        u_parts = []
        w_parts = []
        ch_blocks = []
        s2_tot = 0.0
        for sp, occ_idx, vir_idx, Co, Cv, fc, SCo, F_oo, g_vo, occ_scale in channels:
            if sp is not None:
                dD = dj[sp] - dm_curr[sp]
                dF = fj[sp] - f_curr[sp]
            else:
                dD = dj - dm_curr
                dF = fj - f_curr
            dD_SCo = dD @ SCo
            # WHY: Associate all products through the narrow occupied width (nao x nocc)
            # to eliminate three O(nao * nvir) / O(nvir^2) buffers (SCv, FCv, F_vv)
            # and O(nao^3) DGEMMs on diffuse/large-basis molecules.
            X = (Cv.conj().T @ (s1e @ dD_SCo)) / occ_scale
            # Grassmann occupied-block defect S2 = -(1/nu) Re Tr(C_o^H S dD S C_o)
            # = sum_i sin^2(theta_i), whereas ||X||_F^2 = sum_i sin^2(theta_i) cos^2(theta_i).
            # Zero extra matrix multiplications since dD_SCo is already formed.
            s2_tot += -float(cp.real(cp.sum(SCo.conj() * dD_SCo))) / occ_scale
            W = Cv.conj().T @ (fc @ (Cv @ X) + dF @ Co) - X @ F_oo
            u_parts.append(X.ravel())
            w_parts.append(W.ravel())
            ch_blocks.append((sp, occ_idx, vir_idx, X.shape))
        u_vec = cp.concatenate(u_parts)
        w_vec = cp.concatenate(w_parts)
        u_parts = w_parts = None
        unorm = float(cp.linalg.norm(u_vec))
        t2_tot = unorm * unorm
        # WHY: Large orbital swaps (e.g., theta > 45-90 deg between initial guess
        # and converged minimum) flip the sign of X = sin(theta)cos(theta) while
        # keeping S2 = sin^2(theta) > 0.5, producing spurious negative secant
        # Rayleigh quotients on strictly positive-definite minima (especially at
        # k=1 where H_proj is 1x1 and asym_ratio === 0). For a single rotated
        # mode (r = 1), S2 <= 2*T2 is exact for cos(2*theta) >= 0 (|theta| <= 45 deg),
        # the monotonicity boundary of X(theta) = 0.5*sin(2*theta); for multi-mode
        # chords (r > 1), S2 = sum sin^2(theta_i) <= 2 * sum sin^2(theta_i)cos^2(theta_i)
        # = 2*T2 acts as a trace-weighted aggregate locality guard rejecting
        # folded large-swap chords.
        chord_tol = 1.0e-12
        if unorm > chord_tol and s2_tot <= 2.0 * t2_tot + chord_tol:
            u_unit = u_vec / unorm
            U_list.append(u_unit)
            W_list.append(w_vec / unorm)
            blk_views = []
            off = 0
            for sp, oi, vi, x_sh in ch_blocks:
                sz = int(x_sh[0] * x_sh[1])
                blk_views.append((sp, oi, vi, u_unit[off : off + sz].reshape(x_sh)))
                off += sz
            U_blocks.append(blk_views)
    dj = fj = dD = dF = dD_SCo = Co = Cv = fc = SCo = F_oo = g_vo = None
    X = W = u_vec = w_vec = u_unit = blk_views = ch_blocks = dms = fs = None

    k = len(U_list)
    if k == 0:
        return None, 1.0, None

    # WHY: Assemble the small (k, k) Gram/Hessian blocks on GPU and perform a
    # single host readback instead of 2*k^2 serial CUDA synchronizations,
    # without stacking full tangent vectors (preserving peak VRAM).
    gh_gpu = cp.empty((2, k, k), dtype=cp.float64)
    for p in range(k):
        up = U_list[p]
        for q in range(p, k):
            g_pq = cp.vdot(up, U_list[q]).real
            gh_gpu[0, p, q] = g_pq
            if q != p:
                gh_gpu[0, q, p] = g_pq
        for q in range(k):
            gh_gpu[1, p, q] = cp.vdot(up, W_list[q]).real
    gh_host = np.asarray(cp.asnumpy(gh_gpu), dtype=np.float64)
    up = gh_gpu = None
    G = gh_host[0]
    H = gh_host[1]

    evals_g, evecs_g = np.linalg.eigh(0.5 * (G + G.T))
    gmax = float(evals_g[-1]) if k > 0 else 0.0
    if gmax <= 1e-16:
        return None, 1.0, None
    keep = evals_g > 1e-12 * gmax
    if not np.any(keep):
        return None, 1.0, None

    T = evecs_g[:, keep] / np.sqrt(evals_g[keep])[None, :]
    H_proj = T.T @ H @ T
    H_sym = 0.5 * (H_proj + H_proj.T)
    sym_n = float(np.linalg.norm(H_sym))
    asym_n = float(np.linalg.norm(0.5 * (H_proj - H_proj.T)))
    asym_ratio = asym_n / max(sym_n, 1e-12)

    ritz_vals, ritz_vecs = np.linalg.eigh(H_sym)
    lam_min = float(ritz_vals[0])
    # WHY: Skip assembling and normalizing the (nvir, nocc) escape direction
    # (and 2*n_spin vdot GPU synchronizations) when the minimum Ritz value does
    # not cross the negative-curvature threshold (99%+ of standard SCF cycles).
    if asym_tol is not None and asym_ratio >= asym_tol:
        return lam_min, asym_ratio, None
    if neg_tol is not None and lam_min >= neg_tol:
        # WHY: On quasi-spin-paired open-shell saddles (or multi-gap frontier
        # chords), Pulay DIIS chords can lock a negative spin-polarization mode
        # together with its stiff +2J charge-singlet / high-gap partner so the
        # raw secant Ritz value stays weakly positive while strongly softened
        # relative to the Koopmans orbital-energy gap (< 0.5 * asym_tol * d_u).
        # Strip the singlet partner via exact O(nao * nocc) corresponding-orbital
        # projection, apply Koopmans inverse-gap preconditioning, and run a short
        # (<= 3 step, early-stopping) Koopmans-Davidson refinement only when the
        # preconditioned trial vector has substantial novelty (>= asym_tol)
        # outside the already-screened secant span Q.
        if stationary_probe is not None and asym_tol is not None:
            mo_energy_p, mdh_p, eval_hvec_fn = stationary_probe
            stationary_probe = None
            seed_pack = _prepare_stationary_probe_seed(
                channels, U_blocks, U_list, T, H_sym, s1e,
                mo_energy_p, float(mdh_p), asym_tol,
            )
            mo_energy_p = None
            if seed_pack is not None:
                q_cur, hd_flat, ch_meta, g_vo_0_list, d_u, mdh_safe = seed_pack
                seed_pack = None
                # WHY: Release local secant tangent/response buffers and MO
                # channel views in this frame before invoking trial get_veff
                # (caller state retains bounded outer history).
                U_list = W_list = U_blocks = channels = None
                dm_curr = f_curr = dm_hist = f_hist = None

                def _unpack_q_blocks(q_flat):
                    blks = []
                    off_b = 0
                    for sp_m, oi_m, vi_m, sh_m in ch_meta:
                        sz = int(sh_m[0] * sh_m[1])
                        blks.append((sp_m, oi_m, vi_m, q_flat[off_b : off_b + sz].reshape(sh_m)))
                        off_b += sz
                    return blks

                def _subspace_eig(qb_list, wb_list):
                    nb_l = len(qb_list)
                    h_gpu = cp.empty((nb_l, nb_l), dtype=cp.float64)
                    for r_i in range(nb_l):
                        for c_j in range(nb_l):
                            h_gpu[r_i, c_j] = cp.vdot(qb_list[r_i], wb_list[c_j]).real
                    h_sub_l = cp.asnumpy(h_gpu)
                    return np.linalg.eigh(0.5 * (h_sub_l + h_sub_l.T))

                q_basis = []
                w_basis = []
                w_centered = []
                max_ref = 3
                for ref_k in range(max_ref):
                    q_blocks = _unpack_q_blocks(q_cur)
                    w_cur = eval_hvec_fn(q_blocks, g_vo_0_list)
                    q_blocks = None
                    q_basis.append(q_cur)
                    w_basis.append(w_cur)
                    w_centered.append(False)
                    nb = len(q_basis)
                    ev_r, ec_r = _subspace_eig(q_basis, w_basis)
                    lam_r = float(ev_r[0])
                    # WHY: Forward finite difference (g(+eps*q) - g(0))/eps has an
                    # O(eps) cubic truncation bias that flips sign under q -> -q.
                    # Only inside the narrow threshold band |lam_r - neg_tol| <= eps,
                    # upgrade uncentered basis vectors via 0.5*(w(+q) - w(-q)) so
                    # shallow saddles near neg_tol are strictly sign-invariant at
                    # zero cost on normal minima or deep saddles.
                    cd_band = float(getattr(eval_hvec_fn, 'eps_fd', 3.0 * abs(float(neg_tol))))
                    if neg_tol is not None and abs(lam_r - neg_tol) <= cd_band:
                        did_center = False
                        for idx_c in range(nb):
                            if not w_centered[idx_c]:
                                neg_blks = _unpack_q_blocks(-q_basis[idx_c])
                                w_neg = eval_hvec_fn(neg_blks, g_vo_0_list)
                                neg_blks = None
                                w_basis[idx_c] = 0.5 * (w_basis[idx_c] - w_neg)
                                w_neg = None
                                w_centered[idx_c] = True
                                did_center = True
                        if did_center:
                            ev_r, ec_r = _subspace_eig(q_basis, w_basis)
                            lam_r = float(ev_r[0])
                    c_r = ec_r[:, 0]
                    v_r = sum(float(c_r[j]) * q_basis[j] for j in range(nb))
                    if lam_r < neg_tol:
                        g_dot = 0.0
                        out_blks = []
                        off_t = 0
                        for (sp_m, oi_m, vi_m, sh_m), gv0 in zip(ch_meta, g_vo_0_list):
                            sz = int(sh_m[0] * sh_m[1])
                            vc = v_r[off_t : off_t + sz].reshape(sh_m)
                            off_t += sz
                            g_dot += float(cp.vdot(gv0, vc).real)
                            out_blks.append((sp_m, oi_m, vi_m, vc))
                        sgn_r = -1.0 if g_dot > 0.0 else 1.0
                        vnrm = max(float(cp.linalg.norm(v_r)), 1.0e-30)
                        scale_r = sgn_r / vnrm
                        return lam_r, 0.0, [(sp_m, oi_m, vi_m, scale_r * vc) for sp_m, oi_m, vi_m, vc in out_blks]
                    if (
                        (ref_k + 1 >= max_ref)
                        or (lam_r >= asym_tol * d_u)
                        or (ref_k >= 1 and lam_r >= 0.5 * asym_tol * d_u)
                    ):
                        break
                    w_r = sum(float(c_r[j]) * w_basis[j] for j in range(nb))
                    res_r = w_r - lam_r * v_r
                    z_next = res_r / cp.maximum(hd_flat - min(lam_r, 0.0), mdh_safe)
                    for qp in q_basis:
                        z_next = z_next - float(cp.vdot(qp, z_next).real) * qp
                    znorm = float(cp.linalg.norm(z_next))
                    if znorm <= 1.0e-12:
                        break
                    q_cur = z_next / znorm
        return lam_min, asym_ratio, None
    coeff = T @ ritz_vecs[:, 0]

    x_neg_blocks = []
    grad_dot = 0.0
    for c_idx, (sp, occ_idx, vir_idx, Co, Cv, fc, SCo, F_oo, g_vo, occ_scale) in enumerate(channels):
        X_comb = cp.zeros_like(U_blocks[0][c_idx][3])
        for j in range(k):
            X_comb = X_comb + float(coeff[j]) * U_blocks[j][c_idx][3]
        grad_dot += float(cp.vdot(g_vo, X_comb).real)
        x_neg_blocks.append([sp, occ_idx, vir_idx, X_comb])

    sign = -1.0 if grad_dot > 0.0 else 1.0
    nrm2 = sum(float(cp.vdot(blk[3], blk[3]).real) for blk in x_neg_blocks)
    nrm = float(np.sqrt(max(nrm2, 1e-30)))
    x_neg_gpu = [(sp, oi, vi, (sign / nrm) * X) for sp, oi, vi, X in x_neg_blocks]
    return lam_min, asym_ratio, x_neg_gpu


def _prepare_ordered_gdm_state_zero_jit(mo_coeff, mo_energy, mo_occ):
    """Ensure occupied columns precede virtual columns before ``GDM`` handoff,
    tolerating empty (``nocc == 0``) or full (``nocc == nmo``) spin channels."""
    occ_np = np.asarray(cp.asnumpy(mo_occ), dtype=np.float64)
    nmo_full = int(occ_np.shape[-1])
    if occ_np.ndim == 1:
        oi = np.where(occ_np > 0.5)[0]
        vi = np.where(occ_np <= 0.5)[0]
        nocc, nvir = len(oi), len(vi)
        assert nocc + nvir == nmo_full
        if nocc > 0:
            assert np.max(np.abs(occ_np[oi] - np.round(occ_np[oi]))) < 1e-12
        if nocc == 0 or nvir == 0 or (oi[-1] == nocc - 1 and vi[0] == nocc):
            return cp.asarray(mo_coeff).copy(), cp.asarray(mo_energy).copy(), cp.asarray(mo_occ).copy()
        perm = np.concatenate([oi, vi])
        c_np = cp.asnumpy(mo_coeff)[:, perm]
        e_np = cp.asnumpy(mo_energy)[perm]
        o_np = occ_np[perm]
        return (
            asarray(np.ascontiguousarray(c_np)),
            asarray(np.ascontiguousarray(e_np)),
            asarray(np.ascontiguousarray(o_np)),
        )

    assert occ_np.ndim == 2 and occ_np.shape[0] == 2
    already_ordered = True
    perms = []
    for s in range(2):
        oi = np.where(occ_np[s] > 0.5)[0]
        vi = np.where(occ_np[s] <= 0.5)[0]
        nocc, nvir = len(oi), len(vi)
        assert nocc + nvir == nmo_full
        if nocc > 0:
            assert np.max(np.abs(occ_np[s, oi] - np.round(occ_np[s, oi]))) < 1e-12
        if nocc > 0 and nvir > 0 and not (oi[-1] == nocc - 1 and vi[0] == nocc):
            already_ordered = False
        perms.append(np.concatenate([oi, vi]))
    if already_ordered:
        return cp.asarray(mo_coeff).copy(), cp.asarray(mo_energy).copy(), cp.asarray(mo_occ).copy()
    c_np = cp.asnumpy(mo_coeff).copy()
    e_np = cp.asnumpy(mo_energy).copy()
    o_np = occ_np.copy()
    for s in range(2):
        p = perms[s]
        c_np[s] = c_np[s][:, p]
        e_np[s] = e_np[s][p]
        o_np[s] = o_np[s][p]
    return (
        asarray(np.ascontiguousarray(c_np)),
        asarray(np.ascontiguousarray(e_np)),
        asarray(np.ascontiguousarray(o_np)),
    )


def _continue_with_gdm(
    mf,
    mo_coeff,
    mo_energy,
    mo_occ,
    h1e,
    s1e,
    fock,
    e_tot,
    remaining_cycles,
    conv_tol,
    conv_tol_grad,
    minimal_diagonal_hessian,
    min_n_lbfgs_record,
    max_n_lbfgs_record,
    max_step_norm,
    line_search_c,
    line_search_tau,
    max_n_line_search_attempt,
    line_search_initial_scale,
    log,
    cycle_offset=0,
    dump_chk=False,
    *,
    vhf=None,
    x_orth=None,
    mf_diis=None,
    fock_last=None,
    t0=None,
    defer_conv_emit=False,
    return_details=False,
    solver_tag='SSSCF_FAST',
    final_chk_box=None,
    prev_e_entry=None,
    prev_dm_entry=None,
):
    """Continue SCF from an existing idempotent orbital state using
    ``gpu4pyscf.scf.gdm`` primitives while preserving tagged ``vhf`` and
    upstream ``hf._kernel`` callback/convergence hook keys."""
    from gpu4pyscf.scf import gdm as gdm_mod
    if int(min_n_lbfgs_record) < 1:
        raise ValueError(f'min_n_lbfgs_record must be >= 1, got {min_n_lbfgs_record}')
    if remaining_cycles <= 0:
        if return_details:
            return False, float(e_tot), mo_energy, mo_coeff, mo_occ, 0, fock, vhf, None
        return False, float(e_tot), mo_energy, mo_coeff, mo_occ, 0

    if t0 is None:
        t0 = log.init_timer()

    # WHY: Native gdm.py pseudo-canonicalizes energies in float64 and asserts
    # mo_coeff.dtype == kappa.dtype; keep working dtype at float64/complex128.
    # If a custom mf.eig supplied low-precision (e.g., float32/complex64) MOs,
    # restore S-orthonormality and matching Fock/energy once at GDM handoff so
    # electron count Tr(SD) cannot drift (zero overhead on standard FP64 paths).
    mo_c_in = cp.asarray(mo_coeff)
    fock = cp.asarray(fock)
    low_prec_mo = mo_c_in.real.dtype.itemsize < 8
    work_dt = cp.result_type(cp.float64, mo_c_in.dtype, fock.dtype)
    mo_c_in = mo_c_in.astype(work_dt, copy=False)
    fock = fock.astype(work_dt, copy=False)
    if low_prec_mo:
        def _reorth_chan(c_ch):
            s_mo = c_ch.conj().T @ (s1e @ c_ch)
            s_mo = 0.5 * (s_mo + s_mo.conj().T)
            evals_s, evecs_s = gpu_eigh(s_mo)
            if float(cp.min(evals_s)) <= 1e-12:
                raise ValueError('Low-precision MO coefficients are numerically singular in S metric.')
            inv_sqrt_s = (evecs_s / cp.sqrt(evals_s)) @ evecs_s.conj().T
            return c_ch @ inv_sqrt_s

        if mo_c_in.ndim == 3:
            mo_c_in = cp.stack([_reorth_chan(mo_c_in[0]), _reorth_chan(mo_c_in[1])], axis=0)
        else:
            mo_c_in = _reorth_chan(mo_c_in)
        mo_occ_gpu = cp.asarray(mo_occ)
        reorth_snap = _snapshot_mf_state(
            mf, copy_arrays=not _is_native_replacing_solvent(getattr(mf, 'with_solvent', None), mf=mf)
        )
        try:
            dm_reorth = mf.make_rdm1(mo_c_in, mo_occ_gpu)
            vhf = mf.get_veff(mf.mol, dm_reorth)
            dm_reorth_raw = asarray(dm_reorth)
            e_tot = float(mf.energy_tot(dm_reorth_raw, h1e, vhf))
            fock_new = cp.asarray(_get_unshifted_fock(mf, h1e, s1e, vhf, dm_reorth_raw))
        except Exception:
            _restore_mf_state(mf, reorth_snap)
            raise
        work_dt = cp.result_type(cp.float64, mo_c_in.dtype, fock_new.dtype)
        mo_c_in = mo_c_in.astype(work_dt, copy=False)
        fock = fock_new.astype(work_dt, copy=False)
        dm_reorth = dm_reorth_raw = fock_new = reorth_snap = mo_occ_gpu = None
    mo_coeff, mo_energy, mo_occ = _prepare_ordered_gdm_state_zero_jit(
        mo_c_in, cp.asarray(mo_energy), cp.asarray(mo_occ)
    )
    mo_c_in = None

    occ_h = np.asarray(cp.asnumpy(mo_occ), dtype=np.float64)
    nmo_full = int(mo_coeff.shape[-1])
    if occ_h.ndim == 1:
        nocc = int(np.sum(occ_h > 0.5))
        active_spins = [0] if 0 < nocc < nmo_full else []
        all_active = len(active_spins) == 1
    else:
        nocc = (int(np.sum(occ_h[0] > 0.5)), int(np.sum(occ_h[1] > 0.5)))
        active_spins = [s for s in (0, 1) if 0 < nocc[s] < nmo_full]
        all_active = len(active_spins) == 2

    if len(active_spins) == 0:
        # Zero orbital rotation degrees of freedom (every channel is completely
        # empty or completely full): canonicalize the full Fock matrix, honor
        # check_convergence / dump_chk / callback hooks when configured, and return.
        if occ_h.ndim == 1:
            f_mo = mo_coeff.conj().T @ (fock @ mo_coeff)
            e_can, u_can = gpu_eigh(f_mo)
            mo_energy = e_can
            mo_coeff = mo_coeff @ u_can
        else:
            me_out = cp.zeros((2, nmo_full), dtype=cp.float64)
            mc_out = cp.zeros_like(mo_coeff)
            for s in (0, 1):
                f_mo = mo_coeff[s].conj().T @ (fock[s] @ mo_coeff[s])
                e_can, u_can = gpu_eigh(f_mo)
                me_out[s] = e_can
                mc_out[s] = mo_coeff[s] @ u_can
            mo_energy, mo_coeff = me_out, mc_out
        if vhf is None:
            vhf = (
                cp.stack([asarray(fock[0]) - h1e, asarray(fock[1]) - h1e], axis=0)
                if isinstance(fock, (tuple, list))
                else (fock - h1e)
            )
        has_conv_hook0 = callable(mf.check_convergence)
        has_cb0 = callable(mf.callback)
        need_hooks0 = has_conv_hook0 or has_cb0 or bool(dump_chk)
        if not need_hooks0:
            if return_details:
                return True, float(e_tot), mo_energy, mo_coeff, mo_occ, 0, fock, vhf, None
            return True, float(e_tot), mo_energy, mo_coeff, mo_occ, 0
        dm_cur0 = asarray(mf.make_rdm1(mo_coeff, mo_occ))
        fk_prev0 = fock if fock_last is None else fock_last
        pending0 = None
        conv0 = False
        gdm_cyc0 = 0
        for _ in range(remaining_cycles):
            gdm_cyc0 += 1
            cb_env0 = None
            if has_conv_hook0 or has_cb0:
                cb_env0 = _build_scf_hook_env(
                    mf, mf.mol, int(cycle_offset + gdm_cyc0 - 1), float(e_tot), float(e_tot),
                    0.0, 0.0, dm_cur0, dm_cur0,
                    mo_energy, mo_coeff, mo_occ, fock, fk_prev0, vhf,
                    h1e, s1e, x_orth, mf_diis, conv_tol, conv_tol_grad,
                    dump_chk, t0, scf_conv=False, log=log,
                )
            conv0 = bool(mf.check_convergence(cb_env0)) if has_conv_hook0 else True

            def _emit0(final_conv, _env=cb_env0):
                if dump_chk:
                    mf.dump_chk({
                        'mol': mf.mol,
                        'mo_energy': mo_energy,
                        'mo_occ': mo_occ,
                        'mo_coeff': mo_coeff,
                        'e_tot': float(e_tot),
                    })
                    if final_chk_box is not None:
                        final_chk_box[0] = True
                if has_cb0:
                    _env['scf_conv'] = bool(final_conv)
                    mf.callback(_env)

            if conv0 and defer_conv_emit:
                pending0 = _emit0
            else:
                _emit0(conv0)
            if conv0:
                break
        if return_details:
            return conv0, float(e_tot), mo_energy, mo_coeff, mo_occ, gdm_cyc0, fock, vhf, pending0
        return conv0, float(e_tot), mo_energy, mo_coeff, mo_occ, gdm_cyc0

    if all_active:
        if _gdm_uses_pbc_api(gdm_mod):
            nmo = (
                gdm_mod.get_nmo(mo_coeff, None)
                if hasattr(gdm_mod, 'get_nmo')
                else nmo_full
            )
            packed_pseudo_canon = lambda fk, mc, pk: gdm_mod.packed_pseudo_canonicalize(
                fk, mc, nocc, nmo, pk, None, None
            )
            packed_grad = lambda mc, fk: gdm_mod.packed_kappa_gradient(
                mc, nocc, nmo, fk, None, None
            )
            packed_hess_diag = lambda me, dE: gdm_mod.packed_approximate_optimal_diagonal_hessian(
                me, nocc, nmo, dE, minimal_diagonal_hessian, None
            )
            packed_exp_u = lambda mc, st: gdm_mod.packed_apply_exp_U(
                mc, nocc, nmo, st, None, None
            )
            final_pseudo_canon = lambda fk, mc: gdm_mod.pseudo_canonicalize(
                fk, mc, nocc, nmo, [], None, None
            )
        else:
            packed_pseudo_canon = lambda fk, mc, pk: gdm_mod.packed_pseudo_canonicalize(
                fk, mc, nocc, pk
            )
            packed_grad = lambda mc, fk: gdm_mod.packed_kappa_gradient(mc, nocc, fk)
            packed_hess_diag = lambda me, dE: gdm_mod.packed_approximate_optimal_diagonal_hessian(
                me, nocc, dE, minimal_diagonal_hessian
            )
            packed_exp_u = lambda mc, st: gdm_mod.packed_apply_exp_U(mc, nocc, st)
            final_pseudo_canon = lambda fk, mc: gdm_mod.pseudo_canonicalize(
                fk, mc, nocc, []
            )
    else:
        # WHY: Single-active-spin UHF/UKS (e.g., 1-electron H2+ with noccb == 0
        # or N/STO-3G quartet with nocca == nmo) cannot pass the inactive channel
        # through upstream gdm.py (which asserts 0 < nocc < nmo on both spins).
        # Pack L-BFGS state strictly on the active channel and rotate it via
        # _gram_sinc_rotate_contiguous_gpu while passing the inactive channel
        # unchanged and canonicalizing it at exit (zero changes to gdm.py).
        s_act = active_spins[0]
        s_inact = 1 - s_act
        nocc_a = nocc[s_act]
        nvir_a = nmo_full - nocc_a

        def packed_pseudo_canon(fk, mc, pk, _sa=s_act, _si=s_inact, _no=nocc_a, _nv=nvir_a):
            new_mc = mc.astype(cp.result_type(mc.dtype, fk.dtype), copy=True)
            new_me = cp.zeros((2, nmo_full), dtype=cp.float64)
            co = mc[_sa, :, :_no]
            cv = mc[_sa, :, _no:]
            eoo, uoo = gpu_eigh(co.conj().T @ (fk[_sa] @ co))
            evv, uvv = gpu_eigh(cv.conj().T @ (fk[_sa] @ cv))
            new_me[_sa, :_no] = eoo
            new_me[_sa, _no:] = evv
            new_mc[_sa, :, :_no] = co @ uoo
            new_mc[_sa, :, _no:] = cv @ uvv
            # Keep inactive channel subspace invariant during iterations.
            ci = mc[_si]
            new_me[_si] = cp.sum(ci.conj() * (fk[_si] @ ci), axis=0).real
            out_pk = []
            for v in pk:
                v_rot = uoo.conj().T @ v.reshape(_no, _nv) @ uvv
                out_pk.append(v_rot.ravel())
            return new_me, new_mc, out_pk

        def packed_grad(mc, fk, _sa=s_act, _no=nocc_a):
            # Matches gdm.kappa_gradient exact sign/scale: g = -2 * C_o^H F C_v
            # so Re(<g, kappa>) = dE/dalpha under exp([[0, kappa], [-kappa^H, 0]]).
            co = mc[_sa, :, :_no]
            cv = mc[_sa, :, _no:]
            return (-2.0 * (co.conj().T @ (fk[_sa] @ cv))).ravel()

        def packed_hess_diag(me, dE, _sa=s_act, _no=nocc_a):
            gap = me[_sa, _no:][None, :] - me[_sa, :_no][:, None]
            return (2.0 * cp.maximum(gap + dE, minimal_diagonal_hessian)).ravel()

        def packed_exp_u(mc, st, _sa=s_act, _no=nocc_a, _nv=nvir_a):
            # _gram_sinc_rotate_contiguous_gpu applies exp([[0, -X^H], [X, 0]]);
            # passing X_vo = -kappa_ov^H matches gdm.apply_exp_U(kappa_ov) exactly.
            new_mc = mc.copy()
            x_vo = -st.reshape(_no, _nv).conj().T
            new_mc[_sa] = _gram_sinc_rotate_contiguous_gpu(mc[_sa], _no, x_vo)
            return new_mc

        def final_pseudo_canon(fk, mc, _sa=s_act, _si=s_inact, _no=nocc_a):
            new_me, new_mc, _ = packed_pseudo_canon(fk, mc, [])
            # Canonicalize full inactive channel Fock on exit for consistent mo_energy/mo_coeff.
            ci = new_mc[_si]
            e_in, u_in = gpu_eigh(ci.conj().T @ (fk[_si] @ ci))
            new_me[_si] = e_in
            new_mc[_si] = ci @ u_in
            return new_me, new_mc, []

    def _eval_efv(mc_eval):
        return _eval_mf_efv_tagged(mf, gdm_mod, mc_eval, mo_occ, h1e, s1e)

    if vhf is None:
        vhf = (
            cp.stack([asarray(fock[0]) - h1e, asarray(fock[1]) - h1e], axis=0)
            if isinstance(fock, (tuple, list))
            else (fock - h1e)
        )

    has_conv_hook = callable(mf.check_convergence)
    has_cb = callable(mf.callback)
    need_hook_env = has_conv_hook or has_cb
    # Match mf.get_grad() normalization across RHF/RKS (2 * F_vo) and UHF/UKS
    # ((F_vo,a, F_vo,b), half of GDM's packed dE/dkappa = 2 * F_vo) at zero
    # extra GPU cost on built-in classes, while honoring custom mf.get_grad overrides.
    gdm_grad_scale = 0.5 if occ_h.ndim == 2 else 1.0
    is_native_grad = _is_native_get_grad(mf)

    def _public_grad_norm(mc_cur, fk_cur, g_packed_norm):
        if is_native_grad:
            return float(g_packed_norm) * gdm_grad_scale
        return float(cp.linalg.norm(mf.get_grad(mc_cur, mo_occ, fk_cur)))

    dm_prev_hook = asarray(mf.make_rdm1(mo_coeff, mo_occ)) if need_hook_env else None
    fk_prev_hook = (fock if fock_last is None else fock_last) if need_hook_env else None
    fock_last = None
    pending_emit_box = [None]
    post_canon = False
    pub_grad_norm = 0.0

    def _eval_gdm_step_hooks(step_num, me_cur, mc_cur, fk_cur, vhf_cur, e_cur, e_prev, norm_gorb_gdm):
        nonlocal dm_prev_hook, fk_prev_hook
        conv_step = False
        cb_env = None
        if need_hook_env:
            _refresh_scf_summary_gap(mf, me_cur, mo_occ)
            dm_cur = asarray(mf.make_rdm1(mc_cur, mo_occ))
            norm_ddm = float(cp.linalg.norm(dm_cur - dm_prev_hook))
            cb_env = _build_scf_hook_env(
                mf, mf.mol, int(cycle_offset + step_num - 1), e_cur, e_prev,
                norm_gorb_gdm, norm_ddm, dm_cur, dm_prev_hook,
                me_cur, mc_cur, mo_occ, fk_cur, fk_prev_hook, vhf_cur,
                h1e, s1e, x_orth, mf_diis, conv_tol, conv_tol_grad,
                dump_chk, t0, scf_conv=False, log=log,
            )
            dm_prev_hook = dm_cur
            fk_prev_hook = fk_cur
        if has_conv_hook:
            conv_step = bool(mf.check_convergence(cb_env))
        else:
            conv_step = bool(norm_gorb_gdm < conv_tol_grad and abs(e_cur - e_prev) < conv_tol)

        if not (dump_chk or has_cb):
            return conv_step
        fk_cap = fk_cur if has_cb else None
        vhf_cap = vhf_cur if has_cb else None
        env_cap = cb_env if has_cb else None

        def _emit_now(
            final_conv, me_emit=me_cur, mc_emit=mc_cur,
            fk_emit=fk_cap, vhf_emit=vhf_cap, e_emit=e_cur, _env=env_cap,
        ):
            if dump_chk:
                mf.dump_chk({
                    'mol': mf.mol,
                    'mo_energy': me_emit,
                    'mo_occ': mo_occ,
                    'mo_coeff': mc_emit,
                    'e_tot': float(e_emit),
                })
                if post_canon and final_chk_box is not None:
                    final_chk_box[0] = True
            if has_cb and _env is not None:
                _refresh_scf_summary_gap(mf, me_emit, mo_occ)
                _env['mo_energy'] = me_emit
                _env['mo_coeff'] = mc_emit
                _env['fock'] = fk_emit
                _env['vhf'] = vhf_emit
                _env['e_tot'] = float(e_emit)
                _env['scf_conv'] = bool(final_conv)
                mf.callback(_env)

        # Always defer converged emission until after final_pseudo_canon so
        # final callback and dump_chk receive the canonicalized state exactly
        # once (eliminating duplicate epilogue dumps).
        if conv_step and (defer_conv_emit or (not post_canon)):
            pending_emit_box[0] = _emit_now
        else:
            _emit_now(conv_step)
        return conv_step

    lbfgs_s_y = []
    previous_gradient = None
    previous_step = None
    previous_e_tot = None
    converged = False
    gdm_cycles = 0
    last_hook_step = -1
    noise_floor_stationary = False
    canon_current = False

    skip_top_hooks = False
    sd_retry_done = False
    sd_retry_l_est = 0.0
    best_ls_energy = float(e_tot)
    best_ls_state = None
    while gdm_cycles < remaining_cycles:
        if not skip_top_hooks:
            sd_retry_done = False
            sd_retry_l_est = 0.0
            best_ls_energy = float(e_tot)
            best_ls_state = None
            flatten_to_transform = [v for sy in lbfgs_s_y for v in sy]
            if previous_gradient is not None and previous_step is not None:
                flatten_to_transform.extend([previous_gradient, previous_step])
            mo_energy, mo_coeff, flatten_transformed = packed_pseudo_canon(
                fock, mo_coeff, flatten_to_transform
            )
            canon_current = bool(all_active)
            if previous_gradient is not None and previous_step is not None:
                previous_step = flatten_transformed.pop()
                previous_gradient = flatten_transformed.pop()

            transformed_s_y = []
            for i in range(0, len(flatten_transformed), 2):
                s_v, y_v = flatten_transformed[i], flatten_transformed[i + 1]
                if float(cp.vdot(s_v, y_v).real) > (
                    gdm_mod.GDM_LBFGS_Y_DOT_S_ZERO_THRESHOLD
                    * float(cp.linalg.norm(s_v))
                    * float(cp.linalg.norm(y_v))
                ):
                    transformed_s_y.append((s_v, y_v))
            lbfgs_s_y = transformed_s_y
            del flatten_to_transform, flatten_transformed, transformed_s_y

            gradient = packed_grad(mo_coeff, fock)
            gradient_norm = float(cp.linalg.norm(gradient))
            pub_grad_norm = _public_grad_norm(mo_coeff, fock, gradient_norm)

            if previous_e_tot is not None:
                last_hook_step = gdm_cycles
                converged = _eval_gdm_step_hooks(
                    gdm_cycles, mo_energy, mo_coeff, fock, vhf, e_tot, previous_e_tot, pub_grad_norm
                )
                if converged:
                    break

            log.info('%s(GDM) step=%d  E=%.15g  |g|=%.4g', solver_tag, gdm_cycles + 1, e_tot, pub_grad_norm)

            if previous_gradient is not None:
                y_v = gradient - previous_gradient
                s_v = previous_step
                if float(cp.vdot(s_v, y_v).real) > (
                    gdm_mod.GDM_LBFGS_Y_DOT_S_ZERO_THRESHOLD
                    * float(cp.linalg.norm(s_v))
                    * float(cp.linalg.norm(y_v))
                ):
                    if max_n_lbfgs_record > 0:
                        lbfgs_s_y.append((s_v, y_v))
                        lbfgs_s_y = lbfgs_s_y[-int(max_n_lbfgs_record):]
        else:
            skip_top_hooks = False

        delta_E = 0.0 if previous_e_tot is None else (e_tot - previous_e_tot)
        approx_hess_diag = packed_hess_diag(mo_energy, delta_E)

        used_lbfgs = False
        if len(lbfgs_s_y) == 0 or len(lbfgs_s_y) < min_n_lbfgs_record:
            h_diag_eff = cp.maximum(approx_hess_diag, sd_retry_l_est) if sd_retry_l_est > 0.0 else approx_hess_diag
            step = -gradient / h_diag_eff
        else:
            sh = cp.sqrt(approx_hess_diag)
            weighted_s_y = [(s_v * sh, y_v / sh) for s_v, y_v in lbfgs_s_y]
            # WHY: Parameter-free geometric-mean Oren-Luenberger L-BFGS initial
            # inverse-Hessian scaling gamma = min(1, sqrt(sy/yy)) interpolates
            # smoothly between native Koopmans scaling (1) and the 2e secant
            # ratio (sy/yy), damping stiff Coulomb modes without over-damping
            # moderate modes or introducing an empirical lower floor.
            s_last, y_last = weighted_s_y[-1]
            sy_last = float(cp.vdot(s_last, y_last).real)
            yy_last = float(cp.vdot(y_last, y_last).real)
            gamma_ol = (
                min(1.0, math.sqrt(sy_last / yy_last))
                if (sy_last > 0.0 and yy_last > 1.0e-30)
                else 1.0
            )
            step = gdm_mod.lbfgs_get_direction(
                gradient / sh, weighted_s_y, initial_inverse_hessian=gamma_ol
            ) / sh
            # Release weighted L-BFGS history copies before Armijo trial get_veff
            # calls (saves 0.5-2.0 GiB VRAM on large molecules).
            weighted_s_y = s_last = y_last = sh = None
            if float(cp.vdot(gradient, step).real) >= 0.0:
                lbfgs_s_y.clear()
                step = -gradient / approx_hess_diag
            else:
                used_lbfgs = True

        step_norm = float(cp.linalg.norm(step))
        if step_norm > max_step_norm:
            step *= max_step_norm / step_norm

        line_search_succeed = False
        line_search_slope = float(cp.vdot(gradient, step).real)
        line_search_scale = line_search_initial_scale
        line_search_mo_coeff = mo_coeff
        line_search_energy = e_tot
        line_search_fock = fock
        line_search_vhf = vhf
        line_search_step = step

        ls_copy_arr = not _is_native_replacing_solvent(getattr(mf, 'with_solvent', None), mf=mf)
        pre_ls_snap = _snapshot_mf_state(mf, copy_arrays=ls_copy_arr)
        last_ls_scale = line_search_scale
        last_ls_energy = float(e_tot)

        # Roll back mutable solvent/scf_summary state if any uncommitted trial
        # get_veff raises an exception mid-line-search.
        try:
            for _attempt in range(max_n_line_search_attempt + 1):
                # Release previous failed trial AO buffers before next get_veff.
                line_search_fock = None
                line_search_vhf = None
                line_search_step = line_search_scale * step
                line_search_mo_coeff = packed_exp_u(mo_coeff, line_search_step)
                line_search_energy, line_search_fock, line_search_vhf = _eval_efv(line_search_mo_coeff)
                last_ls_scale = line_search_scale
                last_ls_energy = float(line_search_energy)
                # Check Armijo before taking a rollback solvent snapshot so
                # accepted trials never copy full AO solvent potentials.
                if e_tot - line_search_energy >= -line_search_c * line_search_scale * line_search_slope:
                    line_search_succeed = True
                    break
                if last_ls_energy < best_ls_energy:
                    best_ls_energy = last_ls_energy
                    best_ls_state = (
                        line_search_mo_coeff,
                        line_search_fock,
                        line_search_vhf,
                        line_search_step,
                        _snapshot_mf_state(mf, copy_arrays=ls_copy_arr),
                    )
                line_search_scale *= line_search_tau
        except Exception:
            _restore_mf_state(mf, pre_ls_snap)
            raise

        if not line_search_succeed:
            # WHY: Unified single SD retry on Armijo failure (replacing the
            # prior duplicate inner backtracking loop). Clears L-BFGS history;
            # on genuine high-curvature energy rise above the noise floor,
            # raises the diagonal preconditioner by the quadratic Lipschitz
            # estimate L_est; on stale L-BFGS at the noise floor, retries fresh
            # preconditioned SD within the same cycle without re-firing hooks.
            eps_noise = max(1.0e-10, 2.0 * float(np.spacing(abs(float(e_tot)))))
            step_nrm_eff = float(cp.linalg.norm(step))
            high_curv = (
                last_ls_energy > e_tot + eps_noise
                and abs(last_ls_scale * line_search_slope) > eps_noise
                and step_nrm_eff > 0.0
            )
            if best_ls_state is not None and best_ls_energy < e_tot:
                line_search_mo_coeff, line_search_fock, line_search_vhf, line_search_step, best_snap = best_ls_state
                line_search_energy = best_ls_energy
                _restore_mf_state(mf, best_snap)
                log.debug('%s GDM line search accepted best strictly-descending trial.', solver_tag)
            elif (not sd_retry_done) and (high_curv or used_lbfgs):
                lbfgs_s_y.clear()
                _restore_mf_state(mf, pre_ls_snap)
                if high_curv:
                    q_rem = last_ls_energy - e_tot - line_search_slope * last_ls_scale
                    sd_retry_l_est = (
                        (2.0 * q_rem) / max((last_ls_scale * step_nrm_eff) ** 2, 1.0e-30)
                        if q_rem > 0.0
                        else 0.0
                    )
                else:
                    sd_retry_l_est = 0.0
                line_search_mo_coeff = None
                line_search_fock = None
                line_search_vhf = None
                previous_gradient = None
                previous_step = None
                sd_retry_done = True
                skip_top_hooks = True
                continue
            else:
                # Steepest descent also reached floating-point/grid noise floor:
                # preserve current state without accepting an energy-raising step.
                best_ls_state = None
                _restore_mf_state(mf, pre_ls_snap)
                if has_conv_hook and pub_grad_norm < conv_tol_grad:
                    # Honor custom check_convergence hooks (e.g., min-cycle guards)
                    # on an already-stationary state without taking a bad step.
                    previous_e_tot = e_tot
                    previous_step = cp.zeros_like(step)
                    previous_gradient = gradient
                    gdm_cycles += 1
                    continue
                if (not has_conv_hook) and pub_grad_norm < conv_tol_grad:
                    # State is already at a stationary minimum inside the ULP /
                    # grid noise floor (zero progress => effective dE = 0 < conv_tol
                    # and |g| < conv_tol_grad); finalize convergence after canon.
                    previous_e_tot = e_tot
                    noise_floor_stationary = True
                    log.debug('%s GDM reached stationary noise floor; finalizing convergence.', solver_tag)
                    break
                if previous_e_tot is None:
                    previous_e_tot = e_tot
                log.debug('%s GDM line search stopped at noise floor; preserving current state.', solver_tag)
                break

        best_ls_state = None
        prev_dm_entry = None
        previous_e_tot = e_tot
        e_tot = float(line_search_energy)
        mo_coeff = line_search_mo_coeff
        canon_current = False
        fock = cp.asarray(line_search_fock)
        vhf = line_search_vhf
        previous_step = line_search_step
        previous_gradient = gradient
        new_dt = cp.result_type(work_dt, fock.dtype)
        if new_dt != work_dt:
            work_dt = new_dt
            mo_coeff = mo_coeff.astype(work_dt, copy=False)
            previous_step = previous_step.astype(work_dt, copy=False)
            previous_gradient = previous_gradient.astype(work_dt, copy=False)
            lbfgs_s_y = [
                (s_v.astype(work_dt, copy=False), y_v.astype(work_dt, copy=False))
                for s_v, y_v in lbfgs_s_y
            ]
        fock = fock.astype(work_dt, copy=False)
        gdm_cycles += 1

    # final_pseudo_canon is a unitary occ-occ / vir-vir rotation preserving the
    # density matrix D identically; skip redundant O(nvir^3) re-diagonalization
    # when exiting directly from loop-top packed_pseudo_canon on active spins.
    if not canon_current:
        mo_energy, mo_coeff, _ = final_pseudo_canon(fock, mo_coeff)
    # WHY: Refresh mf.scf_summary['gap'] from final orbital energies and
    # occupations without re-invoking get_occ (zero hook side effects and avoids
    # negative gaps when UHF alpha channel is empty).
    _refresh_scf_summary_gap(mf, mo_energy, occ_h)
    post_canon = True
    # Check the final accepted GDM step when remaining_cycles ended right as
    # energy and gradient met convergence thresholds (no next loop iteration),
    # or when line search stopped on an already-stationary noise-floor minimum.
    # Whenever a new confirmation cycle hook is emitted at cycle_offset + gdm_cycles,
    # count it in gdm_cycles so every callback cycle index stays inside range(mf.cycles).
    if (not converged) and previous_e_tot is not None and gdm_cycles > max(last_hook_step, 0):
        grad_final = _public_grad_norm(mo_coeff, fock, float(cp.linalg.norm(packed_grad(mo_coeff, fock))))
        converged = _eval_gdm_step_hooks(
            gdm_cycles, mo_energy, mo_coeff, fock, vhf, e_tot, previous_e_tot, grad_final
        )
    elif (not converged) and noise_floor_stationary:
        grad_final = _public_grad_norm(mo_coeff, fock, float(cp.linalg.norm(packed_grad(mo_coeff, fock))))
        if grad_final < conv_tol_grad:
            gdm_cycles += 1
            converged = _eval_gdm_step_hooks(
                gdm_cycles, mo_energy, mo_coeff, fock, vhf, e_tot, e_tot, grad_final
            )
    elif (not converged) and gdm_cycles == 0 and last_hook_step < 0:
        grad_final = _public_grad_norm(mo_coeff, fock, float(cp.linalg.norm(packed_grad(mo_coeff, fock))))
        if cycle_offset == 0 or prev_e_entry is not None:
            # With no accepted GDM step, report the kick or rollback itself.
            # Its previous density and energy must describe the same SCF state.
            last_e_0 = e_tot if prev_e_entry is None else prev_e_entry
            if prev_e_entry is not None:
                dm_prev_hook = prev_dm_entry
            gdm_cycles = 1
            converged = _eval_gdm_step_hooks(
                1, mo_energy, mo_coeff, fock, vhf, e_tot, last_e_0, grad_final
            )
        elif has_conv_hook:
            dm_cur = asarray(mf.make_rdm1(mo_coeff, mo_occ))
            norm_ddm = float(cp.linalg.norm(dm_cur - dm_prev_hook))
            cb_env_0 = _build_scf_hook_env(
                mf, mf.mol, int(cycle_offset), e_tot, e_tot,
                grad_final, norm_ddm, dm_cur, dm_prev_hook,
                mo_energy, mo_coeff, mo_occ, fock, fk_prev_hook, vhf,
                h1e, s1e, x_orth, mf_diis, conv_tol, conv_tol_grad,
                dump_chk, t0, scf_conv=False, log=log,
            )
            converged = bool(mf.check_convergence(cb_env_0))
            if converged and (dump_chk or has_cb):
                gdm_cycles = 1
                fk_z = fock if has_cb else None
                vhf_z = vhf if has_cb else None
                env_z = cb_env_0 if has_cb else None
                def _emit_zero_step(final_conv, me_emit=mo_energy, mc_emit=mo_coeff,
                                    fk_emit=fk_z, vhf_emit=vhf_z, e_emit=e_tot, _env=env_z):
                    if dump_chk:
                        mf.dump_chk({
                            'mol': mf.mol,
                            'mo_energy': me_emit,
                            'mo_occ': mo_occ,
                            'mo_coeff': mc_emit,
                            'e_tot': float(e_emit),
                        })
                        if final_chk_box is not None:
                            final_chk_box[0] = True
                    if has_cb and _env is not None:
                        _env['mo_energy'] = me_emit
                        _env['mo_coeff'] = mc_emit
                        _env['fock'] = fk_emit
                        _env['vhf'] = vhf_emit
                        _env['e_tot'] = float(e_emit)
                        _env['scf_conv'] = bool(final_conv)
                        mf.callback(_env)
                if defer_conv_emit:
                    pending_emit_box[0] = _emit_zero_step
                else:
                    _emit_zero_step(True)
            elif converged:
                gdm_cycles = 1
        elif grad_final * gdm_grad_scale < conv_tol_grad:
            gdm_cycles = 1
            converged = _eval_gdm_step_hooks(
                1, mo_energy, mo_coeff, fock, vhf, e_tot, e_tot, grad_final
            )

    pending_fn = pending_emit_box[0]
    if pending_fn is not None:
        # WHY: Bind only needed values as default args (passing None for fock/vhf
        # when callback is unset) so the deferred closure never pins 576 MB AO
        # potentials across downstream SSSCF stationary probe get_veff calls.
        def _bound_pending_emit(
            final_conv, _fn=pending_fn, _me=mo_energy, _mc=mo_coeff,
            _fk=(fock if has_cb else None), _vhf=(vhf if has_cb else None), _et=e_tot,
        ):
            _fn(
                final_conv,
                me_emit=_me,
                mc_emit=_mc,
                fk_emit=_fk,
                vhf_emit=_vhf,
                e_emit=_et,
            )
        if not defer_conv_emit:
            _bound_pending_emit(bool(converged))
            _bound_pending_emit = None
    else:
        _bound_pending_emit = None

    if return_details:
        return converged, float(e_tot), mo_energy, mo_coeff, mo_occ, gdm_cycles, fock, vhf, _bound_pending_emit
    return converged, float(e_tot), mo_energy, mo_coeff, mo_occ, gdm_cycles


def _validate_mf(mf, solver_name='SSSCF_FAST'):
    from gpu4pyscf.scf.hf import SCF
    from gpu4pyscf.scf import hf_lowmem, soscf

    if not isinstance(mf, SCF):
        raise TypeError(f'{solver_name} requires a gpu4pyscf SCF object, got {type(mf)}')
    lm_kern = getattr(hf_lowmem, 'kernel', None)
    is_lowmem = isinstance(mf, hf_lowmem.RHF) or (lm_kern is not None and getattr(type(mf), 'kernel', None) is lm_kern)
    if not is_lowmem:
        try:
            from gpu4pyscf.dft import rks_lowmem
            is_lowmem = isinstance(mf, rks_lowmem.RKS)
        except ImportError:
            pass
    if is_lowmem or any('lowmem' in cls.__module__ for cls in type(mf).__mro__):
        raise NotImplementedError(f'{solver_name} is not supported for low-memory SCF')
    if any(cls.__module__.startswith('gpu4pyscf.sem.') for cls in type(mf).__mro__):
        raise NotImplementedError(f'{solver_name} does not support semi-empirical SCF objects')
    if isinstance(mf, soscf._CIAH_SOSCF) or hasattr(mf, 'undo_newton'):
        raise NotImplementedError(f'{solver_name} does not support second-order Newton/SOSCF objects')
    # Reject constrained DFT before GDM handoff: CDFT_UKS inherits from UKS,
    # but default cycle=-1 Fock calls freeze Lagrange multipliers and bare UKS
    # energies omit quadratic constraint penalties during line search.
    try:
        from gpu4pyscf.dft.ucdft import CDFTBaseMixin
        if isinstance(mf, CDFTBaseMixin):
            raise NotImplementedError(f'{solver_name} does not support constrained DFT (CDFT)')
    except ImportError:
        pass
    if getattr(mf, 'n_constraints', 0) > 0:
        raise NotImplementedError(f'{solver_name} does not support constrained DFT (CDFT)')
    if getattr(mf, 'kpts', None) is not None:
        raise NotImplementedError(f'{solver_name} does not support k-point / periodic SCF')
    try:
        from gpu4pyscf.pbc.scf.hf import RHF as PBC_RHF
        from gpu4pyscf.pbc.scf.uhf import UHF as PBC_UHF
        if isinstance(mf, (PBC_RHF, PBC_UHF)):
            raise NotImplementedError(f'{solver_name} only supports molecular RHF/RKS and UHF/UKS')
    except ImportError:
        pass
    if mf.istype('HF1e'):
        raise NotImplementedError(f'{solver_name} does not support 1-electron HF1e solvers')
    if mf.istype('ROHF'):
        raise NotImplementedError(
            f'{solver_name} does not support ROHF/ROKS (ROHF/ROKS is only supported by ODIIS)'
        )
    if mf.istype('GHF') or mf.istype('RDHF') or mf.istype('DHF') or mf.istype('KGHF'):
        raise NotImplementedError(f'{solver_name} does not support {type(mf).__name__}')
    if mf.istype('KRHF') or mf.istype('KUHF'):
        raise NotImplementedError(f'{solver_name} does not support k-point / periodic SCF')
    if not (mf.istype('UHF') or mf.istype('RHF')):
        raise NotImplementedError(
            f'{solver_name} only supports molecular RHF/RKS and UHF/UKS, got {type(mf).__name__}'
        )
    if not _is_native_get_occ(mf):
        raise NotImplementedError(
            f'{solver_name} does not support custom get_occ / non-Aufbau root tracking (e.g., MOM)'
        )


def _is_native_get_occ(mf):
    """Return True only when ``mf.get_occ`` is an unmodified built-in Aufbau
    occupation rule (``hf.get_occ`` or ``uhf.UHF.get_occ``). Rejecting custom
    ``get_occ`` hooks (such as PySCF MOM) up front prevents GDM/probe steps from
    silently collapsing an excited-state root and overwriting its checkpoint."""
    if 'get_occ' in getattr(mf, '__dict__', {}):
        return False
    for cls in type(mf).__mro__:
        if 'get_occ' in cls.__dict__:
            fn = cls.__dict__['get_occ']
            return (
                _is_unmodified_builtin_func(fn, 'gpu4pyscf.scf.hf', 'get_occ')
                or _is_unmodified_builtin_func(fn, 'gpu4pyscf.scf.uhf', 'UHF.get_occ')
            )
    return False


def _get_unshifted_fock(mf, h1e, s1e, vhf, dm):
    """Evaluate raw unshifted Fock matrix without passing ``level_shift_factor=0``
    to custom 4-argument ``mf.get_fock`` hooks when ``mf.level_shift`` is unset."""
    if _has_nonzero_level_shift(getattr(mf, 'level_shift', None)):
        return mf.get_fock(h1e, s1e, vhf, dm, level_shift_factor=0)
    return mf.get_fock(h1e, s1e, vhf, dm)


def _native_s_half_factors_from_x_orth(mf, x_orth):
    """Recover ``(sqrt(s_keep), v_keep)`` in ``O(nao * nmo)`` directly from
    ``x_orth = v_keep / sqrt(s_keep)`` when ``mf.check_linear_dependency`` is
    the unmodified built-in canonical orthogonalizer (saving an extra ``O(nao^3)``
    ``eigh(S)`` on Cycle 1)."""
    if x_orth is None or 'check_linear_dependency' in getattr(mf, '__dict__', {}):
        return None
    for cls in type(mf).__mro__:
        if 'check_linear_dependency' in cls.__dict__:
            fn = cls.__dict__['check_linear_dependency']
            if not (
                _is_unmodified_builtin_func(fn, 'gpu4pyscf.scf.hf', 'SCF.check_linear_dependency')
                or _is_unmodified_builtin_func(fn, 'pyscf.scf.hf', 'SCF.check_linear_dependency')
            ):
                return None
            col_sq = (
                cp.sum(x_orth.real * x_orth.real + x_orth.imag * x_orth.imag, axis=0)
                if cp.iscomplexobj(x_orth)
                else cp.sum(x_orth * x_orth, axis=0)
            )
            col_nrm = cp.sqrt(col_sq)
            if bool(cp.any(col_nrm <= 0.0)):
                return None
            s_sqrt = 1.0 / col_nrm
            return (s_sqrt, x_orth * s_sqrt[None, :])
    return None


def _should_run_cycle1_warmup(occ_np, mo_energy, mo_coeff, fock_raw, step_limit, rem_warm):
    """Check Cycle-1 GDM warmup eligibility in an isolated local scope, checking
    ``min_gap0 < 0.10 Ha`` and cycle budget BEFORE forming any ``co_s/cv_s`` MO
    slices or running ``O(nvir^3)`` subspace ``eigh`` calls."""
    if step_limit <= 2 or rem_warm < 2:
        return False
    me_np = np.asarray(cp.asnumpy(mo_energy), dtype=np.float64)
    spins = (0, 1) if occ_np.ndim == 2 else (None,)
    min_gap0 = np.inf
    for sp in spins:
        e_s = me_np[sp] if sp is not None else me_np
        o_s = occ_np[sp] if sp is not None else occ_np
        occ_m = o_s > 0.5
        vir_m = ~occ_m
        if np.any(occ_m) and np.any(vir_m):
            min_gap0 = min(min_gap0, float(np.min(e_s[vir_m]) - np.max(e_s[occ_m])))
    if not (min_gap0 < 0.10):
        return False
    min_gap1 = np.inf
    for sp in spins:
        o_s = occ_np[sp] if sp is not None else occ_np
        occ_m = o_s > 0.5
        vir_m = ~occ_m
        if np.any(occ_m) and np.any(vir_m):
            # INVARIANT: Use unitarily-invariant pseudo-canonical eigenvalues
            # (never diag(C^H F C), which overestimates gap by Schur-Horn and
            # drops C12H10O4/C17H21F6O9P/C10H15LiN3O multi-min global hits).
            c_s = mo_coeff[sp] if sp is not None else mo_coeff
            f_s = fock_raw[sp] if sp is not None else fock_raw
            co_s = c_s[:, occ_m]
            cv_s = c_s[:, vir_m]
            e1_occ = gpu_eigh(co_s.conj().T @ (f_s @ co_s))[0]
            e1_vir = gpu_eigh(cv_s.conj().T @ (f_s @ cv_s))[0]
            g1_s = float(e1_vir[0]) - float(e1_occ[-1])
            min_gap1 = min(min_gap1, g1_s)
            if g1_s < 0.0:
                fov_s = co_s.conj().T @ (f_s @ cv_s)
                gram_ov = (
                    fov_s @ fov_s.conj().T
                    if fov_s.shape[0] <= fov_s.shape[1]
                    else fov_s.conj().T @ fov_s
                )
                sv_max = float(cp.sqrt(cp.maximum(gpu_eigh(gram_ov)[0][-1], 0.0)).get())
                if (-g1_s) >= 0.80 * sv_max:
                    return False
    return bool(min_gap1 < 0.0)


def _kernel(
    mf,
    dm0,
    *,
    dump_chk=True,
    diis_space=15,
    step_limit=30,
    stag_window=10,
    g_local=0.015,
    asym_max=0.25,
    kick_angle=0.35,
    subspace_size=4,
    break_symmetry=True,
    symmetry_seed=0.015,
    symmetry_seed_k=8,
    minimal_diagonal_hessian=1.0e-4,
    min_n_lbfgs_record=1,
    max_n_lbfgs_record=20,
    max_step_norm=0.5,
    line_search_c=1.0e-4,
    line_search_tau=0.5,
    max_n_line_search_attempt=8,
    line_search_initial_scale=1.0,
    solver_tag='SSSCF_FAST',
    stationary_guard_factory=None,
    screen_subh_on_raw_conv=True,
):
    _validate_mf(mf, solver_name=solver_tag)
    if (not math.isfinite(float(symmetry_seed))) or float(symmetry_seed) < 0.0:
        raise ValueError(f'symmetry_seed must be finite and non-negative, got {symmetry_seed}')
    eff_sym_seed = float(symmetry_seed) if break_symmetry else 0.0

    log = logger.new_logger(mf, mf.verbose)
    cput0 = log.init_timer()
    mf.dump_flags()
    mf.build(mf.mol)

    mol = mf.mol
    conv_tol = float(mf.conv_tol)
    grad_tol = float(conv_tol ** 0.5) if mf.conv_tol_grad is None else float(mf.conv_tol_grad)
    max_cycle = int(mf.max_cycle)

    s1e = cp.asarray(mf.get_ovlp(mol))
    if s1e.ndim != 2:
        raise NotImplementedError(
            f'{solver_tag} requires a 2D molecular overlap matrix, got shape {s1e.shape}'
        )
    h1e = cp.asarray(mf.get_hcore(mol))
    x_orth = cp.asarray(mf.check_linear_dependency(s1e, log))

    had_existing_mo = mf.mo_coeff is not None
    if dm0 is None:
        if mf.mo_coeff is not None and mf.mo_occ is not None:
            dm0 = mf.make_rdm1()
        else:
            dm0 = mf.get_init_guess(mol, mf.init_guess)
    # Preserve CPArrayWithTag across Cycle-0 get_veff and split 2D closed-shell
    # dm0 into 3D spin blocks on UHF/UKS before direct-SCF incremental updates.
    dm_tag0 = _normalize_init_dm_gpu(mf, dm0)
    dm0 = None
    vhf = mf.get_veff(mol, dm_tag0)
    dm = asarray(dm_tag0)
    dm_tag0 = None
    e_tot = float(mf.energy_tot(dm, h1e, vhf))

    if max_cycle <= 0:
        # Match gpu4pyscf.scf.hf.scf (PySCF issue #495): when orbitals already
        # exist on mf, max_cycle <= 0 evaluates energy only without overwriting
        # mo_coeff, mo_occ, mo_energy, or converged.
        if not had_existing_mo:
            fock_raw = mf.get_fock(h1e, s1e, vhf, dm)
            mo_energy, mo_coeff = mf.eig(fock_raw, s1e, x=x_orth)
            mo_occ = cp.asarray(mf.get_occ(mo_energy, mo_coeff))
            _validate_integer_occ(mo_occ, solver_name=solver_tag)
            mf.converged = False
            mf.cycles = 0
            mf.mo_energy = mo_energy
            mf.mo_coeff = mo_coeff
            mf.mo_occ = mo_occ
        mf.e_tot = e_tot
        mf._finalize()
        zero_stats = {'switched_to_gdm': False, 'n_diis_cycles': 0, 'n_gdm_cycles': 0}
        if stationary_guard_factory is not None:
            zero_stats.update({'n_probes': 0, 'probe_evals': 0})
        return mf.e_tot, zero_stats

    dump_chk = bool(dump_chk) and (mf.chkfile is not None)
    if dump_chk:
        chkfile.save_mol(mol, mf.chkfile)

    diis_obj, owned_diis = _init_hybrid_diis(mf, diis_space, x_orth, e_tot, s1e)
    rot_fn = apply_unitary_mo_rotation_gpu

    state = {
        'dm': dm,
        'vhf': vhf,
        'e_tot': float(e_tot),
        'fock_last': None,
        'fock_raw': None,
        'mo_energy': None,
        'mo_coeff': None,
        'mo_occ': None,
        'occ_np': None,
        'best_e': np.inf,
        'best_state': None,
        'scf_conv': False,
        'switched_to_gdm': False,
        'diis_cycles': 0,
        'gdm_cycles': 0,
        'final_chk_dumped': [False],
        'dm_hist': [],
        'f_hist': [],
    }
    g_anchor = np.inf
    stag_count = 0
    warmup_done = False

    def _eval_state_efv(gdm_mod, mc_eval, mo_eval):
        return _eval_mf_efv_tagged(mf, gdm_mod, mc_eval, mo_eval, h1e, s1e)

    guard_fn = None
    guard_stats_fn = None
    has_probe_guard = False
    if stationary_guard_factory is not None:
        guard_ctx = {
            'mf': mf, 'mol': mol, 'h1e': h1e, 's1e': s1e, 'x_orth': x_orth,
            'max_cycle': max_cycle, 'conv_tol': conv_tol, 'grad_tol': grad_tol,
            'kick_angle': kick_angle,
            'dump_chk': dump_chk, 'diis_obj': diis_obj, 'owned_diis': owned_diis,
            'log': log, 'cput0': cput0,
            'minimal_diagonal_hessian': minimal_diagonal_hessian,
            'min_n_lbfgs_record': min_n_lbfgs_record,
            'max_n_lbfgs_record': max_n_lbfgs_record,
            'max_step_norm': max_step_norm,
            'line_search_c': line_search_c,
            'line_search_tau': line_search_tau,
            'max_n_line_search_attempt': max_n_line_search_attempt,
            'line_search_initial_scale': line_search_initial_scale,
        }
        guard_fn, guard_stats_fn, has_probe_guard = stationary_guard_factory(guard_ctx, state)

    from gpu4pyscf.scf.hf import _needs_fock_last
    while (state['diis_cycles'] + state['gdm_cycles']) < max_cycle:
        t0_cyc = log.init_timer()
        dm_last = state['dm']
        last_e = state['e_tot']
        diis_step = state['diis_cycles']

        if diis_obj is not None:
            diis_obj._e_curr = float(last_e)
        keep_fock_last = _needs_fock_last(mf, diis_obj)
        fock_in = mf.get_fock(h1e, s1e, state['vhf'], dm_last, diis_step, diis_obj, fock_last=state['fock_last'])
        state['fock_last'] = fock_in if keep_fock_last else None

        mo_energy, mo_coeff = mf.eig(fock_in, s1e, x=x_orth)
        fock_in = None
        mo_occ = cp.asarray(mf.get_occ(mo_energy, mo_coeff))
        occ_np = _validate_integer_occ(mo_occ, solver_name=solver_tag)

        # Inject optional deterministic Cycle-1 frontier symmetry seed before
        # make_rdm1 (0 extra get_veff; disabled cleanly when break_symmetry=False).
        if diis_step == 0 and eff_sym_seed > 0.0:
            mo_coeff = _apply_frontier_symmetry_seed_gpu(
                mo_coeff,
                mo_occ,
                angle_rad=eff_sym_seed,
                k_front=symmetry_seed_k,
                mol=mol,
                s1e=s1e,
                mf=mf,
                x_orth=x_orth,
            )

        # Preserve CPArrayWithTag (mo_coeff / mo_occ metadata) across get_veff
        # so DF/RI factorize_dm and numint low-rank fast paths remain active,
        # matching gpu4pyscf.scf.hf._kernel, then strip tag before history storage.
        # Release previous cycle's raw Fock before get_veff (rebuilt right after).
        fock_raw = None
        state['fock_raw'] = None
        dm_tagged = mf.make_rdm1(mo_coeff, mo_occ)
        vhf = mf.get_veff(mol, dm_tagged, dm_last, state['vhf'])
        dm = asarray(dm_tagged)
        fock_raw = _get_unshifted_fock(mf, h1e, s1e, vhf, dm)
        e_tot = float(mf.energy_tot(dm, h1e, vhf))
        norm_gorb = float(cp.linalg.norm(mf.get_grad(mo_coeff, mo_occ, fock_raw)))
        dE = e_tot - last_e
        state['diis_cycles'] += 1
        state['dm'] = dm
        state['vhf'] = vhf
        state['e_tot'] = e_tot
        state['fock_raw'] = fock_raw
        state['mo_energy'] = mo_energy
        state['mo_coeff'] = mo_coeff
        state['mo_occ'] = mo_occ
        state['occ_np'] = occ_np
        state['final_chk_dumped'][0] = False
        log.info('cycle=%d E=%.15g  delta_E=%4.3g  |g|=%4.3g', state['diis_cycles'], e_tot, dE, norm_gorb)

        if state['diis_cycles'] >= 3:
            if norm_gorb < 0.5 * g_anchor:
                g_anchor = norm_gorb
                stag_count = 0
            else:
                stag_count += 1
        else:
            g_anchor = min(g_anchor, norm_gorb)

        dm_hist = state['dm_hist']
        f_hist = state['f_hist']

        cycle = state['diis_cycles'] + state['gdm_cycles'] - 1
        has_conv_hook = callable(mf.check_convergence)
        has_cb = callable(mf.callback)
        cb_env = None
        if has_conv_hook or has_cb:
            norm_ddm = float(cp.linalg.norm(dm - dm_last))
            cb_env = _build_scf_hook_env(
                mf, mol, cycle, e_tot, last_e, norm_gorb, norm_ddm, dm, dm_last,
                mo_energy, mo_coeff, mo_occ, fock_raw, state['fock_last'], vhf,
                h1e, s1e, x_orth, diis_obj, conv_tol, grad_tol,
                dump_chk, t0_cyc, scf_conv=False, log=log,
            )
        # Always invoke mf.check_convergence on every main iteration so user
        # hooks see every cycle, then apply any negative-curvature saddle veto.
        raw_conv_hit = (
            bool(mf.check_convergence(cb_env))
            if has_conv_hook
            else bool(abs(dE) < conv_tol and norm_gorb < grad_tol)
        )

        # WHY: Run the free historical secant screen during local approach
        # (norm_gorb <= g_local with >= 2 history steps) and on SSSCF_FAST also
        # immediately upon raw convergence (>= 1 history step) so fast-converging
        # small-basis saddles cannot slip past early cycles.
        curv_tol = -1.5e-4
        eps_fd = 1.0e-3

        def _eval_stationary_dir_curv(q_blocks, g_vo_0_list):
            with _preserve_mf_state(mf):
                mc_p = rot_fn(mo_coeff, q_blocks, angle_rad=eps_fd)
                dm_p = mf.make_rdm1(mc_p, mo_occ)
                vhf_p = mf.get_veff(mol, dm_p)
                fk_p = _get_unshifted_fock(mf, h1e, s1e, vhf_p, asarray(dm_p))
            w_parts = []
            for (sp_b, oi_b, vi_b, _xb), g_vo_0 in zip(q_blocks, g_vo_0_list):
                c_p = cp.asarray(mc_p[sp_b]) if sp_b is not None else cp.asarray(mc_p)
                f_p = cp.asarray(fk_p[sp_b]) if sp_b is not None else cp.asarray(fk_p)
                g_vo_p = c_p[:, vi_b].conj().T @ (f_p @ c_p[:, oi_b])
                w_parts.append(((g_vo_p - g_vo_0) / eps_fd).ravel())
            mc_p = dm_p = vhf_p = fk_p = None
            return cp.concatenate(w_parts)

        _eval_stationary_dir_curv.eps_fd = eps_fd

        curv_reason = None
        x_neg_blocks = None
        if (norm_gorb <= g_local and len(dm_hist) >= 2) or (
            screen_subh_on_raw_conv and raw_conv_hit and len(dm_hist) >= 1
        ):
            # INVARIANT: Keep mid-trajectory secant floor at 2e-3 Ha (loosening
            # to 5e-3 misses ct_I_O3 FAST saddle) and -1.5e-4 Ha at stationarity.
            lam_tol = curv_tol if raw_conv_hit else -max(2.0e-3, norm_gorb)
            stat_probe = (
                (None, minimal_diagonal_hessian, _eval_stationary_dir_curv)
                if (
                    screen_subh_on_raw_conv
                    and raw_conv_hit
                    and eff_sym_seed > 0.0
                    and kick_angle > 0.0
                    and (not _has_nonzero_level_shift(mf.level_shift))
                    and (state['diis_cycles'] + state['gdm_cycles']) < max_cycle
                    and _can_handoff_to_gdm(occ_np, mo_coeff, fock_raw)
                )
                else None
            )
            lam4, asym_ratio, x_neg = subspace_hessian_ritz_gpu(
                mo_coeff, mo_occ, s1e, dm, fock_raw, dm_hist, f_hist,
                m_max=subspace_size,
                min_hist=1 if (screen_subh_on_raw_conv and raw_conv_hit) else 2,
                neg_tol=lam_tol, asym_tol=asym_max,
                stationary_probe=stat_probe,
            )
            stat_probe = None
            if lam4 is not None and asym_ratio < asym_max and lam4 < lam_tol:
                curv_reason = f'subh_lam4({lam4:.4f})'
                x_neg_blocks = x_neg
            x_neg = None

        conv_hit = raw_conv_hit and (curv_reason is None)

        # When mf.level_shift is active and raw DIIS convergence triggers,
        # canonicalize and verify convergence on the unshifted Fock matrix
        # BEFORE stationary screening and final callback(scf_conv=True)/dump_chk.
        if conv_hit and _has_nonzero_level_shift(mf.level_shift) and fock_raw is not None:
            mo_energy, mo_coeff = mf.eig(fock_raw, s1e, x=x_orth)
            mo_occ = cp.asarray(mf.get_occ(mo_energy, mo_coeff))
            occ_np = _validate_integer_occ(mo_occ, solver_name=solver_tag)
            dm_last = dm
            dm_tagged = mf.make_rdm1(mo_coeff, mo_occ)
            vhf = mf.get_veff(mol, dm_tagged, dm_last, vhf)
            dm = asarray(dm_tagged)
            e_tot, last_e = float(mf.energy_tot(dm, h1e, vhf)), e_tot
            fock_raw = _get_unshifted_fock(mf, h1e, s1e, vhf, dm)
            norm_gorb = float(cp.linalg.norm(mf.get_grad(mo_coeff, mo_occ, fock_raw)))
            state['dm'] = dm
            state['vhf'] = vhf
            state['e_tot'] = e_tot
            state['fock_raw'] = fock_raw
            state['mo_energy'] = mo_energy
            state['mo_coeff'] = mo_coeff
            state['mo_occ'] = mo_occ
            state['occ_np'] = occ_np
            relaxed_ctol = conv_tol * 10
            relaxed_gtol = grad_tol * 3
            if has_conv_hook or has_cb:
                norm_ddm = float(cp.linalg.norm(dm - dm_last))
                cb_env = _build_scf_hook_env(
                    mf, mol, cycle, e_tot, last_e, norm_gorb, norm_ddm, dm, dm_last,
                    mo_energy, mo_coeff, mo_occ, fock_raw, state['fock_last'], vhf,
                    h1e, s1e, x_orth, diis_obj, relaxed_ctol, relaxed_gtol,
                    dump_chk, t0_cyc, scf_conv=False, log=log,
                )
            conv_hit = (
                bool(mf.check_convergence(cb_env))
                if has_conv_hook
                else bool(abs(e_tot - last_e) < relaxed_ctol or norm_gorb < relaxed_gtol)
            )
            if (
                conv_hit
                and screen_subh_on_raw_conv
                and eff_sym_seed > 0.0
                and kick_angle > 0.0
                and len(dm_hist) >= 1
                and (state['diis_cycles'] + state['gdm_cycles']) < max_cycle
                and _can_handoff_to_gdm(occ_np, mo_coeff, fock_raw)
            ):
                lam_ls, asym_ls, x_ls = subspace_hessian_ritz_gpu(
                    mo_coeff, mo_occ, s1e, dm, fock_raw, dm_hist, f_hist,
                    m_max=subspace_size, min_hist=1,
                    neg_tol=curv_tol, asym_tol=asym_max,
                    stationary_probe=(None, minimal_diagonal_hessian, _eval_stationary_dir_curv),
                )
                if lam_ls is not None and asym_ls < asym_max and lam_ls < curv_tol:
                    curv_reason = f'subh_lam4({lam_ls:.4f})'
                    x_neg_blocks = x_ls
                    conv_hit = False
                x_ls = None
        _eval_stationary_dir_curv = None

        def _emit_step(final_conv):
            if dump_chk:
                mf.dump_chk({
                    'mol': mol,
                    'mo_energy': state['mo_energy'],
                    'mo_occ': state['mo_occ'],
                    'mo_coeff': state['mo_coeff'],
                    'e_tot': float(state['e_tot']),
                })
                state['final_chk_dumped'][0] = True
            if has_cb:
                cb_env['mo_energy'] = state['mo_energy']
                cb_env['mo_coeff'] = state['mo_coeff']
                cb_env['mo_occ'] = state['mo_occ']
                cb_env['scf_conv'] = bool(final_conv)
                mf.callback(cb_env)

        if conv_hit:
            if guard_fn is not None:
                dm_last = dm_tagged = fock_in = dm = vhf = None
                mo_coeff = mo_energy = mo_occ = None
                if not has_cb:
                    cb_env = None
                    state['dm'] = None
                    state['vhf'] = None
                fk_box = [fock_raw]
                fock_raw = state['fock_raw'] = None
                act = guard_fn(fk_box.pop(0), on_step_verdict=_emit_step)
                if act == 'continue_diis':
                    state['final_chk_dumped'][0] = False
                    dm_hist.clear()
                    f_hist.clear()
                    g_anchor = np.inf
                    stag_count = 0
                    continue
                break
            if (not _has_nonzero_level_shift(mf.level_shift)) and fock_raw is not None:
                _commit_physical_semicanonical_orbitals(mf, state, fock_raw)
            state['scf_conv'] = True
            _emit_step(True)
            break

        # WHY: Non-idempotent promolecular guesses often raise energy on Cycle 1
        # (dE > 0) for benign wide-gap molecules (gap0 >= 0.10 Ha) or systems
        # with deep bulk/core-valence level inversions (-gap1 >= 0.80 * ||F_ov||_2),
        # where the exact 2x2 orbital swap angle is already large (>= 0.975 rad,
        # approaching pi/2 near the 2-step <= 1.0 rad GDM trust-region ceiling)
        # and can strand the density on a halfway saddle ridge after ODIIS reset.
        # Gate Cycle-1 GDM warmup on the
        # dimensionless, scale- and unitarily-invariant coupling-dominance ratio
        # 0 < -gap1_s < 0.80 * ||F_ov,s||_2 (size-intensive across molecular scales).
        rem_warm = max_cycle - (state['diis_cycles'] + state['gdm_cycles'])
        if (
            (not warmup_done)
            and state['diis_cycles'] == 1
            and dE > 0.0
            and _should_run_cycle1_warmup(occ_np, mo_energy, mo_coeff, fock_raw, step_limit, rem_warm)
            and _can_handoff_to_gdm(occ_np, mo_coeff, fock_raw)
        ):
            warmup_done = True
            _emit_step(False)
            # WHY: Release Cycle-1 density and pass MO/Fock/vhf via pop before
            # entering 2-step GDM warmup (with best_state deferred past warmup)
            # so four full AO matrices are freed during warmup get_veff calls.
            dm_last = dm_tagged = fock_in = cb_env = dm = None
            state['dm'] = None
            w_in = [mo_coeff, mo_energy, mo_occ, fock_raw, vhf, state['fock_last']]
            mo_coeff = mo_energy = mo_occ = fock_raw = vhf = None
            state['mo_coeff'] = state['mo_energy'] = state['mo_occ'] = None
            state['fock_raw'] = state['vhf'] = state['fock_last'] = None
            state['final_chk_dumped'][0] = False
            g_conv, g_etot, g_me, g_mc, g_mo, gc, fk_g, vhf_g, pending_gdm = _continue_with_gdm(
                mf, w_in.pop(0), w_in.pop(0), w_in.pop(0), h1e, s1e, w_in.pop(0), e_tot,
                2, conv_tol, grad_tol,
                minimal_diagonal_hessian, min_n_lbfgs_record, max_n_lbfgs_record,
                max_step_norm, line_search_c, line_search_tau,
                max_n_line_search_attempt, line_search_initial_scale, log,
                cycle_offset=state['diis_cycles'] + state['gdm_cycles'],
                dump_chk=dump_chk, vhf=w_in.pop(0), x_orth=x_orth,
                mf_diis=diis_obj, fock_last=w_in.pop(0), t0=cput0,
                defer_conv_emit=bool(has_probe_guard), return_details=True,
                solver_tag=solver_tag, final_chk_box=state['final_chk_dumped'],
            )
            state['e_tot'] = float(g_etot)
            state['mo_energy'] = g_me
            state['mo_coeff'] = g_mc
            state['mo_occ'] = g_mo
            state['occ_np'] = _validate_integer_occ(g_mo, solver_name=solver_tag)
            state['vhf'] = vhf_g
            state['fock_raw'] = fk_g
            if int(gc) > 0:
                state['switched_to_gdm'] = True
            state['gdm_cycles'] += int(gc)
            if g_conv:
                if guard_fn is not None:
                    if not has_cb:
                        state['dm'] = None
                        state['vhf'] = None
                    fk_box = [fk_g]
                    g_me = g_mc = g_mo = fk_g = vhf_g = state['fock_raw'] = None
                    act = guard_fn(fk_box.pop(0), on_step_verdict=pending_gdm, from_gdm=True)
                    if act == 'continue_diis':
                        state['final_chk_dumped'][0] = False
                        dm_hist.clear()
                        f_hist.clear()
                        g_anchor = np.inf
                        stag_count = 0
                        continue
                    break
                state['scf_conv'] = True
                break
            state['dm'] = asarray(mf.make_rdm1(g_mc, g_mo))
            # WHY: Reset solver-owned ODIIS cleanly on the warm-started idempotent
            # manifold with fock_last=None so neither pre-warmup nor intermediate
            # warmup Fock matrices can pull ODIIS back across the basin boundary.
            if (state['diis_cycles'] + state['gdm_cycles']) < max_cycle:
                state['final_chk_dumped'][0] = False
            _reset_hybrid_diis(diis_obj, owned_diis, x_orth, g_etot)
            state['fock_last'] = None
            dm_hist.clear()
            f_hist.clear()
            g_anchor = np.inf
            stag_count = 0
            if (state['diis_cycles'] + state['gdm_cycles']) < max_cycle and float(g_etot) < state['best_e']:
                state['best_e'] = float(g_etot)
                state['best_state'] = None
                state['best_state'] = _snapshot_best_state(
                    mf, g_mc, g_me, g_mo, fk_g, vhf_g, g_etot,
                    to_host=_should_offload_to_host(),
                )
            g_me = g_mc = g_mo = fk_g = vhf_g = None
            continue

        reason = curv_reason
        if reason is None:
            if state['diis_cycles'] >= step_limit:
                reason = f"step_limit({state['diis_cycles']})"
            elif stag_count >= stag_window:
                reason = f'stag_W{stag_window}'

        if (
            reason is not None
            and (state['diis_cycles'] + state['gdm_cycles']) < max_cycle
            and _can_handoff_to_gdm(occ_np, mo_coeff, fock_raw)
        ):
            # Emit current DIIS step hooks BEFORE mutating mf.with_solvent or
            # mf.scf_summary via secant kick or best_state restoration so
            # callback(cb_env) sees a consistent state matching cb_env.
            _emit_step(False)
            state['final_chk_dumped'][0] = False
            from gpu4pyscf.scf import gdm as gdm_mod
            rem = max_cycle - (state['diis_cycles'] + state['gdm_cycles'])
            kick_descended = False
            if x_neg_blocks is not None and kick_angle > 0.0:
                at_stationary_saddle = bool(raw_conv_hit or norm_gorb < grad_tol)
                (
                    mc_s, me_s, mo_s, fk_s, vhf_s, e_s,
                    _, kick_descended,
                ) = _try_secant_kick_gpu(
                    mf, gdm_mod, mo_coeff, mo_energy, mo_occ, fock_raw, vhf, e_tot,
                    x_neg_blocks, kick_angle, at_stationary_saddle,
                    rot_fn, _eval_state_efv,
                )
            else:
                if state['best_state'] is not None and state['best_e'] < e_tot:
                    mc_s, me_s, mo_s, fk_s, vhf_s, e_s = _restore_best_state(mf, state['best_state'])
                else:
                    mc_s, me_s, mo_s, fk_s, vhf_s, e_s = mo_coeff, mo_energy, mo_occ, fock_raw, vhf, e_tot

            log.info('%s switching to GDM at cycle %d (%s)', solver_tag, state['diis_cycles'], reason)
            entry_changed_gdm = bool(kick_descended or (mc_s is not mo_coeff))
            subh_unresolved = (curv_reason is not None) and (not kick_descended)
            e_unresolved_ref = float(e_tot)
            defer_gdm_emit = bool(has_probe_guard or subh_unresolved)
            # Release internal DIIS/secant and discarded DIIS AO buffers before
            # entering GDM (especially when rolling back to an earlier best_state)
            # so large-molecule L-BFGS + get_veff peak VRAM is not inflated.
            dm_hist.clear()
            f_hist.clear()
            state['best_state'] = None
            prev_dm_entry = dm if entry_changed_gdm and (has_conv_hook or has_cb) else None
            state['dm'] = None
            state['vhf'] = None
            state['fock_raw'] = None
            fock_last_gdm = state['fock_last'] if (has_conv_hook or has_cb) else None
            state['fock_last'] = None
            dm = None
            vhf = None
            fock_raw = None
            dm_last = None
            dm_tagged = None
            fock_in = None
            cb_env = None
            if not subh_unresolved or has_probe_guard:
                mo_coeff = None
                mo_energy = None
                mo_occ = None
                x_neg_blocks = None
                state['mo_coeff'] = None
                state['mo_energy'] = None
                state['mo_occ'] = None
            _release_owned_diis_buffers(diis_obj, owned_diis)
            # INVARIANT: Keep 1e-4 on Cycle-1 warmup (raising globally destroys
            # anisotropic 1/gap multi-min basin selection); apply 0.02 floor only here.
            mdh_handoff = max(float(minimal_diagonal_hessian), 0.02)
            gdm_in = [mc_s, me_s, mo_s, fk_s, vhf_s, fock_last_gdm, prev_dm_entry]
            mc_s = me_s = mo_s = fk_s = vhf_s = fock_last_gdm = prev_dm_entry = None
            g_conv, g_etot, g_me, g_mc, g_mo, gdm_cyc, fk_g, vhf_g, pending_emit = _continue_with_gdm(
                mf,
                gdm_in.pop(0),
                gdm_in.pop(0),
                gdm_in.pop(0),
                h1e,
                s1e,
                gdm_in.pop(0),
                e_s,
                rem,
                conv_tol,
                grad_tol,
                mdh_handoff,
                min_n_lbfgs_record,
                max_n_lbfgs_record,
                max_step_norm,
                line_search_c,
                line_search_tau,
                max_n_line_search_attempt,
                line_search_initial_scale,
                log,
                cycle_offset=state['diis_cycles'] + state['gdm_cycles'],
                dump_chk=dump_chk,
                vhf=gdm_in.pop(0),
                x_orth=x_orth,
                mf_diis=diis_obj,
                fock_last=gdm_in.pop(0),
                t0=cput0,
                defer_conv_emit=defer_gdm_emit,
                return_details=True,
                solver_tag=solver_tag,
                final_chk_box=state['final_chk_dumped'],
                prev_e_entry=e_unresolved_ref if entry_changed_gdm else None,
                prev_dm_entry=gdm_in.pop(0),
            )
            state['scf_conv'] = bool(g_conv)
            state['e_tot'] = float(g_etot)
            state['mo_energy'] = g_me
            state['mo_coeff'] = g_mc
            state['mo_occ'] = g_mo
            state['occ_np'] = _validate_integer_occ(g_mo, solver_name=solver_tag)
            state['vhf'] = vhf_g
            state['fock_raw'] = fk_g
            state['switched_to_gdm'] = True
            state['gdm_cycles'] += int(gdm_cyc)

            if state['scf_conv'] and has_probe_guard and guard_fn is not None:
                if not has_cb:
                    state['dm'] = None
                    state['vhf'] = None
                fk_box = [fk_g]
                vhf_g = fk_g = g_mc = g_me = g_mo = state['fock_raw'] = None
                act = guard_fn(fk_box.pop(0), on_step_verdict=pending_emit, from_gdm=True)
                if act == 'continue_diis':
                    state['final_chk_dumped'][0] = False
                    dm_hist.clear()
                    f_hist.clear()
                    g_anchor = np.inf
                    stag_count = 0
                    continue
            else:
                # WHY: Historical secant curvature can be negative even when the
                # final converged state is a strict local minimum (non-convex
                # trajectory chord). Before vetoing convergence, verify the actual
                # local directional curvature at the final stationary point via
                # central finite-difference along the suspect secant direction.
                if (
                    state['scf_conv']
                    and subh_unresolved
                    and state['e_tot'] >= e_unresolved_ref - max(conv_tol, 1.0e-9)
                ):
                    curv_loc = -1.0
                    if x_neg_blocks is not None:
                        uhf_cur = _is_uhf_coeff(g_mc)
                        occ_sc = 1.0 if uhf_cur else 2.0
                        x_aligned = []
                        nrm2_al = 0.0
                        for sp_b, oi_b, vi_b, x_vo_b in x_neg_blocks:
                            c_old = cp.asarray(mo_coeff[sp_b]) if sp_b is not None else cp.asarray(mo_coeff)
                            c_new = cp.asarray(g_mc[sp_b]) if sp_b is not None else cp.asarray(g_mc)
                            o_new_np = np.asarray(
                                cp.asnumpy(g_mo[sp_b] if sp_b is not None else g_mo), dtype=np.float64
                            )
                            oi_n = np.where(o_new_np > 0.5)[0]
                            vi_n = np.where(o_new_np <= 0.5)[0]
                            if len(oi_n) == len(oi_b) and len(vi_n) == len(vi_b):
                                u_o = (s1e @ c_new[:, oi_n]).conj().T @ c_old[:, oi_b]
                                u_v = (s1e @ c_new[:, vi_n]).conj().T @ c_old[:, vi_b]
                                x_al = u_v @ x_vo_b @ u_o.conj().T
                                nrm2_al += float(cp.vdot(x_al, x_al).real)
                                x_aligned.append((sp_b, oi_n, vi_n, x_al))
                        if nrm2_al > 1.0e-12:
                            inv_n = 1.0 / math.sqrt(nrm2_al)
                            x_unit = [(sp_b, oi_n, vi_n, inv_n * x_al) for sp_b, oi_n, vi_n, x_al in x_aligned]
                            def _local_curv_cd(eps_cd):
                                def _dir_grad(mc_t, fk_t):
                                    val = 0.0
                                    for sp_b, oi_n, vi_n, x_u in x_unit:
                                        c_t = cp.asarray(mc_t[sp_b]) if sp_b is not None else cp.asarray(mc_t)
                                        f_t = cp.asarray(fk_t[sp_b]) if sp_b is not None else cp.asarray(fk_t)
                                        g_vo = c_t[:, vi_n].conj().T @ (f_t @ c_t[:, oi_n])
                                        val += 2.0 * occ_sc * float(cp.vdot(g_vo, x_u).real)
                                    return val
                                with _preserve_mf_state(mf):
                                    mc_p = rot_fn(g_mc, x_unit, angle_rad=eps_cd)
                                    ep, fk_p, _ = _eval_state_efv(gdm_mod, mc_p, g_mo)
                                    gp = _dir_grad(mc_p, fk_p)
                                    mc_m = rot_fn(g_mc, x_unit, angle_rad=-eps_cd)
                                    em, fk_m, _ = _eval_state_efv(gdm_mod, mc_m, g_mo)
                                    gm = _dir_grad(mc_m, fk_m)
                                return 0.5 * (gp - gm) / eps_cd, min(float(ep), float(em)) - float(state['e_tot'])
                            # WHY: Coarse steps (+/-1e-3 .. +/-1e-5) can all straddle
                            # a narrow negative-curvature basin and agree spuriously.
                            # In this rare conflict branch (historical negative secant
                            # with zero GDM energy descent), verify down to fine scale
                            # eps = 1e-6 rad while checking direct trial energy descent
                            # (< -conv_tol) at zero extra get_veff cost; basins narrower
                            # than 1e-6 rad lie below first-order FD noise resolution.
                            # WHY: Use a tight 2-ULP float64 energy noise floor
                            # (2 * np.spacing(|E|)) so 1-ULP rounding jitter on
                            # large-energy heavy-atom true minima (|E|=2e4 Ha,
                            # conv_tol=1e-12) is suppressed without swallowing
                            # genuine >100-ULP trial descents under a constant
                            # energy shift.
                            de_desc_tol = max(conv_tol, 2.0 * float(np.spacing(abs(float(state['e_tot'])))))
                            eps_cd = 1.0e-3
                            curv_prev, min_de = _local_curv_cd(eps_cd)
                            curv_loc = curv_prev
                            local_descent = (min_de < -de_desc_tol)
                            curv_resolved = True
                            if (curv_prev >= curv_tol) and (not local_descent):
                                curv_resolved = False
                                n_shrink = 3
                                for shrink_i in range(n_shrink):
                                    eps_cd *= 0.1
                                    curv_next, min_de = _local_curv_cd(eps_cd)
                                    curv_loc = min(curv_loc, curv_next)
                                    if min_de < -de_desc_tol:
                                        local_descent = True
                                        curv_resolved = True
                                        break
                                    if curv_next < curv_tol:
                                        curv_resolved = True
                                        break
                                    if (shrink_i + 1) == n_shrink and abs(curv_next - curv_prev) <= 0.25 * max(abs(curv_next), abs(curv_tol)):
                                        curv_resolved = True
                                        break
                                    curv_prev = curv_next
                        else:
                            curv_resolved = False
                    else:
                        curv_resolved = False
                    if (curv_loc < curv_tol) or local_descent or (not curv_resolved):
                        log.warn(
                            '%s confirmed negative or unresolved local curvature (%.4g) '
                            'along %s without energy descent; marking unconverged.',
                            solver_tag,
                            curv_loc,
                            curv_reason,
                        )
                        state['scf_conv'] = False
                if pending_emit is not None:
                    pending_emit(bool(state['scf_conv']))
            break

        _emit_step(False)
        if (state['diis_cycles'] + state['gdm_cycles']) >= max_cycle:
            break
        offload_hist = _should_offload_to_host()
        # WHY: Snapshot best_state only when continuing DIIS (skipping wasted
        # 1.7 GB copies on exhausted max_cycle or immediate GDM handoff steps).
        if e_tot < state['best_e']:
            state['best_e'] = e_tot
            state['best_state'] = None
            state['best_state'] = _snapshot_best_state(
                mf, mo_coeff, mo_energy, mo_occ, fock_raw, vhf, e_tot,
                to_host=offload_hist,
            )
        if offload_hist:
            for idx in range(len(dm_hist)):
                if not isinstance(dm_hist[idx], np.ndarray):
                    dm_hist[idx] = _copy_array_for_storage(dm_hist[idx], to_host=True)
                if not isinstance(f_hist[idx], np.ndarray):
                    f_hist[idx] = _copy_array_for_storage(f_hist[idx], to_host=True)
            state['best_state'] = _offload_best_state_to_host(state['best_state'])
        dm_hist.append(_copy_array_for_storage(dm, to_host=offload_hist))
        f_hist.append(_copy_array_for_storage(fock_raw, to_host=offload_hist))
        if len(dm_hist) > subspace_size:
            dm_hist.pop(0)
            f_hist.pop(0)

    mf.converged = bool(state['scf_conv'])
    mf.cycles = int(state['diis_cycles'] + state['gdm_cycles'])
    mf.e_tot = float(state['e_tot'])
    mf.mo_energy = state['mo_energy']
    mf.mo_coeff = state['mo_coeff']
    mf.mo_occ = state['mo_occ']
    _refresh_scf_summary_gap(mf, mf.mo_energy, mf.mo_occ)
    if dump_chk and not state['final_chk_dumped'][0]:
        mf.dump_chk({
            'mol': mol,
            'mo_energy': mf.mo_energy,
            'mo_occ': mf.mo_occ,
            'mo_coeff': mf.mo_coeff,
            'e_tot': mf.e_tot,
        })
    log.timer(f'{solver_tag} SCF', *cput0)
    mf._finalize()
    out_stats = {
        'switched_to_gdm': bool(state['switched_to_gdm']),
        'n_diis_cycles': int(state['diis_cycles']),
        'n_gdm_cycles': int(state['gdm_cycles']),
    }
    if guard_stats_fn is not None:
        out_stats.update(guard_stats_fn())
    return mf.e_tot, out_stats


class _HybridSCFBase:
    """Shared wrapper base for ``SSSCF_FAST`` and ``SSSCF`` holding common
    hybrid ODIIS->GDM attributes and lifecycle hooks without coupling their
    public types."""

    _keys = {}
    _solver_name = 'SSSCF_FAST'
    _undo_method_name = 'undo_ssscf_fast'

    def __init__(self, mf):
        _validate_mf(mf, solver_name=self._solver_name)
        from gpu4pyscf.scf.hf import _has_custom_diis_space
        self.mf = mf
        self.diis_space = int(mf.diis_space) if _has_custom_diis_space(mf) else diis_mod.ODIIS.default_space
        self.step_limit = 30
        self.stag_window = 10
        self.g_local = 0.015
        self.asym_max = 0.25
        self.kick_angle = 0.35
        self.subspace_size = 4

        # Native GDM continuation parameters (aligned with gpu4pyscf.scf.gdm.GDM).
        self.minimal_diagonal_hessian = 1e-4
        self.min_n_lbfgs_record = 1
        self.max_n_lbfgs_record = 20
        self.max_step_norm = 0.5
        self.line_search_c = 1e-4
        self.line_search_tau = 0.5
        self.max_n_line_search_attempt = 8
        self.line_search_initial_scale = 1.0

        self.switched_to_gdm = False
        self.n_diis_cycles = 0
        self.n_gdm_cycles = 0

    to_gpu = utils.to_gpu
    device = utils.device

    def to_cpu(self):
        raise NotImplementedError(f'{self._solver_name} is not implemented in CPU mode')

    def build(self, mol=None):
        self.mf.build(mol)
        return self

    def reset(self, mol=None):
        self.mf.reset(mol)
        self.switched_to_gdm = False
        self.n_diis_cycles = 0
        self.n_gdm_cycles = 0
        return self

    def _error_undo_first(self, *args, **kwargs):
        raise ValueError(f'Please call {self._undo_method_name}() first to get the mean-field object back!')

    nuc_grad_method = _error_undo_first
    Gradients = _error_undo_first
    Hessian = _error_undo_first

    def _common_kernel_kwargs(self):
        return {
            'diis_space': self.diis_space,
            'step_limit': self.step_limit,
            'stag_window': self.stag_window,
            'g_local': self.g_local,
            'asym_max': self.asym_max,
            'kick_angle': self.kick_angle,
            'subspace_size': self.subspace_size,
            'minimal_diagonal_hessian': self.minimal_diagonal_hessian,
            'min_n_lbfgs_record': self.min_n_lbfgs_record,
            'max_n_lbfgs_record': self.max_n_lbfgs_record,
            'max_step_norm': self.max_step_norm,
            'line_search_c': self.line_search_c,
            'line_search_tau': self.line_search_tau,
            'max_n_line_search_attempt': self.max_n_line_search_attempt,
            'line_search_initial_scale': self.line_search_initial_scale,
        }


class SSSCF_FAST(_HybridSCFBase):
    """Wrapper around a molecular GPU4PySCF SCF object running ``ODIIS`` with
    symmetry-seeded Grassmannian subspace-Hessian screening and stagnation/step
    handoff to native GDM.
    """

    _solver_name = 'SSSCF_FAST'
    _undo_method_name = 'undo_ssscf_fast'

    def __init__(self, mf, break_symmetry=True, symmetry_seed=0.015, symmetry_seed_k=8):
        super().__init__(mf)
        if (not math.isfinite(float(symmetry_seed))) or float(symmetry_seed) < 0.0:
            raise ValueError(f'symmetry_seed must be finite and non-negative, got {symmetry_seed}')
        # Explicit user-controllable symmetry-breaking seed (default enabled;
        # set break_symmetry=False or symmetry_seed=0.0 to strictly preserve symmetry).
        self.break_symmetry = bool(break_symmetry)
        self.symmetry_seed = float(symmetry_seed)
        self.symmetry_seed_k = int(symmetry_seed_k)

    def undo_ssscf_fast(self):
        return self.mf

    def kernel(self, dm0=None, dump_chk=True):
        dm0_box = [dm0]
        dm0 = None
        e_tot, stats = _kernel(
            self.mf,
            dm0_box.pop(),
            dump_chk=dump_chk,
            **self._common_kernel_kwargs(),
            break_symmetry=self.break_symmetry,
            symmetry_seed=self.symmetry_seed,
            symmetry_seed_k=self.symmetry_seed_k,
        )
        self.switched_to_gdm = stats['switched_to_gdm']
        self.n_diis_cycles = stats['n_diis_cycles']
        self.n_gdm_cycles = stats['n_gdm_cycles']
        return e_tot


def ssscf_fast(mf, break_symmetry=True, symmetry_seed=0.015, symmetry_seed_k=8):
    """Wrap a molecular RHF/RKS or UHF/UKS object in ``SSSCF_FAST`` (mirrors ``gdm(mf)``).

    Args:
        mf: Molecular GPU4PySCF RHF/RKS or UHF/UKS object.
        break_symmetry: If True (default), apply a deterministic Cycle-1
            frontier orbital rotation of angle ``symmetry_seed`` rad (at 0 extra
            Cycle-1 ``get_veff``) so symmetry-locked saddle points are exposed to
            ``subh_lam4`` screening (0 extra ``get_veff`` mid-run, with targeted
            stationary refinement when singlet-locked: up to 3 Davidson steps,
            or 6 extra ``get_veff`` calls including central differences). Set
            False (or ``symmetry_seed=0.0``) to strictly preserve initial symmetry.
        symmetry_seed: Frontier rotation angle in radians (default 0.015).
        symmetry_seed_k: Number of frontier occ/virt orbitals per side (default 8).
    """
    if (not math.isfinite(float(symmetry_seed))) or float(symmetry_seed) < 0.0:
        raise ValueError(f'symmetry_seed must be finite and non-negative, got {symmetry_seed}')
    if isinstance(mf, SSSCF_FAST):
        mf.break_symmetry = bool(break_symmetry)
        mf.symmetry_seed = float(symmetry_seed)
        mf.symmetry_seed_k = int(symmetry_seed_k)
        return mf
    return SSSCF_FAST(
        mf,
        break_symmetry=break_symmetry,
        symmetry_seed=symmetry_seed,
        symmetry_seed_k=symmetry_seed_k,
    )
