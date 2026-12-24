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

"""Optimal-Damping Accelerated DIIS (ODIIS) for molecular SCF.

References:
    P. Pulay, J. Comput. Chem. 3, 556 (1982).
    E. Cances and C. Le Bris, Int. J. Quantum Chem. 79, 82 (2000).
    J. Barzilai and J. M. Borwein, IMA J. Numer. Anal. 8, 141 (1988).
    M. Chupin, M.-S. Dupuy, G. Legendre, and E. Sere,
    ESAIM: M2AN 55, 2785 (2021).
"""

import numpy as np
import cupy as cp
import gpu4pyscf.lib as lib
from gpu4pyscf.lib import logger, utils
from gpu4pyscf.lib.cupy_helper import asarray, get_avail_mem, pack_tril, unpack_tril
from gpu4pyscf.scf import ghf, hf, rohf, uhf
from gpu4pyscf.scf.diis import CDIIS

__all__ = ['ODIIS', 'ODIIS_SCF', 'odiis']

# Capture the default Aufbau occupation methods at import time so class-level
# monkeypatches (such as excited-state MOM trackers installed on UHF.get_occ)
# are rejected consistently alongside instance-level overrides.
_NATIVE_GET_OCC = (hf.get_occ, uhf.UHF.get_occ, rohf.ROHF.get_occ, ghf.GHF.get_occ)


def _as_fock_array(x):
    """Convert a matrix or (alpha, beta) pair into a plain CuPy ndarray."""
    if isinstance(x, (tuple, list)):
        return cp.stack([asarray(xi) for xi in x], axis=0)
    return asarray(x)


def _validate_mf(mf, solver='ODIIS'):
    """Reject unsupported SCF drivers before integral builds or checkpoint writes."""
    from gpu4pyscf.dft.ucdft import CDFTBaseMixin
    from gpu4pyscf.scf import hf_lowmem, smearing, soscf

    if not isinstance(mf, hf.SCF):
        raise TypeError(f'{solver} requires a gpu4pyscf SCF object, got {type(mf)}')
    if isinstance(mf, rohf.HF1e):
        raise NotImplementedError(f'{solver} does not support HF1e')
    if isinstance(mf, hf_lowmem.RHF) or type(mf).kernel is hf_lowmem.kernel:
        raise NotImplementedError(f'{solver} does not support low-memory SCF')
    if any(cls.__module__.startswith('gpu4pyscf.sem.') for cls in type(mf).__mro__):
        raise NotImplementedError(f'{solver} does not support semi-empirical SCF')
    if isinstance(mf, soscf._CIAH_SOSCF) or hasattr(mf, 'undo_newton'):
        raise NotImplementedError(f'{solver} does not support Newton/SOSCF')
    if isinstance(mf, CDFTBaseMixin) or getattr(mf, 'n_constraints', 0):
        raise NotImplementedError(f'{solver} does not support constrained DFT')
    if getattr(mf, 'kpts', None) is not None or hasattr(mf, 'cell'):
        raise NotImplementedError(f'{solver} does not support periodic SCF')
    if isinstance(mf, smearing._SmearingSCF) or hasattr(mf, 'smearing_method'):
        raise NotImplementedError(f'{solver} does not support fractional occupations')
    if solver != 'ODIIS':
        if isinstance(mf, rohf.ROHF):
            raise NotImplementedError(f'{solver} does not support ROHF/ROKS; use ODIIS')
        if not isinstance(mf, (hf.RHF, uhf.UHF)):
            raise NotImplementedError(f'{solver} requires molecular RHF/RKS or UHF/UKS')
    if getattr(mf.get_occ, '__func__', None) not in _NATIVE_GET_OCC:
        raise NotImplementedError(f'{solver} does not support custom get_occ or MOM')


class ODIIS(CDIIS):
    """Optimal-Damping Accelerated DIIS (ODIIS) for molecular SCF.

    Use ``mf.DIIS = ODIIS`` or ``scf.odiis(mf)`` for first-order molecular SCF
    with integer Aufbau occupations (RHF/RKS, UHF/UKS, ROHF/ROKS, GHF). Uphill
    steps apply Cances-Le Bris optimal damping without discarding the Pulay
    subspace; non-uphill steps combine Pulay extrapolation with a type-2
    Barzilai-Borwein damped Anderson mixing step (disabled once the maximum
    commutator element drops to ``5e-4`` Ha so asymptotic Pulay convergence
    remains undamped).

    Attributes:
        space : int
            Maximum DIIS subspace size (default 15; automatically reduced to as
            few as 8 slots to stay within ``max_vram_fraction`` of free GPU
            memory unless ``mf.diis_space`` or ``space`` was set explicitly).
        damp : float
            Optional linear Fock damping factor inherited from ``mf.diis_damp``
            (default 0).
        rollback : int or bool
            Optional subspace rollback size inherited from ``mf.diis_space_rollback``.
        incore : bool or None
            Store intermediates in GPU memory when True or host memory when
            False. ``None`` selects automatically from available GPU memory.
    """

    default_space = 15
    min_auto_space = 8
    max_vram_fraction = 0.05
    needs_spin_fock = True

    @staticmethod
    def to_cpu():
        raise NotImplementedError('ODIIS is not implemented in CPU mode')

    def __init__(self, mf=None, filename=None):
        super().__init__(mf, filename)
        self.space = self.default_space
        self._auto_space = True
        self._init_odiis_state()

    def _configure_storage(self, f_tril_nbytes, e_tril_nbytes, aux_full_nbytes):
        """Select window size and GPU/host storage before the first insertion."""
        if self.incore is not None and not self._auto_space:
            return
        mem_avail = get_avail_mem()
        slot_bytes = 2 * f_tril_nbytes + e_tril_nbytes
        if self._auto_space and self.space == self.default_space:
            slots = int(self.max_vram_fraction * mem_avail) // slot_bytes
            self.space = max(self.min_auto_space, min(slots, self.default_space))
            if self.space < self.default_space:
                logger.debug(self, 'Reducing ODIIS space to %d', self.space)
        self._auto_space = False
        if self.incore is None:
            aux_bytes = aux_full_nbytes + 3 * f_tril_nbytes
            est_bytes = slot_bytes * self.space + aux_bytes
            self.incore = est_bytes + max(2 * 1024**3, 2 * est_bytes) < mem_avail
            if not self.incore:
                logger.debug(self, 'ODIIS intermediates are saved in host memory')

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
        self._beta = 1.0

    def begin_trajectory(self, e0=None):
        """Reset per-run ODA/BB2 state while keeping compatible Pulay vectors."""
        self._init_odiis_state()
        self._e0 = e0

    def _on_corth_change(self):
        super()._on_corth_change()
        self._init_odiis_state()

    def reset(self, mol=None):
        super().reset(mol=mol)
        self._init_odiis_state()

    def _store_aux(self, arr):
        return arr if self.incore else arr.get()

    def _resolve_energy(self, d, mf, h1e, vhf):
        # Track total energy e_tot consistently across drivers and direct
        # ODIIS.update calls so dE never mixes electronic and total energies.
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
        """Record unshifted ``(D, E_tot, F_raw)`` on pre-DIIS cycles."""
        if (oda_dm is None) != (oda_fock is None):
            raise ValueError('Supply both oda_dm and oda_fock for spin-resolved ODA')
        d_arr = _as_fock_array(oda_dm if oda_dm is not None else d)
        if d_arr.ndim < 2:
            raise ValueError('ODIIS requires an AO density matrix')
        f_arr = _as_fock_array(f_raw)
        oda_f_arr = _as_fock_array(oda_fock) if oda_fock is not None else None
        nao = f_arr.shape[-1]
        f_tril = pack_tril(f_arr.reshape(-1, nao, nao))
        aux_full_nbytes = (
            int(d_arr.nbytes) + int(f_arr.nbytes)
            + (int(oda_f_arr.nbytes) if oda_f_arr is not None else 0)
        )
        self._configure_storage(f_tril.nbytes, f_tril.nbytes, aux_full_nbytes)
        e_tot = self._resolve_energy(d_arr, mf, h1e, vhf)
        if e_tot is None and self._e0 is not None and self._prev_e is None:
            e_tot = self._e0
        self._damp_streak = 0
        self._bb_prev_fin = None
        self._bb_prev_res = None
        self._record_step(d_arr, e_tot, f_arr, oda_f_arr, f_arr, nao, f_tril)

    def _oda_lambda(self, d, f_oda_curr, f_oda_prev):
        """Compute the Cances-Le Bris optimal damping factor on an uphill secant."""
        if f_oda_prev is None:
            return 1.0
        if not (d.shape == self._prev_d.shape == f_oda_curr.shape == f_oda_prev.shape):
            raise ValueError('ODIIS requires matching density and Fock shapes for ODA')
        delta = (d - asarray(self._prev_d)).ravel()
        s0 = float(cp.vdot(delta, asarray(f_oda_prev).ravel()).real)
        s1 = float(cp.vdot(delta, f_oda_curr.ravel()).real)
        if s0 < -1e-12 and s1 > 1e-12:
            # Avoid a lower bound on lambda: clamping above twice the quadratic
            # secant minimizer turns a descent step uphill.
            return min(-s0 / (s1 - s0), 0.75)
        return 1.0

    def _bb_beta(self, f_in_flat, f_out_flat, f_in_host=None):
        """Compute the Barzilai-Borwein type-2 spectral step for Anderson mixing."""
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
        self._bb_prev_fin = f_in_host if f_in_host is not None else self._store_aux(f_in_flat)
        self._bb_prev_res = self._store_aux(res)
        return beta

    def _combine(self, c):
        f_out = super()._combine(c)
        if self._beta != 1.0 and len(c) > 1:
            f_out = f_out * self._beta
            for i, ci in enumerate((1.0 - self._beta) * c.real):
                f_out = f_out + ci * self._buffer['xin%d' % i]
        return f_out

    def _seed_single(self, f_in_flat, f_tril, errvec):
        self._clear_history()
        self._store('xin0', f_in_flat)
        lib.diis.DIIS.update(self, f_tril, xerr=errvec)

    def _record_step(self, d_oda, e_tot, f_raw, f_oda_curr, f_ret, nao, f_ret_tril=None):
        self._prev_d = self._store_aux(d_oda)
        self._prev_e = e_tot
        self._prev_f_raw = self._store_aux(f_raw)
        self._prev_oda_f = (
            self._store_aux(f_oda_curr) if (f_oda_curr is not None and f_oda_curr is not f_raw) else None
        )
        if f_ret_tril is None:
            f_ret_tril = pack_tril(f_ret.reshape(-1, nao, nao)).ravel()
        self._prev_f_out = self._store_aux(f_ret_tril.ravel())
        return f_ret

    def update(self, s, d, f, mf=None, h1e=None, vhf=None, *, f_prev=None,
               oda_dm=None, oda_fock=None):
        """Return the extrapolated or ODA-damped Fock matrix."""
        if s is None or getattr(s, 'ndim', None) != 2:
            raise NotImplementedError('ODIIS requires a 2D molecular overlap matrix')
        if (oda_dm is None) != (oda_fock is None):
            raise ValueError('Supply both oda_dm and oda_fock for spin-resolved ODA')
        is_roothaan_only = getattr(f, 'focka', None) is not None and oda_dm is None
        if cp.iscomplexobj(d) or cp.iscomplexobj(f):
            s = s.astype(cp.complex128, copy=False)
            d = d.astype(cp.complex128, copy=False)
            f = f.astype(cp.complex128, copy=False)

        errvec = self._sdf_err_vec(s, d, f)
        if self._corth_id is None:
            self._corth_id = id(self.Corth)
        elif id(self.Corth) != self._corth_id:
            self._on_corth_change()
            self._corth_id = id(self.Corth)
        nao, nmo = self.Corth.shape[-2:]
        f = _as_fock_array(f)
        d = _as_fock_array(d)
        errvec = pack_tril(errvec.reshape(-1, nmo, nmo))
        f_tril = pack_tril(f.reshape(-1, nao, nao))
        d_oda = d if oda_dm is None else _as_fock_array(oda_dm)
        f_oda_curr = f if oda_fock is None else _as_fock_array(oda_fock)
        aux_bytes = d_oda.nbytes + f.nbytes
        if oda_fock is not None:
            aux_bytes += f_oda_curr.nbytes
        self._configure_storage(f_tril.nbytes, errvec.nbytes, aux_bytes)

        f_flat = f_tril.ravel()
        err_max = float(cp.max(cp.abs(errvec)))
        e_tot = self._resolve_energy(d_oda, mf, h1e, vhf)

        has_damp = bool(self.damp) and abs(self.damp) >= 1e-6
        ref_e = self._prev_e if self._prev_e is not None else self._e0
        need_c1_damp = (self.get_num_vec() == 0 and
                        (ref_e is None or e_tot is None or e_tot > ref_e))
        # Apply ODA on at most two consecutive uphill steps before returning to Pulay.
        need_oda = (err_max > .05 and not is_roothaan_only and self._damp_streak < 2
                    and self._prev_d is not None and self._prev_e is not None
                    and e_tot is not None and e_tot > self._prev_e)
        need_bb2 = err_max > 5e-4

        prev = self._prev_f_out
        f_prev_raw = self._prev_f_raw
        if prev is None and f_prev is not None:
            f_prev_raw = _as_fock_array(f_prev)
            prev = pack_tril(f_prev_raw.reshape(-1, nao, nao)).ravel()
        f_in_flat = f_flat
        if prev is not None and (need_bb2 or has_damp or need_c1_damp):
            f_in_flat = asarray(prev)

        if need_bb2:
            prev_host = prev if isinstance(prev, np.ndarray) else None
            bb_beta = self._bb_beta(f_in_flat, f_flat, f_in_host=prev_host)
        else:
            bb_beta = 1.0
            self._bb_prev_fin = None
            self._bb_prev_res = None

        lam = 1.
        if need_oda:
            if oda_fock is None:
                f_prev_raw = asarray(f_prev_raw)
            f_oda_prev = self._prev_oda_f if oda_fock is not None else f_prev_raw
            lam = self._oda_lambda(d_oda, f_oda_curr, f_oda_prev)
        if lam == 1. and need_c1_damp and f_prev_raw is not None:
            lam = .5
        if lam < 1.:
            self._damp_streak += 1
            if self.get_num_vec() == 0:
                self._seed_single(f_in_flat, f_tril, errvec)
            f_damp = lam * f + (1 - lam) * asarray(f_prev_raw)
            return self._record_step(d_oda, e_tot, f, f_oda_curr, f_damp, nao)
        self._damp_streak = 0

        f_pulay_tril = f_tril
        if has_damp and prev is not None:
            f_pulay_tril = (1 - self.damp) * f_tril + self.damp * f_in_flat.reshape(f_tril.shape)

        slot = self._head % self.space
        if need_bb2:
            self._buffer['xin%d' % slot] = self._bb_prev_fin
        elif self._prev_f_out is not None:
            self._buffer['xin%d' % slot] = self._prev_f_out
        else:
            self._store('xin%d' % slot, f_flat)
        self._beta = bb_beta
        xnew = lib.diis.DIIS.update(self, f_pulay_tril, xerr=errvec)

        if self.rollback > 0 and len(self._bookkeep) == self.space:
            self._bookkeep = self._bookkeep[-self.rollback:]
        f_ret = unpack_tril(xnew).reshape(f.shape)
        return self._record_step(d_oda, e_tot, f, f_oda_curr, f_ret, nao, xnew)


def _selects_odiis(mf):
    """Return True if direct ``mf`` DIIS selection resolves to ``ODIIS``."""
    mf_diis_attr = getattr(mf, 'diis', True)
    if isinstance(mf_diis_attr, lib.diis.DIIS):
        return isinstance(mf_diis_attr, ODIIS)
    if mf_diis_attr:
        diis_cls = getattr(mf, 'DIIS', None)
        return isinstance(diis_cls, type) and issubclass(diis_cls, ODIIS)
    return False


def _validate_direct_odiis_entry(mf):
    """Validate supported SCF modes before ``mf.build()`` when ``mf`` selects ``ODIIS``."""
    if _selects_odiis(mf):
        _validate_mf(mf)


class ODIIS_SCF:
    """Solver wrapper running ``mf.kernel`` with ``ODIIS``.

    Mean-field tolerances, ``max_cycle``, ``diis_space``, ``diis_damp``,
    ``level_shift``, ``chkfile``, and ``callback`` are read from ``self.mf``.
    Call ``undo_odiis()`` to retrieve ``self.mf`` before invoking ``Gradients()``
    or ``Hessian()``.

    Attributes:
        mf : gpu4pyscf.scf.hf.SCF
            Underlying molecular SCF object.
    """

    _keys = {'mf'}

    def __init__(self, mf):
        _validate_mf(mf)
        self.mf = mf

    to_gpu = utils.to_gpu
    device = utils.device

    def to_cpu(self):
        raise NotImplementedError('ODIIS is not implemented in CPU mode')

    def build(self, mol=None):
        self.mf.build(mol)
        return self

    def reset(self, mol=None):
        self.mf.reset(mol)
        return self

    def undo_odiis(self):
        return self.mf

    def _error_undo_first(self, *args, **kwargs):
        raise ValueError('Please call undo_odiis() first to get the mean-field object back!')

    nuc_grad_method = _error_undo_first
    Gradients = _error_undo_first
    Hessian = _error_undo_first

    def kernel(self, dm0=None, **kwargs):
        """Run the molecular SCF driver with ODIIS and return the total energy in Hartree."""
        mf = self.mf
        saved = {k: mf.__dict__[k] for k in ('DIIS', 'diis') if k in mf.__dict__}
        mf.DIIS = ODIIS
        mf.diis = mf.diis if isinstance(mf.diis, ODIIS) else True
        try:
            return mf.kernel(dm0=dm0, **kwargs)
        finally:
            del mf.DIIS, mf.diis
            mf.__dict__.update(saved)


def odiis(mf):
    """Wrap a molecular GPU4PySCF SCF object so ``solver.kernel()`` runs ``ODIIS``.

    Reuses an existing external ``ODIIS`` instance on ``mf.diis`` when present,
    restoring ``mf.DIIS`` and ``mf.diis`` on exit. Call ``solver.undo_odiis()``
    before running post-SCF nuclear gradients or Hessians.
    """
    if isinstance(mf, ODIIS_SCF):
        return mf
    return ODIIS_SCF(mf)
