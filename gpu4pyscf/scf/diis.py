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


# error vector = SDF-FDS
# error vector = F_ai ~ (S-SDS)*S^{-1}FDS = FDS - SDFDS ~ FDS-SDF in converge
class CDIIS(lib.diis.DIIS):
    incore = None
    # Solve the real constrained Pulay problem even for complex orbitals.
    real_coeff = True

    def __init__(self, mf=None, filename=None):
        lib.diis.DIIS.__init__(self, mf, filename)
        self.rollback = False
        self.Corth = None
        self._corth_ref = None
        self._corth_obj = None
        self._driver_corth_obj = None
        self.space = 8
        self.damp = 0

    def _check_corth_gauge(self):
        """Discard errors expressed in a different orthogonal basis."""
        c = self.Corth
        if c is self._corth_obj:
            return
        prev = self._corth_ref
        if self._corth_obj is not None:
            # The driver basis is immutable. Once rebound, snapshot the new
            # array even if its current values are identical to the old one.
            prev = self._corth_obj
            self._corth_obj = None
        if not self.incore or isinstance(c, np.ndarray):
            c = cp.asnumpy(c)
            if isinstance(prev, cp.ndarray):
                prev = cp.asnumpy(prev)
        if prev is not None:
            xp = np if isinstance(c, np.ndarray) else cp
            if not xp.array_equal(prev, c):
                self._clear_history()
            elif self._corth_ref is not None:
                return
        self._corth_ref = c if c is not self.Corth else c.copy()

    def reset(self, mol=None):
        super().reset(mol)
        self._corth_ref = self._corth_obj = self._driver_corth_obj = None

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
        assert self.Corth.ndim in (2, 3)
        nao, nmo = self.Corth.shape[-2:]
        errvec = pack_tril(errvec.reshape(-1,nmo,nmo))
        f_prev = kwargs.get('f_prev', None)
        if not self.damp or abs(self.damp) < 1e-6 or f_prev is None:
            f_in = f
        else:
            f_in = f * (1 - self.damp) + _as_fock_array(f_prev) * self.damp
        f_tril = pack_tril(f_in.reshape(-1,nao,nao))
        xnew = super().update(f_tril, xerr=errvec)
        if self.rollback > 0 and len(self._bookkeep) == self.space:
            self._bookkeep = self._bookkeep[-self.rollback:]
        return unpack_tril(xnew).reshape(f.shape)

    def _combine(self, c):
        # A complex linear combination of Hermitian Fock matrices need not
        # be Hermitian, even when only the lower triangle is stored.
        if np.any(c.imag):
            raise NotImplementedError('SCF DIIS requires real extrapolation coefficients')
        return super()._combine(c.real)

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

    Use ``mf.DIIS = ODIIS`` for first-order molecular SCF with integer
    Aufbau occupations. The default window is 15, reduced to as few as 8
    slots to target 5% of free GPU memory. An explicit ``mf.diis_space``
    overrides this policy. Set the window before building history.

    Uphill steps can use optimal damping without discarding Pulay history.
    Other steps use Pulay extrapolation with a spectral mixing factor.
    The thresholds and step limits are specific to this combination.

    ODA: E. Cancès and C. Le Bris, Int. J. Quantum Chem. 79, 82 (2000).
    Spectral step: J. Barzilai and J. M. Borwein, IMA J. Numer. Anal.
    8, 141 (1988), Eq. (5), with the negative fixed-point residual.
    '''

    default_space = 15
    min_auto_space = 8
    max_vram_fraction = 0.05
    # Low-memory SCF packs h1e/vhf as 1D arrays and omits energy hooks.
    supports_lowmem = False

    @staticmethod
    def to_cpu():
        raise NotImplementedError('ODIIS is not implemented in CPU mode')

    def __init__(self, mf=None, filename=None):
        super().__init__(mf, filename)
        self.space = self.default_space
        self._auto_space = True
        self._init_odiis_state()

    def _configure_storage(self, f_tril_nbytes, e_tril_nbytes, aux_full_nbytes):
        """Choose a fixed window and storage location before the first insertion."""
        if self.incore is not None and not self._auto_space:
            return
        mem_avail = get_avail_mem()
        # Each slot holds two packed AO Focks and one packed MO error.
        slot_bytes = 2 * f_tril_nbytes + e_tril_nbytes
        if self._auto_space and self.space == self.default_space:
            slots = int(self.max_vram_fraction * mem_avail) // slot_bytes
            self.space = max(self.min_auto_space, min(slots, self.default_space))
            if self.space < self.default_space:
                logger.debug(self, 'Reducing ODIIS space to %d', self.space)
        self._auto_space = False
        if self.incore is None:
            # Include ODA densities and raw Focks, the packed last output,
            # BB2 pair and basis snapshot. Leave room for DF and VXC work arrays.
            corth_bytes = 0 if self.Corth is self._corth_obj else self.Corth.nbytes
            aux_bytes = aux_full_nbytes + 3 * f_tril_nbytes + corth_bytes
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
        '''Reset transient per-run ODA/BB2 secant and damping state at the start
        of a new SCF kernel while preserving compatible Pulay subspace vectors.'''
        self._init_odiis_state()
        self._e0 = e0

    def reset(self, mol=None):
        CDIIS.reset(self, mol=mol)
        self.Corth = None
        self._init_odiis_state()

    def _store_aux(self, arr):
        return arr if self.incore else arr.get()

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
        if f_oda_prev is None:
            return 1.0
        if not (d.shape == self._prev_d.shape == f_oda_curr.shape == f_oda_prev.shape):
            raise ValueError('ODIIS requires matching density and Fock shapes for ODA')
        delta = (d - asarray(self._prev_d)).ravel()
        s0 = float(cp.vdot(delta, asarray(f_oda_prev).ravel()).real)
        s1 = float(cp.vdot(delta, f_oda_curr.ravel()).real)
        if s0 < -1e-12 and s1 > 1e-12:
            # A lower bound above twice the secant minimum can make the
            # step uphill. Only cap the step from above.
            return min(-s0 / (s1 - s0), 0.75)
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
        self._bb_prev_fin = f_in_host if f_in_host is not None else self._store_aux(f_in_flat)
        self._bb_prev_res = self._store_aux(res)
        return beta

    def _combine(self, c):
        f_out = super()._combine(c)
        if self._beta != 1.0 and len(c) > 1:
            f_out *= self._beta
            for i, ci in enumerate((1 - self._beta) * c.real):
                f_out += ci * self._buffer['xin%d' % i]
        return f_out

    def _seed_single(self, f_in_flat, f_tril, errvec):
        self._clear_history()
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

    def update(self, s, d, f, mf=None, h1e=None, vhf=None, *, f_prev=None,
               oda_dm=None, oda_fock=None):
        """Return the mixed Fock. ROHF supplies separate spin blocks for ODA."""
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
        self._check_corth_gauge()

        f_flat = f_tril.ravel()
        err_max = float(cp.max(cp.abs(errvec)))
        e_tot = self._resolve_energy(d_oda, mf, h1e, vhf)

        has_damp = bool(self.damp) and abs(self.damp) >= 1e-6
        ref_e = self._prev_e if self._prev_e is not None else self._e0
        need_c1_damp = (self.get_num_vec() == 0 and
                        (ref_e is None or e_tot is None or e_tot > ref_e))
        # Use ODA on at most two consecutive uphill steps. Restore full
        # Pulay mixing near convergence (commutator elements in Hartree).
        need_oda = (err_max > .05 and not is_roothaan_only and self._damp_streak < 2
                    and self._prev_d is not None and self._prev_e is not None
                    and e_tot is not None and e_tot > self._prev_e)
        need_bb2 = err_max > 5e-4

        # Keep the full raw Fock on its resident side until an uphill
        # step actually needs it. BB2 and explicit damping only need the
        # packed, unshifted output of the previous iteration.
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
            # Reset BB2 secant pair while disabled so a later residual rebound
            # above 5e-4 starts cleanly with bb_beta=1.0 on the first rebound
            # step rather than mixing stale non-consecutive secant history.
            self._bb_prev_fin = None
            self._bb_prev_res = None

        # Prefer the ODA secant. On the first uphill step without a usable
        # secant, take a half step. Keep any existing Pulay subspace.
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

        # Apply explicit damping to the Pulay output, not to the raw
        # Fock used for the ODA derivatives and BB2 residual.
        f_pulay_tril = f_tril
        if has_damp and prev is not None:
            f_pulay_tril = (1 - self.damp) * f_tril + self.damp * f_in_flat.reshape(f_tril.shape)

        # Use the same fixed ring slot as push_err_vec. Reuse the resident
        # packed input, including when BB2 is off and history is on the host.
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


SCFDIIS = SCF_DIIS = DIIS = CDIIS
