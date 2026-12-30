# Copyright 2026 The PySCF Developers. All Rights Reserved.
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

"""
Static q=0 restricted periodic CPHF/CPKS in an orbital-rotation basis.

The density response contains U and U.conj().T: the operator is real-linear,
not complex-linear. References: Shang et al., Comput. Phys. Commun. 215, 26 (2017).
"""

import cupy as cp
import numpy as np

from gpu4pyscf.lib import logger
from gpu4pyscf.lib.cupy_helper import krylov
from gpu4pyscf.pbc.dft import multigrid, multigrid_v2, multigrid_v3
from gpu4pyscf.pbc.scf import khf

__all__ = [
    'gen_vind',
    'kernel',
    'make_rdm1',
    'solve',
    'solve_nos1',
    'solve_withs1',
]


def _occupation_masks(mo_occ):
    occ = cp.asarray(mo_occ, dtype=cp.float64)
    if occ.ndim != 2 or not bool(cp.all(cp.isfinite(occ))):
        raise ValueError('mo_occ must be a finite (nkpts, nmo) array')
    occupied = cp.abs(occ - 2) < 1e-7
    virtual = cp.abs(occ) < 1e-7
    if not bool(cp.all(occupied | virtual)):
        raise ValueError('Only closed-shell occupations 0 and 2 are supported')
    counts = cp.count_nonzero(occupied, axis=1).get()
    if (len(counts) == 0 or counts[0] == 0 or counts[0] == occ.shape[1]
            or np.any(counts != counts[0])):
        raise ValueError('Require constant nonempty occupied and virtual spaces')
    return occupied, virtual


def _orbitals(mo_coeff, mo_occ):
    occupied, virtual = _occupation_masks(mo_occ)
    coeff = cp.asarray(mo_coeff, dtype=cp.complex128)
    if (coeff.ndim != 3 or coeff.shape[::2] != occupied.shape
            or not bool(cp.all(cp.isfinite(coeff)))):
        raise ValueError('mo_coeff must have shape (nkpts, nao, nmo)')
    orbo = cp.stack([c[:, mask] for c, mask in zip(coeff, occupied)])
    orbv = cp.stack([c[:, mask] for c, mask in zip(coeff, virtual)])
    # (nkpts, nao, nocc) and (nkpts, nao, nvir)
    return orbo, orbv


def _density(mo1, orbo, orbv):
    t = 2 * (orbv @ mo1 @ orbo.swapaxes(-1, -2).conj())
    # (..., nkpts, nao, nao)
    # D(1)[k] = 2{Cv U Co^H + h.c.}
    return t + t.swapaxes(-1, -2).conj()


def make_rdm1(mo1, mo_coeff, mo_occ):
    """
    Return the Hermitian spin-summed first-order AO density.

    mo1 has shape (nkpts, nvir, nocc) or (nset, nkpts, nvir, nocc).
    mo_coeff and mo_occ have shapes (nkpts, nao, nmo) and (nkpts, nmo).
    The complex128 CuPy result has shape (..., nkpts, nao, nao).
    Only the orbital-rotation term is included (S1=0).
    """
    orbo, orbv = _orbitals(mo_coeff, mo_occ)
    u = cp.asarray(mo1, dtype=cp.complex128)
    expected = (len(orbo), orbv.shape[-1], orbo.shape[-1])
    if u.ndim not in (3, 4) or u.shape[-3:] != expected:
        raise ValueError(f'mo1 must have trailing shape {expected}')
    return _density(u, orbo, orbv)


def gen_vind(mf, mo_coeff=None, mo_occ=None):
    """
    Generate the q=0 induced potential projected onto virtual/occupied MOs.

    Return a real-linear callable mapping complex128 arrays of shape
    (nset, nkpts, nvir, nocc) to the same shape. The AO response uses the
    spin-summed Hermitian density 2*(Cv U Co^H + h.c.), without k weights;
    the response backend includes the Brillouin-zone average internally.
    """
    if not isinstance(mf, khf.KRHF):
        raise NotImplementedError('Periodic response requires GPU KRHF/KRKS')
    if mf.cell.dimension != 3 or mf.cell.spin != 0:
        raise NotImplementedError('Periodic response requires a closed-shell 3D cell')
    ni = mf._numint
    if isinstance(ni, multigrid.MultiGridNumIntBase):
        if not isinstance(ni, (multigrid_v2.MultiGridNumInt,
                               multigrid_v3.MultiGridNumInt)):
            raise NotImplementedError('Response requires MultiGrid v2 or v3')
        if hasattr(mf, 'xc') and ni._xc_type(mf.xc) == 'HF':
            raise NotImplementedError(
                'KRKS with HF-only XC and MultiGrid omits the Hartree response')
        if (not hasattr(mf, 'xc') and mf.rsjk and not mf.j_engine
                and isinstance(ni, multigrid_v3.MultiGridNumInt)):
            raise NotImplementedError(
                'KRHF with RSJK and MultiGrid v3 J does not support batched response')
    if hasattr(mf, 'do_nlc') and mf.do_nlc():
        raise NotImplementedError('Periodic nonlocal correlation response is unavailable')
    if mo_coeff is None:
        mo_coeff = mf.mo_coeff
    if mo_occ is None:
        mo_occ = mf.mo_occ
    orbo, orbv = _orbitals(mo_coeff, mo_occ)
    vresp = mf.gen_response(mo_coeff, mo_occ, singlet=None, hermi=1,
                           with_nlc=True)
    expected = (len(orbo), orbv.shape[-1], orbo.shape[-1])

    def vind(mo1):
        u = cp.asarray(mo1, dtype=cp.complex128)
        if u.ndim != 4 or u.shape[1:] != expected:
            raise ValueError(f'mo1 must have shape (nset, {expected})')
        v1 = vresp(_density(u, orbo, orbv))
        return orbv.swapaxes(-1, -2).conj() @ v1 @ orbo

    return vind


def solve(fvind, mo_energy, mo_occ, h1, s1=None, max_cycle=50, tol=1e-9,
          hermi=False, verbose=logger.WARN, level_shift=0, mo10=None):
    """Solve static q=0 CPHF/CPKS; see solve_nos1 for array conventions."""
    if s1 is None:
        return solve_nos1(fvind, mo_energy, mo_occ, h1, max_cycle, tol,
                         hermi, verbose, level_shift, mo10)
    return solve_withs1(fvind, mo_energy, mo_occ, h1, s1, max_cycle, tol,
                        hermi, verbose, level_shift, mo10)


kernel = solve


def solve_withs1(fvind, mo_energy, mo_occ, h1, s1, max_cycle=50, tol=1e-9,
                 hermi=False, verbose=logger.WARN, level_shift=0, mo10=None):
    """Reserve the perturbation-dependent-basis interface; not implemented."""
    raise NotImplementedError('Periodic CPHF with S1 != 0 is not implemented')


def solve_nos1(fvind, mo_energy, mo_occ, h1, max_cycle=50, tol=1e-9,
               hermi=False, verbose=logger.WARN, level_shift=0, mo10=None):
    """
    Solve (epsilon_v-epsilon_o)*U + fvind(U) = -h1 with S1=0.

    Energies (Hartree) and 0/2 occupations have shape (nkpts, nmo).
    h1 is the explicit VO perturbation, shape (nkpts, nvir, nocc) or
    (nset, nkpts, nvir, nocc). fvind accepts and returns the latter shape.
    Return (U, None), with complex128 CuPy U retaining h1's shape.
    level_shift >= 0 shifts the diagonal preconditioner without changing the
    converged equation. mo10 is an optional initial U of the same shape.
    hermi must be False: the left-preconditioned operator need not be symmetric.
    tol is passed directly to the Krylov solver as in molecular scf.cphf.
    Inputs are never modified.
    """
    if hermi:
        raise NotImplementedError('Use hermi=False for left-preconditioned CPHF')
    if not np.isfinite(tol) or tol <= 0 or max_cycle < 1:
        raise ValueError('tol and max_cycle must be positive')
    if not np.isfinite(level_shift) or level_shift < 0:
        raise ValueError('level_shift must be finite and nonnegative')
    log = logger.new_logger(verbose=verbose)
    t0 = log.init_timer()

    occupied, virtual = _occupation_masks(mo_occ)
    energies = cp.asarray(mo_energy, dtype=cp.float64)
    if energies.shape != occupied.shape or not bool(cp.all(cp.isfinite(energies))):
        raise ValueError('mo_energy must be finite and match mo_occ')
    eo = cp.stack([e[m] for e, m in zip(energies, occupied)])
    ev = cp.stack([e[m] for e, m in zip(energies, virtual)])
    gap = ev[:, :, None] - eo[:, None, :]
    if float(gap.min()) <= 0:
        raise ValueError('CPHF requires positive occupied-virtual gaps')
    e_ai = 1 / (gap + level_shift)

    b = cp.asarray(h1, dtype=cp.complex128)
    shape = b.shape
    if b.ndim not in (3, 4) or b.shape[-3:] != gap.shape or b.size == 0:
        raise ValueError(f'h1 must have trailing shape {gap.shape}')
    if not bool(cp.all(cp.isfinite(b))):
        raise ValueError('h1 must be finite')
    mo1base = b.reshape(-1, *gap.shape) * -e_ai  # (nset, nkpts, nvir, nocc)

    def pack(u):
        # Casting before view is essential when a Gamma backend returns real data.
        return cp.asarray(u, dtype=cp.complex128, order='C').reshape(
            len(u), -1).view(cp.float64)

    def vind_vo(x):
        u = cp.ascontiguousarray(x).view(cp.complex128).reshape(-1, *gap.shape)
        v = cp.asarray(fvind(u), dtype=cp.complex128, order='C')
        if v.shape != u.shape:
            raise ValueError('fvind must preserve the batched VO shape')
        if not bool(cp.all(cp.isfinite(v))):
            raise RuntimeError('Non-finite induced potential in CPHF')
        if level_shift != 0:
            v = v - u * level_shift
        v = v * e_ai
        return pack(v)  # (nset, 2 * nkpts * nvir * nocc)

    x0 = None
    if mo10 is not None:
        guess = cp.asarray(mo10, dtype=cp.complex128)
        if guess.shape != shape or not bool(cp.all(cp.isfinite(guess))):
            raise ValueError('mo10 must be finite and have the h1 shape')
        x0 = pack(guess.reshape(-1, *gap.shape))

    lindep = max(tol**2, np.finfo(np.float64).eps)
    # Pack complex amplitudes as real vectors for the real-linear response.
    mo1 = krylov(vind_vo, pack(mo1base), x0=x0, tol=tol,
                max_cycle=max_cycle, lindep=lindep,
                hermi=hermi, verbose=log)
    log.timer('krylov solver in CPHF', *t0)
    return cp.ascontiguousarray(mo1).view(cp.complex128).reshape(shape), None
