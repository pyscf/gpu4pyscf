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
Clamped-ion static electronic dielectric tensor of a 3D insulator.
Reference:
Souza, Iniguez and Vanderbilt, Phys. Rev. Lett. 89, 117602 (2002).
"""

from dataclasses import dataclass

import cupy as cp
import numpy as np

from gpu4pyscf.pbc.properties.berry.overlap import KPointMesh, build_ao_links
from gpu4pyscf.pbc.scf import cphf, khf

__all__ = ['DielectricResult', 'eval_covariant_position', 'eval_dielectric']


@dataclass
class DielectricResult:
    """
    Clamped-ion response in Cartesian coordinates and atomic units.

    epsilon_inf and chi_e: NumPy (3,3), dimensionless, epsilon_inf=I+chi_e.
    chi_e includes 4*pi; dP/dE=chi_e/(4*pi).
    energy_second: NumPy (3,3), electric-enthalpy field curvature, in Bohr^3.
    mo1 and r_cov: complex128 CuPy (3,nkpts,nvir,nocc). mo1 is dU/dE;
    r_cov is the covariant position matrix in Bohr. Its first axis, and
    the first axis of mo1, specify the applied Cartesian field direction.
    residual_norm: NumPy (3,), ||Delta*U+K[U]+r_cov||/max(1,||r_cov||).
    kmesh: NumPy integer (3,), the sampling dimensions.
    Tensors are returned without symmetrization.
    """

    epsilon_inf: np.ndarray
    chi_e: np.ndarray
    energy_second: np.ndarray
    mo1: cp.ndarray
    r_cov: cp.ndarray
    residual_norm: np.ndarray
    kmesh: np.ndarray


def _prepare(mf, kmesh):
    if not isinstance(mf, khf.KRHF):
        raise NotImplementedError('Dielectric response requires GPU KRHF/KRKS')
    if mf.cell.dimension != 3 or mf.cell.spin != 0:
        raise NotImplementedError('Dielectric response requires a closed-shell 3D cell')
    if not mf.converged:
        raise ValueError('Converge the zero-field SCF before computing response')
    if getattr(mf, 'sigma', 0):
        raise NotImplementedError('Smearing is not supported')
    if kmesh is not None:
        mesh = np.asarray(kmesh)
        if (mesh.shape != (3,) or not np.all(np.isfinite(mesh))
                or not np.all(mesh > 0) or not np.all(mesh == np.rint(mesh))):
            raise ValueError('kmesh must contain three positive integers')
        kmesh = mesh.astype(int)
    topology = KPointMesh.from_ksampling(mf.cell, mf.kpts, kmesh)
    orbo, orbv = cphf._orbitals(mf.mo_coeff, mf.mo_occ)
    occupied, virtual = cphf._occupation_masks(mf.mo_occ)
    energy = cp.asarray(mf.mo_energy)
    if energy.shape != occupied.shape or not bool(cp.all(cp.isfinite(energy))):
        raise ValueError('mo_energy must be finite and match mo_occ')
    if float(energy[virtual].min() - energy[occupied].max()) <= 0:
        raise ValueError('Dielectric response requires an insulating global band gap')
    if orbo.shape[:2] != (len(topology), mf.cell.nao):
        raise ValueError('Orbitals do not match the cell and k-point mesh')
    coeff = cp.asarray(mf.mo_coeff)
    overlap = mf.get_ovlp()
    metric = coeff.swapaxes(-1, -2).conj() @ overlap @ coeff
    if float(cp.max(cp.abs(metric - cp.eye(coeff.shape[-1])))) > 1e-7:
        raise ValueError('Require a complete S-orthonormal MO basis')
    return topology, orbo, orbv


def _covariant_position(cell, topology, orbo, orbv, links, singular_tol):
    if not np.isfinite(singular_tol) or singular_tol <= 0:
        raise ValueError('singular_tol must be finite and positive')
    forward = np.asarray([topology.neighbors(d)[0] for d in range(3)])
    backward = np.argsort(forward, axis=1)
    forward = cp.asarray(forward)
    backward = cp.asarray(backward)
    directions = cp.arange(3)[:, None]
    links_minus = links[directions, backward].swapaxes(-1, -2).conj()
    mplus = orbo.swapaxes(-1, -2).conj()[None] @ links @ orbo[forward]
    smin = cp.linalg.svd(mplus, compute_uv=False)[..., -1]
    if not bool(cp.all(cp.isfinite(smin))) or float(smin.min()) <= singular_tol:
        raise np.linalg.LinAlgError(
            'Singular neighboring occupied overlap; refine the k-point mesh')
    # M(k, k-d) = M(k-d, k)^dagger.
    mminus = mplus[directions, backward].swapaxes(-1, -2).conj()

    def dual(m, c):
        # Right solve, with transpose rather than adjoint.
        return cp.linalg.solve(m.swapaxes(-1, -2),
                               c.swapaxes(-1, -2)).swapaxes(-1, -2)

    diff = links @ dual(mplus, orbo[forward])
    diff -= links_minus @ dual(mminus, orbo[backward])
    diff = orbv.swapaxes(-1, -2).conj()[None] @ diff
    weights = cp.asarray(cell.lattice_vectors() * topology.kmesh[:, None])
    return 1j/(4*np.pi) * cp.einsum('db,dkai->bkai', weights, diff)


def eval_covariant_position(mf, kmesh=None, singular_tol=1e-10):
    """
    Return Berry-covariant position VO matrices in Bohr.

    mf must be a converged closed-shell GPU KRHF/KRKS on a full uniform
    3D mesh with a positive gap. kmesh optionally supplies three sampling
    dimensions (required if the sampling has no identifiable mesh metadata).
    singular_tol bounds the smallest occupied-link singular
    value. Return complex128 CuPy (3,nkpts,nvir,nocc), in Cartesian axes.
    Reciprocal closing links are retained even for one-point directions.
    """
    topology, orbo, orbv = _prepare(mf, kmesh)
    links = build_ao_links(mf.cell, mf.kpts, topology=topology)
    return _covariant_position(mf.cell, topology, orbo, orbv, links, singular_tol)


def eval_dielectric(mf, kmesh=None, max_cycle=50, tol=1e-9, level_shift=0,
                    singular_tol=1e-10, return_details=False):
    """
    Return the clamped-ion relative dielectric tensor epsilon_inf.

    mf is a converged closed-shell GPU KRHF/KRKS in 3D on a full uniform
    mesh (occupations 0/2, positive gap, no smearing). kmesh optionally
    supplies its three dimensions; pass it explicitly for coordinate arrays
    without identifiable mesh metadata. singular_tol guards occupied Berry links.
    max_cycle, tol and level_shift are passed to cphf.solve_nos1.

    Return a real NumPy (3,3) tensor with axes [polarization, field].
    With return_details=True return DielectricResult, retaining the three
    field responses for mixed derivatives. residual_norm reports the
    unpreconditioned relative residual; tol controls the Krylov solve of the
    preconditioned equation, not a bound on residual_norm. All internal
    equations use atomic units and cell volume in Bohr^3. chi_e=epsilon_inf-I
    includes 4*pi. No ionic, finite-frequency or nonzero-q response is included.

    The zero-field Fock VO residual must be below max(1e-8, tol); tighten
    SCF conv_tol_grad if this check fails. No SCF is run or orbitals changed.
    """
    topology, orbo, orbv = _prepare(mf, kmesh)
    vind = cphf.gen_vind(mf)
    dm0 = mf.make_rdm1()
    fock = mf.get_hcore() + mf.get_veff(mf.cell, dm0)
    fvo = orbv.swapaxes(-1, -2).conj() @ fock @ orbo
    stationarity = float(cp.linalg.norm(fvo))
    if stationarity > max(1e-8, tol):
        raise ValueError(
            f'Zero-field SCF orbital residual {stationarity:.3g} is too large; '
            'tighten conv_tol_grad')
    links = build_ao_links(mf.cell, mf.kpts, topology=topology)
    # r_cov (3, nkpts, nvir, nocc)
    r_cov = _covariant_position(mf.cell, topology, orbo, orbv, links, singular_tol)
    # mo1 (3, nkpts, nvir, nocc)
    mo1 = cphf.solve(vind, mf.mo_energy, mf.mo_occ, r_cov,
                    max_cycle=max_cycle, tol=tol, level_shift=level_shift)[0]
    occupied, virtual = cphf._occupation_masks(mf.mo_occ)
    energies = cp.asarray(mf.mo_energy)
    eo = cp.stack([e[m] for e, m in zip(energies, occupied)])
    ev = cp.stack([e[m] for e, m in zip(energies, virtual)])
    residual = (ev[:, :, None] - eo[:, None, :])*mo1 + vind(mo1) + r_cov
    norms = cp.linalg.norm(residual.reshape(3, -1), axis=1)
    norms /= cp.maximum(1., cp.linalg.norm(r_cov.reshape(3, -1), axis=1))
    energy_second = (4/len(topology) *
                     cp.einsum('xkai,ykai->xy', r_cov.conj(), mo1).real).get()
    chi_e = -4*np.pi/mf.cell.vol * energy_second
    epsilon_inf = np.eye(3) + chi_e
    if return_details:
        return DielectricResult(epsilon_inf, chi_e, energy_second, mo1,
                                r_cov, norms.get(), topology.kmesh.copy())
    return epsilon_inf
