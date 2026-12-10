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

'''Topology, branch continuity and geometry-cache lifetime for external fields.

For closed-shell KRKS, H = E_KS - Omega E.P and
P_el = 2/(2*pi*Omega) * sum_alpha mean(phi_alpha)*a_alpha,
where phi_alpha is the forward-link determinant phase in this module's AO
convention. The factor 2 is the fixed occupied-band multiplicity, not a spin
index. KUKS evaluates separate channels with occupation_weight=1.

References: King-Smith and Vanderbilt, Phys. Rev. B 47, 1651 (1993),
doi:10.1103/PhysRevB.47.1651; Souza, Iniguez and Vanderbilt,
Phys. Rev. Lett. 89, 117602 (2002), doi:10.1103/PhysRevLett.89.117602.
'''
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import cupy as cp
from gpu4pyscf.pbc.df import ft_ao

from ..berry.kpt_string import KPointMesh
from ..berry.overlap import _commensurate_bvkmesh
from ..berry.berry_phase import berry_phase
from ..berry.polarization import continuous_phases
from .operator import (LinkGradient,
                       evaluate as evaluate_gradient,
                       hamiltonian as field_hamiltonian,
                       enthalpy as field_enthalpy)


@dataclass
class FieldResult:
    '''Berry phases, polarization and field operators of one occupied space.

    Attributes:
        phases: Continuous determinant phase of each k string; a direction
            that was not evaluated is ``None``.
        electronic: Electronic polarization, ``None`` while incomplete.
        ionic: Ionic polarization sum_A Z_A R_A / Omega.
        polarization: Total polarization, ``None`` while incomplete.
        enthalpy: Field coupling -Omega E.P, excluding E_KS.
        hamiltonian: Hermitian H_E, or ``None`` when not requested.
        polarization_complete: Whether all three directions were evaluated.
        data: ``LinkGradient`` with the occupied links, inverses, duals and
            the field gradient G_E.
    '''
    phases: tuple
    electronic: np.ndarray
    ionic: np.ndarray
    polarization: np.ndarray
    enthalpy: float
    hamiltonian: object
    polarization_complete: bool
    data: LinkGradient


class FieldState:
    '''Geometry-only AO links are cached; orbital-dependent links are rebuilt.

    Supply ao_links explicitly for model tests. GPU Fourier overlaps use
    the same convention as existing Berry postprocessing.
    '''
    def __init__(self, cell, kpts, electric_field, kmesh=None, ao_links=None,
                 singular_tol=1e-10, occupation_weight=2):
        self.occupation_weight = occupation_weight
        self.cell = cell
        self.topology = KPointMesh(cell, cp.asnumpy(kpts), kmesh)
        self.electric_field = np.array(electric_field, dtype=float)
        if cell.dimension != 3 or cell.charge != 0:
            raise NotImplementedError('Only neutral three-dimensional cells are supported')
        self.lattice = np.asarray(cell.lattice_vectors())
        self.singular_tol = singular_tol
        # neighbors[d][k] is the k point following k along string direction d,
        # and previous[d][k] the k point preceding it.
        self.neighbors = tuple(self.topology.neighbors(d)[0] for d in range(3))
        self.previous = tuple(np.argsort(n) for n in self.neighbors)
        # gamma_alpha = -i*N_alpha*(E.a_alpha)/(4*pi), in Hartree units.
        # It weights the forward/backward dual difference in G_E; the
        # closed-shell factor is already in the physical 4/Nk gradient.
        projection = self.lattice @ self.electric_field
        self.gamma = -1j * self.topology.kmesh * projection / (4*np.pi)
        # Only directions with a nonzero lattice projection couple to the field.
        self.active = np.flatnonzero(abs(projection) > 1e-15)
        self.ao_links = cp.asarray(ao_links) if ao_links is not None else self._build_links()
        self._ao_derivative_opt = None
        self.branch = self.result = self.branch_nocc = None

    def _bvkmesh(self):
        # Shifted k points may need a larger BvK supercell than the k strings.
        top = self.topology
        return _commensurate_bvkmesh(self.cell, top.kpts, top.kmesh)

    def _build_links(self):
        '''Build the geometry AO links T between the periodic AO factors at k and k+b.

        The Fourier kernel is evaluated at -b_alpha with k_j = k; its adjoint
        gives the forward link, the same convention as berry.overlap.build_mmn().
        '''
        top = self.topology
        steps = np.array([top.reciprocal_step(d) for d in range(3)])
        opt = ft_ao.FTOpt(self.cell, self._bvkmesh())
        opt.permutation_symmetry = False
        raw = opt.gen_ft_kernel(kpts=top.kpts)(-steps, q=np.zeros(3))
        return raw.conj().swapaxes(-1, -2).swapaxes(0, 1)

    def ionic_polarization(self):
        '''Ionic polarization sum_A Z_A R_A / Omega from effective charges.'''
        return self.cell.atom_charges() @ self.cell.atom_coords() / self.cell.vol

    def _continuous_phases(self, data, directions, reference):
        '''Unwrap the determinant phases of ``directions`` onto a continuous branch.

        Inactive directions keep their reference phase for final branch
        matching but are not recomputed in partial results.
        '''
        phases = [None]*3 if reference is None else list(reference)
        for d in directions:
            principal = cp.asnumpy(berry_phase(data.links[d], self.topology.strings(d)))
            phases[d] = continuous_phases(principal, self.topology.kmesh, d,
                                          None if reference is None else reference[d])
        return phases

    def evaluate(self, coeff, overlap, reference=None,
                 with_hamiltonian=True, full_polarization=True):
        '''Evaluate all directions, or only active directions during iteration.

        Inactive phases retain their reference for final branch matching but
        are not recomputed in partial results. electronic/polarization are
        None until all directions have been evaluated; the active-direction
        electric enthalpy and orbital gradient remain complete.
        '''
        if self.ao_links is None:
            self.ao_links = self._build_links()

        c = cp.asarray(coeff)
        s = cp.asarray(overlap)
        nk, nao, nocc = c.shape
        if nk != len(self.topology.kpts) or s.shape != (nk, nao, nao):
            raise ValueError('Invalid occupied coefficients or overlap shape')
        if nocc == 0:
            # Empty spin channel: no electronic polarization and no links.
            phases = tuple(np.zeros(len(self.topology.strings(d))) for d in range(3))
            ionic = self.ionic_polarization()
            links = tuple(cp.empty((nk, 0, 0), dtype=cp.complex128) for _ in range(3))
            return FieldResult(phases=phases, electronic=np.zeros(3), ionic=ionic,
                polarization=ionic.copy(),
                enthalpy=field_enthalpy(self.cell, self.electric_field, ionic),
                hamiltonian=cp.zeros_like(s) if with_hamiltonian else None,
                polarization_complete=True,
                data=LinkGradient(links, links, (c.copy(),)*3, (c.copy(),)*3, c.copy()))
        directions = range(3) if full_polarization else self.active
        data = evaluate_gradient(self, c, directions=directions)
        phases = self._continuous_phases(data, directions, reference)
        complete = all(m is not None for m in data.links)
        factor = self.occupation_weight/(2*np.pi*self.cell.vol)
        electronic = (factor * np.array([p.mean() for p in phases]) @ self.lattice
                      if complete else None)
        ionic = self.ionic_polarization()
        polarization = electronic + ionic if complete else None
        # Only active lattice projections enter H; missing transverse phases
        # must never be treated as measured polarization or enter the energy.
        coupled_electronic = factor * sum(
            (phases[d].mean()*self.lattice[d] for d in self.active),
            np.zeros(3))
        energy = field_enthalpy(self.cell, self.electric_field, ionic+coupled_electronic)
        h = field_hamiltonian(c, s, data.gradient) if with_hamiltonian else None
        return FieldResult(phases=tuple(phases), electronic=electronic, ionic=ionic,
                           polarization=polarization, enthalpy=energy, hamiltonian=h,
                           polarization_complete=complete, data=data)

    def accept(self, result):
        '''Commit only accepted orbitals; trial evaluation never moves branch.'''
        self.branch = tuple(None if p is None else p.copy() for p in result.phases)
        self.result = result

    def reset(self):
        '''Release geometry links and branch when geometry or k mesh changes.'''
        self.ao_links = None
        self._ao_derivative_opt = None
        self.branch = self.result = self.branch_nocc = None

    def get_ao_derivative_opt(self):
        '''Cache the fused analytic center-derivative integrator for this geometry.'''
        if self._ao_derivative_opt is None:
            from gpu4pyscf.pbc.df.ft_ao_fused import FusedFTDerivativeOpt
            self._ao_derivative_opt = FusedFTDerivativeOpt(self.cell, self._bvkmesh())
        return self._ao_derivative_opt

    def save_branch(self, path, nocc):
        '''Save the accepted complete Berry branch and the occupied band count.'''
        if self.branch is None or self.result is None or not self.result.polarization_complete:
            raise RuntimeError('Complete the polarization before saving a branch')
        data = self.identity()
        data.update(occupation_weights=[self.occupation_weight], nocc=nocc, phases=[p.tolist() for p in self.branch])
        Path(path).write_text(json.dumps(data, indent=2) + '\n')

    def identity(self):
        '''Lattice, k points, atoms and charges that a restart must reproduce.'''
        return _branch_identity(self.cell, self.topology.kpts)

    def load_branch(self, path):
        '''Load a saved branch, rejecting files from another geometry or k mesh.'''
        phases, counts = _read_branch(path, self.topology, (self.occupation_weight,))
        self.branch, self.branch_nocc = phases[0], counts[0]
        return self


def polarization(mf):
    '''Return complete Cartesian polarization after convergence.

    Iteration callbacks expose polarization=None and
    polarization_complete=False until the final completion step.
    '''
    if mf._branch is None:
        raise RuntimeError('Run kernel before requesting polarization')
    if not mf._result.polarization_complete:
        raise RuntimeError('Full polarization is available after convergence')
    return mf._result.polarization.copy()


def save_branch(mf, path):
    '''Save the accepted complete Berry branch.'''
    mf._field_state.save_branch(path, mf.nocc)


def load_branch(mf, path):
    '''Validate and queue a saved branch for the next kernel call.'''
    topology = KPointMesh(mf.cell, cp.asnumpy(mf.kpts))
    _read_branch(path, topology, getattr(mf, 'occupation_weights', (2,)))
    # Build no AO links here. Recheck the restart against the geometry that
    # actually enters kernel(), since callers can change the cell or k points.
    mf._restart_path = path
    return mf


def _branch_identity(cell, kpts):
    return dict(lattice=cell.lattice_vectors().tolist(), kpts=kpts.tolist(),
                atoms=cell.atom_coords().tolist(), charges=cell.atom_charges().tolist())


def _read_branch(path, topology, weights):
    '''Validate a branch file and return its phases and band counts per channel.

    ``weights`` lists the expected occupation weights: ``(2,)`` for the KRKS
    single-channel format and ``(1, 1)`` for the KUKS two-channel format.
    '''
    data = json.loads(Path(path).read_text())
    for key, actual in _branch_identity(topology.cell, topology.kpts).items():
        stored, actual = np.asarray(data[key]), np.asarray(actual)
        if stored.shape != actual.shape or not np.allclose(stored, actual, rtol=0, atol=1e-10):
            raise ValueError(f'Branch state {key} does not match this calculation')
    spin_resolved = len(weights) == 2
    if (data.get('occupation_weights', [2]) != list(weights)
            or (spin_resolved and data.get('version') != 2)):
        raise ValueError('Branch occupation channels do not match')
    # KRKS retains its original unwrapped single-channel JSON format.
    phases, counts = data['phases'], data['nocc']
    if not spin_resolved:
        phases, counts = (phases,), (counts,)
    if len(phases) != len(weights):
        raise ValueError('Invalid number of saved Berry branches')
    if len(counts) != len(weights) or any(type(n) is not int or n < 0 for n in counts):
        raise ValueError('Invalid branch occupied band counts')
    return tuple(_validate_phases(p, topology) for p in phases), tuple(counts)


def _validate_phases(phases, topology):
    '''Validate a complete restart before changing accepted branch state.'''
    if len(phases) != 3:
        raise ValueError('Branch requires three lattice directions')
    result = tuple(np.asarray(p, dtype=float) for p in phases)
    for d, phase in enumerate(result):
        if phase.shape != (len(topology.strings(d)),) or not np.all(np.isfinite(phase)):
            raise ValueError('Invalid branch phase shape or values')
    return result
