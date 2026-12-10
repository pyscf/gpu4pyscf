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

'''Collinear, integer-occupied KUKS electric enthalpy and coupled response.

Each spin contributes P_el with occupation weight 1 and g_vo with 2/Nk.
Hartree and XC response couple both spins; Berry branches remain independent.
'''
from types import MethodType, SimpleNamespace
import numpy as np
import cupy as cp
from .scf import ExternalFieldSCF
from .channels import SpinLayout, SpinFieldState
from .operator import adjoint, hamiltonian, orbital_gradient
from .optimizer import line_search


class ExternalFieldKUKS(ExternalFieldSCF):
    '''Electric-enthalpy mixin for collinear GPU KUKS with fixed spin electron counts.'''
    occupation_weights = (1, 1)
    _field_state_cls = SpinFieldState

    def __init__(self, mf, electric_field, solver, singular_tol, orbital_optimizer):
        super().__init__(mf, electric_field, solver, singular_tol, orbital_optimizer)
        nk = len(mf.kpts)
        # KUHF.nelec counts the entire k mesh. Infer per-cell spin counts only
        # when the caller has not supplied an explicit global electron count.
        configured = getattr(mf, '_nelec', None)
        totals = tuple(nk*n for n in mf.cell.nelec) if configured is None else tuple(configured)
        if len(totals) != 2 or any(n < 0 or n % nk for n in totals):
            raise ValueError('KUKS electron counts require constant integer spin ranks over k points')
        if sum(totals) != nk*mf.cell.nelectron:
            raise ValueError('KUKS spin electron counts do not match the cell charge')
        self._spin_electrons = tuple(int(n//nk) for n in totals)
        self._nelec = totals

    @staticmethod
    def _empty_spin_occ(mf, mo_energy=None, mo_coeff=None):
        '''Integer occupations of a state with one empty spin channel.'''
        energies = mf.mo_energy if mo_energy is None else mo_energy
        occupation = cp.zeros_like(energies)
        for spin, count in enumerate(mf.nelec):
            if count > energies[spin].size:
                raise RuntimeError('Spin electron count exceeds the orbital space')
            if count:
                fermi = cp.sort(energies[spin].ravel())[count-1]
                occupation[spin] = energies[spin] <= fermi
        return occupation

    def _bootstrap_scf(self):
        '''Ordinary mean-field view, used only for the zero-field bootstrap.

        The upstream KUHF.get_occ fails for an empty spin channel, so the
        temporary bootstrap object borrows this mixin's occupation routine.
        '''
        base = self.undo_external_field()
        if 0 in self._spin_electrons:
            base.get_occ = MethodType(self._empty_spin_occ, base)
        return base

    def _initialize_field(self, coeff, occ):
        '''Freeze integer 0/1 spin occupations and return occupied-first coefficients.'''
        c = cp.asarray(coeff, dtype=cp.complex128)
        occ = cp.asnumpy(occ)
        if c.ndim != 4 or c.shape[0] != 2 or occ.shape != (2, c.shape[1], c.shape[3]):
            raise ValueError('KUKS requires (2,Nk,nao,nmo) coefficients and (2,Nk,nmo) occupations')
        if not np.all((abs(occ) < 1e-7) | (abs(occ-1) < 1e-7)):
            raise ValueError('KUKS external fields require integer 0/1 occupations')
        counts = (occ > .5).sum(axis=-1)
        if np.any(counts != counts[:, :1]):
            raise ValueError('Each spin occupied band count must be constant over k points')
        self.nocc = tuple(int(n) for n in counts[:, 0])
        if self.nocc != self._spin_electrons:
            raise ValueError('Spin occupied band counts do not match the configured spin electron counts')
        self._channel_layout = SpinLayout(c.shape[1], c.shape[-1], self.nocc)
        occupied = occ > .5
        c = cp.stack([self._occupied_first(spin, mask) for spin, mask in zip(c, occupied)])
        self.mo_occ = cp.zeros(occ.shape)
        for spin, n in enumerate(self.nocc):
            self.mo_occ[spin, :, :n] = 1
        self.mo_coeff = c
        self._initialize_field_state()
        self._check_zener_gap(occupied)
        return c

    def _occupied(self):
        return tuple(c[:, :, :n] for c, n in zip(self.mo_coeff, self.nocc))

    def _counts(self):
        return self.nocc

    def _spin_pairs(self, energies, occupied):
        return tuple(zip(energies, occupied))

    def _evaluate_field(self, coeff, reference=None, with_operator=False, full_polarization=True):
        occupied = tuple(c[:, :, :n] for c, n in zip(coeff, self.nocc))
        return self._field_state.evaluate(occupied, self._basis.overlap, reference=reference,
            with_hamiltonian=with_operator, full_polarization=full_polarization)

    def _gradient(self, coeff, fock, result):
        '''Pack the spin-resolved orbital gradients into one vector.'''
        return self._channel_layout.pack([orbital_gradient(c, n, f, r.data.gradient, occupation_weight=1)
                    for c, n, f, r in zip(coeff, self.nocc, fock, result.channels)])

    def get_occ(self, mo_energy=None, mo_coeff=None):
        '''Keep the frozen field occupations during the run; handle empty spins outside.'''
        if self._field_running:
            return self.mo_occ.copy()
        if 0 in self._spin_electrons:
            return self._empty_spin_occ(self, mo_energy, mo_coeff)
        return super().get_occ(mo_energy, mo_coeff)

    def _field_hamiltonian(self):
        return cp.stack([hamiltonian(c[:, :, :n], self._basis.overlap, r.data.gradient)
                         for c, n, r in zip(self.mo_coeff, self.nocc, self._result.channels)])

    def get_grad(self, mo_coeff, mo_occ, fock=None):
        '''Spin-packed orbital gradient plus the rescaled density residual.'''
        if not self._field_running:
            return super().get_grad(mo_coeff, mo_occ, fock)
        fock = self.get_fock() if fock is None else fock
        # fock already contains H_E, so the explicit field gradient is zero.
        zeros = [cp.zeros_like(c[:, :, :n]) for c, n in zip(mo_coeff, self.nocc)]
        g = self._channel_layout.pack([orbital_gradient(c, n, f, z, occupation_weight=1)
             for c, n, f, z in zip(mo_coeff, self.nocc, fock, zeros)])
        density = self._density_norm*self.conv_tol_grad/self.conv_tol_dm
        return cp.concatenate((g, cp.asarray([density])))

    def spin_projector(self, coeff):
        '''Projector onto the tangent space accepted by the KS response, per spin.'''
        from .newton import response_projector
        projections = [response_projector(SimpleNamespace(cell=self.cell, kpts=self.kpts,
                _basis=self._basis, nocc=n, _numint=self._numint), c)
                for c, n in zip(coeff, self.nocc)]
        return lambda vector: self._channel_layout.pack([p(x) for p, x in
                       zip(projections, self._channel_layout.unpack(vector))])

    def gen_spin_g_hop(self, coeff, state=None):
        '''Full real-linear KS+Berry HVP, including cross-spin Hartree/XC.'''
        from .hessian import BerryHessian
        state = self.evaluate_orbitals(coeff, self._branch) if state is None else state
        factor = 2/len(self.kpts)
        occupied = [c[:, :, :n] for c, n in zip(coeff, self.nocc)]
        virtual = [c[:, :, n:] for c, n in zip(coeff, self.nocc)]
        # KS Fock in the occupied and virtual MO bases of each spin.
        foo = [adjoint(c) @ f @ c for c, f in zip(occupied, state.fock)]
        fvv = [adjoint(c) @ f @ c for c, f in zip(virtual, state.fock)]
        berry = [BerryHessian(s, c, n, data=r.data) if n else None for s, c, n, r in
                 zip(self._field_state.channels, coeff, self.nocc, state.result.channels)]
        response = self.gen_response(coeff, self.mo_occ, hermi=1)
        gap = self._channel_layout.pack([factor*(cp.diagonal(v, axis1=-2, axis2=-1).real[:, :, None]
                    - cp.diagonal(o, axis1=-2, axis2=-1).real[:, None, :]) for v, o in zip(fvv, foo)])

        def hop(vector):
            xs = self._channel_layout.unpack(vector)
            dc = [cv @ x for cv, x in zip(virtual, xs)]
            dm = cp.stack([d @ adjoint(c)+c @ adjoint(d) for d, c in zip(dc, occupied)])
            # KUKS response uses (spin, perturbation, k, AO, AO).
            df = response(dm[:, None])[:, 0]
            ks = [factor*(v @ x-x @ o+adjoint(cv) @ f @ co)
                  for v, x, o, cv, f, co in zip(fvv, xs, foo, virtual, df, occupied)]
            return self._channel_layout.pack([k+(b(x).reshape(x.shape) if b else 0)
                                             for k, b, x in zip(ks, berry, xs)])
        return state.gradient, hop, gap

    def _cg_direction(self, c, state, g, previous_g, previous_z, previous_d):
        '''Polak-Ribiere direction preconditioned by the KS orbital-energy gaps.'''
        eps = [cp.diagonal(adjoint(cs) @ f @ cs, axis1=-2, axis2=-1).real
               for cs, f in zip(c, state.fock)]
        denom = self._channel_layout.pack([2/len(self.kpts)*cp.maximum(
                e[:, n:, None]-e[:, None, :n], .05) for e, n in zip(eps, self.nocc)])
        z = g/denom
        direction = -z
        if previous_g is not None:
            beta = max(0., min(float(cp.vdot(g, z-previous_z).real)/
                       max(float(cp.vdot(previous_g, previous_z).real), 1e-30), 1.))
            direction += beta*previous_d
        if float(cp.vdot(g, direction).real) >= 0:
            direction = -z
        return direction, z

    def _newton_direction(self, c, state):
        '''Projected augmented-Hessian step on the packed spin rotations.'''
        from .newton import augmented_hessian_step
        project = self.spin_projector(c)
        g, hop, diagonal = self.gen_spin_g_hop(c, state)
        if float(cp.linalg.norm(g-project(g))) > max(self.conv_tol_grad, 1e-7*float(cp.linalg.norm(g))):
            raise ValueError('Spin gradient lies outside the real BvK response tangent')
        return augmented_hessian_step(g, hop, diagonal, project,
            max_cycle=self.ah_max_cycle, start_tol=self.ah_start_tol,
            level_shift=self.ah_level_shift, lindep=self.ah_lindep)

    def minimize_spins(self, coeff, state=None, newton=False):
        '''CG (default) or CIAH macrosteps on the packed spin orbital rotations.'''
        layout = self._channel_layout
        c = coeff
        state = self.evaluate_orbitals(c, self._initial_branch) if state is None else state
        self._accept(c, state)
        previous_g = previous_z = previous_d = None
        for cycle in range(self.max_cycle):
            old = state
            if self._is_converged(old, old):
                self.converged = True
                self._record(cycle, old, old, hvp_calls=0, line_search_trials=0)
                break
            g = old.gradient
            if newton:
                direction, info = self._newton_direction(c, old)
            else:
                direction, z = self._cg_direction(c, old, g, previous_g, previous_z, previous_d)
                info = dict(hvp_calls=0)
            c, state, step, trials = line_search(
                self, c, direction, old,
                layout.rotate,
                layout.max_norm)
            self._accept(c, state)
            self._record(cycle, state, old, **info, step_size=step, line_search_trials=trials)
            if self._is_converged(state, old):
                self.converged = True
                break
            if not newton:
                previous_g, previous_z, previous_d = g, z, direction
        return c, state

    def Gradients(self):
        from .grad import KUKSGradients
        return KUKSGradients(self)
    nuc_grad_method = Gradients
