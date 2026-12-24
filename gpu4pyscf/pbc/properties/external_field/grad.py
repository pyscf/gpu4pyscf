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

'''External-field force contractions at a stationary state, for KRKS and KUKS.

Ordinary KS gradients must use the current field orbitals and the full
occupied multiplier. Add the explicit Berry force and Z_A*E only once.
'''
import numpy as np
import cupy as cp
from .operator import adjoint, evaluate
from gpu4pyscf.pbc.grad.krks import Gradients as _KRKSGradients
from gpu4pyscf.pbc.grad.kuks import Gradients as _KUKSGradients


def energy_weighted_density(coeff_occ, fock_ks, field_gradient, occupation_weight=2):
    '''Return W_k = w*C_o*Herm(C_o^H*(F_KS*C_o+G_E))*C_o^H.

    w is 2 for KRKS and 1 per KUKS spin. The ordinary periodic overlap
    derivative already applies the uniform 1/Nk weight.
    This works in noncanonical occupied gauges. At stationarity C_o^H G_E
    vanishes and the multiplier reduces to C_o^H F_KS C_o.
    '''
    c, f, g = map(cp.asarray, (coeff_occ, fock_ks, field_gradient))
    ch = adjoint(c)
    multiplier = ch @ (f @ c + g)
    multiplier = (multiplier + adjoint(multiplier)) * .5
    return occupation_weight * c @ multiplier @ ch


def berry_force_weights(state, coeff_occ):
    '''Return complex AO weights for frozen-coefficient Berry forces.

    Output has shape (3 directions, Nk, nao, nao). For a displacement,
    F_BP = Im sum_{d,k} Tr(weights[d,k] * dT[d,k]/dR).
    Only forward links are contracted; the coefficient includes transverse
    string averaging, spin factor 2 and Cartesian E.a_d in Hartree units.
    Contract these weights directly with the AO derivatives rather than
    storing an AO derivative tensor for every atom and coordinate.
    '''
    c = cp.asarray(coeff_occ)
    data = evaluate(state, c)
    weights = cp.zeros_like(state.ao_links, dtype=cp.complex128)
    for d in state.active:
        # N_perp = number of k strings in this direction.
        nperp = len(state.topology.kpts) // state.topology.kmesh[d]
        factor = state.occupation_weight * (state.electric_field @ state.lattice[d]) / (2*np.pi * nperp)
        weights[d] = factor * c[state.neighbors[d]] @ data.inverse[d] @ adjoint(c)
    return weights


def contract_berry_force(weights, ao_link_derivative):
    '''Contract one Cartesian center derivative into a force (Ha/bohr).

    The derivative must use the same Fourier, BZ closure, conjugation and
    transpose convention as FieldState._build_links(). It has the same shape
    as weights. This returns a force; the nuclear gradient has opposite sign.
    '''
    weights, derivative = cp.asarray(weights), cp.asarray(ao_link_derivative)
    if weights.ndim != 4 or derivative.shape != weights.shape or weights.shape[0] != 3:
        raise ValueError('weights and link derivative must have shape (3, Nk, nao, nao)')
    return float(cp.einsum('dkij,dkji->', weights, derivative).imag)


def analytic_berry_force(state, coeff_occ, k_block_size=8, derivative_opt=None):
    '''Compute the explicit Berry force with analytic Gaussian center derivatives.

    Returns forces (natm, 3) in Ha/bohr. KS/metric and ionic terms are NOT
    included. Uses the same -step Fourier evaluation, adjoint and k-string
    closure convention as FieldState._build_links(). The derivative optimizer
    can be cached for a fixed geometry; full-k AO weights are contracted in
    k blocks, without materializing derivatives for all atoms simultaneously.
    Uses direct CUDA derivative/weight contraction after folding k weights.
    '''
    if not isinstance(k_block_size, (int, np.integer)) or k_block_size <= 0:
        raise ValueError('k_block_size must be a positive integer')
    if not len(state.active):
        return np.zeros((state.cell.natm, 3))
    if derivative_opt is None:
        derivative_opt = state.get_ao_derivative_opt()
    weights = berry_force_weights(state, coeff_occ)
    force = cp.zeros((state.cell.natm, 3), dtype=cp.float64)
    # T = FT(-step)^H, so Tr(W*dT) = conj(Tr(W^H*dFT)).
    # Im of the adjoint contraction therefore has an extra minus sign.
    for direction in state.active:
        momentum = -np.array([state.topology.reciprocal_step(direction)])
        w = weights[direction].conj().swapaxes(-1, -2)[:, None]
        contracted = derivative_opt.contract(w, momentum, q=np.zeros(3),
            kpts=state.topology.kpts, k_block_size=k_block_size)
        force -= contracted.imag
    return cp.asnumpy(force)


class _FieldGradients:
    '''Common fixed-cell electric-enthalpy gradient for KRKS and KUKS.'''
    k_block_size = 8

    def kernel(self, mo_energy=None, mo_coeff=None, mo_occ=None):
        '''Return dH/dR in Ha/bohr for the converged field state.

        H = E_KS - Omega E.P, so the gradient is the ordinary KS nuclear
        gradient (with the energy-weighted density of the field orbitals)
        minus the explicit Berry force and the ionic force Z_A*E.
        '''
        ef = self.base
        if not ef.converged or ef._field_state is None:
            raise RuntimeError('Converge the external-field mean field before computing gradients')
        coeff = ef.mo_coeff if mo_coeff is None else cp.asarray(mo_coeff)
        if mo_occ is not None and not bool(cp.all(cp.asarray(mo_occ) == ef.mo_occ)):
            raise ValueError('External-field gradients require the converged occupations')
        state = ef.evaluate_orbitals(coeff, reference=ef._field_state.branch)
        if float(cp.linalg.norm(state.gradient)) >= ef.conv_tol_grad:
            raise RuntimeError('External-field orbitals are not stationary at the requested tolerance')
        # grad_elec evaluates the same orbitals in make_rdm1e; reuse this state.
        self._orbital_state = (coeff, state)
        # Base grad_elec includes strain rows, which must not be exposed as
        # external-field stress without the full Berry strain derivative.
        ks = super().grad_elec(mo_energy, coeff, ef.mo_occ)[:self.cell.natm]
        berry_force = self._berry_force(coeff)
        ionic_force = self.cell.atom_charges()[:, None] * ef.electric_field
        self.de = ks + self.grad_nuc() - berry_force - ionic_force
        self.stress = None
        self._finalize()
        return self.de

    grad = kernel

    def _evaluated_state(self, coeff):
        '''KS Fock matrix and Berry gradient of ``coeff``.

        kernel() already evaluated the orbitals it was called with; that
        evaluation is reused instead of building the KS Fock matrix again.
        '''
        cached = getattr(self, '_orbital_state', None)
        if cached is None or cached[0] is not coeff:
            state = self.base.evaluate_orbitals(coeff, reference=self.base._field_state.branch)
            cached = self._orbital_state = (coeff, state)
        return cached[1]

    def get_stress(self):
        raise NotImplementedError('External-field stress requires Berry strain derivatives')

    def as_scanner(self):
        raise NotImplementedError('External-field scanning requires geometry and branch propagation')

    def optimizer(self):
        raise NotImplementedError('External-field geometry optimization requires a scanner')


class Gradients(_FieldGradients, _KRKSGradients):
    '''Fixed-cell electric-enthalpy nuclear gradients for converged GPU KRKS.

    The ordinary KS derivative uses field orbitals and the complete occupied
    multiplier. Analytic Gaussian center derivatives add the Berry term;
    effective ionic charges add -Z_A*E. Returns dH/dR in Ha/bohr.
    Stress, geometry scanners and nuclear Hessians are outside this interface.
    Nonzero fields require the s/p/d/f Fourier derivative backend.
    '''

    def make_rdm1e(self, mo_energy=None, mo_coeff=None, mo_occ=None):
        ef = self.base
        coeff = ef.mo_coeff if mo_coeff is None else mo_coeff
        state = self._evaluated_state(coeff)
        return energy_weighted_density(coeff[:, :, :ef.nocc], state.fock, state.result.data.gradient)

    def _berry_force(self, coeff):
        ef = self.base
        return analytic_berry_force(ef._field_state, coeff[:, :, :ef.nocc],
                                    k_block_size=self.k_block_size)


class KUKSGradients(_FieldGradients, _KUKSGradients):
    '''Electric-enthalpy nuclear gradients for converged GPU KUKS.'''

    def make_rdm1e(self, mo_energy=None, mo_coeff=None, mo_occ=None):
        ef = self.base
        coeff = ef.mo_coeff if mo_coeff is None else mo_coeff
        state = self._evaluated_state(coeff)
        # The ordinary KUHF overlap derivative consumes the spin SUM of W.
        return sum(energy_weighted_density(c[:, :, :n], f, r.data.gradient, occupation_weight=1)
                   for c, n, f, r in zip(coeff, ef.nocc, state.fock, state.result.channels))

    def _berry_force(self, coeff):
        ef = self.base
        state = ef._field_state
        if not len(state.active):
            return 0.
        # The two spins have separate Berry weights but share one AO optimizer.
        opt = state.get_ao_derivative_opt()
        return sum(analytic_berry_force(channel, c[:, :, :n],
                    k_block_size=self.k_block_size, derivative_opt=opt)
                   for channel, c, n in zip(state.channels, coeff, ef.nocc) if n)
