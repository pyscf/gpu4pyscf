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

'''Closed-shell KRKS electric-enthalpy mixin using the ordinary KRKS driver.

The occupied/virtual rotation gradient is (4/Nk) C_v^H (F_KS C_o + G_E); the
4 includes closed-shell occupancy 2 and the real orbital variation.
H_E = G_E (S C_o)^H + (S C_o) G_E^H is the Hermitian extension passed to the
ordinary Fock/DIIS driver.
'''
import numpy as np
import cupy as cp

from .field_state import FieldState
from .operator import hamiltonian, orbital_gradient
from .scf import ExternalFieldSCF


class ExternalFieldKRKS(ExternalFieldSCF):
    '''Electric-enthalpy mixin for closed-shell GPU KRKS.'''
    occupation_weights = (2,)
    _field_state_cls = FieldState

    def _initialize_field(self, coeff, occ):
        '''Freeze integer occupations and return occupied-first coefficients.'''
        occ = cp.asnumpy(occ)
        if occ.ndim != 2 or not np.all((abs(occ) < 1e-7) | (abs(occ-2) < 1e-7)):
            raise ValueError('Only integer closed-shell occupations are supported')
        counts = (occ > 1).sum(axis=1)
        if not counts[0] or np.any(counts != counts[0]):
            raise ValueError('Occupied band count must be positive and constant')
        self.nocc = int(counts[0])
        occupied = occ > 1
        c = self._occupied_first(cp.asarray(coeff, dtype=cp.complex128), occupied)
        self.mo_occ = cp.zeros((len(c), c.shape[-1]))
        self.mo_occ[:, :self.nocc] = 2
        self.mo_coeff = c
        self._initialize_field_state()
        self._check_zener_gap(occupied)
        return c

    def _occupied(self):
        '''Occupied blocks of ``mo_coeff``; one per spin channel.'''
        return (self.mo_coeff[:, :, :self.nocc],)

    def _counts(self):
        '''Occupied band count of each spin channel.'''
        return (self.nocc,)

    def _spin_pairs(self, energies, occupied):
        '''Pair the orbital energies and occupation mask of each spin channel.'''
        return ((energies, occupied),)

    def _evaluate_field(self, coeff, reference=None, with_operator=False, full_polarization=True):
        return self._field_state.evaluate(coeff[:, :, :self.nocc], self._basis.overlap,
            reference=reference, with_hamiltonian=with_operator,
            full_polarization=full_polarization)

    def _gradient(self, coeff, fock, result):
        return orbital_gradient(coeff, self.nocc, fock, result.data.gradient)

    def _field_hamiltonian(self):
        return hamiltonian(self.mo_coeff[:, :, :self.nocc], self._basis.overlap,
                           self._result.data.gradient)

    def get_grad(self, mo_coeff, mo_occ, fock=None):
        '''Orbital gradient for the ordinary driver's convergence test.

        The driver stops on ``|get_grad|`` and the energy change alone. The
        density change is appended, rescaled so that the single threshold
        ``conv_tol_grad`` also enforces ``conv_tol_dm``.
        '''
        if not self._field_running:
            return super().get_grad(mo_coeff, mo_occ, fock)
        if fock is None:
            fock = self.get_fock()
        # fock already contains H_E, whose virtual/occupied block is C_v^H G_E.
        g = 4/len(mo_coeff) * mo_coeff[:, :, self.nocc:].conj().swapaxes(-1, -2) @ (fock @ mo_coeff[:, :, :self.nocc])
        density = self._density_norm*self.conv_tol_grad/self.conv_tol_dm
        return cp.concatenate((g.ravel(), cp.asarray([density])))

    def Gradients(self):
        from .grad import Gradients
        return Gradients(self)
    nuc_grad_method = Gradients
