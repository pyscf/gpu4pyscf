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

'''Occupied links, field gradients, Hermitian operator and electric enthalpy.'''
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
import cupy as cp


def adjoint(a):
    '''Conjugate transpose over the last two axes.'''
    return a.conj().swapaxes(-1, -2)


class OrbitalState(NamedTuple):
    '''Energy and gradient of one orbital set, returned by ``evaluate_orbitals``.

    Being a tuple, it also supports the historical ``state[0]`` ... ``state[5]``
    indexing.

    Attributes:
        enthalpy: Electric enthalpy ``e_ks + result.enthalpy`` in Hartree.
        e_ks: Ordinary KS total energy of the density ``dm``.
        dm: Density matrix, (Nk, nao, nao) or (2, Nk, nao, nao) for KUKS.
        fock: KS Fock matrix ``hcore + veff`` without the field operator.
        result: ``FieldResult`` with Berry phases, polarization and links.
        gradient: Occupied/virtual rotation gradient of the enthalpy.
    '''
    enthalpy: float
    e_ks: float
    dm: object
    fock: object
    result: object
    gradient: object


@dataclass
class LinkGradient:
    '''Occupied links of one orbital set for the evaluated string directions.

    Each tuple has three entries, one per lattice direction; directions that
    were not evaluated hold ``None``.

    Attributes:
        links: M = C_o,k^H T C_o,k+ for each direction.
        inverse: Inverse of each link.
        dual_forward: Q+ = T C_o,k+ M^-1.
        dual_backward: Q- = T_k-^H C_o,k- (M_k-^H)^-1.
        gradient: G_E = sum_alpha gamma_alpha (Q- - Q+), shape (Nk, nao, nocc).
    '''
    links: tuple
    inverse: tuple
    dual_forward: tuple
    dual_backward: tuple
    gradient: object


def evaluate(state, coeff, directions=None):
    '''Return M, inverse M, Q+/- and G_E for occupied coefficients.

    The covariant action G_E contributes to F C. For closed-shell orbitals,
    dH = 4/nk Re sum(dC.conj() * G_E). No Hamiltonian is constructed.
    directions selects lattice-string indices; uncomputed entries in the
    three-element link/inverse/dual tuples are None. Defaults to all three.
    '''
    c = cp.asarray(coeff)
    directions = range(3) if directions is None else directions
    links, inverse, forward, backward = ([None]*3 for _ in range(4))
    gradient = cp.zeros_like(c, dtype=cp.complex128)
    for d in directions:
        t = cp.asarray(state.ao_links[d])
        n, prev = state.neighbors[d], state.previous[d]
        # Link M_k = C_k^H T_k C_{k+} and its duals Q+/-; the backward dual
        # uses the link that arrives at k, from the preceding k point.
        y = t @ c[n]
        m = adjoint(c) @ y
        minimum = float(cp.asnumpy(cp.linalg.svd(m, compute_uv=False).min()))
        if not np.isfinite(minimum) or minimum < state.singular_tol:
            raise np.linalg.LinAlgError(
                f'Near-singular occupied link in direction {d}: {minimum:.3e}')
        inv = cp.linalg.solve(m, cp.broadcast_to(cp.eye(c.shape[-1]), m.shape))
        qp = y @ inv
        ym = adjoint(t[prev]) @ c[prev]
        qm = ym @ adjoint(inv[prev])
        if d in state.active:
            # G_E = sum_alpha gamma_alpha*(Q_minus - Q_plus).
            # Occupancy 2 is accounted for by orbital_gradient (4/Nk),
            # so multiplying gamma by 2 would double-count occupancy.
            gradient += state.gamma[d] * (qm - qp)
        links[d] = m
        inverse[d] = inv
        forward[d] = qp
        backward[d] = qm
    return LinkGradient(tuple(links), tuple(inverse), tuple(forward),
                        tuple(backward), gradient)


def orbital_gradient(coeff, nocc, fock, field_gradient, occupation_weight=2):
    '''Full electric-enthalpy derivative in occupied/virtual rotation space.'''
    return 2 * occupation_weight / len(coeff) * (coeff[:, :, nocc:].conj().swapaxes(-1, -2) @
                            (fock @ coeff[:, :, :nocc] + field_gradient))


def hamiltonian(coeff, overlap, gradient):
    '''Hermitian H_E satisfying H_E C_occ = G_E on the tangent space.'''
    sc = overlap @ coeff
    return gradient @ sc.conj().swapaxes(-1, -2) + sc @ gradient.conj().swapaxes(-1, -2)


def enthalpy(cell, electric_field, polarization):
    '''Return -Omega E.P in Hartree, with E and P in atomic units.'''
    return -cell.vol * float(electric_field @ polarization)
