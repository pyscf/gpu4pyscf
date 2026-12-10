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

'''Electric-enthalpy CG with branch-aware trials and orbital rotations.'''
import numpy as np
import cupy as cp
from cupyx.scipy.linalg import expm
from gpu4pyscf.lib.cupy_helper import contract

from .operator import adjoint


# TODO: Reuse shared rotation helpers from pbc/scf/soscf.py when available.
# Keep local implementations while that module is being developed.
def update_rotate_matrix(dx, mo_occ, u0=None):
    '''Exponentiate virtual/occupied rotations for closed-shell k-point orbitals.'''
    nkpts, nmo = mo_occ.shape
    omask = mo_occ > 0
    vmask = mo_occ == 0
    dr = cp.zeros((nkpts, nmo, nmo), dtype=dx.dtype)
    dr[vmask[:,:,None] & omask[:,None]] = dx
    dr = dr - dr.conj().transpose(0,2,1)
    for k in range(nkpts):
        dr[k] = expm(dr[k])
    if u0 is not None:
        dr = contract('kpq,kqr->kpr', u0, dr)
    return dr


def rotate_mo(mo_coeff, u):
    '''Apply a unitary orbital rotation independently at each k-point.'''
    return contract('kpq,kqr->kpr', mo_coeff, u)


class LineSearchError(RuntimeError):
    '''Failed search carrying the last accepted orbitals and functional state.'''
    def __init__(self, coeff, state,
                 message='Orbital CG line search failed; inspect the gradient and trial energies'):
        super().__init__(message)
        self.coeff, self.state = coeff, state


def rotation(c, direction, step, nocc):
    '''Rotate occupied against virtual orbitals by the anti-Hermitian generator.

    ``direction`` has shape (Nk, nvirt, nocc). Returns the new orbitals and
    the applied unitary ``u``, so that ``new = c @ u``.
    '''
    mo_occ = cp.zeros((len(c), c.shape[-1]))
    mo_occ[:, :nocc] = 2
    u = update_rotate_matrix((step*direction).ravel(), mo_occ)
    return rotate_mo(c, u), u


def line_search(controller, coeff, direction, state, rotate, max_norm):
    '''Backtracking Armijo search along an occupied/virtual rotation direction.

    Args:
        controller: External-field mean field supplying ``max_stepsize``,
            ``max_line_search``, ``evaluate_orbitals`` and ``reference_state``.
        coeff: Accepted orbitals the direction is applied to.
        direction: Descent direction in the occupied/virtual rotation space.
        state: Accepted ``OrbitalState`` the energy is compared with.
        rotate: ``rotate(coeff, direction, step)`` returns the trial orbitals.
        max_norm: ``max_norm(direction)`` is the norm bounded by ``max_stepsize``.

    Returns:
        ``(trial orbitals, trial state, step size, number of trials)``.

    Raises:
        LineSearchError: No trial satisfies the Armijo condition. It carries
            the last accepted orbitals and state.
    '''
    slope = float(cp.vdot(state.gradient.ravel(), direction.ravel()).real)
    step = min(1., controller.max_stepsize/max(max_norm(direction), 1e-30))
    # Roundoff floor for the extensive KS energy; conv_tol would be too loose
    # and could accept a physical uphill step.
    slack = 8*np.finfo(float).eps*max(1., abs(state.enthalpy))
    for trials in range(1, controller.max_line_search+1):
        trial = rotate(coeff, direction, step)
        try:
            candidate = controller.evaluate_orbitals(trial, controller.reference_state(state))
        except (ValueError, np.linalg.LinAlgError):
            # Singular Berry link or ambiguous branch step: try a smaller step.
            step *= .5
            continue
        if candidate.enthalpy <= state.enthalpy + 1e-4*step*slope + slack:
            return trial, candidate, step, trials
        step *= .5
    raise LineSearchError(coeff, state)


def minimize(controller, c):
    '''CG minimization through an energy/gradient callback, without diagonalization.

    controller supplies evaluate_orbitals, reference_state, convergence and
    iteration callbacks. No Berry links or field operators are imported.
    '''
    if hasattr(controller, '_channel_layout'):
        return controller.minimize_spins(c)
    nocc = controller.nocc
    state = controller.evaluate_orbitals(c, reference=getattr(controller, '_initial_branch', None))
    applied = []

    def rotate(coeff, direction, step):
        # Keep the accepted rotation for the tangent transport below.
        trial, u = rotation(coeff, direction, step, nocc)
        applied.append(u)
        return trial

    previous_g = previous_z = previous_d = None
    for cycle in range(controller.max_cycle):
        old = state
        g = old.gradient
        # Precondition with the KS orbital-energy denominator 4/Nk*(eps_a-eps_i).
        fmo = adjoint(c) @ old.fock @ c
        eps = cp.real(cp.diagonal(fmo,axis1=-2,axis2=-1))
        denom = cp.maximum(eps[:,nocc:,None]-eps[:,None,:nocc],.05)
        z = g / (4/len(c)*denom)
        direction = -z
        if previous_g is not None:
            # Polak-Ribiere beta, clipped to [0, 1].
            numerator = float(cp.asnumpy(cp.vdot(g,z-previous_z).real))
            denominator = float(cp.asnumpy(cp.vdot(previous_g,previous_z).real))
            beta = max(0.,min(numerator/max(denominator,1e-30),1.))
            direction += beta*previous_d
        if float(cp.asnumpy(cp.vdot(g,direction).real)) >= 0:
            direction = -z
        trial, candidate, step, _ = line_search(
            controller, c, direction, old, rotate,
            lambda d: float(cp.asnumpy(cp.max(cp.abs(d)))) if d.size else 0.)
        # Transport tangent matrices into the new local orbital coordinates.
        u = applied[-1]

        def transport(v):
            a = cp.zeros_like(u)
            a[:,nocc:,:nocc] = v
            a[:,:nocc,nocc:] = -adjoint(v)
            return (adjoint(u) @ a @ u)[:,nocc:,:nocc]

        previous_g, previous_z, previous_d = transport(g),transport(z),transport(direction)
        c, state = trial, candidate
        controller._record(cycle, state, old)
        if controller._is_converged(state, old):
            controller.converged = True
            break
    return c, state
