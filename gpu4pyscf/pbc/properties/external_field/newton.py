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

'''Real-linear augmented-Hessian orbital optimization of electric enthalpy.

Davidson microiterations use the full KS+Berry HVP at fixed orbitals. Each
macrostep is checked against the complete enthalpy before committing its
orbitals and Berry branch. This module owns no ordinary SOSCF driver.
'''
import numpy as np
import cupy as cp
from gpu4pyscf.scf.soscf import _davidson_cc
from .hessian import adjoint, gen_g_hop
from .optimizer import LineSearchError, line_search, rotation


class NewtonError(LineSearchError):
    '''A failed search retains the last accepted orbitals and branch state.'''
    def __init__(self, coeff, state):
        super().__init__(coeff, state, 'External-field Newton line search failed')


class RealBvKTangent:
    '''Gauge-covariant time-reversal projection for real BvK response.

    Keep every k point. The occupied/virtual sewing matrices relate arbitrary
    gauges at k and -k; merely conjugating x would fail in complex gauges.
    This projects orbital variations, rather than dropping an imaginary
    density contribution inside MultiGrid.
    '''
    def __init__(self, mf, coeff):
        # Pair every k point with its -k image on the mesh.
        scaled = mf.cell.get_scaled_kpts(cp.asnumpy(mf.kpts))
        delta = scaled[:, None, :] + scaled[None, :, :]
        distance = np.max(np.abs(delta-np.rint(delta)), axis=2)
        negative = np.argmin(distance, axis=1)
        if np.max(distance[np.arange(len(scaled)), negative]) > 1e-8:
            raise ValueError('MultiGrid Newton requires a k mesh closed under k -> -k')
        self.negative = cp.asarray(negative)
        # Sewing matrices U = C^H S C_-k must be unitary for the occupied and
        # the virtual subspace, otherwise k and -k subspaces are unrelated.
        co, cv = coeff[:, :, :mf.nocc], coeff[:, :, mf.nocc:]
        self.shape = (len(coeff), cv.shape[-1], mf.nocc)
        self.uo = adjoint(co) @ mf._basis.overlap @ co[self.negative].conj()
        self.uv = adjoint(cv) @ mf._basis.overlap @ cv[self.negative].conj()
        for sewing in (self.uo, self.uv):
            if sewing.size and float(cp.max(cp.abs(
                    adjoint(sewing) @ sewing-cp.eye(sewing.shape[-1])))) > 1e-7:
                raise ValueError('MultiGrid Newton requires time-reversal invariant orbital subspaces')

    def __call__(self, direction):
        x = cp.asarray(direction).reshape(self.shape)
        paired = self.uv @ x[self.negative].conj() @ adjoint(self.uo)
        return ((x+paired)*.5).ravel()


def response_projector(mf, coeff):
    '''Return the projector onto the tangent space the KS response can handle.

    MultiGrid accepts only real BvK density perturbations, so orbital
    variations are projected onto the time-reversal symmetric tangent. The
    ordinary integrator handles arbitrary complex variations (identity).
    '''
    if hasattr(mf, '_channel_layout'):
        return mf.spin_projector(coeff)
    from gpu4pyscf.pbc.dft.multigrid_v3 import MultiGridNumInt
    if isinstance(mf._numint, MultiGridNumInt):
        return RealBvKTangent(mf, coeff)
    return lambda x: cp.asarray(x).ravel()


def augmented_hessian_step(g, h_op, h_diag, project=None, max_cycle=20,
                           start_tol=.1, level_shift=0., lindep=1e-14):
    '''Solve [0 g^T; g H] in a Davidson space with a real inner product.

    The upstream CIAH Davidson helper supports complex vectors with real
    expansion coefficients (up to 2N independent directions). It accepts our
    full electric-enthalpy HVP without importing the ordinary SCF iteration.

    Returns the descent direction and the diagnostics ``hvp_calls``,
    ``ah_residual`` and ``ah_eigenvalue``.
    '''
    project = (lambda x: cp.asarray(x).ravel()) if project is None else project
    g = project(g)
    norm = float(cp.linalg.norm(g))
    if norm == 0:
        return cp.zeros_like(g), dict(hvp_calls=0, ah_residual=0., ah_eigenvalue=0.)
    diagonal = cp.asarray(h_diag).real.ravel()
    floor = max(float(cp.max(cp.abs(diagonal)))*1e-3, 1e-10)

    def precond(residual, eigenvalue):
        # Shifted diagonal preconditioner, normalized and projected.
        denominator = cp.maximum(cp.abs(diagonal-eigenvalue)+level_shift, floor)
        vector = project(residual/denominator)
        length = float(cp.linalg.norm(vector))
        return vector/max(length, 1e-30)

    calls = 0

    def hop(x):
        nonlocal calls
        calls += 1
        return project(h_op(project(x)))

    target = start_tol*norm
    guess = precond(-g, 0.)
    for end, count, eigenvalue, direction, hd, residual, seig in _davidson_cc(
            hop, lambda: g, precond, guess, tol=min(1e-12, target**2),
            max_cycle=max_cycle, lindep=lindep):
        error = float(cp.linalg.norm(residual))
        if end or (count >= 3 and error < target):
            break
    direction = project(direction)
    # A non-descent or negative-curvature solution falls back to steepest descent.
    if float(cp.vdot(g, direction).real) >= 0:
        direction = -project(g/cp.maximum(cp.abs(diagonal)+level_shift, floor))
    return direction, dict(hvp_calls=calls, ah_residual=error,
                           ah_eigenvalue=float(eigenvalue))


def minimize(controller, coeff, state=None):
    '''CIAH macrosteps with bounded unitary rotations and Armijo acceptance.'''
    if hasattr(controller, '_channel_layout'):
        return controller.minimize_spins(coeff, state=state, newton=True)
    c = coeff
    if state is None:
        state = controller.evaluate_orbitals(c, reference=controller._initial_branch)
    controller._accept(c, state)
    for cycle in range(controller.max_cycle):
        old = state
        if controller._is_converged(old, old):
            controller._record(cycle, old, old, hvp_calls=0, line_search_trials=0)
            controller.converged = True
            break
        project = response_projector(controller, c)
        g, hop, diagonal = gen_g_hop(controller, c, state=old)
        projected = project(g)
        # Convergence always checks the FULL gradient, even on the constrained
        # MultiGrid tangent. A missing gradient component must not be hidden.
        if float(cp.linalg.norm(g-projected)) > max(controller.conv_tol_grad, 1e-7*float(cp.linalg.norm(g))):
            raise ValueError('Orbital gradient lies outside the real BvK response tangent')
        direction, info = augmented_hessian_step(g, hop, diagonal, project,
            max_cycle=controller.ah_max_cycle, start_tol=controller.ah_start_tol,
            level_shift=controller.ah_level_shift, lindep=controller.ah_lindep)
        direction = direction.reshape(old.gradient.shape)
        try:
            c, state, step, trials = line_search(
                controller, c, direction, old,
                lambda cc, d, s: rotation(cc, d, s, controller.nocc)[0],
                lambda d: float(cp.max(cp.linalg.norm(d, axis=(-2, -1)))))
        except LineSearchError:
            raise NewtonError(c, old) from None
        controller._accept(c, state)
        controller._record(cycle, state, old, **info, step_size=step,
                           line_search_trials=trials)
        if controller._is_converged(state, old):
            controller.converged = True
            break
    return c, state
