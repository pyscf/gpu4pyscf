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

'''Real-linear electric-enthalpy orbital Hessian-vector products.

Fixed geometry/full k mesh; x[k,a,i] generates dC_o=C_v*x and
dC_v=-C_o*x^H. The physical gradient uses 4/Nk, a real inner product,
and Hartree per-cell energies. No full Hessian matrix is constructed.
This is an orbital Hessian, not the nuclear Hessian/stress API.
'''
import cupy as cp
from .operator import adjoint, evaluate, orbital_gradient


class BerryHessian:
    '''Cache occupied links/duals and differentiate the projected field gradient.

    Each application couples neighboring k points through both x and x*.
    Only active directions are needed; AO links remain fixed. The derivative
    of the virtual projection is included even when C_o^H G_E vanishes.
    '''
    def __init__(self, state, coeff, nocc, data=None):
        self.state = state
        self.coeff = cp.asarray(coeff).copy()
        self.nocc = nocc
        self.co, self.cv = self.coeff[:, :, :nocc], self.coeff[:, :, nocc:]
        self.shape = (len(coeff), self.cv.shape[-1], nocc)
        self.data = data if data is not None else evaluate(state, self.co, directions=state.active)

    def __call__(self, direction):
        '''Apply the Berry Hessian to x, returning the raveled gradient change.'''
        x = cp.asarray(direction).reshape(self.shape)
        dc = self.cv @ x                       # dC_o = C_v x
        dg = cp.zeros_like(self.co, dtype=cp.complex128)
        for d in self.state.active:
            t = self.state.ao_links[d]
            neighbor, prev = self.state.neighbors[d], self.state.previous[d]
            inv = self.data.inverse[d]
            # dM = dC_o^H T C_o(k+) + C_o^H T dC_o(k+), hence
            # dM^-1 = -M^-1 dM M^-1 and dQ+ = d(T C_o) M^-1 - Q+ dM M^-1;
            # the backward dual Q- uses the adjoint link ending at k.
            dm = adjoint(dc) @ t @ self.co[neighbor] + adjoint(self.co) @ t @ dc[neighbor]
            dqp = t @ dc[neighbor] @ inv - self.data.dual_forward[d] @ dm @ inv
            inv_minus = adjoint(inv[prev])
            dqm = (adjoint(t[prev]) @ dc[prev] @ inv_minus
                   - self.data.dual_backward[d] @ adjoint(dm[prev]) @ inv_minus)
            dg += self.state.gamma[d] * (dqm-dqp)
        # Project onto the virtual/occupied rotation space. The second term is
        # the change of the virtual projector, dC_v^H G_E = -x C_o^H G_E.
        projection = adjoint(self.cv) @ dg - x @ adjoint(self.co) @ self.data.gradient
        return (2*self.state.occupation_weight/len(self.co)*projection).ravel()


def gen_g_hop(mf, coeff=None, state=None):
    '''Return physical (g, total_h_op, KS-gap h_diag) for external-field KRKS.

    KS response is evaluated at the supplied field density with full k points;
    Berry links and KS Fock are frozen at this reference between HVP calls.
    The ordinary gen_response backend must support the requested Hermitian
    density perturbations. In particular, MultiGrid currently requires real
    BvK density perturbations and rejects unsupported complex ones itself.
    h_diag is a KS-only preconditioner, not an exact Berry Hessian diagonal.
    '''
    if hasattr(mf, '_channel_layout'):
        return mf.gen_spin_g_hop(mf.mo_coeff if coeff is None else coeff, state)
    if mf._field_state is None:
        raise RuntimeError('Initialize the external-field state before building the Hessian')
    if mf.time_reversal_symmetry:
        raise ValueError('External-field Hessian requires independent full-k perturbations')
    c = mf.mo_coeff if coeff is None else cp.asarray(coeff)
    if state is None:
        state = mf.evaluate_orbitals(c, reference=mf._field_state.branch)
    co, cv = c[:, :, :mf.nocc], c[:, :, mf.nocc:]
    # KS Fock in the occupied and virtual MO bases.
    foo, fvv = adjoint(co) @ state.fock @ co, adjoint(cv) @ state.fock @ cv
    shape = (len(c), cv.shape[-1], mf.nocc)
    factor = 4/len(c)
    gap = cp.real(cp.diagonal(fvv, axis1=-2, axis2=-1))[:, :, None] - cp.real(
        cp.diagonal(foo, axis1=-2, axis2=-1))[:, None, :]
    # Reuse the links/inverses of the reference state when available.
    cached = state.result.data
    berry = BerryHessian(mf._field_state, c, mf.nocc, data=cached)
    response = mf.gen_response(c, mf.mo_occ, singlet=None, hermi=1)

    def h_op(direction):
        x = cp.asarray(direction).reshape(shape)
        # Density response to dC_o = C_v x at fixed occupations.
        dc = cv @ x
        dm = 2*(dc @ adjoint(co) + co @ adjoint(dc))
        df = response(dm[None])[0]
        ks = factor*(fvv @ x - x @ foo + adjoint(cv) @ df @ co)
        return ks.ravel() + berry(x)

    g = orbital_gradient(c, mf.nocc, state.fock, state.result.data.gradient).ravel()
    return g, h_op, (factor*gap).ravel()
