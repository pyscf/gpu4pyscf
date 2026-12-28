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

'''
Uniform-grid FFT differential operators and preconditioned conjugate gradient
(PCG) solvers for charge-neutral periodic generalized Poisson equations.
This is the salt-free limit of the linearized Poisson-Boltzmann (LPB)
equation; ionic screening is not implemented:

    -div(eps(r) * grad(phi(r))) = 4 * pi * rho(r)

References:
    K. Mathew et al., J. Chem. Phys. 2014, 140, 084106.
    G. Fisicaro et al., J. Chem. Theory Comput. 2017, 13, 3829-3845.
'''

import cupy as cp
from cupyx.scipy.sparse import linalg as cp_spla

VALID_PRECONDITIONERS = ('flux_inv', 'fft_diag')


def get_rfft_gvectors(a, mesh):
    '''
    First-derivative reciprocal wavevectors (nx, ny, nz//2+1, 3) for rfftn.

    On even-sized axes, the Nyquist boundary plane is zeroed so that discrete
    gradient and negative discrete divergence are exact adjoints and unresolved
    Nyquist-face modes are not spuriously amplified in |G^(1)|^2.
    '''
    a = cp.asarray(a, dtype=cp.float64)
    b = 2.0 * cp.pi * cp.linalg.inv(a).T
    nx, ny, nz = (int(m) for m in mesh)

    kx = cp.fft.fftfreq(nx) * nx
    ky = cp.fft.fftfreq(ny) * ny
    kz = cp.fft.rfftfreq(nz) * nz
    kgrid = cp.stack(cp.meshgrid(kx, ky, kz, indexing='ij'), axis=-1) # (nx, ny, nz//2+1, 3)
    gv1 = kgrid @ b # (nx, ny, nz//2+1, 3)

    if nx % 2 == 0:
        gv1[nx // 2, :, :, :] = 0.0
    if ny % 2 == 0:
        gv1[:, ny // 2, :, :] = 0.0
    if nz % 2 == 0:
        gv1[:, :, nz // 2, :] = 0.0

    return gv1


def fft_grad(u, gv1):
    u_hat = cp.fft.rfftn(u, axes=(0, 1, 2))
    grad_hat = 1j * gv1 * u_hat[..., None]
    return cp.fft.irfftn(grad_hat, s=u.shape, axes=(0, 1, 2))


def fft_div(vec, gv1):
    vec_hat = cp.fft.rfftn(vec, axes=(0, 1, 2))
    div_hat = 1j * cp.sum(gv1 * vec_hat, axis=-1)
    return cp.fft.irfftn(div_hat, s=vec.shape[:3], axes=(0, 1, 2))


def apply_poisson_operator(phi, eps, gv1):
    return -fft_div(eps[..., None] * fft_grad(phi, gv1), gv1)


def _project_active(u, active_mask):
    u_hat = cp.fft.rfftn(u, axes=(0, 1, 2))
    u_hat = cp.where(active_mask, u_hat, 0.0)
    return cp.fft.irfftn(u_hat, s=u.shape, axes=(0, 1, 2))


def solve_vacuum_poisson(rho, gv1):
    '''Solve -laplacian(phi_0) = 4*pi*(rho - <rho>) with zero mean.'''
    g1_sq = cp.sum(gv1 * gv1, axis=-1)
    inv_g2 = cp.where(g1_sq > 0.0, 1.0 / cp.where(g1_sq > 0.0, g1_sq, 1.0), 0.0)
    rho_hat = cp.fft.rfftn(4.0 * cp.pi * rho, axes=(0, 1, 2))
    phi0 = cp.fft.irfftn(rho_hat * inv_g2, s=rho.shape, axes=(0, 1, 2))
    return phi0 - cp.mean(phi0)


def solve_poisson(rho, eps, gv1, phi0=None,
                  tol=1e-11, max_iter=200, preconditioner='flux_inv'):
    '''
    Solve -div(eps * grad(phi)) = 4*pi*rho via cupyx.scipy.sparse.linalg.cg.

    Constant (G=0) and Nyquist-plane modes (on even meshes) are projected out,
    yielding a symmetric positive-definite linear system on the active subspace
    with a zero-mean potential.

    Returns:
        phi: Electrostatic potential array of same shape as rho.
        info: Dict with keys ('converged', 'niter', 'rel_residual').
    '''
    if preconditioner not in VALID_PRECONDITIONERS:
        raise ValueError(f'Unknown preconditioner: {preconditioner}')
    if bool(cp.any(eps <= 0.0)):
        raise ValueError('Permittivity eps(r) must be strictly positive.')

    g1_sq = cp.sum(gv1 * gv1, axis=-1)
    inv_g2 = cp.where(g1_sq > 0.0, 1.0 / cp.where(g1_sq > 0.0, g1_sq, 1.0), 0.0)
    # Exclude the constant mode (G=0) and Nyquist-shell modes.
    active_mask = g1_sq > 0.0

    rhs = _project_active(4.0 * cp.pi * rho, active_mask) # in real space
    rhs_norm = float(cp.linalg.norm(rhs))
    if rhs_norm == 0.0:
        return cp.zeros_like(rho), {'converged': True, 'niter': 0, 'rel_residual': 0.0}

    inv_eps = 1.0 / eps
    mean_eps = float(cp.mean(eps))

    def apply_precond(r):
        r_hat = cp.fft.rfftn(r, axes=(0, 1, 2))
        if preconditioner == 'fft_diag':
            inv_d = inv_g2 / mean_eps
            return cp.fft.irfftn(r_hat * inv_d, s=r.shape, axes=(0, 1, 2))
        # A = D^T W_eps D, L = D^T D; L^+ is the pseudoinverse.
        # B = D L^+; M^-1 = B^T W_eps^-1 B = L^+ D^T W_eps^-1 D L^+.
        # D is the discrete gradient, D^T is minus the divergence.
        # This is an SPD preconditioner on the active subspace, not
        # an exact factorization of A^-1 for spatially varying eps.
        grad_w_hat = 1j * gv1 * (r_hat * inv_g2)[..., None]
        grad_w = cp.fft.irfftn(grad_w_hat, s=r.shape, axes=(0, 1, 2))
        flux_hat = cp.fft.rfftn(inv_eps[..., None] * grad_w, axes=(0, 1, 2))
        z_hat = -1j * cp.sum(gv1 * flux_hat, axis=-1) * inv_g2
        return cp.fft.irfftn(z_hat, s=r.shape, axes=(0, 1, 2))

    shape = rho.shape
    size = rho.size
    rhs_flat = rhs.ravel()

    def matvec(x_flat):
        x = _project_active(x_flat.reshape(shape), active_mask)
        return _project_active(apply_poisson_operator(x, eps, gv1), active_mask).ravel()

    def precond(r_flat):
        return apply_precond(r_flat.reshape(shape)).ravel()

    x0 = None if phi0 is None else _project_active(phi0, active_mask).ravel()
    if x0 is not None:
        rel_res = float(cp.linalg.norm(rhs_flat - matvec(x0))) / rhs_norm
        if rel_res <= tol:
            phi = x0.reshape(shape)
            return phi - cp.mean(phi), {'converged': True, 'niter': 0, 'rel_residual': rel_res}

    niter = 0

    def count_iter(_xk):
        nonlocal niter
        niter += 1

    lin_op = cp_spla.LinearOperator((size, size), matvec=matvec, dtype=cp.float64)
    pre_op = cp_spla.LinearOperator((size, size), matvec=precond, dtype=cp.float64)
    sol_flat, cg_info = cp_spla.cg(
        lin_op, rhs_flat, x0=x0, tol=tol, atol=0.0, maxiter=max_iter,
        M=pre_op, callback=count_iter)
    rel_res = float(cp.linalg.norm(rhs_flat - matvec(sol_flat))) / rhs_norm
    if cg_info != 0 or rel_res > max(tol * 10.0, 1e-14):
        raise RuntimeError(
            f'Poisson PCG did not converge in {max_iter} iterations '
            f'(rel_residual = {rel_res:.3e}, tol = {tol:.3e}).')
    phi = sol_flat.reshape(shape)
    return phi - cp.mean(phi), {'converged': True, 'niter': niter, 'rel_residual': rel_res}
