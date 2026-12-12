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
All field arrays are CuPy arrays; a CUDA device is required.
This is the salt-free limit of LPB; ionic screening is not implemented:

    -div(eps(r) * grad(phi(r))) = 4 * pi * rho(r)
'''

import math
import cupy as cp

VALID_PRECONDITIONERS = ('flux_inv', 'fft_diag')


def uniform_grid_coords(a, mesh, wrap_around=True):
    '''
    Cartesian coordinates (nx, ny, nz, 3) of a uniform periodic mesh.

    With wrap_around=True (default), fractional coordinates follow fftfreq in
    [-0.5, 0.5), matching pyscf.pbc.dft.UniformGrids(cell).coords point-for-point.
    '''
    a = cp.asarray(a, dtype=cp.float64)
    nx, ny, nz = (int(m) for m in mesh)
    if wrap_around:
        fx = cp.fft.fftfreq(nx)
        fy = cp.fft.fftfreq(ny)
        fz = cp.fft.fftfreq(nz)
    else:
        fx = cp.arange(nx, dtype=cp.float64) / nx
        fy = cp.arange(ny, dtype=cp.float64) / ny
        fz = cp.arange(nz, dtype=cp.float64) / nz
    frac = cp.stack(cp.meshgrid(fx, fy, fz, indexing='ij'), axis=-1)
    return frac @ a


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


def _check_neutrality(rho, cell_vol, charge_tol):
    dv = float(cell_vol) / rho.size
    q_net = float(cp.sum(rho) * dv)
    if abs(q_net) > charge_tol:
        raise ValueError(
            f'Periodic solver requires a charge-neutral cell '
            f'(|Q_net| <= {charge_tol}), got Q_net = {q_net:.3e}.')


def solve_vacuum_poisson(rho, gv1, cell_vol, charge_tol=1e-6):
    '''Solve -laplacian(phi_0) = 4*pi*rho for a charge-neutral cell.'''
    _check_neutrality(rho, cell_vol, charge_tol)
    g1_sq = cp.sum(gv1 * gv1, axis=-1)
    inv_g2 = cp.where(g1_sq > 0.0, 1.0 / cp.where(g1_sq > 0.0, g1_sq, 1.0), 0.0)
    rho_hat = cp.fft.rfftn(4.0 * cp.pi * rho, axes=(0, 1, 2))
    phi0 = cp.fft.irfftn(rho_hat * inv_g2, s=rho.shape, axes=(0, 1, 2))
    return phi0 - cp.mean(phi0)


def solve_poisson(rho, eps, gv1, cell_vol, phi0=None,
                  tol=1e-11, max_iter=200, preconditioner='flux_inv',
                  charge_tol=1e-6):
    '''Solve -div(eps * grad(phi)) = 4*pi*rho via FFT-PCG.

    Requires |integral rho| <= charge_tol (cell_vol in Bohr^3).
    The potential has zero mean. No compensating charge is added.
    Nyquist-shell modes are projected out on even meshes, as in the vacuum
    reference; this is a discretization choice, not charge compensation.

    Scalars in (nx, ny, nz), vectors in (nx, ny, nz, 3)

    === Preconditioned Conjugate Gradient (PCG) ===
    Solve: A * x = b on the active subspace.
    A is positive semidefinite on the full grid; A and M are SPD on
    the active subspace (constant and Nyquist-shell modes excluded).

    [Init]
        r_0 = b - A * x_0
        z_0 = M^(-1) * r_0          (solve M * z_0 = r_0)
        p_0 = z_0

    [Loop: k = 0, 1, 2, ...]
        Ap_k    = A * p_k
        alpha_k = (r_k^T * z_k) / (p_k^T * Ap_k)
        x_{k+1} = x_k + alpha_k * p_k
        r_{k+1} = r_k - alpha_k * Ap_k
        if ||r_{k+1}|| / ||b|| <= tol: break
        z_{k+1} = M^(-1) * r_{k+1}  (solve M * z_{k+1} = r_{k+1})
        beta_k  = (r_{k+1}^T * z_{k+1}) / (r_k^T * z_k)
        p_{k+1} = z_{k+1} + beta_k * p_k

    Returns:
        phi: Electrostatic potential array of same shape as rho.
        info: Dict with keys ('converged', 'niter', 'rel_residual').
    '''

    if preconditioner not in VALID_PRECONDITIONERS:
        raise ValueError(f'Unknown preconditioner: {preconditioner}')
    if bool(cp.any(eps <= 0.0)):
        raise ValueError('Permittivity eps(r) must be strictly positive.')
    _check_neutrality(rho, cell_vol, charge_tol)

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

    # initial guess
    if phi0 is None:
        # x_0 = 0, so r_0 = b - A x_0 = b.
        phi = cp.zeros_like(rho)
        r = rhs.copy()
    else:
        phi = _project_active(phi0, active_mask)
        ap0 = apply_poisson_operator(phi, eps, gv1)
        r = rhs - _project_active(ap0, active_mask)

    rel_res = float(cp.linalg.norm(r)) / rhs_norm
    if rel_res <= tol:
        phi = phi - cp.mean(phi)
        return phi, {'converged': True, 'niter': 0, 'rel_residual': rel_res}

    z = apply_precond(r)
    p = z.copy()
    rz = float(cp.sum(r * z))

    for it in range(1, max_iter + 1):
        ap = _project_active(
            apply_poisson_operator(p, eps, gv1), active_mask)
        pap = float(cp.sum(p * ap))
        if pap <= 0.0:
            raise RuntimeError('Poisson operator lost positive definiteness.')
        alpha_cg = rz / pap
        phi = phi + alpha_cg * p
        r = r - alpha_cg * ap
        rel_res = float(cp.linalg.norm(r)) / rhs_norm
        if rel_res <= tol:
            phi = phi - cp.mean(phi)
            return phi, {'converged': True, 'niter': it, 'rel_residual': rel_res}
        z = apply_precond(r)
        rz_new = float(cp.sum(r * z))
        p = z + (rz_new / rz) * p
        rz = rz_new

    raise RuntimeError(
        f'Poisson PCG did not converge in {max_iter} iterations '
        f'(rel_residual = {rel_res:.3e}, tol = {tol:.3e}).')
