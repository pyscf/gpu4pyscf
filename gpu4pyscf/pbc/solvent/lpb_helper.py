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
(PCG) solvers for periodic generalized Poisson and linearized Poisson-Boltzmann
(LPB) equations:

    [-div(eps(r) * grad) + kappa_sq(r)] phi(r) = 4 * pi * rho(r)
'''

import numpy as np
import cupy as cp

VALID_PRECONDITIONERS = ('flux_inv', 'fft_diag')


def uniform_grid_coords(a, mesh, wrap_around=True, xp=cp):
    '''Cartesian coordinates (nx, ny, nz, 3) of a uniform periodic mesh.

    With wrap_around=True (default), fractional coordinates follow fftfreq in
    [-0.5, 0.5), matching pyscf.pbc.dft.UniformGrids(cell).coords point-for-point.
    '''
    a_np = np.asarray(a, dtype=np.float64)
    nx, ny, nz = (int(m) for m in mesh)
    if wrap_around:
        fx = xp.asarray(np.fft.fftfreq(nx), dtype=np.float64)
        fy = xp.asarray(np.fft.fftfreq(ny), dtype=np.float64)
        fz = xp.asarray(np.fft.fftfreq(nz), dtype=np.float64)
    else:
        fx = xp.arange(nx, dtype=np.float64) / nx
        fy = xp.arange(ny, dtype=np.float64) / ny
        fz = xp.arange(nz, dtype=np.float64) / nz
    frac = xp.stack(xp.meshgrid(fx, fy, fz, indexing='ij'), axis=-1)
    return frac @ xp.asarray(a_np)


def get_rfft_gvectors(a, mesh, xp=cp):
    '''First-derivative reciprocal wavevectors (nx, ny, nz//2+1, 3) for rfftn.

    On even-sized axes, the Nyquist boundary plane is zeroed so that discrete
    gradient and negative discrete divergence are exact adjoints and unresolved
    Nyquist-face modes are not spuriously amplified in |G^(1)|^2.
    '''
    a_np = np.asarray(a, dtype=np.float64)
    b_np = 2.0 * np.pi * np.linalg.inv(a_np).T
    nx, ny, nz = (int(m) for m in mesh)

    kx = np.fft.fftfreq(nx) * nx
    ky = np.fft.fftfreq(ny) * ny
    kz = np.fft.rfftfreq(nz) * nz
    kgrid = np.stack(np.meshgrid(kx, ky, kz, indexing='ij'), axis=-1)
    gv1 = kgrid @ b_np

    if nx % 2 == 0:
        gv1[nx // 2, :, :, :] = 0.0
    if ny % 2 == 0:
        gv1[:, ny // 2, :, :] = 0.0
    if nz % 2 == 0:
        gv1[:, :, nz // 2, :] = 0.0

    return xp.asarray(gv1, dtype=np.float64)


def fft_grad(u, gv1):
    '''Periodic spectral gradient (nx, ny, nz, 3) of a real scalar field.'''
    xp = cp.get_array_module(u)
    u_hat = xp.fft.rfftn(u, axes=(0, 1, 2))
    grad_hat = 1j * gv1 * u_hat[..., None]
    return xp.fft.irfftn(grad_hat, s=u.shape, axes=(0, 1, 2))


def fft_div(vec, gv1):
    '''Periodic spectral divergence (nx, ny, nz) of a real vector field.'''
    xp = cp.get_array_module(vec)
    vec_hat = xp.fft.rfftn(vec, axes=(0, 1, 2))
    div_hat = 1j * xp.sum(gv1 * vec_hat, axis=-1)
    return xp.fft.irfftn(div_hat, s=vec.shape[:3], axes=(0, 1, 2))


def apply_lpb_operator(phi, eps, gv1, kappa_sq=None):
    '''Apply [-div(eps * grad) + kappa_sq] to phi in conservative flux form.'''
    out = -fft_div(eps[..., None] * fft_grad(phi, gv1), gv1)
    if kappa_sq is not None:
        out = out + kappa_sq * phi
    return out


def _project_active(u, active_mask):
    xp = cp.get_array_module(u)
    u_hat = xp.fft.rfftn(u, axes=(0, 1, 2))
    u_hat = xp.where(active_mask, u_hat, 0.0)
    return xp.fft.irfftn(u_hat, s=u.shape, axes=(0, 1, 2))


def _check_neutrality(rho, cell_vol, charge_tol):
    xp = cp.get_array_module(rho)
    dv = 1.0 / rho.size if cell_vol is None else float(cell_vol) / rho.size
    q_net = float(xp.sum(rho) * dv)
    if abs(q_net) > charge_tol:
        raise ValueError(
            f'Pure dielectric periodic Poisson requires neutral cell '
            f'(|Q_net| <= {charge_tol}), got Q_net = {q_net:.3e}.')


def solve_vacuum_poisson(rho, gv1, cell_vol=None, check_neutral=True,
                         charge_tol=1e-6):
    '''Solve -laplacian(phi_0) = 4*pi*rho with G=0 mode set to zero.'''
    if check_neutral:
        _check_neutrality(rho, cell_vol, charge_tol)
    xp = cp.get_array_module(rho)
    g1_sq = xp.sum(gv1 * gv1, axis=-1)
    inv_g2 = xp.where(g1_sq > 0.0, 1.0 / xp.where(g1_sq > 0.0, g1_sq, 1.0), 0.0)
    rho_hat = xp.fft.rfftn(4.0 * np.pi * rho, axes=(0, 1, 2))
    phi0 = xp.fft.irfftn(rho_hat * inv_g2, s=rho.shape, axes=(0, 1, 2))
    return phi0 - xp.mean(phi0)


def solve_lpb(rho, eps, gv1, kappa_sq=None, cell_vol=None, phi0=None,
              tol=1e-11, max_iter=200, preconditioner='flux_inv',
              charge_tol=1e-6):
    '''Solve [-div(eps * grad) + kappa_sq] phi = 4*pi*rho via FFT-PCG.

    When kappa_sq is None or identically zero, solves the neutral generalized
    Poisson equation in the zero-mean subspace. When kappa_sq has positive
    support (LPB electrolyte), solves on the full space including G=0.

    Returns:
        phi: Electrostatic potential array of same shape as rho.
        info: Dict with keys ('converged', 'niter', 'rel_residual').
    '''
    if preconditioner not in VALID_PRECONDITIONERS:
        raise ValueError(f'Unknown preconditioner: {preconditioner}')
    xp = cp.get_array_module(rho, eps)
    if bool(xp.any(eps <= 0.0)):
        raise ValueError('Permittivity eps(r) must be strictly positive.')

    has_screening = False
    mean_kappa_sq = 0.0
    if kappa_sq is not None:
        kappa_sq = xp. broadcast_to(xp.asarray(kappa_sq, dtype=np.float64), rho.shape)
        if bool(xp.any(kappa_sq < 0.0)):
            raise ValueError('Screening term kappa_sq(r) must be non-negative.')
        mean_kappa_sq = float(xp.mean(kappa_sq))
        has_screening = mean_kappa_sq > 0.0

    if not has_screening:
        _check_neutrality(rho, cell_vol, charge_tol)
        kappa_sq_eff = None
    else:
        kappa_sq_eff = kappa_sq

    g1_sq = xp.sum(gv1 * gv1, axis=-1)
    inv_g2 = xp.where(g1_sq > 0.0, 1.0 / xp.where(g1_sq > 0.0, g1_sq, 1.0), 0.0)
    active_mask = g1_sq > 0.0
    if has_screening:
        active_mask = active_mask.copy()
        active_mask[0, 0, 0] = True

    rhs = _project_active(4.0 * np.pi * rho, active_mask)
    rhs_norm = float(xp.linalg.norm(rhs))
    if rhs_norm == 0.0:
        return xp.zeros_like(rho), {'converged': True, 'niter': 0, 'rel_residual': 0.0}

    inv_eps = 1.0 / eps
    mean_eps = float(xp.mean(eps))

    def apply_precond(r):
        r_hat = xp.fft.rfftn(r, axes=(0, 1, 2))
        if preconditioner == 'fft_diag':
            denom = mean_eps * g1_sq + mean_kappa_sq
            inv_d = xp.where(active_mask, 1.0 / xp.where(active_mask, denom, 1.0), 0.0)
            return xp.fft.irfftn(r_hat * inv_d, s=r.shape, axes=(0, 1, 2))

        # Fused symmetric flux-inverse preconditioner:
        # L^+ (-div(eps^-1 grad L^+ r)) + (1/mean_kappa_sq) P_{G=0} r
        grad_w_hat = 1j * gv1 * (r_hat * inv_g2)[..., None]
        grad_w = xp.fft.irfftn(grad_w_hat, s=r.shape, axes=(0, 1, 2))
        flux_hat = xp.fft.rfftn(inv_eps[..., None] * grad_w, axes=(0, 1, 2))
        z_hat = -1j * xp.sum(gv1 * flux_hat, axis=-1) * inv_g2
        if has_screening:
            z_hat[0, 0, 0] = r_hat[0, 0, 0] / mean_kappa_sq
        return xp.fft.irfftn(z_hat, s=r.shape, axes=(0, 1, 2))

    if phi0 is None:
        phi = xp.zeros_like(rho)
        r = rhs.copy()
    else:
        phi = _project_active(phi0, active_mask)
        ap0 = apply_lpb_operator(phi, eps, gv1, kappa_sq=kappa_sq_eff)
        r = rhs - _project_active(ap0, active_mask)

    rel_res = float(xp.linalg.norm(r)) / rhs_norm
    if rel_res <= tol:
        if not has_screening:
            phi = phi - xp.mean(phi)
        return phi, {'converged': True, 'niter': 0, 'rel_residual': rel_res}

    z = apply_precond(r)
    p = z.copy()
    rz = float(xp.sum(r * z))

    for it in range(1, max_iter + 1):
        ap = _project_active(
            apply_lpb_operator(p, eps, gv1, kappa_sq=kappa_sq_eff), active_mask)
        pap = float(xp.sum(p * ap))
        if pap <= 0.0:
            raise RuntimeError('LPB operator lost positive definiteness.')
        alpha_cg = rz / pap
        phi = phi + alpha_cg * p
        r = r - alpha_cg * ap
        rel_res = float(xp.linalg.norm(r)) / rhs_norm
        if rel_res <= tol:
            if not has_screening:
                phi = phi - xp.mean(phi)
            return phi, {'converged': True, 'niter': it, 'rel_residual': rel_res}
        z = apply_precond(r)
        rz_new = float(xp.sum(r * z))
        p = z + (rz_new / rz) * p
        rz = rz_new

    raise RuntimeError(
        f'LPB PCG did not converge in {max_iter} iterations '
        f'(rel_residual = {rel_res:.3e}, tol = {tol:.3e}).')
