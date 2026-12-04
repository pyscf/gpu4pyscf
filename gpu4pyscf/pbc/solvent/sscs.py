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
Soft-Sphere Continuum Solvation (SSCS) cavity and generalized Poisson solver
for periodic systems on uniform FFT meshes.

References:
    G. Fisicaro et al., J. Chem. Theory Comput. 2017, 13, 3829-3845.
    O. Andreussi et al., Mol. Phys. 2019, 117, 2171-2183 (arXiv:1901.08138).
'''

import numpy as np
import cupy as cp
from scipy.special import erfc as _cpu_erfc
from cupyx.scipy.special import erfc as _gpu_erfc
from pyscf.data import radii
from pyscf.gto import mole

DEFAULT_EPS_BULK = 78.3
DEFAULT_ALPHA = 1.12
DEFAULT_DELTA = 0.5
CUTOFF_SIGMA = 6.0
VALID_PRECONDITIONERS = ('flux_inv', 'fft_diag')


def _erfc(x, xp):
    return _gpu_erfc(x) if xp is cp else _cpu_erfc(x)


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

    On even-sized axes, the entire Nyquist boundary plane is zeroed so that:
    (1) discrete gradient and negative discrete divergence are exact adjoints, and
    (2) Nyquist-face modes are not spuriously under-weighted in |G^(1)|^2.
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


def apply_generalized_poisson(phi, eps, gv1):
    '''Apply -div(eps * grad(phi)) in conservative flux form.'''
    flux = eps[..., None] * fft_grad(phi, gv1)
    return -fft_div(flux, gv1)


def _resolve_uff_radii(natm, atom_symbols=None, atomic_numbers=None,
                       radii_bohr=None):
    if radii_bohr is not None:
        r_np = np.asarray(radii_bohr, dtype=np.float64)
        if r_np.shape != (natm,):
            raise ValueError('radii_bohr length must match number of atoms.')
        if np.any(r_np < 0.0):
            raise ValueError('Atomic radii must be non-negative.')
        return r_np

    if atom_symbols is not None:
        if len(atom_symbols) != natm:
            raise ValueError('atom_symbols length must match number of atoms.')
        z_list = [0 if mole.is_ghost_atom(sym) else mole.charge(sym)
                  for sym in atom_symbols]
    elif atomic_numbers is not None:
        if len(atomic_numbers) != natm:
            raise ValueError('atomic_numbers length must match number of atoms.')
        z_list = [int(z) for z in atomic_numbers]
    else:
        raise ValueError(
            'Provide one of radii_bohr, atom_symbols, or atomic_numbers.')

    out = np.zeros(natm, dtype=np.float64)
    for idx, z in enumerate(z_list):
        if z < 0 or z >= len(radii.UFF):
            raise ValueError(f'Invalid atomic number Z = {z}.')
        if z > 0:
            out[idx] = radii.UFF[z]
    return out


def build_soft_sphere_cavity(a, atom_coords, atom_symbols=None,
                             atomic_numbers=None, mesh=(31, 31, 31),
                             alpha=DEFAULT_ALPHA, delta=DEFAULT_DELTA,
                             radii_bohr=None, wrap_around=True, xp=cp):
    '''Build periodic SSCS solvent shape function s(r) in [0, 1].

    Args:
        a: (3, 3) lattice vectors as rows in Bohr.
        atom_coords: (natm, 3) atomic coordinates in Bohr.
        atom_symbols: Sequence of element symbols (ghost atoms are skipped).
        atomic_numbers: Sequence of nuclear atomic numbers Z (not PP valence Z).
        mesh: (nx, ny, nz) uniform FFT grid dimensions.
        alpha: Global radius scaling factor (default 1.12 for water with UFF).
        delta: Soft-sphere transition width in Bohr (default 0.5).
        radii_bohr: Optional explicit unscaled atomic radii in Bohr (0 skips atom).
        wrap_around: Match PySCF UniformGrids [-0.5, 0.5) wrapping (default True).
        xp: Array module (cupy or numpy).

    Returns:
        s: (nx, ny, nz) array in [0, 1], 0 inside solute and 1 in bulk solvent.
    '''
    if delta <= 0:
        raise ValueError('Soft-sphere width delta must be positive.')
    a_np = np.asarray(a, dtype=np.float64)
    coords_np = np.asarray(atom_coords, dtype=np.float64).reshape(-1, 3)
    natm = len(coords_np)
    nx, ny, nz = (int(m) for m in mesh)
    if natm == 0:
        return xp.ones((nx, ny, nz), dtype=np.float64)

    base_radii = _resolve_uff_radii(
        natm, atom_symbols=atom_symbols, atomic_numbers=atomic_numbers,
        radii_bohr=radii_bohr)
    active = base_radii > 0.0
    if not np.any(active):
        return xp.ones((nx, ny, nz), dtype=np.float64)

    coords_np = coords_np[active]
    scaled_radii = alpha * base_radii[active]

    inv_a = np.linalg.inv(a_np)
    if wrap_around:
        frac_atoms = (coords_np @ inv_a + 0.5) % 1.0 - 0.5
        box_center = np.zeros(3, dtype=np.float64)
    else:
        frac_atoms = (coords_np @ inv_a) % 1.0
        box_center = 0.5 * a_np.sum(axis=0)
    wrapped_atoms = frac_atoms @ a_np

    rcut_max = float(np.max(scaled_radii) + CUTOFF_SIGMA * delta)
    nrep = np.ceil(rcut_max * np.linalg.norm(inv_a, axis=0)).astype(int) + 1
    shifts = np.stack(np.meshgrid(
        np.arange(-nrep[0], nrep[0] + 1),
        np.arange(-nrep[1], nrep[1] + 1),
        np.arange(-nrep[2], nrep[2] + 1),
        indexing='ij'), axis=-1).reshape(-1, 3) @ a_np

    grid = uniform_grid_coords(a_np, (nx, ny, nz), wrap_around=wrap_around, xp=xp)
    cavity = xp.ones((nx, ny, nz), dtype=np.float64)
    half_diag = 0.5 * float(np.linalg.norm(np.abs(a_np).sum(axis=0)))

    for ia in range(len(coords_np)):
        ri = float(scaled_radii[ia])
        rcut = ri + CUTOFF_SIGMA * delta
        pos_ia = wrapped_atoms[ia]
        for shift in shifts:
            center = pos_ia + shift
            if np.linalg.norm(center - box_center) > rcut + half_diag:
                continue
            center_xp = xp.asarray(center, dtype=np.float64)
            dist = xp.linalg.norm(grid - center_xp, axis=-1)
            cavity *= 0.5 * _erfc((ri - dist) / delta, xp)

    return xp.clip(cavity, 0.0, 1.0)


def dielectric_permittivity(cavity, eps_bulk=DEFAULT_EPS_BULK):
    '''Linear SSCS permittivity eps(r) = 1 + (eps_bulk - 1) * s(r).'''
    if eps_bulk < 1.0:
        raise ValueError('Bulk permittivity eps_bulk must be >= 1.')
    return 1.0 + (eps_bulk - 1.0) * cavity


def _inv_laplacian(u, g1_sq):
    xp = cp.get_array_module(u)
    u_hat = xp.fft.rfftn(u, axes=(0, 1, 2))
    inv_g2 = xp.where(g1_sq > 0.0, 1.0 / xp.where(g1_sq > 0.0, g1_sq, 1.0), 0.0)
    return xp.fft.irfftn(u_hat * inv_g2, s=u.shape, axes=(0, 1, 2))


def _project_range(u, g1_sq):
    xp = cp.get_array_module(u)
    u_hat = xp.fft.rfftn(u, axes=(0, 1, 2))
    u_hat = xp.where(g1_sq > 0.0, u_hat, 0.0)
    return xp.fft.irfftn(u_hat, s=u.shape, axes=(0, 1, 2))


def _check_neutrality(rho, cell_vol, charge_tol):
    xp = cp.get_array_module(rho)
    dv = 1.0 / rho.size if cell_vol is None else float(cell_vol) / rho.size
    q_net = float(xp.sum(rho) * dv)
    if abs(q_net) > charge_tol:
        raise ValueError(
            f'Pure dielectric periodic Poisson requires neutral cell '
            f'(|Q_net| <= {charge_tol}), got Q_net = {q_net:.3e}.')


def solve_vacuum_poisson(rho, gv1, cell_vol=None, charge_tol=1e-6):
    '''Solve -laplacian(phi_0) = 4*pi*rho on the discrete FFT mesh.'''
    _check_neutrality(rho, cell_vol, charge_tol)
    g1_sq = cp.get_array_module(rho).sum(gv1 * gv1, axis=-1)
    phi0 = _inv_laplacian(4.0 * np.pi * rho, g1_sq)
    return phi0 - phi0.mean()


def solve_generalized_poisson(rho, eps, gv1, cell_vol=None, phi0=None,
                              tol=1e-11, max_iter=200,
                              preconditioner='flux_inv', charge_tol=1e-6):
    '''Solve -div(eps(r) * grad(phi)) = 4*pi*rho via preconditioned CG.

    Args:
        rho: (nx, ny, nz) real solute free-charge density.
        eps: (nx, ny, nz) strictly positive dielectric permittivity.
        gv1: (nx, ny, nz//2+1, 3) wavevectors from get_rfft_gvectors.
        cell_vol: Unit-cell volume in Bohr^3 for neutrality check.
        phi0: Optional warm-start guess for phi.
        tol: Relative L2 residual tolerance.
        max_iter: Maximum PCG iterations.
        preconditioner: 'flux_inv' (default) or 'fft_diag'.
        charge_tol: Maximum allowed |Q_net| per cell.

    Returns:
        phi: Electrostatic potential with zero cell average.
        info: Dict with keys ('converged', 'niter', 'rel_residual').
    '''
    if preconditioner not in VALID_PRECONDITIONERS:
        raise ValueError(f'Unknown preconditioner: {preconditioner}')
    xp = cp.get_array_module(rho, eps)
    if bool(xp.any(eps <= 0.0)):
        raise ValueError('Permittivity eps(r) must be strictly positive.')
    _check_neutrality(rho, cell_vol, charge_tol)

    g1_sq = xp.sum(gv1 * gv1, axis=-1)
    rhs = _project_range(4.0 * np.pi * rho, g1_sq)
    rhs_norm = float(xp.linalg.norm(rhs))
    if rhs_norm == 0.0:
        return xp.zeros_like(rho), {'converged': True, 'niter': 0, 'rel_residual': 0.0}

    inv_eps = 1.0 / eps
    mean_eps = float(xp.mean(eps))

    def apply_precond(r):
        if preconditioner == 'flux_inv':
            w = _inv_laplacian(r, g1_sq)
            v = -fft_div(inv_eps[..., None] * fft_grad(w, gv1), gv1)
            return _inv_laplacian(v, g1_sq)
        return _inv_laplacian(r, g1_sq) / mean_eps

    if phi0 is None:
        phi = xp.zeros_like(rho)
        r = rhs.copy()
    else:
        phi = _project_range(phi0, g1_sq)
        r = rhs - _project_range(apply_generalized_poisson(phi, eps, gv1), g1_sq)

    rel_res = float(xp.linalg.norm(r)) / rhs_norm
    if rel_res <= tol:
        phi = phi - xp.mean(phi)
        return phi, {'converged': True, 'niter': 0, 'rel_residual': rel_res}

    z = apply_precond(r)
    p = z.copy()
    rz = float(xp.sum(r * z))

    for it in range(1, max_iter + 1):
        ap = _project_range(apply_generalized_poisson(p, eps, gv1), g1_sq)
        pap = float(xp.sum(p * ap))
        if pap <= 0.0:
            raise RuntimeError('Generalized Poisson operator lost positive definiteness.')
        alpha_cg = rz / pap
        phi = phi + alpha_cg * p
        r = r - alpha_cg * ap
        rel_res = float(xp.linalg.norm(r)) / rhs_norm
        if rel_res <= tol:
            phi = phi - xp.mean(phi)
            return phi, {'converged': True, 'niter': it, 'rel_residual': rel_res}
        z = apply_precond(r)
        rz_new = float(xp.sum(r * z))
        p = z + (rz_new / rz) * p
        rz = rz_new

    raise RuntimeError(
        f'Generalized Poisson PCG did not converge in {max_iter} iterations '
        f'(rel_residual = {rel_res:.3e}, tol = {tol:.3e}).')


def electrostatic_solvation_energy(rho, eps, gv1, cell_vol, phi0=None,
                                   tol=1e-11, max_iter=200,
                                   preconditioner='flux_inv',
                                   charge_tol=1e-6):
    '''Compute Delta G_el, KS solvation potential v_solv = -dphi, and phi.'''
    phi, info = solve_generalized_poisson(
        rho, eps, gv1, cell_vol=cell_vol, phi0=phi0, tol=tol,
        max_iter=max_iter, preconditioner=preconditioner,
        charge_tol=charge_tol)
    phi_vac = solve_vacuum_poisson(rho, gv1, cell_vol=cell_vol,
                                   charge_tol=charge_tol)
    dphi = phi - phi_vac
    v_solv = -dphi
    dv = float(cell_vol) / rho.size
    dg_el = 0.5 * float((rho * dphi).sum()) * dv
    return dg_el, v_solv, phi, info
