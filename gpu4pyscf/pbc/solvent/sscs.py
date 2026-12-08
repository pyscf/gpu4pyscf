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
Soft-Sphere Continuum Solvation (SSCS) cavity, geometric functionals, and
solvation free energy for charge-neutral, salt-free periodic systems.
All numerical arrays use CuPy; a CUDA device is required.

Current physical scope: GTH smooth ionic charge minus valence electron
density on a converged uniform grid. These array-level routines do not
construct that source or attach to SCF. All-electron sources, electrolytes,
and counter charges are outside the current scope.

References:
    G. Fisicaro et al., J. Chem. Theory Comput. 2017, 13, 3829-3845.
    O. Andreussi et al., Mol. Phys. 2019, 117, 2171-2183 (arXiv:1901.08138).
'''

import cupy as cp
from cupyx.scipy.special import erfc
from pyscf.data import radii
from pyscf.gto import mole
from gpu4pyscf.pbc.solvent import lpb_helper

DEFAULT_EPS_BULK = 78.3     # epsilon of bulk water
DEFAULT_ALPHA = 1.12        # 
DEFAULT_DELTA = 0.5         # 
CUTOFF_SIGMA = 6.0          #


def _resolve_uff_radii(natm, atom_symbols=None, atomic_numbers=None,
                       radii_bohr=None):
    if radii_bohr is not None:
        radii_array = cp.asarray(radii_bohr, dtype=cp.float64)
        if radii_array.shape != (natm,):
            raise ValueError('radii_bohr length must match number of atoms.')
        if cp.any(radii_array < 0.0):
            raise ValueError('Atomic radii must be non-negative.')
        return radii_array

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

    out = cp.zeros(natm, dtype=cp.float64)
    for idx, z in enumerate(z_list):
        if z < 0 or z >= len(radii.UFF):
            raise ValueError(f'Invalid atomic number Z = {z}.')
        if z > 0:
            out[idx] = radii.UFF[z]
    return out


def build_soft_sphere_cavity(a, atom_coords, atom_symbols=None,
                             atomic_numbers=None, mesh=(31, 31, 31),
                             alpha=DEFAULT_ALPHA, delta=DEFAULT_DELTA,
                             radii_bohr=None,
                             wrap_around=True):
    '''
    Build periodic SSCS solvent shape function s(r) in [0, 1].

    Convention: s(r) -> 0 inside the solute core and s(r) -> 1 in bulk solvent.
    '''
    if delta <= 0:
        raise ValueError('Soft-sphere width delta must be positive.')

    a = cp.asarray(a, dtype=cp.float64)
    atom_coords = cp.asarray(atom_coords, dtype=cp.float64).reshape(-1, 3)
    natm = len(atom_coords)
    nx, ny, nz = (int(m) for m in mesh)
    if natm == 0:
        return cp.ones((nx, ny, nz), dtype=cp.float64)

    base_radii = _resolve_uff_radii(
        natm, atom_symbols=atom_symbols, atomic_numbers=atomic_numbers,
        radii_bohr=radii_bohr)
    active = base_radii > 0.0
    if not cp.any(active):
        return cp.ones((nx, ny, nz), dtype=cp.float64)

    atom_coords = atom_coords[active]
    eff_radii = alpha * base_radii[active]

    inv_a = cp.linalg.inv(a)
    if wrap_around:
        frac_atoms = (atom_coords @ inv_a + 0.5) % 1.0 - 0.5
        box_center = cp.zeros(3, dtype=cp.float64)
    else:
        frac_atoms = (atom_coords @ inv_a) % 1.0
        box_center = 0.5 * a.sum(axis=0)
    wrapped_atoms = frac_atoms @ a

    rcut_max = float(cp.max(eff_radii) + CUTOFF_SIGMA * delta)
    nrep = tuple(int(n) + 1 for n in
                 cp.ceil(rcut_max * cp.linalg.norm(inv_a, axis=0)))
    shifts = cp.stack(cp.meshgrid(
        cp.arange(-nrep[0], nrep[0] + 1),
        cp.arange(-nrep[1], nrep[1] + 1),
        cp.arange(-nrep[2], nrep[2] + 1),
        indexing='ij'), axis=-1).reshape(-1, 3) @ a

    grid = lpb_helper.uniform_grid_coords(
        a, (nx, ny, nz), wrap_around=wrap_around)
    cavity = cp.ones((nx, ny, nz), dtype=cp.float64)
    # upper bound on the radius of the out-cutoff sphere
    half_diag = 0.5 * float(cp.linalg.norm(cp.abs(a).sum(axis=0)))

    for ia in range(len(atom_coords)):
        ri = float(eff_radii[ia])
        rcut = ri + CUTOFF_SIGMA * delta
        pos_ia = wrapped_atoms[ia]
        for shift in shifts:
            center = pos_ia + shift
            if cp.linalg.norm(center - box_center) > rcut + half_diag:
                continue
            dist = cp.linalg.norm(grid - center, axis=-1)
            cavity *= 0.5 * erfc((ri - dist) / delta)

    return cp.clip(cavity, 0.0, 1.0)


def dielectric_permittivity(cavity, eps_bulk=DEFAULT_EPS_BULK):
    if eps_bulk < 1.0:
        raise ValueError('Bulk permittivity eps_bulk must be >= 1.')
    return 1.0 + (eps_bulk - 1.0) * cavity


def quantum_surface_and_volume(cavity, gv1, cell_vol, grad_reg=1e-12):
    '''
    Compute SSCS quantum surface S[s] and solute quantum volume V_QM[s].
    '''
    dv = float(cell_vol) / cavity.size
    grad_s = lpb_helper.fft_grad(cavity, gv1)
    grad_norm = cp.sqrt(cp.sum(grad_s * grad_s, axis=-1) + grad_reg**2) - grad_reg
    surface = float(cp.sum(grad_norm)) * dv
    volume = float(cp.sum(1.0 - cavity)) * dv
    return surface, volume


def evaluate_sscs(rho, cavity, gv1, cell_vol, eps_bulk=DEFAULT_EPS_BULK,
                  gamma_eff=0.0, pressure=0.0,
                  phi0=None, tol=1e-11, max_iter=200,
                  preconditioner='flux_inv', charge_tol=1e-6):
    '''
    Evaluate SSCS solvation free energy, KS potential v_solv, and phi.

    Requires a charge-neutral solute density rho (|Q_net| <= charge_tol).

    Returns:
        e_solv: Total solvation free energy Delta G_el + G_non_el (Hartree).
        v_solv: Real-space KS solvation potential -dphi on the uniform grid.
        phi: Electrostatic potential in the continuum medium.
        info: Dict with solver metadata and ('dg_el', 'g_non_el', 'surface', 'volume').
    '''
    eps = dielectric_permittivity(cavity, eps_bulk=eps_bulk)

    phi, info = lpb_helper.solve_poisson(
        rho, eps, gv1, cell_vol=cell_vol, phi0=phi0,
        tol=tol, max_iter=max_iter, preconditioner=preconditioner,
        charge_tol=charge_tol)
    phi_vac = lpb_helper.solve_vacuum_poisson(
        rho, gv1, cell_vol=cell_vol, charge_tol=charge_tol)

    dphi = phi - phi_vac
    v_solv = -dphi
    dv = float(cell_vol) / rho.size
    dg_el = 0.5 * float((rho * dphi).sum()) * dv

    if gamma_eff != 0.0 or pressure != 0.0:
        surface, volume = quantum_surface_and_volume(cavity, gv1, cell_vol)
        g_non_el = gamma_eff * surface + pressure * volume
    else:
        surface, volume = 0.0, 0.0
        g_non_el = 0.0

    e_solv = dg_el + g_non_el
    out_info = dict(info)
    out_info.update({
        'dg_el': dg_el,
        'g_non_el': g_non_el,
        'surface': surface,
        'volume': volume,
    })
    return e_solv, v_solv, phi, out_info
