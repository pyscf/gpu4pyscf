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
density on a converged uniform grid. SSCS supplies the density-matrix/grid
bridge; the method-independent SCF wrapper lives in _attach_solvent.py.
All-electron sources, electrolytes and counter charges are not supported.

References:
    G. Fisicaro et al., J. Chem. Theory Comput. 2017, 13, 3829-3845.
    O. Andreussi et al., Mol. Phys. 2019, 117, 2171-2183 (arXiv:1901.08138).
'''

import cupy as cp
from cupyx.scipy.special import erfc
from pyscf import lib
from pyscf.data import radii
from pyscf.gto import mole
from gpu4pyscf.pbc.solvent import lpb_helper

DEFAULT_EPS_BULK = 78.3     # epsilon of bulk water
DEFAULT_ALPHA = 1.12        # prefactor for radii
DEFAULT_DELTA = 0.5         # soft-sphere width
CUTOFF_SIGMA = 6.0          # cutoff radius


def _resolve_uff_radii(cell, radii_bohr=None):
    natm = cell.natm
    if radii_bohr is not None:
        radii_array = cp.asarray(radii_bohr, dtype=cp.float64)
        if radii_array.shape != (natm,):
            raise ValueError('radii_bohr length must match number of atoms.')
        if cp.any(radii_array < 0.0):
            raise ValueError('Atomic radii must be non-negative.')
        return radii_array

    out = cp.zeros(natm, dtype=cp.float64)
    for ia in range(natm):
        sym = cell.atom_symbol(ia)
        if mole.is_ghost_atom(sym):
            continue
        z = mole.charge(sym)
        if z < 0 or z >= len(radii.UFF):
            raise ValueError(f'Invalid atomic number Z = {z}.')
        if z > 0:
            out[ia] = radii.UFF[z]
    return out


def build_soft_sphere_cavity(cell, mesh=None,
                             alpha=DEFAULT_ALPHA, delta=DEFAULT_DELTA,
                             radii_bohr=None,
                             wrap_around=True):
    '''
    Build periodic SSCS solvent shape function s(r) in [0, 1].

    Convention: s(r) -> 0 inside the solute core and s(r) -> 1 in bulk solvent.
    '''
    if delta <= 0:
        raise ValueError('Soft-sphere width delta must be positive.')

    if mesh is None:
        mesh = cell.mesh
    a = cp.asarray(cell.lattice_vectors(), dtype=cp.float64)
    atom_coords = cp.asarray(cell.atom_coords(), dtype=cp.float64).reshape(-1, 3)
    natm = cell.natm
    nx, ny, nz = (int(m) for m in mesh)
    if natm == 0:
        return cp.ones((nx, ny, nz), dtype=cp.float64)

    base_radii = _resolve_uff_radii(cell, radii_bohr=radii_bohr)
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

    grid = cp.asarray(
        cell.get_uniform_grids((nx, ny, nz), wrap_around=wrap_around),
        dtype=cp.float64).reshape(nx, ny, nz, 3)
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
                  preconditioner='flux_inv'):
    '''
    Evaluate SSCS solvation free energy, KS potential v_solv, and phi.

    Returns:
        e_solv: Total solvation free energy Delta G_el + G_non_el (Hartree).
        v_solv: Real-space KS solvation potential -dphi on the uniform grid.
        phi: Electrostatic potential in the continuum medium.
        info: Dict with solver metadata and ('dg_el', 'g_non_el', 'surface', 'volume').
    '''
    eps = dielectric_permittivity(cavity, eps_bulk=eps_bulk)

    phi, info = lpb_helper.solve_poisson(
        rho, eps, gv1, phi0=phi0,
        tol=tol, max_iter=max_iter, preconditioner=preconditioner)
    phi_vac = lpb_helper.solve_vacuum_poisson(rho, gv1)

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


def _check_cell(cell):
    if cell.dimension != 3 or cell.charge != 0 or cell.spin != 0:
        raise NotImplementedError('SSCS requires a neutral, spin-zero 3D cell.')
    if cell._ecp:
        raise NotImplementedError('SSCS supports GTH pseudopotentials, not ECPs.')
    for ia in range(cell.natm):
        if cell.atom_charge(ia) == 0:
            continue
        pp = cell._pseudo.get(cell.atom_symbol(ia))
        if pp is None or len(pp) < 5 or pp[1] <= 0:
            raise NotImplementedError('SSCS requires GTH on every non-ghost atom.')
    if abs(sum(cell.atom_charges()) - cell.nelectron) > 1e-8:
        raise ValueError('SSCS requires the neutral valence electron count.')


def build_gth_charge(cell, mesh):
    """
    Positive GTH long-range ionic charge on an odd periodic FFT mesh.

    The Fourier coefficient is Z exp(-rloc^2 G^2/2) exp(-i G.R).
    Short-range local and nonlocal pseudopotentials remain in hcore.
    Odd meshes avoid ambiguous Nyquist phases for off-grid atom positions.
    """
    _check_cell(cell)
    mesh = tuple(int(n) for n in mesh)
    gv = lpb_helper.get_rfft_gvectors(cell.lattice_vectors(), mesh)
    g2 = cp.sum(gv * gv, axis=-1)
    rho_hat = cp.zeros(g2.shape, dtype=cp.complex128)
    coords = cp.asarray(cell.atom_coords())
    for ia in range(cell.natm):
        z = cell.atom_charge(ia)
        if z == 0:
            continue
        rloc = cell._pseudo[cell.atom_symbol(ia)][1]
        rho_hat += z * cp.exp(-0.5 * rloc**2 * g2 - 1j * (gv @ coords[ia]))
    ngrids = mesh[0] * mesh[1] * mesh[2]
    return cp.fft.irfftn(rho_hat, s=mesh, axes=(0, 1, 2)) * (ngrids / cell.vol)


class SSCS(lib.StreamObject):
    """
    Neutral, salt-free GTH SSCS on a separate uniform solvent grid.

    Set mesh (odd in every direction) and converge the grid explicitly.
    None uses cell.mesh rounded up to odd sizes. Energies are per primitive
    cell in Ha. Call reset() after changing cell or cavity parameters
    (mesh, alpha, delta) to invalidate cached intermediates.
    """
    method = 'SSCS'
    _keys = {'cell', 'mesh', 'eps', 'alpha', 'delta', 'gamma_eff', 'pressure',
             'tol', 'max_iter', 'preconditioner', 'e', 'v', 'info'}

    def __init__(self, cell):
        self.cell = cell
        self.stdout = cell.stdout
        self.verbose = cell.verbose
        self.mesh = None
        self.eps = DEFAULT_EPS_BULK
        self.alpha = DEFAULT_ALPHA
        self.delta = DEFAULT_DELTA
        self.gamma_eff = 0.0
        self.pressure = 0.0
        self.tol = 1e-11
        self.max_iter = 200
        self.preconditioner = 'flux_inv'
        self.reset()

    @property
    def mesh(self):
        return self._mesh

    @mesh.setter
    def mesh(self, value):
        # Immutable configuration is safe to share in shallow SCF copies.
        self._mesh = None if value is None else tuple(value)

    def reset(self, cell=None):
        if cell is not None:
            self.cell = cell
        self._grids = self._gv = self._rho_ion = self._cavity = None
        self._phi = None
        self.e = self.v = self.info = None
        return self

    def build(self):
        from gpu4pyscf.pbc.dft.gen_grid import UniformGrids
        cell = self.cell
        _check_cell(cell)
        if self.method != 'SSCS':
            raise NotImplementedError('This solvent object implements SSCS only.')
        mesh = (tuple(int(n) + (int(n) % 2 == 0) for n in cell.mesh)
                if self.mesh is None else tuple(self.mesh))
        if len(mesh) != 3 or any(int(n) != n or n < 3 or n % 2 == 0 for n in mesh):
            raise ValueError('The SSCS bridge requires three odd mesh sizes >= 3.')
        mesh = tuple(int(n) for n in mesh)
        self._gv = lpb_helper.get_rfft_gvectors(cell.lattice_vectors(), mesh)
        self._rho_ion = build_gth_charge(cell, mesh)
        self._cavity = build_soft_sphere_cavity(
            cell, mesh=mesh, alpha=self.alpha, delta=self.delta)
        self._grids = UniformGrids(cell)
        self._grids.mesh = mesh
        return self

    def kernel(self, dm, kpts):
        """Return (e_solv, v_solv_AO), using equal k-point weights.

        dm has shape (nao,nao) or (nk,nao,nao); kpts uses the host SCF
        convention. AO density and potential use the same unsorted grid,
        so delta E = sum_k Tr(V_solv[k] delta D[k]) / nk.
        """
        from gpu4pyscf.pbc.dft.numint import KNumInt
        if self._grids is None:
            self.build()
        cell = self.cell
        dm = cp.asarray(dm)
        single = dm.ndim == 2
        if hasattr(kpts, 'kpts'):
            kpts = kpts.kpts
        kpts = cp.asnumpy(kpts).reshape(-1, 3)
        dms = dm[None] if single else dm
        if dms.shape != (len(kpts), cell.nao, cell.nao):
            raise ValueError('Expected restricted density matrices matching kpts.')
        ni = KNumInt()
        density = cp.empty(self._rho_ion.size)
        p1 = 0
        for ao, weight, coords in ni.block_loop(
                cell, self._grids, kpts=kpts, sort_grids=False):
            p0, p1 = p1, p1 + len(weight)
            density[p0:p1] = ni.eval_rho(cell, ao, dms, xctype='LDA', hermi=1)
        rho = self._rho_ion - density.reshape(self._rho_ion.shape)
        q_net = float(rho.sum()) * cell.vol / rho.size
        e, potential, phi, info = evaluate_sscs(
            rho, self._cavity, self._gv, cell.vol, eps_bulk=self.eps,
            gamma_eff=self.gamma_eff, pressure=self.pressure, phi0=self._phi,
            tol=self.tol, max_iter=self.max_iter,
            preconditioner=self.preconditioner)
        potential = potential.ravel()
        v = cp.zeros(dms.shape, dtype=cp.complex128)
        p1 = 0
        for ao_kpts, weight, coords in ni.block_loop(
                cell, self._grids, kpts=kpts, sort_grids=False):
            p0, p1 = p1, p1 + len(weight)
            wv = weight * potential[p0:p1]
            for k, ao in enumerate(ao_kpts):
                v[k] += ao.conj().T @ (wv[:, None] * ao)
        v = (v + v.conj().transpose(0, 2, 1)) * 0.5
        # A real DM does not imply a real AO potential at general Bloch k.
        if not bool(cp.any(cp.asarray(kpts) != 0)):
            v = v.real
        self.e, self.v = e, (v[0] if single else v)
        self._phi = phi
        self.info = dict(info, q_net=q_net)
        return self.e, self.v
