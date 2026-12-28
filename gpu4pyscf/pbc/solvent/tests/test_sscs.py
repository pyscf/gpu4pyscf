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

import unittest
import cupy as cp
from pyscf.pbc import gto
from gpu4pyscf.pbc.solvent import lpb_helper, sscs


class KnownValues(unittest.TestCase):
    def test_soft_sphere_cavity_geometry(self):
        length = 14.0
        mesh = (55, 55, 55)
        r0 = 2.8
        delta = 0.7

        cell_c = gto.M(a=[[length, 0, 0], [0, length, 0], [0, 0, length]],
                       atom='O 0 0 0; X-H 3 0 0', unit='Bohr', verbose=0)
        cell_s = gto.M(a=[[length, 0, 0], [0, length, 0], [0, 0, length]],
                       atom='O 7 7 7', unit='Bohr', verbose=0)
        s_center = sscs.build_soft_sphere_cavity(
            cell_c, mesh=mesh, alpha=1.0, delta=delta, radii_bohr=[r0, 0.0])
        s_shifted = sscs.build_soft_sphere_cavity(
            cell_s, mesh=mesh, alpha=1.0, delta=delta, radii_bohr=[r0])

        gv1 = lpb_helper.get_rfft_gvectors(cell_c.lattice_vectors(), mesh)
        surf_c, vol_c = sscs.quantum_surface_and_volume(s_center, gv1, cell_c.vol)
        surf_s, vol_s = sscs.quantum_surface_and_volume(s_shifted, gv1, cell_s.vol)

        surf_exact = 4.0 * cp.pi * r0**2 + 2.0 * cp.pi * delta**2
        vol_exact = (4.0 / 3.0) * cp.pi * r0**3 + 2.0 * cp.pi * r0 * delta**2

        self.assertAlmostEqual(surf_c, surf_exact, delta=1e-5)
        self.assertAlmostEqual(vol_c, vol_exact, delta=1e-7)
        self.assertAlmostEqual(surf_c, surf_s, delta=1e-6)
        self.assertAlmostEqual(vol_c, vol_s, delta=1e-9)

    def test_sscs_vacuum_degeneracy(self):
        cell = gto.M(a=[[10.0, 0, 0], [0, 10.0, 0], [0, 0, 10.0]],
                     atom='O 0 0 0; H 1.8 0 0', unit='Bohr', spin=1, verbose=0)
        mesh = (25, 25, 25)
        gv1 = lpb_helper.get_rfft_gvectors(cell.lattice_vectors(), mesh)
        coords = cp.asarray(cell.get_uniform_grids(mesh)).reshape(*mesh, 3)
        cavity = sscs.build_soft_sphere_cavity(cell, mesh=mesh)

        r1 = cp.linalg.norm(coords - cp.asarray([0.0, 0.0, 0.0]), axis=-1)
        r2 = cp.linalg.norm(coords - cp.asarray([1.8, 0.0, 0.0]), axis=-1)
        rho = cp.exp(-2.0 * r1**2) - cp.exp(-2.0 * r2**2)
        rho = rho - cp.mean(rho)

        e_solv, v_solv, _, info = sscs.evaluate_sscs(
            rho, cavity, gv1, cell.vol, eps_bulk=1.0,
            gamma_eff=0.0, pressure=0.0, tol=1e-13)
        self.assertTrue(info['converged'])
        self.assertAlmostEqual(e_solv, 0.0, delta=1e-14)
        cp.testing.assert_allclose(v_solv, 0.0, atol=1e-13)

    def test_sscs_variational_potential(self):
        cell = gto.M(a=[[10.0, 0, 0], [0, 10.0, 0], [0, 0, 10.0]],
                     atom='O 0 0 0; H 1.8 0 0', unit='Bohr', spin=1, verbose=0)
        vol = cell.vol
        mesh = (25, 25, 25)
        gv1 = lpb_helper.get_rfft_gvectors(cell.lattice_vectors(), mesh)
        coords = cp.asarray(cell.get_uniform_grids(mesh)).reshape(*mesh, 3)
        cavity = sscs.build_soft_sphere_cavity(cell, mesh=mesh)

        r1 = cp.linalg.norm(coords - cp.asarray([0.0, 0.0, 0.0]), axis=-1)
        r2 = cp.linalg.norm(coords - cp.asarray([1.8, 0.0, 0.0]), axis=-1)
        rho_ion = cp.exp(-2.0 * r1**2)
        n_elec = cp.exp(-1.4 * r2**2)
        n_base = n_elec * (cp.sum(rho_ion) / cp.sum(n_elec))

        rng = cp.random.RandomState(7)
        dn = rng.standard_normal(mesh)
        dn = dn - cp.mean(dn)
        dv = vol / (mesh[0] * mesh[1] * mesh[2])

        _, v_solv, _, _ = sscs.evaluate_sscs(
            rho_ion - n_base, cavity, gv1, vol,
            gamma_eff=3.2e-5, tol=1e-13)

        step = 1e-4
        ep, _, _, _ = sscs.evaluate_sscs(
            rho_ion - (n_base + step * dn), cavity, gv1, vol,
            gamma_eff=3.2e-5, tol=1e-13)
        em, _, _, _ = sscs.evaluate_sscs(
            rho_ion - (n_base - step * dn), cavity, gv1, vol,
            gamma_eff=3.2e-5, tol=1e-13)

        analytic = float(cp.sum(v_solv * dn)) * dv
        fd = (ep - em) / (2.0 * step)
        self.assertAlmostEqual(fd, analytic, delta=1e-10)


if __name__ == '__main__':
    print('Full test for charge-neutral periodic SSCS solvation model.')
    unittest.main()
