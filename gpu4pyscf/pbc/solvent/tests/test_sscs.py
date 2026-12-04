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
import numpy as np
import cupy as cp
from gpu4pyscf.pbc.solvent import sscs

XP = cp if cp.cuda.is_available() else np


def _to_numpy(arr):
    return arr.get() if isinstance(arr, cp.ndarray) else np.asarray(arr)


class KnownValues(unittest.TestCase):
    def test_soft_sphere_cavity_volume_and_shift(self):
        length = 16.0
        a = np.diag([length, length, length])
        mesh = (63, 63, 63)
        r0 = 3.5
        delta = 0.5

        s_center = sscs.build_soft_sphere_cavity(
            a, [[0.0, 0.0, 0.0]], mesh=mesh, alpha=1.0, delta=delta,
            radii_bohr=[r0], xp=XP)
        s_shifted = sscs.build_soft_sphere_cavity(
            a, [[8.0, 8.0, 8.0]], mesh=mesh, alpha=1.0, delta=delta,
            radii_bohr=[r0], xp=XP)

        dv = length**3 / np.prod(mesh)
        vol_center = float(XP.sum(1.0 - s_center)) * dv
        vol_shifted = float(XP.sum(1.0 - s_shifted)) * dv
        vol_exact = (4.0 / 3.0) * np.pi * r0**3 + 2.0 * np.pi * r0 * delta**2

        self.assertGreaterEqual(float(XP.min(s_center)), 0.0)
        self.assertLessEqual(float(XP.max(s_center)), 1.0)
        self.assertAlmostEqual(vol_center, vol_exact, delta=1e-7)
        self.assertAlmostEqual(vol_center, vol_shifted, delta=1e-11)

    def test_operator_adjoint_symmetry(self):
        a = np.array([[9.0, 1.5, 0.0],
                      [0.0, 8.5, 1.0],
                      [0.0, 0.0, 10.0]])
        mesh = (24, 25, 28)
        gv1 = sscs.get_rfft_gvectors(a, mesh, xp=XP)
        s = sscs.build_soft_sphere_cavity(
            a, [[4.5, 4.2, 5.0], [5.8, 4.2, 5.0]], atom_symbols=['O', 'H'],
            mesh=mesh, xp=XP)
        eps = sscs.dielectric_permittivity(s, eps_bulk=78.3)

        rng = np.random.default_rng(42)
        u = XP.asarray(rng.standard_normal(mesh))
        v = XP.asarray(rng.standard_normal(mesh))
        au = sscs.apply_generalized_poisson(u, eps, gv1)
        av = sscs.apply_generalized_poisson(v, eps, gv1)

        lhs = float(XP.sum(u * av))
        rhs = float(XP.sum(au * v))
        self.assertLess(abs(lhs - rhs) / abs(lhs), 1e-14)

    def test_vacuum_limit_and_neutrality(self):
        a = np.diag([10.0, 10.0, 10.0])
        vol = 1000.0
        mesh = (27, 27, 27)
        gv1 = sscs.get_rfft_gvectors(a, mesh, xp=XP)
        coords = sscs.uniform_grid_coords(a, mesh, xp=XP)

        r1 = XP.linalg.norm(coords - XP.asarray([-0.8, 0.0, 0.0]), axis=-1)
        r2 = XP.linalg.norm(coords - XP.asarray([0.8, 0.0, 0.0]), axis=-1)
        rho = XP.exp(-2.0 * r1**2) - XP.exp(-2.0 * r2**2)
        rho = rho - XP.mean(rho)

        eps_vac = XP.ones(mesh, dtype=np.float64)
        dg_el, v_solv, phi, info = sscs.electrostatic_solvation_energy(
            rho, eps_vac, gv1, cell_vol=vol, tol=1e-13)
        phi_vac = sscs.solve_vacuum_poisson(rho, gv1, cell_vol=vol)

        self.assertTrue(info['converged'])
        self.assertAlmostEqual(dg_el, 0.0, delta=1e-14)
        self.assertAlmostEqual(float(XP.mean(phi)), 0.0, delta=1e-14)
        np.testing.assert_allclose(_to_numpy(phi), _to_numpy(phi_vac), atol=1e-13)
        np.testing.assert_allclose(_to_numpy(v_solv), 0.0, atol=1e-13)

        with self.assertRaises(ValueError):
            sscs.solve_generalized_poisson(rho + 0.05, eps_vac, gv1, cell_vol=vol)

    def test_1d_smooth_dielectric_analytic(self):
        lz = 12.0
        a = np.diag([4.0, 4.0, lz])
        vol = float(np.linalg.det(a))
        mesh = (7, 7, 45)
        gv1 = sscs.get_rfft_gvectors(a, mesh, xp=XP)
        z = sscs.uniform_grid_coords(a, mesh, xp=XP)[..., 2]

        k = 2.0 * np.pi / lz
        eps0, eps1 = 40.0, 38.0
        eps = eps0 + eps1 * XP.cos(k * z)
        phi_exact = XP.cos(k * z) + 0.5 * XP.sin(2.0 * k * z)

        dphi = -k * XP.sin(k * z) + k * XP.cos(2.0 * k * z)
        d2phi = -k**2 * XP.cos(k * z) - 2.0 * k**2 * XP.sin(2.0 * k * z)
        deps = -eps1 * k * XP.sin(k * z)
        rho = -(deps * dphi + eps * d2phi) / (4.0 * np.pi)

        phi, info = sscs.solve_generalized_poisson(
            rho, eps, gv1, cell_vol=vol, tol=1e-13)

        self.assertTrue(info['converged'])
        np.testing.assert_allclose(_to_numpy(phi), _to_numpy(phi_exact), atol=1e-11)


if __name__ == '__main__':
    print('Full test for periodic SSCS M1 generalized Poisson solver.')
    unittest.main()
