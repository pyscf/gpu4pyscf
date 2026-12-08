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
from gpu4pyscf.pbc import dft
from gpu4pyscf.pbc.solvent import PCM, sscs
from gpu4pyscf.pbc.solvent._attach_solvent import SCFWithSolvent


def make_cell():
    return gto.M(a=[[8., 0, 0], [0, 8., 0], [0, 0, 8.]],
                 atom='H -0.7 0.1 0.2; H 0.7 0.1 0.2', unit='Bohr',
                 basis='gth-szv', pseudo='gth-pade', mesh=[51]*3,
                 precision=1e-10, verbose=0)


class KnownValues(unittest.TestCase):
    def test_gth_source(self):
        cell = make_cell()
        mesh = (51, 51, 51)
        rho = sscs.build_gth_charge(cell, mesh)
        self.assertAlmostEqual(float(rho.sum()) * cell.vol / rho.size, 2., delta=1e-12)
        # Independent analytic low-frequency coefficient, including phase.
        g = cp.asarray(cell.reciprocal_vectors()[0])
        ref = 0j
        for ia in range(cell.natm):
            rloc = cell._pseudo[cell.atom_symbol(ia)][1]
            ref += cell.atom_charge(ia) * cp.exp(
                -0.5 * rloc**2 * cp.dot(g, g)
                -1j * cp.dot(g, cp.asarray(cell.atom_coord(ia))))
        coeff = cp.fft.rfftn(rho)[1, 0, 0] * cell.vol / rho.size
        cp.testing.assert_allclose(coeff, ref, atol=1e-12)
        with self.assertRaises(ValueError):
            sscs.build_gth_charge(cell, (50, 51, 51))

    def test_energy_fock_and_df_order(self):
        cell = make_cell()
        for kmesh in (None, [2, 1, 1]):
            base = (dft.RKS(cell) if kmesh is None else
                    dft.KRKS(cell, cell.make_kpts(kmesh)))
            base.xc = 'lda,vwn'
            for mf in (base.PCM(), base.density_fit().PCM(), base.PCM().density_fit()):
                self.assertIsInstance(mf, SCFWithSolvent)
                self.assertIsInstance(mf.with_solvent, sscs.SSCS)
                self.assertIsNot(mf.PCM().with_solvent, mf.with_solvent)
                self.assertEqual(mf.PCM().__class__.__mro__.count(SCFWithSolvent), 1)
                vacuum = mf.undo_solvent()
                self.assertFalse(hasattr(vacuum, 'with_solvent'))
                self.assertIsNot(vacuum.scf_summary, mf.scf_summary)
                self.assertNotIn('e_solvent', vacuum.scf_summary)
                dm = vacuum.get_init_guess(key='1e')
                h = vacuum.get_hcore()
                vv = vacuum.get_veff(dm=dm)
                ev = vacuum.energy_elec(dm, h, vv)[0]
                mf.with_solvent.eps = 1.
                v = mf.get_veff(dm=dm)
                cp.testing.assert_allclose(v, vv, atol=1e-10)
                self.assertAlmostEqual(mf.energy_elec(dm, h, v)[0], ev, delta=1e-10)
                mf.with_solvent.eps = 20.
                v = mf.get_veff(dm=dm)
                cp.testing.assert_allclose(v, vv + v.v_solvent, atol=1e-10)
                cp.testing.assert_allclose(mf.get_fock(h1e=h, vhf=v, dm=dm),
                                           h + vv + v.v_solvent, atol=1e-10)
                self.assertAlmostEqual(mf.energy_elec(dm, h, v)[0] - ev,
                                       v.e_solvent, delta=1e-10)
                cp.testing.assert_allclose(v.ecoul, vv.ecoul, atol=1e-10)
                v_inc = mf.get_veff(dm=dm, dm_last=dm, vhf_last=v)
                cp.testing.assert_allclose(v_inc, v, atol=1e-10)
                with self.assertRaises(NotImplementedError):
                    mf.nuc_grad_method()
                copied = mf.copy().reset()
                self.assertIsNot(copied.with_solvent, mf.with_solvent)
                self.assertIsNone(copied.with_solvent.e)
                self.assertIsNotNone(mf.with_solvent.e)

    def test_dm_derivative(self):
        cell = make_cell()
        mf = dft.KRKS(cell, cell.make_kpts([2, 1, 1])).density_fit()
        dm = mf.get_init_guess(key='1e')
        overlap = mf.get_ovlp()
        sol = PCM(cell)
        sol.tol = 1e-13
        _, v = sol.kernel(dm, mf.kpts)
        rng = cp.random.RandomState(7)
        dd = rng.standard_normal(dm.shape) + 1j*rng.standard_normal(dm.shape)
        dd = (dd + dd.conj().transpose(0, 2, 1)) * 0.5
        # A fixed-particle-number direction in each Bloch block.
        for k in range(len(dd)):
            dd[k] -= (cp.einsum('ij,ji->', dd[k], overlap[k]).real / cell.nao
                      * cp.linalg.inv(overlap[k]))
        step = 1e-4
        ep = sol.kernel(dm + step*dd, mf.kpts)[0]
        em = sol.kernel(dm - step*dd, mf.kpts)[0]
        analytic = float(cp.einsum('kij,kji->', v, dd).real) / len(dd)
        self.assertAlmostEqual((ep-em)/(2*step), analytic, delta=1e-8)

    def test_real_dm_general_k(self):
        cell = make_cell()
        cell.atom = 'O 0.2 0.3 -0.1; H 0.2 -1.13 1.01; H 0.2 1.73 1.01'
        cell.build()
        mf = dft.KRKS(cell, cell.make_kpts([3, 1, 1]))
        overlap = mf.get_ovlp()
        dm = cp.tile(cp.eye(cell.nao), (3, 1, 1))
        dm *= cell.nelectron / float(cp.einsum('kij,kji->', dm, overlap).real / 3)
        sol = PCM(cell)
        sol.tol = 1e-13
        e_real, v_real = sol.kernel(dm, mf.kpts)
        e_complex, v_complex = sol.kernel(dm.astype(cp.complex128), mf.kpts)
        self.assertAlmostEqual(e_real, e_complex, delta=1e-11)
        cp.testing.assert_allclose(v_real, v_complex, atol=1e-10)
        self.assertGreater(float(cp.max(cp.abs(v_real.imag))), 1e-8)
        rng = cp.random.RandomState(18)
        x = rng.standard_normal(dm.shape)
        dd = 1j * (x - x.transpose(0, 2, 1))
        # Keep the perturbation purely imaginary Hermitian and Tr(S dD)=0.
        direction = 1j * overlap.imag
        denom = cp.einsum('kij,kji->', direction, overlap).real
        dd -= cp.einsum('kij,kji->', dd, overlap).real / denom * direction
        step = 1e-4
        ep = sol.kernel(dm + step*dd, mf.kpts)[0]
        em = sol.kernel(dm - step*dd, mf.kpts)[0]
        analytic = float(cp.einsum('kij,kji->', v_real, dd).real) / 3
        self.assertAlmostEqual((ep-em)/(2*step), analytic, delta=1e-8)

    def test_copy_and_mixin_state(self):
        cell = make_cell()
        mf = dft.RKS(cell).PCM()
        mesh = [51, 51, 51]
        mf.with_solvent.mesh = mesh
        mesh[0] = 53
        self.assertEqual(mf.with_solvent.mesh, (51, 51, 51))
        for other in (mf.copy(), mf.multigrid_numint(), mf.smearing(sigma=0.01)):
            self.assertIsNot(other.with_solvent, mf.with_solvent)
            other.with_solvent.eps = 2.
            self.assertEqual(mf.with_solvent.eps, sscs.DEFAULT_EPS_BULK)
        with self.assertRaises(NotImplementedError):
            dft.RKS(cell).newton().PCM()

    def test_gdf_scf_orders(self):
        cell = make_cell()
        for kmesh in (None, [2, 1, 1]):
            base = (dft.RKS(cell) if kmesh is None else
                    dft.KRKS(cell, cell.make_kpts(kmesh)))
            energies = []
            for mf in (base.density_fit().PCM(), base.PCM().density_fit()):
                mf.init_guess = '1e'
                mf.conv_tol = 1e-9
                energies.append(mf.kernel())
                self.assertTrue(mf.converged)
                self.assertLess(abs(mf.with_solvent.info['q_net']), 1e-6)
            self.assertAlmostEqual(*energies, delta=1e-9)

    def test_scf_and_guards(self):
        cell = make_cell()
        mf = dft.RKS(cell).PCM()
        mf.init_guess = '1e'
        mf.conv_tol = 1e-9
        mf.kernel()
        self.assertTrue(mf.converged)
        self.assertIn('e_solvent', mf.scf_summary)
        with self.assertRaises(NotImplementedError):
            dft.UKS(cell).PCM()
        with self.assertRaises(NotImplementedError):
            PCM(cell, method='SCCS')
        with self.assertRaises(ValueError):
            mf.with_solvent.kernel(mf.make_rdm1() * 0.9, mf.kpt)
        charged = cell.copy()
        charged.charge = 1
        with self.assertRaises(NotImplementedError):
            PCM(charged)
        ae = cell.copy()
        ae._pseudo = {}
        with self.assertRaises(NotImplementedError):
            PCM(ae)


if __name__ == '__main__':
    unittest.main()
