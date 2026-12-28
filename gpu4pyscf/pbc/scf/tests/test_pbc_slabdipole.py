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
from unittest import mock
import numpy as np
import cupy as cp
from pyscf.lib.parameters import BOHR
from pyscf.pbc import gto, dft as cpu_dft
from pyscf.pbc.scf import addons as cpu_addons
from gpu4pyscf.pbc import dft
from gpu4pyscf.pbc.scf.slabdipole import slab_dipole_correction

cpu_correction = getattr(cpu_addons, 'slab_dipole_correction', None)

def make_cell(polar=True):
    return gto.M(
        a=np.diag([4., 4., 12.]),
        atom='F 2 2 5.00; H 2 2 5.92' if polar else 'H 2 2 5.6; H 2 2 6.4',
        basis='gth-szv', pseudo='gth-pade', mesh=[21, 21, 65],
        precision=1e-9, verbose=0)


@unittest.skipIf(cpu_correction is None,
                 'PySCF does not provide slab_dipole_correction')
class KnownValues(unittest.TestCase):
    def test_pyscf_potential_and_energy(self):
        cell = make_cell()
        kpts = cell.make_kpts([3, 1, 1])
        center = 5.46 / BOHR
        cut = center + cell.lattice_vectors()[2, 2]/2
        for name in ('KRKS', 'KUKS'):
            for becke in (False, True):
                with self.subTest(name=name, becke=becke):
                    ref = getattr(cpu_dft, name)(cell, kpts, xc='pbe')
                    mf = getattr(dft, name)(cell, kpts, xc='pbe')
                    ref.grids = cpu_dft.UniformGrids(cell)
                    if becke:
                        ref.grids = cpu_dft.BeckeGrids(cell).set(level=1).build()
                        mf.grids = dft.BeckeGrids(cell)
                        mf.grids.coords = cp.asarray(ref.grids.coords)
                        mf.grids.weights = cp.asarray(ref.grids.weights)
                    dm = ref.get_init_guess()
                    if name == 'KUKS':
                        dm[0] *= 1.1
                        dm[1] *= .9
                    dm_gpu = cp.asarray(dm)
                    v0_ref, v0 = ref.get_veff(dm=dm), mf.get_veff(dm=dm_gpu)
                    cpu_correction(ref, slab_center=center)
                    self.assertIs(slab_dipole_correction(mf, cut=cut), mf)
                    self.assertEqual(mf.__class__.__name__,
                                     f'Dipole{name}')
                    vref, v = ref.get_veff(dm=dm), mf.get_veff(dm=dm_gpu)
                    np.testing.assert_allclose((v-v0).get(), vref-v0_ref, atol=2e-9)
                    self.assertAlmostEqual(v.edip, vref.exc-v0_ref.exc, delta=2e-10)
                    self.assertAlmostEqual(v.ecoul, v0.ecoul, delta=1e-12)
                    h1 = mf.get_hcore()
                    de = mf.energy_elec(dm_gpu, h1, v)[0] - mf.energy_elec(dm_gpu, h1, v0)[0]
                    self.assertAlmostEqual(de, v.edip, delta=1e-12)

    def test_self_consistent_pyscf(self):
        for name in ('KRKS', 'KUKS'):
            with self.subTest(name=name):
                cell = make_cell()
                ref = getattr(cpu_dft, name)(cell, xc='pbe')
                ref.grids = cpu_dft.UniformGrids(cell)
                mf = slab_dipole_correction(getattr(dft, name)(cell, xc='pbe'))
                dm = ref.get_init_guess()
                mf.get_veff(dm=cp.asarray(dm))
                cut = mf.dipole_cut
                length = cell.lattice_vectors()[2, 2]
                center = (cut + length/2) % length
                mf.kernel(dm0=cp.asarray(dm))
                self.assertTrue(mf.converged)
                self.assertEqual(mf.dipole_cut, cut)

                dm_gpu = mf.make_rdm1()
                plain = getattr(dft, name)(cell, xc='pbe')
                v0 = plain.get_veff(dm=dm_gpu)
                v = mf.get_veff(dm=dm_gpu)

                dm_cpu = dm_gpu.get()
                v0_ref = ref.get_veff(dm=dm_cpu)
                cpu_correction(ref, slab_center=center)
                vref = ref.get_veff(dm=dm_cpu)

                np.testing.assert_allclose((v-v0).get(), vref-v0_ref, atol=2e-8)
                self.assertAlmostEqual(v.edip, vref.exc-v0_ref.exc, delta=2e-10)
                self.assertGreater(v.edip, 1e-5)

    def test_multigrid(self):
        cell = make_cell()
        kpts = cell.make_kpts([2, 1, 1])
        mf = dft.KUKS(cell, kpts, xc='pbe').multigrid_numint(mesh=[23, 23, 69])
        ref = cpu_dft.KUKS(cell, kpts, xc='pbe')
        ref.grids = cpu_dft.UniformGrids(cell).set(mesh=mf._numint.mesh)
        dm = ref.get_init_guess()
        dm_gpu = cp.asarray(dm)
        v0, v0_ref = mf.get_veff(dm=dm_gpu), ref.get_veff(dm=dm)
        slab_dipole_correction(mf, cut=10. + cell.lattice_vectors()[2, 2]/2)
        cpu_correction(ref, slab_center=10.)
        v, vref = mf.get_veff(dm=dm_gpu), ref.get_veff(dm=dm)
        np.testing.assert_allclose((v-v0).get(), vref-v0_ref, atol=2e-9)
        self.assertAlmostEqual(v.edip, vref.exc-v0_ref.exc, delta=2e-10)

    def test_periodic_vacuum_and_reset(self):
        cell = make_cell()
        coords = cell.atom_coords()
        coords[:, 2] -= 5.5 / BOHR
        coords[:, 2] %= cell.lattice_vectors()[2, 2]
        cell.set_geom_(coords, unit='Bohr')
        mf = slab_dipole_correction(dft.KRKS(cell))
        dm = mf.get_init_guess()
        mf.get_veff(dm=dm)
        length = cell.lattice_vectors()[2, 2]
        cut = mf.dipole_cut
        self.assertLess(abs(cut-length/2), length/8)
        ref = cpu_dft.KRKS(cell)
        ref.grids = cpu_dft.UniformGrids(cell)
        cpu_correction(ref, slab_center=(cut + length/2) % length)
        np.testing.assert_allclose(mf.get_veff(dm=dm).get(),
                                   ref.get_veff(dm=dm.get()), atol=2e-8)
        self.assertIsNotNone(mf.dipole_offset)
        mf.reset()
        self.assertIsNone(mf.dipole_cut)
        self.assertIsNone(mf.dipole_z0)
        self.assertIsNone(mf.dipole_offset)

    def test_nonpolar(self):
        cell = make_cell(polar=False)
        mf = dft.KRKS(cell, xc='pbe')
        dm = mf.get_init_guess()
        slab_dipole_correction(mf)
        self.assertLess(mf.get_veff(dm=dm).edip, 1e-10)

    @mock.patch('gpu4pyscf.pbc.scf.hf.ALLOWED_FFT_MESH_SIZE', 0)
    def test_scf_2d_vs_3d(self):
        for length, nz in ((60., 429), (80., 573)):
            with self.subTest(length=length):
                cell_2d = gto.M(
                    a=np.diag([7., 8., length]), unit='Bohr', dimension=2,
                    atom='F 2.1 2.8 0.; H 2.8 3.3 1.7',
                    basis='gth-szv', pseudo='gth-pade',
                    mesh=[49, 55, nz], precision=1e-10, verbose=0)
                cell_3d = cell_2d.copy()
                cell_3d.dimension = 3
                cell_3d.build()
                kpts = cell_2d.make_kpts([2, 1, 1])
                mf_2d = dft.KRKS(cell_2d, kpts, xc='pbe')
                mf_3d = slab_dipole_correction(
                    dft.KRKS(cell_3d, kpts, xc='pbe'),
                    cut=length/2, width=1.)

                dm0 = mf_2d.get_init_guess()
                energy_2d = mf_2d.kernel(dm0=dm0.copy())
                energy_3d = mf_3d.kernel(dm0=dm0.copy())
                self.assertTrue(mf_2d.converged, '2D SCF did not converge')
                self.assertTrue(mf_3d.converged, '3D SCF did not converge')
                self.assertAlmostEqual(energy_2d, energy_3d, delta=1e-6)
                cp.testing.assert_allclose(
                    mf_2d.make_rdm1(), mf_3d.make_rdm1(), atol=1e-5, rtol=0)

    def test_energy_derivative(self):
        cell = make_cell()
        mf = dft.KUKS(cell, cell.make_kpts([3, 1, 1]), xc='lda,vwn')
        dm = mf.get_init_guess()
        rng = np.random.default_rng(12)
        ddm = cp.asarray(rng.random(dm.shape) + 1j*rng.random(dm.shape))
        ddm = (ddm + ddm.swapaxes(-1, -2).conj()) * .01
        v0 = mf.get_veff(dm=dm)
        length = cell.lattice_vectors()[2, 2]
        for width in (0., .02*length):
            with self.subTest(width=width):
                slab_dipole_correction(mf, cut=.9*length, width=width)
                v = mf.get_veff(dm=dm)
                h = 1e-4
                ep = mf.get_veff(dm=dm+h*ddm).edip
                em = mf.get_veff(dm=dm-h*ddm).edip
                derivative = cp.einsum('skij,skji->', v-v0, ddm).real / len(mf.kpts)
                self.assertAlmostEqual((ep-em)/(2*h), float(derivative), delta=1e-9)

    def test_automatic_reference(self):
        cell = make_cell()
        length = cell.lattice_vectors()[2, 2]
        cut = .9 * length
        for becke in (False, True):
            for width in (0., .02*length):
                with self.subTest(becke=becke, width=width):
                    mf = dft.KRKS(cell, cell.make_kpts([3, 1, 1]), xc='lda,vwn')
                    if becke:
                        mf.grids = dft.BeckeGrids(cell).set(level=1)
                    dm = mf.get_init_guess()
                    slab_dipole_correction(mf, cut=cut, width=width)
                    # The automatic reference needs neither grid averages nor S.
                    with mock.patch.object(mf, 'get_ovlp',
                                           side_effect=AssertionError('unexpected overlap')):
                        v = mf.get_veff(dm=dm)
                    self.assertAlmostEqual(mf.dipole_z0, (cut+length/2) % length)
                    self.assertEqual(mf.dipole_offset, 0.)
                    self.assertEqual(v.dipole_offset, 0.)
                    self.assertFalse(hasattr(mf, 'z0'))
                    mf.reset()
                    self.assertIsNone(mf.dipole_z0)
                    self.assertIsNone(mf.dipole_offset)


if __name__ == '__main__':
    print("Full test for slab dipole correction.")
    unittest.main()
