# Copyright 2021-2024 The PySCF Developers. All Rights Reserved.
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
import pyscf
from gpu4pyscf.dft import rks
from gpu4pyscf.dft.numint import XCAOContractionEmulationMode
from gpu4pyscf.lib.multi_gpu import num_devices


def setUpModule():
    global mol

    atom = '''
    O  0.0000  0.7375 -0.0528
    O  0.0000 -0.7375 -0.1528
    H  0.8190  0.8170  0.4220
    H -0.8190 -0.8170  1.4220
    '''
    basis = 'def2-tzvp'

    mol = pyscf.M(atom=atom, basis=basis, max_memory=32000,
                  output='/dev/null', verbose=1)


def tearDownModule():
    global mol
    mol.stdout.close()
    del mol


def run_energy_and_grad(mol, xc, emulation_mode, density_fitting=False):
    mf = rks.RKS(mol, xc = xc)
    mf.grids.atom_grid = (99, 590)
    mf.nlcgrids.atom_grid = (50, 194)
    mf.conv_tol = 1e-10
    mf.direct_scf_tol = 1e-14
    if density_fitting:
        mf = mf.density_fit(auxbasis='def2-universal-jkfit')
    mf._xc_ao_contraction_emulation_mode = emulation_mode
    e_tot = mf.kernel()
    assert mf.converged

    grad_obj = mf.Gradients()
    grad_obj.grid_response = True
    grad = grad_obj.kernel()
    return e_tot, grad, mf.cycles


class KnownValues(unittest.TestCase):
    def _check_emulation(self, ref, mol_in, xc, density_fitting):
        e_ref = ref['energy']
        g_ref = ref['gradient']
        cyc_ref = ref['cycles']
        for mode in (
            XCAOContractionEmulationMode.OZAKI2_AGGRESSIVE,
            XCAOContractionEmulationMode.OZAKI2_CONSERVATIVE,
        ):
            e_emul, g_emul, cyc_emul = run_energy_and_grad(
                mol_in, xc, mode,
                density_fitting=density_fitting,
            )
            self.assertLess(abs(e_emul - e_ref), 1e-10)
            self.assertLessEqual(abs(cyc_emul - cyc_ref), 2)
            self.assertLess(np.max(np.abs(g_emul - g_ref)), 1e-6)

    @unittest.skipIf(num_devices > 1, '')
    def test_gga_wb97x_rks(self):
        ref = {
            'energy': -151.4174551291986859,
            'cycles': 13,
            'gradient': np.array([
                [ 0.0011352434008896,  0.0440238409950275,  0.0224071861290112],
                [ 0.0506219288537726, -0.0475906871782268, -0.0940732887176623],
                [-0.0141529326144179, -0.0088024844714307, -0.0052236855640391],
                [-0.0376042396403385,  0.0123693306543727,  0.0768897881527726],
            ]),
        }
        self._check_emulation(ref, mol, 'wB97X', density_fitting=False)

    def test_gga_wb97x_rks_df(self):
        ref = {
            'energy': -151.4175314720754955,
            'cycles': 13,
            'gradient': np.array([
                [ 0.0011173236842368,  0.0440358429461121,  0.0223982493038697],
                [ 0.0506245912957717, -0.0476014774145135, -0.0940749394544678],
                [-0.0141400501863571, -0.0088071190913466, -0.0052127073564079],
                [-0.0376018647936514,  0.0123727535597625,  0.0768893975069911],
            ]),
        }
        self._check_emulation(ref, mol, 'wB97X', density_fitting=True)

    @unittest.skipIf(num_devices > 1, '')
    def test_mgga_wb97mv_rks(self):
        ref = {
            'energy': -151.4146554640952900,
            'cycles': 13,
            'gradient': np.array([
                [ 0.0031892409496785,  0.0392315252121360,  0.0227454336646071],
                [ 0.0493046534610616, -0.0427215452374732, -0.0917001983893735],
                [-0.0157827537530291, -0.0085795226810351, -0.0061621903749112],
                [-0.0367111406576871,  0.0120695427064944,  0.0751169550996331],
            ]),
        }
        self._check_emulation(ref, mol, 'wB97M-V', density_fitting=False)

    def test_mgga_wb97mv_rks_df(self):
        ref = {
            'energy': -151.4147240791673426,
            'cycles': 13,
            'gradient': np.array([
                [ 0.0031718682314474,  0.0392427984353336,  0.0227347289562327],
                [ 0.0493063563848412, -0.0427305753619454, -0.0917003817215869],
                [-0.0157692922630113, -0.0085836194463361, -0.0061509626738749],
                [-0.0367089323532712,  0.0120713963729472,  0.0751166154392289],
            ]),
        }
        self._check_emulation(ref, mol, 'wB97M-V', density_fitting=True)

    def test_gga_wb97x_uks(self):
        raise
    def test_gga_wb97x_uks_df(self):
        raise
    def test_mgga_wb97mv_uks(self):
        raise
    def test_mgga_wb97mv_uks_df(self):
        raise

if __name__ == '__main__':
    print("Full Tests for XC AO Contraction Emulation")
    unittest.main()
