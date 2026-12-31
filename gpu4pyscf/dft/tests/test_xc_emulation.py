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
from gpu4pyscf.dft import rks, uks
from gpu4pyscf.lib.multi_gpu import num_devices


def setUpModule():
    global mol_dz, mol_tz, mol_unrestricted_dz, mol_unrestricted_tz

    atom = '''
    O  0.0000  0.7375 -0.0528
    O  0.0000 -0.7375 -0.1528
    H  0.8190  0.8170  0.4220
    H -0.8190 -0.8170  1.4220
    '''
    mol_dz = pyscf.M(atom=atom, basis='def2-svp', max_memory=32000,
                     output='/dev/null', verbose=1)
    mol_tz = pyscf.M(atom=atom, basis='def2-tzvp', max_memory=32000,
                     output='/dev/null', verbose=1)

    atom_unrestricted = '''
        C     0.000000    0.000000    0.000000
        H     1.090000    0.000000    0.000000
        H    -0.845000    0.943190    0.000000
        H    -0.545000   -0.943190    0.000000
    '''
    mol_unrestricted_dz = pyscf.M(atom=atom_unrestricted, basis='def2-svp', charge=0, spin=1,
                                  max_memory=32000, output='/dev/null', verbose=1)
    mol_unrestricted_tz = pyscf.M(atom=atom_unrestricted, basis='def2-tzvp', charge=0, spin=1,
                                  max_memory=32000, output='/dev/null', verbose=1)


def tearDownModule():
    global mol_dz, mol_tz, mol_unrestricted_dz, mol_unrestricted_tz
    for m in (mol_dz, mol_tz, mol_unrestricted_dz, mol_unrestricted_tz):
        m.stdout.close()
    del mol_dz, mol_tz, mol_unrestricted_dz, mol_unrestricted_tz


def run_energy_and_grad(mol, xc, restricted=True, density_fitting=False):
    if restricted:
        mf = rks.RKS(mol, xc = xc)
    else:
        mf = uks.UKS(mol, xc = xc)
    mf.grids.atom_grid = (99, 590)
    mf.nlcgrids.atom_grid = (50, 194)
    mf.conv_tol = 1e-10
    mf.direct_scf_tol = 1e-14
    if density_fitting:
        mf = mf.density_fit(auxbasis='def2-universal-jkfit')
    mf._numint.mixed_precision = True
    e_tot = mf.kernel()
    assert mf.converged

    grad_obj = mf.Gradients()
    grad_obj.grid_response = True
    grad = grad_obj.kernel()
    return e_tot, grad, mf.cycles


class KnownValues(unittest.TestCase):
    def _check_emulation(self, ref, mol_in, xc, restricted=True, density_fitting=False):
        e_ref = ref['energy']
        g_ref = ref['gradient']
        cyc_ref = ref['cycles']
        e_emul, g_emul, cyc_emul = run_energy_and_grad(
            mol_in, xc, restricted=restricted, density_fitting=density_fitting,
        )
        self.assertLess(abs(e_emul - e_ref), 1e-10)
        self.assertLessEqual(abs(cyc_emul - cyc_ref), 2)
        self.assertLess(np.max(np.abs(g_emul - g_ref)), 1e-6)

    @unittest.skipIf(num_devices > 1, '')
    def test_xc_emulation_gga_rks(self):
        ref = {
            'energy': -151.1420797105525935,
            'cycles': 12,
            'gradient': np.array([
                [ 0.0143163072016554,  0.0372517690347038,  0.0349271017994202],
                [ 0.0407906813653519, -0.0460029071259171, -0.0772169808807701],
                [-0.0282408578181972, -0.0082300368703687, -0.0137207227020619],
                [-0.0268661307488328,  0.0169811749616019,  0.0560106017834117],
            ]),
        }
        self._check_emulation(ref, mol_dz, 'PBE', density_fitting=False)

    def test_xc_emulation_gga_rks_df(self):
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
        self._check_emulation(ref, mol_tz, 'wB97X', density_fitting=True)

    @unittest.skipIf(num_devices > 1, '')
    def test_xc_emulation_mgga_rks(self):
        ref = {
            'energy': -151.2058290846513557,
            'cycles': 12,
            'gradient': np.array([
                [ 0.0067666582738479,  0.0395644879778878,  0.0301159308975476],
                [ 0.0439700446393659, -0.0478212434475811, -0.0828398296950705],
                [-0.0207210558133477, -0.0079878466622736, -0.0093536810017096],
                [-0.0300156470998630,  0.0162446021318602,  0.0620775797992912],
            ]),
        }
        self._check_emulation(ref, mol_dz, 'r2scan', density_fitting=False)

    def test_xc_emulation_mgga_rks_df(self):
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
        self._check_emulation(ref, mol_tz, 'wB97M-V', density_fitting=True)

    @unittest.skipIf(num_devices > 1, '')
    def test_xc_emulation_gga_uks(self):
        ref = {
            'energy': -39.7722986688767222,
            'cycles': 10,
            'gradient': np.array([
                [ 0.0666491284045862, -0.0442729453585927,  0.0000000000000000],
                [ 0.0007759640893459, -0.0101676683244149, -0.0000000000000000],
                [-0.0628789389480990,  0.0475283831665110, -0.0000000000000000],
                [-0.0045461535458291,  0.0069122305164955,  0.0000000000000000],
            ]),
        }
        self._check_emulation(ref, mol_unrestricted_dz, 'wB97X', restricted=False, density_fitting=False)

    def test_xc_emulation_gga_uks_df(self):
        ref = {
            'energy': -39.8171180863520746,
            'cycles': 10,
            'gradient': np.array([
                [ 0.0638450603362501, -0.0388748441388527,  0.0000000000000001],
                [ 0.0093818365694041, -0.0104403336804988,  0.0000000000000000],
                [-0.0647615953335563,  0.0494419696860995, -0.0000000000000001],
                [-0.0084653015721077, -0.0001267918667534, -0.0000000000000000],
            ]),
        }
        self._check_emulation(ref, mol_unrestricted_tz, 'wB97X', restricted=False, density_fitting=True)

    @unittest.skipIf(num_devices > 1, '')
    def test_xc_emulation_mgga_uks(self):
        ref = {
            'energy': -39.7486332369439239,
            'cycles': 10,
            'gradient': np.array([
                [ 0.0651434001537095, -0.0430126522223465,  0.0000000000000001],
                [ 0.0022486761343339, -0.0099404685824303, -0.0000000000000001],
                [-0.0623016929522555,  0.0475585748023843,  0.0000000000000000],
                [-0.0050903833357823,  0.0053945460023892,  0.0000000000000001],
            ]),
        }
        self._check_emulation(ref, mol_unrestricted_dz, 'wB97M-V', restricted=False, density_fitting=False)

    def test_xc_emulation_mgga_uks_df(self):
        ref = {
            'energy': -39.8358861654798559,
            'cycles': 10,
            'gradient': np.array([
                [ 0.0624414268163838, -0.0374696422866842, -0.0000000000000000],
                [ 0.0109781936822155, -0.0103024251101817,  0.0000000000000000],
                [-0.0643278048485807,  0.0494427712084579, -0.0000000000000001],
                [-0.0090918156500138, -0.0016707038115896,  0.0000000000000000],
            ]),
        }
        self._check_emulation(ref, mol_unrestricted_tz, 'wB97M-d3bj', restricted=False, density_fitting=True)

    def test_xc_emulation_lda_not_implemented(self):
        with self.assertRaisesRegex(NotImplementedError, 'LDA is not supported for XC AO contraction emulation'):
            run_energy_and_grad(mol_dz, 'LDA', restricted=True, density_fitting=False)
        with self.assertRaisesRegex(NotImplementedError, 'LDA is not supported for XC AO contraction emulation'):
            run_energy_and_grad(mol_dz, 'LDA', restricted=True, density_fitting=True)
        with self.assertRaisesRegex(NotImplementedError, 'LDA is not supported for XC AO contraction emulation'):
            run_energy_and_grad(mol_unrestricted_dz, 'LDA', restricted=False, density_fitting=False)
        with self.assertRaisesRegex(NotImplementedError, 'LDA is not supported for XC AO contraction emulation'):
            run_energy_and_grad(mol_unrestricted_dz, 'LDA', restricted=False, density_fitting=True)

if __name__ == '__main__':
    print("Full Tests for XC AO Contraction Emulation")
    unittest.main()
