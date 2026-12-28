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
from gpu4pyscf import __config__
from gpu4pyscf.lib.multi_gpu import num_devices

def setUpModule():
    global mol, mol_unrestricted

    atom = '''
    O  0.0000  0.7375 -0.0528
    O  0.0000 -0.7375 -0.1528
    H  0.8190  0.8170  0.4220
    H -0.8190 -0.8170  1.4220
    '''
    basis = 'def2-svp'

    mol = pyscf.M(atom=atom, basis=basis, max_memory=32000,
                  output='/dev/null', verbose=1)

    atom_unrestricted = '''
        C     0.000000    0.000000    0.000000
        H     1.090000    0.000000    0.000000
        H    -0.845000    0.943190    0.000000
        H    -0.545000   -0.943190    0.000000
    '''

    mol_unrestricted = pyscf.M(atom=atom_unrestricted, basis=basis, charge=0, spin=1,
                               max_memory=32000, output='/dev/null', verbose=1)


def tearDownModule():
    global mol, mol_unrestricted
    mol.stdout.close()
    del mol
    mol_unrestricted.stdout.close()
    del mol_unrestricted


def run_energy_and_grad(mol_in, restricted=True, density_fitting=False):
    xc = 'wB97M-V'
    if restricted:
        mf = rks.RKS(mol_in, xc=xc)
    else:
        mf = uks.UKS(mol_in, xc=xc)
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
    def _check_emulation(self, ref, mol_in, restricted, density_fitting):
        e_ref = ref['energy']
        g_ref = ref['gradient']
        cyc_ref = ref['cycles']
        e_emul, g_emul, cyc_emul = run_energy_and_grad(
            mol_in, restricted=restricted, density_fitting=density_fitting,
        )
        self.assertLess(abs(e_emul - e_ref), 1e-10)
        self.assertLessEqual(abs(cyc_emul - cyc_ref), 2)
        self.assertLess(np.max(np.abs(g_emul - g_ref)), 1e-6)

    def test_mixed_precision(self):
        with pyscf.lib.temporary_env(__config__, mixed_precision=True):
            mf = rks.RKS(mol)
            other = uks.UKS(mol_unrestricted)
            other._numint.mixed_precision = False
            self.assertTrue(__config__.mixed_precision)
            self.assertFalse(other._numint.mixed_precision)
            __config__.mixed_precision = False
            self.assertFalse(rks.RKS(mol)._numint.mixed_precision)
            self.assertTrue(mf._numint.mixed_precision)

    @unittest.skipIf(num_devices > 1, '')
    def test_vv10_emulation_rks(self):
        ref = {
            'energy': -151.2193986464657769,
            'cycles': 13,
            'gradient': np.array([
                [ 0.0059688385071304,  0.0447907463356980,  0.0257823533867667],
                [ 0.0490746620211727, -0.0492331043592618, -0.0922949392844064],
                [-0.0186012640217612, -0.0082886887537635, -0.0079425982108043],
                [-0.0364422365065632,  0.0127310467772865,  0.0744551841084409],
            ]),
        }
        self._check_emulation(ref, mol, restricted=True, density_fitting=False)

    def test_vv10_emulation_rks_df(self):
        ref = {
            'energy': -151.2194785037789870,
            'cycles': 13,
            'gradient': np.array([
                [ 0.0059663244602610,  0.0448232719003414,  0.0257834658774958],
                [ 0.0490680153398882, -0.0492674033380194, -0.0922853263021437],
                [-0.0186014047439613, -0.0082906503097175, -0.0079392244382479],
                [-0.0364329350561838,  0.0127347817473991,  0.0744410848629002],
            ]),
        }
        self._check_emulation(ref, mol, restricted=True, density_fitting=True)

    @unittest.skipIf(num_devices > 1, '')
    def test_vv10_emulation_uks(self):
        ref = {
            'energy': -39.7486332369439523,
            'cycles': 10,
            'gradient': np.array([
                [ 0.0651434001535653, -0.0430126522221959,  0.0000000000000001],
                [ 0.0022486761343690, -0.0099404685824267, -0.0000000000000002],
                [-0.0623016929521254,  0.0475585748022553,  0.0000000000000000],
                [-0.0050903833358036,  0.0053945460023663,  0.0000000000000000],
            ]),
        }
        self._check_emulation(ref, mol_unrestricted, restricted=False, density_fitting=False)

    def test_vv10_emulation_uks_df(self):
        ref = {
            'energy': -39.7486692635866561,
            'cycles': 10,
            'gradient': np.array([
                [ 0.0651146513873428, -0.0429908634330602,  0.0000000000000004],
                [ 0.0022266980318182, -0.0099466496389188, -0.0000000000000004],
                [-0.0622680142658947,  0.0475121824347740,  0.0000000000000004],
                [-0.0050733351532677,  0.0054253306372070, -0.0000000000000005],
            ]),
        }
        self._check_emulation(ref, mol_unrestricted, restricted=False, density_fitting=True)

    def test_vv10_enlc_tag(self):
        mol = pyscf.M(
            atom = "He 0 0 0",
            basis = "6-31g",
            verbose = 0,
        )

        ### Q-Chem reference
        # $rem
        # JOBTYPE force
        # METHOD wB97MV
        # XC_GRID              000099000590
        # NL_GRID              000050000194
        # BASIS 6-31g
        # SYMMETRY      FALSE
        # SYM_IGNORE    TRUE
        # MAX_SCF_CYCLES 100
        # PURECART 1111
        # SCF_CONVERGENCE 10
        # THRESH        14
        # ri_j        True
        # ri_k        True
        # aux_basis RIJK-def2-TZVP
        # SCF_PRINT            1
        # $end

        mf = rks.RKS(mol, xc = "wB97M-V")
        mf.conv_tol = 1e-10
        mf.kernel()
        assert mf.converged
        ref_enlc = 0.00919088575868
        ref_exx = -0.42423039948419
        ref_e_local_xc = -0.60861929908199 + -0.03977057116414
        assert 'enlc' in mf.scf_summary
        enlc = mf.scf_summary['enlc']
        assert abs(enlc - ref_enlc) < 1e-9
        assert 'exx' in mf.scf_summary
        exx = mf.scf_summary['exx']
        assert abs(exx - ref_exx) < 1e-10
        assert 'exc' in mf.scf_summary
        e_local_xc = mf.scf_summary['exc'] - enlc - exx
        assert abs(e_local_xc - ref_e_local_xc) < 1e-9

        mf = rks.RKS(mol, xc = "wB97M-V").density_fit(auxbasis = 'def2-universal-jkfit')
        mf.range_separated_mode = 'mix_inside_kernel'
        mf.conv_tol = 1e-10
        mf.kernel()
        assert mf.converged
        ref_enlc = 0.00919091474566
        ref_exx = -0.42423491402163
        ref_e_local_xc = -0.60866055157707 + -0.03977088431994
        assert 'enlc' in mf.scf_summary
        enlc = mf.scf_summary['enlc']
        assert abs(enlc - ref_enlc) < 1e-9
        assert 'exx' in mf.scf_summary
        exx = mf.scf_summary['exx']
        assert abs(exx - ref_exx) < 1e-10
        assert 'exc' in mf.scf_summary
        e_local_xc = mf.scf_summary['exc'] - enlc - exx
        assert abs(e_local_xc - ref_e_local_xc) < 1e-9

        mf = uks.UKS(mol, xc = "wB97M-V")
        mf.conv_tol = 1e-10
        mf.kernel()
        ref_enlc = 0.00919088575868
        ref_exx = -0.42423039948419
        ref_e_local_xc = -0.60861929908199 + -0.03977057116414
        assert mf.converged
        assert 'enlc' in mf.scf_summary
        enlc = mf.scf_summary['enlc']
        assert abs(enlc - ref_enlc) < 1e-9
        assert 'exx' in mf.scf_summary
        exx = mf.scf_summary['exx']
        assert abs(exx - ref_exx) < 1e-10
        assert 'exc' in mf.scf_summary
        e_local_xc = mf.scf_summary['exc'] - enlc - exx
        assert abs(e_local_xc - ref_e_local_xc) < 1e-9

        mf = uks.UKS(mol, xc = "wB97M-V").density_fit(auxbasis = 'def2-universal-jkfit')
        mf.range_separated_mode = 'mix_inside_kernel'
        mf.conv_tol = 1e-10
        mf.kernel()
        assert mf.converged
        ref_enlc = 0.00919091474566
        ref_exx = -0.42423491402163
        ref_e_local_xc = -0.60866055157707 + -0.03977088431994
        assert 'enlc' in mf.scf_summary
        enlc = mf.scf_summary['enlc']
        assert abs(enlc - ref_enlc) < 1e-9
        assert 'exx' in mf.scf_summary
        exx = mf.scf_summary['exx']
        assert abs(exx - ref_exx) < 1e-10
        assert 'exc' in mf.scf_summary
        e_local_xc = mf.scf_summary['exc'] - enlc - exx
        assert abs(e_local_xc - ref_e_local_xc) < 1e-9

        # PBE

        mf = rks.RKS(mol, xc = "PBE")
        mf.conv_tol = 1e-10
        mf.kernel()
        assert mf.converged
        assert 'enlc' in mf.scf_summary
        enlc = mf.scf_summary['enlc']
        assert enlc == 0
        assert 'exx' in mf.scf_summary
        exx = mf.scf_summary['exx']
        assert exx == 0

        mf = rks.RKS(mol, xc = "PBE").density_fit(auxbasis = 'def2-universal-jkfit')
        mf.conv_tol = 1e-10
        mf.kernel()
        assert mf.converged
        assert 'enlc' in mf.scf_summary
        enlc = mf.scf_summary['enlc']
        assert enlc == 0
        assert 'exx' in mf.scf_summary
        exx = mf.scf_summary['exx']
        assert exx == 0

        mf = uks.UKS(mol, xc = "PBE")
        mf.conv_tol = 1e-10
        mf.kernel()
        assert mf.converged
        assert 'enlc' in mf.scf_summary
        enlc = mf.scf_summary['enlc']
        assert enlc == 0
        assert 'exx' in mf.scf_summary
        exx = mf.scf_summary['exx']
        assert exx == 0

        mf = uks.UKS(mol, xc = "PBE").density_fit(auxbasis = 'def2-universal-jkfit')
        mf.conv_tol = 1e-10
        mf.kernel()
        assert mf.converged
        assert 'enlc' in mf.scf_summary
        enlc = mf.scf_summary['enlc']
        assert enlc == 0
        assert 'exx' in mf.scf_summary
        exx = mf.scf_summary['exx']
        assert exx == 0

if __name__ == '__main__':
    print('Full Tests for VV10 Emulation')
    unittest.main()
