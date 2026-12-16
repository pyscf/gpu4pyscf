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
import numpy
import cupy
import pyscf
from pyscf import gto
from pyscf.solvent import smd as cpu_smd
from gpu4pyscf import scf, dft
from gpu4pyscf.solvent import smd
from packaging import version

pyscf_211 = version.parse(pyscf.__version__) <= version.parse('2.11.0')

# for reproducing the reference
"""
$molecule
0 1
C       0.000000     0.000000     0.000000
N       0.000000     0.000000     1.500000
H       0.000000     1.000000    -0.500000
H       0.866025    -0.500000    -0.500000
H      -0.866025    -0.500000    -0.500000
$end

$rem
JOBTYPE sp
METHOD b3lyp
BASIS def2-tzvpp
SYMMETRY      FALSE
SYM_IGNORE    TRUE
MAX_SCF_CYCLES 100
PURECART 1111
MEM_STATIC 4096
SCF_CONVERGENCE 10
THRESH        14
BASIS_LIN_DEP_THRESH 12
INCDFT_DENDIFF_THRESH 14
INCDFT_GRIDDIFF_THRESH 14
SOLVENT_METHOD SMD
IDERIV 1
XC_GRID 000099000590
$end

$archive
enable_archive = True !Turns on generation of Archive
$end

$pcm
   Theory IEFPCM
   HeavyPoints 302
   HPoints 302
$end

$smx
   print 2
   solvent other
   epsilon 2.3741
   SolN    1.4961
   SolA    0.00  ! could be omitted
   SolB    0.14  ! could be omitted
   SolG   40.2
   SolC    0.857  ! could be omitted
   SolH    0.000  ! could be omitted
$end
"""

def setUpModule():
    global mol, epsilon
    mol = gto.Mole()
    mol.atom = '''
O       0.0000000000    -0.0000000000     0.1174000000
H      -0.7570000000    -0.0000000000    -0.4696000000
H       0.7570000000     0.0000000000    -0.4696000000
    '''
    mol.basis = 'def2-tzvpp'
    mol.output = '/dev/null'
    mol.build()

def tearDownModule():
    global mol
    mol.stdout.close()
    del mol

def _check_smd(atom, e_ref, solvent='water'):
    mol = gto.Mole()
    mol.atom = atom
    mol.basis = 'def2-tzvpp'
    mol.output = '/dev/null'
    mol.build()
    smdobj = smd.SMD(mol)
    smdobj.solvent = solvent
    smdobj.sasa_ng = 590
    e_cds = smdobj.get_cds() * smd.hartree2kcal # in kcal/mol
    mol.stdout.close()
    assert numpy.abs(e_cds - e_ref) < 1e-3

@unittest.skipIf(smd.libsolvent is None, "solvent extension not compiled")
class KnownValues(unittest.TestCase):
    def test_cds_solvent(self):
        smdobj = smd.SMD(mol)
        smdobj.sasa_ng = 590
        smdobj.solvent = 'toluene'
        e_cds = smdobj.get_cds()
        assert numpy.abs(e_cds - -0.0013479524949097355) < 1e-8

    def test_cds_water(self):
        smdobj = smd.SMD(mol)
        smdobj.sasa_ng = 590
        smdobj.solvent = 'water'
        e_cds = smdobj.get_cds()
        assert numpy.abs(e_cds - 0.002298448590009083) < 1e-8

    def test_cds_ecp(self):
        atom = 'Xe 0 0 0; F 0 0 1.98; F 0 0 -1.98'
        mol = gto.M(atom=atom, basis='def2-svp', ecp={'Xe': 'def2-svp'}, verbose=0)
        e_cds, grad = smd.get_cds_legacy(smd.SMD(mol, solvent='water'))
        assert numpy.abs(e_cds - 0.0029855181) < 1e-8
        assert numpy.isfinite(grad).all()

        # At fixed geometry, the CDS energy and gradient should be
        # identical with and without the Xe ECP.
        mol_no_ecp = gto.M(atom=atom, basis='def2-svp', verbose=0)
        e_ref, grad_ref = smd.get_cds_legacy(smd.SMD(mol_no_ecp, solvent='water'))
        assert numpy.abs(e_cds - e_ref) < 1e-8
        assert numpy.abs(grad - grad_ref).max() < 1e-8

    def test_smd_solvent(self):
        mf = scf.RHF(mol)
        mf = mf.SMD()
        mf.with_solvent.solvent = 'ethanol'
        mf.with_solvent.sasa_ng = 590
        e_tot = mf.kernel()
        assert numpy.abs(e_tot - -76.075066568) < 2e-4

    def test_smd_water(self):
        mf = scf.RHF(mol)
        mf = mf.SMD()
        mf.with_solvent.solvent = 'water'
        mf.with_solvent.sasa_ng = 590
        e_tot = mf.kernel()
        assert numpy.abs(e_tot - -76.0756052903) < 2e-4

    def test_uhf(self):
        mf = scf.UHF(mol)
        mf = mf.SMD()
        mf.with_solvent.solvent = 'water'
        mf.with_solvent.sasa_ng = 590
        e_tot = mf.kernel()
        assert numpy.abs(e_tot - -76.07550951172617) < 2e-4

    def test_rks(self):
        mf = dft.RKS(mol, xc='b3lyp')
        mf = mf.SMD()
        mf.with_solvent.solvent = 'water'
        mf.with_solvent.sasa_ng = 590
        e_tot = mf.kernel()
        assert numpy.abs(e_tot - -76.478626548) < 2e-4

    def test_uks(self):
        mf = dft.UKS(mol, xc='b3lyp')
        mf = mf.SMD()
        mf.with_solvent.solvent = 'water'
        mf.with_solvent.sasa_ng = 590
        e_tot = mf.kernel()
        assert numpy.abs(e_tot - -76.478626548) < 2e-4

    def test_dfrks(self):
        mf = dft.RKS(mol, xc='b3lyp').density_fit()
        mf = mf.SMD()
        mf.with_solvent.solvent = 'water'
        mf.with_solvent.sasa_ng = 590
        e_tot = mf.kernel()
        assert numpy.abs(e_tot - -76.47848839552529) < 2e-4

    def test_dfuks(self):
        mf = dft.UKS(mol, xc='b3lyp').density_fit()
        mf = mf.SMD()
        mf.with_solvent.solvent = 'water'
        mf.with_solvent.sasa_ng = 590
        e_tot = mf.kernel()
        assert numpy.abs(e_tot - -76.47848839552529) < 2e-4

    def test_CN(self):
        atom = '''
C       0.000000     0.000000     0.000000
N       0.000000     0.000000     1.500000
H       0.000000     1.000000    -0.500000
H       0.866025    -0.500000    -0.500000
H      -0.866025    -0.500000    -0.500000
    '''
        _check_smd(atom,-2.9126, solvent='water')
        _check_smd(atom, 1.351, solvent='toluene')

    def test_CC(self):
        atom = '''
C 0.000 0.000 0.000
C 1.339 0.000 0.000
H -0.507 0.927 0.000
H -0.507 -0.927 0.000
H 1.846 0.927 0.000
H 1.846 -0.927 0.000
    '''
        _check_smd(atom, 3.2504, solvent='water')
        _check_smd(atom, 0.085, solvent='toluene')

    def test_OO(self):
        atom = '''
O 0.000 0.000 0.000
O 1.207 0.000 0.000
    '''
        _check_smd(atom, 0.0000, solvent='water')
        _check_smd(atom, -2.0842, solvent='toluene')

    def test_ON(self):
        atom = '''
N 0.000 0.000 0.000
O 1.159 0.000 0.000
H -0.360 0.000 0.000
    '''
        _check_smd(atom, 2.2838, solvent='water')
        _check_smd(atom, 1.4294, solvent='toluene')

    def test_OP(self):
        atom = '''
P 0.000 0.000 0.000
O 1.480 0.000 0.000
H -0.932 0.932 0.000
H -0.932 -0.932 0.000
H 0.368 0.000 0.933
    '''
        _check_smd(atom, 3.0384, solvent='water')
        _check_smd(atom,-0.0337, solvent='toluene')

    def test_OC(self):
        atom = '''
C 0.000 0.000 0.000
O 1.208 0.000 0.000
H -0.603 0.928 0.000
H -0.603 -0.928 0.000
    '''
        _check_smd(atom, 4.0974, solvent='water')
        _check_smd(atom, 0.4919, solvent='toluene')

    def test_F(self):
        atom = '''
C 0.000 0.000 0.000
F 1.380 0.000 0.000
H -0.520 0.920 -0.400
H -0.520 -0.920 -0.400
H -0.520 0.000 1.000
    '''
        _check_smd(atom, 3.0212, solvent='water')
        _check_smd(atom, 0.6014, solvent='toluene')

    def test_Si(self):
        atom = '''
Si 0.000 0.000 0.000
H 0.875 0.875 0.875
H -0.875 -0.875 0.875
H 0.875 -0.875 -0.875
H -0.875 0.875 -0.875
    '''
        _check_smd(atom, 2.2328, solvent='water')
        _check_smd(atom, -0.2248, solvent='toluene')

    def test_S(self):
        atom = '''
S 0.000 0.000 0.000
H 0.962 0.280 0.000
H -0.962 0.280 0.000
    '''
        _check_smd(atom, 0.5306, solvent='water')
        _check_smd(atom, -1.5374, solvent='toluene')

    def test_Cl(self):
        atom = '''
C 0.000 0.000 0.000
Cl 1.784 0.000 0.000
H -0.595 0.952 0.000
H -0.595 -0.476 0.824
H -0.595 -0.476 -0.824
    '''
        _check_smd(atom, 2.1279, solvent='water')
        _check_smd(atom, -0.9778, solvent='toluene')
    """
    # TODO: SMD18 updated radii for Br
    
    def test_Br(self):
        atom = '''
C 0.000 0.000 0.000
Br 1.939 0.000 0.000
H -0.646 0.929 0.000
H -0.646 -0.464 0.804
H -0.646 -0.464 -0.804
    '''
        _check_smd(atom, -2614.0791753204, solvent='water')
        _check_smd(atom, -2614.0823543837, solvent='toluene')
    """

    @unittest.skipIf(pyscf_211, 'requires pyscf 2.11 or higher')
    @unittest.skipIf(cpu_smd.libsolvent is None,
                     'CPU SMD reference requires PySCF built with ENABLE_SMD=ON')
    def test_to_gpu_to_cpu(self):
        mf = dft.RKS(mol, xc='b3lyp').SMD()
        e_gpu = mf.kernel()
        mf = mf.to_cpu()
        e_cpu = mf.kernel()
        assert abs(e_cpu - e_gpu) < 1e-8
        mf = mf.to_gpu()
        e_gpu = mf.kernel()
        assert abs(e_cpu - e_gpu) < 1e-8

        mf = dft.RKS(mol, xc='b3lyp').density_fit().SMD()
        e_gpu = mf.kernel()
        mf = mf.to_cpu()
        e_cpu = mf.kernel()
        assert abs(e_cpu - e_gpu) < 1e-8
        mf = mf.to_gpu()
        e_gpu = mf.kernel()
        assert abs(e_cpu - e_gpu) < 1e-8

    def test_damping_with_solvent(self):  # issue #939
        mf = scf.RHF(mol).SMD()
        dm = mf.get_init_guess()
        h1e, s1e = mf.get_hcore(), mf.get_ovlp()
        vhf = mf.get_veff(mol, dm)
        f = mf.get_fock(h1e, s1e, vhf, dm)
        f_last = f + 0.05 * cupy.eye(f.shape[-1])
        f_damped = mf.get_fock(h1e, s1e, vhf, dm, cycle=0, diis_start_cycle=10,
                               damp_factor=0.6, fock_last=f_last)
        assert abs(f_damped - (0.4 * f + 0.6 * f_last)).max() < 1e-10

class OpticalDielectric(unittest.TestCase):
    def test_eps_optical_from_solvent_db(self):
        # issue #3372
        for solvent in ('water', 'toluene', 'methanol', 'tetrahydrofuran'):
            smdobj = smd.SMD(mol, solvent=solvent)
            n = smd.solvent_db[solvent][0]
            self.assertAlmostEqual(smdobj.get_eps_optical(), n**2, 12)

    def test_eps_optical_from_sol_desc(self):
        smdobj = smd.SMD(mol)
        smdobj.sol_desc = smd.solvent_db['toluene']
        self.assertAlmostEqual(smdobj.get_eps_optical(), 1.4961**2, 12)

    def test_eps_optical_overwrite(self):
        smdobj = smd.SMD(mol, solvent='toluene')
        smdobj.eps_optical = 1.78
        self.assertAlmostEqual(smdobj.get_eps_optical(), 1.78, 12)

    def test_solvent_name_matching(self):
        for name, ref in (('Water', 'water'),
                          ('THF', 'tetrahydrofuran'),
                          ('hexane', 'n-hexane')):
            self.assertEqual(smd.SMD(mol, solvent=name).solvent, ref)
            self.assertEqual(scf.RHF(mol).SMD(name).with_solvent.solvent, ref)

    def test_eps_optical_from_solvent_name_matching(self):
        smdobj = smd.SMD(mol, solvent='DMSO')
        self.assertEqual(smdobj.solvent, 'dimethylsulfoxide')
        n = smd.solvent_db['dimethylsulfoxide'][0]
        self.assertAlmostEqual(smdobj.get_eps_optical(), n**2, 12)


if __name__ == "__main__":
    print("Full Tests for SMDs")
    unittest.main()
