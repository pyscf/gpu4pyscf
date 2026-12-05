# Copyright 2021-2025 The PySCF Developers. All Rights Reserved.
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
Nuclear gradients of density-fitted SCF with only_dfj=True: J is density
fitted, K is exact. The GPU gradient is compared with the PySCF CPU gradient.
'''

import unittest
import numpy as np
import pyscf

atom = '''
O       0.0000000000    -0.0000000000     0.1174000000
H      -0.7570000000    -0.0000000000    -0.4696000000
H       0.7570000000     0.0000000000    -0.4696000000
'''
# CPU PySCF applies exact K in DF gradients with only_dfj from 2.13 on.
cpu_has_only_dfj_grad = int(pyscf.__version__.split('.')[1]) >= 13
bas0 = 'def2-svp'
auxbasis0 = 'def2-universal-jkfit'

def setUpModule():
    global mol_closed, mol_open
    mol_closed = pyscf.M(atom=atom, basis=bas0, output='/dev/null', verbose=1)
    mol_open = pyscf.M(atom=atom, basis=bas0, charge=1, spin=1,
                       output='/dev/null', verbose=1)

def tearDownModule():
    global mol_closed, mol_open
    mol_closed.stdout.close()
    mol_open.stdout.close()
    del mol_closed, mol_open

def _vs_cpu(mf, tol):
    mf.conv_tol = 1e-12
    mf.direct_scf_tol = 1e-14
    mf.kernel()
    assert mf.converged
    assert mf.only_dfj

    g = mf.nuc_grad_method()
    g.auxbasis_response = True
    g_gpu = g.kernel()

    g_cpu = g.to_cpu()
    assert g_cpu.base.only_dfj
    ref = g_cpu.kernel()
    err = abs(g_gpu - ref).max()
    print('CPU - GPU:', err)
    assert err < tol

def _ks(mol, xc, unrestricted=False, auxbasis=auxbasis0):
    mf = mol.UKS(xc=xc) if unrestricted else mol.RKS(xc=xc)
    mf = mf.to_gpu().density_fit(auxbasis=auxbasis, only_dfj=True)
    mf.grids.level = 3
    mf.nlcgrids.level = 1
    return mf

class KnownValues(unittest.TestCase):
    @unittest.skipIf(not cpu_has_only_dfj_grad, 'needs PySCF >= 2.13')
    def test_rhf_only_dfj_grad_matches_cpu(self):
        mf = mol_closed.RHF().to_gpu().density_fit(auxbasis=auxbasis0, only_dfj=True)
        _vs_cpu(mf, tol=1e-7)

    @unittest.skipIf(not cpu_has_only_dfj_grad, 'needs PySCF >= 2.13')
    def test_uhf_only_dfj_grad_matches_cpu(self):
        mf = mol_open.UHF().to_gpu().density_fit(auxbasis=auxbasis0, only_dfj=True)
        _vs_cpu(mf, tol=1e-7)

    @unittest.skipIf(not cpu_has_only_dfj_grad, 'needs PySCF >= 2.13')
    def test_rks_hybrid_only_dfj_grad_matches_cpu(self):
        _vs_cpu(_ks(mol_closed, 'b3lyp'), tol=1e-7)

    @unittest.skipIf(not cpu_has_only_dfj_grad, 'needs PySCF >= 2.13')
    def test_rks_rsh_only_dfj_grad_matches_cpu(self):
        _vs_cpu(_ks(mol_closed, 'wb97x'), tol=1e-7)

    @unittest.skipIf(not cpu_has_only_dfj_grad, 'needs PySCF >= 2.13')
    def test_rks_rsh_nlc_only_dfj_grad_matches_cpu(self):
        _vs_cpu(_ks(mol_closed, 'wb97m_v'), tol=1e-6)

    @unittest.skipIf(not cpu_has_only_dfj_grad, 'needs PySCF >= 2.13')
    def test_uks_rsh_only_dfj_grad_matches_cpu(self):
        _vs_cpu(_ks(mol_open, 'wb97x', unrestricted=True), tol=1e-7)

    @unittest.skipIf(not cpu_has_only_dfj_grad, 'needs PySCF >= 2.13')
    def test_uks_hybrid_only_dfj_grad_matches_cpu(self):
        _vs_cpu(_ks(mol_open, 'b3lyp', unrestricted=True), tol=1e-7)

    def test_rks_rsh_nlc_only_dfj_grad_matches_finite_difference(self):
        # Runs on every PySCF version: no CPU reference needed. The J-fitting
        # basis makes a density-fitted K gradient visibly wrong (2.7e-5 Eh/bohr
        # without the fix), which the JK-fitting basis would hide.
        mf = _ks(mol_closed, 'wb97m_v', auxbasis='def2-universal-jfit')
        mf.conv_tol = 1e-12
        mf.direct_scf_tol = 1e-14
        mf.kernel()
        assert mf.converged
        g = mf.nuc_grad_method()
        g.auxbasis_response = True
        g_analy = g.kernel()

        h = 1e-3 / 0.52917721092  # 1e-3 Angstrom in bohr
        scanner = mf.as_scanner()
        mol = mol_closed.copy()
        coords = mol.atom_coords()
        iatm, ixyz = 0, 2
        energies = []
        for sign in (1, -1):
            c = coords.copy()
            c[iatm, ixyz] += sign * h
            mol.set_geom_(c, unit='Bohr')
            energies.append(scanner(mol))
        grad_fd = (energies[0] - energies[1]) / (2 * h)
        err = abs(g_analy[iatm, ixyz] - grad_fd)
        print('analytic - finite difference:', err)
        assert err < 1e-5

    def test_only_dfj_grad_differs_from_full_df_grad(self):
        # The K term is exact, so it must not equal the density-fitted K gradient.
        mf = mol_closed.RHF().to_gpu().density_fit(auxbasis=auxbasis0, only_dfj=True)
        mf.conv_tol = 1e-12
        mf.kernel()
        g_dfj = mf.nuc_grad_method().kernel()
        mf_df = mol_closed.RHF().to_gpu().density_fit(auxbasis=auxbasis0)
        mf_df.conv_tol = 1e-12
        mf_df.kernel()
        g_df = mf_df.nuc_grad_method().kernel()
        assert abs(g_dfj - g_df).max() > 1e-7

if __name__ == "__main__":
    print("Full Tests for DF gradients with only_dfj")
    unittest.main()
