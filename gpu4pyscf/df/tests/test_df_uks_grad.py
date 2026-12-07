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

import pyscf
import numpy as np
import unittest
import pytest

atom = '''
O       0.0000000000    -0.0000000000     0.1174000000
H      -0.7570000000    -0.0000000000    -0.4696000000
H       0.7570000000     0.0000000000    -0.4696000000
'''

xc0 = 'B3LYP'
bas0 = 'def2-tzvpp'
auxbasis0 = 'def2-tzvpp-jkfit'
disp0 = 'd3bj'
grids_level = 6
nlcgrids_level = 3
def setUpModule():
    global mol_sph, mol_cart
    mol_sph = pyscf.M(atom=atom, basis=bas0, max_memory=32000, charge=1, spin=1,
                      output='/dev/null', verbose=1)

    mol_cart = pyscf.M(atom=atom, basis=bas0, max_memory=32000, charge=1, spin=1, cart=1,
                       output='/dev/null', verbose=1)

eps = 1e-3

def tearDownModule():
    global mol_sph, mol_cart
    mol_sph.stdout.close()
    mol_cart.stdout.close()
    del mol_sph, mol_cart

def _check_grad(mol, grid_response=False, xc=xc0, disp=disp0, tol=1e-5):
    mol = mol.copy()
    mf = mol.UKS(xc=xc).to_gpu().density_fit(auxbasis=auxbasis0)
    mf.disp = disp
    if not grid_response:
        mf.grids.level = grids_level
    mf.nlcgrids.level = nlcgrids_level
    mf.conv_tol = 1e-14
    mf.verbose = 1
    mf.kernel()

    g = mf.nuc_grad_method()
    g.auxbasis_response = True
    g.grid_response = grid_response

    g_scanner = g.as_scanner()
    g_analy = g_scanner(mol)[1]
    print('analytical gradient:')
    print(g_analy)

    f_scanner = mf.as_scanner()
    coords = mol.atom_coords()
    grad_fd = np.zeros_like(coords)
    for i in range(len(coords)):
        for j in range(3):
            coords = mol.atom_coords()
            coords[i,j] += eps
            mol.set_geom_(coords, unit='Bohr')
            e0 = f_scanner(mol)

            coords[i,j] -= 2.0 * eps
            mol.set_geom_(coords, unit='Bohr')
            e1 = f_scanner(mol)

            coords[i,j] += eps
            mol.set_geom_(coords, unit='Bohr')
            grad_fd[i,j] = (e0-e1)/2.0/eps
    grad_fd = np.array(grad_fd).reshape(-1,3)
    print('finite difference gradient:')
    print(grad_fd)
    print('difference between analytical and finite difference gradient:', np.linalg.norm(g_analy - grad_fd))
    assert(np.linalg.norm(g_analy - grad_fd) < tol)

# FIXME: Why is the difference between CPU and GPU so large?
# tol=1e-5 is not acceptable
# CPU PySCF applies exact K in DF gradients with only_dfj from 2.13 on.
cpu_has_only_dfj_grad = int(pyscf.__version__.split('.')[1]) >= 13

def _only_dfj_vs_cpu(mf, tol):
    """only_dfj (J fitted, K exact) gradient against the PySCF CPU gradient."""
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

def _only_dfj_ks(mol, xc, unrestricted=False, auxbasis='def2-universal-jkfit'):
    mf = mol.UKS(xc=xc) if unrestricted else mol.RKS(xc=xc)
    mf = mf.to_gpu().density_fit(auxbasis=auxbasis, only_dfj=True)
    mf.grids.level = 3
    mf.nlcgrids.level = 1
    return mf

def _vs_cpu(mol, grid_response=False, xc=xc0, disp=disp0, tol=1e-5,
            grid_level=grids_level, nlcgrid_level=nlcgrids_level):
    mf = mol.UKS(xc=xc).to_gpu().density_fit(auxbasis=auxbasis0)
    mf.disp = disp
    mf.grids.level = grid_level
    mf.nlcgrids.level = nlcgrid_level
    mf.verbose = 1
    mf.kernel()

    g = mf.nuc_grad_method()
    g.auxbasis_response = True
    g.grid_response = grid_response
    g_analy = g.kernel()

    g_cpu = g.to_cpu()
    ref = g_cpu.kernel()
    print('CPU - GPU:', abs(g_analy - ref).max())
    assert abs(g_analy - ref).max() < tol

class KnownValues(unittest.TestCase):

    @pytest.mark.slow
    def test_grad_with_grids_response(self):
        # TODO: no need to check all 3 directions, just one direction is enough
        print("-----testing DF DFT gradient with grids response----")
        _check_grad(mol_sph, grid_response=True, xc='LDA', disp=None)
        _check_grad(mol_sph, grid_response=True, xc='B3LYP', disp=None)
        _check_grad(mol_sph, grid_response=True, xc='m06', disp=None)

    def test_grad_lda(self):
        print("-----LDA testing-------")
        _vs_cpu(mol_sph, xc='LDA', disp=None)

    def test_grad_gga(self):
        print('-----GGA testing-------')
        _vs_cpu(mol_sph, xc='PBE', disp=None)

    def test_grad_hybrid(self):
        print('------hybrid GGA testing--------')
        _vs_cpu(mol_sph, xc='B3LYP', disp=None)

    def test_grad_mgga(self):
        print('-------mGGA testing-------------')
        _vs_cpu(mol_sph, xc='tpss', disp=None)

    def test_grad_rsh(self):
        print('--------RSH testing-------------')
        _vs_cpu(mol_sph, xc='wb97', disp=None)

    def test_grad_nlc(self):
        small_mol = pyscf.M(atom=atom, basis='sto3g', charge=1, spin=1, verbose=0)
        for grid_response in (False, True):
            with self.subTest(grid_response=grid_response):
                _vs_cpu(small_mol, xc='HYB_MGGA_XC_WB97M_V', disp=None,
                        grid_response=grid_response, grid_level=0, nlcgrid_level=0)

    def test_grad_nlc_high_cost(self):
        print('--------nlc testing-------------')
        _vs_cpu(mol_sph, xc='HYB_MGGA_XC_WB97M_V', disp=None)
        _vs_cpu(mol_sph, xc='HYB_MGGA_XC_WB97M_V', disp=None, grid_response=True)

    def test_grad_d3(self):
        print('------ B3LYP with d3bj --------')
        _vs_cpu(mol_sph, xc='B3LYP', disp='d3bj')

    def test_grad_d4(self):
        print('------ B3LYP with d4 --------')
        _vs_cpu(mol_sph, xc='B3LYP', disp='d4')

    def test_grad_cart(self):
        print('------ Cart testing--------')
        _vs_cpu(mol_cart, xc='B3LYP', disp=None)

    def test_grad_wb97m_d3bj(self):
        print('------ wB97m-d3bj --------')
        _vs_cpu(mol_sph, xc='wb97m-d3bj')

    @unittest.skipIf(not cpu_has_only_dfj_grad, 'needs PySCF >= 2.13')
    def test_grad_only_dfj_hybrid(self):
        mol = pyscf.M(atom=atom, basis='def2-svp', charge=1, spin=1,
                      output='/dev/null', verbose=1)
        _only_dfj_vs_cpu(_only_dfj_ks(mol, 'b3lyp', unrestricted=True), tol=1e-7)

    @unittest.skipIf(not cpu_has_only_dfj_grad, 'needs PySCF >= 2.13')
    def test_grad_only_dfj_rsh(self):
        mol = pyscf.M(atom=atom, basis='def2-svp', charge=1, spin=1,
                      output='/dev/null', verbose=1)
        _only_dfj_vs_cpu(_only_dfj_ks(mol, 'wb97x', unrestricted=True), tol=1e-7)

if __name__ == "__main__":
    print("Full Tests for UKS DF Gradient")
    unittest.main()
