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
import pyscf
from pyscf import scf as cpu_scf, dft as cpu_dft
from pyscf.sgx import sgx as cpu_sgx, sgx_jk
from gpu4pyscf import scf, dft
from gpu4pyscf.sgx import sgx_fit, SGX

# pyscf.sgx before 2.14 always fits the overlap matrix
PYSCF_HAS_FIT_OVLP = 'fit_ovlp' in cpu_sgx.SGX._keys

atom = '''
O   0.000   0.000   0.117
H  -0.757   0.000  -0.470
H   0.757   0.000  -0.470
'''

def setUpModule():
    global mol, mol_sph
    mol = pyscf.M(atom=atom, basis='6-31g*', cart=True, output='/dev/null', verbose=0)
    mol_sph = pyscf.M(atom=atom, basis='6-31g*', output='/dev/null', verbose=0)

def tearDownModule():
    global mol, mol_sph
    mol.stdout.close()
    mol_sph.stdout.close()
    del mol, mol_sph

def pyscf_sgx_k(mol, dm):
    ref = cpu_sgx.SGX(mol)
    ref.fit_ovlp = False
    ref.build(level=2)
    return sgx_jk.get_jk_favorj(ref, dm, hermi=1, with_j=False, with_k=True)[1]

def pyscf_sgx_fit(mf):
    mf = cpu_sgx.sgx_fit(mf, pjs=False)
    mf.with_df.fit_ovlp = False
    mf.with_df.direct_j = True
    return mf

def random_dm(nao, seed=1):
    a = np.random.default_rng(seed).random((nao, nao)) - .5
    return a.dot(a.T) / nao

@unittest.skipIf(not PYSCF_HAS_FIT_OVLP, 'pyscf.sgx without fit_ovlp')
class KnownValues(unittest.TestCase):
    def test_k_cartesian(self):
        dm = random_dm(mol.nao)
        vk = SGX(mol).get_k(cp.asarray(dm))
        self.assertIsInstance(vk, cp.ndarray)
        self.assertLess(abs(vk.get() - pyscf_sgx_k(mol, dm)).max(), 1e-9)

    def test_k_spherical_stack(self):
        dms = np.stack([random_dm(mol_sph.nao, 1), random_dm(mol_sph.nao, 2)])
        vk = SGX(mol_sph).get_k(dms)
        self.assertEqual(vk.shape, dms.shape)
        self.assertLess(abs(vk.get() - pyscf_sgx_k(mol_sph, dms)).max(), 1e-9)

    def test_k_negative_weights(self):
        # The pyscf.dft grids (NWChem pruning) use the Lebedev rules of 74, 230
        # and 266 points, which have negative weights. No point may be dropped.
        def dft_grids(mol, level, *args, **kwargs):
            grids = cpu_dft.gen_grid.Grids(mol)
            grids.level = level
            return grids.build(with_non0tab=True)
        dm = random_dm(mol.nao)
        with mock.patch.object(sgx_jk, 'get_gridss', dft_grids):
            with_sgx = SGX(mol).build()
            self.assertTrue((with_sgx.grids.weights < 0).any())
            vk = with_sgx.get_k(dm)
            ref = pyscf_sgx_k(mol, dm)
        self.assertLess(abs(vk.get() - ref).max(), 1e-9)

    def test_rhf(self):
        mf = sgx_fit(scf.RHF(mol_sph))
        mf.conv_tol = 1e-10
        e_tot = mf.kernel()
        ref = pyscf_sgx_fit(cpu_scf.RHF(mol_sph))
        ref.conv_tol = 1e-10
        self.assertTrue(mf.converged)
        self.assertAlmostEqual(e_tot, ref.kernel(), 8)

    def test_uhf(self):
        mol1 = mol_sph.copy()
        mol1.charge = mol1.spin = 1
        mol1.build()
        mf = sgx_fit(scf.UHF(mol1))
        mf.conv_tol = 1e-10
        e_tot = mf.kernel()
        ref = pyscf_sgx_fit(cpu_scf.UHF(mol1))
        ref.conv_tol = 1e-10
        self.assertTrue(mf.converged)
        self.assertAlmostEqual(e_tot, ref.kernel(), 8)
        mol1.stdout.close()

    def test_rks_b3lyp(self):
        mf = sgx_fit(dft.RKS(mol_sph, xc='b3lyp'))
        mf.conv_tol = 1e-10
        e_tot = mf.kernel()
        ref = pyscf_sgx_fit(cpu_dft.RKS(mol_sph, xc='b3lyp'))
        ref.conv_tol = 1e-10
        self.assertTrue(mf.converged)
        self.assertAlmostEqual(e_tot, ref.kernel(), 8)

class Interface(unittest.TestCase):
    def test_density_fitted_j(self):
        mf = sgx_fit(scf.RHF(mol_sph).density_fit())
        dm = mf.get_init_guess()
        vj, vk = mf.get_jk(mol_sph, dm)
        vj_ref = scf.RHF(mol_sph).density_fit().get_j(mol_sph, dm)
        self.assertLess(abs(vj - vj_ref).max(), 1e-12)
        self.assertLess(abs(vk - mf.with_sgx.get_k(dm)).max(), 1e-12)

    def test_unsupported(self):
        mol_f = pyscf.M(atom=atom, basis='cc-pvtz', output='/dev/null', verbose=0)
        with self.assertRaises(NotImplementedError):
            SGX(mol_f).build()
        mol_f.stdout.close()
        mf = sgx_fit(scf.RHF(mol_sph))
        dm = mf.get_init_guess()
        with self.assertRaises(NotImplementedError):
            mf.get_k(mol_sph, dm, omega=.3)
        with self.assertRaises(NotImplementedError):
            mf.get_k(mol_sph, dm, hermi=0)
        with self.assertRaises(NotImplementedError):
            mf.get_k(mol_sph, dm + 0j)
        with self.assertRaises(NotImplementedError):
            mf.Gradients()

if __name__ == "__main__":
    print("Full Tests for SGX")
    unittest.main()
