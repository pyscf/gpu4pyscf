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
import cupy as cp
import pyscf
from pyscf import lib, gto, df
from gpu4pyscf import BACKEND
from gpu4pyscf.gto.ecp import get_ecp, get_ecp_ip, get_ecp_ipip
from gpu4pyscf.__config__ import shm_size

def setUpModule():
    global mol, mol1, mol2, cu1_basis
    cu1_basis = gto.basis.parse('''
     H    S
           1.8000000              1.0000000
     H    S
           2.8000000              0.0210870             -0.0045400              0.0000000
           1.3190000              0.3461290             -0.1703520              0.0000000
           0.9059000              0.0393780              0.1403820              1.0000000
     H    P
           2.1330000              0.0868660              0.0000000
           1.2000000              0.0000000              0.5000000
           0.3827000              0.5010080              1.0000000
     H    D
           0.3827000              1.0000000
     H    F
           2.1330000              0.1868660              0.0000000
           0.3827000              0.2010080              1.0000000
     H    G
            6.491000E-01           1.0000000
                                ''')

    mol1 = gto.M(
        atom="""
        Cu 0.0 0.0 0.0
        """,
        basis="sto-3g",
        ecp="crenbl",
        spin=1,
        charge=0,
        cart=1,
        output = '/dev/null'
    )

    mol2 = gto.M(
        atom='''
            Na 0.5 0.5 0.
            Na  0.  1.  1.
            ''',
        output = '/dev/null',
        basis = {'Na': cu1_basis, 'H': cu1_basis},
        ecp = {'Na': gto.basis.parse_ecp('''
Na nelec 10
Na ul
2       1.0                   0.5
Na S
2      13.652203             732.2692
2       6.826101              26.484721
Na P
2      10.279868             299.489474
2       5.139934              26.466234
Na D
2       7.349859             124.457595
2       3.674929              14.035995
Na F
2       3.034072              21.531031
Na G
2       4.808857             -21.607597
                                         ''')})
def tearDownModule():
    global mol1, mol2
    mol1.stdout.close()
    mol2.stdout.close()
    del mol1, mol2

class KnownValues(unittest.TestCase):
    def test_displaced_tight_s(self):
        # pyscf issue #3607
        g, r = .15, 4.
        alpha = 40.
        mol = gto.M(
            atom=[('S', (0., 0., 0.)), ('H', (0., 0., r))],
            unit='Bohr',
            basis={'S': [[0, [1., 1.]]], 'H': [[0, [alpha, 1.]]]},
            ecp={'S': [10, [[-1, [[], [], [[g, 1.]]]]]]},
            spin=1, verbose=0)
        p = 2*alpha
        ref = (p/(p+g))**1.5 * np.exp(-p*g*r*r/(p+g))
        # The fixed 128-point grid has up to 4.5e-4 quadrature error
        # for these tight orbitals; the cutoff bug loses the whole integral.
        self.assertAlmostEqual(get_ecp(mol).get()[-1, -1], ref, delta=5e-4)

    def test_ecp_cart(self):
        h1_cpu = mol1.intor('ECPscalar_cart')
        h1_gpu = get_ecp(mol1)
        assert np.linalg.norm(h1_cpu - h1_gpu.get()) < 1e-8

    def test_ecp_sph(self):
        h1_cpu = mol2.intor('ECPscalar_sph')
        h1_gpu = get_ecp(mol2)
        assert np.linalg.norm(h1_cpu - h1_gpu.get()) < 1e-8

    @unittest.skipIf(BACKEND == 'sycl' and shm_size < 64*1024, "Not enough shared memory")
    def test_ecp_cart_ip1(self):
        h1_cpu = mol1.intor('ECPscalar_iprinv_cart')
        h1_gpu = get_ecp_ip(mol1)
        h1_gpu = np.sum(h1_gpu, axis=0)
        assert np.linalg.norm(h1_cpu - h1_gpu.get()) < 1e-8

    @unittest.skipIf(BACKEND == 'sycl' and shm_size < 64*1024, "Not enough shared memory")
    def test_ecp_sph_iprinv(self):
        nao = mol2.nao
        h1_cpu = np.zeros((3,nao,nao))
        h1_gpu = get_ecp_ip(mol2)
        ecp_atoms = set(mol2._ecpbas[:,gto.ATOM_OF])
        for atm_id in ecp_atoms:
            with mol2.with_rinv_at_nucleus(atm_id):
                h1_cpu = mol2.intor('ECPscalar_iprinv_sph')
                assert np.linalg.norm(h1_cpu - h1_gpu[atm_id].get()) < 1e-8

    @unittest.skipIf(BACKEND == 'sycl' and shm_size < 64*1024, "Not enough shared memory")
    def test_ecp_sph_ipnuc(self):
        h1_cpu = mol2.intor('ECPscalar_ipnuc_sph')
        h1_gpu = get_ecp_ip(mol2).sum(axis=0)
        assert np.linalg.norm(h1_cpu - h1_gpu.get()) < 1e-8

    @unittest.skipIf(BACKEND == 'sycl' and shm_size < 64*1024, "Not enough shared memory")
    def test_ecp_cart_ipipv(self):
        h1_cpu = mol2.intor('ECPscalar_ipipnuc', comp=9)
        h1_gpu = get_ecp_ipip(mol2, 'ipipv').sum(axis=0)
        assert np.linalg.norm(h1_cpu - h1_gpu.get()) < 1e-8

    @unittest.skipIf(BACKEND == 'sycl' and shm_size < 64*1024, "Not enough shared memory")
    def test_ecp_cart_ipvip_cart(self):
        h1_cpu = mol2.intor('ECPscalar_ipnucip', comp=9)
        h1_gpu = get_ecp_ipip(mol2, 'ipvip').sum(axis=0)
        assert np.linalg.norm(h1_cpu - h1_gpu.get()) < 1e-8

    @unittest.skipIf(BACKEND == 'sycl' and shm_size < 64*1024, "Not enough shared memory")
    def test_ecp_ipip_per_atom_non_leading_ecp_atoms(self):
        # The ECP atoms 2 and 9 iterate as {9, 2} in a Python set. Block n of get_ecp_ipip must
        # belong to the n-th ECP atom in increasing index order, as hess_nuc_elec_ecp reads it.
        atom = [f'H {1.6*i} 0 0' for i in range(10)]
        atom[2] = 'Na 3.2 0.2 0'
        atom[9] = 'Na 14.4 0 0.3'
        mol = gto.M(atom='; '.join(atom), basis={'Na': cu1_basis, 'H': 'sto-3g'},
                    ecp={'Na': mol2._ecp['Na']}, output='/dev/null')
        ecp_atoms = [2, 9]
        ipipv = get_ecp_ipip(mol, 'ipipv').get()
        ipvip = get_ecp_ipip(mol, 'ipvip').get()
        for n, ia in enumerate(ecp_atoms):
            with mol.with_rinv_at_nucleus(ia):
                assert abs(mol.intor('ECPscalar_ipiprinv', comp=9) - ipipv[n]).max() < 1e-8
                assert abs(mol.intor('ECPscalar_iprinvip', comp=9) - ipvip[n]).max() < 1e-8
        # An explicit ecp_atoms keeps its own order
        ipipv_92 = get_ecp_ipip(mol, 'ipipv', ecp_atoms=[9, 2]).get()
        assert abs(ipipv_92[0] - ipipv[1]).max() < 1e-8
        assert abs(ipipv_92[1] - ipipv[0]).max() < 1e-8
        mol.stdout.close()

if __name__ == "__main__":
    print("Full Tests for ECP Integrals")
    unittest.main()
