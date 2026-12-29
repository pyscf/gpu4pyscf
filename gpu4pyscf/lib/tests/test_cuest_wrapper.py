# Copyright 2025 The PySCF Developers. All Rights Reserved.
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

try:
    from gpu4pyscf.lib.cuest_wrapper import apply_cuest_wrapper, get_mocc_list_cuest_order_for_xc
except ModuleNotFoundError:
    apply_cuest_wrapper = None

import pyscf
from gpu4pyscf.scf.hf import RHF
from gpu4pyscf.scf.uhf import UHF
from gpu4pyscf.dft.rks import RKS
from gpu4pyscf.dft.uks import UKS
from gpu4pyscf.dft.gen_grid import stratmann
from gpu4pyscf.grad.rks import get_exc_full_response, get_nlc_exc_full_response
from gpu4pyscf.grad.uks import get_exc_full_response as get_exc_full_response_uks
from gpu4pyscf.solvent import pcm
from gpu4pyscf.scf.gdm import gdm
from gpu4pyscf.lib.cupy_helper import tag_array

import pytest
import unittest
import numpy as np
import cupy as cp

# cuEST is a CUDA-only package; skip cleanly instead of erroring in
# setUpClass on backends (SYCL, HIP) or environments where it is absent.
pytestmark = pytest.mark.skipif(
    apply_cuest_wrapper is None,
    reason='cuest is not installed (CUDA-only package)')


@pytest.mark.parametrize('occupations, tagged', [
    pytest.param([2, 4/3, 2/3, 0], True, id='rks-fractional'),
    pytest.param([2, 2, 0, 0], True, id='rks-integer'),
    pytest.param([2, 4/3, 2/3, 0], False, id='rks-untagged'),
    pytest.param([[1, 0.5, 0, 0], [0, 0.25, 1, 0]], True, id='uks-fractional'),
    pytest.param([[1, 1, 0, 0], [0, 0, 1, 0]], True, id='uks-integer'),
])
def test_xc_occupied_orbitals_reconstruct_density(occupations, tagged):
    # An s-only basis has the same AO order in PySCF and cuEST.
    mol = pyscf.M(atom='H 0 0 0; H 0 0 1; H 0 0 2; H 0 0 3', basis='sto-3g', verbose=0)
    mo_occ = cp.asarray(occupations)
    mo_coeff = cp.broadcast_to(cp.eye(mol.nao) + 0.25, mo_occ.shape + (mol.nao,))
    dm = (mo_coeff * mo_occ[..., None, :]) @ mo_coeff.swapaxes(-1, -2)
    if tagged:
        dm = tag_array(dm, mo_occ=mo_occ, mo_coeff=mo_coeff)

    mocc_list = get_mocc_list_cuest_order_for_xc(mol, dm)
    reconstructed = cp.stack([mocc.T @ mocc for mocc in mocc_list])
    expected = dm[None] / 2 if dm.ndim == 2 else dm
    assert reconstructed.shape == expected.shape
    cp.testing.assert_allclose(reconstructed, expected, atol=1e-12, rtol=0)


@pytest.mark.special
class KnownValues(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        assert apply_cuest_wrapper is not None

        mol_sph = pyscf.M(
            atom = """
                O  0.0000  0.7375 -0.0528
                O  0.0000 -0.7375 -0.1528
                H  0.8190  0.8170  0.4220
                H -0.8190 -0.8170  0.4220
            """,
            basis = {"O" : "def2-tzvp", "H" : "3-21g"},
            charge = 0,
            spin = 0,
            verbose = 0,
            # cart = True,
            # output = '/dev/null',
        )
        cls.mol_sph = mol_sph

        mol_cart = pyscf.M(
            atom = """
                O  0.0000  0.7375 -0.0528
                O  0.0000 -0.7375 -0.1528
                H  0.8190  0.8170  0.4220
                H -0.8190 -0.8170  0.4220
            """,
            basis = {"O" : "def2-tzvp", "H" : "3-21g"},
            charge = 0,
            spin = 0,
            verbose = 0,
            cart = True,
            # output = '/dev/null',
        )
        cls.mol_cart = mol_cart

        mol_unrestricted = pyscf.M(
            atom = """
                O  0.0000  0.7375 -0.0528
                O  0.0000 -0.7375 -0.1528
                H  0.8190  0.8170  0.4220
                H -0.8190 -0.8170  0.4220
            """,
            basis = {"O" : "def2-tzvp", "H" : "3-21g"},
            charge = 1,
            spin = 1,
            verbose = 0,
            # cart = True,
            # output = '/dev/null',
        )
        cls.mol_unrestricted = mol_unrestricted

        mol_ecp = pyscf.M(
            atom = """
                C      0.000000    0.000000    0.000000
                H      0.000000    0.000000    1.090000
                I      2.018000    0.000000   -0.713333
                I     -1.009000    1.747340   -0.713333
                I     -1.009000   -1.747340   -0.713333
            """,
            basis = "def2-tzvp",
            ecp = "def2-tzvp",
            verbose = 0,
            # output = '/dev/null',
        )
        cls.mol_ecp = mol_ecp

        mol_ecp_cart = pyscf.M(
            atom = """
                C      0.000000    0.000000    0.000000
                H      0.000000    0.000000    1.090000
                I      2.018000    0.000000   -0.713333
                I     -1.009000    1.747340   -0.713333
                I     -1.009000   -1.747340   -0.713333
            """,
            basis = "def2-tzvp",
            ecp = "def2-tzvp",
            verbose = 0,
            cart = True,
            # output = '/dev/null',
        )
        cls.mol_ecp_cart = mol_ecp_cart

        mol_ecp_unrestricted = pyscf.M(
            atom = """
                C      0.000000    0.000000    0.000000
                I      2.018000    0.000000   -0.713333
                I     -1.009000    1.747340   -0.713333
                I     -1.009000   -1.747340   -0.713333
            """,
            basis = "def2-tzvp",
            ecp = "def2-tzvp",
            charge = 0,
            spin = 1,
            verbose = 0,
            # output = '/dev/null',
        )
        cls.mol_ecp_unrestricted = mol_ecp_unrestricted

        cls.auxbasis = "def2-universal-jkfit"

    @classmethod
    def tearDownClass(cls):
    #     cls.mol_sph.stdout.close()
    #     cls.mol_cart.stdout.close()
    #     cls.mol_unrestricted.stdout.close()
        pass

    def test_overlap_spherical(self):
        mf = RHF(self.mol_sph)
        ref_S = mf.get_ovlp()

        mf = apply_cuest_wrapper(mf)
        test_S = mf.get_ovlp()

        assert cp.max(cp.abs(test_S - ref_S)) < 1e-14

    def test_overlap_cartesian(self):
        mf = RHF(self.mol_cart)
        ref_S = mf.get_ovlp()

        mf = apply_cuest_wrapper(mf)
        test_S = mf.get_ovlp()

        assert cp.max(cp.abs(test_S - ref_S)) < 1e-14

    def test_hcore_spherical(self):
        mf = RHF(self.mol_sph)
        ref_Hcore = mf.get_hcore()

        mf = apply_cuest_wrapper(mf)
        test_Hcore = mf.get_hcore()

        assert cp.max(cp.abs(test_Hcore - ref_Hcore)) < 1e-10

    def test_hcore_cartesian(self):
        mf = RHF(self.mol_cart)
        ref_Hcore = mf.get_hcore()

        mf = apply_cuest_wrapper(mf)
        test_Hcore = mf.get_hcore()

        assert cp.max(cp.abs(test_Hcore - ref_Hcore)) < 1e-10

    def test_J_spherical(self):
        mol = self.mol_sph
        auxbasis = self.auxbasis

        dm = cp.random.rand(mol.nao, mol.nao) * 2 - 1

        mf = RHF(mol).density_fit(auxbasis = auxbasis)
        ref_J = mf.get_j(dm = dm, hermi = False)

        mf = RHF(mol)
        mf = apply_cuest_wrapper(mf)
        mf.auxbasis = auxbasis
        test_J = mf.get_j(dm = dm)

        assert cp.max(cp.abs(test_J - ref_J)) < 1e-9

    def test_J_cartesian(self):
        mol = self.mol_cart
        auxbasis = self.auxbasis

        dm = cp.random.rand(mol.nao, mol.nao) * 2 - 1

        mf = RHF(mol).density_fit(auxbasis = auxbasis)
        ref_J = mf.get_j(dm = dm, hermi = False)

        mf = RHF(mol)
        mf = apply_cuest_wrapper(mf)
        mf.auxbasis = auxbasis
        test_J = mf.get_j(dm = dm)

        assert cp.max(cp.abs(test_J - ref_J)) < 1e-1 # Cuest uses spherical auxbasis, pyscf uses cartesian auxbasis, they don't match well

    def test_K_spherical_mo_input(self):
        mol = self.mol_sph
        auxbasis = self.auxbasis

        nocc = mol.nelectron // 2
        mo_coeff = cp.random.rand(mol.nao, mol.nao) * 2 - 1
        mo_occ = cp.array([2.0] * nocc + [0.0] * (mol.nao - nocc))
        dm = mo_coeff @ cp.diag(mo_occ) @ mo_coeff.T
        dm = tag_array(dm, mo_occ=mo_occ, mo_coeff=mo_coeff)

        mf = RHF(mol).density_fit(auxbasis = auxbasis)
        ref_K = mf.get_k(dm = dm)

        mf = RHF(mol).density_fit(auxbasis = auxbasis)
        mf = apply_cuest_wrapper(mf)
        test_K = mf.get_k(dm = dm)

        assert cp.max(cp.abs(test_K - ref_K)) < 2e-9

    def test_K_cartesian_mo_input(self):
        mol = self.mol_cart
        auxbasis = self.auxbasis

        nocc = mol.nelectron // 2
        mo_coeff = cp.random.rand(mol.nao, mol.nao) * 2 - 1
        mo_occ = cp.array([2.0] * nocc + [0.0] * (mol.nao - nocc))
        dm = mo_coeff @ cp.diag(mo_occ) @ mo_coeff.T
        dm = tag_array(dm, mo_occ=mo_occ, mo_coeff=mo_coeff)

        mf = RHF(mol).density_fit(auxbasis = auxbasis)
        ref_K = mf.get_k(dm = dm)

        mf = RHF(mol).density_fit(auxbasis = auxbasis)
        mf = apply_cuest_wrapper(mf)
        test_K = mf.get_k(dm = dm)

        assert cp.max(cp.abs(test_K - ref_K)) < 1e0 # Cuest uses spherical auxbasis, pyscf uses cartesian auxbasis, they don't match well

    def test_K_spherical_dm_input(self):
        mol = self.mol_sph
        auxbasis = self.auxbasis

        nocc = mol.nelectron // 2
        mo_coeff = cp.random.rand(mol.nao, mol.nao) * 2 - 1
        mo_occ = cp.array([2.0] * nocc + [0.0] * (mol.nao - nocc))
        dm = mo_coeff @ cp.diag(mo_occ) @ mo_coeff.T
        # dm = tag_array(dm, mo_occ=mo_occ, mo_coeff=mo_coeff)

        mf = RHF(mol).density_fit(auxbasis = auxbasis)
        ref_K = mf.get_k(dm = dm)

        mf = RHF(mol).density_fit(auxbasis = auxbasis)
        mf = apply_cuest_wrapper(mf)
        test_K = mf.get_k(dm = dm)

        assert cp.max(cp.abs(test_K - ref_K)) < 2e-9

    def test_K_cartesian_dm_input(self):
        mol = self.mol_cart
        auxbasis = self.auxbasis

        nocc = mol.nelectron // 2
        mo_coeff = cp.random.rand(mol.nao, mol.nao) * 2 - 1
        mo_occ = cp.array([2.0] * nocc + [0.0] * (mol.nao - nocc))
        dm = mo_coeff @ cp.diag(mo_occ) @ mo_coeff.T
        # dm = tag_array(dm, mo_occ=mo_occ, mo_coeff=mo_coeff)

        mf = RHF(mol).density_fit(auxbasis = auxbasis)
        ref_K = mf.get_k(dm = dm)

        mf = RHF(mol).density_fit(auxbasis = auxbasis)
        mf = apply_cuest_wrapper(mf)
        test_K = mf.get_k(dm = dm)

        assert cp.max(cp.abs(test_K - ref_K)) < 1e0 # Cuest uses spherical auxbasis, pyscf uses cartesian auxbasis, they don't match well

    def test_J_spherical_multiple_dms(self):
        mol = self.mol_sph
        auxbasis = self.auxbasis

        dm = cp.random.rand(3, mol.nao, mol.nao) * 2 - 1

        mf = RHF(mol).density_fit(auxbasis = auxbasis)
        ref_J = mf.get_j(dm = dm, hermi = False)

        mf = RHF(mol)
        mf = apply_cuest_wrapper(mf)
        mf.auxbasis = auxbasis
        test_J = mf.get_j(dm = dm)

        assert cp.max(cp.abs(test_J - ref_J)) < 1e-9

    def test_K_spherical_multiple_mos(self):
        mol = self.mol_sph
        auxbasis = self.auxbasis

        nocc = mol.nelectron // 2
        mo_coeff = cp.random.rand(2, mol.nao, mol.nao) * 2 - 1
        mo_occ = cp.array([1.0] * nocc + [0.0] * (mol.nao - nocc))
        mo_occ = cp.vstack([mo_occ, mo_occ])
        dm = cp.empty([2, mol.nao, mol.nao])
        for i_dm in range(2):
            dm[i_dm] = mo_coeff[i_dm] @ cp.diag(mo_occ[i_dm]) @ mo_coeff[i_dm].T
        dm = tag_array(dm, mo_occ=mo_occ, mo_coeff=mo_coeff)

        mf = RHF(mol).density_fit(auxbasis = auxbasis)
        ref_K = mf.get_k(dm = dm)

        mf = RHF(mol).density_fit(auxbasis = auxbasis)
        mf = apply_cuest_wrapper(mf)
        test_K = mf.get_k(dm = dm)

        assert cp.max(cp.abs(test_K - ref_K)) < 1e-9

    def test_K_spherical_multiple_dms(self):
        mol = self.mol_sph
        auxbasis = self.auxbasis

        nocc = mol.nelectron // 2
        mo_coeff = cp.random.rand(2, mol.nao, mol.nao) * 2 - 1
        mo_occ = cp.array([2.0] * nocc + [0.0] * (mol.nao - nocc))
        mo_occ = cp.vstack([mo_occ, mo_occ])
        dm = cp.empty([2, mol.nao, mol.nao])
        for i_dm in range(2):
            dm[i_dm] = mo_coeff[i_dm] @ cp.diag(mo_occ[i_dm]) @ mo_coeff[i_dm].T
        # dm = tag_array(dm, mo_occ=mo_occ, mo_coeff=mo_coeff)

        mf = RHF(mol).density_fit(auxbasis = auxbasis)
        ref_K = mf.get_k(dm = dm)

        mf = RHF(mol).density_fit(auxbasis = auxbasis)
        mf = apply_cuest_wrapper(mf)
        test_K = mf.get_k(dm = dm)

        assert cp.max(cp.abs(test_K - ref_K)) < 1e-9

    def test_K_spherical_mo_input_low_precision(self):
        mol = self.mol_sph
        auxbasis = self.auxbasis

        nocc = mol.nelectron // 2
        mo_coeff = cp.random.rand(mol.nao, mol.nao) * 2 - 1
        mo_occ = cp.array([2.0] * nocc + [0.0] * (mol.nao - nocc))
        dm = mo_coeff @ cp.diag(mo_occ) @ mo_coeff.T
        dm = tag_array(dm, mo_occ=mo_occ, mo_coeff=mo_coeff)

        mf = RHF(mol).density_fit(auxbasis = auxbasis)
        ref_K = mf.get_k(dm = dm)

        mf = RHF(mol).density_fit(auxbasis = auxbasis)
        mf = apply_cuest_wrapper(mf)
        mf.math_mode = "default"
        test_K = mf.get_k(dm = dm)

        assert cp.max(cp.abs(test_K - ref_K)) < 1e-8

    def test_K_spherical_multiple_mos_low_precision(self):
        mol = self.mol_sph
        auxbasis = self.auxbasis

        nocc = mol.nelectron // 2
        mo_coeff = cp.random.rand(2, mol.nao, mol.nao) * 2 - 1
        mo_occ = cp.array([1.0] * nocc + [0.0] * (mol.nao - nocc))
        mo_occ = cp.vstack([mo_occ, mo_occ])
        dm = cp.empty([2, mol.nao, mol.nao])
        for i_dm in range(2):
            dm[i_dm] = mo_coeff[i_dm] @ cp.diag(mo_occ[i_dm]) @ mo_coeff[i_dm].T
        dm = tag_array(dm, mo_occ=mo_occ, mo_coeff=mo_coeff)

        mf = RHF(mol).density_fit(auxbasis = auxbasis)
        ref_K = mf.get_k(dm = dm)

        mf = RHF(mol).density_fit(auxbasis = auxbasis)
        mf = apply_cuest_wrapper(mf)
        mf.math_mode = "default"
        test_K = mf.get_k(dm = dm)

        assert cp.max(cp.abs(test_K - ref_K)) < 1e-9

    def test_K_spherical_mo_input_really_low_precision(self):
        mol = self.mol_sph
        auxbasis = self.auxbasis

        nocc = mol.nelectron // 2
        mo_coeff = cp.random.rand(mol.nao, mol.nao) * 2 - 1
        mo_occ = cp.array([2.0] * nocc + [0.0] * (mol.nao - nocc))
        dm = mo_coeff @ cp.diag(mo_occ) @ mo_coeff.T
        dm = tag_array(dm, mo_occ=mo_occ, mo_coeff=mo_coeff)

        mf = RHF(mol).density_fit(auxbasis = auxbasis)
        ref_K = mf.get_k(dm = dm)

        mf = RHF(mol).density_fit(auxbasis = auxbasis)
        mf = apply_cuest_wrapper(mf)
        mf.math_mode = "default"
        mf.additional_precision_control_parameters["CUEST_DFSYMMETRICEXCHANGECOMPUTE_PARAMETERS_INT8_SLICE_COUNT"] = 5
        mf.additional_precision_control_parameters["CUEST_DFSYMMETRICEXCHANGECOMPUTE_PARAMETERS_INT8_MODULUS_COUNT"] = 5
        test_K = mf.get_k(dm = dm)

        assert cp.max(cp.abs(test_K - ref_K)) < 1e-3
        assert cp.max(cp.abs(test_K - ref_K)) > 1e-5, \
            "It is very likely the low-precision emulation functionality is not turned on, because of an old cuEST version, an old compilation (on CUDA 12), or an old GPU"

    def test_density_fitting_eigenvalue_threshold(self):
        mol = pyscf.M(
            atom = """
                H  1 0 0
                H  0 0 0.1
            """,
            basis = "def2-svp",
            charge = 0,
            spin = 0,
            verbose = 0,
        )

        my_auxbasis = """
            H S
                1.0 1.0
            H S
                1.001 1.0
            H    S
                22.0683430000           0.0530339860
                4.3905712000           0.3946522022
                1.0540787000           0.9172987712
            H    S
                0.2717874000           1.0000000
            H    P
                1.8529979000           1.0000000
            H    P
                0.3881034000           1.0000000
        """

        mf = RHF(mol).density_fit(auxbasis = my_auxbasis)
        mf.with_df.build()

        auxmol = mf.with_df.auxmol
        j2c = auxmol.intor('int2c2e', hermi=1)
        e_j2c, v_j2c = np.linalg.eigh(j2c)

        # The two small eigenvalues are roughly 5e-8
        j2c_threshold = 1e-6

        j2c_1_all_eigenvalue = v_j2c @ np.diag(e_j2c**-1) @ v_j2c.T
        v_j2c = v_j2c[:, e_j2c >= j2c_threshold]
        e_j2c = e_j2c[e_j2c >= j2c_threshold]
        j2c_1_big_eigenvalue = v_j2c @ np.diag(e_j2c**-1) @ v_j2c.T

        from pyscf.df.incore import aux_e2
        j3c = aux_e2(mol, auxmol)

        dm = np.random.rand(mol.nao, mol.nao) * 2 - 1
        dm = dm @ dm.T # symmetric positive definite

        ref_j_all_eigenvalue = np.einsum("pqa,ab,brs,rs->pq", j3c, j2c_1_all_eigenvalue, j3c.transpose(2,0,1), dm)
        ref_j_big_eigenvalue = np.einsum("pqa,ab,brs,rs->pq", j3c, j2c_1_big_eigenvalue, j3c.transpose(2,0,1), dm)
        ref_k_all_eigenvalue = np.einsum("pra,ab,bqs,rs->pq", j3c, j2c_1_all_eigenvalue, j3c.transpose(2,0,1), dm)
        ref_k_big_eigenvalue = np.einsum("pra,ab,bqs,rs->pq", j3c, j2c_1_big_eigenvalue, j3c.transpose(2,0,1), dm)

        mf = RHF(mol).density_fit(auxbasis = my_auxbasis)
        mf = apply_cuest_wrapper(mf)
        assert mf.density_fitting_cutoff == 1e-12

        test_j_all_eigenvalue, test_k_all_eigenvalue = mf.get_jk(dm = dm)
        test_j_all_eigenvalue = test_j_all_eigenvalue.get()
        test_k_all_eigenvalue = test_k_all_eigenvalue.get()

        assert np.max(np.abs(test_j_all_eigenvalue - ref_j_all_eigenvalue)) < 1e-5
        assert np.max(np.abs(test_k_all_eigenvalue - ref_k_all_eigenvalue)) < 1e-5

        mf.density_fitting_cutoff = j2c_threshold

        test_j_big_eigenvalue, test_k_big_eigenvalue = mf.get_jk(dm = dm)
        test_j_big_eigenvalue = test_j_big_eigenvalue.get()
        test_k_big_eigenvalue = test_k_big_eigenvalue.get()

        assert np.max(np.abs(test_j_big_eigenvalue - ref_j_big_eigenvalue)) < 1e-10
        assert np.max(np.abs(test_k_big_eigenvalue - ref_k_big_eigenvalue)) < 1e-10

    def test_rks_vxc_pure_spherical_mo(self):
        mol = self.mol_sph

        nocc = mol.nelectron // 2
        mo_coeff = cp.random.rand(mol.nao, mol.nao) * 2 - 1
        mo_occ = cp.array([2.0] * nocc + [0.0] * (mol.nao - nocc))
        dm = mo_coeff @ cp.diag(mo_occ) @ mo_coeff.T
        dm = tag_array(dm, mo_occ=mo_occ, mo_coeff=mo_coeff)

        mf = RKS(mol, xc = "r2scan")
        mf.grids.atom_grid = (99,590)
        mf.grids.becke_scheme = stratmann
        mf.grids.radii_adjust = None
        mf.grids.build()
        ref_n, ref_exc, ref_vxc = mf._numint.nr_rks(mf.mol, mf.grids, mf.xc, dm)

        mf = RKS(mol, xc = "r2scan")
        mf.grids.atom_grid = (99,590)
        mf = apply_cuest_wrapper(mf)
        test_n, test_exc, test_vxc = mf._numint.nr_rks(mf.mol, mf.grids, mf.xc, dm)

        # assert np.abs(test_n - ref_n) < 1e-16
        assert np.abs(test_exc - ref_exc) < 1e-9
        assert cp.max(cp.abs(test_vxc - ref_vxc)) < 1e-9

    def test_rks_vxc_hybrid_spherical_mo(self):
        mol = self.mol_sph

        nocc = mol.nelectron // 2
        mo_coeff = cp.random.rand(mol.nao, mol.nao) * 2 - 1
        mo_occ = cp.array([2.0] * nocc + [0.0] * (mol.nao - nocc))
        dm = mo_coeff @ cp.diag(mo_occ) @ mo_coeff.T
        dm = tag_array(dm, mo_occ=mo_occ, mo_coeff=mo_coeff)

        mf = RKS(mol, xc = "b3lyp5")
        mf.grids.becke_scheme = stratmann
        mf.grids.radii_adjust = None
        mf.grids.build()
        ref_n, ref_exc, ref_vxc = mf._numint.nr_rks(mf.mol, mf.grids, mf.xc, dm)

        mf = RKS(mol, xc = "b3lyp5")
        mf = apply_cuest_wrapper(mf)
        test_n, test_exc, test_vxc = mf._numint.nr_rks(mf.mol, mf.grids, mf.xc, dm)

        # assert np.abs(test_n - ref_n) < 1e-16
        assert np.abs(test_exc - ref_exc) < 1e-9
        assert cp.max(cp.abs(test_vxc - ref_vxc)) < 1e-9

    def test_rks_vxc_hybrid_cartesian_mo(self):
        mol = self.mol_cart

        nocc = mol.nelectron // 2
        mo_coeff = cp.random.rand(mol.nao, mol.nao) * 2 - 1
        mo_occ = cp.array([2.0] * nocc + [0.0] * (mol.nao - nocc))
        dm = mo_coeff @ cp.diag(mo_occ) @ mo_coeff.T
        dm = tag_array(dm, mo_occ=mo_occ, mo_coeff=mo_coeff)

        mf = RKS(mol, xc = "b3lyp")
        mf.grids.atom_grid = (99,590)
        mf.grids.becke_scheme = stratmann
        mf.grids.radii_adjust = None
        mf.grids.build()
        ref_n, ref_exc, ref_vxc = mf._numint.nr_rks(mf.mol, mf.grids, mf.xc, dm)

        mf = RKS(mol, xc = "b3lyp")
        mf.grids.atom_grid = (99,590)
        mf = apply_cuest_wrapper(mf)
        test_n, test_exc, test_vxc = mf._numint.nr_rks(mf.mol, mf.grids, mf.xc, dm)

        # assert np.abs(test_n - ref_n) < 1e-16
        assert np.abs(test_exc - ref_exc) < 1e-9
        assert cp.max(cp.abs(test_vxc - ref_vxc)) < 1e-9

    def test_rks_vxc_pure_spherical_dm(self):
        mol = self.mol_sph

        nocc = mol.nelectron // 2
        mo_coeff = cp.random.rand(mol.nao, mol.nao) * 2 - 1
        mo_occ = cp.array([2.0] * nocc + [0.0] * (mol.nao - nocc))
        dm = mo_coeff @ cp.diag(mo_occ) @ mo_coeff.T
        # dm = tag_array(dm, mo_occ=mo_occ, mo_coeff=mo_coeff)

        mf = RKS(mol, xc = "b97")
        mf.grids.level = 1
        mf.grids.becke_scheme = stratmann
        mf.grids.radii_adjust = None
        mf.grids.build()
        ref_n, ref_exc, ref_vxc = mf._numint.nr_rks(mf.mol, mf.grids, mf.xc, dm)

        mf = RKS(mol, xc = "b97")
        mf.grids.level = 1
        mf = apply_cuest_wrapper(mf)
        test_n, test_exc, test_vxc = mf._numint.nr_rks(mf.mol, mf.grids, mf.xc, dm)

        # assert np.abs(test_n - ref_n) < 1e-16
        assert np.abs(test_exc - ref_exc) < 1e-9
        assert cp.max(cp.abs(test_vxc - ref_vxc)) < 1e-9

    def test_uks_vxc_pure_spherical_mos(self):
        mol = self.mol_sph

        nocc = mol.nelectron // 2
        mo_coeff = cp.random.rand(2, mol.nao, mol.nao) * 2 - 1
        mo_occ = cp.array([1.0] * nocc + [0.0] * (mol.nao - nocc))
        mo_occ = cp.vstack([mo_occ, mo_occ])
        dm = cp.empty([2, mol.nao, mol.nao])
        for i_dm in range(2):
            dm[i_dm] = mo_coeff[i_dm] @ cp.diag(mo_occ[i_dm]) @ mo_coeff[i_dm].T
        dm = tag_array(dm, mo_occ=mo_occ, mo_coeff=mo_coeff)

        mf = UKS(mol, xc = "pbe")
        mf.grids.atom_grid = (3,6)
        mf.grids.becke_scheme = stratmann
        mf.grids.radii_adjust = None
        mf.grids.build()
        ref_n, ref_exc, ref_vxc = mf._numint.nr_uks(mf.mol, mf.grids, mf.xc, dm)

        mf = UKS(mol, xc = "pbe")
        mf.grids.atom_grid = (3,6)
        mf = apply_cuest_wrapper(mf)
        test_n, test_exc, test_vxc = mf._numint.nr_uks(mf.mol, mf.grids, mf.xc, dm)

        # assert np.abs(test_n - ref_n) < 1e-16
        assert np.abs(test_exc - ref_exc) < 1e-9
        assert cp.max(cp.abs(test_vxc - ref_vxc)) < 1e-9

    def test_uks_vxc_hybrid_spherical_mos(self):
        mol = self.mol_sph

        nocc = mol.nelectron // 2
        mo_coeff = cp.random.rand(2, mol.nao, mol.nao) * 2 - 1
        mo_occa = cp.array([1.0] * nocc + [0.0] * (mol.nao - nocc))
        mo_occb = cp.array([1.0] * (nocc + 1) + [0.0] * (mol.nao - (nocc + 1)))
        mo_occ = cp.vstack([mo_occa, mo_occb])
        dm = cp.empty([2, mol.nao, mol.nao])
        for i_dm in range(2):
            dm[i_dm] = mo_coeff[i_dm] @ cp.diag(mo_occ[i_dm]) @ mo_coeff[i_dm].T
        dm = tag_array(dm, mo_occ=mo_occ, mo_coeff=mo_coeff)

        mf = UKS(mol, xc = "pbe0")
        mf.grids.atom_grid = (99,590)
        mf.grids.prune = None
        mf.grids.becke_scheme = stratmann
        mf.grids.radii_adjust = None
        mf.grids.build()
        ref_n, ref_exc, ref_vxc = mf._numint.nr_uks(mf.mol, mf.grids, mf.xc, dm)

        mf = UKS(mol, xc = "pbe0")
        mf.grids.atom_grid = (99,590)
        mf.grids.prune = None
        mf = apply_cuest_wrapper(mf)
        test_n, test_exc, test_vxc = mf._numint.nr_uks(mf.mol, mf.grids, mf.xc, dm)

        # assert np.abs(test_n - ref_n) < 1e-16
        assert np.abs(test_exc - ref_exc) < 2e-9
        assert cp.max(cp.abs(test_vxc - ref_vxc)) < 1e-9

    def test_uks_vxc_pure_cartesian_mos(self):
        mol = self.mol_cart

        nocc = mol.nelectron // 2
        mo_coeff = cp.random.rand(2, mol.nao, mol.nao) * 2 - 1
        mo_occa = cp.array([1.0] * nocc + [0.0] * (mol.nao - nocc))
        mo_occb = cp.array([1.0] * (nocc + 1) + [0.0] * (mol.nao - (nocc + 1)))
        mo_occ = cp.vstack([mo_occa, mo_occb])
        dm = cp.empty([2, mol.nao, mol.nao])
        for i_dm in range(2):
            dm[i_dm] = mo_coeff[i_dm] @ cp.diag(mo_occ[i_dm]) @ mo_coeff[i_dm].T
        dm = tag_array(dm, mo_occ=mo_occ, mo_coeff=mo_coeff)

        mf = UKS(mol, xc = "m06l")
        mf.grids.atom_grid = (99,590)
        mf.grids.becke_scheme = stratmann
        mf.grids.radii_adjust = None
        mf.grids.build()
        ref_n, ref_exc, ref_vxc = mf._numint.nr_uks(mf.mol, mf.grids, mf.xc, dm)

        mf = UKS(mol, xc = "m06l")
        mf.grids.atom_grid = (99,590)
        mf = apply_cuest_wrapper(mf)
        test_n, test_exc, test_vxc = mf._numint.nr_uks(mf.mol, mf.grids, mf.xc, dm)

        # assert np.abs(test_n - ref_n) < 1e-16
        assert np.abs(test_exc - ref_exc) < 1e-9
        assert cp.max(cp.abs(test_vxc - ref_vxc)) < 1e-9

    def test_uks_vxc_pure_spherical_dms(self):
        mol = self.mol_sph

        nocc = mol.nelectron // 2
        mo_coeff = cp.random.rand(2, mol.nao, mol.nao) * 2 - 1
        mo_occ = cp.array([1.0] * nocc + [0.0] * (mol.nao - nocc))
        mo_occ = cp.vstack([mo_occ, mo_occ])
        dm = cp.empty([2, mol.nao, mol.nao])
        for i_dm in range(2):
            dm[i_dm] = mo_coeff[i_dm] @ cp.diag(mo_occ[i_dm]) @ mo_coeff[i_dm].T
        # dm = tag_array(dm, mo_occ=mo_occ, mo_coeff=mo_coeff)

        mf = UKS(mol, xc = "pbe")
        mf.grids.atom_grid = (99,590)
        mf.grids.becke_scheme = stratmann
        mf.grids.radii_adjust = None
        mf.grids.build()
        ref_n, ref_exc, ref_vxc = mf._numint.nr_uks(mf.mol, mf.grids, mf.xc, dm)

        mf = UKS(mol, xc = "pbe")
        mf.grids.atom_grid = (99,590)
        mf = apply_cuest_wrapper(mf)
        test_n, test_exc, test_vxc = mf._numint.nr_uks(mf.mol, mf.grids, mf.xc, dm)

        # assert np.abs(test_n - ref_n) < 1e-16
        assert np.abs(test_exc - ref_exc) < 1e-9
        assert cp.max(cp.abs(test_vxc - ref_vxc)) < 1e-9

    def test_vv10_spherical_mo(self):
        mol = self.mol_sph

        nocc = mol.nelectron // 2
        mo_coeff = cp.random.rand(mol.nao, mol.nao) * 2 - 1
        mo_occ = cp.array([2.0] * nocc + [0.0] * (mol.nao - nocc))
        dm = mo_coeff @ cp.diag(mo_occ) @ mo_coeff.T
        dm = tag_array(dm, mo_occ=mo_occ, mo_coeff=mo_coeff)

        mf = RKS(mol, xc = "b97mv")
        mf.nlcgrids.atom_grid = (20,86)
        mf.nlcgrids.becke_scheme = stratmann
        mf.nlcgrids.radii_adjust = None
        mf.nlcgrids.build()
        ref_n, ref_enlc, ref_vnlc = mf._numint.nr_nlc_vxc(mol, mf.nlcgrids, mf.xc, dm)

        mf = RKS(mol, xc = "b97mv")
        mf.nlcgrids.atom_grid = (20,86)
        mf = apply_cuest_wrapper(mf)
        test_n, test_enlc, test_vnlc = mf._numint.nr_nlc_vxc(mf.mol, mf.nlcgrids, mf.xc, dm)

        # assert np.abs(test_n - ref_n) < 1e-16
        assert np.abs(test_enlc - ref_enlc) < 1e-8
        assert cp.max(cp.abs(test_vnlc - ref_vnlc)) < 1e-9

    def test_vv10_cartesian_mo(self):
        mol = self.mol_cart

        nocc = mol.nelectron // 2
        mo_coeff = cp.random.rand(mol.nao, mol.nao) * 2 - 1
        mo_occ = cp.array([2.0] * nocc + [0.0] * (mol.nao - nocc))
        dm = mo_coeff @ cp.diag(mo_occ) @ mo_coeff.T
        dm = tag_array(dm, mo_occ=mo_occ, mo_coeff=mo_coeff)

        mf = RKS(mol, xc = "b97mv")
        mf.nlcgrids.atom_grid = (50,194)
        mf.nlcgrids.becke_scheme = stratmann
        mf.nlcgrids.radii_adjust = None
        mf.nlcgrids.build()
        ref_n, ref_enlc, ref_vnlc = mf._numint.nr_nlc_vxc(mol, mf.nlcgrids, mf.xc, dm)

        mf = RKS(mol, xc = "b97mv")
        mf.nlcgrids.atom_grid = (50,194)
        mf = apply_cuest_wrapper(mf)
        test_n, test_enlc, test_vnlc = mf._numint.nr_nlc_vxc(mf.mol, mf.nlcgrids, mf.xc, dm)

        # assert np.abs(test_n - ref_n) < 1e-16
        assert np.abs(test_enlc - ref_enlc) < 1e-8
        assert cp.max(cp.abs(test_vnlc - ref_vnlc)) < 1e-9

    def test_vv10_spherical_dm(self):
        mol = self.mol_sph

        nocc = mol.nelectron // 2
        mo_coeff = cp.random.rand(mol.nao, mol.nao) * 2 - 1
        mo_occ = cp.array([2.0] * nocc + [0.0] * (mol.nao - nocc))
        dm = mo_coeff @ cp.diag(mo_occ) @ mo_coeff.T
        # dm = tag_array(dm, mo_occ=mo_occ, mo_coeff=mo_coeff)

        mf = RKS(mol, xc = "b97mv")
        mf.nlcgrids.atom_grid = (50,194)
        mf.nlcgrids.becke_scheme = stratmann
        mf.nlcgrids.radii_adjust = None
        mf.nlcgrids.build()
        ref_n, ref_enlc, ref_vnlc = mf._numint.nr_nlc_vxc(mol, mf.nlcgrids, mf.xc, dm)

        mf = RKS(mol, xc = "b97mv")
        mf.nlcgrids.atom_grid = (50,194)
        mf = apply_cuest_wrapper(mf)
        test_n, test_enlc, test_vnlc = mf._numint.nr_nlc_vxc(mf.mol, mf.nlcgrids, mf.xc, dm)

        # assert np.abs(test_n - ref_n) < 1e-16
        assert np.abs(test_enlc - ref_enlc) < 1e-7
        assert cp.max(cp.abs(test_vnlc - ref_vnlc)) < 1e-9

    def test_vv10_cartesian_dm(self):
        mol = self.mol_sph

        nocc = mol.nelectron // 2
        mo_coeff = cp.random.rand(mol.nao, mol.nao) * 2 - 1
        mo_occ = cp.array([2.0] * nocc + [0.0] * (mol.nao - nocc))
        dm = mo_coeff @ cp.diag(mo_occ) @ mo_coeff.T
        # dm = tag_array(dm, mo_occ=mo_occ, mo_coeff=mo_coeff)

        mf = RKS(mol, xc = "b97mv")
        mf.nlcgrids.level = 3
        mf.nlcgrids.becke_scheme = stratmann
        mf.nlcgrids.radii_adjust = None
        mf.nlcgrids.build()
        ref_n, ref_enlc, ref_vnlc = mf._numint.nr_nlc_vxc(mol, mf.nlcgrids, mf.xc, dm)

        mf = RKS(mol, xc = "b97mv")
        mf.nlcgrids.level = 3
        mf = apply_cuest_wrapper(mf)
        test_n, test_enlc, test_vnlc = mf._numint.nr_nlc_vxc(mf.mol, mf.nlcgrids, mf.xc, dm)

        # assert np.abs(test_n - ref_n) < 1e-16
        assert np.abs(test_enlc - ref_enlc) < 1e-7
        assert cp.max(cp.abs(test_vnlc - ref_vnlc)) < 1e-9

    def test_vv10_spherical_multiple_mos(self):
        mol = self.mol_sph

        nocc = mol.nelectron // 2
        mo_coeff = cp.random.rand(2, mol.nao, mol.nao) * 2 - 1
        mo_occ = cp.array([1.0] * nocc + [0.0] * (mol.nao - nocc))
        mo_occ = cp.vstack([mo_occ, mo_occ])
        dm = cp.empty([2, mol.nao, mol.nao])
        for i_dm in range(2):
            dm[i_dm] = mo_coeff[i_dm] @ cp.diag(mo_occ[i_dm]) @ mo_coeff[i_dm].T
        dm = tag_array(dm, mo_occ=mo_occ, mo_coeff=mo_coeff)

        mf = RKS(mol, xc = "b97mv")
        mf.nlcgrids.level = 0
        mf.nlcgrids.becke_scheme = stratmann
        mf.nlcgrids.radii_adjust = None
        mf.nlcgrids.build()
        ref_n, ref_enlc, ref_vnlc = mf._numint.nr_nlc_vxc(mol, mf.nlcgrids, mf.xc, dm[0] + dm[1])

        mf = RKS(mol, xc = "b97mv")
        mf.nlcgrids.level = 0
        mf = apply_cuest_wrapper(mf)
        test_n, test_enlc, test_vnlc = mf._numint.nr_nlc_vxc(mf.mol, mf.nlcgrids, mf.xc, dm)

        # assert np.abs(test_n - ref_n) < 1e-16
        assert np.abs(test_enlc - ref_enlc) < 1e-7
        assert cp.max(cp.abs(test_vnlc - ref_vnlc)) < 1e-8

    def test_vv10_spherical_multiple_dms(self):
        mol = self.mol_sph

        nocc = mol.nelectron // 2
        mo_coeff = cp.random.rand(2, mol.nao, mol.nao) * 2 - 1
        mo_occ = cp.array([1.0] * nocc + [0.0] * (mol.nao - nocc))
        mo_occ = cp.vstack([mo_occ, mo_occ])
        dm = cp.empty([2, mol.nao, mol.nao])
        for i_dm in range(2):
            dm[i_dm] = mo_coeff[i_dm] @ cp.diag(mo_occ[i_dm]) @ mo_coeff[i_dm].T
        # dm = tag_array(dm, mo_occ=mo_occ, mo_coeff=mo_coeff)

        mf = RKS(mol, xc = "b97mv")
        mf.nlcgrids.level = 0
        mf.nlcgrids.becke_scheme = stratmann
        mf.nlcgrids.radii_adjust = None
        mf.nlcgrids.build()
        ref_n, ref_enlc, ref_vnlc = mf._numint.nr_nlc_vxc(mol, mf.nlcgrids, mf.xc, dm[0] + dm[1])

        mf = RKS(mol, xc = "b97mv")
        mf.nlcgrids.level = 0
        mf = apply_cuest_wrapper(mf)
        test_n, test_enlc, test_vnlc = mf._numint.nr_nlc_vxc(mf.mol, mf.nlcgrids, mf.xc, dm)

        # assert np.abs(test_n - ref_n) < 1e-16
        assert np.abs(test_enlc - ref_enlc) < 1e-7
        assert cp.max(cp.abs(test_vnlc - ref_vnlc)) < 1e-8

    def test_vv10_spherical_mo_low_precision(self):
        mol = self.mol_sph

        nocc = mol.nelectron // 2
        mo_coeff = cp.random.rand(mol.nao, mol.nao) * 2 - 1
        mo_occ = cp.array([2.0] * nocc + [0.0] * (mol.nao - nocc))
        dm = mo_coeff @ cp.diag(mo_occ) @ mo_coeff.T
        dm = tag_array(dm, mo_occ=mo_occ, mo_coeff=mo_coeff)

        mf = RKS(mol, xc = "b97mv")
        mf.nlcgrids.atom_grid = (20,86)
        mf.nlcgrids.becke_scheme = stratmann
        mf.nlcgrids.radii_adjust = None
        mf.nlcgrids.build()
        ref_n, ref_enlc, ref_vnlc = mf._numint.nr_nlc_vxc(mol, mf.nlcgrids, mf.xc, dm)

        mf = RKS(mol, xc = "b97mv")
        mf.nlcgrids.atom_grid = (20,86)
        mf = apply_cuest_wrapper(mf)
        mf.math_mode = "default"
        test_n, test_enlc, test_vnlc = mf._numint.nr_nlc_vxc(mf.mol, mf.nlcgrids, mf.xc, dm)

        # # The precision is not significantly lower with low precision
        # assert np.abs(test_n - ref_n) < 1e-16
        assert np.abs(test_enlc - ref_enlc) < 1e-8
        assert cp.max(cp.abs(test_vnlc - ref_vnlc)) < 1e-8

    def test_vv10_cartesian_mo_low_precision(self):
        mol = self.mol_cart

        nocc = mol.nelectron // 2
        mo_coeff = cp.random.rand(mol.nao, mol.nao) * 2 - 1
        mo_occ = cp.array([2.0] * nocc + [0.0] * (mol.nao - nocc))
        dm = mo_coeff @ cp.diag(mo_occ) @ mo_coeff.T
        dm = tag_array(dm, mo_occ=mo_occ, mo_coeff=mo_coeff)

        mf = RKS(mol, xc = "b97mv")
        mf.nlcgrids.atom_grid = (50,194)
        mf.nlcgrids.becke_scheme = stratmann
        mf.nlcgrids.radii_adjust = None
        mf.nlcgrids.build()
        ref_n, ref_enlc, ref_vnlc = mf._numint.nr_nlc_vxc(mol, mf.nlcgrids, mf.xc, dm)

        mf = RKS(mol, xc = "b97mv")
        mf.nlcgrids.atom_grid = (50,194)
        mf = apply_cuest_wrapper(mf)
        mf.math_mode = "default"
        test_n, test_enlc, test_vnlc = mf._numint.nr_nlc_vxc(mf.mol, mf.nlcgrids, mf.xc, dm)

        # assert np.abs(test_n - ref_n) < 1e-16
        assert np.abs(test_enlc - ref_enlc) < 1e-8
        assert cp.max(cp.abs(test_vnlc - ref_vnlc)) < 1e-9

    def test_vv10_spherical_multiple_mos_low_precision(self):
        mol = self.mol_sph

        nocc = mol.nelectron // 2
        mo_coeff = cp.random.rand(2, mol.nao, mol.nao) * 2 - 1
        mo_occ = cp.array([1.0] * nocc + [0.0] * (mol.nao - nocc))
        mo_occ = cp.vstack([mo_occ, mo_occ])
        dm = cp.empty([2, mol.nao, mol.nao])
        for i_dm in range(2):
            dm[i_dm] = mo_coeff[i_dm] @ cp.diag(mo_occ[i_dm]) @ mo_coeff[i_dm].T
        dm = tag_array(dm, mo_occ=mo_occ, mo_coeff=mo_coeff)

        mf = RKS(mol, xc = "b97mv")
        mf.nlcgrids.level = 0
        mf.nlcgrids.becke_scheme = stratmann
        mf.nlcgrids.radii_adjust = None
        mf.nlcgrids.build()
        ref_n, ref_enlc, ref_vnlc = mf._numint.nr_nlc_vxc(mol, mf.nlcgrids, mf.xc, dm[0] + dm[1])

        mf = RKS(mol, xc = "b97mv")
        mf.nlcgrids.level = 0
        mf = apply_cuest_wrapper(mf)
        mf.math_mode = "default"
        test_n, test_enlc, test_vnlc = mf._numint.nr_nlc_vxc(mf.mol, mf.nlcgrids, mf.xc, dm)

        # assert np.abs(test_n - ref_n) < 1e-16
        assert np.abs(test_enlc - ref_enlc) < 1e-7
        assert cp.max(cp.abs(test_vnlc - ref_vnlc)) < 1e-8

    def test_vv10_cartesian_multiple_mos_low_precision(self):
        mol = self.mol_cart

        nocc = mol.nelectron // 2
        mo_coeff = cp.random.rand(2, mol.nao, mol.nao) * 2 - 1
        mo_occ = cp.array([1.0] * nocc + [0.0] * (mol.nao - nocc))
        mo_occ = cp.vstack([mo_occ, mo_occ])
        dm = cp.empty([2, mol.nao, mol.nao])
        for i_dm in range(2):
            dm[i_dm] = mo_coeff[i_dm] @ cp.diag(mo_occ[i_dm]) @ mo_coeff[i_dm].T
        dm = tag_array(dm, mo_occ=mo_occ, mo_coeff=mo_coeff)

        mf = RKS(mol, xc = "b97mv")
        mf.nlcgrids.level = 0
        mf.nlcgrids.becke_scheme = stratmann
        mf.nlcgrids.radii_adjust = None
        mf.nlcgrids.build()
        ref_n, ref_enlc, ref_vnlc = mf._numint.nr_nlc_vxc(mol, mf.nlcgrids, mf.xc, dm[0] + dm[1])

        mf = RKS(mol, xc = "b97mv")
        mf.nlcgrids.level = 0
        mf = apply_cuest_wrapper(mf)
        mf.math_mode = "default"
        test_n, test_enlc, test_vnlc = mf._numint.nr_nlc_vxc(mf.mol, mf.nlcgrids, mf.xc, dm)

        # assert np.abs(test_n - ref_n) < 1e-16
        assert np.abs(test_enlc - ref_enlc) < 1e-7
        assert cp.max(cp.abs(test_vnlc - ref_vnlc)) < 1e-8

    def test_customized_grid_setup_default(self):
        mol = pyscf.M(
            atom = """
                C      0.000000     0.000000     0.000000
                H      0.000000     0.000000     1.090000
                F      1.282000     0.000000    -0.453000
                F     -0.641000     1.110000    -0.453000
                Cl    -0.834000    -1.445000    -0.590000
            """,
            basis = "def2-TZVP",
            verbose = 0,
        )

        nocc = mol.nelectron // 2
        mo_coeff = cp.random.rand(mol.nao, mol.nao) * 2 - 1
        mo_occ = cp.array([2.0] * nocc + [0.0] * (mol.nao - nocc))
        dm = mo_coeff @ cp.diag(mo_occ) @ mo_coeff.T
        dm = tag_array(dm, mo_occ=mo_occ, mo_coeff=mo_coeff)

        mf = RKS(mol, xc = "pbe")
        mf.grids.atom_grid = {'default': (6, 6), 'F': (66, 266)}
        mf.grids.becke_scheme = stratmann
        mf.grids.radii_adjust = None
        mf.grids.build()
        ref_n, ref_exc, ref_vxc = mf._numint.nr_rks(mf.mol, mf.grids, mf.xc, dm)

        mf = RKS(mol, xc = "pbe")
        mf.grids.atom_grid = {'default': (6, 6), 'F': (66, 266)}
        mf = apply_cuest_wrapper(mf)
        test_n, test_exc, test_vxc = mf._numint.nr_rks(mf.mol, mf.grids, mf.xc, dm)

        # assert np.abs(test_n - ref_n) < 1e-16
        assert np.abs(test_exc - ref_exc) < 1e-9
        assert cp.max(cp.abs(test_vxc - ref_vxc)) < 1e-9

    def test_pcm_spherical_cpcm(self):
        mol = self.mol_sph

        dm = cp.random.rand(mol.nao, mol.nao) * 2 - 1

        solvent = pcm.PCM(mol)
        solvent.lebedev_order = 19
        solvent.method = "C-PCM"
        solvent.surface_discretization_method = "ISWIG"

        ref_epcm, ref_vpcm = solvent.kernel(dm)
        ref_q = solvent._intermediates['q']

        mf = RHF(mol).PCM()
        mf.with_solvent.lebedev_order = 19
        mf.with_solvent.method = "C-PCM"
        mf.with_solvent.surface_discretization_method = "ISWIG"
        mf = apply_cuest_wrapper(mf)

        test_epcm, test_vpcm = mf.with_solvent.kernel(dm)
        test_q = mf.with_solvent._intermediates['q']

        assert np.abs(test_epcm - ref_epcm) < 2e-8
        assert cp.max(cp.abs(test_vpcm - ref_vpcm)) < 1e-8

        # The removal of nonzero element is because pyscf and cuest stores different number of pcm grids, cuest keeps all zero-weight grids, while pyscf removes them.
        # The sorting is because pyscf and cuest has different order of pcm grids.
        # The negative sign is because cuest is using a different convention of pcm charge. Only charge is affected, energy and Fock matrix is unaffected.
        nonzero_charge_threshold = 1e-8
        test_q = test_q[cp.abs(test_q) > nonzero_charge_threshold]
        test_q = cp.sort(test_q)
        ref_q = ref_q[cp.abs(ref_q) > nonzero_charge_threshold]
        ref_q = cp.sort(-ref_q)
        assert cp.max(cp.abs(test_q - ref_q)) < 1e-9

    def test_pcm_cartesian_cpcm(self):
        mol = self.mol_cart

        dm = np.random.rand(mol.nao, mol.nao) * 2 - 1

        solvent = pcm.PCM(mol)
        solvent.lebedev_order = 19
        solvent.method = "C-PCM"
        solvent.surface_discretization_method = "ISWIG"

        ref_epcm, ref_vpcm = solvent.kernel(dm)
        ref_q = solvent._intermediates['q']

        mf = RHF(mol).PCM()
        mf.with_solvent.lebedev_order = 19
        mf.with_solvent.method = "C-PCM"
        mf.with_solvent.surface_discretization_method = "ISWIG"
        mf = apply_cuest_wrapper(mf)

        test_epcm, test_vpcm = mf.with_solvent.kernel(dm)
        test_q = mf.with_solvent._intermediates['q']

        assert np.abs(test_epcm - ref_epcm) < 1e-7
        assert cp.max(cp.abs(test_vpcm - ref_vpcm)) < 1e-7

        # The removal of nonzero element is because pyscf and cuest stores different number of pcm grids, cuest keeps all zero-weight grids, while pyscf removes them.
        # The sorting is because pyscf and cuest has different order of pcm grids.
        # The negative sign is because cuest is using a different convention of pcm charge. Only charge is affected, energy and Fock matrix is unaffected.
        nonzero_charge_threshold = 1e-8
        test_q = test_q[cp.abs(test_q) > nonzero_charge_threshold]
        test_q = cp.sort(test_q)
        ref_q = ref_q[cp.abs(ref_q) > nonzero_charge_threshold]
        ref_q = cp.sort(-ref_q)
        assert cp.max(cp.abs(test_q - ref_q)) < 1e-8

    def test_pcm_spherical_cosmo(self):
        mol = self.mol_sph

        dm = cp.random.rand(mol.nao, mol.nao) * 2 - 1

        solvent = pcm.PCM(mol)
        solvent.lebedev_order = 19
        solvent.method = "COSMO"
        solvent.surface_discretization_method = "ISWIG"

        ref_epcm, ref_vpcm = solvent.kernel(dm)
        ref_q = solvent._intermediates['q']

        mf = RHF(mol).PCM()
        mf.with_solvent.lebedev_order = 19
        mf.with_solvent.method = "COSMO"
        mf.with_solvent.surface_discretization_method = "ISWIG"
        mf = apply_cuest_wrapper(mf)

        test_epcm, test_vpcm = mf.with_solvent.kernel(dm)
        test_q = mf.with_solvent._intermediates['q']

        assert np.abs(test_epcm - ref_epcm) < 2e-8
        assert cp.max(cp.abs(test_vpcm - ref_vpcm)) < 1e-8

        # The removal of nonzero element is because pyscf and cuest stores different number of pcm grids, cuest keeps all zero-weight grids, while pyscf removes them.
        # The sorting is because pyscf and cuest has different order of pcm grids.
        # The negative sign is because cuest is using a different convention of pcm charge. Only charge is affected, energy and Fock matrix is unaffected.
        nonzero_charge_threshold = 1e-8
        test_q = test_q[cp.abs(test_q) > nonzero_charge_threshold]
        test_q = cp.sort(test_q)
        ref_q = ref_q[cp.abs(ref_q) > nonzero_charge_threshold]
        ref_q = cp.sort(-ref_q)
        assert cp.max(cp.abs(test_q - ref_q)) < 1e-9

    def test_pcm_spherical_cpcm_multiple_dms(self):
        mol = self.mol_sph

        dm = cp.random.rand(2, mol.nao, mol.nao) * 2 - 1

        solvent = pcm.PCM(mol)
        solvent.lebedev_order = 19
        solvent.method = "COSMO"
        solvent.surface_discretization_method = "ISWIG"

        ref_epcm, ref_vpcm = solvent.kernel(dm)
        ref_q = solvent._intermediates['q']

        mf = RHF(mol).PCM()
        mf.with_solvent.lebedev_order = 19
        mf.with_solvent.method = "COSMO"
        mf.with_solvent.surface_discretization_method = "ISWIG"
        mf = apply_cuest_wrapper(mf)

        test_epcm, test_vpcm = mf.with_solvent.kernel(dm)
        test_q = mf.with_solvent._intermediates['q']

        assert np.abs(test_epcm - ref_epcm) < 2e-8
        assert cp.max(cp.abs(test_vpcm - ref_vpcm)) < 1e-8

        # The removal of nonzero element is because pyscf and cuest stores different number of pcm grids, cuest keeps all zero-weight grids, while pyscf removes them.
        # The sorting is because pyscf and cuest has different order of pcm grids.
        # The negative sign is because cuest is using a different convention of pcm charge. Only charge is affected, energy and Fock matrix is unaffected.
        nonzero_charge_threshold = 1e-8
        test_q = test_q[cp.abs(test_q) > nonzero_charge_threshold]
        test_q = cp.sort(test_q)
        ref_q = ref_q[cp.abs(ref_q) > nonzero_charge_threshold]
        ref_q = cp.sort(-ref_q)
        assert cp.max(cp.abs(test_q - ref_q)) < 2e-9

    def test_hcore_ecp_spherical(self):
        mf = RHF(self.mol_ecp)
        ref_Hcore = mf.get_hcore()

        mf = apply_cuest_wrapper(mf)
        test_Hcore = mf.get_hcore()

        assert cp.max(cp.abs(test_Hcore - ref_Hcore)) < 1e-5

    def test_hcore_ecp_cartesian(self):
        mf = RHF(self.mol_ecp_cart)
        ref_Hcore = mf.get_hcore()

        mf = apply_cuest_wrapper(mf)
        test_Hcore = mf.get_hcore()

        assert cp.max(cp.abs(test_Hcore - ref_Hcore)) < 1e-5

    def test_df_mo_hf_reconstruct_j3c_spherical(self):
        mol = self.mol_sph
        auxbasis = self.auxbasis

        mf = RHF(mol).density_fit(auxbasis = auxbasis)
        mf.with_df.build()
        nao = mol.nao
        naux = mf.with_df.auxmol.nao

        dm = cp.random.rand(nao, nao) * 2 - 1

        ref_J, ref_K = mf.get_jk(dm = dm, hermi = 0)

        mf.with_df.build()
        _cderi = mf.with_df._cderi
        _cderi = _cderi[0]
        _cderi_idx = mf.with_df._cderi_idx
        pair_addresses, diag_addrs = _cderi_idx
        pair_address_i = pair_addresses // nao
        pair_address_j = pair_addresses % nao

        ref_j3c = cp.zeros((naux, nao, nao))

        factors = cp.ones(pair_addresses.shape[0])
        factors[diag_addrs] = 0.5

        for i_pair in range(pair_addresses.shape[0]):
            i = pair_address_i[i_pair]
            j = pair_address_j[i_pair]
            factor = factors[i_pair]
            ref_j3c[:, i, j] += factor * _cderi[:, i_pair]
            ref_j3c[:, j, i] += factor * _cderi[:, i_pair]

        mf = RHF(mol).density_fit(auxbasis = auxbasis)
        mf = apply_cuest_wrapper(mf)

        Cleft = cp.eye(nao)
        Cright = cp.eye(nao)

        test_j3c = mf.df_mo_integral(Cleft, Cright)
        assert test_j3c.shape == (naux, nao, nao)

        test_J = cp.einsum("pij,pkl,kl->ij", test_j3c, test_j3c, dm)
        test_K = cp.einsum("pij,pkl,jl->ik", test_j3c, test_j3c, dm)

        assert cp.max(cp.abs(test_J - ref_J)) < 1e-10
        assert cp.max(cp.abs(test_K - ref_K)) < 1e-10

        mo_i = cp.random.rand(nao, 3) * 2 - 1
        mo_j = cp.random.rand(nao, 5) * 2 - 1
        mo_k = cp.random.rand(nao, 7) * 2 - 1
        mo_l = cp.random.rand(nao, 11) * 2 - 1

        ref_j3c_mo_ij = cp.einsum("puv,ui,vj->pij", ref_j3c, mo_i, mo_j)
        ref_j3c_mo_kl = cp.einsum("puv,uk,vl->pkl", ref_j3c, mo_k, mo_l)
        ref_j4c_mo = cp.einsum("pij,pkl->ijkl", ref_j3c_mo_ij, ref_j3c_mo_kl)

        test_j3c_mo_ij = mf.df_mo_integral(mo_i, mo_j)
        test_j3c_mo_kl = mf.df_mo_integral(mo_k, mo_l)
        test_j4c_mo = cp.einsum("pij,pkl->ijkl", test_j3c_mo_ij, test_j3c_mo_kl)

        assert cp.max(cp.abs(test_j4c_mo - ref_j4c_mo)) < 1e-9

    def test_df_mo_hf_reconstruct_j3c_cartesian(self):
        mol = self.mol_cart
        auxbasis = self.auxbasis

        mf = RHF(mol).density_fit(auxbasis = auxbasis)
        mf.with_df.build()
        nao = mol.nao
        naux = mf.with_df.auxmol.nao

        dm = cp.random.rand(nao, nao) * 2 - 1

        ref_J, ref_K = mf.get_jk(dm = dm, hermi = 0)

        mf = RHF(mol).density_fit(auxbasis = auxbasis)
        mf = apply_cuest_wrapper(mf)

        Cleft = cp.eye(nao)
        Cright = cp.eye(nao)

        test_j3c = mf.df_mo_integral(Cleft, Cright)
        assert test_j3c.shape[1:] == (nao, nao)
        assert test_j3c.shape[0] < naux # Cuest uses spherical auxbasis, pyscf uses cartesian auxbasis

        test_J = cp.einsum("pij,pkl,kl->ij", test_j3c, test_j3c, dm)
        test_K = cp.einsum("pij,pkl,jl->ik", test_j3c, test_j3c, dm)

        assert cp.max(cp.abs(test_J - ref_J)) < 1e-1 # The different auxasis leads to very different J and K
        assert cp.max(cp.abs(test_K - ref_K)) < 1e-1

    def test_df_mo_arbitrary_reconstruct_j3c_for_k(self):
        mol = self.mol_sph
        auxbasis = self.auxbasis

        omega = 0.3
        lr_factor = 0.4
        sr_factor = 0.5

        mf = RHF(mol).density_fit(auxbasis = auxbasis)
        mf.with_df.build()
        nao = mol.nao
        auxmol = mf.with_df.auxmol
        naux = auxmol.nao

        dm = cp.random.rand(nao, nao) * 2 - 1

        from gpu4pyscf.df.int3c2e_bdiv import int2c2e
        j2c_mr = int2c2e(auxmol, omega = omega, lr_factor = lr_factor, sr_factor = sr_factor)
        j2c_fr = int2c2e(auxmol, omega = 0)

        from gpu4pyscf.df.int3c2e_bdiv import aux_e2
        j3c_fr = aux_e2(mol, auxmol, omega = 0)
        j3c_fr = j3c_fr.transpose(2, 0, 1)

        fitting_cutoff = 1e-12

        j2c_mr_lambda, j2c_mr_X = cp.linalg.eigh(j2c_mr)
        j2c_mr_X = j2c_mr_X[:, j2c_mr_lambda >= fitting_cutoff]
        j2c_mr_lambda = j2c_mr_lambda[j2c_mr_lambda >= 1e-12]
        j2c_mr_half = cp.diag(cp.sqrt(j2c_mr_lambda)) @ j2c_mr_X.T

        j2c_fr_lambda, j2c_fr_X = cp.linalg.eigh(j2c_fr)
        j2c_fr_X = j2c_fr_X[:, j2c_fr_lambda >= 1e-12]
        j2c_fr_lambda = j2c_fr_lambda[j2c_fr_lambda >= 1e-12]
        j2c_fr_inv = j2c_fr_X @ cp.diag(1 / j2c_fr_lambda) @ j2c_fr_X.T

        ref_j3c = cp.einsum("pq,qij->pij", j2c_mr_half @ j2c_fr_inv, j3c_fr)

        mf = RHF(mol).density_fit(auxbasis = auxbasis)
        mf = apply_cuest_wrapper(mf)

        Cleft = cp.eye(nao)
        Cright = cp.eye(nao)

        test_j3c = mf.df_mo_integral(Cleft, Cright, omega = omega, lr_factor = lr_factor, sr_factor = sr_factor)
        assert test_j3c.shape == (naux, nao, nao)

        ref_J = cp.einsum("pij,pkl,kl->ij", ref_j3c, ref_j3c, dm)
        ref_K = cp.einsum("pij,pkl,jl->ik", ref_j3c, ref_j3c, dm)

        test_J = cp.einsum("pij,pkl,kl->ij", test_j3c, test_j3c, dm)
        test_K = cp.einsum("pij,pkl,jl->ik", test_j3c, test_j3c, dm)

        assert cp.max(cp.abs(test_J - ref_J)) < 2e-8
        assert cp.max(cp.abs(test_K - ref_K)) < 2e-8

        mo_i = cp.random.rand(nao, 11) * 2 - 1
        mo_j = cp.random.rand(nao, 7) * 2 - 1
        mo_k = cp.random.rand(nao, 5) * 2 - 1
        mo_l = cp.random.rand(nao, 3) * 2 - 1

        ref_j3c_mo_ij = cp.einsum("puv,ui,vj->pij", ref_j3c, mo_i, mo_j)
        ref_j3c_mo_kl = cp.einsum("puv,uk,vl->pkl", ref_j3c, mo_k, mo_l)
        ref_j4c_mo = cp.einsum("pij,pkl->ijkl", ref_j3c_mo_ij, ref_j3c_mo_kl)

        test_j3c_mo_ij = mf.df_mo_integral(mo_i, mo_j, omega = omega, lr_factor = lr_factor, sr_factor = sr_factor)
        test_j3c_mo_kl = mf.df_mo_integral(mo_k, mo_l, omega = omega, lr_factor = lr_factor, sr_factor = sr_factor)
        test_j4c_mo = cp.einsum("pij,pkl->ijkl", test_j3c_mo_ij, test_j3c_mo_kl)

        assert cp.max(cp.abs(test_j4c_mo - ref_j4c_mo)) < 3e-7

    def test_df_mo_long_range_reconstruct_j3c_for_k(self):
        mol = self.mol_sph
        auxbasis = self.auxbasis

        # LC-wPBE
        omega = 0.4
        lr_factor = 1.0
        sr_factor = 0.0

        mf = RHF(mol).density_fit(auxbasis = auxbasis)
        mf.with_df.build()
        nao = mol.nao
        auxmol = mf.with_df.auxmol
        naux = auxmol.nao

        dm = cp.random.rand(nao, nao) * 2 - 1

        from gpu4pyscf.df.int3c2e_bdiv import int2c2e
        j2c_mr = int2c2e(auxmol, omega = omega, lr_factor = lr_factor, sr_factor = sr_factor)
        j2c_fr = int2c2e(auxmol, omega = 0)

        from gpu4pyscf.df.int3c2e_bdiv import aux_e2
        j3c_fr = aux_e2(mol, auxmol, omega = 0)
        j3c_fr = j3c_fr.transpose(2, 0, 1)

        fitting_cutoff = 1e-12

        j2c_mr_lambda, j2c_mr_X = cp.linalg.eigh(j2c_mr)
        j2c_mr_X = j2c_mr_X[:, j2c_mr_lambda >= fitting_cutoff]
        j2c_mr_lambda = j2c_mr_lambda[j2c_mr_lambda >= 1e-12]
        j2c_mr_half = cp.diag(cp.sqrt(j2c_mr_lambda)) @ j2c_mr_X.T

        j2c_fr_lambda, j2c_fr_X = cp.linalg.eigh(j2c_fr)
        j2c_fr_X = j2c_fr_X[:, j2c_fr_lambda >= 1e-12]
        j2c_fr_lambda = j2c_fr_lambda[j2c_fr_lambda >= 1e-12]
        j2c_fr_inv = j2c_fr_X @ cp.diag(1 / j2c_fr_lambda) @ j2c_fr_X.T

        ref_j3c = cp.einsum("pq,qij->pij", j2c_mr_half @ j2c_fr_inv, j3c_fr)

        mf = RHF(mol).density_fit(auxbasis = auxbasis)
        mf = apply_cuest_wrapper(mf)

        Cleft = cp.eye(nao)
        Cright = cp.eye(nao)

        test_j3c = mf.df_mo_integral(Cleft, Cright, omega = omega, lr_factor = lr_factor, sr_factor = sr_factor)
        assert test_j3c.shape == (naux, nao, nao)

        ref_J = cp.einsum("pij,pkl,kl->ij", ref_j3c, ref_j3c, dm)
        ref_K = cp.einsum("pij,pkl,jl->ik", ref_j3c, ref_j3c, dm)

        test_J = cp.einsum("pij,pkl,kl->ij", test_j3c, test_j3c, dm)
        test_K = cp.einsum("pij,pkl,jl->ik", test_j3c, test_j3c, dm)

        assert cp.max(cp.abs(test_J - ref_J)) < 3e-8
        assert cp.max(cp.abs(test_K - ref_K)) < 3e-8

        mo_i = cp.random.rand(nao, 11) * 2 - 1
        mo_j = cp.random.rand(nao, 7) * 2 - 1
        mo_k = cp.random.rand(nao, 5) * 2 - 1
        mo_l = cp.random.rand(nao, 3) * 2 - 1

        ref_j3c_mo_ij = cp.einsum("puv,ui,vj->pij", ref_j3c, mo_i, mo_j)
        ref_j3c_mo_kl = cp.einsum("puv,uk,vl->pkl", ref_j3c, mo_k, mo_l)
        ref_j4c_mo = cp.einsum("pij,pkl->ijkl", ref_j3c_mo_ij, ref_j3c_mo_kl)

        test_j3c_mo_ij = mf.df_mo_integral(mo_i, mo_j, omega = omega, lr_factor = lr_factor, sr_factor = sr_factor)
        test_j3c_mo_kl = mf.df_mo_integral(mo_k, mo_l, omega = omega, lr_factor = lr_factor, sr_factor = sr_factor)
        test_j4c_mo = cp.einsum("pij,pkl->ijkl", test_j3c_mo_ij, test_j3c_mo_kl)

        assert cp.max(cp.abs(test_j4c_mo - ref_j4c_mo)) < 3e-7

    def test_df_mo_short_range_reconstruct_j3c_for_k(self):
        mol = self.mol_sph
        auxbasis = self.auxbasis

        # HSE06
        omega = 0.11
        lr_factor = 0.0
        sr_factor = 0.25

        mf = RHF(mol).density_fit(auxbasis = auxbasis)
        mf.with_df.build()
        nao = mol.nao
        auxmol = mf.with_df.auxmol
        naux = auxmol.nao

        dm = cp.random.rand(nao, nao) * 2 - 1

        from gpu4pyscf.df.int3c2e_bdiv import int2c2e
        j2c_mr = int2c2e(auxmol, omega = omega, lr_factor = lr_factor, sr_factor = sr_factor)
        j2c_fr = int2c2e(auxmol, omega = 0)

        from gpu4pyscf.df.int3c2e_bdiv import aux_e2
        j3c_fr = aux_e2(mol, auxmol, omega = 0)
        j3c_fr = j3c_fr.transpose(2, 0, 1)

        fitting_cutoff = 1e-12

        j2c_mr_lambda, j2c_mr_X = cp.linalg.eigh(j2c_mr)
        j2c_mr_X = j2c_mr_X[:, j2c_mr_lambda >= fitting_cutoff]
        j2c_mr_lambda = j2c_mr_lambda[j2c_mr_lambda >= 1e-12]
        j2c_mr_half = cp.diag(cp.sqrt(j2c_mr_lambda)) @ j2c_mr_X.T

        j2c_fr_lambda, j2c_fr_X = cp.linalg.eigh(j2c_fr)
        j2c_fr_X = j2c_fr_X[:, j2c_fr_lambda >= 1e-12]
        j2c_fr_lambda = j2c_fr_lambda[j2c_fr_lambda >= 1e-12]
        j2c_fr_inv = j2c_fr_X @ cp.diag(1 / j2c_fr_lambda) @ j2c_fr_X.T

        ref_j3c = cp.einsum("pq,qij->pij", j2c_mr_half @ j2c_fr_inv, j3c_fr)

        mf = RHF(mol).density_fit(auxbasis = auxbasis)
        mf = apply_cuest_wrapper(mf)

        Cleft = cp.eye(nao)
        Cright = cp.eye(nao)

        test_j3c = mf.df_mo_integral(Cleft, Cright, omega = omega, lr_factor = lr_factor, sr_factor = sr_factor)
        assert test_j3c.shape == (naux, nao, nao)

        ref_J = cp.einsum("pij,pkl,kl->ij", ref_j3c, ref_j3c, dm)
        ref_K = cp.einsum("pij,pkl,jl->ik", ref_j3c, ref_j3c, dm)

        test_J = cp.einsum("pij,pkl,kl->ij", test_j3c, test_j3c, dm)
        test_K = cp.einsum("pij,pkl,jl->ik", test_j3c, test_j3c, dm)

        assert cp.max(cp.abs(test_J - ref_J)) < 2e-8
        assert cp.max(cp.abs(test_K - ref_K)) < 2e-8

        mo_i = cp.random.rand(nao, 11) * 2 - 1
        mo_j = cp.random.rand(nao, 7) * 2 - 1
        mo_k = cp.random.rand(nao, 5) * 2 - 1
        mo_l = cp.random.rand(nao, 3) * 2 - 1

        ref_j3c_mo_ij = cp.einsum("puv,ui,vj->pij", ref_j3c, mo_i, mo_j)
        ref_j3c_mo_kl = cp.einsum("puv,uk,vl->pkl", ref_j3c, mo_k, mo_l)
        ref_j4c_mo = cp.einsum("pij,pkl->ijkl", ref_j3c_mo_ij, ref_j3c_mo_kl)

        test_j3c_mo_ij = mf.df_mo_integral(mo_i, mo_j, omega = omega, lr_factor = lr_factor, sr_factor = sr_factor)
        test_j3c_mo_kl = mf.df_mo_integral(mo_k, mo_l, omega = omega, lr_factor = lr_factor, sr_factor = sr_factor)
        test_j4c_mo = cp.einsum("pij,pkl->ijkl", test_j3c_mo_ij, test_j3c_mo_kl)

        assert cp.max(cp.abs(test_j4c_mo - ref_j4c_mo)) < 1e-7

    def test_df_mo_full_range_reconstruct_j3c_for_k(self):
        mol = self.mol_sph
        auxbasis = self.auxbasis

        # B3LYP
        omega = 0.0
        lr_factor = 0.2
        sr_factor = 0.2

        mf = RHF(mol).density_fit(auxbasis = auxbasis)
        mf.with_df.build()
        nao = mol.nao
        auxmol = mf.with_df.auxmol
        naux = auxmol.nao

        dm = cp.random.rand(nao, nao) * 2 - 1

        from gpu4pyscf.df.int3c2e_bdiv import int2c2e
        j2c_mr = int2c2e(auxmol, omega = omega, lr_factor = lr_factor, sr_factor = sr_factor)
        j2c_fr = int2c2e(auxmol, omega = 0)

        from gpu4pyscf.df.int3c2e_bdiv import aux_e2
        j3c_fr = aux_e2(mol, auxmol, omega = 0)
        j3c_fr = j3c_fr.transpose(2, 0, 1)

        fitting_cutoff = 1e-12

        j2c_mr_lambda, j2c_mr_X = cp.linalg.eigh(j2c_mr)
        j2c_mr_X = j2c_mr_X[:, j2c_mr_lambda >= fitting_cutoff]
        j2c_mr_lambda = j2c_mr_lambda[j2c_mr_lambda >= 1e-12]
        j2c_mr_half = cp.diag(cp.sqrt(j2c_mr_lambda)) @ j2c_mr_X.T

        j2c_fr_lambda, j2c_fr_X = cp.linalg.eigh(j2c_fr)
        j2c_fr_X = j2c_fr_X[:, j2c_fr_lambda >= 1e-12]
        j2c_fr_lambda = j2c_fr_lambda[j2c_fr_lambda >= 1e-12]
        j2c_fr_inv = j2c_fr_X @ cp.diag(1 / j2c_fr_lambda) @ j2c_fr_X.T

        ref_j3c = cp.einsum("pq,qij->pij", j2c_mr_half @ j2c_fr_inv, j3c_fr)

        mf = RHF(mol).density_fit(auxbasis = auxbasis)
        mf = apply_cuest_wrapper(mf)

        Cleft = cp.eye(nao)
        Cright = cp.eye(nao)

        test_j3c = mf.df_mo_integral(Cleft, Cright, omega = omega, lr_factor = lr_factor, sr_factor = sr_factor)
        assert test_j3c.shape == (naux, nao, nao)

        ref_J = cp.einsum("pij,pkl,kl->ij", ref_j3c, ref_j3c, dm)
        ref_K = cp.einsum("pij,pkl,jl->ik", ref_j3c, ref_j3c, dm)

        test_J = cp.einsum("pij,pkl,kl->ij", test_j3c, test_j3c, dm)
        test_K = cp.einsum("pij,pkl,jl->ik", test_j3c, test_j3c, dm)

        assert cp.max(cp.abs(test_J - ref_J)) < 2e-8
        assert cp.max(cp.abs(test_K - ref_K)) < 2e-8

        mo_i = cp.random.rand(nao, 11) * 2 - 1
        mo_j = cp.random.rand(nao, 7) * 2 - 1
        mo_k = cp.random.rand(nao, 5) * 2 - 1
        mo_l = cp.random.rand(nao, 3) * 2 - 1

        ref_j3c_mo_ij = cp.einsum("puv,ui,vj->pij", ref_j3c, mo_i, mo_j)
        ref_j3c_mo_kl = cp.einsum("puv,uk,vl->pkl", ref_j3c, mo_k, mo_l)
        ref_j4c_mo = cp.einsum("pij,pkl->ijkl", ref_j3c_mo_ij, ref_j3c_mo_kl)

        test_j3c_mo_ij = mf.df_mo_integral(mo_i, mo_j, omega = omega, lr_factor = lr_factor, sr_factor = sr_factor)
        test_j3c_mo_kl = mf.df_mo_integral(mo_k, mo_l, omega = omega, lr_factor = lr_factor, sr_factor = sr_factor)
        test_j4c_mo = cp.einsum("pij,pkl->ijkl", test_j3c_mo_ij, test_j3c_mo_kl)

        assert cp.max(cp.abs(test_j4c_mo - ref_j4c_mo)) < 1e-7

    def test_range_separated_jk_pbe0_get_veff(self):
        mol = self.mol_sph
        auxbasis = self.auxbasis

        mf = RKS(mol, xc = "PBE0").density_fit(auxbasis = auxbasis)
        mf.grids.atom_grid = (50,194)
        mf.grids.becke_scheme = stratmann
        mf.grids.radii_adjust = None

        nao = mol.nao
        dm = cp.random.rand(nao, nao) * 2 - 1
        dm = dm @ dm.T # symmetric positive definite

        ref_Fock_2e = mf.get_veff(dm = dm)

        mf = RKS(mol, xc = "PBE0").density_fit(auxbasis = auxbasis)
        mf.grids.atom_grid = (50,194)
        mf.grids.becke_scheme = stratmann
        mf.grids.radii_adjust = None

        mf = apply_cuest_wrapper(mf)

        mf.handles.build_dfintplan(mf, 0.11, 0.0, 0.25) # Wrong parameters, will rebuild dfintplan

        test_Fock_2e = mf.get_veff(dm = dm)

        assert cp.max(cp.abs(test_Fock_2e - ref_Fock_2e)) < 1e-8

    def test_range_separated_jk_hse06_get_veff(self):
        mol = self.mol_sph
        auxbasis = self.auxbasis

        mf = RKS(mol, xc = "HSE06").density_fit(auxbasis = auxbasis)
        mf.grids.atom_grid = (50,194)
        mf.grids.becke_scheme = stratmann
        mf.grids.radii_adjust = None

        nao = mol.nao
        dm = cp.random.rand(nao, nao) * 2 - 1
        dm = dm @ dm.T # symmetric positive definite

        ref_Fock_2e = mf.get_veff(dm = dm)

        mf = RKS(mol, xc = "HSE06").density_fit(auxbasis = auxbasis)
        mf.grids.atom_grid = (50,194)
        mf.grids.becke_scheme = stratmann
        mf.grids.radii_adjust = None

        mf = apply_cuest_wrapper(mf)

        mf.handles.build_dfintplan(mf, 0.11, 0.0, 0.25) # Correct parameters
        def raise_an_error(*args, **kwargs):
            raise RuntimeError("Should not be called")
        mf.handles.build_dfintplan = raise_an_error # Make sure dfintplan is not rebuilt

        test_Fock_2e = mf.get_veff(dm = dm)

        assert cp.max(cp.abs(test_Fock_2e - ref_Fock_2e)) < 5e-3 # Doesn't match well because of different range-separated DF algorithm

    def test_range_separated_jk_lcwpbe_get_veff(self):
        mol = self.mol_sph
        auxbasis = self.auxbasis

        mf = RKS(mol, xc = "HYB_GGA_XC_LC_WPBE_WHS").density_fit(auxbasis = auxbasis)
        mf.grids.atom_grid = (50,194)
        mf.grids.becke_scheme = stratmann
        mf.grids.radii_adjust = None

        nao = mol.nao
        dm = cp.random.rand(nao, nao) * 2 - 1
        dm = dm @ dm.T # symmetric positive definite

        ref_Fock_2e = mf.get_veff(dm = dm)

        mf = RKS(mol, xc = "HYB_GGA_XC_LC_WPBE_WHS").density_fit(auxbasis = auxbasis)
        mf.grids.atom_grid = (50,194)
        mf.grids.becke_scheme = stratmann
        mf.grids.radii_adjust = None

        mf = apply_cuest_wrapper(mf)

        test_Fock_2e = mf.get_veff(dm = dm)

        assert cp.max(cp.abs(test_Fock_2e - ref_Fock_2e)) < 5e-3 # Doesn't match well because of different range-separated DF algorithm

        def raise_an_error(*args, **kwargs):
            raise RuntimeError("Should not be called")
        mf.handles.build_dfintplan = raise_an_error # Make sure dfintplan is not rebuilt

        test_Fock_2e_round2 = mf.get_veff(dm = dm)

        assert cp.max(cp.abs(test_Fock_2e_round2 - test_Fock_2e)) < 1e-8

    def test_range_separated_jk_wb97x_get_veff(self):
        mol = self.mol_sph
        auxbasis = self.auxbasis

        mf = UKS(mol, xc = "wB97X").density_fit(auxbasis = auxbasis)
        mf.grids.atom_grid = (99,590)
        mf.grids.becke_scheme = stratmann
        mf.grids.radii_adjust = None

        nao = mol.nao
        dm = cp.random.rand(2, nao, nao) * 2 - 1
        dm[0] = dm[0] @ dm[0].T # symmetric positive definite
        dm[1] = dm[1] @ dm[1].T # symmetric positive definite

        ref_Fock_2e = mf.get_veff(dm = dm)

        mf = UKS(mol, xc = "wB97X").density_fit(auxbasis = auxbasis)
        mf.grids.atom_grid = (99,590)
        mf.grids.becke_scheme = stratmann
        mf.grids.radii_adjust = None

        mf = apply_cuest_wrapper(mf)

        test_Fock_2e = mf.get_veff(dm = dm)

        assert cp.max(cp.abs(test_Fock_2e - ref_Fock_2e)) < 1e-2 # Doesn't match well because of different range-separated DF algorithm

        mf.handles.build_dfintplan(mf, 0.3, 0.4, 0.5) # Wrong parameters, will rebuild dfintplan

        test_Fock_2e_round2 = mf.get_veff(dm = dm)

        assert cp.max(cp.abs(test_Fock_2e_round2 - test_Fock_2e)) < 1e-8

    ### Gradient tests from here on

    def test_overlap_derivative_spherical(self):
        mol = self.mol_sph

        dme0 = np.random.rand(mol.nao, mol.nao) * 2 - 1

        mf = RHF(mol)
        gobj = mf.Gradients()

        s1 = gobj.get_ovlp(mol)
        s1 = cp.asnumpy(s1)
        aoslices = mol.aoslice_by_atom()
        ref_ds = np.zeros((mol.natm, 3))
        for ia in range(mol.natm):
            p0,p1 = aoslices[ia,2:]
            ref_ds[ia] += np.einsum('xij,ij->x', s1[:,p0:p1], (dme0 + dme0.T)[p0:p1])

        mf = apply_cuest_wrapper(mf)
        gobj = mf.Gradients()

        test_ds = gobj.get_ovlp_grad(dme0)

        assert np.max(np.abs(test_ds - ref_ds)) < 1e-11

    def test_overlap_derivative_cartesian(self):
        mol = self.mol_cart

        dme0 = np.random.rand(mol.nao, mol.nao) * 2 - 1

        mf = RHF(mol)
        gobj = mf.Gradients()

        s1 = gobj.get_ovlp(mol)
        s1 = cp.asnumpy(s1)
        aoslices = mol.aoslice_by_atom()
        ref_ds = np.zeros((mol.natm, 3))
        for ia in range(mol.natm):
            p0,p1 = aoslices[ia,2:]
            ref_ds[ia] += np.einsum('xij,ij->x', s1[:,p0:p1], (dme0 + dme0.T)[p0:p1])

        mf = apply_cuest_wrapper(mf)
        gobj = mf.Gradients()

        test_ds = gobj.get_ovlp_grad(dme0)

        assert np.max(np.abs(test_ds - ref_ds)) < 1e-11

    def test_hcore_derivative_spherical(self):
        mol = self.mol_sph

        dm0 = np.random.rand(mol.nao, mol.nao) * 2 - 1

        mf = RHF(mol).to_cpu() # Only CPU object has hcore_generator()
        gobj = mf.Gradients()

        hcore_deriv = gobj.hcore_generator(mol)
        aoslices = mol.aoslice_by_atom()
        ref_dhcore = np.zeros((mol.natm, 3))
        for ia in range(mol.natm):
            p0,p1 = aoslices[ia,2:]
            h1ao = hcore_deriv(ia)
            ref_dhcore[ia] += np.einsum('xij,ij->x', h1ao, dm0)

        mf = mf.to_gpu()
        mf = apply_cuest_wrapper(mf)
        gobj = mf.Gradients()

        test_dhcore = gobj.get_hcore_grad(dm0)

        assert np.max(np.abs(test_dhcore - ref_dhcore)) < 1e-10

    def test_hcore_derivative_cartesian(self):
        mol = self.mol_cart

        dm0 = np.random.rand(mol.nao, mol.nao) * 2 - 1

        mf = RHF(mol).to_cpu() # Only CPU object has hcore_generator()
        gobj = mf.Gradients()

        hcore_deriv = gobj.hcore_generator(mol)
        aoslices = mol.aoslice_by_atom()
        ref_dhcore = np.zeros((mol.natm, 3))
        for ia in range(mol.natm):
            p0,p1 = aoslices[ia,2:]
            h1ao = hcore_deriv(ia)
            ref_dhcore[ia] += np.einsum('xij,ij->x', h1ao, dm0)

        mf = mf.to_gpu()
        mf = apply_cuest_wrapper(mf)
        gobj = mf.Gradients()

        test_dhcore = gobj.get_hcore_grad(dm0)

        assert np.max(np.abs(test_dhcore - ref_dhcore)) < 1e-10

    def test_rhf_jk_derivative_spherical_mo(self):
        mol = self.mol_sph

        nocc = mol.nelectron // 2
        mo_coeff = np.random.rand(mol.nao, mol.nao) * 2 - 1
        mo_occ = np.array([2.0] * nocc + [0.0] * (mol.nao - nocc))
        dm = mo_coeff @ np.diag(mo_occ) @ mo_coeff.T
        dm = tag_array(dm, mo_occ=mo_occ, mo_coeff=mo_coeff)

        mf = RHF(mol).density_fit(auxbasis = self.auxbasis)
        mf = mf.to_cpu() # The GPU gradient is much worse in precision
        gobj = mf.Gradients()

        vhf = gobj.get_veff(mol, dm)
        aoslices = mol.aoslice_by_atom()
        ref_dvhf = np.zeros((mol.natm, 3))
        for ia in range(mol.natm):
            p0,p1 = aoslices[ia,2:]
            ref_dvhf[ia] += np.einsum('xij,ij->x', vhf[:,p0:p1], (dm + dm.T)[p0:p1])
            ref_dvhf[ia] += gobj.extra_force(ia, locals())

        mf = mf.to_gpu()
        mf = apply_cuest_wrapper(mf)
        gobj = mf.Gradients()

        test_dvhf = gobj.energy_ee(mf.mol, dm)

        assert np.max(np.abs(test_dvhf - ref_dvhf)) < 1e-8

    def test_rhf_jk_derivative_spherical_dm(self):
        mol = self.mol_sph

        nocc = mol.nelectron // 2
        mo_coeff = np.random.rand(mol.nao, mol.nao) * 2 - 1
        mo_occ = np.array([2.0] * nocc + [0.0] * (mol.nao - nocc))
        dm = mo_coeff @ np.diag(mo_occ) @ mo_coeff.T
        # dm = tag_array(dm, mo_occ=mo_occ, mo_coeff=mo_coeff)

        mf = RHF(mol).density_fit(auxbasis = self.auxbasis)
        mf = mf.to_cpu() # The GPU gradient is much worse in precision
        gobj = mf.Gradients()

        vhf = gobj.get_veff(mol, dm)
        aoslices = mol.aoslice_by_atom()
        ref_dvhf = np.zeros((mol.natm, 3))
        for ia in range(mol.natm):
            p0,p1 = aoslices[ia,2:]
            ref_dvhf[ia] += np.einsum('xij,ij->x', vhf[:,p0:p1], (dm + dm.T)[p0:p1])
            ref_dvhf[ia] += gobj.extra_force(ia, locals())

        mf = mf.to_gpu()
        mf = apply_cuest_wrapper(mf)
        gobj = mf.Gradients()

        test_dvhf = gobj.energy_ee(mf.mol, dm)

        assert np.max(np.abs(test_dvhf - ref_dvhf)) < 1e-8

    def test_rhf_jk_derivative_cartesian_mo(self):
        mol = self.mol_cart

        nocc = mol.nelectron // 2
        mo_coeff = np.random.rand(mol.nao, mol.nao) * 2 - 1
        mo_occ = np.array([2.0] * nocc + [0.0] * (mol.nao - nocc))
        dm = mo_coeff @ np.diag(mo_occ) @ mo_coeff.T
        dm = tag_array(dm, mo_occ=mo_occ, mo_coeff=mo_coeff)

        mf = RHF(mol).density_fit(auxbasis = self.auxbasis)
        mf = mf.to_cpu() # The GPU gradient is much worse in precision
        gobj = mf.Gradients()

        vhf = gobj.get_veff(mol, dm)
        aoslices = mol.aoslice_by_atom()
        ref_dvhf = np.zeros((mol.natm, 3))
        for ia in range(mol.natm):
            p0,p1 = aoslices[ia,2:]
            ref_dvhf[ia] += np.einsum('xij,ij->x', vhf[:,p0:p1], (dm + dm.T)[p0:p1])
            ref_dvhf[ia] += gobj.extra_force(ia, locals())

        mf = mf.to_gpu()
        mf = apply_cuest_wrapper(mf)
        gobj = mf.Gradients()

        test_dvhf = gobj.energy_ee(mf.mol, dm)

        assert np.max(np.abs(test_dvhf - ref_dvhf)) < 1e1 # Cuest uses spherical auxbasis, pyscf uses cartesian auxbasis, they don't match well

    def test_uhf_jk_derivative_spherical_mo(self):
        mol = self.mol_unrestricted

        nocc = mol.nelectron // 2
        mo_coeff = np.random.rand(2, mol.nao, mol.nao) * 2 - 1
        mo_occ = np.array([1.0] * nocc + [0.0] * (mol.nao - nocc))
        mo_occ = np.vstack([mo_occ, mo_occ])
        dm = np.empty([2, mol.nao, mol.nao])
        for i_dm in range(2):
            dm[i_dm] = mo_coeff[i_dm] @ np.diag(mo_occ[i_dm]) @ mo_coeff[i_dm].T
        dm = tag_array(dm, mo_occ=mo_occ, mo_coeff=mo_coeff)

        mf = UHF(mol).density_fit(auxbasis = self.auxbasis)
        mf = mf.to_cpu() # The GPU gradient is much worse in precision
        gobj = mf.Gradients()

        vhf = gobj.get_veff(mol, dm)
        aoslices = mol.aoslice_by_atom()
        ref_dvhf = np.zeros((mol.natm, 3))
        for ia in range(mol.natm):
            p0,p1 = aoslices[ia,2:]
            ref_dvhf[ia] += np.einsum('sxij,sij->x', vhf[:,:,p0:p1], (dm + dm.transpose(0,2,1))[:,p0:p1])
            ref_dvhf[ia] += gobj.extra_force(ia, locals())

        mf = mf.to_gpu()
        mf = apply_cuest_wrapper(mf)
        gobj = mf.Gradients()

        test_dvhf = gobj.energy_ee(mf.mol, dm)

        assert np.max(np.abs(test_dvhf - ref_dvhf)) < 1e-8

    def test_rks_pure_xc_derivative_spherical_mo(self):
        mol = self.mol_sph

        nocc = mol.nelectron // 2
        mo_coeff = cp.random.rand(mol.nao, mol.nao) * 2 - 1
        mo_occ = cp.array([2.0] * nocc + [0.0] * (mol.nao - nocc))
        dm = mo_coeff @ cp.diag(mo_occ) @ mo_coeff.T
        dm = tag_array(dm, mo_occ=mo_occ, mo_coeff=mo_coeff)

        mf = RKS(mol, xc = "svwn")
        mf.grids.atom_grid = (20, 86)
        mf.grids.becke_scheme = stratmann
        mf.grids.radii_adjust = None
        mf.grids.build()
        gobj = mf.Gradients()

        exc, vxc = get_exc_full_response(mf._numint, mol, mf.grids, mf.xc, dm)
        ref_dvxc = exc + vxc * 2

        mf = apply_cuest_wrapper(mf)
        gobj = mf.Gradients()

        test_dvxc = gobj.get_xc_grad(dm)

        assert np.max(np.abs(test_dvxc - ref_dvxc)) < 1e-10

    def test_rks_pure_xc_derivative_spherical_dm(self):
        mol = self.mol_sph

        nocc = mol.nelectron // 2
        mo_coeff = cp.random.rand(mol.nao, mol.nao) * 2 - 1
        mo_occ = cp.array([2.0] * nocc + [0.0] * (mol.nao - nocc))
        dm = mo_coeff @ cp.diag(mo_occ) @ mo_coeff.T
        # dm = tag_array(dm, mo_occ=mo_occ, mo_coeff=mo_coeff)

        mf = RKS(mol, xc = "pbe")
        mf.grids.level = 3
        mf.grids.becke_scheme = stratmann
        mf.grids.radii_adjust = None
        mf.grids.build()
        gobj = mf.Gradients()

        exc, vxc = get_exc_full_response(mf._numint, mol, mf.grids, mf.xc, dm)
        ref_dvxc = exc + vxc * 2

        mf = apply_cuest_wrapper(mf)
        gobj = mf.Gradients()

        test_dvxc = gobj.get_xc_grad(dm)

        assert np.max(np.abs(test_dvxc - ref_dvxc)) < 1e-10

    def test_rks_pure_xc_derivative_cartesian_mo(self):
        mol = self.mol_cart

        nocc = mol.nelectron // 2
        mo_coeff = cp.random.rand(mol.nao, mol.nao) * 2 - 1
        mo_occ = cp.array([2.0] * nocc + [0.0] * (mol.nao - nocc))
        dm = mo_coeff @ cp.diag(mo_occ) @ mo_coeff.T
        dm = tag_array(dm, mo_occ=mo_occ, mo_coeff=mo_coeff)

        mf = RKS(mol, xc = "r2scan")
        mf.grids.level = 3
        mf.grids.becke_scheme = stratmann
        mf.grids.radii_adjust = None
        mf.grids.build()
        gobj = mf.Gradients()

        exc, vxc = get_exc_full_response(mf._numint, mol, mf.grids, mf.xc, dm)
        ref_dvxc = exc + vxc * 2

        mf = apply_cuest_wrapper(mf)
        gobj = mf.Gradients()

        test_dvxc = gobj.get_xc_grad(dm)

        assert np.max(np.abs(test_dvxc - ref_dvxc)) < 1e-10

    def test_uks_pure_xc_derivative_spherical_mo(self):
        mol = self.mol_unrestricted

        nocc = mol.nelectron // 2
        mo_coeff = cp.random.rand(2, mol.nao, mol.nao) * 2 - 1
        mo_occa = cp.array([1.0] * nocc + [0.0] * (mol.nao - nocc))
        mo_occb = cp.array([1.0] * (nocc + 1) + [0.0] * (mol.nao - (nocc + 1)))
        mo_occ = cp.vstack([mo_occa, mo_occb])
        dm = cp.empty([2, mol.nao, mol.nao])
        for i_dm in range(2):
            dm[i_dm] = mo_coeff[i_dm] @ cp.diag(mo_occ[i_dm]) @ mo_coeff[i_dm].T
        dm = tag_array(dm, mo_occ=mo_occ, mo_coeff=mo_coeff)

        mf = RKS(mol, xc = "m06l")
        mf.grids.atom_grid = (50, 194)
        mf.grids.becke_scheme = stratmann
        mf.grids.radii_adjust = None
        mf.grids.build()
        gobj = mf.Gradients()

        exc, vxc = get_exc_full_response_uks(mf._numint, mol, mf.grids, mf.xc, dm)
        ref_dvxc = exc + vxc * 2

        mf = apply_cuest_wrapper(mf)
        gobj = mf.Gradients()

        test_dvxc = gobj.get_xc_grad(dm)

        assert np.max(np.abs(test_dvxc - ref_dvxc)) < 1e-10

    def test_uks_hybrid_xc_derivative_spherical_dm(self):
        mol = self.mol_unrestricted

        nocc = mol.nelectron // 2
        mo_coeff = cp.random.rand(2, mol.nao, mol.nao) * 2 - 1
        mo_occa = cp.array([1.0] * nocc + [0.0] * (mol.nao - nocc))
        mo_occb = cp.array([1.0] * (nocc + 1) + [0.0] * (mol.nao - (nocc + 1)))
        mo_occ = cp.vstack([mo_occa, mo_occb])
        dm = cp.empty([2, mol.nao, mol.nao])
        for i_dm in range(2):
            dm[i_dm] = mo_coeff[i_dm] @ cp.diag(mo_occ[i_dm]) @ mo_coeff[i_dm].T
        # dm = tag_array(dm, mo_occ=mo_occ, mo_coeff=mo_coeff)

        mf = UKS(mol, xc = "pbe0")
        mf.grids.atom_grid = (6,6)
        mf.grids.becke_scheme = stratmann
        mf.grids.radii_adjust = None
        mf.grids.build()
        gobj = mf.Gradients()

        exc, vxc = get_exc_full_response_uks(mf._numint, mol, mf.grids, mf.xc, dm)
        ref_dvxc = exc + vxc * 2

        mf = apply_cuest_wrapper(mf)
        gobj = mf.Gradients()

        test_dvxc = gobj.get_xc_grad(dm)

        assert np.max(np.abs(test_dvxc - ref_dvxc)) < 2e-9

    def test_rks_pure_veff_derivative_spherical_mo(self):
        mol = self.mol_sph

        nocc = mol.nelectron // 2
        mo_coeff = cp.random.rand(mol.nao, mol.nao) * 2 - 1
        mo_occ = cp.array([2.0] * nocc + [0.0] * (mol.nao - nocc))
        dm = mo_coeff @ cp.diag(mo_occ) @ mo_coeff.T
        dm = tag_array(dm, mo_occ=mo_occ, mo_coeff=mo_coeff)

        mf = RKS(mol, xc = "svwn").density_fit(auxbasis = self.auxbasis)
        mf.with_df.build()
        mf.grids.atom_grid = (20, 86)
        mf.grids.becke_scheme = stratmann
        mf.grids.radii_adjust = None
        mf.grids.build()
        gobj = mf.Gradients()
        gobj.grid_response = True

        ref_dvhf = gobj.energy_ee(mol, dm)

        mf = apply_cuest_wrapper(mf)
        gobj = mf.Gradients()

        test_dvhf = gobj.energy_ee(mf.mol, dm)

        assert np.max(np.abs(test_dvhf - ref_dvhf)) < 1e-7 * cp.max(dm)

    def test_rks_pure_veff_derivative_spherical_dm(self):
        mol = self.mol_sph

        nocc = mol.nelectron // 2
        mo_coeff = cp.random.rand(mol.nao, mol.nao) * 2 - 1
        mo_occ = cp.array([2.0] * nocc + [0.0] * (mol.nao - nocc))
        dm = mo_coeff @ cp.diag(mo_occ) @ mo_coeff.T
        # dm = tag_array(dm, mo_occ=mo_occ, mo_coeff=mo_coeff)

        mf = RKS(mol, xc = "BLYP").density_fit(auxbasis = self.auxbasis)
        mf.with_df.build()
        mf.grids.atom_grid = (20, 86)
        mf.grids.becke_scheme = stratmann
        mf.grids.radii_adjust = None
        mf.grids.build()
        gobj = mf.Gradients()
        gobj.grid_response = True

        ref_dvhf = gobj.energy_ee(mol, dm)

        mf = apply_cuest_wrapper(mf)
        gobj = mf.Gradients()

        test_dvhf = gobj.energy_ee(mf.mol, dm)

        assert np.max(np.abs(test_dvhf - ref_dvhf)) < 1e-7 * cp.max(dm)

    def test_rks_hybrid_veff_derivative_spherical_mo(self):
        mol = self.mol_sph

        nocc = mol.nelectron // 2
        mo_coeff = cp.random.rand(mol.nao, mol.nao) * 2 - 1
        mo_occ = cp.array([2.0] * nocc + [0.0] * (mol.nao - nocc))
        dm = mo_coeff @ cp.diag(mo_occ) @ mo_coeff.T
        dm = tag_array(dm, mo_occ=mo_occ, mo_coeff=mo_coeff)

        mf = RKS(mol, xc = "B3LYP").density_fit(auxbasis = self.auxbasis)
        mf.with_df.build()
        mf.grids.level = 0
        mf.grids.becke_scheme = stratmann
        mf.grids.radii_adjust = None
        mf.grids.build()
        gobj = mf.Gradients()
        gobj.grid_response = True

        ref_dvhf = gobj.energy_ee(mol, dm)

        mf = apply_cuest_wrapper(mf)
        gobj = mf.Gradients()

        test_dvhf = gobj.energy_ee(mf.mol, dm)

        assert np.max(np.abs(test_dvhf - ref_dvhf)) < 1e-7 * cp.max(dm)

    def test_rks_hybrid_veff_derivative_spherical_dm(self):
        mol = self.mol_sph

        nocc = mol.nelectron // 2
        mo_coeff = cp.random.rand(mol.nao, mol.nao) * 2 - 1
        mo_occ = cp.array([2.0] * nocc + [0.0] * (mol.nao - nocc))
        dm = mo_coeff @ cp.diag(mo_occ) @ mo_coeff.T
        # dm = tag_array(dm, mo_occ=mo_occ, mo_coeff=mo_coeff)

        mf = RKS(mol, xc = "B3LYP5").density_fit(auxbasis = self.auxbasis)
        mf.with_df.build()
        mf.grids.level = 2
        mf.grids.becke_scheme = stratmann
        mf.grids.radii_adjust = None
        mf.grids.build()
        gobj = mf.Gradients()
        gobj.grid_response = True

        ref_dvhf = gobj.energy_ee(mol, dm)

        mf = apply_cuest_wrapper(mf)
        gobj = mf.Gradients()

        test_dvhf = gobj.energy_ee(mf.mol, dm)

        assert np.max(np.abs(test_dvhf - ref_dvhf)) < 1e-7 * cp.max(dm)

    def test_uks_pure_veff_derivative_spherical_mo(self):
        mol = self.mol_unrestricted

        nocc = mol.nelectron // 2
        mo_coeff = cp.random.rand(2, mol.nao, mol.nao) * 2 - 1
        mo_occa = cp.array([1.0] * nocc + [0.0] * (mol.nao - nocc))
        mo_occb = cp.array([1.0] * (nocc + 1) + [0.0] * (mol.nao - (nocc + 1)))
        mo_occ = cp.vstack([mo_occa, mo_occb])
        dm = cp.empty([2, mol.nao, mol.nao])
        for i_dm in range(2):
            dm[i_dm] = mo_coeff[i_dm] @ cp.diag(mo_occ[i_dm]) @ mo_coeff[i_dm].T
        dm = tag_array(dm, mo_occ=mo_occ, mo_coeff=mo_coeff)

        mf = UKS(mol, xc = "PBE").density_fit(auxbasis = self.auxbasis)
        mf.with_df.build()
        mf.grids.level = 2
        mf.grids.becke_scheme = stratmann
        mf.grids.radii_adjust = None
        mf.grids.build()
        gobj = mf.Gradients()
        gobj.grid_response = True

        ref_dvhf = gobj.energy_ee(mol, dm)

        mf = apply_cuest_wrapper(mf)
        gobj = mf.Gradients()

        test_dvhf = gobj.energy_ee(mf.mol, dm)

        assert np.max(np.abs(test_dvhf - ref_dvhf)) < 1e-7 * cp.max(dm)

    def test_uks_pure_veff_derivative_spherical_dm(self):
        mol = self.mol_unrestricted

        nocc = mol.nelectron // 2
        mo_coeff = cp.random.rand(2, mol.nao, mol.nao) * 2 - 1
        mo_occa = cp.array([1.0] * nocc + [0.0] * (mol.nao - nocc))
        mo_occb = cp.array([1.0] * (nocc + 1) + [0.0] * (mol.nao - (nocc + 1)))
        mo_occ = cp.vstack([mo_occa, mo_occb])
        dm = cp.empty([2, mol.nao, mol.nao])
        for i_dm in range(2):
            dm[i_dm] = mo_coeff[i_dm] @ cp.diag(mo_occ[i_dm]) @ mo_coeff[i_dm].T
        # dm = tag_array(dm, mo_occ=mo_occ, mo_coeff=mo_coeff)

        mf = UKS(mol, xc = "B97").density_fit(auxbasis = self.auxbasis)
        mf.with_df.build()
        mf.grids.level = 2
        mf.grids.becke_scheme = stratmann
        mf.grids.radii_adjust = None
        mf.grids.build()
        gobj = mf.Gradients()
        gobj.grid_response = True

        ref_dvhf = gobj.energy_ee(mol, dm)

        mf = apply_cuest_wrapper(mf)
        gobj = mf.Gradients()

        test_dvhf = gobj.energy_ee(mf.mol, dm)

        assert np.max(np.abs(test_dvhf - ref_dvhf)) < 1e-7 * cp.max(dm)

    def test_uks_hybrid_veff_derivative_spherical_mo(self):
        mol = self.mol_unrestricted

        nocc = mol.nelectron // 2
        mo_coeff = cp.random.rand(2, mol.nao, mol.nao) * 2 - 1
        mo_occa = cp.array([1.0] * nocc + [0.0] * (mol.nao - nocc))
        mo_occb = cp.array([1.0] * (nocc + 1) + [0.0] * (mol.nao - (nocc + 1)))
        mo_occ = cp.vstack([mo_occa, mo_occb])
        dm = cp.empty([2, mol.nao, mol.nao])
        for i_dm in range(2):
            dm[i_dm] = mo_coeff[i_dm] @ cp.diag(mo_occ[i_dm]) @ mo_coeff[i_dm].T
        dm = tag_array(dm, mo_occ=mo_occ, mo_coeff=mo_coeff)

        mf = UKS(mol, xc = "PBE0").density_fit(auxbasis = self.auxbasis)
        mf.with_df.build()
        mf.grids.level = 2
        mf.grids.becke_scheme = stratmann
        mf.grids.radii_adjust = None
        mf.grids.build()
        gobj = mf.Gradients()
        gobj.grid_response = True

        ref_dvhf = gobj.energy_ee(mol, dm)

        mf = apply_cuest_wrapper(mf)
        gobj = mf.Gradients()

        test_dvhf = gobj.energy_ee(mf.mol, dm)

        assert np.max(np.abs(test_dvhf - ref_dvhf)) < 1e-7 * cp.max(dm)

    def test_uks_hybrid_veff_derivative_spherical_dm(self):
        mol = self.mol_unrestricted

        nocc = mol.nelectron // 2
        mo_coeff = cp.random.rand(2, mol.nao, mol.nao) * 2 - 1
        mo_occa = cp.array([1.0] * nocc + [0.0] * (mol.nao - nocc))
        mo_occb = cp.array([1.0] * (nocc + 1) + [0.0] * (mol.nao - (nocc + 1)))
        mo_occ = cp.vstack([mo_occa, mo_occb])
        dm = cp.empty([2, mol.nao, mol.nao])
        for i_dm in range(2):
            dm[i_dm] = mo_coeff[i_dm] @ cp.diag(mo_occ[i_dm]) @ mo_coeff[i_dm].T
        # dm = tag_array(dm, mo_occ=mo_occ, mo_coeff=mo_coeff)

        mf = UKS(mol, xc = "PBE0").density_fit(auxbasis = self.auxbasis)
        mf.with_df.build()
        mf.grids.level = 2
        from pyscf.dft.gen_grid import sg1_prune
        mf.grids.prune = sg1_prune
        mf.grids.becke_scheme = stratmann
        mf.grids.radii_adjust = None
        mf.grids.build()
        gobj = mf.Gradients()
        gobj.grid_response = True

        ref_dvhf = gobj.energy_ee(mol, dm)

        mf = apply_cuest_wrapper(mf)
        gobj = mf.Gradients()

        test_dvhf = gobj.energy_ee(mf.mol, dm)

        assert np.max(np.abs(test_dvhf - ref_dvhf)) < 1e-7 * cp.max(dm)

    def test_rks_vv10_derivative_spherical_mo(self):
        mol = self.mol_sph

        nocc = mol.nelectron // 2
        mo_coeff = cp.random.rand(mol.nao, mol.nao) * 2 - 1
        mo_occ = cp.array([2.0] * nocc + [0.0] * (mol.nao - nocc))
        dm = mo_coeff @ cp.diag(mo_occ) @ mo_coeff.T
        dm = tag_array(dm, mo_occ=mo_occ, mo_coeff=mo_coeff)

        mf = RKS(mol, xc = "B97MV")
        mf.nlcgrids.level = 1
        mf.nlcgrids.becke_scheme = stratmann
        mf.nlcgrids.radii_adjust = None
        mf.nlcgrids.build()
        gobj = mf.Gradients()

        enlc, vnlc = get_nlc_exc_full_response(mf._numint, mol, mf.nlcgrids, mf.xc, dm)
        ref_dvnlc = enlc + 2 * vnlc

        mf = apply_cuest_wrapper(mf)
        gobj = mf.Gradients()

        test_dvnlc = gobj.get_nlc_grad(dm)

        assert np.max(np.abs(test_dvnlc - ref_dvnlc)) < 1e-8

    def test_rks_vv10_derivative_spherical_dm(self):
        mol = self.mol_sph

        nocc = mol.nelectron // 2
        mo_coeff = cp.random.rand(mol.nao, mol.nao) * 2 - 1
        mo_occ = cp.array([2.0] * nocc + [0.0] * (mol.nao - nocc))
        dm = mo_coeff @ cp.diag(mo_occ) @ mo_coeff.T
        # dm = tag_array(dm, mo_occ=mo_occ, mo_coeff=mo_coeff)

        mf = RKS(mol, xc = "B97MV")
        mf.nlcgrids.atom_grid = (50,194)
        mf.nlcgrids.becke_scheme = stratmann
        mf.nlcgrids.radii_adjust = None
        mf.nlcgrids.build()
        gobj = mf.Gradients()

        enlc, vnlc = get_nlc_exc_full_response(mf._numint, mol, mf.nlcgrids, mf.xc, dm)
        ref_dvnlc = enlc + 2 * vnlc

        mf = apply_cuest_wrapper(mf)
        gobj = mf.Gradients()

        test_dvnlc = gobj.get_nlc_grad(dm)

        assert np.max(np.abs(test_dvnlc - ref_dvnlc)) < 1e-8

    def test_uks_vv10_derivative_spherical_mo(self):
        mol = self.mol_unrestricted

        nocc = mol.nelectron // 2
        mo_coeff = cp.random.rand(2, mol.nao, mol.nao) * 2 - 1
        mo_occa = cp.array([1.0] * nocc + [0.0] * (mol.nao - nocc))
        mo_occb = cp.array([1.0] * (nocc + 1) + [0.0] * (mol.nao - (nocc + 1)))
        mo_occ = cp.vstack([mo_occa, mo_occb])
        dm = cp.empty([2, mol.nao, mol.nao])
        for i_dm in range(2):
            dm[i_dm] = mo_coeff[i_dm] @ cp.diag(mo_occ[i_dm]) @ mo_coeff[i_dm].T
        dm = tag_array(dm, mo_occ=mo_occ, mo_coeff=mo_coeff)

        mf = UKS(mol, xc = "B97MV")
        mf.nlcgrids.level = 2
        mf.nlcgrids.becke_scheme = stratmann
        mf.nlcgrids.radii_adjust = None
        mf.nlcgrids.build()
        gobj = mf.Gradients()

        enlc, vnlc = get_nlc_exc_full_response(mf._numint, mol, mf.nlcgrids, mf.xc, dm[0] + dm[1])
        ref_dvnlc = enlc + 2 * vnlc

        mf = apply_cuest_wrapper(mf)
        gobj = mf.Gradients()

        test_dvnlc = gobj.get_nlc_grad(dm)

        assert np.max(np.abs(test_dvnlc - ref_dvnlc)) < 1e-8

    def test_uks_vv10_derivative_spherical_dm(self):
        mol = self.mol_unrestricted

        nocc = mol.nelectron // 2
        mo_coeff = cp.random.rand(2, mol.nao, mol.nao) * 2 - 1
        mo_occa = cp.array([1.0] * nocc + [0.0] * (mol.nao - nocc))
        mo_occb = cp.array([1.0] * (nocc + 1) + [0.0] * (mol.nao - (nocc + 1)))
        mo_occ = cp.vstack([mo_occa, mo_occb])
        dm = cp.empty([2, mol.nao, mol.nao])
        for i_dm in range(2):
            dm[i_dm] = mo_coeff[i_dm] @ cp.diag(mo_occ[i_dm]) @ mo_coeff[i_dm].T
        # dm = tag_array(dm, mo_occ=mo_occ, mo_coeff=mo_coeff)

        mf = UKS(mol, xc = "B97MV")
        mf.nlcgrids.level = 2
        mf.nlcgrids.becke_scheme = stratmann
        mf.nlcgrids.radii_adjust = None
        mf.nlcgrids.build()
        gobj = mf.Gradients()

        enlc, vnlc = get_nlc_exc_full_response(mf._numint, mol, mf.nlcgrids, mf.xc, dm[0] + dm[1])
        ref_dvnlc = enlc + 2 * vnlc

        mf = apply_cuest_wrapper(mf)
        gobj = mf.Gradients()

        test_dvnlc = gobj.get_nlc_grad(dm)

        assert np.max(np.abs(test_dvnlc - ref_dvnlc)) < 1e-8

    def test_rks_vv10_veff_derivative_spherical_mo(self):
        mol = self.mol_sph

        nocc = mol.nelectron // 2
        mo_coeff = cp.random.rand(mol.nao, mol.nao) * 2 - 1
        mo_occ = cp.array([2.0] * nocc + [0.0] * (mol.nao - nocc))
        dm = mo_coeff @ cp.diag(mo_occ) @ mo_coeff.T
        dm = tag_array(dm, mo_occ=mo_occ, mo_coeff=mo_coeff)

        mf = RKS(mol, xc = "b97mv").density_fit(auxbasis = self.auxbasis)
        mf.with_df.build()
        mf.grids.level = 2
        mf.grids.becke_scheme = stratmann
        mf.grids.radii_adjust = None
        mf.grids.build()
        mf.nlcgrids.level = 1
        mf.nlcgrids.becke_scheme = stratmann
        mf.nlcgrids.radii_adjust = None
        mf.nlcgrids.build()
        gobj = mf.Gradients()
        gobj.grid_response = True

        ref_dvhf = gobj.energy_ee(mol, dm)

        mf = apply_cuest_wrapper(mf)
        gobj = mf.Gradients()

        test_dvhf = gobj.energy_ee(mf.mol, dm)

        assert np.max(np.abs(test_dvhf - ref_dvhf)) < 1e-7 * cp.max(dm)

    def test_rks_vv10_veff_derivative_spherical_dm(self):
        mol = self.mol_sph

        nocc = mol.nelectron // 2
        mo_coeff = cp.random.rand(mol.nao, mol.nao) * 2 - 1
        mo_occ = cp.array([2.0] * nocc + [0.0] * (mol.nao - nocc))
        dm = mo_coeff @ cp.diag(mo_occ) @ mo_coeff.T
        # dm = tag_array(dm, mo_occ=mo_occ, mo_coeff=mo_coeff)

        mf = RKS(mol, xc = "b97mv").density_fit(auxbasis = self.auxbasis)
        mf.with_df.build()
        mf.grids.atom_grid = (99,590)
        mf.grids.becke_scheme = stratmann
        mf.grids.radii_adjust = None
        mf.grids.build()
        mf.nlcgrids.atom_grid = (50,6)
        mf.nlcgrids.becke_scheme = stratmann
        mf.nlcgrids.radii_adjust = None
        mf.nlcgrids.build()
        gobj = mf.Gradients()
        gobj.grid_response = True

        ref_dvhf = gobj.energy_ee(mol, dm)

        mf = apply_cuest_wrapper(mf)
        gobj = mf.Gradients()

        test_dvhf = gobj.energy_ee(mf.mol, dm)

        assert np.max(np.abs(test_dvhf - ref_dvhf)) < 1e-7 * cp.max(dm)

    def test_uks_vv10_veff_derivative_spherical_mo(self):
        mol = self.mol_unrestricted

        nocc = mol.nelectron // 2
        mo_coeff = cp.random.rand(2, mol.nao, mol.nao) * 2 - 1
        mo_occa = cp.array([1.0] * nocc + [0.0] * (mol.nao - nocc))
        mo_occb = cp.array([1.0] * (nocc + 1) + [0.0] * (mol.nao - (nocc + 1)))
        mo_occ = cp.vstack([mo_occa, mo_occb])
        dm = cp.empty([2, mol.nao, mol.nao])
        for i_dm in range(2):
            dm[i_dm] = mo_coeff[i_dm] @ cp.diag(mo_occ[i_dm]) @ mo_coeff[i_dm].T
        dm = tag_array(dm, mo_occ=mo_occ, mo_coeff=mo_coeff)

        mf = UKS(mol, xc = "b97mv").density_fit(auxbasis = self.auxbasis)
        mf.with_df.build()
        mf.grids.level = 2
        mf.grids.becke_scheme = stratmann
        mf.grids.radii_adjust = None
        mf.grids.build()
        mf.nlcgrids.level = 1
        mf.nlcgrids.becke_scheme = stratmann
        mf.nlcgrids.radii_adjust = None
        mf.nlcgrids.build()
        gobj = mf.Gradients()
        gobj.grid_response = True

        ref_dvhf = gobj.energy_ee(mol, dm)

        mf = apply_cuest_wrapper(mf)
        gobj = mf.Gradients()

        test_dvhf = gobj.energy_ee(mf.mol, dm)

        assert np.max(np.abs(test_dvhf - ref_dvhf)) < 1e-7 * cp.max(dm)

    def test_pcm_derivative_spherical_cpcm(self):
        mol = self.mol_sph

        dm = cp.random.rand(mol.nao, mol.nao) * 2 - 1
        dm = 0.5 * (dm + dm.T)

        solvent = pcm.PCM(mol)
        solvent.lebedev_order = 19
        solvent.method = "C-PCM"
        solvent.surface_discretization_method = "ISWIG"

        ref_dpcm = solvent.grad(dm)

        mf = RHF(mol).PCM()
        mf.with_solvent.lebedev_order = 19
        mf.with_solvent.method = "C-PCM"
        mf.with_solvent.surface_discretization_method = "ISWIG"
        mf = apply_cuest_wrapper(mf)

        test_dpcm = mf.with_solvent.grad(dm)

        assert np.max(np.abs(test_dpcm - ref_dpcm)) < 1e-6

    def test_pcm_derivative_cartesian_cpcm(self):
        mol = self.mol_cart

        dm = cp.random.rand(mol.nao, mol.nao) * 2 - 1
        dm = 0.5 * (dm + dm.T)

        solvent = pcm.PCM(mol)
        solvent.lebedev_order = 19
        solvent.method = "C-PCM"
        solvent.surface_discretization_method = "ISWIG"

        ref_dpcm = solvent.grad(dm)

        mf = RHF(mol).PCM()
        mf.with_solvent.lebedev_order = 19
        mf.with_solvent.method = "C-PCM"
        mf.with_solvent.surface_discretization_method = "ISWIG"
        mf = apply_cuest_wrapper(mf)

        test_dpcm = mf.with_solvent.grad(dm)

        assert np.max(np.abs(test_dpcm - ref_dpcm)) < 1e-6

    def test_pcm_derivative_spherical_cosmo(self):
        mol = self.mol_sph

        dm = cp.random.rand(mol.nao, mol.nao) * 2 - 1
        dm = 0.5 * (dm + dm.T)

        solvent = pcm.PCM(mol)
        solvent.lebedev_order = 3
        solvent.method = "COSMO"
        solvent.surface_discretization_method = "ISWIG"

        ref_dpcm = solvent.grad(dm)

        mf = RHF(mol).PCM()
        mf.with_solvent.lebedev_order = 3
        mf.with_solvent.method = "COSMO"
        mf.with_solvent.surface_discretization_method = "ISWIG"
        mf = apply_cuest_wrapper(mf)

        test_dpcm = mf.with_solvent.grad(dm)

        assert np.max(np.abs(test_dpcm - ref_dpcm)) < 1e-10

    def test_pcm_derivative_spherical_cpcm_multiple_dms(self):
        mol = self.mol_sph

        dm = cp.random.rand(2, mol.nao, mol.nao) * 2 - 1
        dm = 0.5 * (dm + dm.transpose(0,2,1))

        solvent = pcm.PCM(mol)
        solvent.lebedev_order = 7
        solvent.method = "COSMO"
        solvent.surface_discretization_method = "ISWIG"

        ref_dpcm = solvent.grad(dm[0] + dm[1])

        mf = RHF(mol).PCM()
        mf.with_solvent.lebedev_order = 7
        mf.with_solvent.method = "COSMO"
        mf.with_solvent.surface_discretization_method = "ISWIG"
        mf = apply_cuest_wrapper(mf)

        test_dpcm = mf.with_solvent.grad(dm)

        assert np.max(np.abs(test_dpcm - ref_dpcm)) < 1e-6

    def test_hcore_ecp_derivative_spherical(self):
        mol = self.mol_ecp

        dm0 = np.random.rand(mol.nao, mol.nao) * 2 - 1
        dm0 = 0.5 * (dm0 + dm0.T)

        mf = RHF(mol).to_cpu() # Only CPU object has hcore_generator()
        gobj = mf.Gradients()

        hcore_deriv = gobj.hcore_generator(mol)
        aoslices = mol.aoslice_by_atom()
        ref_dhcore = np.zeros((mol.natm, 3))
        for ia in range(mol.natm):
            p0,p1 = aoslices[ia,2:]
            h1ao = hcore_deriv(ia)
            ref_dhcore[ia] += np.einsum('xij,ij->x', h1ao, dm0)

        mf = mf.to_gpu()
        mf = apply_cuest_wrapper(mf)
        gobj = mf.Gradients()

        test_dhcore = gobj.get_hcore_grad(dm0)

        assert np.max(np.abs(test_dhcore - ref_dhcore)) < 5e-7

    def test_hcore_ecp_derivative_cartesian(self):
        mol = self.mol_ecp_cart

        dm0 = np.random.rand(mol.nao, mol.nao) * 2 - 1
        dm0 = 0.5 * (dm0 + dm0.T)

        mf = RHF(mol).to_cpu() # Only CPU object has hcore_generator()
        gobj = mf.Gradients()

        hcore_deriv = gobj.hcore_generator(mol)
        aoslices = mol.aoslice_by_atom()
        ref_dhcore = np.zeros((mol.natm, 3))
        for ia in range(mol.natm):
            p0,p1 = aoslices[ia,2:]
            h1ao = hcore_deriv(ia)
            ref_dhcore[ia] += np.einsum('xij,ij->x', h1ao, dm0)

        mf = mf.to_gpu()
        mf = apply_cuest_wrapper(mf)
        gobj = mf.Gradients()

        test_dhcore = gobj.get_hcore_grad(dm0)

        assert np.max(np.abs(test_dhcore - ref_dhcore)) < 5e-7

    def test_rks_range_separated_veff_derivative_spherical_mo(self):
        mol = self.mol_sph

        nocc = mol.nelectron // 2
        mo_coeff = cp.random.rand(mol.nao, mol.nao) * 2 - 1
        mo_occ = cp.array([2.0] * nocc + [0.0] * (mol.nao - nocc))
        dm = mo_coeff @ cp.diag(mo_occ) @ mo_coeff.T
        dm = tag_array(dm, mo_occ=mo_occ, mo_coeff=mo_coeff)

        mf = RKS(mol, xc = "wB97X").density_fit(auxbasis = self.auxbasis)
        mf.with_df.build()
        mf.grids.atom_grid = (50, 194)
        mf.grids.becke_scheme = stratmann
        mf.grids.radii_adjust = None
        mf.grids.build()
        gobj = mf.Gradients()
        gobj.grid_response = True

        ref_dvhf = gobj.energy_ee(mol, dm)

        mf = apply_cuest_wrapper(mf)
        gobj = mf.Gradients()

        test_dvhf = gobj.energy_ee(mf.mol, dm)

        assert np.max(np.abs(test_dvhf - ref_dvhf)) < 1e-2 * cp.max(dm)

    def test_rks_range_separated_veff_derivative_spherical_dm(self):
        mol = self.mol_sph

        nocc = mol.nelectron // 2
        mo_coeff = cp.random.rand(mol.nao, mol.nao) * 2 - 1
        mo_occ = cp.array([2.0] * nocc + [0.0] * (mol.nao - nocc))
        dm = mo_coeff @ cp.diag(mo_occ) @ mo_coeff.T
        # dm = tag_array(dm, mo_occ=mo_occ, mo_coeff=mo_coeff)

        mf = RKS(mol, xc = "HYB_GGA_XC_LC_WPBE_WHS").density_fit(auxbasis = self.auxbasis)
        mf.with_df.build()
        mf.grids.atom_grid = (50, 194)
        mf.grids.becke_scheme = stratmann
        mf.grids.radii_adjust = None
        mf.grids.build()
        gobj = mf.Gradients()
        gobj.grid_response = True

        ref_dvhf = gobj.energy_ee(mol, dm)

        mf = apply_cuest_wrapper(mf)
        gobj = mf.Gradients()

        test_dvhf = gobj.energy_ee(mf.mol, dm)

        assert np.max(np.abs(test_dvhf - ref_dvhf)) < 1e-2 * cp.max(dm)

    def test_uks_range_separated_vv10_veff_derivative_spherical_mo(self):
        mol = self.mol_sph

        nocc = mol.nelectron // 2
        mo_coeff = cp.random.rand(2, mol.nao, mol.nao) * 2 - 1
        mo_occa = cp.array([1.0] * nocc + [0.0] * (mol.nao - nocc))
        mo_occb = cp.array([1.0] * (nocc + 1) + [0.0] * (mol.nao - (nocc + 1)))
        mo_occ = cp.vstack([mo_occa, mo_occb])
        dm = cp.empty([2, mol.nao, mol.nao])
        for i_dm in range(2):
            dm[i_dm] = mo_coeff[i_dm] @ cp.diag(mo_occ[i_dm]) @ mo_coeff[i_dm].T
        dm = tag_array(dm, mo_occ=mo_occ, mo_coeff=mo_coeff)

        mf = UKS(mol, xc = "wB97XV").density_fit(auxbasis = self.auxbasis)
        mf.with_df.build()
        mf.grids.atom_grid = (50, 194)
        mf.grids.becke_scheme = stratmann
        mf.grids.radii_adjust = None
        mf.nlcgrids.atom_grid = (50, 194)
        mf.nlcgrids.becke_scheme = stratmann
        mf.nlcgrids.radii_adjust = None
        mf.grids.build()
        gobj = mf.Gradients()
        gobj.grid_response = True

        ref_dvhf = gobj.energy_ee(mol, dm)

        mf = apply_cuest_wrapper(mf)
        gobj = mf.Gradients()

        test_dvhf = gobj.energy_ee(mf.mol, dm)

        assert np.max(np.abs(test_dvhf - ref_dvhf)) < 1e-2 * cp.max(dm)

    ### Integrated test from here on

    def test_rhf_spherical(self):
        mf = RHF(self.mol_sph).density_fit(auxbasis = self.auxbasis)
        mf.conv_tol = 1e-12
        # ref_energy = mf.kernel()
        ref_energy = -150.82052183502287

        # gobj = mf.Gradients()
        # ref_gradient = gobj.kernel()
        ref_gradient = np.array([
            [-0.0149744162106065,  0.0498695235261568,  0.0068685739935875],
            [ 0.0569458014119186, -0.0543752420641752, -0.038062721613191 ],
            [-0.0011214334428944, -0.0103130596278806, -0.0000455414030975],
            [-0.0408499517583927,  0.0148187781659531,  0.0312396890226945],
        ])

        mf = apply_cuest_wrapper(mf)
        test_energy = mf.kernel()
        assert mf.converged

        gobj = mf.Gradients()
        test_gradient = gobj.kernel()

        assert abs(test_energy - ref_energy) <= 1e-9
        assert np.max(np.abs(test_gradient - ref_gradient)) <= 1e-7

    def test_rhf_cartesian(self):
        mf = RHF(self.mol_cart).density_fit(auxbasis = self.auxbasis)
        mf.conv_tol = 1e-12
        # ref_energy = mf.kernel()
        ref_energy = -150.82093840108257

        # gobj = mf.Gradients()
        # ref_gradient = gobj.kernel()
        ref_gradient = np.array([
            [-0.0158913111441652,  0.049980821891408 ,  0.0063341527430343],
            [ 0.0569981622311735, -0.0545985898663108, -0.0381514513748948],
            [-0.0001516224712388, -0.0101571971696853,  0.0005134402216798],
            [-0.0409552286157271,  0.0147749651445737,  0.0313038584102701],
        ])

        mf = apply_cuest_wrapper(mf)
        test_energy = mf.kernel()
        assert mf.converged

        gobj = mf.Gradients()
        test_gradient = gobj.kernel()

        assert abs(test_energy - ref_energy) <= 1e-5 # Cuest uses spherical auxbasis, pyscf uses cartesian auxbasis, they don't match well
        assert np.max(np.abs(test_gradient - ref_gradient)) <= 1e-4

    def test_rks_nonhybrid_spherical(self):
        mf = RKS(self.mol_sph, xc = "PBE").density_fit(auxbasis = self.auxbasis)
        mf.grids.atom_grid = (50,194)
        mf.grids.becke_scheme = stratmann
        mf.grids.radii_adjust = None
        mf.conv_tol = 1e-12
        # ref_energy = mf.kernel()
        ref_energy = -151.4475350629541

        # gobj = mf.Gradients()
        # gobj.grid_response = True
        # ref_gradient = gobj.kernel()
        ref_gradient = np.array([
            [ 0.0181525597147723,  0.0031046403476438,  0.0201796318349582],
            [ 0.0245197866267168, -0.0068131157745288, -0.0139068632190096],
            [-0.0301507824210185, -0.0097864847052515, -0.0170383515023689],
            [-0.0125215639204717,  0.0134949601321619,  0.0107655828864319],
        ])

        mf = apply_cuest_wrapper(mf)
        test_energy = mf.kernel()
        assert mf.converged

        gobj = mf.Gradients()
        test_gradient = gobj.kernel()

        assert abs(test_energy - ref_energy) <= 1e-9
        assert np.max(np.abs(test_gradient - ref_gradient)) <= 1e-7

    def test_rks_nonhybrid_cartesian(self):
        mf = RKS(self.mol_sph, xc = "svwn").density_fit(auxbasis = self.auxbasis)
        mf.grids.level = 4
        mf.grids.becke_scheme = stratmann
        mf.grids.radii_adjust = None
        mf.conv_tol = 1e-12
        # ref_energy = mf.kernel()
        ref_energy = -150.52006539203825

        # gobj = mf.Gradients()
        # gobj.grid_response = True
        # ref_gradient = gobj.kernel()
        ref_gradient = np.array([
            [ 0.0200217108819669,  0.0195136692487825,  0.0213649348477775],
            [ 0.0230039470785544, -0.0227090627828073, -0.0145068873761209],
            [-0.0310376325396065, -0.0092497641190501, -0.017301408588787 ],
            [-0.0119880254209135,  0.0124451576530361,  0.0104433611171331],
        ])

        mf = apply_cuest_wrapper(mf)
        test_energy = mf.kernel()
        assert mf.converged

        gobj = mf.Gradients()
        test_gradient = gobj.kernel()

        assert abs(test_energy - ref_energy) <= 1e-4 # Cuest uses spherical auxbasis, pyscf uses cartesian auxbasis, they don't match well
        assert np.max(np.abs(test_gradient - ref_gradient)) <= 1e-5

    def test_rks_hybrid_spherical(self):
        mf = RKS(self.mol_sph, xc = "PBE0").density_fit(auxbasis = self.auxbasis)
        mf.grids.atom_grid = (99,590)
        mf.grids.becke_scheme = stratmann
        mf.grids.radii_adjust = None
        mf.conv_tol = 1e-12
        # ref_energy = mf.kernel()
        ref_energy = -151.43683962954555

        # gobj = mf.Gradients()
        # gobj.grid_response = True
        # ref_gradient = gobj.kernel()
        ref_gradient = np.array([
            [ 0.0076317038119678,  0.0227477056970482,  0.015674374403195 ],
            [ 0.0348096492653209, -0.0265950576969054, -0.0223779662444672],
            [-0.0200406278952294, -0.0091357394059052, -0.0110765542144287],
            [-0.0224007251820288,  0.0129830914057488,  0.0177801460556934],
        ])

        mf = apply_cuest_wrapper(mf)
        test_energy = mf.kernel()
        assert mf.converged

        gobj = mf.Gradients()
        test_gradient = gobj.kernel()

        assert abs(test_energy - ref_energy) <= 1e-9
        assert np.max(np.abs(test_gradient - ref_gradient)) <= 1e-7

    def test_rks_hybrid_cartesian(self):
        mf = RKS(self.mol_cart, xc = "B3LYP").density_fit(auxbasis = self.auxbasis)
        mf.grids.atom_grid = (50,194)
        mf.grids.becke_scheme = stratmann
        mf.grids.radii_adjust = None
        mf.conv_tol = 1e-12
        # ref_energy = mf.kernel()
        ref_energy = -151.60147748301569

        # gobj = mf.Gradients()
        # gobj.grid_response = True
        # ref_gradient = gobj.kernel()
        ref_gradient = np.array([
            [ 0.0086484503971171,  0.0098745149206163,  0.0158576458875265],
            [ 0.0325555023975974, -0.0139107920070884, -0.0195378279299909],
            [-0.0218743487589048, -0.0099979622287406, -0.012119886509929 ],
            [-0.0193296040358182,  0.0140342393152783,  0.0158000685523969],
        ])

        mf = apply_cuest_wrapper(mf)
        test_energy = mf.kernel()
        assert mf.converged

        gobj = mf.Gradients()
        test_gradient = gobj.kernel()

        assert abs(test_energy - ref_energy) <= 1e-4 # Cuest uses spherical auxbasis, pyscf uses cartesian auxbasis, they don't match well
        assert np.max(np.abs(test_gradient - ref_gradient)) <= 1e-4

    # def test_rks_range_separated_spherical(self):
    #     ### TODO
    #     raise NotImplementedError()

    # def test_rks_range_separated_cartesian(self):
    #     ### TODO
    #     raise NotImplementedError()

    def test_uhf_spherical(self):
        mf = UHF(self.mol_unrestricted).density_fit(auxbasis = self.auxbasis)
        mf.conv_tol = 1e-11
        # ref_energy = mf.kernel()
        ref_energy = -150.402311053481

        # gobj = mf.Gradients()
        # ref_gradient = gobj.kernel()
        ref_gradient = np.array([
            [ 0.0273623910671228,  0.1513481718289924,  0.0065653976568676],
            [ 0.0143217647513498, -0.1515325454320564, -0.0428078201729321],
            [-0.0446857379759398, -0.0178217769005201,  0.0051641016743174],
            [ 0.0030015821574838,  0.0180061505035582,  0.0310783208417513],
        ])

        mf = apply_cuest_wrapper(mf)
        test_energy = mf.kernel()
        assert mf.converged

        gobj = mf.Gradients()
        test_gradient = gobj.kernel()

        assert abs(test_energy - ref_energy) <= 1e-9
        assert np.max(np.abs(test_gradient - ref_gradient)) <= 1e-6

    def test_uks_nonhybrid_spherical(self):
        mf = UKS(self.mol_unrestricted, xc = "M06L").density_fit(auxbasis = self.auxbasis)
        mf.grids.level = 1
        mf.grids.becke_scheme = stratmann
        mf.grids.radii_adjust = None
        mf.conv_tol = 1e-12
        # ref_energy = mf.kernel()
        ref_energy = -151.154726483159

        # gobj = mf.Gradients()
        # gobj.grid_response = True
        # ref_gradient = gobj.kernel()
        ref_gradient = np.array([
            [ 0.0405823359386277,  0.0773931234977194,  0.0089597385457566],
            [ 0.0004014857775136, -0.0770314942224122, -0.0274377098448664],
            [-0.0549361529756331, -0.0162297858802353, -0.0025703508723347],
            [ 0.0139523312595036,  0.0158681566049312,  0.0210483221714484],
        ])

        mf = apply_cuest_wrapper(mf)
        test_energy = mf.kernel()
        assert mf.converged

        gobj = mf.Gradients()
        test_gradient = gobj.kernel()

        assert abs(test_energy - ref_energy) <= 1e-9
        assert np.max(np.abs(test_gradient - ref_gradient)) <= 1e-6

    def test_uks_hybrid_spherical(self):
        mf = UKS(self.mol_unrestricted, xc = "PBE0").density_fit(auxbasis = self.auxbasis)
        mf.grids.level = 5
        from pyscf.dft.gen_grid import sg1_prune
        mf.grids.prune = sg1_prune
        mf.grids.becke_scheme = stratmann
        mf.grids.radii_adjust = None
        mf.conv_tol = 1e-12
        # ref_energy = mf.kernel()
        ref_energy = -151.012073447433

        # gobj = mf.Gradients()
        # gobj.grid_response = True
        # ref_gradient = gobj.kernel()
        ref_gradient = np.array([
            [ 0.0451111365433339,  0.095882785974192 ,  0.0132005393781485],
            [-0.0024347443112924, -0.0953372817921192, -0.0266137644938298],
            [-0.0589595499613855, -0.0163993328629585, -0.0055380956296445],
            [ 0.0162831577293603,  0.0158538286809381,  0.0189513207453216],
        ])

        mf = apply_cuest_wrapper(mf)
        test_energy = mf.kernel()
        assert mf.converged

        gobj = mf.Gradients()
        test_gradient = gobj.kernel()

        assert abs(test_energy - ref_energy) <= 1e-9
        assert np.max(np.abs(test_gradient - ref_gradient)) <= 1e-7

    # def test_uks_range_separated_spherical(self):
    #     ### TODO
    #     raise NotImplementedError()

    # def test_uks_range_separated_cartesian(self):
    #     ### TODO
    #     raise NotImplementedError()

    def test_rks_with_dispersion(self):
        mf = RKS(self.mol_sph, xc = "PBE0").density_fit(auxbasis = self.auxbasis)
        mf.grids.atom_grid = (99,590)
        mf.grids.becke_scheme = stratmann
        mf.grids.radii_adjust = None
        mf.disp = "d4:pbe0"
        mf.conv_tol = 1e-12
        # ref_energy = mf.kernel()
        # ref_dispersion_energy = mf.get_dispersion()
        ref_energy = -151.43738028079676
        ref_dispersion_energy = -0.000540651238426269

        # gobj = mf.Gradients()
        # gobj.grid_response = True
        # ref_gradient = gobj.kernel()
        ref_gradient = np.array([
            [ 0.0076447901312165,  0.022757396670689 ,  0.015685570301247 ],
            [ 0.0347965805843842, -0.0266053675199013, -0.0223668112098732],
            [-0.0200540877344161, -0.0091370679134555, -0.0110869363812426],
            [-0.0223872829823043,  0.0129850387625535,  0.0177681772897176],
        ])

        mf = apply_cuest_wrapper(mf)
        assert mf.do_disp()
        test_energy = mf.kernel()
        assert mf.converged
        test_dispersion_energy = mf.get_dispersion()

        gobj = mf.Gradients()
        test_gradient = gobj.kernel()

        assert abs(test_energy - ref_energy) <= 1e-9
        assert abs(test_dispersion_energy - ref_dispersion_energy) <= 1e-12
        assert np.max(np.abs(test_gradient - ref_gradient)) <= 1e-7

    def test_rks_vv10_spherical(self):
        mf = RKS(self.mol_sph, xc = "B97MV").density_fit(auxbasis = self.auxbasis)
        mf.grids.atom_grid = (50,194)
        mf.grids.becke_scheme = stratmann
        mf.grids.radii_adjust = None
        mf.nlcgrids.atom_grid = (20,86)
        mf.nlcgrids.becke_scheme = stratmann
        mf.nlcgrids.radii_adjust = None
        mf.conv_tol = 1e-12
        # ref_energy = mf.kernel()
        ref_energy = -151.548045318808

        # gobj = mf.Gradients()
        # gobj.grid_response = True
        # ref_gradient = gobj.kernel()
        ref_gradient = np.array([
            [ 0.0066332529534632,  0.0100430045925215,  0.0142735615897495],
            [ 0.0353064660267146, -0.0143557436962514, -0.0221719297119023],
            [-0.0186836552773175, -0.0084534279489525, -0.0103866636976877],
            [-0.0232560637028483,  0.0127661670527255,  0.0182850318198577],
        ])

        mf = apply_cuest_wrapper(mf)
        test_energy = mf.kernel()
        assert mf.converged

        gobj = mf.Gradients()
        test_gradient = gobj.kernel()

        assert abs(test_energy - ref_energy) <= 1e-7
        assert np.max(np.abs(test_gradient - ref_gradient)) <= 1e-7

    def test_rks_vv10_cartesian(self):
        mf = RKS(self.mol_cart, xc = "B97MV").density_fit(auxbasis = self.auxbasis)
        mf.grids.atom_grid = (99,590)
        mf.grids.becke_scheme = stratmann
        mf.grids.radii_adjust = None
        mf.nlcgrids.level = 3
        mf.nlcgrids.becke_scheme = stratmann
        mf.nlcgrids.radii_adjust = None
        mf.conv_tol = 1e-12
        # ref_energy = mf.kernel()
        ref_energy = -151.549369443725

        # gobj = mf.Gradients()
        # gobj.grid_response = True
        # ref_gradient = gobj.kernel()
        ref_gradient = np.array([
            [ 0.0050152303418058,  0.0110963854126069,  0.0134631167258829],
            [ 0.0360056518369418, -0.0155083176329374, -0.0227022610176562],
            [-0.0171802460115469, -0.008425267024078 , -0.0094714012045511],
            [-0.023840636167197 ,  0.0128371992443888,  0.0187105454963485],
        ])

        mf = apply_cuest_wrapper(mf)
        test_energy = mf.kernel()
        assert mf.converged

        gobj = mf.Gradients()
        test_gradient = gobj.kernel()

        assert abs(test_energy - ref_energy) <= 1e-4 # Cuest uses spherical auxbasis, pyscf uses cartesian auxbasis, they don't match well
        assert np.max(np.abs(test_gradient - ref_gradient)) <= 1e-4

    def test_uks_vv10_spherical(self):
        mf = UKS(self.mol_unrestricted, xc = "B97MV").density_fit(auxbasis = self.auxbasis)
        mf.grids.atom_grid = (50,194)
        mf.grids.becke_scheme = stratmann
        mf.grids.radii_adjust = None
        mf.nlcgrids.atom_grid = (20,86)
        mf.nlcgrids.becke_scheme = stratmann
        mf.nlcgrids.radii_adjust = None
        mf.conv_tol = 1e-12
        # ref_energy = mf.kernel()
        ref_energy = -151.125040895988

        # gobj = mf.Gradients()
        # gobj.grid_response = True
        # ref_gradient = gobj.kernel()
        ref_gradient = np.array([
            [ 0.0438253867458369,  0.078535445138959 ,  0.0109191517348799],
            [-0.0017712533563494, -0.0783672569375859, -0.0263241031857531],
            [-0.0571377930856762, -0.0155710655702049, -0.0043885461871895],
            [ 0.0150836596961996,  0.0154028773688586,  0.0197934976380647],
        ])

        mf = apply_cuest_wrapper(mf)
        test_energy = mf.kernel()
        assert mf.converged

        gobj = mf.Gradients()
        test_gradient = gobj.kernel()

        assert abs(test_energy - ref_energy) <= 1e-7
        assert np.max(np.abs(test_gradient - ref_gradient)) <= 1e-7

    def test_rhf_pcm_spherical(self):
        mf = RHF(self.mol_sph).density_fit(auxbasis = self.auxbasis)
        mf = mf.PCM()
        mf.with_solvent.surface_discretization_method = "ISWIG"
        mf.conv_tol = 1e-12
        # ref_energy = mf.kernel()
        ref_energy = -150.832912134331

        # gobj = mf.Gradients()
        # ref_gradient = gobj.kernel()
        ref_gradient = np.array([
            [-0.01440432,  0.04994651,  0.0097793 ],
            [ 0.05648449, -0.05459643, -0.03529997],
            [-0.00324735, -0.01180676, -0.00287872],
            [-0.03883283,  0.01645667,  0.02839939],
        ])

        mf = apply_cuest_wrapper(mf)
        test_energy = mf.kernel()
        assert mf.converged

        gobj = mf.Gradients()
        test_gradient = gobj.kernel()

        assert abs(test_energy - ref_energy) <= 1e-9
        assert np.max(np.abs(test_gradient - ref_gradient)) <= 1e-7

    def test_rks_pcm_spherical(self):
        mf = RKS(self.mol_sph, xc = "B3LYP").density_fit(auxbasis = self.auxbasis)
        mf.grids.atom_grid = (50,194)
        mf.grids.becke_scheme = stratmann
        mf.grids.radii_adjust = None
        mf = mf.PCM()
        mf.with_solvent.surface_discretization_method = "ISWIG"
        mf.conv_tol = 1e-12
        # ref_energy = mf.kernel()
        ref_energy = -151.61181099096

        # gobj = mf.Gradients()
        # gobj.grid_response = True
        # ref_gradient = gobj.kernel()
        ref_gradient = np.array([
            [ 0.00912088,  0.01023625,  0.01853435],
            [ 0.03300452, -0.01430458, -0.01760946],
            [-0.02390403, -0.01149941, -0.01471115],
            [-0.01822137,  0.01556774,  0.01378625],
        ])

        mf = apply_cuest_wrapper(mf)
        test_energy = mf.kernel()
        assert mf.converged

        gobj = mf.Gradients()
        test_gradient = gobj.kernel()

        assert abs(test_energy - ref_energy) <= 1e-9
        assert np.max(np.abs(test_gradient - ref_gradient)) <= 1e-7

    def test_uks_pcm_spherical(self):
        mf = UKS(self.mol_unrestricted, xc = "M06L").density_fit(auxbasis = self.auxbasis)
        mf.grids.level = 1
        mf.grids.becke_scheme = stratmann
        mf.grids.radii_adjust = None
        mf.conv_tol = 1e-12
        mf = mf.PCM()
        mf.with_solvent.eps = 10
        mf.with_solvent.lebedev_order = 3
        mf.with_solvent.method = "COSMO"
        mf.with_solvent.surface_discretization_method = "ISWIG"
        mf.conv_tol = 1e-12
        # ref_energy = mf.kernel()
        ref_energy = -151.264505317404

        # gobj = mf.Gradients()
        # gobj.grid_response = True
        # ref_gradient = gobj.kernel()
        ref_gradient = np.array([
            [ 0.04366383,  0.08099353,  0.01273346],
            [-0.00284979, -0.08092047, -0.02451411],
            [-0.05656637, -0.01514429, -0.00588853],
            [ 0.01575234,  0.01507123,  0.01766918],
        ])

        mf = apply_cuest_wrapper(mf)
        test_energy = mf.kernel()
        assert mf.converged

        gobj = mf.Gradients()
        test_gradient = gobj.kernel()

        assert abs(test_energy - ref_energy) <= 1e-9
        assert np.max(np.abs(test_gradient - ref_gradient)) <= 1e-7

    def test_rhf_ecp_spherical(self):
        mf = RHF(self.mol_ecp).density_fit(auxbasis = self.auxbasis)
        mf.conv_tol = 1e-12
        # ref_energy = mf.kernel()
        ref_energy = -928.411537297789

        # gobj = mf.Gradients()
        # ref_gradient = gobj.kernel()
        ref_gradient = np.array([
            [-4.02181659e-05, -4.31103368e-14,  5.12514757e-03],
            [-6.20080713e-06,  4.55527296e-16,  1.35310249e-02],
            [-2.99121187e-03, -3.53840332e-14, -6.23189602e-03],
            [ 1.51881542e-03, -2.66299573e-03, -6.21213821e-03],
            [ 1.51881542e-03,  2.66299573e-03, -6.21213821e-03],
        ])

        mf = apply_cuest_wrapper(mf)
        test_energy = mf.kernel()
        assert mf.converged

        gobj = mf.Gradients()
        test_gradient = gobj.kernel()

        assert abs(test_energy - ref_energy) <= 1e-5
        assert np.max(np.abs(test_gradient - ref_gradient)) <= 1e-5

    def test_rks_ecp_cartesian(self):
        mf = RKS(self.mol_ecp_cart, xc = "B3LYP").density_fit(auxbasis = self.auxbasis)
        mf.grids.atom_grid = (50,194)
        mf.grids.becke_scheme = stratmann
        mf.grids.radii_adjust = None
        mf.conv_tol = 1e-12
        # ref_energy = mf.kernel()
        ref_energy = -932.111319110805

        # gobj = mf.Gradients()
        # gobj.grid_response = True
        # ref_gradient = gobj.kernel()
        ref_gradient = np.array([
            [ 7.56308911e-04, -3.73526435e-07,  4.63577676e-03],
            [-3.12493883e-05,  6.45296434e-08,  6.19196277e-03],
            [-1.02988999e-02,  4.33261795e-08, -3.42718436e-03],
            [ 4.78686605e-03, -8.40056055e-03, -3.70030385e-03],
            [ 4.78697326e-03,  8.40082125e-03, -3.70025216e-03],
        ])

        mf = apply_cuest_wrapper(mf)
        test_energy = mf.kernel()
        assert mf.converged

        gobj = mf.Gradients()
        test_gradient = gobj.kernel()

        assert abs(test_energy - ref_energy) <= 1e-4
        assert np.max(np.abs(test_gradient - ref_gradient)) <= 1e-4

    def test_uks_ecp_spherical(self):
        mf = UKS(self.mol_ecp_unrestricted, xc = "B97MV").density_fit(auxbasis = self.auxbasis)
        mf.grids.atom_grid = (20,86)
        mf.grids.becke_scheme = stratmann
        mf.grids.radii_adjust = None
        mf.nlcgrids.atom_grid = (20,50)
        mf.nlcgrids.becke_scheme = stratmann
        mf.nlcgrids.radii_adjust = None
        mf.conv_tol = 1e-12
        # ref_energy = mf.kernel()
        ref_energy = -931.0600399723028

        # gobj = mf.Gradients()
        # gobj.grid_response = True
        # ref_gradient = gobj.kernel()
        ref_gradient = np.array([
            [ 1.26700485e-03,  9.73479553e-15,  3.88124852e-02],
            [ 7.14969242e-03,  1.06719878e-14, -1.28305758e-02],
            [-4.20834863e-03,  5.75562391e-03, -1.29909547e-02],
            [-4.20834863e-03, -5.75562391e-03, -1.29909547e-02],
        ])

        mf = apply_cuest_wrapper(mf)
        test_energy = mf.kernel()
        assert mf.converged

        gobj = mf.Gradients()
        test_gradient = gobj.kernel()

        assert abs(test_energy - ref_energy) <= 1e-5
        assert np.max(np.abs(test_gradient - ref_gradient)) <= 1e-5

    def test_rks_range_separated_spherical(self):
        mf = RKS(self.mol_sph, xc = "HSE06").density_fit(auxbasis = self.auxbasis)
        mf.grids.atom_grid = (50,194)
        mf.grids.becke_scheme = stratmann
        mf.grids.radii_adjust = None
        mf.conv_tol = 1e-12
        # ref_energy = mf.kernel()
        ref_energy = -151.45067590932848

        # gobj = mf.Gradients()
        # gobj.grid_response = True
        # ref_gradient = gobj.kernel()
        ref_gradient = np.array([
            [ 0.0074116043839396,  0.021443131795337 ,  0.0155725604674547],
            [ 0.0348681132287065, -0.0253152666594154, -0.0222693716981843],
            [-0.0199923558525441, -0.0092677296618848, -0.0110661897588653],
            [-0.0222873617600952,  0.013139864525894 ,  0.0177630009896059],
        ])

        mf = apply_cuest_wrapper(mf)
        test_energy = mf.kernel()
        assert mf.converged

        gobj = mf.Gradients()
        test_gradient = gobj.kernel()

        assert abs(test_energy - ref_energy) <= 1e-5
        assert np.max(np.abs(test_gradient - ref_gradient)) <= 2e-5

    def test_rks_range_separated_spherical_vv10(self):
        mf = RKS(self.mol_sph, xc = "wB97MV").density_fit(auxbasis = self.auxbasis)
        mf.grids.atom_grid = (50,194)
        mf.grids.becke_scheme = stratmann
        mf.grids.radii_adjust = None
        mf.nlcgrids.atom_grid = (50,194)
        mf.nlcgrids.becke_scheme = stratmann
        mf.nlcgrids.radii_adjust = None
        mf.conv_tol = 1e-12
        # ref_energy = mf.kernel()
        ref_energy = -151.55017095988154

        # gobj = mf.Gradients()
        # gobj.grid_response = True
        # ref_gradient = gobj.kernel()
        ref_gradient = np.array([
            [ 0.0081383287228691,  0.0196076375368328,  0.0159138960001456],
            [ 0.0340640269148966, -0.0234386879629493, -0.0214609201247171],
            [-0.0207748289132366, -0.0094169051332886, -0.0115629254416774],
            [-0.0214275267245276,  0.0132479555594929,  0.0171099495662586],
        ])

        mf = apply_cuest_wrapper(mf)
        test_energy = mf.kernel()
        assert mf.converged

        gobj = mf.Gradients()
        test_gradient = gobj.kernel()

        assert abs(test_energy - ref_energy) <= 2e-5
        assert np.max(np.abs(test_gradient - ref_gradient)) <= 1e-5

    def test_uks_range_separated_spherical(self):
        mf = UKS(self.mol_unrestricted, xc = "CAMB3LYP").density_fit(auxbasis = self.auxbasis)
        mf.grids.atom_grid = (99,590)
        mf.grids.becke_scheme = stratmann
        mf.grids.radii_adjust = None
        mf.conv_tol = 1e-12
        # ref_energy = mf.kernel()
        ref_energy = -151.11766011558672

        # gobj = mf.Gradients()
        # gobj.grid_response = True
        # ref_gradient = gobj.kernel()
        ref_gradient = np.array([
            [ 0.0456692395736376,  0.0962668059440226,  0.0142745084244549],
            [-0.0032481844643257, -0.0956858854833733, -0.0251330307906019],
            [-0.0606130674029304, -0.017572223679199 , -0.0066693850109969],
            [ 0.0181920122935919,  0.016991303218574 ,  0.0175279073771299],
        ])

        mf = apply_cuest_wrapper(mf)
        test_energy = mf.kernel()
        assert mf.converged

        gobj = mf.Gradients()
        test_gradient = gobj.kernel()

        assert abs(test_energy - ref_energy) <= 1e-5
        assert np.max(np.abs(test_gradient - ref_gradient)) <= 1e-5

    def test_rks_geometry_optimiation(self):
        mol = pyscf.M(
            atom = '''
                H      1.161000    0.066100    1.023800
                C      0.657900   -0.004500    0.063900
                H      1.335200   -0.083000   -0.781500
                C     -0.657900    0.004500   -0.063900
                H     -1.299706    0.492883    0.733789
                H     -1.160800   -0.066100   -1.023900
            ''', # Distorted ethene
            basis='def2-svp',
            verbose = 4,
        )

        mf = RKS(mol, xc = "B3LYP").density_fit(auxbasis = "def2-universal-jkfit")
        mf.grids.atom_grid = (50,194)
        mf.grids.becke_scheme = stratmann
        mf.grids.radii_adjust = None
        mf.conv_tol = 1e-12

        mf = apply_cuest_wrapper(mf)

        from pyscf.geomopt.geometric_solver import optimize
        mol_eq = optimize(mf, maxsteps = 20)

        # In order to get this reference result, you need to turn on grid_response in g_scanner in geometric_solver
        ref_geometry = np.array([
            [ 2.18510795,  0.28904983,  1.94854842],
            [ 1.26010701,  0.03112532,  0.11627166],
            [ 2.49294593, -0.39558379, -1.48919977],
            [-1.23754392,  0.22706461, -0.14643388],
            [-2.47038551,  0.65369928,  1.45907265],
            [-2.16277957, -0.03078865, -1.97860878],
        ])

        test_geometry = mol_eq.atom_coords()

        assert np.max(np.abs(test_geometry - ref_geometry)) < 1e-5

    def test_rks_geometry_optimiation_pcm(self):
        mol = pyscf.M(
            atom = '''
                H      1.200100    0.036300    0.843100
                C      0.703100    0.008300   -0.130500
                H      0.987700    0.894300   -0.711400
                H      1.015500   -0.891800   -0.674200
                O     -0.658200   -0.006700    0.173000
                H     -1.156984   -0.740964   -0.955624
            ''', # Distorted ethene
            basis='6-31g',
            verbose = 4,
        )

        mf = RKS(mol, xc = "B97MV").density_fit(auxbasis = "def2-universal-jkfit")
        mf.grids.atom_grid = (50,194)
        mf.grids.becke_scheme = stratmann
        mf.grids.radii_adjust = None
        mf.nlcgrids.atom_grid = (30,110)
        mf.nlcgrids.becke_scheme = stratmann
        mf.nlcgrids.radii_adjust = None
        mf.conv_tol = 1e-12

        mf = mf.PCM()
        mf.with_solvent.lebedev_order = 11
        mf.with_solvent.method = "C-PCM"
        mf.with_solvent.surface_discretization_method = "ISWIG"

        mf = apply_cuest_wrapper(mf)

        from pyscf.geomopt.geometric_solver import optimize
        mol_eq = optimize(mf, maxsteps = 20)

        # In order to get this reference result, you need to turn on grid_response in g_scanner in geometric_solver
        ref_geometry = np.array([
            [ 2.18549005,  0.69076327,  1.37773576],
            [ 1.3253293 ,  0.01624309, -0.36117271],
            [ 1.39605385,  1.52356225, -1.77297937],
            [ 2.39992446, -1.60657166, -1.05506676],
            [-1.25394697, -0.6634382 ,  0.28564292],
            [-2.10102519, -1.28443285, -1.22489057],
        ])

        test_geometry = mol_eq.atom_coords()

        assert np.max(np.abs(test_geometry - ref_geometry)) < 1e-5

    def test_fast_pyscf_cuest_spherical_reorder(self):
        mol = pyscf.M(
            atom = "He 0 0 0; He 0 0 10; Ne 0 0 100",
            basis = {"He" : """
                He S
                1.0 1.0
                He P
                1.0 1.0
                He D
                1.0 1.0
                He F
                1.0 1.0
                He G
                1.0 1.0
            """, "Ne" : """
                Ne S
                1.0 1.0
                Ne S
                10.0 1.0
                Ne D
                1.0 1.0
                Ne G
                1.0 1.0
            """},
            verbose = 0,
        )

        import cupy as cp
        from gpu4pyscf.lib.cuest_wrapper import _cuest_pyscf_reorder_spherical_slow, _cuest_pyscf_reorder_spherical

        ref_M = cp.random.rand(mol.nao, 10, 10)
        test_M = ref_M.copy()
        _cuest_pyscf_reorder_spherical_slow(mol, ref_M, axis = [0], cuest_to_pyscf = True)
        _cuest_pyscf_reorder_spherical(mol, test_M, axis = [0], cuest_to_pyscf = True)
        assert cp.max(cp.abs(test_M - ref_M)) == 0.0

        ref_M = cp.random.rand(10, mol.nao, 10)
        test_M = ref_M.copy()
        _cuest_pyscf_reorder_spherical_slow(mol, ref_M, axis = [1], cuest_to_pyscf = True)
        _cuest_pyscf_reorder_spherical(mol, test_M, axis = [1], cuest_to_pyscf = True)
        assert cp.max(cp.abs(test_M - ref_M)) == 0.0

        ref_M = cp.random.rand(10, 10, mol.nao)
        test_M = ref_M.copy()
        _cuest_pyscf_reorder_spherical_slow(mol, ref_M, axis = [2], cuest_to_pyscf = False)
        _cuest_pyscf_reorder_spherical(mol, test_M, axis = [2], cuest_to_pyscf = False)
        assert cp.max(cp.abs(test_M - ref_M)) == 0.0

        ref_M = cp.random.rand(mol.nao, mol.nao)
        test_M = ref_M.copy()
        _cuest_pyscf_reorder_spherical_slow(mol, ref_M, cuest_to_pyscf = False)
        _cuest_pyscf_reorder_spherical(mol, test_M, cuest_to_pyscf = False)
        assert cp.max(cp.abs(test_M - ref_M)) == 0.0

        ref_M = cp.random.rand(2, mol.nao, mol.nao)
        test_M = ref_M.copy()
        _cuest_pyscf_reorder_spherical_slow(mol, ref_M, axis = [1,2], cuest_to_pyscf = False)
        _cuest_pyscf_reorder_spherical(mol, test_M, axis = [1,2], cuest_to_pyscf = False)
        assert cp.max(cp.abs(test_M - ref_M)) == 0.0

    def test_turn_off_everything_cuest_rks(self):
        mf = RKS(self.mol_sph, xc = "B97MV").density_fit(auxbasis = "def2-universal-jkfit")
        mf.grids.atom_grid = (50,194)
        mf.grids.becke_scheme = stratmann
        mf.grids.radii_adjust = None
        mf.nlcgrids.atom_grid = (30,110)
        mf.nlcgrids.becke_scheme = stratmann
        mf.nlcgrids.radii_adjust = None
        mf.conv_tol = 1e-12

        mf = mf.PCM()
        mf.with_solvent.lebedev_order = 11
        mf.with_solvent.method = "C-PCM"
        mf.with_solvent.surface_discretization_method = "ISWIG"

        # ref_energy = mf.kernel()
        ref_energy = -151.55876540852802

        # gobj = mf.Gradients()
        # gobj.grid_response = True
        # ref_gradient = gobj.kernel()
        ref_gradient = np.array([
            [ 0.0061999326655547,  0.0103113207464326,  0.0161820460746163],
            [ 0.0359435221113695, -0.0146739202537985, -0.0205672949252587],
            [-0.0197138150630107, -0.0097682512894919, -0.0122285636555485],
            [-0.0224296397149849,  0.0141308507967007,  0.0166138125060378],
        ])

        mf = apply_cuest_wrapper(mf)
        mf.turn_on_cuest_hcore = False
        mf.turn_on_cuest_jk = False
        mf.turn_on_cuest_xc = False
        mf.turn_on_cuest_nlc = False
        mf.turn_on_cuest_pcm = False

        test_energy = mf.kernel()
        assert mf.converged

        gobj = mf.Gradients()
        test_gradient = gobj.kernel()

        assert abs(test_energy - ref_energy) <= 1e-10
        assert np.max(np.abs(test_gradient - ref_gradient)) <= 1e-7

    def test_turn_off_everything_cuest_uks(self):
        mf = UKS(self.mol_unrestricted, xc = "B97MV").density_fit(auxbasis = "def2-universal-jkfit")
        mf.grids.atom_grid = (50,194)
        mf.grids.becke_scheme = stratmann
        mf.grids.radii_adjust = None
        mf.nlcgrids.atom_grid = (30,110)
        mf.nlcgrids.becke_scheme = stratmann
        mf.nlcgrids.radii_adjust = None
        mf.conv_tol = 1e-12

        mf = mf.PCM()
        mf.with_solvent.lebedev_order = 11
        mf.with_solvent.method = "C-PCM"
        mf.with_solvent.surface_discretization_method = "ISWIG"

        # ref_energy = mf.kernel()
        ref_energy = -151.2552951119203

        # gobj = mf.Gradients()
        # gobj.grid_response = True
        # ref_gradient = gobj.kernel()
        ref_gradient = np.array([
            [ 0.0436628435897044,  0.0822305284665879,  0.0135398542832707],
            [-0.0014862073884895, -0.0825295878691523, -0.0248987836605871],
            [-0.0562402640818798, -0.014300558402444 , -0.0063823270650011],
            [ 0.0140636278795982,  0.0145996178048596,  0.0177412564423006],
        ])

        mf = apply_cuest_wrapper(mf)
        mf.turn_on_cuest_hcore = False
        mf.turn_on_cuest_jk = False
        mf.turn_on_cuest_xc = False
        mf.turn_on_cuest_nlc = False
        mf.turn_on_cuest_pcm = False

        test_energy = mf.kernel()
        assert mf.converged

        gobj = mf.Gradients()
        test_gradient = gobj.kernel()

        assert abs(test_energy - ref_energy) <= 1e-10
        assert np.max(np.abs(test_gradient - ref_gradient)) <= 1e-7

    def test_turn_off_everything_cuest_rks_range_separated_mr(self):
        mf = RKS(self.mol_sph, xc = "camb3lyp").density_fit(auxbasis = "def2-universal-jkfit")
        mf.grids.atom_grid = (50,194)
        mf.grids.becke_scheme = stratmann
        mf.grids.radii_adjust = None
        mf.conv_tol = 1e-12

        # mf.range_separated_mode = "mix_inside_kernel"
        # ref_energy = mf.kernel()
        ref_energy = -151.54951113760575

        # gobj = mf.Gradients()
        # gobj.grid_response = True
        # ref_gradient = gobj.kernel()
        ref_gradient = np.array([
            [ 0.0080841452957281,  0.0204241669251868,  0.0161708377200502],
            [ 0.0341384919400911, -0.0242302793941285, -0.0213445361879838],
            [-0.0213248247893283, -0.0100196030121451, -0.0117643207922606],
            [-0.0208978124464863,  0.0138257154810884,  0.016938019260184 ],
        ])

        mf = apply_cuest_wrapper(mf)
        mf.turn_on_cuest_hcore = False
        mf.turn_on_cuest_jk = False
        mf.turn_on_cuest_xc = False
        mf.turn_on_cuest_nlc = False
        mf.turn_on_cuest_pcm = False

        test_energy = mf.kernel()
        assert mf.converged

        gobj = mf.Gradients()
        test_gradient = gobj.kernel()

        assert abs(test_energy - ref_energy) <= 1e-10
        assert np.max(np.abs(test_gradient - ref_gradient)) <= 1e-7

    def test_turn_off_everything_cuest_rks_range_separated_sr(self):
        mf = RKS(self.mol_sph, xc = "hse06").density_fit(auxbasis = "def2-universal-jkfit")
        mf.grids.atom_grid = (50,194)
        mf.grids.becke_scheme = stratmann
        mf.grids.radii_adjust = None
        mf.conv_tol = 1e-12

        # mf.range_separated_mode = "mix_inside_kernel"
        # ref_energy = mf.kernel()
        ref_energy = -151.45067591562207

        # gobj = mf.Gradients()
        # gobj.grid_response = True
        # ref_gradient = gobj.kernel()
        ref_gradient = np.array([
            [ 0.0074116027062763,  0.0214431292209802,  0.015572558029087 ],
            [ 0.0348681135318978, -0.0253152654316366, -0.0222693740052486],
            [-0.0199923526019794, -0.0092677273202593, -0.0110661870133217],
            [-0.0222873636362149,  0.0131398635309203,  0.0177630029894991],
        ])

        mf = apply_cuest_wrapper(mf)
        mf.turn_on_cuest_hcore = False
        mf.turn_on_cuest_jk = False
        mf.turn_on_cuest_xc = False
        mf.turn_on_cuest_nlc = False
        mf.turn_on_cuest_pcm = False

        test_energy = mf.kernel()
        assert mf.converged

        gobj = mf.Gradients()
        test_gradient = gobj.kernel()

        assert abs(test_energy - ref_energy) <= 3e-10
        assert np.max(np.abs(test_gradient - ref_gradient)) <= 1e-7

        ### ECP below

        mf = RKS(self.mol_ecp, xc = "hse06").density_fit(auxbasis = "def2-universal-jkfit")
        mf.grids.atom_grid = (50,194)
        mf.grids.becke_scheme = stratmann
        mf.grids.radii_adjust = None
        mf.conv_tol = 1e-10
        mf = mf.PCM()
        mf.with_solvent.lebedev_order = 11
        mf.with_solvent.method = "C-PCM"
        mf.with_solvent.surface_discretization_method = "ISWIG"

        # mf.range_separated_mode = "mix_inside_kernel"
        # ref_energy = mf.kernel()
        ref_energy = -931.8239524067826

        # gobj = mf.Gradients()
        # gobj.grid_response = True
        # ref_gradient = gobj.kernel()
        ref_gradient = np.array([
            [ 0.0006743912298126, -0.0000000000025612,  0.0101582445702521],
            [-0.0000739064035659, -0.0000000000000168,  0.004070421597122 ],
            [-0.0028409121786576, -0.0000000000000118, -0.0046258513139239],
            [ 0.0011202136753514, -0.0020554867369655, -0.0048014074272661],
            [ 0.0011202136772325,  0.0020554867398083, -0.0048014074261418],
        ])

        mf = apply_cuest_wrapper(mf)
        mf.turn_on_cuest_hcore = False
        mf.turn_on_cuest_jk = False
        mf.turn_on_cuest_xc = False
        mf.turn_on_cuest_nlc = False
        mf.turn_on_cuest_pcm = False

        test_energy = mf.kernel()
        assert mf.converged

        gobj = mf.Gradients()
        test_gradient = gobj.kernel()

        assert abs(test_energy - ref_energy) <= 3e-10
        assert np.max(np.abs(test_gradient - ref_gradient)) <= 5e-7

    def test_turn_off_xc_rks(self):
        mf = RKS(self.mol_sph, xc = "PBE").density_fit(auxbasis = self.auxbasis)
        mf.grids.atom_grid = (50,194)
        from gpu4pyscf.dft.gen_grid import original_becke
        from gpu4pyscf.dft.radi import treutler_atomic_radii_adjust
        mf.grids.becke_scheme = original_becke
        mf.grids.radii_adjust = treutler_atomic_radii_adjust
        mf.conv_tol = 1e-12
        # ref_energy = mf.kernel()
        ref_energy = -151.44754580781756

        # gobj = mf.Gradients()
        # gobj.grid_response = True
        # ref_gradient = gobj.kernel()
        ref_gradient = np.array([
            [ 0.018167960483545 ,  0.003148471368462 ,  0.0201228515860936],
            [ 0.0245139382570376, -0.0068424979524799, -0.0138759432810263],
            [-0.0301722785930933, -0.009822446230231 , -0.0169911275329757],
            [-0.0125096201486006,  0.0135164728140924,  0.0107442192276996],
        ])

        mf = apply_cuest_wrapper(mf)
        mf.turn_on_cuest_xc = False
        mf.grids._backup_grids.becke_scheme = original_becke
        mf.grids._backup_grids.radii_adjust = treutler_atomic_radii_adjust

        test_energy = mf.kernel()
        assert mf.converged

        gobj = mf.Gradients()
        test_gradient = gobj.kernel()

        assert abs(test_energy - ref_energy) <= 1e-10
        assert np.max(np.abs(test_gradient - ref_gradient)) <= 1e-7

    def test_additional_precision_control_parameters(self):
        from gpu4pyscf.lib.cuest_wrapper import ce
        test_parameters = {
            # 1e
            "CUEST_POTENTIALCOMPUTE_PARAMETERS_FFLOAT_USAGE_MODE" : ce.CuestFfloatUsageMode.CUEST_FFLOAT_USAGE_MODE_DEFAULT,
            "CUEST_POTENTIALCOMPUTE_PARAMETERS_JIT_USAGE_MODE" : ce.CuestJITUsageMode.CUEST_JIT_USAGE_MODE_ON,
            "CUEST_POTENTIALDERIVATIVECOMPUTE_PARAMETERS_FFLOAT_USAGE_MODE" : ce.CuestFfloatUsageMode.CUEST_FFLOAT_USAGE_MODE_OFF,
            "CUEST_POTENTIALDERIVATIVECOMPUTE_PARAMETERS_JIT_USAGE_MODE" : ce.CuestJITUsageMode.CUEST_JIT_USAGE_MODE_ON,

            "CUEST_ECPCOMPUTE_PARAMETERS_DETAIL_POTENTIAL_ASSEMBLY_FIXEDPOINT_EMULATION_USAGE_MODE" : ce.CuestEmulationUsageMode.CUEST_EMULATION_USAGE_MODE_DEFAULT,
            "CUEST_ECPCOMPUTE_PARAMETERS_DETAIL_POTENTIAL_ASSEMBLY_FIXEDPOINT_EMULATION_MANTISSA_BIT_COUNT" : 55,
            "CUEST_ECPDERIVATIVECOMPUTE_PARAMETERS_DETAIL_GRADIENT_COLLOCATION_FIXEDPOINT_EMULATION_USAGE_MODE" : ce.CuestEmulationUsageMode.CUEST_EMULATION_USAGE_MODE_DEFAULT,
            "CUEST_ECPDERIVATIVECOMPUTE_PARAMETERS_DETAIL_GRADIENT_COLLOCATION_FIXEDPOINT_EMULATION_MANTISSA_BIT_COUNT" : 55,

            # DF J/K Fock
            "CUEST_DFINTPLAN_PARAMETERS_DETAIL_THREE_INDEX_FITTING_FIXEDPOINT_EMULATION_USAGE_MODE" : ce.CuestEmulationUsageMode.CUEST_EMULATION_USAGE_MODE_DEFAULT,
            "CUEST_DFINTPLAN_PARAMETERS_DETAIL_THREE_INDEX_FITTING_FIXEDPOINT_EMULATION_MANTISSA_BIT_COUNT" : 63,
            "CUEST_DFCOULOMBCOMPUTE_PARAMETERS_JIT_USAGE_MODE" : ce.CuestJITUsageMode.CUEST_JIT_USAGE_MODE_ON,
            "CUEST_DFCOULOMBCOMPUTE_PARAMETERS_FFLOAT_USAGE_MODE" : ce.CuestFfloatUsageMode.CUEST_FFLOAT_USAGE_MODE_DEFAULT,
            "CUEST_DFSYMMETRICEXCHANGECOMPUTE_PARAMETERS_INT8_SLICE_COUNT" : 5,
            "CUEST_DFSYMMETRICEXCHANGECOMPUTE_PARAMETERS_INT8_MODULUS_COUNT" : 8,

            # DF J/K gradient
            "CUEST_DFSYMMETRICDERIVATIVECOMPUTE_PARAMETERS_MEMORY_POLICY" : ce.CuestDFSymmetricDerivativeComputeMemoryPolicy.CUEST_DFSYMMETRICDERIVATIVECOMPUTE_MEMORY_POLICY_DEVICECACHE,
            "CUEST_DFSYMMETRICDERIVATIVECOMPUTE_PARAMETERS_FFLOAT_USAGE_MODE" : ce.CuestFfloatUsageMode.CUEST_FFLOAT_USAGE_MODE_DEFAULT,
            "CUEST_DFSYMMETRICDERIVATIVECOMPUTE_PARAMETERS_JIT_USAGE_MODE" : ce.CuestJITUsageMode.CUEST_JIT_USAGE_MODE_ON,
            "CUEST_DFSYMMETRICDERIVATIVECOMPUTE_PARAMETERS_DETAIL_THREE_INDEX_FITTING_FIXEDPOINT_EMULATION_USAGE_MODE" : ce.CuestEmulationUsageMode.CUEST_EMULATION_USAGE_MODE_DEFAULT,
            "CUEST_DFSYMMETRICDERIVATIVECOMPUTE_PARAMETERS_DETAIL_THREE_INDEX_FITTING_FIXEDPOINT_EMULATION_MANTISSA_BIT_COUNT" : 63,
            "CUEST_DFSYMMETRICDERIVATIVECOMPUTE_PARAMETERS_DETAIL_MO_TRANSFORMATION_FIXEDPOINT_EMULATION_USAGE_MODE" : ce.CuestEmulationUsageMode.CUEST_EMULATION_USAGE_MODE_DEFAULT,
            "CUEST_DFSYMMETRICDERIVATIVECOMPUTE_PARAMETERS_DETAIL_MO_TRANSFORMATION_FIXEDPOINT_EMULATION_MANTISSA_BIT_COUNT" : 63,
            "CUEST_DFSYMMETRICDERIVATIVECOMPUTE_PARAMETERS_DETAIL_EXCHANGE_DENSITY_FIXEDPOINT_EMULATION_USAGE_MODE" : ce.CuestEmulationUsageMode.CUEST_EMULATION_USAGE_MODE_DEFAULT,
            "CUEST_DFSYMMETRICDERIVATIVECOMPUTE_PARAMETERS_DETAIL_EXCHANGE_DENSITY_FIXEDPOINT_EMULATION_MANTISSA_BIT_COUNT" : 63,
            "CUEST_DFSYMMETRICDERIVATIVECOMPUTE_PARAMETERS_DETAIL_METRIC_CONTRACTION_FIXEDPOINT_EMULATION_USAGE_MODE" : ce.CuestEmulationUsageMode.CUEST_EMULATION_USAGE_MODE_DEFAULT,
            "CUEST_DFSYMMETRICDERIVATIVECOMPUTE_PARAMETERS_DETAIL_METRIC_CONTRACTION_FIXEDPOINT_EMULATION_MANTISSA_BIT_COUNT" : 63,
            "CUEST_DFSYMMETRICDERIVATIVECOMPUTE_PARAMETERS_DETAIL_PSEUDODENSITY_FITTING_FIXEDPOINT_EMULATION_USAGE_MODE" : ce.CuestEmulationUsageMode.CUEST_EMULATION_USAGE_MODE_DEFAULT,
            "CUEST_DFSYMMETRICDERIVATIVECOMPUTE_PARAMETERS_DETAIL_PSEUDODENSITY_FITTING_FIXEDPOINT_EMULATION_MANTISSA_BIT_COUNT" : 63,

            # XC
            "CUEST_XCPOTENTIALRKSCOMPUTE_PARAMETERS_DETAIL_DENSITY_COLLOCATION_FIXEDPOINT_EMULATION_USAGE_MODE" : ce.CuestEmulationUsageMode.CUEST_EMULATION_USAGE_MODE_DEFAULT,
            "CUEST_XCPOTENTIALRKSCOMPUTE_PARAMETERS_DETAIL_DENSITY_COLLOCATION_FIXEDPOINT_EMULATION_MANTISSA_BIT_COUNT" : 55,
            "CUEST_XCPOTENTIALRKSCOMPUTE_PARAMETERS_DETAIL_POTENTIAL_ASSEMBLY_FIXEDPOINT_EMULATION_USAGE_MODE" : ce.CuestEmulationUsageMode.CUEST_EMULATION_USAGE_MODE_DEFAULT,
            "CUEST_XCPOTENTIALRKSCOMPUTE_PARAMETERS_DETAIL_POTENTIAL_ASSEMBLY_FIXEDPOINT_EMULATION_MANTISSA_BIT_COUNT" : 55,

            "CUEST_XCPOTENTIALUKSCOMPUTE_PARAMETERS_DETAIL_DENSITY_COLLOCATION_FIXEDPOINT_EMULATION_USAGE_MODE" : ce.CuestEmulationUsageMode.CUEST_EMULATION_USAGE_MODE_DEFAULT,
            "CUEST_XCPOTENTIALUKSCOMPUTE_PARAMETERS_DETAIL_DENSITY_COLLOCATION_FIXEDPOINT_EMULATION_MANTISSA_BIT_COUNT" : 55,
            "CUEST_XCPOTENTIALUKSCOMPUTE_PARAMETERS_DETAIL_POTENTIAL_ASSEMBLY_FIXEDPOINT_EMULATION_USAGE_MODE" : ce.CuestEmulationUsageMode.CUEST_EMULATION_USAGE_MODE_DEFAULT,
            "CUEST_XCPOTENTIALUKSCOMPUTE_PARAMETERS_DETAIL_POTENTIAL_ASSEMBLY_FIXEDPOINT_EMULATION_MANTISSA_BIT_COUNT" : 55,

            "CUEST_XCDERIVATIVERKSCOMPUTE_PARAMETERS_DETAIL_DENSITY_COLLOCATION_FIXEDPOINT_EMULATION_USAGE_MODE" : ce.CuestEmulationUsageMode.CUEST_EMULATION_USAGE_MODE_DEFAULT,
            "CUEST_XCDERIVATIVERKSCOMPUTE_PARAMETERS_DETAIL_DENSITY_COLLOCATION_FIXEDPOINT_EMULATION_MANTISSA_BIT_COUNT" : 55,
            "CUEST_XCDERIVATIVERKSCOMPUTE_PARAMETERS_DETAIL_GRADIENT_COLLOCATION_FIXEDPOINT_EMULATION_USAGE_MODE" : ce.CuestEmulationUsageMode.CUEST_EMULATION_USAGE_MODE_DEFAULT,
            "CUEST_XCDERIVATIVERKSCOMPUTE_PARAMETERS_DETAIL_GRADIENT_COLLOCATION_FIXEDPOINT_EMULATION_MANTISSA_BIT_COUNT" : 55,

            "CUEST_XCDERIVATIVEUKSCOMPUTE_PARAMETERS_DETAIL_DENSITY_COLLOCATION_FIXEDPOINT_EMULATION_USAGE_MODE" : ce.CuestEmulationUsageMode.CUEST_EMULATION_USAGE_MODE_DEFAULT,
            "CUEST_XCDERIVATIVEUKSCOMPUTE_PARAMETERS_DETAIL_DENSITY_COLLOCATION_FIXEDPOINT_EMULATION_MANTISSA_BIT_COUNT" : 55,
            "CUEST_XCDERIVATIVEUKSCOMPUTE_PARAMETERS_DETAIL_GRADIENT_COLLOCATION_FIXEDPOINT_EMULATION_USAGE_MODE" : ce.CuestEmulationUsageMode.CUEST_EMULATION_USAGE_MODE_DEFAULT,
            "CUEST_XCDERIVATIVEUKSCOMPUTE_PARAMETERS_DETAIL_GRADIENT_COLLOCATION_FIXEDPOINT_EMULATION_MANTISSA_BIT_COUNT" : 55,

            # Nonlocal correlation
            "CUEST_NONLOCALXCPOTENTIALRKSCOMPUTE_PARAMETERS_FFLOAT_USAGE_MODE" : ce.CuestFfloatUsageMode.CUEST_FFLOAT_USAGE_MODE_DEFAULT,
            "CUEST_NONLOCALXCPOTENTIALRKSCOMPUTE_PARAMETERS_DETAIL_DENSITY_COLLOCATION_FIXEDPOINT_EMULATION_USAGE_MODE" : ce.CuestEmulationUsageMode.CUEST_EMULATION_USAGE_MODE_DEFAULT,
            "CUEST_NONLOCALXCPOTENTIALRKSCOMPUTE_PARAMETERS_DETAIL_DENSITY_COLLOCATION_FIXEDPOINT_EMULATION_MANTISSA_BIT_COUNT" : 55,
            "CUEST_NONLOCALXCPOTENTIALRKSCOMPUTE_PARAMETERS_DETAIL_POTENTIAL_ASSEMBLY_FIXEDPOINT_EMULATION_USAGE_MODE" : ce.CuestEmulationUsageMode.CUEST_EMULATION_USAGE_MODE_DEFAULT,
            "CUEST_NONLOCALXCPOTENTIALRKSCOMPUTE_PARAMETERS_DETAIL_POTENTIAL_ASSEMBLY_FIXEDPOINT_EMULATION_MANTISSA_BIT_COUNT" : 55,

            "CUEST_NONLOCALXCPOTENTIALUKSCOMPUTE_PARAMETERS_FFLOAT_USAGE_MODE" : ce.CuestFfloatUsageMode.CUEST_FFLOAT_USAGE_MODE_DEFAULT,
            "CUEST_NONLOCALXCPOTENTIALUKSCOMPUTE_PARAMETERS_DETAIL_DENSITY_COLLOCATION_FIXEDPOINT_EMULATION_USAGE_MODE" : ce.CuestEmulationUsageMode.CUEST_EMULATION_USAGE_MODE_DEFAULT,
            "CUEST_NONLOCALXCPOTENTIALUKSCOMPUTE_PARAMETERS_DETAIL_DENSITY_COLLOCATION_FIXEDPOINT_EMULATION_MANTISSA_BIT_COUNT" : 55,
            "CUEST_NONLOCALXCPOTENTIALUKSCOMPUTE_PARAMETERS_DETAIL_POTENTIAL_ASSEMBLY_FIXEDPOINT_EMULATION_USAGE_MODE" : ce.CuestEmulationUsageMode.CUEST_EMULATION_USAGE_MODE_DEFAULT,
            "CUEST_NONLOCALXCPOTENTIALUKSCOMPUTE_PARAMETERS_DETAIL_POTENTIAL_ASSEMBLY_FIXEDPOINT_EMULATION_MANTISSA_BIT_COUNT" : 55,

            "CUEST_NONLOCALXCDERIVATIVERKSCOMPUTE_PARAMETERS_FFLOAT_USAGE_MODE" : ce.CuestFfloatUsageMode.CUEST_FFLOAT_USAGE_MODE_DEFAULT,
            "CUEST_NONLOCALXCDERIVATIVERKSCOMPUTE_PARAMETERS_DETAIL_DENSITY_COLLOCATION_FIXEDPOINT_EMULATION_USAGE_MODE" : ce.CuestEmulationUsageMode.CUEST_EMULATION_USAGE_MODE_DEFAULT,
            "CUEST_NONLOCALXCDERIVATIVERKSCOMPUTE_PARAMETERS_DETAIL_DENSITY_COLLOCATION_FIXEDPOINT_EMULATION_MANTISSA_BIT_COUNT" : 55,
            "CUEST_NONLOCALXCDERIVATIVERKSCOMPUTE_PARAMETERS_DETAIL_GRADIENT_COLLOCATION_FIXEDPOINT_EMULATION_USAGE_MODE" : ce.CuestEmulationUsageMode.CUEST_EMULATION_USAGE_MODE_DEFAULT,
            "CUEST_NONLOCALXCDERIVATIVERKSCOMPUTE_PARAMETERS_DETAIL_GRADIENT_COLLOCATION_FIXEDPOINT_EMULATION_MANTISSA_BIT_COUNT" : 55,

            "CUEST_NONLOCALXCDERIVATIVEUKSCOMPUTE_PARAMETERS_FFLOAT_USAGE_MODE" : ce.CuestFfloatUsageMode.CUEST_FFLOAT_USAGE_MODE_DEFAULT,
            "CUEST_NONLOCALXCDERIVATIVEUKSCOMPUTE_PARAMETERS_DETAIL_DENSITY_COLLOCATION_FIXEDPOINT_EMULATION_USAGE_MODE" : ce.CuestEmulationUsageMode.CUEST_EMULATION_USAGE_MODE_DEFAULT,
            "CUEST_NONLOCALXCDERIVATIVEUKSCOMPUTE_PARAMETERS_DETAIL_DENSITY_COLLOCATION_FIXEDPOINT_EMULATION_MANTISSA_BIT_COUNT" : 55,
            "CUEST_NONLOCALXCDERIVATIVEUKSCOMPUTE_PARAMETERS_DETAIL_GRADIENT_COLLOCATION_FIXEDPOINT_EMULATION_USAGE_MODE" : ce.CuestEmulationUsageMode.CUEST_EMULATION_USAGE_MODE_DEFAULT,
            "CUEST_NONLOCALXCDERIVATIVEUKSCOMPUTE_PARAMETERS_DETAIL_GRADIENT_COLLOCATION_FIXEDPOINT_EMULATION_MANTISSA_BIT_COUNT" : 55,

            # PCM
            "CUEST_PCMPOTENTIALCOMPUTE_PARAMETERS_FFLOAT_USAGE_MODE" : ce.CuestFfloatUsageMode.CUEST_FFLOAT_USAGE_MODE_DEFAULT,
            "CUEST_PCMPOTENTIALCOMPUTE_PARAMETERS_JIT_USAGE_MODE" : ce.CuestJITUsageMode.CUEST_JIT_USAGE_MODE_ON,
            "CUEST_PCMDERIVATIVECOMPUTE_PARAMETERS_FFLOAT_USAGE_MODE" : ce.CuestFfloatUsageMode.CUEST_FFLOAT_USAGE_MODE_DEFAULT,
            "CUEST_PCMDERIVATIVECOMPUTE_PARAMETERS_JIT_USAGE_MODE" : ce.CuestJITUsageMode.CUEST_JIT_USAGE_MODE_ON,
        }

        mf = RKS(self.mol_sph, xc = "wB97MV").density_fit(auxbasis = self.auxbasis)
        mf.grids.atom_grid = (50,194)
        mf.grids.becke_scheme = stratmann
        mf.grids.radii_adjust = None
        mf.nlcgrids.atom_grid = (50,194)
        mf.nlcgrids.becke_scheme = stratmann
        mf.nlcgrids.radii_adjust = None
        mf.conv_tol = 1e-10

        mf = apply_cuest_wrapper(mf)
        mf.math_mode = "default"
        mf.additional_precision_control_parameters = test_parameters

        test_energy = mf.kernel()
        assert mf.converged

        gobj = mf.Gradients()
        test_gradient = gobj.kernel()

        # Reference value from mf.math_mode = "native_fp64"
        ref_energy = -151.55018436635356
        ref_gradient = np.array([
            [ 0.008138549375293 ,  0.0196026873059161,  0.0159147257142678],
            [ 0.0340675728748769, -0.023435211645225 , -0.0214635249649007],
            [-0.0207748624227011, -0.0094154327527078, -0.0115633062058349],
            [-0.021431259827446 ,  0.0132479570920707,  0.0171121054564645],
        ])

        assert abs(test_energy - ref_energy) <= 1e-9
        assert np.max(np.abs(test_gradient - ref_gradient)) <= 1e-6

        ### RKS above, UKS below

        mf = UKS(self.mol_sph, xc = "wB97MV").density_fit(auxbasis = self.auxbasis)
        mf.grids.atom_grid = (50,194)
        mf.grids.becke_scheme = stratmann
        mf.grids.radii_adjust = None
        mf.nlcgrids.atom_grid = (50,194)
        mf.nlcgrids.becke_scheme = stratmann
        mf.nlcgrids.radii_adjust = None
        mf.conv_tol = 1e-10

        mf = apply_cuest_wrapper(mf)
        mf.math_mode = "default"
        mf.additional_precision_control_parameters = test_parameters

        test_energy = mf.kernel()
        assert mf.converged

        gobj = mf.Gradients()
        test_gradient = gobj.kernel()

        assert abs(test_energy - ref_energy) <= 1e-9
        assert np.max(np.abs(test_gradient - ref_gradient)) <= 1e-6

        ### DFT above, HF + ECP + PCM below

        mf = RHF(self.mol_ecp_cart).density_fit(auxbasis = self.auxbasis)
        mf = mf.PCM()
        mf.with_solvent.lebedev_order = 11
        mf.with_solvent.method = "C-PCM"
        mf.with_solvent.surface_discretization_method = "ISWIG"
        mf.conv_tol = 3e-10

        mf = apply_cuest_wrapper(mf)
        mf.math_mode = "default"
        mf.additional_precision_control_parameters = test_parameters

        test_energy = mf.kernel()
        assert mf.converged

        gobj = mf.Gradients()
        test_gradient = gobj.kernel()

        # Reference value from mf.math_mode = "native_fp64"
        ref_energy = -928.4183594572874
        ref_gradient = np.array([
            [ 0.0000529964217938, -0.0000000000013833,  0.0042507041505203],
            [-0.0000641943516889, -0.0000000000006034,  0.0130437421866   ],
            [-0.0032636459924198,  0.0000000000002158, -0.0059054583531993],
            [ 0.0016374219582396, -0.0028792551977511, -0.0056944939922935],
            [ 0.0016374219601629,  0.0028792551993928, -0.005694493991456 ],
        ])

        assert abs(test_energy - ref_energy) <= 1e-8
        assert np.max(np.abs(test_gradient - ref_gradient)) <= 1e-6

    def test_cuest_with_gdm(self):
        mol = pyscf.M(
            atom = """
                C        0.94054455      -0.01152091      -0.00390959
                C       -0.27309667      -0.13851223      -0.00409319
                C       -1.67604997      -0.25458966      -0.00381518
                C       -2.44189679      -1.40807448      -0.01287824
                C       -3.84081477      -1.14512030      -0.00878136
                C       -4.13038620       0.19818729       0.00308203
                S       -2.69869599       1.16992462       0.01007284
                C        2.33820378       0.12319870      -0.00415143
                C        3.19315017       1.19082272      -0.02078984
                C        4.53911846       0.74097922      -0.01114025
                C        4.42898145      -0.62636054       0.01175974
                O        3.12366760      -1.02802943       0.01662357
                H       -1.99946927      -2.39813430      -0.02214605
                H       -4.60251584      -1.91767715      -0.01465898
                H       -5.10413454       0.67146955       0.00782707
                H        5.45048689       1.32281605      -0.01954215
                H        5.16145794      -1.42168823       0.02623033
            """,
            basis = "def2-SVP",
            charge = 0,
            spin = 1,
            verbose = 0,
        )

        mf = UKS(mol, xc = "wB97X").density_fit(auxbasis = "def2-universal-jkfit")
        mf.conv_tol = 1e-10
        mf.grids.atom_grid = (99,590)
        mf.nlcgrids.atom_grid = (50,194)
        mf.max_cycle = 100
        mf.conv_tol_grad = 1e-6

        dm0 = mf.get_init_guess(key='qchem_sad') # Yes, we start with a spin-averaged guess
        mf.conv_tol = 1e-10

        mf = apply_cuest_wrapper(mf)
        mf.math_mode = "default"

        mf = gdm(mf)
        test_energy = mf.kernel(dm0 = dm0)
        mf = mf.undo_gdm()
        assert mf.converged
        test_n_cycle = mf.cycles
        test_s2, _ = mf.spin_square()

        gobj = mf.Gradients()
        gobj.grid_response = True
        test_gradient = gobj.kernel()

        ref_energy = -856.7060020335
        ref_s2 = 0.772751683
        ref_gradient = np.array([
            [ 0.0234882, -0.0236192,  0.0226606, -0.0024212, -0.0019048, -0.0153281,
              0.0016676, -0.0261750,  0.0027655,  0.0061326,  0.0201931, -0.0059912,
             -0.0019052,  0.0032071,  0.0049403, -0.0041785, -0.0035318],
            [ 0.0043018, -0.0036710, -0.0002197, -0.0114842, -0.0104154,  0.0040103,
              0.0142593,  0.0062651,  0.0068086,  0.0099299, -0.0072166, -0.0190018,
              0.0042783,  0.0032299, -0.0021699, -0.0025508,  0.0036465],
            [-0.0000067, -0.0000125, -0.0000385, -0.0000942, -0.0000827,  0.0000480,
              0.0001347, -0.0001561, -0.0000994, -0.0001705,  0.0001532,  0.0003176,
              0.0000387,  0.0000253, -0.0000289,  0.0000371, -0.0000653],
        ]).T
        ref_n_cycle = 35

        assert np.abs(test_energy - ref_energy) < 1e-4
        assert np.abs(test_s2 - ref_s2) < 1e-6
        assert np.max(np.abs(test_gradient - ref_gradient)) < 5e-5
        assert test_n_cycle <= ref_n_cycle + 5

if __name__ == '__main__':
    print("Full Tests for CuEST Wrapper")
    unittest.main()
