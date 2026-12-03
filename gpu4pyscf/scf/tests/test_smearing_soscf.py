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

import pyscf, gpu4pyscf
from gpu4pyscf.dft.rks import RKS
from gpu4pyscf.dft.uks import UKS
from gpu4pyscf.scf.hf import RHF
from gpu4pyscf.scf.uhf import UHF
from gpu4pyscf.scf.smearing_soscf import newton

def setUpModule():
    global mol, mol_u

    mol = pyscf.M(
        atom = """
            C   0.00000000   0.79385662   0.00000000
            C  -0.68750000  -0.39692831   0.00000000
            C   0.68750000  -0.39692831   0.00000000
            H   0.00000000   1.87185662   0.00000000
            H  -1.62134590  -0.93592831   0.00000000
            H   1.62134590  -0.93592831   0.00000000
        """,
        basis = "def2-tzvp",
        charge = 1,
        verbose = 0,
    )

    mol_u = pyscf.M(
        atom = """
            C   0.00000000   0.79385662   0.00000000
            C  -0.68750000  -0.39692831   0.00000000
            C   0.68750000  -0.39692831   0.00000000
            H   0.00000000   1.87185662   0.00000000
            H  -1.62134590  -0.93592831   0.00000000
            H   1.62134590  -0.93592831   0.00000000
        """,
        basis = "def2-tzvp",
        charge = 0,
        spin = 1,
        verbose = 0,
    )

class KnownValues(unittest.TestCase):
    def test_smearing_soscf_rhf_fermi_nvt(self):
        T = 0.1
        def get_mf():
            mf = RHF(mol).density_fit(auxbasis = "def2-universal-jkfit")
            mf = mf.smearing(sigma=T, method='fermi', mu0=None)
            mf.conv_tol = 1e-10
            return mf

        mf = get_mf()
        ref_E = mf.kernel()
        assert mf.converged
        ref_S = mf.entropy
        ref_A = mf.e_free
        ref_occ = mf.mo_occ
        ref_cycles = mf.cycles

        mf = get_mf()
        mf = newton(mf)
        test_E = mf.kernel()
        assert mf.converged
        mf = mf.undo_newton()
        test_S = mf.entropy
        test_A = mf.e_free
        test_occ = mf.mo_occ
        test_cycles = mf.cycles

        assert abs(test_A - ref_A) < 1e-8
        assert abs(test_E - ref_E) < 1e-6
        assert abs(test_S - ref_S) * T < 1e-6
        assert cp.max(cp.abs(test_occ - ref_occ)) < 1e-6
        assert ref_cycles <= test_cycles + 5

    def test_smearing_soscf_rhf_gaussian_nvt(self):
        T = 0.1
        def get_mf():
            mf = RKS(mol, xc = "PBE").density_fit(auxbasis = "def2-universal-jkfit")
            mf.grids.atom_grid = (50,194)
            mf = mf.smearing(sigma=T, method='gaussian', mu0=None)
            mf.conv_tol = 1e-10
            return mf

        mf = get_mf()
        ref_E = mf.kernel()
        assert mf.converged
        ref_S = mf.entropy
        ref_A = mf.e_free
        ref_occ = mf.mo_occ
        ref_cycles = mf.cycles

        mf = get_mf()
        mf = newton(mf)
        test_E = mf.kernel()
        assert mf.converged
        mf = mf.undo_newton()
        test_S = mf.entropy
        test_A = mf.e_free
        test_occ = mf.mo_occ
        test_cycles = mf.cycles

        assert abs(test_A - ref_A) < 1e-8
        assert abs(test_E - ref_E) < 1e-6
        assert abs(test_S - ref_S) * T < 1e-6
        assert cp.max(cp.abs(test_occ - ref_occ)) < 1e-6
        assert ref_cycles <= test_cycles + 5

    def test_smearing_soscf_rhf_fermi_muvt(self):
        T = 0.05
        mu = -0.3
        def get_mf():
            mf = RKS(mol, xc = "wB97X").density_fit(auxbasis = "def2-universal-jkfit")
            mf.grids.atom_grid = (50,194)
            mf = mf.smearing(sigma=T, method='fermi', mu0=mu)
            mf.conv_tol = 1e-10
            return mf

        mf = get_mf()
        ref_E = mf.kernel()
        assert mf.converged
        ref_S = mf.entropy
        ref_A = mf.e_free
        ref_occ = mf.mo_occ
        ref_cycles = mf.cycles

        mf = get_mf()
        mf = newton(mf)
        test_E = mf.kernel()
        assert mf.converged
        mf = mf.undo_newton()
        test_S = mf.entropy
        test_A = mf.e_free
        test_occ = mf.mo_occ
        test_cycles = mf.cycles

        assert abs(test_A - ref_A) < 1e-8
        assert abs(test_E - ref_E) < 1e-6
        assert abs(test_S - ref_S) * T < 1e-6
        assert cp.max(cp.abs(test_occ - ref_occ)) < 1e-6
        assert ref_cycles <= test_cycles + 5

    def test_smearing_soscf_uhf_fermi_nvt_fixspin(self):
        T = 0.1
        def get_mf():
            mf = UHF(mol_u).density_fit(auxbasis = "def2-universal-jkfit")
            mf = mf.smearing(sigma=T, method='fermi', mu0=None, fix_spin=True)
            mf.conv_tol = 1e-10
            return mf

        mf = get_mf()
        ref_E = mf.kernel()
        assert mf.converged
        ref_S = mf.entropy
        ref_A = mf.e_free
        ref_occ = mf.mo_occ
        ref_cycles = mf.cycles

        mf = get_mf()
        mf = newton(mf)
        test_E = mf.kernel()
        assert mf.converged
        mf = mf.undo_newton()
        test_S = mf.entropy
        test_A = mf.e_free
        test_occ = mf.mo_occ
        test_cycles = mf.cycles

        assert ref_occ.ndim == 2 and test_occ.ndim == 2

        assert abs(test_A - ref_A) < 1e-8
        assert abs(test_E - ref_E) < 1e-6
        assert abs(test_S - ref_S) * T < 1e-6
        assert cp.max(cp.abs(test_occ - ref_occ)) < 1e-6
        assert ref_cycles <= test_cycles + 5

    def test_smearing_soscf_uhf_gaussian_nvt_fixspin(self):
        T = 0.1
        def get_mf():
            mf = UKS(mol_u, xc = "wB97MV").density_fit(auxbasis = "def2-universal-jkfit")
            mf.grids.atom_grid = (99,590)
            mf.nlcgrids.atom_grid = (50,194)
            mf = mf.smearing(sigma=T, method='gaussian', mu0=None, fix_spin=True)
            mf.conv_tol = 1e-10
            return mf

        mf = get_mf()
        ref_E = mf.kernel()
        assert mf.converged
        ref_S = mf.entropy
        ref_A = mf.e_free
        ref_occ = mf.mo_occ
        ref_cycles = mf.cycles

        mf = get_mf()
        mf = newton(mf)
        test_E = mf.kernel()
        assert mf.converged
        mf = mf.undo_newton()
        test_S = mf.entropy
        test_A = mf.e_free
        test_occ = mf.mo_occ
        test_cycles = mf.cycles

        assert ref_occ.ndim == 2 and test_occ.ndim == 2

        assert abs(test_A - ref_A) < 1e-8
        assert abs(test_E - ref_E) < 1e-6
        assert abs(test_S - ref_S) * T < 1e-6
        assert cp.max(cp.abs(test_occ - ref_occ)) < 1e-6
        assert ref_cycles <= test_cycles + 5

    def test_smearing_soscf_uhf_fermi_muvt_fixspin(self):
        T = 0.05
        mu = -0.1
        def get_mf():
            mf = UKS(mol_u, xc = "PBE0").density_fit(auxbasis = "def2-universal-jkfit")
            mf.grids.atom_grid = (50,194)
            mf = mf.PCM()
            mf.with_solvent.eps = 30.0
            mf.with_solvent.equilibrium_solvation = True # To turn on PCM in orbital Hessian
            mf = mf.smearing(sigma=T, method='fermi', mu0=mu, fix_spin=True)
            mf.conv_tol = 1e-10
            return mf

        mf = get_mf()
        ref_E = mf.kernel()
        assert mf.converged
        ref_S = mf.entropy
        ref_A = mf.e_free
        ref_occ = mf.mo_occ
        ref_cycles = mf.cycles

        mf = get_mf()
        mf = newton(mf)
        test_E = mf.kernel()
        assert mf.converged
        mf = mf.undo_newton()
        test_S = mf.entropy
        test_A = mf.e_free
        test_occ = mf.mo_occ
        test_cycles = mf.cycles

        assert ref_occ.ndim == 2 and test_occ.ndim == 2

        assert abs(test_A - ref_A) < 1e-8
        assert abs(test_E - ref_E) < 1e-6
        assert abs(test_S - ref_S) * T < 1e-6
        assert cp.max(cp.abs(test_occ - ref_occ)) < 1e-6
        assert ref_cycles <= test_cycles + 5

    def test_smearing_soscf_uhf_gaussian_muvt_fixspin_muab(self):
        T = 0.05
        mu = (-0.1, -0.2)
        def get_mf():
            mf = UKS(mol_u, xc = "HSE06").density_fit(auxbasis = "def2-universal-jkfit")
            mf.grids.atom_grid = (99,590)
            mf = mf.smearing(sigma=T, method='gaussian', mu0=mu, fix_spin=True)
            mf.conv_tol = 1e-10
            return mf

        mf = get_mf()
        ref_E = mf.kernel()
        assert mf.converged
        ref_S = mf.entropy
        ref_A = mf.e_free
        ref_occ = mf.mo_occ
        ref_cycles = mf.cycles

        mf = get_mf()
        mf = newton(mf)
        test_E = mf.kernel()
        assert mf.converged
        mf = mf.undo_newton()
        test_S = mf.entropy
        test_A = mf.e_free
        test_occ = mf.mo_occ
        test_cycles = mf.cycles

        assert ref_occ.ndim == 2 and test_occ.ndim == 2

        assert abs(test_A - ref_A) < 1e-8
        assert abs(test_E - ref_E) < 1e-6
        assert abs(test_S - ref_S) * T < 1e-6
        assert cp.max(cp.abs(test_occ - ref_occ)) < 1e-6
        # assert ref_cycles <= test_cycles + 5

    def test_smearing_soscf_uhf_fermi_nvt_mixspin(self):
        T = 0.1
        def get_mf():
            mf = UKS(mol_u, xc = "PBE").density_fit(auxbasis = "def2-universal-jkfit")
            mf.grids.atom_grid = (50,194)
            mf = mf.PCM()
            mf.with_solvent.eps = 30.0
            mf.with_solvent.equilibrium_solvation = True # To turn on PCM in orbital Hessian
            mf = mf.smearing(sigma=T, method='fermi', mu0=None, fix_spin=False)
            mf.conv_tol = 1e-10
            return mf

        mf = get_mf()
        ref_E = mf.kernel()
        assert mf.converged
        ref_S = mf.entropy
        ref_A = mf.e_free
        ref_occ = mf.mo_occ
        ref_cycles = mf.cycles

        mf = get_mf()
        mf = newton(mf)
        test_E = mf.kernel()
        assert mf.converged
        mf = mf.undo_newton()
        test_S = mf.entropy
        test_A = mf.e_free
        test_occ = mf.mo_occ
        test_cycles = mf.cycles

        assert ref_occ.ndim == 2 and test_occ.ndim == 2

        assert abs(test_A - ref_A) < 1e-8
        assert abs(test_E - ref_E) < 1e-6
        assert abs(test_S - ref_S) * T < 1e-6
        assert cp.max(cp.abs(test_occ - ref_occ)) < 1e-6
        # assert ref_cycles <= test_cycles + 5

    def test_smearing_soscf_uhf_gaussian_nvt_mixspin(self):
        T = 0.1
        def get_mf():
            mf = UKS(mol_u, xc = "PBE0").density_fit(auxbasis = "def2-universal-jkfit")
            mf.grids.atom_grid = (50,194)
            mf = mf.smearing(sigma=T, method='gaussian', mu0=None, fix_spin=False)
            mf.conv_tol = 1e-10
            return mf

        mf = get_mf()
        ref_E = mf.kernel()
        assert mf.converged
        ref_S = mf.entropy
        ref_A = mf.e_free
        ref_occ = mf.mo_occ
        ref_cycles = mf.cycles

        mf = get_mf()
        mf = newton(mf)
        test_E = mf.kernel()
        assert mf.converged
        mf = mf.undo_newton()
        test_S = mf.entropy
        test_A = mf.e_free
        test_occ = mf.mo_occ
        test_cycles = mf.cycles

        assert ref_occ.ndim == 2 and test_occ.ndim == 2

        assert abs(test_A - ref_A) < 1e-8
        assert abs(test_E - ref_E) < 1e-6
        assert abs(test_S - ref_S) * T < 1e-6
        assert cp.max(cp.abs(test_occ - ref_occ)) < 1e-6
        assert ref_cycles <= test_cycles + 5

    def test_smearing_soscf_uhf_gaussian_muvt_mixspin(self):
        T = 0.05
        mu = -0.3
        def get_mf():
            mf = UHF(mol_u).density_fit(auxbasis = "def2-universal-jkfit")
            mf = mf.smearing(sigma=T, method='gaussian', mu0=mu, fix_spin=False)
            mf.conv_tol = 1e-10
            return mf

        mf = get_mf()
        ref_E = mf.kernel()
        assert mf.converged
        ref_S = mf.entropy
        ref_A = mf.e_free
        ref_occ = mf.mo_occ
        ref_cycles = mf.cycles

        mf = get_mf()
        mf = newton(mf)
        test_E = mf.kernel()
        assert mf.converged
        mf = mf.undo_newton()
        test_S = mf.entropy
        test_A = mf.e_free
        test_occ = mf.mo_occ
        test_cycles = mf.cycles

        assert ref_occ.ndim == 2 and test_occ.ndim == 2

        assert abs(test_A - ref_A) < 1e-8
        assert abs(test_E - ref_E) < 1e-6
        assert abs(test_S - ref_S) * T < 1e-6
        assert cp.max(cp.abs(test_occ - ref_occ)) < 1e-6
        assert ref_cycles <= test_cycles + 5

    def test_smearing_soscf_rhf_fermi_nvt_lowT(self):
        T = 0.0001
        def get_mf():
            mf = RHF(mol).density_fit(auxbasis = "def2-universal-jkfit")
            mf = mf.smearing(sigma=T, method='fermi', mu0=None)
            mf.conv_tol = 1e-10
            return mf

        mf = get_mf()
        ref_E = mf.kernel()
        assert mf.converged
        ref_S = mf.entropy
        ref_A = mf.e_free
        ref_occ = mf.mo_occ
        ref_cycles = mf.cycles

        mf = get_mf()
        mf = newton(mf)
        test_E = mf.kernel()
        assert mf.converged

        assert mf._active_rotation_occupation_space.n_active_f == 0

        mf = mf.undo_newton()
        test_S = mf.entropy
        test_A = mf.e_free
        test_occ = mf.mo_occ
        test_cycles = mf.cycles

        assert abs(test_A - ref_A) < 1e-10
        assert abs(test_E - ref_E) < 1e-8
        assert abs(test_S - ref_S) * T < 1e-8
        assert cp.max(cp.abs(test_occ - ref_occ)) < 1e-8
        assert ref_cycles <= test_cycles + 2

    def test_smearing_soscf_rhf_fermi_muvt_lowT(self):
        T = 0.0001
        mu = -0.3
        def get_mf():
            mf = RKS(mol, xc = "wB97MV").density_fit(auxbasis = "def2-universal-jkfit")
            mf.grids.atom_grid = (99,590)
            mf.nlcgrids.atom_grid = (50,194)
            mf = mf.smearing(sigma=T, method='fermi', mu0=mu)
            mf.conv_tol = 1e-10
            return mf

        mf = get_mf()
        ref_E = mf.kernel()
        assert mf.converged
        ref_S = mf.entropy
        ref_A = mf.e_free
        ref_occ = mf.mo_occ
        ref_cycles = mf.cycles

        mf = get_mf()
        mf = newton(mf)
        test_E = mf.kernel()
        assert mf.converged

        assert mf._active_rotation_occupation_space.n_active_f == 0

        mf = mf.undo_newton()
        test_S = mf.entropy
        test_A = mf.e_free
        test_occ = mf.mo_occ
        test_cycles = mf.cycles

        assert abs(test_A - ref_A) < 1e-10
        assert abs(test_E - ref_E) < 1e-8
        assert abs(test_S - ref_S) * T < 1e-8
        assert cp.max(cp.abs(test_occ - ref_occ)) < 1e-8
        assert ref_cycles <= test_cycles + 5

    def test_smearing_soscf_uhf_gaussian_nvt_fixspin_lowT(self):
        T = 0.0001
        def get_mf():
            mf = UHF(mol).density_fit(auxbasis = "def2-universal-jkfit")
            mf = mf.PCM()
            mf.eps = 80.0
            mf = mf.smearing(sigma=T, method='gaussian', mu0=None, fix_spin=True)
            mf.conv_tol = 1e-10
            return mf

        mf = get_mf()
        ref_E = mf.kernel()
        assert mf.converged
        ref_S = mf.entropy
        ref_A = mf.e_free
        ref_occ = mf.mo_occ
        ref_cycles = mf.cycles

        mf = get_mf()
        mf = newton(mf)
        test_E = mf.kernel()
        assert mf.converged

        assert mf._active_rotation_occupation_space.n_active_f == 0

        mf = mf.undo_newton()
        test_S = mf.entropy
        test_A = mf.e_free
        test_occ = mf.mo_occ
        test_cycles = mf.cycles

        assert abs(test_A - ref_A) < 1e-10
        assert abs(test_E - ref_E) < 1e-8
        assert abs(test_S - ref_S) * T < 1e-8
        assert cp.max(cp.abs(test_occ - ref_occ)) < 1e-8
        assert ref_cycles <= test_cycles + 2

    def test_smearing_soscf_uhf_gaussian_muvt_fixspin_lowT(self):
        T = 0.0001
        mu = -0.4
        def get_mf():
            mf = UHF(mol).density_fit(auxbasis = "def2-universal-jkfit")
            mf = mf.smearing(sigma=T, method='gaussian', mu0=mu, fix_spin=True)
            mf.conv_tol = 1e-10
            return mf

        mf = get_mf()
        ref_E = mf.kernel()
        assert mf.converged
        ref_S = mf.entropy
        ref_A = mf.e_free
        ref_occ = mf.mo_occ
        ref_cycles = mf.cycles

        mf = get_mf()
        mf = newton(mf)
        test_E = mf.kernel()
        assert mf.converged

        assert mf._active_rotation_occupation_space.n_active_f == 0

        mf = mf.undo_newton()
        test_S = mf.entropy
        test_A = mf.e_free
        test_occ = mf.mo_occ
        test_cycles = mf.cycles

        assert abs(test_A - ref_A) < 1e-10
        assert abs(test_E - ref_E) < 1e-8
        assert abs(test_S - ref_S) * T < 1e-8
        assert cp.max(cp.abs(test_occ - ref_occ)) < 1e-8
        assert ref_cycles <= test_cycles + 2

    def test_smearing_soscf_uhf_gaussian_muvt_fixspin_muab_lowT(self):
        T = 0.0001
        mu = (-0.3, -0.2)
        def get_mf():
            mf = UHF(mol_u).density_fit(auxbasis = "def2-universal-jkfit")
            mf = mf.smearing(sigma=T, method='gaussian', mu0=mu, fix_spin=True)
            mf.conv_tol = 1e-10
            return mf

        mf = get_mf()
        ref_E = mf.kernel()
        assert mf.converged
        ref_S = mf.entropy
        ref_A = mf.e_free
        ref_occ = mf.mo_occ
        ref_cycles = mf.cycles

        mf = get_mf()
        mf = newton(mf)
        test_E = mf.kernel()
        assert mf.converged

        assert mf._active_rotation_occupation_space.n_active_f == 0

        mf = mf.undo_newton()
        test_S = mf.entropy
        test_A = mf.e_free
        test_occ = mf.mo_occ
        test_cycles = mf.cycles

        assert abs(test_A - ref_A) < 1e-10
        assert abs(test_E - ref_E) < 1e-8
        assert abs(test_S - ref_S) * T < 1e-8
        assert cp.max(cp.abs(test_occ - ref_occ)) < 1e-8
        assert ref_cycles <= test_cycles + 5

    def test_smearing_soscf_uhf_gaussian_nvt_mixspin_lowT(self):
        T = 0.0001
        def get_mf():
            mf = UHF(mol).density_fit(auxbasis = "def2-universal-jkfit")
            mf = mf.smearing(sigma=T, method='gaussian', mu0=None, fix_spin=False)
            mf.conv_tol = 1e-10
            return mf

        mf = get_mf()
        ref_E = mf.kernel()
        assert mf.converged
        ref_S = mf.entropy
        ref_A = mf.e_free
        ref_occ = mf.mo_occ
        ref_cycles = mf.cycles

        mf = get_mf()
        mf = newton(mf)
        test_E = mf.kernel()
        assert mf.converged

        assert mf._active_rotation_occupation_space.n_active_f == 0

        mf = mf.undo_newton()
        test_S = mf.entropy
        test_A = mf.e_free
        test_occ = mf.mo_occ
        test_cycles = mf.cycles

        assert abs(test_A - ref_A) < 1e-10
        assert abs(test_E - ref_E) < 1e-8
        assert abs(test_S - ref_S) * T < 1e-8
        assert cp.max(cp.abs(test_occ - ref_occ)) < 1e-8
        assert ref_cycles <= test_cycles + 2

    def test_smearing_soscf_uhf_gaussian_muvt_mixspin_lowT(self):
        T = 0.0001
        mu = -0.4
        def get_mf():
            mf = UHF(mol).density_fit(auxbasis = "def2-universal-jkfit")
            mf = mf.smearing(sigma=T, method='gaussian', mu0=mu, fix_spin=False)
            mf.conv_tol = 1e-10
            return mf

        mf = get_mf()
        ref_E = mf.kernel()
        assert mf.converged
        ref_S = mf.entropy
        ref_A = mf.e_free
        ref_occ = mf.mo_occ
        ref_cycles = mf.cycles

        mf = get_mf()
        mf = newton(mf)
        test_E = mf.kernel()
        assert mf.converged

        assert mf._active_rotation_occupation_space.n_active_f == 0

        mf = mf.undo_newton()
        test_S = mf.entropy
        test_A = mf.e_free
        test_occ = mf.mo_occ
        test_cycles = mf.cycles

        assert abs(test_A - ref_A) < 1e-10
        assert abs(test_E - ref_E) < 1e-8
        assert abs(test_S - ref_S) * T < 1e-8
        assert cp.max(cp.abs(test_occ - ref_occ)) < 1e-8
        assert ref_cycles <= test_cycles + 2

if __name__ == "__main__":
    print("Full Tests for SOSCF with smearing")
    unittest.main()
