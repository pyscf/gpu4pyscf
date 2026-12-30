# Copyright 2021-2026 The PySCF Developers. All Rights Reserved.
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
from gpu4pyscf.pbc.dft import KRKS, KUKS


def setUpModule():
    global cell_na, cell_si, cell_c

    a_na = 4.23
    cell_na = pyscf.M(
        a = np.eye(3) * a_na,
        atom = f'''
            Na 0 0 0
            Na {a_na/2} {a_na/2} {a_na/2}
        ''',
        basis = 'gth-szv',
        pseudo = 'gth-pade',
        precision = 1e-8,
        verbose = 0,
    )

    a_si = 5.43
    cell_si = pyscf.M(
        a = np.array([
            [0.0, a_si / 2, a_si / 2],
            [a_si / 2, 0.0, a_si / 2],
            [a_si / 2, a_si / 2, 0.0],
        ]),
        atom = f'''
            Si 0 0 0
            Si {a_si/4} {a_si/4} {a_si/4}
        ''',
        basis = 'gth-szv',
        pseudo = 'gth-pade',
        precision = 1e-8,
        verbose = 0,
    )

    cell_c = pyscf.M(
        a = '''
            0.000000000, 3.370137329, 3.370137329
            3.370137329, 0.000000000, 3.370137329
            3.370137329, 3.370137329, 0.000000000
        ''',
        atom = [
            ['C', [0.0, 0.0, 0.01]],
            ['C', [1.685068664391,1.685068664391,1.685068664391]],
        ],
        basis = [
            [0, [1.3, 1]],
            [1, [0.8, 1]],
        ],
        pseudo = 'gth-pade',
        unit = 'bohr',
        precision = 1e-8,
        verbose = 0,
    )

class KnownValues(unittest.TestCase):
    def test_smearing_soscf_krks_nvt(self):
        T = 0.1
        def get_mf():
            kpts = cell_na.make_kpts((2,2,2))
            mf = KRKS(cell_na, xc = "PBE", kpts = kpts).multigrid_numint()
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
        mf = mf.newton()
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
        assert test_cycles <= ref_cycles + 5

    def test_smearing_soscf_krks_muvt(self):
        T = 0.05
        mu = 0.04
        def get_mf():
            kpts = cell_na.make_kpts((3,1,1))
            mf = KRKS(cell_na, xc = "lda", kpts = kpts).multigrid_numint()
            mf = mf.smearing(sigma=T, method='gaussian', mu0=mu)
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
        mf = mf.newton()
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
        assert test_cycles <= ref_cycles + 5

    def test_smearing_soscf_kuks_nvt_fixspin(self):
        T = 0.1
        def get_mf():
            kpts = cell_si.make_kpts((1,1,1))
            mf = KUKS(cell_si, xc = "PBE", kpts = kpts).multigrid_numint()
            mf = mf.smearing(sigma=T, method='gaussian', mu0=None, fix_spin=True)
            mf.conv_tol = 1e-10
            return mf

        # mf = get_mf()
        # ref_E = mf.kernel()
        # assert mf.converged
        # ref_S = mf.entropy
        # ref_A = mf.e_free
        # ref_occ = mf.mo_occ
        # ref_cycles = mf.cycles
        ref_E = -7.02117604194858
        ref_S = 2.9777677853474165
        ref_A = -7.318952820483322
        ref_occ = cp.array([[[1.        , 0.7321928 , 0.7321928 , 0.7321928 , 0.21590015, 0.21590015, 0.21590015, 0.15572115]],
                            [[1.        , 0.7321928 , 0.7321928 , 0.7321928 , 0.21590015, 0.21590015, 0.21590015, 0.15572115]]])
        ref_cycles = 30

        mf = get_mf()
        mf = mf.newton()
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
        assert test_cycles <= ref_cycles + 0

    def test_smearing_soscf_kuks_muvt_fixspin(self):
        T = 0.05
        mu = 0.04
        def get_mf():
            kpts = cell_na.make_kpts((1,3,1))
            mf = KUKS(cell_na, xc = "lda", kpts = kpts).multigrid_numint()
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
        mf = mf.newton()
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
        assert test_cycles <= ref_cycles + 5

    def test_smearing_soscf_kuks_muvt_fixspin_muab(self):
        T = 0.05
        mu = (0.04, 0)
        cell_na_copy = cell_na.copy()
        cell_na_copy.spin = 2
        cell_na_copy.build()

        def get_mf():
            kpts = cell_na_copy.make_kpts((1,3,1))
            mf = KUKS(cell_na_copy, xc = "lda", kpts = kpts).multigrid_numint()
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
        mf = mf.newton()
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
        assert test_cycles <= ref_cycles + 5

    def test_smearing_soscf_kuks_nvt_mixspin(self):
        T = 0.05
        cell_na_copy = cell_na.copy()
        cell_na_copy.spin = 2
        cell_na_copy.build()

        def get_mf():
            kpts = cell_na_copy.make_kpts((1,1,3))
            mf = KUKS(cell_na_copy, xc = "lda", kpts = kpts).multigrid_numint()
            mf = mf.smearing(sigma=T, method='fermi', mu0=None, fix_spin=False)
            mf.conv_tol = 1e-10
            return mf

        mf = get_mf()
        ref_E = mf.kernel()
        assert mf.converged
        ref_S = mf.entropy
        ref_A = mf.e_free
        ref_occ = mf.mo_occ
        # ref_cycles = mf.cycles

        mf = get_mf()
        mf = mf.newton()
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
        assert test_cycles <= 15 + 5

    def test_smearing_soscf_kuks_muvt_mixspin(self):
        T = 0.05
        mu = 0.04
        def get_mf():
            kpts = cell_na.make_kpts((2,2,1))
            mf = KUKS(cell_na, xc = "lda", kpts = kpts).multigrid_numint()
            mf = mf.smearing(sigma=T, method='fermi', mu0=mu, fix_spin=False)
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
        mf = mf.newton()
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
        assert test_cycles <= ref_cycles + 5

    def test_smearing_soscf_krks_nvt_lowT(self):
        T = 0.0001
        def get_mf():
            kpts = cell_c.make_kpts((3,1,1))
            mf = KRKS(cell_c, xc = "PBE", kpts = kpts).multigrid_numint()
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
        mf = mf.newton()
        test_E = mf.kernel()
        assert mf.converged

        assert mf._active_rotation_occupation_space.n_active_f == 0

        mf = mf.undo_newton()
        test_S = mf.entropy
        test_A = mf.e_free
        test_occ = mf.mo_occ
        test_cycles = mf.cycles

        assert abs(test_A - ref_A) < 1e-8
        assert abs(test_E - ref_E) < 1e-6
        assert abs(test_S - ref_S) * T < 1e-6
        assert cp.max(cp.abs(test_occ - ref_occ)) < 1e-6
        assert test_cycles <= ref_cycles + 10

    def test_smearing_soscf_krks_muvt_lowT(self):
        T = 0.0001
        mu = 1.5
        def get_mf():
            kpts = cell_c.make_kpts((3,1,1))
            mf = KRKS(cell_c, xc = "PBE", kpts = kpts).multigrid_numint()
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
        mf = mf.newton()
        test_E = mf.kernel()
        assert mf.converged

        assert mf._active_rotation_occupation_space.n_active_f == 0

        mf = mf.undo_newton()
        test_S = mf.entropy
        test_A = mf.e_free
        test_occ = mf.mo_occ
        test_cycles = mf.cycles

        assert abs(test_A - ref_A) < 1e-8
        assert abs(test_E - ref_E) < 1e-6
        assert abs(test_S - ref_S) * T < 1e-6
        assert cp.max(cp.abs(test_occ - ref_occ)) < 1e-6
        assert test_cycles <= ref_cycles + 5

    def test_smearing_soscf_kuks_nvt_fixspin_lowT(self):
        T = 0.0001
        def get_mf():
            kpts = cell_c.make_kpts((1,1,1))
            mf = KUKS(cell_c, xc = "r2scan", kpts = kpts).multigrid_numint()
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
        mf = mf.newton()
        test_E = mf.kernel()
        assert mf.converged

        assert mf._active_rotation_occupation_space.n_active_f == 0

        mf = mf.undo_newton()
        test_S = mf.entropy
        test_A = mf.e_free
        test_occ = mf.mo_occ
        test_cycles = mf.cycles

        assert abs(test_A - ref_A) < 1e-8
        assert abs(test_E - ref_E) < 1e-6
        assert abs(test_S - ref_S) * T < 1e-6
        assert cp.max(cp.abs(test_occ - ref_occ)) < 1e-6
        assert test_cycles <= ref_cycles + 5

    def test_smearing_soscf_kuks_muvt_fixspin_lowT(self):
        T = 0.0001
        mu = 1.0
        def get_mf():
            kpts = cell_c.make_kpts((1,1,3))
            mf = KUKS(cell_c, xc = "PBE", kpts = kpts).multigrid_numint()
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
        mf = mf.newton()
        test_E = mf.kernel()
        assert mf.converged

        assert mf._active_rotation_occupation_space.n_active_f == 0

        mf = mf.undo_newton()
        test_S = mf.entropy
        test_A = mf.e_free
        test_occ = mf.mo_occ
        test_cycles = mf.cycles

        assert abs(test_A - ref_A) < 1e-8
        assert abs(test_E - ref_E) < 1e-6
        assert abs(test_S - ref_S) * T < 1e-6
        assert cp.max(cp.abs(test_occ - ref_occ)) < 1e-6
        assert test_cycles <= ref_cycles + 5

    def test_smearing_soscf_kuks_muvt_fixspin_muab_lowT(self):
        T = 0.0001
        mu = (1.0, 2.0)
        def get_mf():
            kpts = cell_c.make_kpts((1,1,3))
            mf = KUKS(cell_c, xc = "PBE", kpts = kpts).multigrid_numint()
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
        mf = mf.newton()
        test_E = mf.kernel()
        assert mf.converged

        assert mf._active_rotation_occupation_space.n_active_f == 0

        mf = mf.undo_newton()
        test_S = mf.entropy
        test_A = mf.e_free
        test_occ = mf.mo_occ
        test_cycles = mf.cycles

        assert abs(test_A - ref_A) < 1e-8
        assert abs(test_E - ref_E) < 1e-6
        assert abs(test_S - ref_S) * T < 1e-6
        assert cp.max(cp.abs(test_occ - ref_occ)) < 1e-6
        assert test_cycles <= ref_cycles + 5

    def test_smearing_soscf_kuks_nvt_mixspin_lowT(self):
        T = 0.0001
        def get_mf():
            kpts = cell_c.make_kpts((1,1,1))
            mf = KUKS(cell_c, xc = "r2scan", kpts = kpts).multigrid_numint()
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
        mf = mf.newton()
        test_E = mf.kernel()
        assert mf.converged

        assert mf._active_rotation_occupation_space.n_active_f == 0

        mf = mf.undo_newton()
        test_S = mf.entropy
        test_A = mf.e_free
        test_occ = mf.mo_occ
        test_cycles = mf.cycles

        assert abs(test_A - ref_A) < 1e-8
        assert abs(test_E - ref_E) < 1e-6
        assert abs(test_S - ref_S) * T < 1e-6
        assert cp.max(cp.abs(test_occ - ref_occ)) < 1e-6
        assert test_cycles <= ref_cycles + 5

    def test_smearing_soscf_kuks_muvt_mixspin_lowT(self):
        T = 0.0001
        mu = 1.0
        cell_c_copy = cell_c.copy()
        cell_c_copy.spin = 2
        cell_c_copy.build()

        def get_mf():
            kpts = cell_c_copy.make_kpts((1,1,1))
            mf = KUKS(cell_c_copy, xc = "LDA", kpts = kpts).multigrid_numint()
            mf = mf.smearing(sigma=T, method='fermi', mu0=mu, fix_spin=False)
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
        mf = mf.newton()
        test_E = mf.kernel()
        assert mf.converged

        assert mf._active_rotation_occupation_space.n_active_f == 0

        mf = mf.undo_newton()
        test_S = mf.entropy
        test_A = mf.e_free
        test_occ = mf.mo_occ
        test_cycles = mf.cycles

        assert abs(test_A - ref_A) < 1e-8
        assert abs(test_E - ref_E) < 1e-6
        assert abs(test_S - ref_S) * T < 1e-6
        assert cp.max(cp.abs(test_occ - ref_occ)) < 1e-6
        assert test_cycles <= ref_cycles + 5

if __name__ == '__main__':
    print("Full Tests for SOSCF with smearing and k point sampling")
    unittest.main()
