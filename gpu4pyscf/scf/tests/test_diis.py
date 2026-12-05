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

import unittest
import numpy as np
import cupy as cp
import pyscf
from pyscf import dft as cpu_dft
from pyscf import scf as cpu_scf
from gpu4pyscf import dft as gpu_dft
from gpu4pyscf import scf as gpu_scf
from gpu4pyscf.scf import diis as gpu_diis
from gpu4pyscf.scf import hf_lowmem


def _run_with_cycle_energies(mf, dm0):
    energies = []

    def _cb(envs):
        energies.append(float(envs['e_tot']))

    mf.callback = _cb
    mf.kernel(dm0=dm0)
    assert mf.converged
    return float(mf.e_tot), np.asarray(energies)


class KnownValues(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        mol = pyscf.M(
            atom='O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587',
            basis='def2-svp',
            verbose=0,
        )
        cls.mol_rhf = mol
        cls.dm_rhf = cpu_scf.RHF(mol).get_init_guess()

        mol_uhf = pyscf.M(
            atom='O 0 0 0; O 0 0 1.21',
            basis='def2-svp',
            spin=2,
            verbose=0,
        )
        cls.mol_uhf = mol_uhf
        cls.dm_uhf = cpu_scf.UHF(mol_uhf).get_init_guess()

    def test_diis_damp_molecular_scf(self):
        cases = [
            ('RHF', self.mol_rhf, self.dm_rhf, cpu_scf.RHF, gpu_scf.RHF, {}),
            ('UHF', self.mol_uhf, self.dm_uhf, cpu_scf.UHF, gpu_scf.UHF, {}),
            (
                'UHF+level_shift',
                self.mol_uhf,
                self.dm_uhf,
                cpu_scf.UHF,
                gpu_scf.UHF,
                {'level_shift': 0.2},
            ),
            ('ROHF', self.mol_uhf, self.dm_uhf, cpu_scf.ROHF, gpu_scf.ROHF, {}),
            ('RKS', self.mol_rhf, self.dm_rhf, cpu_dft.RKS, gpu_dft.RKS, {'xc': 'b3lyp'}),
            ('UKS', self.mol_uhf, self.dm_uhf, cpu_dft.UKS, gpu_dft.UKS, {'xc': 'b3lyp'}),
        ]

        for name, mol, dm0, cpu_cls, gpu_cls, attrs in cases:
            with self.subTest(method=name):
                mf_cpu = cpu_cls(mol)
                mf_gpu_damped = gpu_cls(mol)
                mf_gpu_undamped = gpu_cls(mol)

                for mf in (mf_cpu, mf_gpu_damped, mf_gpu_undamped):
                    mf.conv_tol = 1e-10
                    for k, v in attrs.items():
                        setattr(mf, k, v)

                mf_cpu.diis_damp = 0.5
                mf_gpu_damped.diis_damp = 0.5
                mf_gpu_undamped.diis_damp = 0.0

                e_cpu, cyc_cpu = _run_with_cycle_energies(mf_cpu, dm0)
                e_gpu, cyc_gpu = _run_with_cycle_energies(mf_gpu_damped, dm0)
                _, cyc_undamped = _run_with_cycle_energies(mf_gpu_undamped, dm0)

                self.assertAlmostEqual(e_gpu, e_cpu, delta=1e-9)
                self.assertEqual(len(cyc_gpu), len(cyc_cpu))
                np.testing.assert_allclose(cyc_gpu, cyc_cpu, atol=1e-8, rtol=0)

                # Verify diis_damp actually altered the DIIS trajectory on cycle 2+
                n_cmp = min(len(cyc_gpu), len(cyc_undamped))
                self.assertGreater(np.max(np.abs(cyc_gpu[:n_cmp] - cyc_undamped[:n_cmp])), 1e-4)

    def test_custom_cdiis_damp_and_outcore(self):
        mf_ref = gpu_scf.RHF(self.mol_rhf)
        mf_ref.conv_tol = 1e-10
        mf_ref.diis_damp = 0.5
        e_ref, cyc_ref = _run_with_cycle_energies(mf_ref, self.dm_rhf)

        mf_custom = gpu_scf.RHF(self.mol_rhf)
        mf_custom.conv_tol = 1e-10
        mf_custom.diis = gpu_diis.CDIIS()
        mf_custom.diis.damp = 0.5
        mf_custom.diis.incore = False
        e_custom, cyc_custom = _run_with_cycle_energies(mf_custom, self.dm_rhf)

        self.assertAlmostEqual(e_custom, e_ref, delta=1e-11)
        self.assertEqual(len(cyc_custom), len(cyc_ref))
        np.testing.assert_allclose(cyc_custom, cyc_ref, atol=1e-11, rtol=0)
        self.assertTrue(all(isinstance(v, np.ndarray) for v in mf_custom.diis._buffer.values()))

    def test_lowmem_rhf_diis_damp(self):
        mf_cpu = cpu_scf.RHF(self.mol_rhf)
        mf_cpu.conv_tol = 1e-10
        mf_cpu.diis_damp = 0.5
        e_cpu, cyc_cpu = _run_with_cycle_energies(mf_cpu, self.dm_rhf)

        def _run_lowmem(damp):
            mf = hf_lowmem.RHF(self.mol_rhf)
            mf.conv_tol = 1e-10
            mf.diis_damp = damp
            cyc_energies = []
            orig_energy_tot = mf.energy_tot

            def _wrapped_energy_tot(*args, **kwargs):
                e = orig_energy_tot(*args, **kwargs)
                cyc_energies.append(float(e))
                return e

            mf.energy_tot = _wrapped_energy_tot
            mf.kernel(dm0=cp.asarray(self.dm_rhf))
            self.assertTrue(mf.converged)
            # First call corresponds to initial guess energy before SCF cycle 1
            return float(mf.e_tot), np.asarray(cyc_energies[1:])

        e_gpu, cyc_gpu = _run_lowmem(0.5)
        _, cyc_undamped = _run_lowmem(0.0)

        self.assertAlmostEqual(e_gpu, e_cpu, delta=1e-9)
        self.assertEqual(len(cyc_gpu), len(cyc_cpu))
        np.testing.assert_allclose(cyc_gpu, cyc_cpu, atol=1e-8, rtol=0)

        n_cmp = min(len(cyc_gpu), len(cyc_undamped))
        self.assertGreater(np.max(np.abs(cyc_gpu[:n_cmp] - cyc_undamped[:n_cmp])), 1e-4)


if __name__ == '__main__':
    print('Full Tests for SCF CDIIS damping')
    unittest.main()
