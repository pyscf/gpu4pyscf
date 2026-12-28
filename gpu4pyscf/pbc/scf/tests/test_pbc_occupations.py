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
import numpy as np
from gpu4pyscf.pbc.scf._occupations import fermi_occupations


class KnownValues(unittest.TestCase):
    def test_fractional_count_and_entropy(self):
        energies = np.array([[-.5, -.1, .2], [-.4, .05, .6]])
        sigma, eta = .03, -.02
        # Construct an independent solution from a known chemical potential.
        probabilities = 1 / (1 + np.exp((energies - eta) / sigma))
        nelec = 2*probabilities.sum()/len(energies)
        actual_eta, occ, entropy = fermi_occupations(energies, nelec, sigma)
        self.assertAlmostEqual(actual_eta, eta, delta=1e-12)
        np.testing.assert_allclose(occ, 2*probabilities, atol=1e-12, rtol=0)
        expected_entropy = -2*np.sum(probabilities*np.log(probabilities)
                                    + (1-probabilities)*np.log(1-probabilities))/len(energies)
        self.assertAlmostEqual(entropy, expected_entropy, delta=1e-12)

    def test_degeneracy_and_kpoint_normalization(self):
        for nkpts in (1, 2, 20):
            eta, occ, entropy = fermi_occupations(np.zeros((nkpts, 4)), 7.7, .03)
            np.testing.assert_allclose(occ, 7.7/4, atol=1e-12)
            self.assertAlmostEqual(eta, .03*np.log(7.7/.3), delta=1e-12)
            self.assertGreater(entropy, 0.)

    def test_potential_shift(self):
        energy = np.array([[-.5, -.2, .1], [-.4, -.1, .3]])
        eta, occ, entropy = fermi_occupations(energy, 3.7, .03)
        shifted_eta, shifted_occ, shifted_entropy = fermi_occupations(energy+2., 3.7, .03)
        self.assertAlmostEqual(shifted_eta, eta+2., delta=1e-12)
        np.testing.assert_allclose(shifted_occ, occ, atol=1e-12, rtol=0)
        self.assertAlmostEqual(shifted_entropy, entropy, delta=1e-12)

    def test_capacity_endpoints(self):
        energies = np.array([[-1., 0., 1.]])
        for nelec, expected_mu in ((0., -np.inf), (6., np.inf)):
            eta, occ, entropy = fermi_occupations(energies, nelec, .03)
            self.assertEqual(eta, expected_mu)
            np.testing.assert_array_equal(occ, np.full_like(energies, nelec/3))
            self.assertEqual(entropy, 0.)


if __name__ == '__main__':
    print("Full test for occupations.")
    unittest.main()
