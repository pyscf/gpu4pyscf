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

import importlib.util
import os
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock
import numpy as np
import cupy as cp
from pyscf.data import nist
from pyscf.pbc import dft, gto, scf
from pyscf.pbc.df import ft_ao as ft_ao_cpu
from gpu4pyscf.pbc.properties import berry
from gpu4pyscf.pbc.properties.berry import polarization as polarization_lib
from gpu4pyscf.pbc.properties.berry.overlap import _commensurate_bvkmesh
from gpu4pyscf.pbc.lib.kpts import KPointSampling
from gpu4pyscf.pbc.lib.kpts_helper import _normalize_kpts


HAS_LIBWANNIER90 = importlib.util.find_spec('libwannier90') is not None


def _random_unitary(rng, n):
    matrix = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    q, r = np.linalg.qr(matrix)
    return q * np.exp(-1j * np.angle(np.diag(r)))[None, :]


class KnownValues(unittest.TestCase):
    @staticmethod
    def _mock_mf(kmesh=(1, 4, 1)):
        cell = gto.Cell(
            atom='He 0 0 0', a=np.diag([5., 6., 7.]), unit='Bohr',
            basis={'He': [[0, (1.2, 1.)], [0, (.5, 1.)]]}, verbose=0)
        cell.build()
        kpts = cell.make_kpts(kmesh)
        mo_coeff = cp.broadcast_to(
            cp.eye(cell.nao), (len(kpts), cell.nao, cell.nao)).copy()
        mo_occ = cp.zeros((len(kpts), cell.nao))
        mo_occ[:, 0] = 2.
        mf = scf.KRHF(cell, kpts=kpts)
        mf.mo_coeff = mo_coeff
        mf.mo_occ = mo_occ
        mf.converged = True
        return mf

    def test_kpoint_mesh_boundary_images(self):
        cell = gto.Cell(
            atom='He 0 0 0',
            a=np.asarray([[4.0, .2, .1], [.1, 4.3, .2], [.2, .1, 4.5]]),
            basis={'He': [[0, (1.2, 1.)]]},
            verbose=0,
        )
        cell.build()
        kmesh = np.asarray([3, 2, 2])
        kpts = cell.make_kpts(
            kmesh, wrap_around=True, scaled_center=[.17, -.11, .07])
        topology = berry.KPointMesh.from_ksampling(cell, _normalize_kpts(cell, kpts)[0], kmesh)

        for direction in range(3):
            neighbors, shifts = topology.neighbors(direction)
            neighbor_images = cell.get_abs_kpts(
                topology.kpts_scaled[neighbors] + shifts)
            expected = kpts + topology.reciprocal_step(direction)
            np.testing.assert_allclose(neighbor_images, expected, atol=1e-12)

            strings = topology.strings(direction)
            self.assertEqual(
                strings.shape,
                (np.prod(np.delete(kmesh, direction)), kmesh[direction]))
            np.testing.assert_array_equal(
                neighbors[strings], np.roll(strings, -1, axis=1))

    def test_kpoint_mesh_reordered_and_gamma(self):
        cell = gto.M(atom='He 0 0 0', basis='sto-3g', a=np.eye(3)*4, verbose=0)
        topology = berry.KPointMesh.from_ksampling(cell, KPointSampling.from_mesh(
            cell, [2, 2, 1], wrap_around=True, scaled_center=[.25, 0., 0.]))
        permutation = [2, 0, 3, 1]
        reordered = berry.KPointMesh.from_ksampling(
            cell, KPointSampling.from_kpts(cell, topology.kpts[permutation]), topology.kmesh)
        self.assertIsNone(reordered.with_gamma_point)
        gamma = berry.KPointMesh.from_ksampling(cell, KPointSampling.gamma_point(cell))
        for direction in range(3):
            neighbors, shifts = reordered.neighbors(direction)
            np.testing.assert_allclose(
                reordered.kpts[neighbors] + shifts @ reordered.reciprocal_vectors(),
                reordered.kpts + reordered.reciprocal_step(direction), atol=1e-12)
            np.testing.assert_array_equal(gamma.strings(direction), [[0]])
            np.testing.assert_array_equal(gamma.neighbors(direction)[1], np.eye(3, dtype=int)[direction:direction+1])
        np.testing.assert_array_equal(
            _commensurate_bvkmesh(cell, topology), [4, 2, 1])

    def test_wilson_centers_are_gauge_invariant(self):
        rng = np.random.default_rng(4)
        nlinks = 5
        # two bands
        expected_centers = np.asarray([.17, .63])
        link = np.diag(np.exp(-2j * np.pi * expected_centers / nlinks))
        overlaps = np.repeat(link[None], nlinks, axis=0)
        strings = np.arange(nlinks).reshape(1, nlinks)

        gauges = np.asarray([
            _random_unitary(rng, len(expected_centers))
            for _ in range(nlinks)])
        transformed = np.empty_like(overlaps)
        for k in range(nlinks):
            transformed[k] = (
                gauges[k].conj().T @ overlaps[k] @ gauges[(k + 1) % nlinks])

        centers, phases = berry.hybrid_wannier_centers(
            cp.asarray(transformed), strings)
        diagonal_centers = berry.diagonal_wannier_centers(
            cp.asarray(overlaps), strings)
        expected_phase = np.angle(
            np.exp(-2j * np.pi * expected_centers.sum()))

        np.testing.assert_allclose(
            cp.asnumpy(centers[0]), expected_centers, atol=1e-12)
        np.testing.assert_allclose(
            cp.asnumpy(diagonal_centers[0]), expected_centers, atol=1e-12)
        self.assertAlmostEqual(float(phases[0].get()), expected_phase, 12)

    def test_wilson_centers_with_nonunitary_links_and_degeneracy(self):
        rng = np.random.default_rng(51)
        angles = np.asarray([.2, .8, -.7, -.7, 2.1]) # five band phases
        expected = np.sort(np.mod(-angles / (2 * np.pi), 1.)) # wannier centers
        link = np.diag(np.linspace(.6, .95, 5) * np.exp(1j * angles / 3))
        gauges = [_random_unitary(rng, 5) for _ in range(3)]
        overlaps = np.asarray([
            gauges[k].conj().T @ link @ gauges[(k + 1) % 3]
            for k in range(3)])
        strings = np.asarray([[0, 1, 2]])
        centers, phases = berry.hybrid_wannier_centers(
            cp.asarray(overlaps), strings)
        np.testing.assert_allclose(cp.asnumpy(centers[0]), expected, atol=1e-10)
        expected_phase = np.angle(np.prod(np.exp(1j * angles))) # avoid 2npi
        self.assertAlmostEqual(float(phases[0].get()), expected_phase, 10)

    def test_gpu_mmn_matches_pyscf_ft_aopair(self):
        cell = gto.Cell(
            atom='H .4 .7 1.1; H 1.7 1.4 .8',
            a=np.asarray([[4.0, .2, .1], [.1, 4.3, .2], [.2, .1, 4.5]]),
            basis={'H': [[0, (1.1, 1.)]]},
            precision=1e-10,
            verbose=0,
        )
        cell.build()
        kmesh = np.asarray([2, 1, 2])
        kpts = cell.make_kpts(kmesh, wrap_around=True)
        topology = berry.KPointMesh.from_ksampling(cell, _normalize_kpts(cell, kpts)[0], kmesh)

        rng = np.random.default_rng(9)
        coeff = (
            rng.standard_normal((len(kpts), cell.nao, cell.nao)) +
            1j * rng.standard_normal((len(kpts), cell.nao, cell.nao)))

        values = berry.build_mmn(
            cell, cp.asarray(coeff), kpts, kmesh, topology=topology)
        self.assertEqual(values.shape, (3, len(kpts), cell.nao, cell.nao))
        for direction, value in enumerate(values):
            neighbors, shifts = topology.neighbors(direction)
            reference = np.empty_like(cp.asnumpy(value))
            for k, neighbor in enumerate(neighbors):
                neighbor_image = cell.get_abs_kpts(
                    topology.kpts_scaled[neighbor] + shifts[k])
                raw = ft_ao_cpu.ft_aopair(
                    cell, (kpts[k] - neighbor_image).reshape(1, 3),
                    kpti_kptj=np.asarray([neighbor_image, kpts[k]]),
                    q=np.zeros(3))[0]
                s_ao = raw.conj().T
                np.testing.assert_allclose(
                    cp.asnumpy(berry.periodic_ao_overlap(
                        cell, kpts[k], neighbor_image)),
                    s_ao, atol=2e-9, rtol=2e-9)
                reference[k] = (
                    coeff[k].conj().T @ s_ao @ coeff[neighbor])
            np.testing.assert_allclose(
                cp.asnumpy(value), reference, atol=2e-9, rtol=2e-9)

    def test_diagonal_center_sum_uses_localized_band_centers(self):
        cell = gto.Cell(
            atom='He 0 0 0',
            a=np.diag([5., 6., 7.]),
            unit='Bohr',
            basis={'He': [[0, (1.2, 1.)], [0, (.5, 1.)]]},
            verbose=0,
        )
        cell.build()
        kmesh = np.asarray([2, 1, 1])
        kpts = cell.make_kpts(kmesh)
        coeff = cp.broadcast_to(cp.eye(2), (len(kpts), 2, 2))
        gauge = cp.broadcast_to(cp.eye(2), (len(kpts), 2, 2))
        mf = scf.KRHF(cell, kpts=kpts)
        mf.mo_coeff = coeff
        mf.mo_occ = cp.full((len(kpts), 2), 2.)
        mf.converged = True
        overlaps = cp.asarray([
            [[np.exp(-.2j), .35], [.1j, np.exp(-.5j)]],
            [[np.exp(-.25j), -.2j], [.15, np.exp(-.45j)]],
        ])

        target = (
            'gpu4pyscf.pbc.properties.berry.polarization.'
            'build_mmn')
        with mock.patch(
                target, return_value=cp.broadcast_to(overlaps, (3,) + overlaps.shape)):
            result = berry.eval_wannier_centers(
                mf, kmesh=kmesh, method='diagonal',
                wannier_gauge=gauge)

        expected = [
            np.mean(np.sum(result.centers[direction], axis=1))
            for direction in range(3)
        ]
        np.testing.assert_allclose(
            result.center_sums_fractional, expected, atol=1e-14)

    @unittest.skipUnless(HAS_LIBWANNIER90, 'requires libwannier90')
    def test_mlwf_gauge_matches_wilson_centers(self):
        from pyscf.pbc.tools import pywannier90

        lattice = np.diag([7., 8., 9.])
        atom_fractional = np.asarray([
            [.18, .23, .31],
            [.67, .58, .72],
        ])
        cell = gto.Cell(
            atom=[['He', position @ lattice]
                  for position in atom_fractional],
            a=lattice,
            unit='Bohr',
            basis={'He': [[0, (1.2, 1.)]]},
            precision=1e-7,
            verbose=0,
        )
        cell.build()
        kmesh = np.asarray([1, 1, 1])
        kpts = cell.make_kpts(kmesh)
        mf = scf.KRHF(cell, kpts=kpts, exxdiv=None).density_fit()
        mf.conv_tol = 1e-9
        mf.kernel()
        self.assertTrue(mf.converged)

        w90 = pywannier90.W90(
            mf, cell, kmesh, num_wann=2,
            other_keywords='num_iter = 100\nconv_tol = 1.d-10\n')
        w90.use_bloch_phases = True
        cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as tmpdir:
            try:
                os.chdir(tmpdir)
                w90.kernel()
            finally:
                os.chdir(cwd)

        self.assertTrue(np.all(w90.lwindow))
        # pyWannier90 forms C_tilde = C @ U_opt.T @ U.T.
        # U_opt is diagonal in this case
        gauge = np.asarray([
            w90.U_matrix_opt[k][:, w90.lwindow[k]].T
            @ w90.U_matrix[k].T
            for k in range(len(kpts))
        ])
        direct = berry.eval_wannier_centers(mf, kmesh=kmesh)
        diagonal = berry.eval_wannier_centers(
            mf, kmesh=kmesh, method='diagonal',
            wannier_gauge=gauge)

        for direction in range(3):
            np.testing.assert_allclose(
                np.sort(diagonal.centers[direction], axis=1),
                np.sort(direct.centers[direction], axis=1),
                atol=2e-7)

        center_sum_difference = (
            diagonal.center_sums_fractional
            - direct.center_sums_fractional)
        np.testing.assert_allclose(
            center_sum_difference - np.rint(center_sum_difference),
            0., atol=2e-7)

        w90_centers_fractional = (
            w90.wann_centres / nist.BOHR @ np.linalg.inv(lattice))
        for direction in range(3):
            np.testing.assert_allclose(
                np.sort(diagonal.centers[direction][0]),
                np.sort(np.mod(w90_centers_fractional[:, direction], 1.)),
                atol=2e-7)

    @unittest.skipUnless(HAS_LIBWANNIER90, 'requires libwannier90')
    def test_mmn_vs_pyscf(self):
        from pyscf.pbc.tools import pywannier90

        cell = gto.Cell(
            atom='H .4 .7 1.1; H 1.7 1.4 .8',
            a=np.eye(3) * 5.,
            unit='Bohr',
            basis={'H': [[0, (1.1, 1.)]]},
            precision=1e-10,
            verbose=0,
        )
        cell.build()
        kmesh = np.asarray([2, 2, 2])
        kpts = cell.make_kpts(kmesh)

        rng = np.random.default_rng(27)
        coeff = (
            rng.standard_normal((len(kpts), cell.nao, cell.nao)) +
            1j * rng.standard_normal((len(kpts), cell.nao, cell.nao)))
        kmf = SimpleNamespace(
            kpts=kpts,
            mo_energy_kpts=[
                np.arange(cell.nao, dtype=float) for _ in kpts],
            mo_coeff_kpts=list(coeff),
        )
        w90 = pywannier90.W90(
            kmf, cell, kmesh, num_wann=cell.nao)
        w90.use_bloch_phases = True

        cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as tmpdir:
            try:
                os.chdir(tmpdir)
                w90.make_win()
                w90.setup()
                reference = w90.get_M_mat()
            finally:
                os.chdir(cwd)

        topology = berry.KPointMesh.from_ksampling(cell, _normalize_kpts(cell, kpts)[0], kmesh)
        coeff_gpu = cp.asarray(coeff)
        positive_links = cp.asnumpy(berry.build_mmn(
            cell, coeff_gpu, kpts, kmesh, topology=topology))
        scaled_kpts = cell.get_scaled_kpts(kpts)
        gpu_mmn = np.empty_like(reference)

        for k in range(len(kpts)):
            for nn in range(w90.nntot_loc):
                neighbor = int(w90.nn_list[nn, k, 0]) - 1
                shift = np.asarray(w90.nn_list[nn, k, 1:4], dtype=int)
                step = np.rint(
                    (scaled_kpts[neighbor] + shift - scaled_kpts[k])
                    * kmesh).astype(int)
                axes = np.flatnonzero(step)

                if len(axes) == 1 and abs(step[axes[0]]) == 1:
                    direction = int(axes[0])
                    if step[direction] > 0:
                        gpu_mmn[k, nn] = positive_links[direction][k]
                    else:
                        gpu_mmn[k, nn] = (
                            positive_links[direction][neighbor].conj().T)
                else:
                    neighbor_image = cell.get_abs_kpts(
                        scaled_kpts[neighbor] + shift)
                    s_ao = berry.periodic_ao_overlap(
                        cell, kpts[k], neighbor_image)
                    gpu_mmn[k, nn] = cp.asnumpy(
                        coeff_gpu[k].conj().T
                        @ s_ao
                        @ coeff_gpu[neighbor])

        # pywannier90 stores the two band axes transposed for Fortran I/O.
        np.testing.assert_allclose(
            gpu_mmn.swapaxes(-1, -2), reference,
            atol=2e-9, rtol=2e-9)

    def test_atomic_limit_centers_and_total_polarization(self):
        lattice = np.diag([7., 8., 9.])
        atom_fractional = np.asarray([.23, .31, .17])
        cell = gto.Cell(
            atom=[['He', atom_fractional @ lattice]],
            a=lattice,
            unit='Bohr',
            basis={'He': [[0, (1.2, 1.)]]},
            precision=1e-10,
            verbose=0,
        )
        cell.build()
        kmesh = np.asarray([2, 2, 2])
        kpts = cell.make_kpts(kmesh)

        overlap = np.asarray(
            cell.pbc_intor('int1e_ovlp', hermi=1, kpts=kpts))
        coeff = (1. / np.sqrt(overlap[:, 0, 0])).reshape(-1, 1, 1)
        mf = scf.KRHF(cell, kpts=kpts)
        mf.mo_coeff = cp.asarray(coeff)
        mf.mo_occ = cp.full((len(kpts), 1), 2.)
        mf.converged = True

        result = berry.eval_polarization(
            mf, kmesh=kmesh, return_details=True)
        for direction in range(3):
            centers = result.wannier.centers[direction]
            error = np.mod(
                centers - atom_fractional[direction] + .5, 1.) - .5
            np.testing.assert_allclose(error, 0., atol=2e-8)

        np.testing.assert_allclose(
            result.wannier.center_sums_cartesian,
            atom_fractional @ lattice, atol=2e-8)
        np.testing.assert_allclose(
            result.electronic + result.ionic, 0., atol=2e-8)

        result_si = berry.eval_polarization(
            mf, kmesh=kmesh, unit='C/m^2', return_details=True)
        np.testing.assert_allclose(
            result_si.ionic,
            result.ionic * nist.E_CHARGE / nist.BOHR_SI**2,
            rtol=1e-12)

    def test_shifted_gpu_mmn_matches_cpu(self):
        cell = gto.Cell(
            atom='H .4 .7 1.1; H 1.7 1.4 .8', unit='Bohr',
            a=np.asarray([[4., .2, .1], [.1, 4.3, .2], [.2, .1, 4.5]]),
            basis={'H': [[0, (.45, 1.)]]}, precision=1e-10, verbose=0)
        cell.build()
        kmesh = np.asarray([2, 1, 2])
        sampling = KPointSampling.from_mesh(
            cell, kmesh, wrap_around=True, scaled_center=[.25, 0, 0])
        kpts = sampling.kpts
        topology = berry.KPointMesh.from_ksampling(cell, sampling)
        np.testing.assert_array_equal(topology.kmesh, kmesh)
        np.testing.assert_array_equal(_commensurate_bvkmesh(cell, sampling), [4, 1, 2])
        rng = np.random.default_rng(31)
        coeff = rng.normal(size=(4, 2, 2)) + 1j * rng.normal(size=(4, 2, 2))
        values = berry.build_mmn(cell, coeff, sampling)
        for direction, value in enumerate(values):
            neighbors, shifts = topology.neighbors(direction)
            reference = []
            for k, neighbor in enumerate(neighbors):
                image = cell.get_abs_kpts(topology.kpts_scaled[neighbor] + shifts[k])
                raw = ft_ao_cpu.ft_aopair(
                    cell, (kpts[k] - image)[None],
                    kpti_kptj=[image, kpts[k]], q=np.zeros(3))[0]
                # Independent scalar-index contraction from pywannier90.
                ref = np.einsum('nu,vm,uv->nm',
                                coeff[neighbor].T.conj(), coeff[k], raw).conj().T
                reference.append(ref)
                np.testing.assert_allclose(
                    cp.asnumpy(berry.periodic_ao_overlap(cell, kpts[k], image)),
                    raw.conj().T, atol=2e-9, rtol=2e-9)
            np.testing.assert_allclose(
                cp.asnumpy(value), reference, atol=2e-9, rtol=2e-9)

    def test_invalid_mesh_and_bvk_inputs(self):
        mf = self._mock_mf()
        for kpts in (np.empty((0, 3)), mf.kpts[[0, 0, 2, 3]]):
            with self.subTest(kpts=kpts), self.assertRaises(ValueError):
                berry.KPointMesh.from_ksampling(mf.cell, _normalize_kpts(mf.cell, kpts)[0], [1, 4, 1])
        with self.assertRaises(ValueError):
            berry.KPointMesh.from_ksampling(mf.cell, _normalize_kpts(mf.cell, mf.kpts)[0], [1, 3, 1])
        with self.assertRaises(NotImplementedError):
            berry.KPointMesh.from_ksampling(mf.cell, _normalize_kpts(mf.cell, mf.kpts)[0])

        shifted = mf.cell.get_abs_kpts([[.25 + 4e-7, 0, 0]])
        with self.assertRaises(ValueError):
            _commensurate_bvkmesh(mf.cell, KPointSampling.from_kpts(mf.cell, shifted))

    def test_principal_phase_contract_and_phase_only_path(self):
        mf = self._mock_mf()
        kmesh = [1, 4, 1]
        principal = np.pi * np.asarray([.9, -.9, -.8, .8])
        overlaps = cp.asarray(np.exp(1j * principal)[:, None, None])
        target = 'gpu4pyscf.pbc.properties.berry.polarization.build_mmn'
        with mock.patch(
                target, return_value=cp.broadcast_to(overlaps, (3,) + overlaps.shape)):
            with mock.patch.object(np.linalg, 'eigvals',
                                   side_effect=AssertionError('no Wilson solve')):
                with mock.patch.object(cp.linalg, 'slogdet', wraps=cp.linalg.slogdet) as slogdet:
                    phases = berry.eval_berry_phase(mf, kmesh)
                    self.assertEqual(slogdet.call_count, 3)
            with mock.patch.object(cp.linalg, 'slogdet', wraps=cp.linalg.slogdet) as slogdet:
                result = berry.eval_wannier_centers(mf, kmesh)
                self.assertEqual(slogdet.call_count, 3)
        for direction in range(3):
            np.testing.assert_allclose(
                phases[direction], result.berry_phases[direction])
        np.testing.assert_allclose(result.berry_phases[0], principal)
        expected_sum = -.5 * np.mean([.9, 1.1, 1.2, .8])
        self.assertAlmostEqual(result.center_sums_fractional[0], expected_sum)
        phase = berry.berry_phase(
            cp.asarray([[[-1. + 0j]]]), np.asarray([[0]]))
        self.assertAlmostEqual(float(phase[0].get()), -np.pi)

    def test_polarization_branch_for_triclinic_cell(self):
        cell = gto.Cell(
            atom='He 0 0 0',
            a=np.asarray([[4.0, .7, .2], [.1, 4.3, .6], [.3, .2, 4.5]]),
            basis={'He': [[0, (1.2, 1.)]]},
            verbose=0,
        )
        cell.build()
        quantum = berry.polarization_quantum(cell)
        reference = np.asarray([.012, -.023, .007])
        residual = np.asarray([2e-4, -1e-4, 3e-4])
        branch = np.asarray([2, -3, 1])
        polarization = reference + residual + branch @ quantum

        matched, selected_branch = berry.unwrap_polarization(
            polarization, reference, cell, return_branch=True)
        np.testing.assert_allclose(matched, reference + residual, atol=1e-14)
        np.testing.assert_array_equal(selected_branch, branch)
        np.testing.assert_allclose(
            berry.polarization_difference(
                polarization, reference, cell),
            residual, atol=1e-14)


if __name__ == '__main__':
    print("Full tests for Berry (Zak) phase and Wannier centers")
    unittest.main()
