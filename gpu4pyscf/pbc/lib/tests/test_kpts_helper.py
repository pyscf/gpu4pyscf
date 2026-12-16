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

import numpy as np
import cupy as cp
import pyscf
from pyscf import lib
from pyscf.pbc.tools import super_cell, k2gamma
from gpu4pyscf.pbc.lib import kpts_helper
from gpu4pyscf.pbc.lib.kpts import KPointSampling


def test_is_gamma_only():
    from pyscf.pbc.lib.kpts import KPoints
    from pyscf.pbc.lib.kpts_helper import KPT_DIFF_TOL

    cell = pyscf.pbc.gto.Cell(a=np.eye(3) * 4, verbose=0).build()
    for coordinates, expected in (
            (np.zeros((1, 3)), True),
            (np.array([[KPT_DIFF_TOL * .1, 0, 0]]), True),
            (np.array([[KPT_DIFF_TOL * 2, 0, 0]]), False),
            (cell.make_kpts([2, 1, 1]), False)):
        sampling = KPointSampling.from_kpts(cell, coordinates)
        symmetry_kpts = KPoints(cell, coordinates)
        assert sampling.is_gamma_only() == expected
        assert symmetry_kpts.is_gamma_only() == expected
    assert KPointSampling.gamma_point(cell).is_gamma_only()


def test_sampling_object_normalization():
    from pyscf.pbc.lib.kpts import KPoints

    cell = pyscf.pbc.gto.Cell(atom='He 0 0 0', basis='sto3g',
                             a=np.eye(3) * 4, verbose=0).build()
    for mesh in ([1, 1, 1], [2, 1, 2]):
        sampling = KPointSampling.from_mesh(cell, mesh)
        normalized, single = kpts_helper._normalize_kpts(cell, sampling)
        assert normalized is sampling
        assert sampling.time_reversal
        assert not single

    for value, single in ((None, True), (np.zeros(3), True),
                          (np.array([.1, .2, .3]), True),
                          (np.zeros((1, 3)), False),
                          (cell.make_kpts([2, 1, 2]), False)):
        sampling, actual_single = kpts_helper._normalize_kpts(cell, value)
        assert isinstance(sampling, KPointSampling)
        assert actual_single == single
        expected = np.zeros((1, 3)) if value is None else value.reshape(-1, 3)
        np.testing.assert_allclose(sampling.kpts, expected, atol=1e-15)
        np.testing.assert_array_equal(sampling.lattice_vectors, cell.lattice_vectors())
        if value is None:
            np.testing.assert_array_equal(sampling.kmesh, [1, 1, 1])
        else:
            assert sampling.kmesh is None

    symmetry_kpts = KPoints(cell, cell.make_kpts([2, 1, 1])).build()
    normalized, single = kpts_helper._normalize_kpts(cell, symmetry_kpts)
    assert normalized is symmetry_kpts
    assert not single
    np.testing.assert_array_equal(
        kpts_helper.kpts_to_bvkmesh(cell, symmetry_kpts), [2, 1, 1])


def test_sampling_mesh_and_bvkmesh():
    from gpu4pyscf.gto.mole import Cell
    cell = Cell(a=np.eye(3) * 4, verbose=0).build()
    for with_gamma, expected in ((True, [2, 3, 2]), (False, [4, 3, 4])):
        unshifted = cell.make_kpts([2, 3, 2], with_gamma_point=with_gamma)
        np.testing.assert_array_equal(
            kpts_helper.kpts_to_bvkmesh(cell, unshifted), expected)
        np.testing.assert_array_equal(
            kpts_helper.kpts_to_bvkmesh(cell, unshifted.kpts), expected)
    sampling = cell.make_kpts([2, 1, 2], wrap_around=True,
                              scaled_center=[.25, 0, 0])
    np.testing.assert_array_equal(sampling.kmesh, [2, 1, 2])
    np.testing.assert_array_equal(
        kpts_helper.kpts_to_bvkmesh(cell, sampling), [4, 1, 2])
    mesh, with_gamma = kpts_helper._get_kmesh(cell, sampling)
    np.testing.assert_array_equal(mesh, [2, 1, 2])
    assert with_gamma
    # Coordinate-only inference does not support the additional shift.
    assert kpts_helper._get_kmesh(cell, sampling.kpts) == (None, None)
    mesh, with_gamma = kpts_helper._get_kmesh(cell, cell.make_kpts([2, 1, 2]))
    np.testing.assert_array_equal(mesh, [2, 1, 2])
    assert with_gamma


def test_sampling_df_lifecycle():
    from gpu4pyscf.pbc import df
    cell = pyscf.pbc.gto.Cell(a=np.eye(3) * 4, verbose=0).build()
    cell1 = cell.copy()
    cell1.a = np.eye(3) * 5
    cell1.build()
    for backend in (df.FFTDF, df.AFTDF, df.GDF):
        sampling = KPointSampling.from_mesh(
            cell, [2, 1, 2], wrap_around=True, scaled_center=[.25, 0, 0])
        scaled = sampling.kpts_scaled.copy()
        obj = backend(cell, sampling)
        assert obj.kpts is sampling
        np.testing.assert_allclose(obj.to_cpu().kpts, sampling.kpts, atol=1e-12)
        obj.reset(cell1)
        assert obj.kpts is sampling
        np.testing.assert_allclose(sampling.kpts, cell1.get_abs_kpts(scaled))
        np.testing.assert_array_equal(sampling.kmesh, [2, 1, 2])
        np.testing.assert_array_equal(sampling.scaled_center, [.25, 0, 0])
        assert sampling.wrap_around
        np.testing.assert_allclose(obj.to_cpu().kpts, sampling.kpts, atol=1e-12)

def test_kk_adapted_iter():
    def kk_adapted(kmesh):
        kmesh = np.asarray(kmesh)
        nkpts = np.prod(kmesh)
        nx, ny, nz = kmesh
        kx = np.fft.fftfreq(nx, 1./nx).astype(int)
        ky = np.fft.fftfreq(ny, 1./ny).astype(int)
        kz = np.fft.fftfreq(nz, 1./nz).astype(int)

        kxyz = lib.cartesian_prod([kx, ky, kz])
        dk = (kxyz[None,:,:] - kxyz[:,None,:]).reshape(-1, 3)

        dk %= kmesh
        uniq_ks, uniq_index, uniq_inverse = np.unique(
            dk, axis=0, return_index=True, return_inverse=True)

        ks_conj = -uniq_ks
        strides = np.array((ny*nz, nz, 1))
        ks_idx = (uniq_ks % kmesh).dot(strides)
        ks_idx_conj = (ks_conj % kmesh).dot(strides)

        independent_idx = np.sort(np.where(ks_idx <= ks_idx_conj)[0])
        out = []
        for x in independent_idx:
            kp = ks_idx[x]
            kp_conj = ks_idx_conj[x]
            kpt_ij_idx = np.where(uniq_inverse == x)[0]
            assert len(kpt_ij_idx) == nkpts
            kpti_idx, kptj_idx = divmod(kpt_ij_idx, nkpts)
            out.append([kp, kp_conj, kpti_idx.tolist(), kptj_idx.tolist()])
        return out

    for kx in range(2, 5):
        for ky in range(1, 8):
            for kz in range(2, 4):
                kmesh = [kx,ky,kz]
                ref = kk_adapted(kmesh)
                dat = [[kp, kpc, ki.tolist(), kj.tolist()]
                       for kp, kpc, ki, kj in kpts_helper.kk_adapted_iter(kmesh)]
                assert dat == ref

def test_kk_adapted_iter_off_gamma():
    cell = pyscf.M(atom='He', basis=[[0, [1, 1]]],
                   a=[[5., 0., 0.], [1., 6., 0.], [0., 1., 7.]])
    kmesh = [4, 1, 1]
    kpts = cell.make_kpts(kmesh, with_gamma_point=False)
    qpts = cell.make_kpts(kmesh, with_gamma_point=True)
    scaled_k = cell.get_scaled_kpts(kpts)
    scaled_q = cell.get_scaled_kpts(qpts)
    differences = scaled_k[None, :, :] - scaled_k[:, None, :]
    groups = list(kpts_helper.kk_adapted_iter(kmesh, with_gamma_point=False))
    expected_pairs = [[0, 0], [1, 3], [2, 2]]
    # Conjugation is on the transfer mesh, not the shifted orbital mesh.
    np.testing.assert_array_equal([g[:2] for g in groups], expected_pairs)
    pairs = list(kpts_helper.kk_adapted_iter(
        kmesh, with_gamma_point=False, return_pair_index=False))
    np.testing.assert_array_equal(pairs, expected_pairs)
    for q, q_conj, ki, kj in groups:
        # Check the complete pair list against actual momentum differences.
        delta = differences - scaled_q[q]
        ref_i, ref_j = np.where(abs(delta - np.rint(delta)).max(axis=2) < 1e-12)
        np.testing.assert_array_equal(ki, ref_i)
        np.testing.assert_array_equal(kj, ref_j)

def test_fft_matrix():
    np.random.seed(10)
    cell = pyscf.M(atom='He', basis=[[0, [1, 1]]],
                   a=np.eye(3)*3+np.random.rand(3,3)*.2)
    kx = 1
    for ky in range(2, 9):
        for kz in range(2, 4):
            kmesh = [kx,ky,kz]
            kpts = cell.make_kpts(kmesh)
            bvkmesh_Ls = k2gamma.translation_vectors_for_kmesh(cell, kmesh, True)
            ref = cp.exp(1j*cp.asarray(bvkmesh_Ls.dot(kpts.T)))
            dat = kpts_helper.fft_matrix(kmesh)
            assert abs(ref - dat).max() < 1e-14

def test_fft_matrix_off_gamma():
    cell = pyscf.M(atom='He', basis=[[0, [1, 1]]],
                   a=[[5., 0., 0.], [1., 6., 0.], [0., 1., 7.]])
    kpts = cell.make_kpts([2, 3, 1], with_gamma_point=False)
    Ls = k2gamma.translation_vectors_for_kmesh(cell, [4, 3, 1], True)
    ref = np.exp(1j * Ls.dot(kpts.T))
    dat = kpts_helper.fft_matrix([2, 3, 1], with_gamma_point=False).get()
    assert dat.shape == (12, 6)
    np.testing.assert_allclose(dat, ref, atol=1e-14, rtol=0)
    np.testing.assert_allclose(dat.conj().T.dot(dat), 12*np.eye(6),
                               atol=1e-14, rtol=0)

def test_conjugate_kmesh_indices():
    kmesh = [2, 3, 1]
    mapping = kpts_helper.conjugate_kmesh_indices(kmesh, with_gamma_point=True)
    np.testing.assert_array_equal(mapping, [0, 2, 1, 3, 5, 4])
    pairs = kpts_helper.conjugate_kmesh_indices(kmesh, with_gamma_point=True, return_pair=True)
    np.testing.assert_array_equal(pairs, [[0, 0], [1, 2], [3, 3], [4, 5]])

    mapping = kpts_helper.conjugate_kmesh_indices(kmesh, with_gamma_point=False)
    np.testing.assert_array_equal(mapping, [5, 4, 3, 2, 1, 0])
    pairs = kpts_helper.conjugate_kmesh_indices(kmesh, with_gamma_point=False, return_pair=True)
    np.testing.assert_array_equal(pairs, [[0, 5], [1, 4], [2, 3]])

def test_conjugate_kpt_indices():
    cell = pyscf.M(atom='He', basis=[[0, [1, 1]]], a=np.eye(3)*5)
    sampling = KPointSampling.from_mesh(cell, [2, 3, 1])
    sampling.time_reversal = False
    indices = kpts_helper.conjugate_kpt_indices(cell, sampling)
    np.testing.assert_array_equal(indices, [0, 2, 1, 3, 5, 4])

    reordered = sampling.kpts[[0, 2, 4, 1, 3, 5]]
    indices = kpts_helper.conjugate_kpt_indices(cell, reordered)
    np.testing.assert_array_equal(indices, [0, 3, 5, 1, 4, 2])

def test_get_kmesh():
    cell = pyscf.M(atom='He', basis=[[0, [1, 1]]], a=np.eye(3)*5)
    kpts = cell.make_kpts([2, 3, 1])
    mesh, fft_order = kpts_helper._get_kmesh(cell, kpts, [2, 3, 1])
    np.testing.assert_array_equal(mesh, [2, 3, 1])
    assert fft_order

    # Wrapping preserves the indices and lattice-translation phases.
    for with_gamma_point in (True, False):
        kpts = cell.make_kpts([4, 3, 1], with_gamma_point=with_gamma_point,
                              wrap_around=True)
        mesh, gamma = kpts_helper._get_kmesh(cell, kpts)
        np.testing.assert_array_equal(mesh, [4, 3, 1])
        assert gamma == with_gamma_point

    # One even dimension doubles the bvkmesh size
    kpts = cell.make_kpts([3, 2, 1], with_gamma_point=False)
    mesh, fft_order = kpts_helper._get_kmesh(cell, kpts, [3, 4, 1])
    np.testing.assert_array_equal(mesh, [3, 2, 1])
    assert not fft_order

    # Two even dimensions enlarge the bvkmesh by a factor of four.
    kpts = cell.make_kpts([2, 3, 4], with_gamma_point=False)
    mesh, fft_order = kpts_helper._get_kmesh(cell, kpts, [4, 3, 8])
    np.testing.assert_array_equal(mesh, [2, 3, 4])
    assert not fft_order

    # Three even dimensions enlarge the bvkmesh by a factor of eight.
    kpts = cell.make_kpts([2, 2, 2], with_gamma_point=False)
    mesh, fft_order = kpts_helper._get_kmesh(cell, kpts, [4, 4, 4])
    np.testing.assert_array_equal(mesh, [2, 2, 2])
    assert not fft_order

    # Shifted all-odd meshes retain the BvK dimensions but use off-Gamma ordering.
    kpts = cell.make_kpts([3, 1, 1], with_gamma_point=False)
    mesh, fft_order = kpts_helper._get_kmesh(cell, kpts, [3, 1, 1])
    np.testing.assert_array_equal(mesh, [3, 1, 1])
    assert not fft_order

    # Matching point counts alone do not establish canonical MP ordering.
    kpts = cell.make_kpts([2, 3, 1])
    assert kpts_helper._get_kmesh(cell, kpts[::-1], [2, 3, 1]) == (None, None)
    assert kpts_helper._get_kmesh(cell, kpts + .01, [2, 3, 1]) == (None, None)
    assert kpts_helper._get_kmesh(cell, kpts[:2], [2, 3, 1]) == (None, None)

    # A cutoff fallback must not be mistaken for the sampling mesh.
    assert kpts_helper._get_kmesh(cell, kpts, [5, 3, 1]) == (None, None)
