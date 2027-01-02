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
from unittest.mock import patch
from scipy.linalg import eigh
import numpy as np
import cupy
import cupy as cp
import pyscf
from pyscf import df, lib
from gpu4pyscf import scf as gpu_scf
from gpu4pyscf.df import df_jk
from gpu4pyscf.df.df import DF
from gpu4pyscf.lib.cupy_helper import tag_array

atom='''
Ti 0.0 0.0 0.0
Cl 0.0 0.0 2.0
Cl 0.0 2.0 -1.0
Cl 1.73 -1.0 -1.0
Cl -1.73 -1.0 -1.0''',

bas='def2-tzvpp'

def setUpModule():
    global mol, mol_sph, auxmol, auxmol_sph
    mol = pyscf.M(atom=atom, basis=bas, output='/dev/null', cart=True, verbose=1)
    auxmol = df.addons.make_auxmol(mol, auxbasis='sto3g')

    mol_sph = pyscf.M(atom=atom, basis=bas, output='/dev/null', cart=False, verbose=1)
    auxmol_sph = df.addons.make_auxmol(mol_sph, auxbasis='sto3g')

def tearDownModule():
    global mol, mol_sph, auxmol, auxmol_sph
    mol.stdout.close()
    mol_sph.stdout.close()
    auxmol.stdout.close()
    auxmol_sph.stdout.close()
    del mol, auxmol, mol_sph, auxmol_sph

class KnownValues(unittest.TestCase):
    def test_get_j(self):
        cupy.random.seed(1)
        nao = mol.nao
        mf = gpu_scf.RHF(mol)
        mf = mf.density_fit(auxbasis='sto3g')
        mf.with_df.build()

        dm = cupy.random.rand(nao, nao)
        dm = dm + dm.T
        vj = df_jk.get_j(mf.with_df, dm)
        ref, _ = mf.get_jk(dm=dm, hermi=1)
        assert abs(vj - ref).max() < 1e-11

        dm = cupy.random.rand(2, nao, nao)
        vj = df_jk.get_j(mf.with_df, dm, hermi=0)
        ref, _ = mf.get_jk(dm=dm, hermi=0)
        assert abs(vj - ref).max() < 1e-12

        dm = cupy.random.rand(15, nao, nao)
        vj = df_jk.get_j(mf.with_df, dm, hermi=0)
        ref, _ = mf.get_jk(dm=dm, hermi=0)
        assert abs(vj - ref).max() < 1e-11

    def test_jk_hermi0(self):
        dfobj = DF(mol, 'sto3g').build()
        np.random.seed(3)
        nao = mol.nao
        dm = np.random.rand(nao, nao)
        refj, refk = dfobj.to_cpu().get_jk(dm, hermi=0)
        vj, vk = dfobj.get_jk(dm, hermi=0)
        assert abs(vj - refj).max() < 1e-9
        assert abs(vk - refk).max() < 1e-9
        assert abs(lib.fp(vj) - 455.864593801164).max() < 1e-9
        assert abs(lib.fp(vk) - 37.7022369618297).max() < 1e-9

    def test_jk_mo(self):
        dfobj = DF(mol, 'sto3g').build()
        np.random.seed(3)
        nao = mol.nao
        mo_coeff = np.random.rand(nao, nao)
        mo_occ = np.zeros([nao])
        mo_occ[:3] = 2
        dm = 2.0*mo_coeff[:,mo_occ>1].dot(mo_coeff[:,mo_occ>1].T)
        refj, refk = dfobj.to_cpu().get_jk(dm)
        dm = cupy.asarray(dm)
        dm = tag_array(dm, mo_coeff=cupy.asarray(mo_coeff), mo_occ=cupy.asarray(mo_occ))
        vj, vk = dfobj.get_jk(dm)
        vj = vj.get()
        vk = vk.get()
        assert abs(vj - refj).max() < 1e-9
        assert abs(vk - refk).max() < 1e-9

    def test_jk_cpu(self):
        dfobj = DF(mol, 'sto3g').build()
        dfobj.use_gpu_memory = False
        np.random.seed(3)
        nao = mol.nao
        mo_coeff = np.random.rand(nao, nao)
        mo_occ = np.zeros([nao])
        mo_occ[:3] = 2
        dm = 2.0*mo_coeff[:,mo_occ>1].dot(mo_coeff[:,mo_occ>1].T)
        refj, refk = dfobj.to_cpu().get_jk(dm)
        dm = cupy.asarray(dm)
        dm = tag_array(dm, mo_coeff=cupy.asarray(mo_coeff), mo_occ=cupy.asarray(mo_occ))
        vj, vk = dfobj.get_jk(dm)
        vj = vj.get()
        vk = vk.get()
        assert abs(vj - refj).max() < 1e-9
        assert abs(vk - refk).max() < 1e-9

    def test_limited_mem(self):
        from gpu4pyscf.df import df
        mol = pyscf.M(atom='''
O       0.873    5.017    1.816
H       1.128    5.038    2.848
H       0.173    4.317    1.960
O       3.665    1.316    1.319
H       3.904    2.233    1.002
H       4.224    0.640    0.837
''', basis='def2-tzvp')
        mf = mol.RHF().to_gpu()
        mf = mf.density_fit()
        mf.with_df.use_gpu_memory = False
        mf.run()
        assert isinstance(mf.with_df._cderi[0], np.ndarray)
        assert abs(mf.e_tot - -152.09455538734778) < 1e-8

        with lib.temporary_env(df, get_avail_mem=lambda *args, **kw: 3000000):
            mf = mol.RHF().to_gpu()
            mf = mf.density_fit().run()
            assert isinstance(mf.with_df._cderi[0], np.ndarray)
            assert abs(mf.e_tot - -152.09455538734778) < 1e-8

    def test_ghf_get_jk_real(self):
        mol = pyscf.M(
            atom = '''
            O    0    0    0
            H    0.   -0.757   0.587
            H    0.   0.757    0.587''',
            basis = 'def2-svp')
        mf = mol.GHF().to_gpu().density_fit(auxbasis='weigend')
        dm = mf.get_init_guess(key='hcore')

        mf_cpu = mf.to_cpu()
        ref = mf_cpu.get_jk(mol, dm.get())

        vj, vk = mf.get_jk(mol, dm)
        assert abs(ref[0] - vj.get()).max() < 1e-11
        assert abs(ref[1] - vk.get()).max() < 1e-12

        vj = mf.get_j(mol, dm)
        vk = mf.get_k(mol, dm)
        assert abs(ref[0] - vj.get()).max() < 1e-12
        assert abs(ref[1] - vk.get()).max() < 1e-12

        vk_ref = mol.GHF().get_k(mol, dm.get())
        mf.only_dfj = True
        vj, vk = mf.get_jk(mol, dm)
        assert abs(ref[0] - vj.get()).max() < 1e-12
        assert abs(vk_ref - vk.get()).max() < 1e-12

        vj = mf.get_j(mol, dm)
        vk = mf.get_k(mol, dm)
        assert abs(ref[0] - vj.get()).max() < 1e-12
        assert abs(vk_ref - vk.get()).max() < 1e-12

    def test_ghf_get_jk_complex(self):
        mol = pyscf.M(
            atom = '''
            O    0    0    0
            H    0.   -0.757   0.587
            H    0.   0.757    0.587''',
            basis = 'def2-svp')
        mf = mol.GHF().to_gpu().density_fit(auxbasis='weigend')
        cp.random.seed(1)
        n2c = mol.nao * 2
        dm = cp.random.rand(n2c, n2c) + 1j * cp.random.rand(n2c, n2c)
        dm = dm + dm.conj().T

        mf_cpu = mf.to_cpu()
        ref = mf_cpu.get_jk(mol, dm.get())

        vj, vk = mf.get_jk(mol, dm)
        assert abs(ref[0] - vj.get()).max() < 1e-11
        assert abs(ref[1] - vk.get()).max() < 1e-11

        vj = mf.get_j(mol, dm)
        vk = mf.get_k(mol, dm)
        assert abs(ref[0] - vj.get()).max() < 1e-11
        assert abs(ref[1] - vk.get()).max() < 1e-11

        vk_ref = mol.GHF().get_k(mol, dm.get())
        mf.only_dfj = True
        vj, vk = mf.get_jk(mol, dm)
        assert abs(ref[0] - vj.get()).max() < 1e-11
        assert abs(vk_ref - vk.get()).max() < 1e-11

        vj = mf.get_j(mol, dm)
        vk = mf.get_k(mol, dm)
        assert abs(ref[0] - vj.get()).max() < 1e-11
        assert abs(vk_ref - vk.get()).max() < 1e-11

    def test_get_k_with_omega(self):
        mol = pyscf.M(
            atom = """
                He 0 0 0
                Ne 1 1 1
            """,
            basis = "6-31g",
            verbose = 0,
        )

        mf = mol.RKS(xc = "wB97X").density_fit(auxbasis = "def2-universal-jkfit").to_gpu()

        dm0 = cp.random.rand(mol.nao, mol.nao) * 2 - 1
        dm0 = (dm0 + dm0.conj().T) / 2

        ni = mf._numint
        hermi = 1
        omega, alpha, hyb = ni.rsh_and_hybrid_coeff(mf.xc, spin=mol.spin)

        vk_ref = mf.get_k(mol, dm0, hermi)
        vk_ref *= hyb
        vklr = mf.get_k(mol, dm0, hermi, omega=abs(omega))
        vklr *= (alpha - hyb)
        vk_ref += vklr

        vk_test = mf.get_k(mol, dm0, hermi, omega=omega, lr_factor=alpha, sr_factor=hyb)

        assert cp.max(cp.abs(vk_ref - vk_test)) < 1e-12


class SmallMetricAndResponse(unittest.TestCase):
    def setUp(self):
        self.mol = pyscf.M(atom='H .1 0 0; H -.1 .2 .8', basis='6-31g', verbose=0)

    def test_mixed_exchange_ratio_limit(self):
        mf = gpu_scf.RHF(self.mol).density_fit(auxbasis='weigend')
        dm = cp.eye(self.mol.nao)
        # TUNED_CAM_B3LYP has LR/SR above the mixed table limit.
        omega, lr, sr = .15, 1., .0799
        ref = sr * mf.get_k(dm=dm) + (lr-sr) * mf.get_k(dm=dm, omega=omega)
        actual = mf.get_k(dm=dm, omega=omega, lr_factor=lr, sr_factor=sr)
        cp.testing.assert_allclose(actual, ref, atol=1e-12, rtol=0)
        mf.range_separated_mode = 'mix_inside_kernel'
        with self.assertRaisesRegex(ValueError, 'LR/SR'):
            mf.get_k(dm=dm, omega=omega, lr_factor=lr, sr_factor=sr)

    def _only_dfj_case(self, unrestricted):
        mol = self.mol
        cpu = (pyscf.scf.UHF if unrestricted else pyscf.scf.RHF)(mol)
        _, coeff = eigh(cpu.get_hcore(), cpu.get_ovlp())
        occupied = [np.outer(coeff[:, i], coeff[:, i]) for i in (0, 1)]
        dm = np.stack(occupied) if unrestricted else 2*occupied[0]
        gpu = (gpu_scf.UHF if unrestricted else gpu_scf.RHF)(mol)
        gpu = gpu.density_fit(auxbasis='weigend', only_dfj=True)
        return cpu, gpu, dm, coeff

    def _check_only_dfj_range_separated_exact_exchange(self, unrestricted, omega, lr, sr):
        cpu, gpu, dm, _ = self._only_dfj_case(unrestricted)
        full = cpu.get_k(dm=dm)
        long_range = cpu.get_k(dm=dm, omega=.3)
        # Negative omega requests pure SR; explicit factors use positive omega.
        kwargs = {'omega': omega}
        if lr == .65:
            kwargs.update(lr_factor=lr, sr_factor=sr)
        expected = sr*full + (lr-sr)*long_range
        unused, actual = gpu.get_jk(dm=cp.asarray(dm), with_j=False, **kwargs)
        assert unused is None
        np.testing.assert_allclose(actual.get(), expected, atol=1e-10, rtol=0)
        for mode in ('mix_outside_kernel', 'mix_inside_kernel'):
            gpu.range_separated_mode = mode
            actual = gpu.get_k(dm=cp.asarray(dm), **kwargs)
            np.testing.assert_allclose(actual.get(), expected, atol=1e-10, rtol=0)

    def test_only_dfj_rsh_unrestricted_long_range(self):
        self._check_only_dfj_range_separated_exact_exchange(True, .3, 1., 0.)

    def test_only_dfj_rsh_unrestricted_short_range(self):
        self._check_only_dfj_range_separated_exact_exchange(True, -.3, 0., 1.)

    def test_only_dfj_rsh_unrestricted_mixed_range(self):
        self._check_only_dfj_range_separated_exact_exchange(True, .3, .65, .19)

    def test_get_j_linear_dependent_auxbasis(self):
        mol = self.mol
        basis = {'H': [[0, [.8, 1.]], [0, [.8, 1.]]]}
        aux = df.addons.make_auxmol(mol, basis)
        metric = aux.intor('int2c2e')
        values = np.linalg.eigvalsh(metric)
        assert np.count_nonzero(values < 1e-10) == 2
        dm = np.eye(mol.nao)
        # The CPU direct-J shortcut also uses a singular solve; its built-CDERI
        # path instead uses the standard truncated eigenvalue decomposition.
        ref, _ = df.DF(mol, basis).build().get_jk(dm, with_k=False)
        ints = df.incore.aux_e2(mol, aux)
        w, v = np.linalg.eigh(metric)
        keep = w > df.incore.LINEAR_DEP_THR
        inverse = (v[:, keep] / w[keep]) @ v[:, keep].T
        oracle = np.einsum('ijP,PQ,klQ,kl->ij', ints, inverse, ints, dm, optimize=True)
        np.testing.assert_allclose(ref, oracle, atol=1e-10, rtol=0)
        obj = DF(mol, basis)
        actual, unused = obj.get_jk(cp.asarray(dm), with_k=False)
        assert unused is None
        np.testing.assert_allclose(actual.get(), ref, atol=1e-9, rtol=0)
        cached = obj._cd_j2c
        scaled, _ = obj.get_jk(cp.asarray(dm*.4), with_k=False)
        assert obj._cd_j2c is cached
        np.testing.assert_allclose(scaled.get(), ref*.4, atol=1e-9, rtol=0)


class TestDFMemoryEstimation(unittest.TestCase):
    def test_get_blksize_offload_and_extra(self):
        from gpu4pyscf.df import df as df_mod

        dfobj = DF(mol_sph, 'sto3g')
        dfobj.use_gpu_memory = False
        dfobj.build()
        cderi_sparse = dfobj._cderi[cp.cuda.Device().id]
        naux_slice, npairs = cderi_sparse.shape
        nao = dfobj.nao
        extra = 2 * nao * 10
        words_per_aux = nao * nao + extra + 2 * npairs
        target_blk = min(8, naux_slice)
        fake_mem = int(np.ceil((target_blk * words_per_aux + 1) * 8 / 0.75))

        with patch.object(df_mod, 'get_avail_mem', return_value=fake_mem):
            blksize = dfobj.get_blksize(extra=extra, mem_fraction=0.75)
            self.assertEqual(blksize, target_blk)

        too_small = (words_per_aux - 1) * 8
        with patch.object(df_mod, 'get_avail_mem', return_value=too_small):
            with self.assertRaises(MemoryError):
                dfobj.get_blksize(extra=extra, mem_fraction=0.75)

    def test_cholesky_eri_refreshes_mem_avail_after_free(self):
        from gpu4pyscf.df import df as df_mod
        from gpu4pyscf.lib import multi_gpu

        mol_small = pyscf.M(
            atom='O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587',
            basis='def2-svp',
            verbose=0,
        )
        df_ref = DF(mol_small, 'def2-universal-jkfit').build()
        naux = sum(c.shape[0] for c in df_ref._cderi)
        naux_sorted = df_ref.intopt.auxmol.nao
        cderi_npairs = df_ref._cderi[0].shape[1]
        num_devs = multi_gpu.num_devices

        # 1. Small pre-free mem (simulating cached CuPy pool) + large post-free mem -> keeps CDERI on GPU
        calls = iter([1_000_000, 10_000_000_000])
        df_gpu = DF(mol_small, 'def2-universal-jkfit')
        with patch.object(df_mod, 'get_avail_mem', side_effect=lambda *a, **kw: next(calls)):
            df_gpu.build()
        self.assertIsInstance(df_gpu._cderi[0], cp.ndarray)

        # 2. Post-free mem puts cderi between 85% and 95% of word_avail -> offloads to host
        batch_size = cderi_npairs
        post_free_words = int(
            batch_size * naux_sorted + (cderi_npairs * naux) / (0.90 * num_devs)
        )
        calls2 = iter([10_000_000_000, post_free_words * 8])
        df_off = DF(mol_small, 'def2-universal-jkfit')
        with patch.object(df_mod, 'get_avail_mem', side_effect=lambda *a, **kw: next(calls2)):
            df_off.build()
        self.assertIsInstance(df_off._cderi[0], np.ndarray)

    def test_get_jk_tight_memory_all_factor_modes(self):
        from gpu4pyscf.df import df as df_mod

        nao = mol_sph.nao
        rng = np.random.default_rng(7)
        q_mat, _ = np.linalg.qr(rng.standard_normal((nao, nao)))
        q_cp = cp.asarray(q_mat)

        # Mode 0: tagged mo_coeff/mo_occ (n_dm=2, nocc=4)
        mo_coeff = cp.stack([q_cp, cp.roll(q_cp, 1, axis=1)])
        mo_occ = cp.zeros((2, nao))
        mo_occ[:, :4] = 2.0
        dms_m0 = cp.einsum('nik,nk,njk->nij', mo_coeff, mo_occ, mo_coeff)
        dms_m0 = tag_array(dms_m0, mo_coeff=mo_coeff, mo_occ=mo_occ)

        # Mode 1: untagged symmetric full-rank density matrices (n_dm=2, nocc=nao)
        a = cp.asarray(rng.standard_normal((2, nao, nao)))
        dms_m1 = cp.matmul(a, a.swapaxes(-1, -2)) + 0.1 * cp.eye(nao)

        # Mode 2 & 3: asymmetric factor_l / factor_r dimensions (n_dm=3, k=4)
        fl_2d = q_cp[:, :4].copy()
        fr_3d = cp.stack([cp.roll(q_cp, i, axis=1)[:, :4] for i in range(3)])
        dms_m2_arr = cp.matmul(fl_2d[None], fr_3d.swapaxes(-1, -2))
        dms_m2 = tag_array(dms_m2_arr, factor_l=fl_2d, factor_r=fr_3d, symmetrize=0)
        dms_m3_arr = cp.matmul(fr_3d, fl_2d.T)
        dms_m3 = tag_array(dms_m3_arr, factor_l=fr_3d, factor_r=fl_2d, symmetrize=0)

        cases = [
            ('mode0', dms_m0, 1, 4, 1),
            ('mode1', dms_m1, 1, nao, 2),
            ('mode2', dms_m2, 0, 4, 2),
            ('mode3', dms_m3, 0, 4, 2),
        ]

        for on_gpu in (True, False):
            dfobj = DF(mol_sph, 'sto3g')
            dfobj.use_gpu_memory = on_gpu
            dfobj.build()
            npairs = dfobj._cderi[0].shape[1]
            loop_words = nao * nao + (0 if on_gpu else 2 * npairs)

            for name, dms, hermi, nocc, min_k_bufs in cases:
                ref_j, ref_k = dfobj.get_jk(dms, hermi=hermi)
                # Force blksize=4 (< MIN_BLK_SIZE) and dm_batch_size=1 (< n_dm)
                min_words = 4 * (loop_words + min_k_bufs * nao * nocc) + 64
                tight_mem = int(np.ceil(min_words * 8 / 0.75))
                with patch.object(df_mod, 'get_avail_mem', return_value=tight_mem), \
                     patch.object(df_jk, 'get_avail_mem', return_value=tight_mem):
                    vj, vk = dfobj.get_jk(dms, hermi=hermi)
                np.testing.assert_allclose(vj.get(), ref_j.get(), atol=1e-10, rtol=0,
                                           err_msg=f'{name} on_gpu={on_gpu} vj mismatch')
                np.testing.assert_allclose(vk.get(), ref_k.get(), atol=1e-10, rtol=0,
                                           err_msg=f'{name} on_gpu={on_gpu} vk mismatch')

    def test_uks_mix_inside_kernel_get_j_summed(self):
        from gpu4pyscf.dft.uks import UKS

        mol_u = pyscf.M(
            atom='O 0 0 0; O 0 0 1.21',
            basis='def2-svp',
            spin=2,
            verbose=0,
        )
        mf_ref = UKS(mol_u, xc='wB97X').density_fit(auxbasis='def2-universal-jkfit')
        mf_ref.grids.atom_grid = (50, 194)
        mf_ref.conv_tol = 1e-10
        mf_ref.range_separated_mode = 'mix_outside_kernel'
        e_ref = mf_ref.kernel()
        self.assertTrue(mf_ref.converged)

        mf = UKS(mol_u, xc='wB97X').density_fit(auxbasis='def2-universal-jkfit')
        mf.grids.atom_grid = (50, 194)
        mf.conv_tol = 1e-10
        mf.range_separated_mode = 'mix_inside_kernel'

        seen_ndims = []
        orig_get_j = mf.get_j

        def spy_get_j(mol_arg, dm_arg, hermi=1, *args, **kwargs):
            seen_ndims.append(cp.asarray(dm_arg).ndim)
            return orig_get_j(mol_arg, dm_arg, hermi, *args, **kwargs)

        with patch.object(mf, 'get_j', side_effect=spy_get_j):
            e_test = mf.kernel()

        self.assertTrue(mf.converged)
        self.assertTrue(len(seen_ndims) > 0 and all(nd == 2 for nd in seen_ndims))
        self.assertLess(abs(e_test - e_ref), 1e-5)

        dm = mf.make_rdm1()
        vj_sum = df_jk.get_j(mf.with_df, dm[0] + dm[1], hermi=1)
        vj_ab = df_jk.get_j(mf.with_df, dm, hermi=1)
        np.testing.assert_allclose(vj_sum.get(), (vj_ab[0] + vj_ab[1]).get(), atol=1e-10, rtol=0)


if __name__ == "__main__":
    print("Full Tests for DF JK")
    unittest.main()
