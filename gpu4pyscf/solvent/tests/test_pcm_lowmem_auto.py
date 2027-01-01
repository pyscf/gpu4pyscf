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

'''
Tests for lowmem_intermediate_storage = 'auto' in PCM.

The available GPU memory and the construction of the dense PCM matrices are
mocked, so that the tests only check how the lowmem mode is resolved and
how the resolved mode is used by the energy and gradient code.
'''

import io
import unittest
from unittest import mock
import numpy
import cupy
import pyscf
from gpu4pyscf.solvent import pcm

NGRIDS = 8

def setUpModule():
    global mol
    mol = pyscf.M(atom='O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587',
                  basis='sto-3g', verbose=0, output='/dev/null')

def tearDownModule():
    global mol
    mol.stdout.close()
    del mol

def _fake_surface(mol, ng=None, rad=None, surface_discretization_method=None):
    return {
        'grid_coords': cupy.zeros((NGRIDS, 3)),
        'charge_exp': cupy.ones(NGRIDS),
        'gslice_by_atom': [[0, NGRIDS]] + [[NGRIDS, NGRIDS]] * (mol.natm - 1),
    }

def _fake_D_S(surface, with_S=True, with_D=False, stream=None):
    n = surface['grid_coords'].shape[0]
    D = cupy.zeros((n, n)) if with_D else None
    S = cupy.eye(n) if with_S else None
    return D, S

def _fake_F_A(surface):
    n = surface['grid_coords'].shape[0]
    return cupy.ones(n), cupy.ones(n)

def _fake_lu_factor(K, overwrite_a=False, check_finite=True):
    return cupy.asarray(K), cupy.arange(K.shape[0])

class _MockedBuild:
    '''Replace everything in PCM.build() that needs GPU integrals or
    O(ngrids**2) memory. get_D_S and lu_factor record whether the dense path
    was taken.'''
    def __init__(self, avail_mem):
        self.avail_mem = avail_mem
        self.get_D_S = mock.Mock(side_effect=_fake_D_S)
        self.lu_factor = mock.Mock(side_effect=_fake_lu_factor)
        self.get_avail_mem = mock.Mock(side_effect=self._get_avail_mem)

    def _get_avail_mem(self, *args, **kwargs):
        if self.avail_mem is None:
            raise AssertionError('get_avail_mem should not be called')
        return self.avail_mem

    def __enter__(self):
        natm = mol.natm
        fake_gto = mock.MagicMock()
        fake_gto.mole.intor_cross.side_effect = \
                lambda *args, **kwargs: numpy.zeros((natm, NGRIDS))
        self._patches = [
            mock.patch.object(pcm, 'gen_surface', _fake_surface),
            mock.patch.object(pcm, 'get_D_S', self.get_D_S),
            mock.patch.object(pcm, 'get_F_A', _fake_F_A),
            mock.patch.object(pcm, 'lu_factor', self.lu_factor),
            mock.patch.object(pcm, 'get_avail_mem', self.get_avail_mem),
            mock.patch.object(pcm, 'int3c1e', mock.MagicMock()),
            mock.patch.object(pcm, 'gto', fake_gto),
        ]
        for p in self._patches:
            p.start()
        return self

    def __exit__(self, *args):
        for p in reversed(self._patches):
            p.stop()

def _dense_bytes(method):
    return pcm.estimate_dense_intermediate_bytes(method, NGRIDS)

def _make_pcm(method, lowmem):
    pcmobj = pcm.PCM(mol)
    pcmobj.method = method
    pcmobj.lowmem_intermediate_storage = lowmem
    return pcmobj

class _Stop(Exception):
    pass

class _RecordingDict(dict):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.accessed = set()
    def __getitem__(self, key):
        self.accessed.add(key)
        return super().__getitem__(key)

class KnownValues(unittest.TestCase):
    def test_option_validation(self):
        pcmobj = pcm.PCM(mol)
        self.assertIs(pcmobj.lowmem_intermediate_storage, False)
        for val, ref in [(True, True), (False, False), (None, False),
                         (1, True), (0, False), (numpy.bool_(True), True),
                         ('auto', 'auto'), ('AUTO', 'auto'), ('Auto', 'auto')]:
            pcmobj.lowmem_intermediate_storage = val
            self.assertEqual(pcmobj.lowmem_intermediate_storage, ref)
            self.assertIs(type(pcmobj.lowmem_intermediate_storage), type(ref))
        for val in ['yes', 'True', 'lowmem', '', 2, -1, 0.5, [True]]:
            with self.assertRaises(ValueError):
                pcmobj.lowmem_intermediate_storage = val
        self.assertEqual(pcmobj.lowmem_intermediate_storage, 'auto')

    def test_dense_bytes_estimate(self):
        n = 1000
        for method in ['C-PCM', 'CPCM', 'COSMO', 'cosmo']:
            self.assertEqual(pcm.estimate_dense_intermediate_bytes(method, n), 2*n*n*8)
        for method in ['IEF-PCM', 'IEFPCM', 'SS(V)PE']:
            self.assertEqual(pcm.estimate_dense_intermediate_bytes(method, n), 4*n*n*8)

    def test_auto_selects_lowmem_small_memory(self):
        for method in ['C-PCM', 'COSMO', 'IEF-PCM', 'SS(V)PE']:
            with self.subTest(method=method):
                # dense_bytes > 0.5 * avail_mem
                avail_mem = 2 * _dense_bytes(method) - 1
                pcmobj = _make_pcm(method, 'auto')
                with _MockedBuild(avail_mem) as mocked:
                    pcmobj.build()
                self.assertTrue(mocked.get_avail_mem.called)
                self.assertTrue(pcmobj._lowmem_resolved)
                self.assertTrue(pcm._use_lowmem(pcmobj))
                self.assertFalse(mocked.get_D_S.called)
                self.assertFalse(mocked.lu_factor.called)
                self.assertNotIn('K_LU', pcmobj._intermediates)
                self.assertNotIn('S', pcmobj._intermediates)
                self.assertNotIn('D', pcmobj._intermediates)
                self.assertEqual(pcmobj.lowmem_intermediate_storage, 'auto')

    def test_auto_selects_dense_large_memory(self):
        for method in ['C-PCM', 'COSMO', 'IEF-PCM', 'SS(V)PE']:
            with self.subTest(method=method):
                # dense_bytes == 0.5 * avail_mem is still dense
                avail_mem = 2 * _dense_bytes(method)
                pcmobj = _make_pcm(method, 'auto')
                with _MockedBuild(avail_mem) as mocked:
                    pcmobj.build()
                self.assertTrue(mocked.get_avail_mem.called)
                self.assertIs(pcmobj._lowmem_resolved, False)
                self.assertFalse(pcm._use_lowmem(pcmobj))
                self.assertTrue(mocked.get_D_S.called)
                self.assertTrue(mocked.lu_factor.called)
                self.assertIn('K_LU', pcmobj._intermediates)
                if method in ['IEF-PCM', 'SS(V)PE']:
                    self.assertIn('D', pcmobj._intermediates)
                    self.assertIn('S', pcmobj._intermediates)

    def test_explicit_values_preserved(self):
        for method in ['C-PCM', 'IEF-PCM']:
            with self.subTest(method=method, lowmem=True):
                pcmobj = _make_pcm(method, True)
                # Explicit settings never query the GPU memory
                with _MockedBuild(None) as mocked:
                    pcmobj.build()
                self.assertFalse(mocked.get_avail_mem.called)
                self.assertIs(pcmobj.lowmem_intermediate_storage, True)
                self.assertTrue(pcm._use_lowmem(pcmobj))
                self.assertFalse(mocked.get_D_S.called)
                self.assertNotIn('K_LU', pcmobj._intermediates)

            with self.subTest(method=method, lowmem=False):
                pcmobj = _make_pcm(method, False)
                with _MockedBuild(None) as mocked:
                    pcmobj.build()
                self.assertFalse(mocked.get_avail_mem.called)
                self.assertIs(pcmobj.lowmem_intermediate_storage, False)
                self.assertFalse(pcm._use_lowmem(pcmobj))
                self.assertTrue(mocked.get_D_S.called)
                self.assertIn('K_LU', pcmobj._intermediates)

    def test_default_is_dense(self):
        pcmobj = pcm.PCM(mol)
        self.assertIs(pcmobj.lowmem_intermediate_storage, False)
        with _MockedBuild(None) as mocked:
            pcmobj.build()
        self.assertFalse(mocked.get_avail_mem.called)
        self.assertIn('K_LU', pcmobj._intermediates)

    def test_reset_clears_resolution(self):
        pcmobj = _make_pcm('C-PCM', 'auto')
        with _MockedBuild(1) as mocked:
            pcmobj.build()
            self.assertTrue(pcmobj._lowmem_resolved)
            pcmobj.reset()
            self.assertIsNone(pcmobj._lowmem_resolved)
            mocked.avail_mem = 10**15
            pcmobj.build()
        self.assertIs(pcmobj._lowmem_resolved, False)
        self.assertIn('K_LU', pcmobj._intermediates)

    def test_use_lowmem_builds_when_unresolved(self):
        pcmobj = _make_pcm('C-PCM', 'auto')
        self.assertIsNone(pcmobj._lowmem_resolved)
        with _MockedBuild(1):
            self.assertTrue(pcm._use_lowmem(pcmobj))
        self.assertTrue(pcmobj._lowmem_resolved)

    def test_auto_logs_lowmem(self):
        pcmobj = _make_pcm('IEF-PCM', 'auto')
        pcmobj.verbose = 4
        pcmobj.stdout = io.StringIO()
        pcmobj.dump_flags()
        self.assertIn('lowmem_intermediate_storage = auto', pcmobj.stdout.getvalue())
        with _MockedBuild(1):
            pcmobj.build()
        log = pcmobj.stdout.getvalue()
        self.assertIn('Switching to lowmem PCM mode', log)

        pcmobj.stdout = io.StringIO()
        pcmobj.dump_flags()
        log = pcmobj.stdout.getvalue()
        self.assertIn('resolved to True', log)
        self.assertIn('running in lowmem PCM mode', log)

        pcmobj = _make_pcm('IEF-PCM', 'auto')
        pcmobj.verbose = 4
        pcmobj.stdout = io.StringIO()
        with _MockedBuild(10**15):
            pcmobj.build()
        self.assertNotIn('Switching to lowmem', pcmobj.stdout.getvalue())
        pcmobj.dump_flags()
        self.assertNotIn('running in lowmem PCM mode', pcmobj.stdout.getvalue())

    def test_get_vind_consistent_with_build(self):
        nao = mol.nao
        for avail_mem, lowmem in [(1, True), (10**15, False)]:
            with self.subTest(lowmem=lowmem):
                pcmobj = _make_pcm('C-PCM', 'auto')
                v = cupy.arange(1., NGRIDS+1).reshape(1, NGRIDS)
                pcmobj._get_vgrids = lambda dms, with_nuc=False: v
                pcmobj._get_vmat = lambda q: cupy.zeros((q.shape[0], nao, nao))
                solve_S = mock.Mock(side_effect=lambda surface, b, conv_tol: b)
                lu_solve = mock.Mock(side_effect=lambda lu, b, **kwargs: b)
                with _MockedBuild(avail_mem), \
                        mock.patch.object(pcm, 'left_solve_S', solve_S), \
                        mock.patch.object(pcm, 'lu_solve', lu_solve):
                    pcmobj.build()
                    self.assertEqual(pcmobj._lowmem_resolved, lowmem)
                    pcmobj._get_vind(cupy.zeros((nao, nao)))
                self.assertEqual(pcmobj._lowmem_resolved, lowmem)
                self.assertEqual(solve_S.called, lowmem)
                self.assertEqual(lu_solve.called, not lowmem)

    def test_left_multiply_R_consistent_with_build(self):
        for avail_mem, lowmem in [(1, True), (10**15, False)]:
            with self.subTest(lowmem=lowmem):
                pcmobj = _make_pcm('IEF-PCM', 'auto')
                multiply_D = mock.Mock(side_effect=lambda surface, x, transpose=False: x)
                with _MockedBuild(avail_mem), \
                        mock.patch.object(pcm, 'left_multiply_D', multiply_D):
                    pcmobj.build()
                    x = cupy.ones((NGRIDS, 1))
                    pcmobj.left_multiply_R(x)
                    pcmobj.left_multiply_R(x, R_transpose=True)
                self.assertEqual(multiply_D.called, lowmem)

    def test_grad_solver_consistent_with_build(self):
        from gpu4pyscf.solvent.grad import pcm as pcm_grad
        nao = mol.nao
        for avail_mem, lowmem in [(1, True), (10**15, False)]:
            with self.subTest(lowmem=lowmem):
                pcmobj = _make_pcm('IEF-PCM', 'auto')
                with _MockedBuild(avail_mem):
                    pcmobj.build()
                self.assertEqual(pcmobj._lowmem_resolved, lowmem)
                intermediates = _RecordingDict(pcmobj._intermediates)
                intermediates['v_grids'] = cupy.ones(NGRIDS)
                intermediates['q'] = cupy.ones(NGRIDS)
                pcmobj._intermediates = intermediates
                pcmobj._get_vind = mock.Mock()
                # Stop grad_solver after it has decided which intermediates to use
                pcmobj.left_solve_K = mock.Mock(side_effect=_Stop)
                with self.assertRaises(_Stop):
                    pcm_grad.grad_solver(pcmobj, cupy.zeros((nao, nao)))
                dense_keys = {'D', 'S'}
                if lowmem:
                    self.assertFalse(dense_keys & intermediates.accessed)
                else:
                    self.assertEqual(dense_keys & intermediates.accessed, dense_keys)

    def test_auto_zero_avail_mem_selects_lowmem(self):
        for method in ['C-PCM', 'IEF-PCM', 'SS(V)PE']:
            with self.subTest(method=method):
                pcmobj = _make_pcm(method, 'auto')
                with _MockedBuild(0) as mocked:
                    pcmobj.build()
                self.assertGreater(pcmobj.surface['grid_coords'].shape[0], 0)
                self.assertTrue(mocked.get_avail_mem.called)
                self.assertIs(pcmobj._lowmem_resolved, True)
                self.assertFalse(mocked.get_D_S.called)
                self.assertNotIn('K_LU', pcmobj._intermediates)

    def test_reassign_auto_to_false(self):
        # 'auto' resolved to lowmem, then the user switches to dense mode
        # (e.g. after the IEF-PCM Hessian raised NotImplementedError).
        pcmobj = _make_pcm('IEF-PCM', 'auto')
        with _MockedBuild(1):
            pcmobj.build()
        self.assertIs(pcmobj._lowmem_resolved, True)
        self.assertNotIn('K_LU', pcmobj._intermediates)

        pcmobj.lowmem_intermediate_storage = False
        self.assertIsNone(pcmobj._intermediates)
        self.assertIsNone(pcmobj._lowmem_resolved)
        self.assertIsNone(pcmobj.surface)
        self.assertFalse(pcm._use_lowmem(pcmobj))
        from gpu4pyscf.solvent.hessian import pcm as pcm_hess
        pcm_hess._check_lowmem_support(pcmobj)

        with _MockedBuild(None) as mocked:
            pcmobj.build()
        self.assertFalse(mocked.get_avail_mem.called)
        self.assertTrue(mocked.lu_factor.called)
        self.assertIs(pcmobj._lowmem_resolved, False)
        for key in ['K_LU', 'K_LU_pivot', 'S', 'D', 'A']:
            self.assertIn(key, pcmobj._intermediates)

    def test_reassign_false_to_auto(self):
        pcmobj = _make_pcm('C-PCM', False)
        with _MockedBuild(None):
            pcmobj.build()
        self.assertIs(pcmobj._lowmem_resolved, False)
        self.assertIn('K_LU', pcmobj._intermediates)

        pcmobj.lowmem_intermediate_storage = 'auto'
        self.assertIsNone(pcmobj._intermediates)
        self.assertIsNone(pcmobj._lowmem_resolved)
        # The stale dense decision must not be reused: 'auto' re-evaluates
        with _MockedBuild(1) as mocked:
            self.assertTrue(pcm._use_lowmem(pcmobj))
        self.assertTrue(mocked.get_avail_mem.called)
        self.assertFalse(mocked.lu_factor.called)
        self.assertIs(pcmobj._lowmem_resolved, True)
        self.assertNotIn('K_LU', pcmobj._intermediates)

    def test_reassign_true_to_auto(self):
        pcmobj = _make_pcm('IEF-PCM', True)
        with _MockedBuild(None):
            pcmobj.build()
        self.assertIs(pcmobj._lowmem_resolved, True)
        self.assertNotIn('K_LU', pcmobj._intermediates)

        pcmobj.lowmem_intermediate_storage = 'auto'
        self.assertIsNone(pcmobj._intermediates)
        self.assertIsNone(pcmobj._lowmem_resolved)
        with _MockedBuild(10**15) as mocked:
            pcmobj.build()
        self.assertTrue(mocked.get_avail_mem.called)
        self.assertTrue(mocked.lu_factor.called)
        self.assertIs(pcmobj._lowmem_resolved, False)
        self.assertFalse(pcm._use_lowmem(pcmobj))
        self.assertIn('K_LU', pcmobj._intermediates)

    def test_reassign_same_value_keeps_intermediates(self):
        for lowmem, same in [('auto', 'AUTO'), (False, 0), (True, 1)]:
            with self.subTest(lowmem=lowmem):
                pcmobj = _make_pcm('C-PCM', lowmem)
                with _MockedBuild(1):
                    pcmobj.build()
                intermediates = pcmobj._intermediates
                resolved = pcmobj._lowmem_resolved
                pcmobj.lowmem_intermediate_storage = same
                self.assertIs(pcmobj._intermediates, intermediates)
                self.assertIs(pcmobj._lowmem_resolved, resolved)

    def test_hessian_lowmem_check(self):
        from gpu4pyscf.solvent.hessian import pcm as pcm_hess
        for method, lowmem, avail_mem, raises in [
                ('IEF-PCM', 'auto', 1, True),
                ('IEF-PCM', 'auto', 10**15, False),
                ('IEF-PCM', True, None, True),
                ('SS(V)PE', 'auto', 1, True),
                ('SS(V)PE', 'auto', 10**15, False),
                ('SS(V)PE', True, None, True),
                ('SS(V)PE', False, None, False),
                ('C-PCM', 'auto', 1, False),
                ('COSMO', True, None, False)]:
            with self.subTest(method=method, lowmem=lowmem, avail_mem=avail_mem):
                pcmobj = _make_pcm(method, lowmem)
                with _MockedBuild(avail_mem):
                    pcmobj.build()
                if raises:
                    with self.assertRaises(NotImplementedError):
                        pcm_hess._check_lowmem_support(pcmobj)
                else:
                    pcm_hess._check_lowmem_support(pcmobj)

    def test_hessian_grad_vmat_fails_fast(self):
        # analytical_grad_vmat must raise before any integrals are computed
        from gpu4pyscf.solvent.hessian import pcm as pcm_hess
        nao = mol.nao
        for method in ['IEF-PCM', 'SS(V)PE']:
            with self.subTest(method=method):
                pcmobj = _make_pcm(method, 'auto')
                with _MockedBuild(1):
                    pcmobj.build()
                pcmobj._get_vind = mock.Mock()
                dm = cupy.zeros((nao, nao))
                mo_coeff = cupy.eye(nao)
                mo_occ = cupy.zeros(nao)
                with self.assertRaises(NotImplementedError):
                    pcm_hess.analytical_grad_vmat(pcmobj, dm, mo_coeff, mo_occ)
                self.assertFalse(pcmobj._get_vind.called)

    def test_tdscf_get_ab_lowmem(self):
        # Needs the real SCF/TDSCF code and a GPU; skipped in mocked environments.
        import types
        try:
            from gpu4pyscf.tdscf import rhf as td_rhf
        except ImportError:
            self.skipTest('gpu4pyscf.tdscf not available')
        if not isinstance(getattr(td_rhf, 'get_ab', None), types.FunctionType):
            self.skipTest('gpu4pyscf.tdscf not available')
        for method, lowmem in [('C-PCM', True), ('IEF-PCM', 'auto')]:
            with self.subTest(method=method, lowmem=lowmem):
                mf = mol.RHF().PCM().to_gpu()
                mf.with_solvent.method = method
                mf.with_solvent.lowmem_intermediate_storage = lowmem
                with mock.patch.object(pcm, 'get_avail_mem', lambda *a, **k: 0):
                    mf.run(conv_tol=1e-8)
                    self.assertTrue(pcm._use_lowmem(mf.with_solvent))
                    td = mf.TDA(equilibrium_solvation=True)
                    with self.assertRaises(NotImplementedError):
                        td.get_ab()

if __name__ == "__main__":
    print("Tests for PCM lowmem_intermediate_storage = 'auto'")
    unittest.main()
