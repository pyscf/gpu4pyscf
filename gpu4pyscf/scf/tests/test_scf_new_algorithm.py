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
#
# Author: Jiashu Liang <jsliang25@gmail.com>
#

"""Core unit and E2E tests for DIIS hooks, ODIIS, SSSCF_FAST, and SSSCF."""

import functools
import gc
import importlib
import os
import subprocess
import sys
import tempfile
import unittest
import weakref
from types import SimpleNamespace

import cupy as cp
import numpy as np
from pyscf import gto
from pyscf.data.nist import HARTREE2EV

from gpu4pyscf import dft, scf
from gpu4pyscf.lib.cupy_helper import tag_array
from gpu4pyscf.lib.diis import DIIS as LibDIIS
from gpu4pyscf.scf import diis as diis_mod
from gpu4pyscf.scf import hf as hf_mod

ssscf_fast_mod = importlib.import_module('gpu4pyscf.scf.ssscf_fast')
ssscf_mod = importlib.import_module('gpu4pyscf.scf.ssscf')


class TestDIISAndHFHooks(unittest.TestCase):
    """Behavior-level contract tests for lib/diis.py, scf/diis.py, and hf.py hooks."""

    def test_public_diis_precision_mixed_complex_and_incore_contracts(self):
        # 1) float32 CDIIS accumulates Gram in float64 without losing 2^-16 orthogonal term.
        cd_f32 = diis_mod.CDIIS()
        s_f32 = cp.eye(4, dtype=cp.float32)
        cd_f32.Corth = cp.eye(4, dtype=cp.float32)
        d_f32 = cp.diag(cp.array([1.0, 0.0, 0.0, 0.0], dtype=cp.float32))
        f_list = []
        for a1, a2, a3 in ((64.0, 2.0 ** -8, 0.0), (-64.0, 2.0 ** -8, 0.0), (0.0, 0.0, 2.0 ** -10)):
            fk = cp.zeros((4, 4), dtype=cp.float32)
            fk[0, 1] = fk[1, 0] = a1
            fk[0, 2] = fk[2, 0] = a2
            fk[0, 3] = fk[3, 0] = a3
            f_list.append(fk)
            out_f32 = cd_f32.update(s_f32, d_f32, fk)
        self.assertEqual(out_f32.dtype, cp.float32)
        self.assertTrue(bool(cp.all(cp.isfinite(out_f32))))
        comm = float(np.linalg.norm(cp.asnumpy(d_f32 @ out_f32 - out_f32 @ d_f32)))
        single = float(np.linalg.norm(cp.asnumpy(d_f32 @ f_list[-1] - f_list[-1] @ d_f32)))
        self.assertLessEqual(comm, single * (1.0 + 1e-6))

        # 2) Mixed complex/real error history preserves Gram imaginary part in both orders.
        E_mx = np.array([[1.0 + 2.0j, 2.0]], dtype=np.complex128)
        for seq in (
            (np.array([1.0 + 2.0j], dtype=np.complex64), np.array([2.0], dtype=np.float32)),
            (np.array([2.0], dtype=np.float32), np.array([1.0 + 2.0j], dtype=np.complex64)),
        ):
            d_mx = LibDIIS(incore=True)
            d_mx.space = 2
            for j, ej in enumerate(seq):
                w = cp.asnumpy(d_mx.update(cp.asarray(np.eye(2, dtype=np.complex128)[j]), xerr=cp.asarray(ej)))
            E_ord = E_mx[:, [0, 1]] if np.iscomplexobj(seq[0]) else E_mx[:, [1, 0]]
            self.assertLess(float(np.linalg.norm(E_ord @ w)), 1e-12)

        # 3) Real-then-complex Fock under incore=False promotes accumulator cleanly.
        d_rc = LibDIIS(incore=False)
        d_rc.space = 2
        d_rc.update(np.array([1.0, 0.0], dtype=np.float64), xerr=np.array([1.0, 0.0], dtype=np.float64))
        out_rc = d_rc.update(np.array([0.0, 1.0j], dtype=np.complex128), xerr=np.array([0.0, 1.0], dtype=np.float64))
        self.assertTrue(np.iscomplexobj(cp.asnumpy(out_rc)))
        self.assertAlmostEqual(float(np.imag(cp.asnumpy(out_rc)[1])), 0.5, places=12)
        cd_mc = diis_mod.CDIIS()
        cd_mc.real_coeff = False
        cd_mc.Corth = 1j * cp.eye(3, dtype=cp.complex128)
        f_mc = cd_mc.update(cp.eye(3), cp.diag(cp.array([2.0, 0.0, 0.0])), cp.diag(cp.array([0.1, 1.0, 2.0])))
        self.assertTrue(f_mc.flags.c_contiguous and f_mc.dtype == np.float64)

        # 4) Auto-error mode shares private xprev, advances _xprev during min_space > 1 warmup,
        #    preserves full ring window on wrap + space growth, and promotes integer/f32 terms cleanly.
        d_ae = LibDIIS(incore=True)
        x0 = cp.array([1.0, 2.0, 3.0], dtype=cp.float64)
        out0 = d_ae.update(x0)
        self.assertIs(d_ae._xprev, d_ae._buffer['xprev'])
        x0[:] = -99.0
        out0[:] = -88.0
        np.testing.assert_allclose(d_ae._xprev.get(), [1.0, 2.0, 3.0], atol=1e-14)

        d_ms = LibDIIS(incore=False)
        d_ms.min_space = 2
        for xv in (1.0, 0.5):
            arr_ms = np.array([xv])
            d_ms.update(arr_ms)
            arr_ms[:] = 99.0
        self.assertAlmostEqual(float(cp.asnumpy(d_ms.update(np.array([0.25])))[0]), 0.0, places=12)

        d_rg = LibDIIS(incore=False)
        d_rg.space = 3
        for k_rg in range(1, 5):
            e_rg = np.zeros(8)
            e_rg[k_rg] = 1.0
            d_rg.update(np.array([float(k_rg)]), xerr=e_rg)
        d_rg.space = 4
        for k_rg in (5, 6):
            e_rg = np.zeros(8)
            e_rg[k_rg] = 1.0
            out_rg = d_rg.update(np.array([float(k_rg)]), xerr=e_rg)
        self.assertEqual(d_rg.get_num_vec(), 4)
        self.assertAlmostEqual(float(cp.asnumpy(out_rg)[0]), 4.5, places=12)

        d_int = LibDIIS(incore=False)
        d_int.update(np.array([1]), xerr=np.array([1.0, 0.0]))
        self.assertAlmostEqual(float(cp.asnumpy(d_int.update(np.array([2]), xerr=np.array([0.0, 1.0])))[0]), 1.5, places=12)
        d_f32_w = LibDIIS(incore=False)
        d_f32_w.update(np.array([1.0], dtype=np.float32), xerr=np.array([1.0, 3.0 * 2.0 ** -23]))
        out_f32_w = d_f32_w.update(np.array([0.0], dtype=np.float32), xerr=np.array([1.0, -33.0 * 2.0 ** -23]))
        self.assertAlmostEqual(float(cp.asnumpy(out_f32_w)[0]), float(np.float32(11.0 / 12.0)), places=6)

        # 5) CDIIS subclasses overriding push_err_vec / push_vec are honored.
        pushed = []

        class _SubCDIIS(diis_mod.CDIIS):
            def push_err_vec(self, xerr):
                pushed.append(('e', int(xerr.size)))
                return super().push_err_vec(xerr)

            def push_vec(self, x):
                pushed.append(('x', int(x.size)))
                return super().push_vec(x)

        sub_cd = _SubCDIIS()
        sub_cd.Corth = cp.eye(3)
        sub_cd.update(cp.eye(3), cp.diag(cp.array([1.0, 0.0, 0.0])), cp.eye(3))
        self.assertEqual(pushed, [('e', 6), ('x', 6)])

        # 6) Base-class @wraps decorators on LibDIIS.update / push_vec / push_err_vec are all honored.
        base_pushed = []
        orig_up, orig_pe, orig_pv = LibDIIS.update, LibDIIS.push_err_vec, LibDIIS.push_vec
        LibDIIS.update = functools.wraps(orig_up)(lambda s, x, xerr=None: (base_pushed.append('u') or orig_up(s, x, xerr=xerr)))
        LibDIIS.push_err_vec = functools.wraps(orig_pe)(lambda s, e: (base_pushed.append('e') or orig_pe(s, e)))
        LibDIIS.push_vec = functools.wraps(orig_pv)(lambda s, x: (base_pushed.append('x') or orig_pv(s, x)))
        try:
            cd_bw = diis_mod.CDIIS()
            cd_bw.Corth = cp.eye(3)
            cd_bw.update(cp.eye(3), cp.diag(cp.array([1.0, 0.0, 0.0])), cp.eye(3))
        finally:
            LibDIIS.update, LibDIIS.push_err_vec, LibDIIS.push_vec = orig_up, orig_pe, orig_pv
        self.assertEqual(base_pushed, ['u', 'e', 'x'])

    def test_corth_gauge_guards_and_hook_ownership(self):
        # 1) Auto-generated Corth registers _corth_ref; in-place edits and tiny rotations reset history.
        s = cp.eye(2, dtype=cp.float64)
        dm = cp.diag(cp.array([2.0, 0.0], dtype=cp.float64))
        f1 = cp.array([[0.0, 0.3], [0.3, 1.0]], dtype=cp.float64)
        f2 = cp.array([[0.0, 0.1], [0.1, 1.0]], dtype=cp.float64)
        cd = diis_mod.CDIIS()
        cd.incore = True
        cd.update(s, dm, f1)
        self.assertIsNotNone(cd._corth_ref)
        cd.Corth[:, 0] *= -1.0
        cd.update(s, dm, f2)
        self.assertEqual(cd._last_slots, [0])

        th = 4e-6
        cd_rot = diis_mod.CDIIS()
        cd_rot.incore = False
        cd_rot.Corth = cp.eye(2, dtype=cp.float64)
        cd_rot.update(s, dm, f1)
        self.assertIsInstance(cd_rot._corth_ref, np.ndarray)
        cd_rot.Corth = cp.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]], dtype=cp.float64)
        cd_rot.update(s, dm, f2)
        self.assertEqual(cd_rot._last_slots, [0])

        # 2) _can_own_diis_corth checks native get_fock identity & rejects @wraps overrides / hooks;
        #    _needs_fock_last preserves fock_last for callback and check_convergence.
        mol = gto.M(atom='H 0 0 0; H 0 0 0.74', basis='sto-3g', verbose=0)
        mf = scf.RHF(mol)
        self.assertTrue(hf_mod._can_own_diis_corth(mf, diis_mod.CDIIS()))
        self.assertFalse(hf_mod._needs_fock_last(mf, diis_mod.CDIIS()))
        self.assertFalse(hf_mod._needs_fock_last(mf, diis_mod.ODIIS()))
        cd_dmp, od_dmp = diis_mod.CDIIS(), diis_mod.ODIIS()
        cd_dmp.damp = od_dmp.damp = 0.2
        self.assertTrue(hf_mod._needs_fock_last(mf, cd_dmp))
        self.assertFalse(hf_mod._needs_fock_last(mf, od_dmp))
        self.assertTrue(hf_mod._needs_fock_last(mf, diis_mod.CDIIS(), callback=lambda env: None))

        mf_cc = scf.RHF(mol)
        mf_cc.check_convergence = lambda env: False
        self.assertFalse(hf_mod._can_own_diis_corth(mf_cc, diis_mod.CDIIS()))
        self.assertTrue(hf_mod._needs_fock_last(mf_cc, diis_mod.CDIIS()))

        class _WrappedGetFockMF(scf.hf.RHF):
            @functools.wraps(hf_mod.get_fock)
            def get_fock(self, *a, **kw):
                return hf_mod.get_fock(self, *a, **kw)

        self.assertFalse(hf_mod._can_own_diis_corth(_WrappedGetFockMF(mol), diis_mod.CDIIS()))

        class _CustomEigMF(scf.hf.RHF):
            def eig(self, h, s, x=None):
                return super().eig(h, s, x=x)

        self.assertFalse(hf_mod._can_own_diis_corth(_CustomEigMF(mol), diis_mod.CDIIS()))

        # 3) Explicit caller-supplied subspace Corth on external mf.diis is preserved across kernel().
        mol_sub = gto.M(atom='H 0 0 0; H 0 0 0.74', basis='6-31g', verbose=0)
        mf_sub = scf.RHF(mol_sub)
        mf_sub.chkfile = None
        x_sub = mf_sub.check_linear_dependency(mf_sub.get_ovlp())[:, 1:]
        ext_sub = diis_mod.CDIIS()
        ext_sub.Corth = x_sub
        mf_sub.diis = ext_sub
        mf_sub.kernel()
        self.assertEqual(ext_sub.Corth.shape, x_sub.shape)
        self.assertTrue(mf_sub.converged)
        mol_sub2 = gto.M(atom='H 0 0 0; H 0 0 1.25', basis='6-31g', verbose=0)
        mf_sub2 = scf.RHF(mol_sub2)
        mf_sub2.chkfile = None
        mf_sub2.diis = ext_sub
        mf_sub2.kernel()
        self.assertEqual(ext_sub.Corth.shape, (mol_sub2.nao, mol_sub2.nao))
        self.assertTrue(mf_sub2.converged)
        s_3d = cp.stack([cp.eye(2), 2.0 * cp.eye(2), cp.eye(2)], axis=0)
        x_rag = [cp.eye(2)[:, :1], (1.0 / np.sqrt(2.0)) * cp.eye(2), cp.eye(2)]
        ext_3d = diis_mod.CDIIS()
        ext_3d.Corth = hf_mod.stack_with_padding(x_rag)
        hf_mod._refresh_diis_corth(ext_3d, x_rag, s_3d)
        self.assertIsNone(getattr(ext_3d, '_driver_corth_obj', None))

        # Tight S-orthonormal check rejects 1e-2 drift in float32 large-nmo & NaN k-points;
        # external/callback Corth mutations cannot corrupt driver x_orth.
        s_f32_bad = cp.eye(64, dtype=cp.float32)
        s_f32_bad[0, 1] = s_f32_bad[1, 0] = np.float32(0.01)
        self.assertFalse(hf_mod._is_s_orthonormal_corth(cp.eye(64, dtype=cp.float32), s_f32_bad))
        c_nan_3d = cp.stack([cp.eye(2), cp.full((2, 2), np.nan)], axis=0)
        self.assertFalse(hf_mod._is_s_orthonormal_corth(c_nan_3d, cp.stack([cp.eye(2), cp.eye(2)], axis=0)))
        mf_mut = scf.RHF(mol)
        mf_mut.chkfile = None
        ext_mut = diis_mod.CDIIS()
        mf_mut.diis = ext_mut
        mf_mut.callback = lambda env: env['mf_diis'].Corth.__imul__(10.0)
        mf_mut.kernel()
        s_mut = mf_mut.get_ovlp()
        self.assertLess(float(cp.max(cp.abs(mf_mut.mo_coeff.T @ s_mut @ mf_mut.mo_coeff - cp.eye(mol.nao)))), 1e-12)

        # Both warmup and saddle escape restart the internal ODIIS trajectory.
        x_orth = mf_mut.check_linear_dependency(s_mut)
        for driver, share in ((mf, True), (mf_mut, False)):
            od, owned = ssscf_fast_mod._init_hybrid_diis(driver, 4, x_orth, 0.0, s_mut)
            ssscf_fast_mod._reset_hybrid_diis(od, owned, x_orth, -1.0)
            if share:
                self.assertIs(od.Corth, x_orth)
                self.assertIs(od._corth_obj, x_orth)
            else:
                od.Corth *= 10.0
                self.assertTrue(hf_mod._is_s_orthonormal_corth(x_orth, s_mut))

    def test_hf_diis_update_dispatch_and_config_space(self):
        mol = gto.M(atom='H 0 0 0; H 0 0 0.74', basis='sto-3g', verbose=0)
        mf = scf.RHF(mol)
        x = cp.eye(2)
        sentinel = object()

        class _ThreeArg:
            def update(self, s, d, f):
                return f

        class _KwOnlyFPrev:
            def update(self, s, d, f, *, f_prev=None):
                return (f, f_prev)

        class _Pos4FPrev:
            def update(self, s, d, f, f_prev=None):
                return (f, f_prev)

        def _trans_named3(fn):
            @functools.wraps(fn)
            def _w(self, s, d, f, *a, **kw):
                return fn(self, s, d, f, *a, **kw)
            return _w

        def _trans_named6(fn):
            @functools.wraps(fn)
            def _w(self, s, d, f, mf=None, h=None, v=None, **kw):
                return fn(self, s, d, f, mf, h, v, **kw)
            return _w

        class _SingleWrap3:
            @_trans_named3
            def update(self, s, d, f):
                return f

        class _SingleWrap6:
            @_trans_named6
            def update(self, s, d, f, mf, h, v):
                return (f, mf)

        class _SingleWrap6FPrev:
            @functools.wraps(_SingleWrap6.update.__wrapped__)
            def update(self, s, d, f, *args, f_prev=None, **kw):
                return (_SingleWrap6.update.__wrapped__(self, s, d, f, *args, **kw), f_prev)

        class _SingleWrap6KwMF:
            @functools.wraps(_SingleWrap6.update.__wrapped__)
            def update(self, s, d, f, *args, mf=None, f_prev=None, **kw):
                ctx = mf if mf is not None else args[0]
                return ((_SingleWrap6.update.__wrapped__(self, s, d, f, *args, **kw)[0], ctx), f_prev)

        class _SingleWrap3FPrev:
            @functools.wraps(_ThreeArg.update)
            def update(self, s, d, f, *args, f_prev=None, **kw):
                return (_ThreeArg.update(self, s, d, f, *args, **kw), f_prev)

        class _Adapter6VarPos:
            @functools.wraps(_ThreeArg.update)
            def update(self, s, d, f, mf, h1e, vhf, *args):
                return (f, mf, h1e, vhf)

        class _RaisesInside:
            def __init__(self):
                self.calls = 0

            def update(self, s, d, f, mf=None, h1e=None, vhf=None, f_prev=None):
                self.calls += 1
                raise TypeError('internal bug')

        self.assertIs(hf_mod._call_diis_update(_ThreeArg(), x, x, x, mf, x, x, sentinel), x)
        self.assertEqual(hf_mod._call_diis_update(_KwOnlyFPrev(), x, x, x, mf, x, x, sentinel), (x, sentinel))
        self.assertEqual(hf_mod._call_diis_update(_Pos4FPrev(), x, x, x, mf, x, x, sentinel), (x, sentinel))
        self.assertIs(hf_mod._call_diis_update(_SingleWrap3(), x, x, x, mf, x, x, sentinel, oda_dm=x), x)
        self.assertEqual(hf_mod._call_diis_update(_SingleWrap6(), x, x, x, mf, x, x, sentinel, oda_dm=x), (x, mf))
        self.assertEqual(
            hf_mod._call_diis_update(_SingleWrap6FPrev(), x, x, x, mf, x, x, sentinel, oda_dm=x),
            ((x, mf), sentinel),
        )
        self.assertEqual(
            hf_mod._call_diis_update(_SingleWrap6KwMF(), x, x, x, mf, x, x, sentinel, oda_dm=x),
            ((x, mf), sentinel),
        )
        self.assertEqual(hf_mod._call_diis_update(_SingleWrap3FPrev(), x, x, x, mf, x, x, sentinel), (x, sentinel))
        self.assertEqual(hf_mod._call_diis_update(_Adapter6VarPos(), x, x, x, mf, x, x, sentinel), (x, mf, x, x))

        d_err = _RaisesInside()
        with self.assertRaisesRegex(TypeError, 'internal bug'):
            hf_mod._call_diis_update(d_err, x, x, x, mf, x, x, sentinel)
        self.assertEqual(d_err.calls, 1)

        orig_base_sp = hf_mod.SCF.diis_space
        try:
            hf_mod.SCF.diis_space = 3
            self.assertTrue(hf_mod._has_custom_diis_space(scf.RHF(mol)))
            self.assertEqual(scf.ssscf_fast(scf.RHF(mol)).diis_space, 3)
        finally:
            hf_mod.SCF.diis_space = orig_base_sp

        # PYSCF_CONFIG_FILE scf_hf_SCF_diis_space overrides ODIIS default_space.
        with tempfile.NamedTemporaryFile('w', suffix='.py', delete=False) as tf:
            tf.write('scf_hf_SCF_diis_space = 9\n')
            cfg_path = tf.name
        try:
            env = dict(os.environ, PYSCF_CONFIG_FILE=cfg_path)
            out = subprocess.check_output(
                [sys.executable, '-c',
                 'from pyscf import gto; from gpu4pyscf import scf; '
                 'm = gto.M(atom="H 0 0 0; H 0 0 0.74", basis="sto-3g", verbose=0); '
                 'print(scf.ssscf_fast(scf.RHF(m)).diis_space)'],
                env=env, text=True,
            ).strip()
            self.assertEqual(int(out), 9)
        finally:
            os.unlink(cfg_path)


class TestAlgorithmPrimitives(unittest.TestCase):
    """Focused unit tests for Gram-sinc rotation, host offload aliasing, validation, and CD probe."""

    def test_gram_sinc_and_best_state_offload_alias(self):
        # 1) Gram-sinc min(nocc, nvir) rotation preserves complex S-orthonormality when nocc >> nvir.
        rng = np.random.default_rng(7)
        q, _ = np.linalg.qr(rng.standard_normal((16, 16)) + 1j * rng.standard_normal((16, 16)))
        c_gpu = cp.asarray(q)
        k_vo = cp.asarray((rng.standard_normal((1, 15)) + 1j * rng.standard_normal((1, 15))) * 0.2)
        c_rot = ssscf_fast_mod._gram_sinc_rotate_contiguous_gpu(c_gpu, 15, k_vo)
        self.assertLess(float(cp.max(cp.abs(c_rot.conj().T @ c_rot - cp.eye(16)))), 1e-13)
        c_sub = ssscf_fast_mod.apply_unitary_mo_rotation_gpu(
            cp.eye(4), [(0, np.array([0]), np.array([1]), cp.array([[0.3]]))], 0.5
        )
        self.assertEqual(c_sub.shape, (4, 4))
        np.testing.assert_allclose(cp.asnumpy(c_sub[:, 2:]), np.eye(4)[:, 2:], atol=1e-14)

        # 2) best_state host offload releases GPU refs and preserves v_solvent is ws.v alias & fixed matrices.
        fixed_s = cp.eye(2)
        ws_v_orig = cp.eye(2) * 2.0
        ws_q_orig = cp.asarray([1.0, -1.0])
        ws = SimpleNamespace(e=cp.asarray(-0.25), v=ws_v_orig, e_cds=None, _intermediates={'S': fixed_s, 'q': ws_q_orig})
        mf_solv = SimpleNamespace(scf_summary={}, with_solvent=ws)
        bs_gpu = ssscf_fast_mod._snapshot_best_state(
            mf_solv, cp.eye(2), cp.zeros(2), cp.zeros(2), cp.eye(2),
            tag_array(cp.eye(2), v_solvent=ws_v_orig), 0.0, to_host=False,
        )
        self.assertIs(bs_gpu[4].v_solvent, bs_gpu[6]['ws_v'])
        ref_v = weakref.ref(bs_gpu[6]['ws_v'])
        ref_q = weakref.ref(bs_gpu[6]['ws_inter']['q'])
        bs_host = ssscf_fast_mod._offload_best_state_to_host(bs_gpu)
        del bs_gpu
        gc.collect()
        self.assertIsNone(ref_v())
        self.assertIsNone(ref_q())
        self.assertIs(bs_host[4][2]['v_solvent'], bs_host[6]['ws_v'])
        self.assertIs(bs_host[6]['ws_inter']['S'], fixed_s)
        ws.v = cp.zeros((2, 2))
        ws._intermediates['q'] = cp.zeros(2)
        _, _, _, _, vhf_r, _ = ssscf_fast_mod._restore_best_state(mf_solv, bs_host)
        self.assertIs(vhf_r.v_solvent, ws.v)
        self.assertAlmostEqual(float(cp.max(cp.abs(ws.v - ws_v_orig))), 0.0, places=12)

        # SSSCF saddle-escape get_fock failure rolls back uncommitted PCM state to stationary point.
        mol_h2s = gto.M(atom='H 0 0 0; H 0 0 3.0', basis='sto-3g', verbose=0)
        mf_r0 = scf.RHF(mol_h2s).PCM()
        mf_r0.chkfile = None
        mf_r0.kernel()
        dm_sym = cp.stack([0.5 * mf_r0.make_rdm1(), 0.5 * mf_r0.make_rdm1()], axis=0)
        mf_uk = scf.UHF(mol_h2s).PCM()
        mf_uk.chkfile = None
        orig_gf = mf_uk.get_fock
        snap_cb = []

        def _boom_after_probe(h1e, s1e=None, vhf=None, dm=None, cycle=-1, diis=None, *a, **kw):
            if snap_cb and cycle < 0 and diis is None:
                raise RuntimeError('injected escape get_fock failure')
            return orig_gf(h1e, s1e, vhf, dm, cycle, diis, *a, **kw)

        sv_uk = scf.ssscf(mf_uk)
        sv_uk.max_probe_evals = 2
        mf_uk.get_fock = _boom_after_probe
        mf_uk.callback = lambda env: snap_cb.append(
            (dict(mf_uk.scf_summary), mf_uk.with_solvent.v.copy())
        )
        with self.assertRaises(RuntimeError):
            sv_uk.kernel(dm0=dm_sym)
        self.assertTrue(snap_cb)
        self.assertAlmostEqual(float(mf_uk.scf_summary['e2']), float(snap_cb[-1][0]['e2']), places=12)
        self.assertAlmostEqual(float(cp.linalg.norm(mf_uk.with_solvent.v - snap_cb[-1][1])), 0.0, places=12)

        # Custom subclass get_grad override is honored inside GDM convergence hooks.
        mol_oh = gto.M(atom='O 0 0 0; H 0 0 0.97', basis='6-31g', spin=1, verbose=0)

        class _ZeroGradUHF(scf.uhf.UHF):
            def get_grad(self, mo_coeff, mo_occ, fock=None):
                g = super().get_grad(mo_coeff, mo_occ, fock)
                return g * 0.0

        mf_zg = _ZeroGradUHF(mol_oh)
        mf_zg.chkfile = None
        mf_zg.max_cycle = 3
        seen_gnorms = []
        mf_zg.check_convergence = lambda env: (seen_gnorms.append(env['norm_gorb']) or (env['cycle'] >= 2 and env['norm_gorb'] == 0.0))
        sv_zg = scf.ssscf_fast(mf_zg)
        sv_zg.step_limit = 1
        sv_zg.max_n_lbfgs_record = 0
        sv_zg.kernel()
        self.assertTrue(mf_zg.converged)
        self.assertEqual(seen_gnorms[-1], 0.0)

        # SSSCF under diis_damp > 0 commits physical undamped semi-canonical mo_energy.
        mol_hd = gto.M(atom='H 0 0 0; H 0 0 0.74', basis='sto-3g', verbose=0)
        mf_hd = scf.RHF(mol_hd)
        mf_hd.chkfile = None
        mf_hd.diis_damp = 0.7
        scf.ssscf(mf_hd).kernel(dm0=mf_hd.get_init_guess(key='minao'))
        eps_phys, _ = mf_hd.eig(mf_hd.get_fock(dm=mf_hd.make_rdm1()), mf_hd.get_ovlp())
        np.testing.assert_allclose(cp.asnumpy(mf_hd.mo_energy), cp.asnumpy(eps_phys), atol=1e-10)

    def test_unsupported_modes_and_superheavy_ano_fallback(self):
        mol = gto.M(atom='H 0 0 0; H 0 0 0.74', basis='sto-3g', verbose=0)
        from gpu4pyscf.scf import hf_lowmem
        for bad_mf in (hf_lowmem.RHF(mol), scf.RHF(mol).newton()):
            for wrap in (scf.odiis, scf.ssscf_fast, scf.ssscf):
                with self.assertRaises(NotImplementedError):
                    wrap(bad_mf)
        mf_mom = scf.RHF(mol)
        mf_mom.get_occ = lambda mo_energy=None, mo_coeff=None: cp.array([2.0, 0.0])
        for wrap in (scf.odiis, scf.ssscf_fast, scf.ssscf):
            with self.assertRaises(NotImplementedError):
                wrap(mf_mom)

        # Direct mf.DIIS = ODIIS rejects HF1e / smearing / custom get_occ / newton before touching chkfile,
        # while honoring external mf.diis = CDIIS() or None precedence.
        mol_1e = gto.M(atom='H 0 0 0; H 0 0 1.0', charge=1, spin=1, basis='sto-3g', verbose=0)
        with tempfile.TemporaryDirectory() as td:
            chk_guard = os.path.join(td, 'keep.chk')
            with open(chk_guard, 'wb') as fh:
                fh.write(b'KEEP')
            for bad_direct in (
                scf.rohf.HF1e(mol_1e),
                scf.RHF(mol_1e),
                scf.RHF(mol).smearing(sigma=0.01),
                scf.RHF(mol).newton(),
                mf_mom,
            ):
                bad_direct.chkfile = chk_guard
                bad_direct.DIIS = diis_mod.ODIIS
                with self.assertRaises(NotImplementedError):
                    bad_direct.kernel()
            with open(chk_guard, 'rb') as fh:
                self.assertEqual(fh.read(), b'KEEP')

        for ext_sel in (diis_mod.CDIIS(), None):
            mf_prec = scf.RHF(mol)
            mf_prec.chkfile = None
            mf_prec.DIIS = diis_mod.ODIIS
            mf_prec.diis = ext_sel
            mf_prec.get_occ = lambda e, c=None: cp.array([2.0, 0.0])
            mf_prec.kernel()
            self.assertTrue(mf_prec.converged)

        # Direct mf.DIIS = ODIIS rejects k-point SCF in hf.scf() BEFORE mf.build() resets caches.
        build_called = [False]
        mf_kp = scf.RHF(mol)
        mf_kp.kpts = np.zeros((2, 3))
        mf_kp.DIIS = diis_mod.ODIIS
        mf_kp.build = lambda *a, **kw: build_called.__setitem__(0, True)
        with self.assertRaises(NotImplementedError):
            mf_kp.kernel()
        self.assertFalse(build_called[0])

        # Direct mf.DIIS = ODIIS and mf.diis = ODIIS() reject to_cpu() explicitly;
        # SSSCF validates bg_floor / probe_eps and handles Be segmented dual-d ANO shells.
        for attr_k, attr_v in (('DIIS', diis_mod.ODIIS), ('diis', diis_mod.ODIIS())):
            mf_tc = scf.RHF(mol)
            setattr(mf_tc, attr_k, attr_v)
            with self.assertRaises(NotImplementedError):
                mf_tc.to_cpu()
        for bad_attr, bad_val in (('bg_floor', 0.0), ('bg_floor', 1.5), ('probe_eps', 0.0), ('probe_eps', -1e-3)):
            sv_bad = scf.ssscf(scf.RHF(mol))
            setattr(sv_bad, bad_attr, bad_val)
            with self.assertRaises(ValueError):
                sv_bad.kernel()
        h0_s, s0_s = scf.RHF(mol).get_hcore(), scf.RHF(mol).get_ovlp()
        _, th_z, *_ = ssscf_mod._stationary_first_order_probe_fast(
            scf.RHF(mol), cp.eye(mol.nao), np.array([2.0, 0.0]), h0_s, s0_s, cp.zeros((mol.nao, 0)), h0_s, bg_floor=0.0,
        )
        self.assertTrue(np.isnan(th_z))

        mol_be = gto.M(atom='Be 0 0 0', basis='ano', verbose=0)
        s_be = cp.asarray(mol_be.intor_symmetric('int1e_ovlp'))
        w_be, v_be = cp.linalg.eigh(s_be)
        x_be = v_be / cp.sqrt(w_be)[None, :]
        q_be = ssscf_mod._build_minao_dual_projector_fast(mol_be, s_be, x_be)
        sh_f_be = [sh for sh in gto.basis.load('ano', 'Be') if sh[0] == 3][0]
        mol_be_f = gto.M(atom='Be 0 0 0', basis={'Be': [[3] + [b[:2] for b in sh_f_be[1:]]]}, verbose=0)
        s_xf = cp.asarray(gto.intor_cross('int1e_ovlp', mol_be, mol_be_f))
        self.assertEqual(q_be.shape, (mol_be.nao, 18))
        self.assertAlmostEqual(float(cp.linalg.norm(q_be.T @ s_xf[:, 0])), 1.0, places=12)

        # Z > 96 missing ANO reference falls back cleanly instead of raising BasisNotFoundError.
        mol_bk = gto.M(atom='Bk 0 0 0', basis={'Bk': [[0, [1.0, 1.0]]]}, charge=95, spin=0, verbose=0)
        q_bk = ssscf_mod._build_minao_dual_projector_fast(mol_bk, cp.eye(mol_bk.nao), cp.eye(mol_bk.nao))
        self.assertIsNone(q_bk)

    def test_stationary_probe_central_diff_basis_reuse_and_min_depth(self):
        # 1) 2D model: forward FD masks 2nd negative root (-3.8e-4) via cubic bias;
        #    basis-reuse CD detects it within 4 evaluations.
        mol3 = gto.M(atom='He 0 0 0; H 0 0 2.0', basis='6-31g', charge=1, verbose=0)

        class _MultiRoot2DMF(hf_mod.RHF):
            def __init__(self, m):
                super().__init__(m)
                self.chkfile = None

            def get_hcore(self, mol=None):
                return cp.diag(cp.array([0.0, 0.00010, -0.00019], dtype=cp.float64))

            def get_ovlp(self, mol=None):
                return cp.eye(3, dtype=cp.float64)

            def get_veff(self, mol=None, dm=None, dm_last=0, vhf_last=0, hermi=1):
                u2 = float(cp.real(dm[0, 2])) / np.sqrt(2.0)
                vhf = cp.zeros((3, 3), dtype=cp.float64)
                vhf[0, 2] = vhf[2, 0] = (0.76 * (u2 ** 2)) / (2.0 * np.sqrt(2.0))
                return vhf

        mf2 = _MultiRoot2DMF(mol3)
        h2, s2 = mf2.get_hcore(), mf2.get_ovlp()
        c2, occ2 = cp.eye(3, dtype=cp.float64), np.array([2.0, 0.0, 0.0])
        dm2 = mf2.make_rdm1(c2, cp.asarray(occ2))
        v2 = mf2.get_veff(mol3, dm2)
        f2 = mf2.get_fock(h2, s2, v2, dm2)
        orig_builder = ssscf_mod._build_valence_weights_and_seed_host
        ssscf_mod._build_valence_weights_and_seed_host = lambda *a, **k: (
            np.array([0.0002, 0.0002]), np.ones(2), np.ones(2),
            np.array([1.0, 0.0]), np.array([0.0, 1.0]),
        )
        try:
            u, th, *_, nev, _ = ssscf_mod._stationary_first_order_probe_fast(
                mf2, c2, occ2, h2, s2, None, f2,
                max_probe_evals=4, min_probe_evals=2, eps=1e-3,
            )
        finally:
            ssscf_mod._build_valence_weights_and_seed_host = orig_builder
        self.assertTrue(u)
        self.assertAlmostEqual(th, -0.00038, places=4)
        self.assertLessEqual(nev, 4)

        # 2) min_probe_evals=3 completes orthogonal basis after 2 deflated positive directions.
        mol4 = gto.M(atom='He 0 0 0; He 0 0 2.0', basis='6-31g', verbose=0)

        class _3DDeflateMF(hf_mod.RHF):
            def __init__(self, m):
                super().__init__(m)
                self.chkfile = None

            def get_hcore(self, mol=None):
                return cp.diag(cp.array([0.0, 0.2, 0.2, 0.2], dtype=cp.float64))

            def get_ovlp(self, mol=None):
                return cp.eye(4, dtype=cp.float64)

            def get_veff(self, mol=None, dm=None, dm_last=0, vhf_last=0, hermi=1):
                d03 = float(cp.real(dm[0, 3]))
                vhf = cp.zeros((4, 4), dtype=cp.float64)
                vhf[0, 3] = vhf[3, 0] = -0.4 * d03
                return vhf

        mf4 = _3DDeflateMF(mol4)
        h4, s4 = mf4.get_hcore(), mf4.get_ovlp()
        c4, occ4 = cp.eye(4, dtype=cp.float64), np.array([2.0, 0.0, 0.0, 0.0])
        dm4 = mf4.make_rdm1(c4, cp.asarray(occ4))
        v4 = mf4.get_veff(mol4, dm4)
        f4 = mf4.get_fock(h4, s4, v4, dm4)
        ssscf_mod._build_valence_weights_and_seed_host = lambda *a, **k: (
            np.array([0.4, 0.4, 0.4]), np.ones(3), np.ones(3),
            np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]),
        )
        try:
            u4, th4, *_, nev4, _ = ssscf_mod._stationary_first_order_probe_fast(
                mf4, c4, occ4, h4, s4, None, f4,
                max_probe_evals=8, min_probe_evals=3,
            )
        finally:
            ssscf_mod._build_valence_weights_and_seed_host = orig_builder
        self.assertTrue(u4 and nev4 >= 3 and th4 < -1.0)

        # 3) Singlet-stripped stationary_probe in subspace_hessian_ritz_gpu:
        #    slot-order & sign invariant across [h0, h1] vs [h1, h0] (including
        #    borderline cubic bias near -1.5e-4 Ha via narrow-band CD), uses
        #    physical undamped fock_raw gaps, orbital U(1) phase-covariant, and
        #    strictly 0 extra get_veff on closed-shell RHF.
        mol_sp = gto.M(atom='H 0 0 0; H 0 0 3.30', basis='def2-svp', verbose=0)
        mfr_sp = scf.RHF(mol_sp)
        mfr_sp.chkfile = None
        mfr_sp.kernel()
        mfu_sp = scf.UHF(mol_sp)
        mfu_sp.chkfile = None
        s_sp, h_sp = mfu_sp.get_ovlp(), mfu_sp.get_hcore()
        cr_sp = cp.asarray(mfr_sp.mo_coeff)
        nmo_sp = int(cr_sp.shape[1])
        nv_sp = nmo_sp - 1
        mc_sp = cp.stack([cr_sp, cr_sp], axis=0)
        mo_sp = cp.asarray(np.array([[1.0] + [0.0] * nv_sp, [1.0] + [0.0] * nv_sp]))
        dm_sp = cp.asarray(mfu_sp.make_rdm1(mc_sp, mo_sp))
        f_sp = mfu_sp.get_fock(h_sp, s_sp, mfu_sp.get_veff(mol_sp, dm_sp), dm_sp)
        x_a0 = cp.zeros((nv_sp, 1))
        x_a0[0, 0] = 1.0
        x_s1 = cp.zeros((nv_sp, 1))
        x_s1[1, 0] = 2.0 ** -0.5
        dm_h0 = cp.asarray(mfu_sp.make_rdm1(
            ssscf_fast_mod.apply_unitary_mo_rotation_gpu(mc_sp, [(0, np.array([0]), np.arange(1, nmo_sp), x_a0)], 1e-2),
            mo_sp,
        ))
        dm_h1 = cp.asarray(mfu_sp.make_rdm1(
            ssscf_fast_mod.apply_unitary_mo_rotation_gpu(
                mc_sp, [(s, np.array([0]), np.arange(1, nmo_sp), x_s1) for s in (0, 1)], 1e-4,
            ),
            mo_sp,
        ))
        f_h0 = mfu_sp.get_fock(h_sp, s_sp, mfu_sp.get_veff(mol_sp, dm_h0), dm_h0)
        f_h1 = mfu_sp.get_fock(h_sp, s_sp, mfu_sp.get_veff(mol_sp, dm_h1), dm_h1)

        def _make_hvec_sp(mc_ref):
            def _ev_sp(qb, gv0):
                mcp = ssscf_fast_mod.apply_unitary_mo_rotation_gpu(mc_ref, qb, 1e-3)
                dmp = cp.ascontiguousarray(cp.real(cp.asarray(mfu_sp.make_rdm1(mcp, mo_sp))))
                fkp = ssscf_fast_mod._get_unshifted_fock(mfu_sp, h_sp, s_sp, mfu_sp.get_veff(mol_sp, dmp), dmp)
                return cp.concatenate([
                    ((cp.asarray(mcp[s])[:, vi].conj().T @ (cp.asarray(fkp[s]) @ cp.asarray(mcp[s])[:, oi]) - g) * 1e3).ravel()
                    for (s, oi, vi, _), g in zip(qb, gv0)
                ])
            return _ev_sp

        l_raw, _, x_raw = ssscf_fast_mod.subspace_hessian_ritz_gpu(
            mc_sp, mo_sp, s_sp, dm_sp, f_sp, [dm_h0, dm_h1], [f_h0, f_h1], 4, 1, -1.5e-4, 0.25, None,
        )
        self.assertGreater(l_raw, 0.0)
        self.assertIsNone(x_raw)
        l_ab, _, x_ab = ssscf_fast_mod.subspace_hessian_ritz_gpu(
            mc_sp, mo_sp, s_sp, dm_sp, f_sp, [dm_h0, dm_h1], [f_h0, f_h1], 4, 1, -1.5e-4, 0.25,
            (None, 0.0, _make_hvec_sp(mc_sp)),
        )
        l_ba, _, x_ba = ssscf_fast_mod.subspace_hessian_ritz_gpu(
            mc_sp, mo_sp, s_sp, dm_sp, f_sp, [dm_h1, dm_h0], [f_h1, f_h0], 4, 1, -1.5e-4, 0.25,
            (None, 0.0, _make_hvec_sp(mc_sp)),
        )
        self.assertLess(l_ab, -0.30)
        self.assertIsNotNone(x_ab)
        self.assertAlmostEqual(l_ab, l_ba, places=10)

        rng_sp = np.random.default_rng(19)
        ca_c = cp.asnumpy(cr_sp).astype(np.complex128) * np.exp(1j * rng_sp.uniform(-np.pi, np.pi, nmo_sp))[None, :]
        cb_c = cp.asnumpy(cr_sp).astype(np.complex128) * np.exp(1j * rng_sp.uniform(-np.pi, np.pi, nmo_sp))[None, :]
        mc_sp_c = cp.asarray(np.stack([ca_c, cb_c], axis=0))
        l_cp, _, x_cp = ssscf_fast_mod.subspace_hessian_ritz_gpu(
            mc_sp_c, mo_sp, s_sp, dm_sp, f_sp, [dm_h0, dm_h1], [f_h0, f_h1], 4, 1, -1.5e-4, 0.25,
            (None, 1e-4, _make_hvec_sp(mc_sp_c)),
        )
        self.assertIsNotNone(x_cp)
        self.assertAlmostEqual(l_cp, l_ab, places=6)

        rhf_calls = [0]
        dm_rhf = cp.asarray(mfr_sp.make_rdm1())
        f_rhf = mfr_sp.get_fock(mfr_sp.get_hcore(), mfr_sp.get_ovlp(), mfr_sp.get_veff(mol_sp, dm_rhf), dm_rhf)
        dm_rhf_h = cp.asarray(mfr_sp.make_rdm1(
            ssscf_fast_mod.apply_unitary_mo_rotation_gpu(cr_sp, [(None, np.array([0]), np.arange(1, nmo_sp), x_s1)], 1e-3),
            mfr_sp.mo_occ,
        ))
        f_rhf_h = mfr_sp.get_fock(mfr_sp.get_hcore(), mfr_sp.get_ovlp(), mfr_sp.get_veff(mol_sp, dm_rhf_h), dm_rhf_h)
        ssscf_fast_mod.subspace_hessian_ritz_gpu(
            cr_sp, mfr_sp.mo_occ, mfr_sp.get_ovlp(), dm_rhf, f_rhf, [dm_rhf_h], [f_rhf_h], 4, 1, -1.5e-4, 0.25,
            (None, 1e-4, lambda *_: rhf_calls.__setitem__(0, rhf_calls[0] + 1)),
        )
        self.assertEqual(rhf_calls[0], 0)

        def _cubic_border_hvec(qb, _gv0):
            parts = [cp.asarray(xb).ravel() for _, _, _, xb in qb]
            d_sp = cp.asarray([-3.0e-4] + [0.5] * (parts[0].size - 1))
            coul = 0.4 * (parts[0] + parts[1])
            return cp.concatenate([d_sp * parts[0] + coul - 1.0e-3 * (parts[0] ** 2), d_sp * parts[1] + coul])

        _cubic_border_hvec.eps_fd = 1.0e-3
        l_cb1, _, x_cb1 = ssscf_fast_mod.subspace_hessian_ritz_gpu(
            mc_sp, mo_sp, s_sp, dm_sp, f_sp, [dm_h0, dm_h1], [f_h0, f_h1], 4, 1, -1.5e-4, 0.25,
            (None, 1e-4, _cubic_border_hvec),
        )
        l_cb2, _, x_cb2 = ssscf_fast_mod.subspace_hessian_ritz_gpu(
            mc_sp, mo_sp, s_sp, dm_sp, f_sp, [dm_h1, dm_h0], [f_h1, f_h0], 4, 1, -1.5e-4, 0.25,
            (None, 1e-4, _cubic_border_hvec),
        )
        self.assertIsNotNone(x_cb1)
        self.assertIsNotNone(x_cb2)
        self.assertLess(l_cb1, -2.5e-4)
        self.assertAlmostEqual(l_cb1, l_cb2, places=12)


class TestODIISE2E(unittest.TestCase):
    """Representative E2E tests for ODIIS (<= 5 molecules: RHF, ROHF, IEF-PCM, stretched H2)."""

    def test_odiis_rhf_warm_restart_and_wrapper(self):
        mol = gto.M(atom='O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587', basis='sto-3g', verbose=0)
        mf_ref = scf.RHF(mol)
        mf_ref.chkfile = None
        e_ref = float(mf_ref.kernel())

        mf = scf.RHF(mol)
        mf.chkfile = None
        sv = scf.odiis(mf)
        e_od = float(sv.kernel())
        self.assertTrue(mf.converged)
        self.assertAlmostEqual(e_od, e_ref, places=8)
        self.assertIs(sv.undo_odiis(), mf)

        # External ODIIS warm restart preserves and reuses history on a 2nd kernel() call.
        mf_ext = scf.RHF(mol)
        mf_ext.chkfile = None
        ext_diis = diis_mod.ODIIS()
        mf_ext.diis = ext_diis
        mf_ext.kernel()
        n_vec_first = ext_diis.get_num_vec()
        self.assertTrue(mf_ext.converged)
        self.assertGreater(n_vec_first, 0)

        c_pert = mf_ext.mo_coeff.copy()
        th_w = 0.03
        u_w = cp.asarray([[np.cos(th_w), -np.sin(th_w)], [np.sin(th_w), np.cos(th_w)]])
        c_pert[:, [4, 5]] = c_pert[:, [4, 5]] @ u_w
        dm_pert = mf_ext.make_rdm1(c_pert, mf_ext.mo_occ)
        first_subspace_sizes = []
        orig_ext_upd = ext_diis.update

        def _spy_ext_upd(*a, **kw):
            res = orig_ext_upd(*a, **kw)
            first_subspace_sizes.append(len(ext_diis._last_slots))
            return res

        ext_diis.update = _spy_ext_upd
        try:
            mf_ext2 = scf.RHF(mol)
            mf_ext2.chkfile = None
            mf_ext2.diis = ext_diis
            e_warm2 = float(mf_ext2.kernel(dm0=dm_pert))
        finally:
            ext_diis.update = orig_ext_upd
        self.assertTrue(mf_ext2.converged)
        self.assertTrue(first_subspace_sizes and first_subspace_sizes[0] > n_vec_first)
        self.assertGreater(ext_diis.get_num_vec(), n_vec_first)
        self.assertAlmostEqual(e_warm2, e_ref, places=8)

        # Expanding and shrinking external ODIIS.space across kernel() runs keeps xin slots aligned.
        ext_rsz = diis_mod.ODIIS()
        ext_rsz.space = 2
        mf_rs1 = scf.RHF(mol)
        mf_rs1.chkfile = None
        mf_rs1.diis = ext_rsz
        mf_rs1.kernel()
        ext_rsz.space = 8
        mf_rs2 = scf.RHF(mol)
        mf_rs2.chkfile = None
        mf_rs2.diis = ext_rsz
        self.assertAlmostEqual(float(mf_rs2.kernel(dm0=mf_rs2.init_guess_by_1e())), e_ref, places=8)
        self.assertTrue(all(f'xin{s}' in ext_rsz._buffer for s in ext_rsz._last_slots))
        ext_rsz.space = 4
        shrink_slots_ok = []
        mf_rs3 = scf.RHF(mol)
        mf_rs3.chkfile = None
        mf_rs3.diis = ext_rsz
        mf_rs3.callback = lambda env: (
            shrink_slots_ok.append(all(f'xin{s}' in ext_rsz._buffer for s in ext_rsz._last_slots))
            if ext_rsz._last_slots else None
        )
        self.assertAlmostEqual(float(mf_rs3.kernel(dm0=mf_rs3.init_guess_by_1e())), e_ref, places=8)
        self.assertTrue(shrink_slots_ok and all(shrink_slots_ok))

        class _Dm0OnlyRHF(scf.hf.RHF):
            def kernel(self, dm0=None):
                return super().kernel(dm0=dm0)

        mf_dm0 = _Dm0OnlyRHF(mol)
        mf_dm0.chkfile = None
        self.assertAlmostEqual(float(scf.odiis(mf_dm0).kernel()), e_ref, places=8)

        # dump_chk=False skips creating/overwriting chkfile across all 3 wrappers & qchem_autosad.
        with tempfile.TemporaryDirectory() as td:
            chk_p = os.path.join(td, 'no_write.chk')
            for wrap_fn in (scf.odiis, scf.ssscf_fast, scf.ssscf):
                mf_nc = scf.RHF(mol)
                mf_nc.chkfile = chk_p
                wrap_fn(mf_nc).kernel(dump_chk=False)
                self.assertFalse(os.path.exists(chk_p))
            chk_sad = os.path.join(td, 'keep_sad.chk')
            with open(chk_sad, 'wb') as fh:
                fh.write(b'KEEP_SAD')
            from pyscf.data import elements as _el_mod
            _had_nas = hasattr(_el_mod, 'NEUTRAL_ATOM_SPIN')
            if not _had_nas:
                _el_mod.NEUTRAL_ATOM_SPIN = [1, 0, 1, 0, 1, 2, 3, 2, 1, 0]
            try:
                mf_sad = scf.UHF(mol)
                mf_sad.chkfile = chk_sad
                mf_sad.init_guess = 'qchem_autosad'
                scf.ssscf_fast(mf_sad).kernel(dump_chk=False)
            finally:
                if not _had_nas:
                    delattr(_el_mod, 'NEUTRAL_ATOM_SPIN')
            with open(chk_sad, 'rb') as fh:
                self.assertEqual(fh.read(), b'KEEP_SAD')

    def test_odiis_rohf_and_implicit_solvent_grad(self):
        # ROHF open-shell dual-spin ODA slope.
        mol_o2 = gto.M(atom='O 0 0 0; O 0 0 1.21', basis='sto-3g', spin=2, verbose=0)
        mf_ro = scf.ROHF(mol_o2)
        mf_ro.chkfile = None
        mf_ro.DIIS = diis_mod.ODIIS
        mf_ro.kernel()
        self.assertTrue(mf_ro.converged)

        # RKS/IEF-PCM energy & nuclear gradient parity vs CDIIS.
        mol_w = gto.M(atom='O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587', basis='6-31g', verbose=0)
        mf_c = dft.RKS(mol_w, xc='b3lyp').density_fit().PCM()
        mf_c.chkfile = None
        e_c = float(mf_c.kernel())
        g_c = mf_c.nuc_grad_method().kernel()

        mf_o = dft.RKS(mol_w, xc='b3lyp').density_fit().PCM()
        mf_o.chkfile = None
        e_o = float(scf.odiis(mf_o).kernel())
        g_o = mf_o.nuc_grad_method().kernel()
        self.assertTrue(mf_o.converged)
        self.assertAlmostEqual(e_o, e_c, places=6)
        np.testing.assert_allclose(g_o, g_c, atol=1e-4)

    def test_odiis_stretched_h2_oda_damping(self):
        mol_fh = gto.M(atom='F 0 0 0; H 0 0 2.8', basis='6-31g', verbose=0)
        mf_ref = scf.RHF(mol_fh)
        mf_ref.chkfile = None
        e_ref = float(mf_ref.kernel())

        # Start from an excited non-degenerate orbital rotation so the trajectory
        # bounces uphill and genuinely executes ODA damping while preserving Pulay vectors.
        mf = scf.RHF(mol_fh)
        mf.chkfile = None
        od = diis_mod.ODIIS()
        oda_steps = []
        orig_oda = od._oda_lambda
        orig_upd = od.update

        def _spy_oda(*a, **kw):
            lam = orig_oda(*a, **kw)
            if lam < 1.0:
                oda_steps.append(lam)
            return lam

        nvec_deltas = []
        oda_mix_norms = []

        def _spy_upd(*a, **kw):
            nv0 = od.get_num_vec()
            n_oda0 = len(oda_steps)
            out = orig_upd(*a, **kw)
            if len(oda_steps) > n_oda0:
                nvec_deltas.append(od.get_num_vec() - nv0)
                oda_mix_norms.append(float(cp.linalg.norm(out - a[2])))
            return out

        od._oda_lambda = _spy_oda
        od.update = _spy_upd
        mf.diis = od
        s = mf.get_ovlp()
        _, c_init = mf.eig(mf.get_hcore(), s)
        for i, j, th in ((2, 5, 0.8), (1, 6, 0.6)):
            u_ij = cp.asarray([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
            c_init[:, [i, j]] = c_init[:, [i, j]] @ u_ij
        occ0 = cp.zeros(c_init.shape[1])
        occ0[:mol_fh.nelectron // 2] = 2.0
        e_od = float(mf.kernel(dm0=mf.make_rdm1(c_init, occ0)))
        self.assertTrue(mf.converged)
        self.assertGreaterEqual(len(oda_steps), 1)
        self.assertIn(0, nvec_deltas)
        self.assertGreater(max(oda_mix_norms), 1e-3)
        self.assertAlmostEqual(e_od, e_ref, places=7)


class TestSSSCFFastE2E(unittest.TestCase):
    """Representative E2E tests for SSSCF_FAST (<= 5 molecules)."""

    def test_ssscf_fast_saddle_escape_and_symmetry_control(self):
        mol = gto.M(atom='H 0 0 0; H 0 0 3.0', basis='sto-3g', verbose=0)
        mf_r = scf.RHF(mol)
        mf_r.chkfile = None
        e_rhf = float(mf_r.kernel())
        dm_sym = cp.asarray(mf_r.make_rdm1()) * 0.5
        dm_sym = cp.stack([dm_sym, dm_sym], axis=0)

        # Default break_symmetry=True escapes the closed-shell saddle to broken-symmetry UHF minimum.
        mf_u = scf.UHF(mol)
        mf_u.chkfile = None
        sv = scf.ssscf_fast(mf_u)
        e_u = float(sv.kernel(dm0=dm_sym))
        self.assertTrue(mf_u.converged)
        self.assertLess(e_u, e_rhf - 0.15)

        # break_symmetry=False strictly preserves closed-shell symmetry from symmetric dm0.
        mf_sym = scf.UHF(mol)
        mf_sym.chkfile = None
        e_sym = float(scf.ssscf_fast(mf_sym, break_symmetry=False).kernel(dm0=dm_sym))
        self.assertTrue(mf_sym.converged)
        self.assertAlmostEqual(e_sym, e_rhf, places=7)

    def test_ssscf_fast_oh_true_minimum_and_empty_alpha_channel(self):
        # OH/UKS/PBE true minimum control against DFT grid noise.
        # WHY: Linear 2Pi OH exhibits azimuthal corrugation on the default
        # spherical Lebedev DFT grid (max|g| ~ 5.6e-6 Ha and per-step
        # |dE| ~ 1.2-1.9e-9 Ha along the trough); conv_tol=1e-9 clears both
        # the gradient and energy grid-noise floors across eigenvector gauges.
        mol_oh = gto.M(atom='O 0 0 0; H 0 0 0.97', basis='sto-3g', spin=1, verbose=0)
        mf_oh = dft.UKS(mol_oh, xc='PBE')
        mf_oh.conv_tol = 1e-9
        mf_oh.chkfile = None
        scf.ssscf_fast(mf_oh).kernel()
        self.assertTrue(mf_oh.converged)

        # Empty alpha channel (H2+ spin=-1): default DIIS exit & forced GDM publish positive HOMO-LUMO gap.
        mol_h2m = gto.M(atom='H 0 0 0; H 0 0 1.5', basis='6-31g', charge=1, spin=-1, verbose=0)
        mf_d = scf.UHF(mol_h2m)
        mf_d.chkfile = None
        cb_gaps = []
        mf_d.callback = lambda env: cb_gaps.append(float(env['mf'].scf_summary['gap']))
        scf.ssscf_fast(mf_d).kernel()
        self.assertTrue(mf_d.converged)
        self.assertTrue(cb_gaps and all(g >= 0.0 for g in cb_gaps) and cb_gaps[-1] > 10.0)
        self.assertGreater(mf_d.scf_summary['gap'], 10.0)

        mf_g = scf.UHF(mol_h2m)
        mf_g.chkfile = None
        sv_g = scf.ssscf_fast(mf_g)
        sv_g.step_limit = 1
        sv_g.kernel()
        self.assertTrue(mf_g.converged and sv_g.switched_to_gdm)
        self.assertGreater(mf_g.scf_summary['gap'], 10.0)

    def test_ssscf_fast_gdm_handoff_hooks_and_solvent_rollback(self):
        # Forced GDM handoff on H2O checks level_shift, callback cycle range, and scf_summary['gap'].
        mol_w = gto.M(atom='O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587', basis='sto-3g', verbose=0)
        mf_w = scf.RHF(mol_w)
        mf_w.chkfile = None
        mf_w.level_shift = 0.2
        cb_cycles = []
        mf_w.callback = lambda env: cb_cycles.append((env['cycle'], bool(env['scf_conv'])))
        sv_w = scf.ssscf_fast(mf_w)
        sv_w.step_limit = 1
        sv_w.kernel()
        self.assertTrue(mf_w.converged and sv_w.switched_to_gdm)
        self.assertTrue(cb_cycles and cb_cycles[-1][1] and cb_cycles[-1][0] < mf_w.cycles)
        me, occ = cp.asnumpy(mf_w.mo_energy), cp.asnumpy(mf_w.mo_occ)
        exp_gap = (float(np.min(me[occ <= 0.5])) - float(np.max(me[occ > 0.5]))) * HARTREE2EV
        self.assertAlmostEqual(mf_w.scf_summary['gap'], exp_gap, places=5)

        # Damped direct DIIS exit publishes physical undamped mo_energy & gap (not fock_in);
        # post-kick 0-step GDM failure emits consistent cycle & scf_conv=False callback.
        mol_d = gto.M(atom='H 0 0 0; H 0 0 0.74', basis='sto-3g', verbose=0)
        mf_d_ref = scf.RHF(mol_d)
        mf_d_ref.chkfile = None
        mf_d_ref.kernel()
        gap_ref = float(mf_d_ref.scf_summary['gap'])
        me_ref = cp.asnumpy(mf_d_ref.mo_energy)
        for use_ssscf in (False, True):
            mf_dp = scf.RHF(mol_d)
            mf_dp.chkfile = None
            mf_dp.damp = 0.7
            mf_dp.diis_damp = 0.7
            cb_me = []
            mf_dp.callback = lambda env: cb_me.append((cp.asnumpy(env['mo_energy']).copy(), float(env['mf'].scf_summary['gap']), bool(env['scf_conv'])))
            if use_ssscf:
                sv_dp = scf.ssscf(mf_dp)
                sv_dp.probe_saddle = False
            else:
                sv_dp = scf.ssscf_fast(mf_dp)
            sv_dp.kernel()
            self.assertTrue(mf_dp.converged and cb_me[-1][2])
            np.testing.assert_allclose(cp.asnumpy(mf_dp.mo_energy), me_ref, atol=1e-6)
            np.testing.assert_allclose(cb_me[-1][0], me_ref, atol=1e-6)
            self.assertAlmostEqual(cb_me[-1][1], gap_ref, places=4)

        mol_k0 = gto.M(atom='H 0 0 0; H 0 0 3.0', basis='sto-3g', verbose=0)
        mf_rk0 = scf.RHF(mol_k0)
        mf_rk0.chkfile = None
        mf_rk0.kernel()
        dm_k0 = cp.stack([0.5 * cp.asarray(mf_rk0.make_rdm1())] * 2, axis=0)
        mf_uk0 = scf.UHF(mol_k0)
        mf_uk0.chkfile = None
        cb_k0 = []
        mf_uk0.check_convergence = lambda env: bool(abs(env['e_tot'] - env['last_hf_e']) < env['conv_tol'] and env['norm_gorb'] < env['conv_tol_grad'])
        mf_uk0.callback = lambda env: cb_k0.append(env.copy())
        sv_k0 = scf.ssscf(mf_uk0)
        sv_k0.line_search_initial_scale = 4.0
        sv_k0.max_n_line_search_attempt = 0
        e_k0 = float(sv_k0.kernel(dm0=dm_k0))
        self.assertFalse(mf_uk0.converged)
        saddle, kick = cb_k0[-2:]
        self.assertEqual(kick['cycle'], mf_uk0.cycles - 1)
        self.assertFalse(kick['scf_conv'])
        self.assertAlmostEqual(kick['e_tot'], e_k0, places=10)
        self.assertAlmostEqual(kick['last_hf_e'], saddle['e_tot'], places=10)
        cp.testing.assert_allclose(kick['dm_last'], saddle['dm'], atol=1e-12)
        expected_ddm = float(cp.linalg.norm(kick['dm'] - saddle['dm']))
        self.assertGreater(expected_ddm, 1e-3)
        self.assertAlmostEqual(kick['norm_ddm'], expected_ddm, places=12)

        # IEF-PCM convergence + exception rollback preserves original solvent state.
        mf_pcm = dft.RKS(mol_w, xc='pbe').density_fit().PCM()
        mf_pcm.chkfile = None
        scf.ssscf_fast(mf_pcm).kernel()
        self.assertTrue(mf_pcm.converged)
        v_saved = cp.asnumpy(mf_pcm.with_solvent.v).copy()
        orig_veff = mf_pcm.get_veff
        mf_pcm.get_veff = lambda *a, **kw: (mf_pcm.with_solvent.v.fill(0.0) or (_ for _ in ()).throw(RuntimeError('trial abort')))
        try:
            with self.assertRaisesRegex(RuntimeError, 'trial abort'):
                with ssscf_fast_mod._preserve_mf_state(mf_pcm):
                    mf_pcm.get_veff()
        finally:
            mf_pcm.__dict__.pop('get_veff', None)
        self.assertIs(mf_pcm.get_veff.__func__, orig_veff.__func__)
        np.testing.assert_allclose(cp.asnumpy(mf_pcm.with_solvent.v), v_saved, atol=1e-14)


class TestSSSCFE2E(unittest.TestCase):
    """Representative E2E tests for SSSCF (<= 5 molecules)."""

    def test_ssscf_saddle_escape_and_benign_early_exit(self):
        # 1) Stretched H2 from symmetric closed-shell dm0: SSSCF probes and escapes to UHF minimum.
        mol_h2 = gto.M(atom='H 0 0 0; H 0 0 3.0', basis='sto-3g', verbose=0)
        mf_r = scf.RHF(mol_h2)
        mf_r.chkfile = None
        e_rhf = float(mf_r.kernel())
        dm_sym = cp.asarray(mf_r.make_rdm1()) * 0.5
        dm_sym = cp.stack([dm_sym, dm_sym], axis=0)

        mf_u = scf.UHF(mol_h2)
        mf_u.chkfile = None
        sv_u = scf.ssscf(mf_u)
        e_u = float(sv_u.kernel(dm0=dm_sym))
        self.assertTrue(mf_u.converged)
        self.assertLess(e_u, e_rhf - 0.15)
        self.assertGreaterEqual(sv_u.n_probes, 1)

        # 2) Equilibrium H2 benign minimum exits in 1 probe eval; max_probe_evals=0 skips MINAO build.
        mol_eq = gto.M(atom='H 0 0 0; H 0 0 0.74', basis='sto-3g', verbose=0)
        mf_eq = scf.RHF(mol_eq)
        mf_eq.chkfile = None
        sv_eq = scf.ssscf(mf_eq)
        sv_eq.kernel()
        self.assertTrue(mf_eq.converged)
        self.assertEqual(sv_eq.probe_evals, 1)

        built = [0]
        orig_minao = ssscf_mod._build_minao_dual_projector_fast
        ssscf_mod._build_minao_dual_projector_fast = lambda *a, **kw: (built.__setitem__(0, built[0] + 1) or orig_minao(*a, **kw))
        try:
            mf_lz = scf.RHF(mol_eq)
            mf_lz.chkfile = None
            sv_lz = scf.ssscf(mf_lz)
            sv_lz.max_probe_evals = 0
            sv_lz.kernel()
            self.assertEqual(built[0], 0)
        finally:
            ssscf_mod._build_minao_dual_projector_fast = orig_minao

    def test_ssscf_li2_symmetric_probe_and_o3_biradical(self):
        # 1) Homonuclear Li2 (zero dipole): T_sym fallback detects UHF triplet saddle in real & complex gauge.
        mol_li2 = gto.M(atom='Li 0 0 0; Li 0 0 2.5', basis='cc-pvdz', verbose=0)
        mf_li = scf.UHF(mol_li2)
        mf_li.chkfile = None
        sv_li = scf.ssscf(mf_li)
        e_li = float(sv_li.kernel())
        self.assertTrue(mf_li.converged)
        self.assertLess(e_li, -14.868)
        self.assertGreater(mf_li.spin_square()[0], 0.1)

        # 2) O3 UKS/B3LYP biradical converges to broken-symmetry minimum and defers scf_conv=True until probe passes.
        mol_o3 = gto.M(atom='O 0 0 0; O 0 1.08 0.67; O 0 -1.08 0.67', basis='6-31g', verbose=0)
        mf_o3 = dft.UKS(mol_o3, xc='b3lyp')
        mf_o3.chkfile = None
        conv_flags = []
        mf_o3.callback = lambda env: conv_flags.append(bool(env['scf_conv']))
        sv_o3 = scf.ssscf(mf_o3)
        sv_o3.kernel()
        self.assertTrue(mf_o3.converged)
        self.assertEqual(sum(conv_flags), 1)
        self.assertTrue(conv_flags[-1])
        self.assertGreater(mf_o3.spin_square()[0], 0.05)


if __name__ == '__main__':
    unittest.main()
