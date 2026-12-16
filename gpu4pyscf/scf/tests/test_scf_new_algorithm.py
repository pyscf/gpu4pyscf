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

        # 4) Auto-error incore mode shares one private xprev buffer and never aliases caller arrays.
        d_ae = LibDIIS(incore=True)
        x0 = cp.array([1.0, 2.0, 3.0], dtype=cp.float64)
        out0 = d_ae.update(x0)
        self.assertIs(d_ae._xprev, d_ae._buffer['xprev'])
        x0[:] = -99.0
        out0[:] = -88.0
        np.testing.assert_allclose(d_ae._xprev.get(), [1.0, 2.0, 3.0], atol=1e-14)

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
        finally:
            hf_mod.SCF.diis_space = orig_base_sp



class TestAlgorithmPrimitives(unittest.TestCase):
    """Focused unit tests for Gram-sinc rotation, host offload aliasing, validation, and CD probe."""

    def test_unsupported_modes_and_superheavy_ano_fallback(self):
        mol = gto.M(atom='H 0 0 0; H 0 0 0.74', basis='sto-3g', verbose=0)
        from gpu4pyscf.scf import hf_lowmem
        for bad_mf in (hf_lowmem.RHF(mol), scf.RHF(mol).newton()):
            for wrap in (scf.odiis,):
                with self.assertRaises(NotImplementedError):
                    wrap(bad_mf)
        mf_mom = scf.RHF(mol)
        mf_mom.get_occ = lambda mo_energy=None, mo_coeff=None: cp.array([2.0, 0.0])
        for wrap in (scf.odiis,):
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
        mf_rs3 = scf.RHF(mol)
        mf_rs3.chkfile = None
        mf_rs3.diis = ext_rsz
        self.assertAlmostEqual(float(mf_rs3.kernel(dm0=mf_rs3.init_guess_by_1e())), e_ref, places=8)
        self.assertTrue(all(f'xin{s}' in ext_rsz._buffer for s in ext_rsz._last_slots))

        class _Dm0OnlyRHF(scf.hf.RHF):
            def kernel(self, dm0=None):
                return super().kernel(dm0=dm0)

        mf_dm0 = _Dm0OnlyRHF(mol)
        mf_dm0.chkfile = None
        self.assertAlmostEqual(float(scf.odiis(mf_dm0).kernel()), e_ref, places=8)

        # dump_chk=False skips creating/overwriting chkfile across all 3 wrappers.
        with tempfile.TemporaryDirectory() as td:
            chk_p = os.path.join(td, 'no_write.chk')
            for wrap_fn in (scf.odiis,):
                mf_nc = scf.RHF(mol)
                mf_nc.chkfile = chk_p
                wrap_fn(mf_nc).kernel(dump_chk=False)
                self.assertFalse(os.path.exists(chk_p))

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




if __name__ == '__main__':
    unittest.main()
