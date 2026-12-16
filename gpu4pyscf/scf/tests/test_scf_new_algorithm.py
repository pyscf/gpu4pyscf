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

"""Core tests for CDIIS and SCF hooks."""

import functools
import unittest

import cupy as cp
import numpy as np
from pyscf import gto

from gpu4pyscf import scf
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


if __name__ == '__main__':
    unittest.main()
