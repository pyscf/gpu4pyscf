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

import ctypes
import cupy as cp
import numpy as np
from scipy.special import gamma, gammainc, hyp1f1
from gpu4pyscf.lib.rys import _get_rys_table, librys


def test_regular_rys_moments():
    desc = _get_rys_table()
    for n in range(1, 11):
        cut = 35. + 5*n
        # Sample interval boundaries and midpoints, including both sides of the tail.
        t = np.linspace(0., cut / (cut + 22.), 97)
        x = np.r_[22*t/(1-t), 1e-14, 3e-7, np.nextafter(cut, 0.), cut,
                  np.nextafter(cut, np.inf), 200., 1e4]
        x_gpu = cp.asarray(x)
        rw = cp.empty((x.size, n, 2))
        err = librys.eval_rys_test(
            ctypes.byref(desc), ctypes.c_int(n), ctypes.c_int(x.size),
            ctypes.c_double(0.), ctypes.c_double(1.), ctypes.c_double(1.),
            ctypes.c_void_p(x_gpu.data.ptr), ctypes.c_void_p(rw.data.ptr),
            ctypes.c_void_p(cp.cuda.get_current_stream().ptr))
        assert err == 0
        r, w = rw.get().transpose(2, 0, 1)
        assert ((r > 0) & (r < 1) & (w > 0)).all()
        assert (np.diff(r, axis=1) > 0).all()
        for k in range(2*n):
            # hyp1f1 loses relative precision for high moments near x=60.
            a = k + .5
            small = x < 32
            ref = np.empty_like(x)
            ref[small] = hyp1f1(a, a+1, -x[small]) / (2*k+1)
            ref[~small] = .5 * gamma(a) * gammainc(a, x[~small]) / x[~small]**a
            moment = (w * r**k).sum(axis=1)
            np.testing.assert_allclose(moment, ref, rtol=0, atol=1e-15)
            np.testing.assert_allclose(moment, ref, rtol=2e-12, atol=0)


def test_rys_operators():
    # The test kernel sets theta=1, so a = omega / sqrt(1 + omega**2).
    omega = .4
    a = omega / np.sqrt(1 + omega**2)
    x = np.array([0., .01, 1., 20., 60., 100., 100.0001, 250., 1e4])
    x_gpu = cp.asarray(x)
    for n in (1, 4, 9, 10):
        for sr, lr, rules in [(1., 0., 1), (0., -.6, 1), (.4, .4, 1), (.19, .65, 1),
                              (-.19, -.65, 1), (.1, .9, 2), (.7, -.2, 2), (0., 0., 1)]:
            om = 0. if sr == lr else (-omega if sr else omega)
            desc = _get_rys_table(n if om < 0 else 0, lr, sr)
            count = rules * n
            rw = cp.full((x.size, count, 2), cp.nan)
            err = librys.eval_rys_test(
                ctypes.byref(desc), n, x.size, ctypes.c_double(om),
                ctypes.c_double(lr), ctypes.c_double(sr), ctypes.c_void_p(x_gpu.data.ptr),
                ctypes.c_void_p(rw.data.ptr), ctypes.c_void_p(cp.cuda.get_current_stream().ptr))
            assert err == 0
            r, w = rw.get().transpose(2, 0, 1)
            if sr != lr and sr * lr > 0 and rules == 1:
                assert (np.diff(r, axis=1) > 0).all()
                assert ((r > 0) & (r < 1) & (w * sr > 0)).all()
            for k in range(2*n):
                m = k + .5
                full = hyp1f1(m, m+1, -x) / (2*k+1)
                long = a**(2*k+1) * hyp1f1(m, m+1, -a*a*x) / (2*k+1)
                ref = sr * full + (lr - sr) * long
                np.testing.assert_allclose((w * r**k).sum(1), ref, atol=2e-15, rtol=0)
