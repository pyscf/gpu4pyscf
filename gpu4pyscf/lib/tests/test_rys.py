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

import numpy as np
import pytest
from scipy.special import gamma, gammainc, hyp1f1
from gpu4pyscf.lib.rys import _get_rys_table
from gpu4pyscf.lib.tests.rys_test_utils import eval_rys


def test_regular_rys_moments():
    desc = _get_rys_table()
    for n in range(1, 11):
        cut = 35. + 5*n
        # Sample interval boundaries and midpoints, including both sides of the tail.
        t = np.linspace(0., cut / (cut + 22.), 97)
        x = np.r_[22*t/(1-t), 1e-14, 3e-7, np.nextafter(cut, 0.), cut,
                  np.nextafter(cut, np.inf), 200., 1e4]
        r, w = eval_rys(desc, n, x)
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
    for n in (1, 4, 9, 10):
        for sr, lr in [(1., 0.), (0., -.6), (.4, .4), (.19, .65),
                       (-.19, -.65), (0., 0.)]:
            desc = _get_rys_table(n, omega, lr, sr)
            r, w = eval_rys(desc, n, x)
            if sr != lr and sr * lr > 0:
                assert (np.diff(r, axis=1) > 0).all()
                assert ((r > 0) & (r < 1) & (w * sr > 0)).all()
            for k in range(2*n):
                m = k + .5
                full = hyp1f1(m, m+1, -x) / (2*k+1)
                long = a**(2*k+1) * hyp1f1(m, m+1, -a*a*x) / (2*k+1)
                ref = sr * full + (lr - sr) * long
                np.testing.assert_allclose((w * r**k).sum(1), ref, atol=2e-15, rtol=0)


def test_launch_descriptors():
    # Only the ratio enters the mixed table. Keep the scale and omega local.
    first = _get_rys_table(1, omega=.3, lr_factor=.5, sr_factor=.25)
    sr = _get_rys_table(1, -.3).table
    second = _get_rys_table(1, omega=.4, lr_factor=-1., sr_factor=-.5)
    assert first.table == second.table
    regular = _get_rys_table().table
    assert _get_rys_table(1, .3).table == regular
    for ratio in (-2., 1e-9, np.nextafter(.2, 0.), np.nextafter(7., 8.)):
        with pytest.raises(ValueError, match='LR/SR'):
            _get_rys_table(1, .3, ratio, 1.)
    for ratio in (.2, 7.):
        assert _get_rys_table(1, .3, ratio, 1.).type == first.type
    assert len({regular, first.table, sr}) == 3
    assert _get_rys_table().table == regular
    assert _get_rys_table(1, -.3).table == sr
    assert (first.omega, first.factor) == (.3, .5)
    assert (second.omega, second.factor) == (.4, -1.)
    assert _get_rys_table(1, omega=.3, sr_factor=.5).type == _get_rys_table(1, -.3).type
    assert _get_rys_table(1, omega=.3, lr_factor=.5).type == _get_rys_table(1, .3).type
