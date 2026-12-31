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
from pyscf.pbc import gto, scf, dft
from gpu4pyscf.pbc import scf as gpu_scf, dft as gpu_dft


@pytest.mark.parametrize('xc', [None, 'pbe0'])
def test_open_shell(xc):
    cell = gto.M(atom='He 0 0 0; He 0 0 1.21', spin=2, a=np.eye(3)*3.5,
                 basis={'He': [[0, [0.5, 1.]], [0, [1.2, 1.]]]}, mesh=[33]*3, verbose=0)
    if xc is None:
        mf = gpu_scf.RHF(cell)
        assert isinstance(mf, gpu_scf.ROHF)
        ref = scf.ROHF(cell)
    else:
        mf = gpu_dft.RKS(cell, xc=xc)
        assert isinstance(mf, gpu_dft.ROKS)
        ref = dft.ROKS(cell, xc=xc)
    ref.run(conv_tol=1e-10)
    mf.run(conv_tol=1e-10)
    assert ref.converged and mf.converged
    assert abs(mf.e_tot - ref.e_tot) < 1e-7
    assert mf.mo_coeff.ndim == 2
    np.testing.assert_array_equal(mf.mo_occ.get(), ref.mo_occ)
    np.testing.assert_allclose(mf.make_rdm1().get(), ref.make_rdm1(), atol=1e-5)
    assert isinstance(mf.to_cpu(), type(ref))
    converted = ref.to_gpu()
    assert isinstance(converted, type(mf))
    fock = ref.get_fock(dm=np.asarray(ref.make_rdm1()))
    np.testing.assert_allclose(converted.get_fock().get(), fock, atol=1e-7)
    np.testing.assert_allclose(converted.get_veff(dm=ref.make_rdm1()).get(),
                               ref.get_veff(dm=np.asarray(ref.make_rdm1())), atol=1e-7)
