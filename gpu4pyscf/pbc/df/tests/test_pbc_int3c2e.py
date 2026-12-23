# Copyright 2024-2025 The PySCF Developers. All Rights Reserved.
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
import numpy as np
import cupy as cp
import pyscf
from pyscf.pbc import gto as pgto
from pyscf.pbc.lib.kpts import KPoints
from pyscf import lib
from pyscf.pbc.df import rsdf_builder
from gpu4pyscf.gto.mole import Cell
from gpu4pyscf.pbc.df import ft_ao, int2c2e, int3c2e
from gpu4pyscf.gto.mole import SortedCell
from gpu4pyscf.pbc.df.int3c2e import sr_aux_e2, fill_triu_bvk
from gpu4pyscf.pbc.df.int2c2e import sr_int2c2e
from gpu4pyscf.lib.cupy_helper import contract
from gpu4pyscf.lib.rys import _get_rys_table
from gpu4pyscf.lib.tests.rys_test_utils import eval_sr_rys
from gpu4pyscf.pbc.lib.kpts_helper import conj_images_in_bvk_cell


def test_direct_sr_estimator():
    # Small lattice accuracy check, including nonzero angular momenta and BvK
    # indexing. This is not a substitute for the full reconstructed-cell suite.
    cell = pgto.Cell(atom='He 0 0 0; He 1.2 .7 .3', a=np.eye(3)*7,
                    unit='Bohr', basis=[[0, [.7, 1.]], [1, [.5, 1.]]],
                    precision=1e-8, verbose=0).build()
    auxcell = cell.copy()
    auxcell.basis = [[0, [.3, 1.]], [1, [.6, 1.]], [2, [.7, 1.]]]
    auxcell.build()
    omega = .4
    for kmesh in ([1, 1, 1], [2, 1, 1]):
        kpts = None if kmesh == [1, 1, 1] else cell.make_kpts(kmesh)
        references = []
        for precision in (1e-12, 1e-13):
            refcell, refaux = cell.copy(), auxcell.copy()
            refcell.precision = refaux.precision = precision
            refcell.build(False, False)
            refaux.build(False, False)
            references.append(sr_aux_e2(refcell, refaux, omega, kpts, kmesh))
        delta = float(cp.max(cp.abs(references[0]-references[1])).get())
        assert delta < cell.precision*.1
        for scale in (1., 3.):
            actual = sr_aux_e2(cell, auxcell, omega, kpts, kmesh, estimator_scale=scale)
            error = float(cp.max(cp.abs(actual-references[1])).get())
            assert error+delta <= cell.precision, (kmesh, scale, error, delta)


def test_direct_sr_estimator_invalid_options():
    cell = pgto.Cell(atom='He 0 0 0', a=np.eye(3)*7,
                    basis=[[0, [.7, 1.]]], verbose=0).build()
    opt = int3c2e.SRInt3c2eOpt(cell, cell, .4)
    for scale in (0., -1., np.nan, np.inf):
        with np.testing.assert_raises(ValueError):
            opt.int3c2e_evaluator(estimator_scale=scale)
    opt = int3c2e.SRInt3c2eOpt(cell, cell, 0.)
    with np.testing.assert_raises(ValueError):
        opt.int3c2e_evaluator(estimator_scale=3.)


def test_direct_sr_estimator_activation():
    cell = pgto.Cell(atom='He 0 0 0', a=np.eye(3)*7,
                    basis=[[0, [.7, 1.]]], precision=1e-8, verbose=0).build()
    legacy = sr_aux_e2(cell, cell, .4)
    # A deliberately tiny scale must reject everything on this small fixture.
    # Catch dispatch/argument/sign bugs that silently leave the legacy screen on.
    screened = sr_aux_e2(cell, cell, .4, estimator_scale=1e-100)
    assert float(cp.max(cp.abs(legacy)).get()) > 1e-3
    assert float(cp.max(cp.abs(screened)).get()) == 0.


def test_rys_table_reuse():
    sr = _get_rys_table(2, omega=-1.).table
    assert sr is not None
    with cp.cuda.Stream(non_blocking=True):
        assert _get_rys_table(4, omega=-1.).table == sr
    assert _get_rys_table(1, omega=-1.).table == sr


def test_sr_rys_endpoints():
    low = np.array([0., 1e-8, 0.000426, 0.0035, 0.999, 1.])
    t = np.zeros_like(low)
    for n in range(1, 11):
        desc = _get_rys_table(n, omega=-1.)
        roots, weights, used = eval_sr_rys(desc, n, t, low)
        np.testing.assert_array_equal(used[:-1], n)
        assert used[-1] == 0
        for k in range(2*n):
            moment = (weights * roots**k).sum(axis=1)
            ref = (1 - low**(2*k+1)) / (2*k+1)
            np.testing.assert_allclose(moment, ref, atol=2e-15, rtol=0)


def test_sr_rys_asymptotic_transition():
    from scipy.special import erfcx

    for n in range(1, 11):
        # Sample bin centers and edges on both sides of the large-T switch.
        t = 35 + 5*n + np.repeat([-1e-6, 1e-6], 4)
        a = np.tile([0.0625, 0.25, 0.3125, 2.0], 2)
        x = t + a**2
        low = a / np.sqrt(x)
        desc = _get_rys_table(n, omega=-1.)
        roots, weights, used = eval_sr_rys(desc, n, t, low)
        np.testing.assert_array_equal(used, n)

        # The test kernel factors exp(-a**2) out of the short-range moments.
        tail = np.exp(-t)
        ref = 0.5 * np.sqrt(np.pi/x) * (erfcx(a) - tail * erfcx(np.sqrt(x)))
        for k in range(2*n):
            moment = (weights * roots**k).sum(axis=1)
            # The 2D interpolation just below tcut has a larger truncation error.
            msg = f'n={n}, k={k}'
            np.testing.assert_allclose(moment[:4], ref[:4], atol=2e-15, rtol=0, err_msg=msg)
            np.testing.assert_allclose(moment[4:], ref[4:], atol=1e-15, rtol=0, err_msg=msg)
            ref = ((2*k+1)*ref + low**(2*k+1) - tail) / (2*x)


def test_scale_diagonal_layouts():
    ao_loc = np.array([0, 1, 4, 6])
    for shell_ids in (None, np.array([0, 1, 0])):
        labels = np.arange(3) if shell_ids is None else shell_ids
        for naux in (None, 5):
            shape = (2, 3, 6, 6) if naux is None else (2, 3, 6, 6, naux)
            for dtype in (np.float64, np.complex128):
                a = np.arange(np.prod(shape), dtype=np.float64).reshape(shape) + 1
                if dtype == np.complex128:
                    a = a + 1j * (a + 2)
                ref = a.copy()
                for i in range(3):
                    for j in range(3):
                        if labels[i] == labels[j]:
                            ij = (slice(ao_loc[i], ao_loc[i+1]),
                                  slice(ao_loc[j], ao_loc[j+1]))
                            index = (Ellipsis,) + ij
                            if naux is not None:
                                index += (slice(None),)
                            ref[index] *= .5
                out = cp.asarray(a)
                int3c2e._scale_diagonal(
                    out, ao_loc, shell_ids, aux_axis=None if naux is None else -1)
                np.testing.assert_array_equal(out.get(), ref)


def test_int3c2e_gamma_point():
    cell = pyscf.M(
        atom='''C1   1.3    .2       .3
                C2   .19   .1      1.1
        ''',
        basis={'C1': ('ccpvdz',
                      [[3, [1.1, 1.]],
                       [4, [2., 1.]]]),
               'C2': 'ccpvdz'},
        precision = 1e-8,
        a=np.diag([2.5, 1.9, 2.2])*3)

    auxcell = cell.copy()
    auxcell.basis = {
        'C1':'''
C    S
      2.9917624900           1.0000000000
C    P
     28.1325940100           1.0000000000
C    P
      9.8364318200           1.0000000000
C    P
      3.3490545000           1.0000000000
C    P
      1.4947618600           1.0000000000
C    P
      0.5769010900           1.0000000000
C    D
      0.1995412500           1.0000000000 ''',
        'C2': ('unc-weigend', [[0, [.5, 1.]], [1, [.8, 1.]], [3, [.9, 1]]]),
    }
    auxcell.build()
    omega = -0.2
    dat = sr_aux_e2(cell, auxcell, omega).get()

    cell.precision=1e-10
    cell.build()
    df = rsdf_builder._RSGDFBuilder(cell, auxcell).build(omega=abs(omega))
    int3c = df.gen_int3c_kernel('int3c2e', aosym='s1', return_complex=True)
    ref = int3c().reshape(dat.shape)
    assert abs(dat - ref).max() < 1e-8

def test_int3c2e_kpoints():
    cell = pyscf.M(
        atom='''C1   1.3    .2       .3
                C2   .19   .1      1.1
        ''',
        basis='ccpvdz',
        precision = 1e-8,
        a=np.diag([2.5, 1.9, 2.2])*2)
    auxcell = cell.copy()
    auxcell.basis = [[0, [3.5, 1.]],
                     [0, [1.1, 1.]],
                     [1, [0.7, 1.]],
                     [2, [1.5, 1.]]]
    auxcell.build()
    kpts = cell.make_kpts([2,5,1])
    omega = -0.2
    dat = sr_aux_e2(cell, auxcell, omega, kpts).get()

    cell.precision=1e-10
    cell.build()
    df = rsdf_builder._RSGDFBuilder(cell, auxcell, kpts).build(omega=abs(omega))
    int3c = df.gen_int3c_kernel('int3c2e', aosym='s1', return_complex=True)
    ref = int3c().reshape(dat.shape)
    assert abs(dat - ref).max() < 1e-8

def test_int3c2e_off_gamma():
    cell = pyscf.M(
        atom='He .2 .3 .4; He 1.2 1.5 1.8',
        a=np.diag([5., 5.5, 6.]), unit='Bohr',
        basis=[[0, [1., 1.]], [1, [.6, 1.]]],
        precision=1e-10, verbose=0)
    auxcell = cell.copy()
    auxcell.basis = [[0, [1.1, 1.]], [1, [.7, 1.]]]
    auxcell.build()
    kpts = cell.make_kpts([2, 3, 1], with_gamma_point=False)
    nkpts = len(kpts)
    omega = -.5
    dat = sr_aux_e2(cell, auxcell, omega, kpts).get()
    builder = rsdf_builder._RSGDFBuilder(cell, auxcell, kpts).build(omega=abs(omega))
    kernel = builder.gen_int3c_kernel('int3c2e', aosym='s1', return_complex=True)
    ref = kernel().reshape(nkpts, nkpts, cell.nao, cell.nao, auxcell.nao)
    np.testing.assert_allclose(dat, ref, atol=1e-8, rtol=0)

    dat_j = sr_aux_e2(cell, auxcell, omega, kpts, j_only=True).get()
    diag_idx = np.diag_indices(nkpts)
    np.testing.assert_allclose(dat_j, ref[diag_idx], atol=1e-8, rtol=0)

def test_minor_diffused_basis():
    cell = pyscf.M(
        atom='''H   1.3    .2       .3
                H   .19   .1      1.1
        ''',
        basis='''
C    S
      7.5                    0.40
      2.6                    0.90
      0.5                    0.08''',
        precision = 1e-8,
        a=np.diag([2.5, 1.9, 2.2])*3)
    auxcell = cell.copy()
    auxcell.basis = '''
C    P
      1.4947618600           1.0000000000
C    P
      0.5769010900           1.0000000000
C    D
      0.1995412500           1.0000000000 '''
    auxcell.build()
    omega = -0.2
    dat = sr_aux_e2(cell, auxcell, omega).get()

    cell.precision=1e-12
    cell.build()
    df = rsdf_builder._RSGDFBuilder(cell, auxcell).build(omega=abs(omega))
    int3c = df.gen_int3c_kernel('int3c2e', aosym='s1', return_complex=True)
    ref = int3c().reshape(dat.shape)
    assert abs(dat - ref).max() < 1e-8

def test_ignorable_diffused_basis():
    cell = pyscf.M(
        atom='''H   1.3    .2       .3
                H   .19   .1      1.1
        ''',
        basis='''
C    S
      7.5                    0.4000000
      2.6                    0.9000000
      0.5                    0.0000002''',
        precision = 1e-8,
        a=np.diag([2.5, 1.9, 2.2])*3)
    auxcell = cell.copy()
    auxcell.basis = '''
C    P
      1.4947618600           1.0000000000
C    P
      0.5769010900           1.0000000000
C    D
      0.1995412500           1.0000000000 '''
    auxcell.build()
    omega = -0.2
    cell.verbose = 6
    dat = sr_aux_e2(cell, auxcell, omega).get()

    cell.basis='''
C S
      7.5                    0.4000000
      2.6                    0.9000000'''
    cell.build()
    df = rsdf_builder._RSGDFBuilder(cell, auxcell).build(omega=abs(omega))
    int3c = df.gen_int3c_kernel('int3c2e', aosym='s1', return_complex=True)
    ref = int3c().reshape(dat.shape)
    assert abs(dat - ref).max() < 1e-6

def test_aopair_fill_triu():
    bvk_ncells, nao = 6, 13
    out = cp.random.rand(bvk_ncells,nao,nao)
    conj_mapping = cp.asarray(conj_images_in_bvk_cell([bvk_ncells,1,1]), dtype=np.int32)
    ix, iy = cp.tril_indices(nao, -1)
    ref = out.copy()
    for k, ck in enumerate(conj_mapping):
        ref[ck,iy,ix] = ref[k,ix,iy]
    out = fill_triu_bvk(out, nao, [bvk_ncells,1,1])
    assert abs(out-ref).max() == 0.

def test_sr_int2c2e():
    cell = pyscf.M(
        atom='''C1  1.3    .2       .3
                C2  .19   .1      1.1
                C3  0.  0.  0.
        ''',
        precision = 1e-8,
        a=np.diag([2.5, 1.9, 2.2])*3,
        basis='def2-universal-jkfit')
    omega = 0.2
    dat = sr_int2c2e(cell, -omega).get()

    kmesh = [6, 1, 1]
    kpts = cell.make_kpts(kmesh)
    auxcell_sr = cell.copy()
    auxcell_sr.precision = 1e-14
    auxcell_sr.rcut = 50
    with auxcell_sr.with_short_range_coulomb(omega):
        ref = auxcell_sr.pbc_intor('int2c2e', hermi=1, kpts=kpts)
    assert abs(dat - ref[0]).max() < 1e-10

    dat = sr_int2c2e(cell, -omega, kpts=kpts, bvkmesh=kmesh).get()
    assert abs(dat - ref).max() < 1e-10

    cell = cell.copy()
    cell.basis = {
        'C1':'''
C    S
     12.9917624900           1.0000000000
C    S
      2.1325940100           1.0000000000
C    P
      9.8364318200           1.0000000000
C    P
      3.3490545000           1.0000000000
C    P
      1.4947618600           1.0000000000
C    P
      0.5769010900           1.0000000000
C    D
      0.6                    1.0000000000 ''',
        'C2':[[0, [.5, 1.]]],
    }
    cell.build()
    omega = 0.2
    dat = sr_int2c2e(cell, -omega).get()
    auxcell_sr = cell.copy()
    auxcell_sr.precision = 1e-14
    auxcell_sr.rcut = 50
    with auxcell_sr.with_short_range_coulomb(omega):
        ref = auxcell_sr.pbc_intor('int2c2e', hermi=1, kpts=kpts)
    assert abs(dat - ref[0]).max() < 1e-10

    dat = sr_int2c2e(cell, -omega, kpts=kpts, bvkmesh=kmesh).get()
    assert abs(dat - ref).max() < 1e-10

def test_contract_dm_gamma_point():
    cell = pyscf.M(
        atom='''C1   1.3    .2       .3
                C2   .19   .1      1.1
        ''',
        basis={'C1': ('ccpvdz',
                      [[3, [1.1, 1.]],
                       [4, [2., 1.]]]),
               'C2': 'ccpvdz'},
        precision = 1e-8,
        a=np.diag([2.5, 1.9, 2.2])*3)

    auxcell = cell.copy()
    auxcell.basis = {
        'C1':'''
C    S
      0.5000000000           1.0000000000
C    P
    102.9917624900           1.0000000000
C    P
     28.1325940100           1.0000000000
      9.8364318200           1.0000000000
      3.3490545000           1.0000000000
C    P
      1.4947618600           1.0000000000
C    P
      0.5769010900           1.0000000000
C    D
      0.1995412500           1.0000000000 ''',
        'C2': ('unc-weigend', [[0, [.5, 1.]], [1, [.8, 1.]], [3, [.9, 1]]]),
    }
    auxcell.build()
    omega = -0.2

    np.random.seed(9)
    nao = cell.nao
    dm = np.random.rand(nao, nao) - .5
    dm = cp.asarray(dm.dot(dm.T))
    opt = int3c2e.SRInt3c2eOpt(cell, auxcell, omega).build()
    dm_cart = opt.cell.apply_C_mat_CT(dm)
    dm_cart_ref = dm_cart.copy()
    jaux = opt.contract_dm(dm_cart)

    j3c = sr_aux_e2(cell, auxcell, omega)
    ref = cp.einsum('pqr,qp->r', j3c, dm)
    assert abs(jaux - ref).max() < 1e-9
    assert abs(opt.contract_dm(dm_cart, hermi=1) - ref).max() < 1e-9
    cp.testing.assert_array_equal(dm_cart, dm_cart_ref)
    generated = int3c2e.SRInt3c2eOpt(
        opt.cell, opt.auxcell, omega, pair_symmetry_level='sorted_shell').build()
    assert opt.pair_symmetry_level == 'recontracted_shell'
    assert sum(map(len, generated.bas_ij_cache.values())) < sum(map(len, opt.bas_ij_cache.values()))
    with np.testing.assert_raises(AssertionError):
        generated.contract_dm(dm_cart, hermi=1)
    assert ft_ao.FTOpt.from_intopt(generated).pair_symmetry_level == 'sorted_shell'

    np.random.seed(9)
    auxvec = cp.asarray(np.random.rand(auxcell.nao))
    vj = opt.contract_auxvec(opt.auxcell.apply_C_dot(auxvec))
    ref = cp.einsum('pqr,r->pq', j3c, auxvec)
    assert vj.shape == ref.shape
    assert abs(vj - ref).max() < 1e-10
    with np.testing.assert_raises(AssertionError):
        generated.contract_auxvec(generated.auxcell.apply_C_dot(auxvec))

    vj_batch = opt.contract_auxvec(opt.auxcell.apply_C_dot(auxvec), np.zeros((1, 3)))
    vj_single = opt.contract_auxvec(opt.auxcell.apply_C_dot(auxvec), np.zeros(3))
    assert vj_batch.shape == (1,) + ref.shape
    assert vj_single.shape == ref.shape
    assert abs(vj_batch - ref).max() < 1e-10
    assert abs(vj_single - ref).max() < 1e-10

def test_contract_dm_kpts():
    cell = pyscf.M(
        atom='''C1   1.3    .2       .3
                C2   .19   .1      1.1
        ''',
        basis={'C1': ('ccpvdz',
                      [[3, [1.1, 1.]],
                       [4, [2., 1.]]]),
               'C2': 'ccpvdz'},
        precision = 1e-8,
        a=np.diag([2.5, 1.9, 2.2])*3)

    auxcell = cell.copy()
    auxcell.basis = {
        'C1':'''
C    S
      0.5000000000           1.0000000000
C    P
    102.9917624900           1.0000000000
C    P
     28.1325940100           1.0000000000
      9.8364318200           1.0000000000
      3.3490545000           1.0000000000
C    P
      1.4947618600           1.0000000000
C    P
      0.5769010900           1.0000000000
C    D
      0.1995412500           1.0000000000 ''',
        'C2': ('unc-weigend', [[0, [.5, 1.]], [1, [.8, 1.]], [3, [.9, 1]]]),
    }
    auxcell.build()
    omega = -0.2

    kmesh = [3,1,4]
    kpts = cell.make_kpts(kmesh)
    nkpts = len(kpts)
    dm = cp.asarray(cell.pbc_intor('int1e_ovlp', kpts=kpts))
    opt = int3c2e.SRInt3c2eOpt(cell, auxcell, omega, kmesh).build()
    jaux = opt.contract_dm(opt.cell.apply_C_mat_CT(dm), kpts=kpts)

    j3c = sr_aux_e2(cell, auxcell, omega, kpts, kmesh, j_only=True)
    ref = cp.einsum('kpqr,kqp->r', j3c, dm) / nkpts
    assert abs(jaux - ref).max() < 3e-10

    np.random.seed(9)
    auxvec = np.random.rand(auxcell.nao)
    vj = opt.contract_auxvec(opt.auxcell.apply_C_dot(auxvec), kpts=kpts)
    ref = cp.einsum('kpqr,r->kpq', j3c, cp.asarray(auxvec))  # auxvec is host data
    assert abs(vj - ref).max() < 1e-10

def test_int3c2e_batch_evaluation():
    cell = pyscf.M(
        atom='''C1   1.3    .2       .3
                C2   .19   .1      1.1
        ''',
        basis={'C1': ('ccpvdz',
                      [[3, [1.1, 1.]],
                       [4, [2., 1.]]]),
               'C2': 'ccpvdz'},
        precision = 1e-8,
        a=np.diag([2.5, 1.9, 2.2])*3)

    auxcell = cell.copy()
    auxcell.basis = {
        'C1':'''
C    S
      0.5000000000           1.0000000000
C    P
    102.9917624900           1.0000000000
C    P
     28.1325940100           1.0000000000
C    P
      9.8364318200           1.0000000000
C    P
      3.3490545000           1.0000000000
C    P
      1.4947618600           1.0000000000
C    P
      0.5769010900           1.0000000000
C    D
      0.1995412500           1.0000000000 ''',
        'C2': ('unc-weigend', [[0, [.5, 1.]], [1, [.8, 1.]], [3, [.9, 1]]]),
    }
    auxcell.build()
    omega = -0.2
    opt = int3c2e.SRInt3c2eOpt(cell, auxcell, omega).build()
    eval_j3c, batches = opt.int3c2e_evaluator()[:2]
    dat = eval_j3c()

    nao = cell.nao
    naux = auxcell.nao
    params, pair_address, _ = int3c2e._pair_recontraction_info(
        opt.cell, batches, cell.cart)
    inp_idx, offsets, coef, output_ids = params[0]
    pair_address = pair_address[output_ids]
    cderi = np.zeros((naux, len(output_ids)))
    int3c2e._recontract_cderi_cpu(
        cderi, dat[:,0].dot(opt.auxcell.ctr_coeff).get(), inp_idx, offsets, coef)
    i, j = divmod(pair_address, nao)
    j3c = cp.zeros((nao, nao, naux))
    j3c[i, j] = cp.asarray(cderi.T)
    j3c[j, i] += cp.asarray(cderi.T)

    cell.precision=1e-10
    cell.build()
    df = rsdf_builder._RSGDFBuilder(cell, auxcell).build(omega=abs(omega))
    int3c = df.gen_int3c_kernel('int3c2e', aosym='s1', return_complex=True)
    ref = int3c().reshape(j3c.shape)
    assert abs(j3c.get() - ref).max() < 1e-8

    ref = dat
    batch_size = int(ref.shape[0] *.23)
    eval_j3c, batches = opt.int3c2e_evaluator(ao_pair_batch_size=batch_size)[:2]
    counts = int3c2e._count_ao_pairs(
        opt.cell, batches, True, np.prod(opt.bvkmesh))
    ao_pair_offsets = np.append(0, np.cumsum(counts))
    dat = cp.empty_like(ref)
    for i, (p0, p1) in enumerate(zip(ao_pair_offsets[:-1],
                                     ao_pair_offsets[1:])):
        dat[p0:p1] = eval_j3c(i)
    assert abs(dat - ref).max() < 1e-12

    batch_size = max(1, int(ref.shape[2] * 0.22))
    eval_j3c, _, aux_offsets = opt.int3c2e_evaluator(
        aux_batch_size=batch_size)
    dat = cp.empty_like(ref)
    for i, (p0, p1) in enumerate(zip(aux_offsets[:-1], aux_offsets[1:])):
        dat[:,:,p0:p1] = eval_j3c(aux_batch_id=i)
    assert abs(dat - ref).max() < 2e-10

    opt = int3c2e.SRInt3c2eOpt(cell, auxcell, omega, bvkmesh=[3,1,2]).build()
    eval_j3c = opt.int3c2e_evaluator()[0]
    ref = eval_j3c()
    batch_size = int(ref.shape[0] *.23)

    eval_j3c, batches = opt.int3c2e_evaluator(ao_pair_batch_size=batch_size)[:2]
    counts = int3c2e._count_ao_pairs(
        opt.cell, batches, True, np.prod(opt.bvkmesh))
    ao_pair_offsets = np.append(0, np.cumsum(counts))
    dat = cp.empty_like(ref)
    for i, (p0, p1) in enumerate(zip(ao_pair_offsets[:-1],
                                     ao_pair_offsets[1:])):
        dat[p0:p1] = eval_j3c(i)
    assert abs(dat - ref).max() < 1e-12

    batch_size = max(1, int(ref.shape[2] * 0.22))
    eval_j3c, _, aux_offsets = opt.int3c2e_evaluator(
        aux_batch_size=batch_size)
    dat = cp.empty_like(ref)
    for i, (p0, p1) in enumerate(zip(aux_offsets[:-1], aux_offsets[1:])):
        dat[:,:,p0:p1] = eval_j3c(aux_batch_id=i)
    assert abs(dat - ref).max() < 1e-10

def test_int2c2e_strain_deriv_vs_finite_difference():
    from gpu4pyscf.pbc.df import int2c2e
    from gpu4pyscf.pbc.grad.rhf import _finite_diff_cells
    cell = pyscf.M(
        atom='''C1   1.3    .2       .3
                C2   .19   .1      1.1
        ''',
        basis={'C1': ('ccpvdz',
                      [[3, [1.1, 1.]],
                       [4, [2., 1.]]]),
               'C2': 'ccpvdz'},
        precision = 1e-8,
        a=np.diag([2.5, 1.9, 2.2])*3)

    omega = -0.2
    nao = cell.nao
    dm = cp.random.seed(9)
    dm = cp.random.rand(nao, nao)
    dm = dm + dm.T
    sorted_cell = SortedCell.from_cell(cell)
    dat = int2c2e.int2c2e_energy_derivatives(
        cell, sorted_cell.apply_C_mat_CT(dm), omega=omega)
    dat = cp.asnumpy(dat[-3:])

    disp = 1e-4
    for (i, j) in [(0, 0), (0, 1), (0, 2), (1, 0), (2, 2)]:
        cell1, cell2 = _finite_diff_cells(cell, i, j, disp=disp)
        e1 = .5 * cp.einsum('ij,ji->', dm, int2c2e.sr_int2c2e(cell1, omega))
        e2 = .5 * cp.einsum('ij,ji->', dm, int2c2e.sr_int2c2e(cell2, omega))
        assert abs(dat[i,j] - (e1-e2)/disp/2) < 1e-6

def test_auxiliary_metric_kpoint_shapes():
    cell = pyscf.M(atom='He .2 .3 .4', a=np.eye(3)*5, unit='Bohr',
                     basis=[[0, [1., 1.]], [0, [.4, 1.]]], pseudo='gth-pade',
                     mesh=[15]*3, precision=1e-8, verbose=0)
    # The overlap-based default cutoff is too short for this diffuse metric.
    cell.rcut = 30
    refcell = cell.copy()
    refcell.rcut = 50
    refcell.precision = 1e-12
    result = int2c2e.int2c2e(cell, kpts=None, omega=-.4)
    assert result.shape == (cell.nao, cell.nao)
    assert result.dtype == np.float64
    with refcell.with_range_coulomb(-.4):
        ref = refcell.pbc_intor('int2c2e', hermi=1, kpts=None)
    assert abs(result.get() - ref).max() < 1e-7

    kpts = np.zeros((1, 3))
    result = int2c2e.int2c2e(cell, kpts=kpts, omega=-.4)
    assert result.shape == (1, cell.nao, cell.nao)
    with refcell.with_range_coulomb(-.4):
        ref = np.asarray(refcell.pbc_intor('int2c2e', hermi=1, kpts=kpts))
    assert abs(result.get() - ref).max() < 1e-7


def test_contract_rhoG_with_kpts():
    cell = pgto.M(atom='He .2 .3 .4', a=np.eye(3)*5, unit='Bohr',
                    basis=[[0, [1., 1.]], [0, [.4, 1.]]], pseudo='gth-pade',
                    mesh=[15]*3, precision=1e-8, verbose=0).view(Cell)
    kpts = cell.make_kpts([3, 1, 1])
    opt = ft_ao.FTOpt(cell, [3, 1, 1]).build()
    Gv = cell.get_Gv([3]*3)
    rhoG = cp.asarray(np.exp(-.3*np.einsum('gi,gi->g', Gv, Gv)),
                      dtype=np.complex128)
    args = (rhoG, Gv)
    gamma = opt.contract_rhoG(*args)
    gamma_batch = opt.contract_rhoG(*args, kpts=np.zeros((1, 3)))
    single = opt.contract_rhoG(*args, kpts=kpts.kpts[1])
    one = opt.contract_rhoG(*args, kpts=kpts.kpts[1:2])
    batch = opt.contract_rhoG(*args, kpts=kpts)
    sampling = opt.contract_rhoG(*args, kpts=KPoints(cell, kpts.kpts).build())
    cp.testing.assert_allclose(sampling, batch, atol=1e-10, rtol=0)
    assert gamma.shape == single.shape == (cell.nao, cell.nao)
    assert gamma_batch.shape == one.shape == (1, cell.nao, cell.nao)
    assert batch.shape == (3, cell.nao, cell.nao)
    assert gamma.dtype == np.float64
    assert single.dtype == one.dtype == batch.dtype == np.complex128
    cp.testing.assert_allclose(gamma, gamma_batch[0], atol=1e-10, rtol=0)
    cp.testing.assert_allclose(gamma, batch[0], atol=1e-10, rtol=0)
    cp.testing.assert_allclose(single, one[0], atol=1e-10, rtol=0)
    cp.testing.assert_allclose(single, batch[1], atol=1e-10, rtol=0)


def test_contract_auxvec_with_kpts():
    cell = pgto.M(atom='He .2 .3 .4', a=np.eye(3)*5, unit='Bohr',
                    basis=[[0, [1., 1.]], [0, [.4, 1.]]], pseudo='gth-pade',
                    mesh=[15]*3, precision=1e-8, verbose=0).view(Cell)
    kpts = cell.make_kpts([3, 1, 1])
    opt = int3c2e.SRInt3c2eOpt(cell, cell, omega=-.4, bvkmesh=[3, 1, 1]).build()
    args = (cp.ones(opt.auxcell.nao),)
    gamma = opt.contract_auxvec(*args)
    gamma_batch = opt.contract_auxvec(*args, kpts=np.zeros((1, 3)))
    single = opt.contract_auxvec(*args, kpts=kpts.kpts[1])
    one = opt.contract_auxvec(*args, kpts=kpts.kpts[1:2])
    batch = opt.contract_auxvec(*args, kpts=kpts)
    sampling = opt.contract_auxvec(*args, kpts=KPoints(cell, kpts.kpts).build())
    cp.testing.assert_allclose(sampling, batch, atol=1e-10, rtol=0)
    assert gamma.shape == single.shape == (cell.nao, cell.nao)
    assert gamma_batch.shape == one.shape == (1, cell.nao, cell.nao)
    assert batch.shape == (3, cell.nao, cell.nao)
    assert gamma.dtype == np.float64
    assert single.dtype == one.dtype == batch.dtype == np.complex128
    cp.testing.assert_allclose(gamma, gamma_batch[0], atol=1e-10, rtol=0)
    cp.testing.assert_allclose(gamma, batch[0], atol=1e-10, rtol=0)
    cp.testing.assert_allclose(single, one[0], atol=1e-10, rtol=0)
    cp.testing.assert_allclose(single, batch[1], atol=1e-10, rtol=0)


def test_pair_recontraction_gpu():
    cell = pyscf.M(
        atom='C 0 0 0', a=np.eye(3)*5,
        basis=[[2, [3., .3, -.1], [1., .6, .2], [.5, .2, .8]]])
    auxcell = cell.copy()
    auxcell.basis = [[0, [1., 1.]]]
    auxcell.build()
    opt = int3c2e.SRInt3c2eOpt(cell, auxcell, .3, [2, 1, 1]).build()
    rng = np.random.default_rng(12)
    for cart in (False, True):
        # This basis has one contraction group, which cannot fit in 128 pairs.
        with np.testing.assert_raises(AssertionError):
            opt.int3c2e_evaluator(ao_pair_batch_size=128)
        batches = opt.int3c2e_evaluator()[1]
        params, _, _ = int3c2e._pair_recontraction_info(
            opt.cell, batches, cart, 2)
        counts = int3c2e._count_ao_pairs(opt.cell, batches, True, 2)
        for dtype in (np.float64, np.complex128):
            with cp.cuda.Stream(non_blocking=True) as stream:
                for batch_id, count in enumerate(counts):
                    inp = rng.random((count, 7)).astype(dtype)
                    if dtype == np.complex128:
                        inp += 1j*rng.random(inp.shape)
                    inp_idx, offsets, coef, output_ids = params[batch_id]
                    ref = np.zeros((7, len(output_ids)), dtype=dtype)
                    out = cp.full((len(output_ids), 7), np.nan, dtype=dtype)
                    int3c2e._recontract_cderi_cpu(
                        ref, inp, inp_idx, offsets, coef)
                    int3c2e._recontract_cderi_gpu(
                        out, cp.asarray(inp), cp.asarray(inp_idx),
                        cp.asarray(offsets), cp.asarray(coef))
                    stream.synchronize()
                    np.testing.assert_allclose(out.get().T, ref, atol=1e-12, rtol=1e-12)


def test_fused_cart2sph_recontraction():
    # Check fused conversion and general contraction against CPU integrals.
    cell = pyscf.M(
        atom='He 0 0 0', a=np.eye(3)*5, precision=1e-10,
        basis=[[l, [2., .6, -.2], [.7, .4, .8]] for l in range(5)])
    auxcell = cell.copy()
    auxcell.basis = [[0, [1., 1.]]]
    auxcell.build()
    opt = int3c2e.SRInt3c2eOpt(cell, auxcell, .3, [1, 1, 1]).build()
    evaluate, batches, _ = opt.int3c2e_evaluator()
    params, addresses, _ = int3c2e._pair_recontraction_info(
        opt.cell, batches, False)
    values = cp.zeros((len(addresses), auxcell.nao))
    for batch_id, (inp_idx, offsets, coef, rows) in enumerate(params):
        integrals = evaluate(batch_id)[:, 0].dot(opt.auxcell.ctr_coeff)
        out = cp.empty((len(rows), auxcell.nao))
        int3c2e._recontract_cderi_gpu(
            out, integrals, cp.asarray(inp_idx), cp.asarray(offsets), cp.asarray(coef))
        values[rows] += out
    i, j = divmod(addresses, cell.nao)
    fused = cp.zeros((cell.nao, cell.nao, auxcell.nao))
    fused[i, j] = values
    fused[j, i] += values
    builder = rsdf_builder._RSGDFBuilder(cell, auxcell).build(omega=.3)
    reference = builder.gen_int3c_kernel(
        'int3c2e', aosym='s1', return_complex=True)().reshape(fused.shape)
    np.testing.assert_allclose(fused.get(), reference, atol=1e-9, rtol=1e-9)



def test_recontraction_gather_empty_pairs():
    # Primitive pair 1 and output pairs 1/3 have no contributions. Both other
    # output pairs receive contributions from more than one primitive pair.
    inp_idx = np.array([0, 2, 0, 2], dtype=np.int32)
    gather_offsets = np.array([0, 2, 2, 4, 4], dtype=np.int32)
    coef = np.array([.5, .3, -.2, .7])
    for empty in (False, True):
        indices = inp_idx[:0] if empty else inp_idx
        offsets = np.zeros_like(gather_offsets) if empty else gather_offsets
        weights = coef[:0] if empty else coef
        gather = (indices, offsets, weights)
        gather = tuple(cp.asarray(x) for x in gather)
        for dtype in (np.float64, np.complex128):
            inp = np.arange(21, dtype=np.float64).reshape(3, 7).astype(dtype)
            if dtype == np.complex128:
                inp *= 1+.4j
            ref = np.ones((7, 4), dtype=dtype)
            out = cp.asarray(ref.T.copy())
            expected = ref.copy()
            if not empty:
                expected[:,0] += .5*inp[0] + .3*inp[2]
                expected[:,2] += -.2*inp[0] + .7*inp[2]
            # Each slice must add only its own primitive contributions without
            # overwriting earlier slices or untouched output columns.
            for p0, p1 in ((0, 1), (1, 2), (2, 3)):
                int3c2e._recontract_cderi_cpu(
                    ref, inp[p0:p1], indices, offsets, weights, pair_start=p0)
            # GPU recontraction overwrites even untouched pairs and reused buffers.
            for scale in (1., 2.):
                int3c2e._recontract_cderi_gpu(out, cp.asarray(inp*scale), *gather)
                np.testing.assert_allclose(out.get().T, (expected-1)*scale,
                                           atol=1e-12, rtol=1e-12)
            np.testing.assert_allclose(ref, expected, atol=1e-12, rtol=1e-12)
            if empty:
                int3c2e._recontract_cderi_gpu(out, cp.empty((0, 7), dtype=dtype), *gather)
                np.testing.assert_array_equal(out.get(), 0.)

def test_leading_radius_screen():
    cell = pgto.Cell(atom='He 0 0 0; He 1.2 .7 .3', a=np.eye(3)*7,
                    unit='Bohr', basis=[[0, [.7, 1.]], [1, [.5, 1.]]],
                    precision=1e-9, verbose=0).build()
    aux = cell.copy()
    aux.basis = [[0, [.3, 1.]], [1, [.6, 1.]], [2, [.7, 1.]]]
    aux.build()
    for omega in (.1, .3):
        for scale in (3., 1e-100):
            options = dict(estimator_scale=scale, angular_cache='fixed',
                           aux_contraction=True)
            exact = sr_aux_e2(cell, aux, omega, lattice_tail='leading', **options)
            fast = sr_aux_e2(cell, aux, omega, lattice_tail='leading_radius', **options)
            cp.testing.assert_allclose(fast, exact, atol=2e-13, rtol=0)
            opt = int3c2e.SRInt3c2eOpt(cell, aux, omega, [1,1,1]).build()
            counts = []
            for mode in ('leading', 'leading_radius'):
                evaluator = opt.int3c2e_evaluator(
                    **options, lattice_tail=mode, _screening_profile='screen')[0]
                counts.append(evaluator().get())
            np.testing.assert_array_equal(counts[0], counts[1])
