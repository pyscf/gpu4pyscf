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

import itertools
import numpy as np
import cupy as cp
import pytest
from pyscf.pbc import gto
from gpu4pyscf.pbc import tools
from gpu4pyscf.pbc.df import FFTDF, KISDF, isdf


@pytest.fixture(scope='module')
def cell():
    return gto.M(a=np.eye(3)*3, atom='H 0 0 0; H 1.2 1.3 1.4',
                 basis='gth-szv', pseudo='gth-pade', mesh=[9]*3, verbose=0)


def density(nk, nao):
    t = cp.arange(nk*nao**2).reshape(nk, nao, nao)
    return (cp.sin(t) + 1j*cp.cos(t*t)) / nao


@pytest.mark.parametrize('partition', [None, 'voronoi'])
def test_jk(cell, partition):
    kpts = cell.make_kpts([3,1,1])
    df = KISDF(cell, kpts, ratio=8, partition=partition)
    d = density(len(kpts), cell.nao)
    ref = df.get_jk(d, hermi=0, kpts=kpts)
    batch = cp.stack([d, -d, 1j*d, d + d.conj()])
    for a, b, c in zip(ref, df.get_jk(batch, hermi=0), df.get_jk(d.conj(), hermi=0)):
        assert float(abs(a + b[1]).max()) < 1e-14
        assert float(abs(1j*a - b[2]).max()) < 1e-14
        assert float(abs(a + c - b[3]).max()) < 1e-14
        cp.testing.assert_allclose(a, b[0], atol=1e-14)
    # Contract independently over all pairs of k-points.
    x = df._x
    v = cp.fft.ifftn(df._kernels[0][1], axes=(0,1,2)).reshape(len(x), len(x[0]), -1)
    for k in range(len(x)):
        vk = sum(v[k-l] * (xl @ d[l] @ xl.conj().T) for l, xl in enumerate(x))
        assert float(abs(x[k].conj().T @ vk @ x[k] - ref[1][k]).max()) < 1e-12
    pivots = df._points.copy()
    df.reset().build()
    cp.testing.assert_array_equal(pivots, df._points)
    for a, b in zip(df.get_jk(d.get(), hermi=0, kpts_band=kpts[1]), ref):
        assert isinstance(a, np.ndarray)
        np.testing.assert_allclose(a, b[1].get(), atol=1e-13)


def test_ranges(cell):
    kpts = cell.make_kpts([2,1,1])
    df = KISDF(cell, kpts, exact_j=True)
    d = density(len(kpts), cell.nao)
    d = d + d.conj().swapaxes(-1,-2)
    j, k = df.get_jk(d, kpts=kpts)
    j0 = FFTDF(cell).get_jk(d, kpts=kpts, with_k=False)[0]
    cp.testing.assert_allclose(j, j0, atol=1e-12)
    with df.range_coulomb(-.11) as sr:
        ks = sr.get_jk(d, with_j=False)[1]
        with sr.range_coulomb(0) as bare:
            cp.testing.assert_allclose(bare.get_jk(d)[1], k, atol=1e-13)
        assert cell.omega == -.11
    assert cell.omega == 0
    kl = df.get_jk(d, omega=.11, with_j=False)[1]
    cp.testing.assert_allclose(k, ks+kl, atol=1e-11)
    cp.testing.assert_allclose(k, df.get_jk(d, omega=0)[1], atol=1e-13)
    assert df.get_jk(d, with_k=False)[1] is None
    j1 = df.get_jk(d*1j, hermi=0, with_k=False)[0]
    cp.testing.assert_allclose(j1, 1j*j0, atol=1e-12)


@pytest.mark.parametrize('a', [np.eye(3), np.array([[1.,0.,0.],[1.8,.7,0.],[.2,.1,1.]])])
def test_images(a):
    c = gto.M(a=3*a, atom='H 0 0 0; H 1.3 .8 1.1', basis='gth-szv',
              pseudo='gth-pade', mesh=[5]*3, verbose=0)
    coords = c.get_uniform_grids()
    images = np.array(list(itertools.product(range(-4, 5), repeat=3))) @ c.lattice_vectors()
    r = coords[:,None,None] - c.atom_coords()[:,None] - images
    ref = np.linalg.norm(r, axis=-1).min(axis=-1).argmin(axis=-1)
    labels = isdf._voronoi(c, cp.asarray(coords), coords.nbytes)
    np.testing.assert_array_equal(labels.get(), ref)


def test_gram(cell):
    mesh = (3,2,1)
    kpts = cell.make_kpts(mesh, with_gamma_point=False)
    fit = KISDF(cell, kpts)
    ao = fit._numint.eval_ao(cell, fit.grids.coords, kpts=kpts)
    x = ao[:,::100]
    s = ao @ x.conj().transpose(0,2,1)
    pairs = isdf.conjugate_kmesh_indices(mesh, return_pair=True)
    for q, qm, c in isdf._grams(ao, x, mesh, pairs, s.nbytes):
        shift = np.unravel_index(q, mesh)
        ref = cp.roll(s.reshape(*mesh, *s.shape[1:]), shift, axis=(0,1,2))
        ref = (s*ref.reshape(s.shape).conj()).sum(axis=0)
        cp.testing.assert_allclose(c, ref, atol=1e-14)


def test_projection(cell):
    # Direct least squares and reciprocal-space inner product for a complex q.
    kpts = cell.make_kpts([3,1,1])
    fit = KISDF(cell, kpts, ratio=2).build()
    coords = fit.grids.coords
    ao = fit._numint.eval_ao(cell, coords, kpts=kpts)
    products = cp.einsum('kgi,kgj->gkij', ao, cp.roll(ao, 1, axis=0).conj())
    products = products.reshape(len(coords), -1)
    samples = products[fit._points]
    m = samples @ samples.conj().T
    m += cp.eye(len(m)) * (isdf.METRIC_REG * m.diagonal().real.max())
    zeta = cp.linalg.solve(m.T, (products @ samples.conj().T).T)
    phase = cp.exp(-1j * (coords @ cp.asarray(kpts[1])))
    f = tools.fft(zeta * phase, cell.mesh)
    v = (f * tools.get_coulG(cell, kpts[1])) @ f.conj().T * (cell.vol/len(coords)**2)
    actual = cp.fft.ifftn(fit._kernels[0][1], axes=(0,1,2)).reshape(3, len(m), len(m))
    cp.testing.assert_allclose(actual[-1]*3, v, atol=1e-10, rtol=1e-10)
    cp.testing.assert_allclose(actual[1]*3, v.conj(), atol=1e-10, rtol=1e-10)


def test_ewald(cell):
    fit = KISDF(cell)
    d = cp.eye(cell.nao)
    k = fit.get_jk(d, with_j=False)[1]
    k1 = fit.get_jk(d, with_j=False, exxdiv='ewald')[1]
    s = cp.asarray(cell.pbc_intor('int1e_ovlp'))
    cp.testing.assert_allclose(k1-k, tools.madelung(cell)*(s @ s), atol=cell.precision)


def test_invalid(cell):
    with pytest.raises(ValueError, match='partition'):
        KISDF(cell, partition='invalid').build()
    with pytest.raises(ValueError, match='positive'):
        KISDF(cell, ratio=0).build()
    with pytest.raises(ValueError, match='uniform'):
        isdf._kmesh(cell, cell.make_kpts([3,1,1])[:-1])


def test_degenerate_shell():
    c = gto.M(a=np.eye(3)*4, atom='He 0 0 0', basis='gth-dzvp',
              pseudo='gth-pade', mesh=[9]*3, verbose=0)
    fit = KISDF(c, ratio=4).build()
    points = fit._points.get()
    xyz = np.unravel_index(points, c.mesh)
    for axes in itertools.permutations(xyz):
        image = np.ravel_multi_index(axes, c.mesh)
        np.testing.assert_array_equal(np.sort(points), np.sort(image))
    # A scalar charge cannot split the three Cartesian components of p.
    j, k = fit.get_jk(cp.eye(c.nao))
    for v in (j, k):
        p = v[-3:, -3:]
        cp.testing.assert_allclose(p, cp.eye(3)*p[0,0], atol=1e-12, rtol=0)


def test_gamma(cell):
    d = density(1, cell.nao)[0]
    fit = KISDF(cell)
    fit.max_memory = .1
    j, k = fit.get_jk(d, hermi=0)
    ref = FFTDF(cell)
    j0 = ref.get_jk(d.real, hermi=0, with_k=False)[0]
    j1 = ref.get_jk(d.imag, hermi=0, with_k=False)[0]
    k0 = ref.get_jk(d, hermi=0, with_j=False)[1]
    cp.testing.assert_allclose(j, j0 + 1j*j1, atol=1e-10, rtol=0)
    cp.testing.assert_allclose(k, k0, atol=1e-10, rtol=0)
    assert fit.get_jk(d.real)[1].dtype == cp.float64
    fit.exact_j = True
    transition = cp.stack([d.real, d.imag])[:,None,None]
    vj, vk = fit.get_jk(transition, hermi=0)
    assert vj.dtype == vk.dtype == cp.float64
    cp.testing.assert_allclose(vj[:,0,0], cp.stack([j0, j1]), atol=1e-12)
    fit.mesh = [7]*3
    fit.build()
    assert fit._points.max() < 7**3


def test_permutation(cell):
    kpts = cell.make_kpts([3,1,1], with_gamma_point=False)
    order = [2,0,1]
    d = density(len(kpts), cell.nao)
    ref = KISDF(cell, kpts).get_jk(d, hermi=0, exxdiv='ewald')
    fit = KISDF(cell, kpts[order])
    v = fit.get_jk(d[order], hermi=0, kpts=kpts[order], exxdiv='ewald')
    for a, b in zip(ref, v):
        cp.testing.assert_allclose(a[order], b, atol=1e-9)
    band = cell.make_kpts([2,1,1])[-1:]
    out = fit.get_jk(d, kpts=kpts, kpts_band=band, with_j=False)[1]
    v0 = FFTDF(cell).get_jk(d, kpts=kpts, kpts_band=band, with_j=False)[1]
    cp.testing.assert_allclose(out, v0, atol=1e-12)


def test_krks(cell):
    from pyscf.pbc import dft, tdscf
    kpts = cell.make_kpts([2,1,1])
    cpu = dft.KRKS(cell, kpts, xc='pbe0', exxdiv=None)
    gpu = cpu.to_gpu()
    gpu.chkfile = None
    gpu.with_df = KISDF(cell, gpu.kpts)
    gpu.kernel()
    assert gpu.converged
    # PySCF 2.8 KRKS.build reads the single-point kpt when rsjk is set.
    cpu.with_df.get_jk = gpu.with_df.get_jk
    cpu.chkfile = None
    cpu.kernel(dm0=gpu.make_rdm1().get())
    assert cpu.converged
    for solver in (tdscf.KTDA, tdscf.KTDDFT):
        td = solver(cpu)
        td.nstates = 1
        e = td.kernel()[0]
        assert np.all(td.converged) and e[0][0] > 0
    uks = dft.KUKS(cell, kpts, xc='hse06', exxdiv=None)
    uks.rsjk = gpu.with_df
    d = cpu.make_rdm1()
    dm = np.stack([d*.5, d*.5])
    vk = uks.get_k(cell, dm, omega=-.11)
    np.testing.assert_allclose(vk[0], vk[1], atol=1e-14)
