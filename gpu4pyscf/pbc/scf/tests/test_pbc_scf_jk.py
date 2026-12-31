# Copyright 2025 The PySCF Developers. All Rights Reserved.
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
import cupy as cp
from packaging.version import Version
import ctypes
import pyscf
import pytest
from pyscf import lib, gto
from pyscf.pbc.scf.rsjk import RangeSeparationJKBuilder
from pyscf.pbc.df import fft as fft_cpu
from pyscf.pbc.df import aft as aft_cpu
from pyscf.pbc.tools import pbc as pbctools
from gpu4pyscf.pbc.df import fft
from gpu4pyscf.pbc.scf import hf, uhf, ghf, khf, kuhf, kghf, rsjk
from gpu4pyscf.pbc.gto import int1e
from gpu4pyscf.pbc.tools.pbc import probe_charge_sr_coulomb
from gpu4pyscf.pbc.df import aft, aft_jk

def _check_gradient(grad, cell, eval_energy, disp=1e-4, tol=1e-7):
    atom_coords = cell.atom_coords()
    for ia, axis in [(0, 0), (0, 1), (1, 2)]:
        coords = atom_coords.copy()
        coords[ia, axis] += disp
        cell1 = cell.set_geom_(coords, unit='Bohr', inplace=False)
        e1 = eval_energy(cell1)

        coords[ia, axis] -= 2 * disp
        cell2 = cell.set_geom_(coords, unit='Bohr', inplace=False)
        e2 = eval_energy(cell2)
        assert abs((e1-e2)/(2*disp) - grad[ia,axis]) < tol

def _check_strain(sigma, cell, eval_energy, disp=1e-4, tol=1e-7):
    from gpu4pyscf.pbc.grad.rhf import _finite_diff_cells
    for (i, j) in [(0, 0), (0, 1), (2, 0), (2, 2)]:
        cell1, cell2 = _finite_diff_cells(cell, i, j, disp=disp)
        e1 = eval_energy(cell1)
        e2 = eval_energy(cell2)
        assert abs(sigma[i,j] - (e1-e2)/2/disp) < tol

def test_sr_vk_hermi1_gamma_point_vs_cpu():
    cell = pyscf.M(
        atom = '''
        O   0.000    0.    0.1174
        H   1.757    0.    0.4696
        H   0.757    0.    0.4696
        C   1.      1.    0.
        ''',
        a=np.eye(3)*6.,
        basis={'default': ('ccpvdz', [[3, [.5, 1]]]),
               'H': 'ccpvdz'}
    )

    np.random.seed(9)
    nao = cell.nao
    dm = np.random.rand(nao, nao)*.1 - .05
    dm = dm.dot(dm.T)
    vhfopt = rsjk.PBCJKMatrixOpt(cell, rsjk.OMEGA)
    vhfopt.exclude_dd_block = False
    vk = rsjk.get_k(cell, dm, hermi=1, vhfopt=vhfopt, omega=-rsjk.OMEGA, exxdiv='ewald').get()
    s = cell.pbc_intor('int1e_ovlp', hermi=1)
    fac = probe_charge_sr_coulomb(cell, rsjk.OMEGA)
    vk += np.einsum('ij,jk,kl->il', s, dm, s) * fac

    cell.precision = 1e-10
    cell.build(0, 0)
    with_rsjk = RangeSeparationJKBuilder(cell)
    with_rsjk.exclude_dd_block = False
    with_rsjk.allow_drv_nodddd = False
    omega = rsjk.OMEGA
    ref = with_rsjk.build(omega)._get_jk_sr(
        dm, hermi=1, kpts=np.zeros((1,3)), with_j=False)[0,0]
    assert abs(vk - ref).max() < 3e-8

def test_sr_vk_hermi1_kpts_vs_cpu():
    cell = pyscf.M(
        atom = '''
        O   0.000    0.    0.1174
        H   1.757    0.    0.4696
        H   0.757    0.    0.4696
        ''',
        a=np.eye(3)*6.,
        basis={'O': ('ccpvdz', [[3, [.5, 1]]]),
               'H': 'ccpvdz'}
    )

    kmesh = [3, 2, 1]
    kpts = cell.make_kpts(kmesh)
    dm = np.asarray(cell.pbc_intor('int1e_ovlp', kpts=kpts)) * .2
    vhfopt = rsjk.PBCJKMatrixOpt(cell, rsjk.OMEGA)
    vhfopt.exclude_dd_block = False
    vk = rsjk.get_k(cell, dm, hermi=1, kpts=kpts, vhfopt=vhfopt,
                    omega=-rsjk.OMEGA, exxdiv='ewald').get()
    s = np.array(cell.pbc_intor('int1e_ovlp', hermi=1, kpts=kpts))
    fac = probe_charge_sr_coulomb(cell, rsjk.OMEGA, kmesh) / len(kpts)
    vk += np.einsum('Kij,Kjk,Kkl->Kil', s, dm, s) * fac

    cell.precision = 1e-10
    cell.build(0, 0)
    with_rsjk = RangeSeparationJKBuilder(cell, kpts=kpts)
    with_rsjk.exclude_dd_block = False
    with_rsjk.allow_drv_nodddd = False
    omega = rsjk.OMEGA
    ref = with_rsjk.build(omega)._get_jk_sr(
        dm, hermi=1, kpts=kpts, with_j=False)[0,0]
    # Small errors might be due to the rcut, Ecut estimation in the CPU
    # implementation
    assert abs(vk - ref).max() < 1e-8

def test_sr_vk_hermi1_gamma_point_vs_fft():
    cell = pyscf.M(
        atom = '''
        O   0.000    0.    0.1174
        H   1.757    0.    0.4696
        H   0.757    0.    0.4696
        C   1.      1.    0.
        H   4.      0.    3.
        H   0.      1.    .6
        ''',
        a=np.eye(3)*4.,
        basis=[[0, [.25, 1]], [1, [.3, 1]]],
    )
    np.random.seed(9)
    nao = cell.nao
    dm = np.random.rand(nao, nao)*.1 - .05
    dm = dm.dot(dm.T)
    vhfopt = rsjk.PBCJKMatrixOpt(cell, rsjk.OMEGA)
    vhfopt.exclude_dd_block = False
    vk = rsjk.get_k(cell, dm, hermi=1, vhfopt=vhfopt,
                    omega=-rsjk.OMEGA, lr_factor=0, sr_factor=1).get()

    vhfopt = rsjk.PBCJKMatrixOpt(cell, rsjk.OMEGA)
    vk1 = rsjk.get_k(cell, dm, hermi=1, vhfopt=vhfopt,
                    omega=-rsjk.OMEGA, lr_factor=0, sr_factor=1).get()
    assert abs(vk - vk1).max() < 1e-8

    vhfopt = rsjk.PBCJKMatrixOpt(cell)
    vk1 = rsjk.get_k(cell, dm, hermi=1, vhfopt=vhfopt,
                    omega=-rsjk.OMEGA, lr_factor=0, sr_factor=1).get()
    assert abs(vk - vk1).max() < 1e-8

    cell.precision = 1e-10
    cell.build(0, 0)
    cell.omega = -rsjk.OMEGA
    ref = fft.FFTDF(cell).get_jk(dm, with_j=False)[1].get()
    assert abs(vk - ref).max() < 1e-8

def test_sr_vk_hermi1_kpts_vs_fft():
    cell = pyscf.M(
        atom = '''
        O   0.000    0.    0.1174
        H   1.757    0.    0.4696
        H   0.757    0.    0.4696
        C   1.      1.    0.
        H   4.      0.    3.
        H   0.      1.    .6
        ''',
        a=np.eye(3)*4.,
        basis=[[0, [.25, 1]], [1, [.3, 1]]],
    )
    kpts = cell.make_kpts([3,2,1])
    # Test is_real == True
    dm = np.asarray(cell.pbc_intor('int1e_ovlp', kpts=kpts)) * .2
    cell.omega = -rsjk.OMEGA
    vhfopt = rsjk.PBCJKMatrixOpt(cell, rsjk.OMEGA)
    vhfopt.exclude_dd_block = False
    vk = rsjk.get_k(cell, dm, hermi=1, kpts=kpts, vhfopt=vhfopt, omega=-rsjk.OMEGA).get()

    cell.precision = 1e-10
    cell.build(0, 0)
    cell.omega = -rsjk.OMEGA
    ref = fft.FFTDF(cell, kpts=kpts).get_jk(dm, with_j=False, kpts=kpts)[1].get()
    assert abs(vk - ref).max() < 1e-8

    # Test is_real == False
    nkpts = len(kpts)
    np.random.seed(9)
    nao = cell.nao
    dm = np.random.rand(nkpts, nao, nao)*.2
    dm = dm + np.random.rand(nkpts, nao, nao)*.1j
    dm = dm + dm.conj().transpose(0,2,1)
    vk = rsjk.get_k(cell, dm, hermi=1, kpts=kpts, vhfopt=vhfopt, omega=-rsjk.OMEGA).get()

    ref = fft.FFTDF(cell, kpts=kpts).get_jk(dm, hermi=1, kpts=kpts, with_j=False)[1].get()
    assert abs(vk - ref).max() < 1e-8

def test_sr_vk_hermi0_gamma_point_vs_fft():
    cell = pyscf.M(
        atom = '''
        O   0.000    0.    0.1174
        H   1.757    0.    0.4696
        H   0.757    0.    0.4696
        C   1.      1.    0.
        H   4.      0.    3.
        H   0.      1.    .6
        ''',
        a=np.eye(3)*4.,
        basis=[[0, [.35, 1]], [1, [.3, 1]]],
    )
    np.random.seed(9)
    nao = cell.nao
    dm = np.random.rand(nao, nao)*.2
    vhfopt = rsjk.PBCJKMatrixOpt(cell, rsjk.OMEGA)
    vhfopt.exclude_dd_block = False
    vk = rsjk.get_k(cell, dm, hermi=0, vhfopt=vhfopt, omega=-rsjk.OMEGA).get()

    cell.precision = 1e-10
    cell.build(0, 0)
    cell.omega = -rsjk.OMEGA
    ref = fft.FFTDF(cell).get_jk(dm, hermi=0, with_j=False)[1].get()
    assert abs(vk - ref).max() < 1e-8

def test_sr_vk_hermi0_kpts_vs_fft():
    cell = pyscf.M(
        atom = '''
        O   0.000    0.    0.1174
        H   1.757    0.    0.4696
        H   0.757    0.    0.4696
        C   1.      1.    0.
        H   4.      0.    3.
        H   0.      1.    .6
        ''',
        a=np.eye(3)*4.,
        basis=[[0, [.25, 1]], [1, [.3, 1]]],
    )
    kpts = cell.make_kpts([3,2,1])
    nkpts = len(kpts)
    np.random.seed(9)
    nao = cell.nao
    # Test is_real == True
    dm = np.random.rand(nkpts, nao, nao)*.2
    dm[4:6] = dm[2:4].conj()
    vhfopt = rsjk.PBCJKMatrixOpt(cell, rsjk.OMEGA)
    vhfopt.exclude_dd_block = False
    vk = rsjk.get_k(cell, dm, hermi=0, kpts=kpts, vhfopt=vhfopt, omega=-rsjk.OMEGA).get()

    cell.omega = -rsjk.OMEGA
    ref = fft.FFTDF(cell, kpts=kpts).get_jk(dm, hermi=0, kpts=kpts, with_j=False)[1].get()
    assert abs(vk - ref).max() < 1e-8

    # Test is_real == False
    dm = np.random.rand(nkpts, nao, nao)*.2
    dm = dm + np.random.rand(nkpts, nao, nao)*.1j
    vhfopt = rsjk.PBCJKMatrixOpt(cell, rsjk.OMEGA).build()
    vk = rsjk.get_k(cell, dm, hermi=0, kpts=kpts, vhfopt=vhfopt, omega=-rsjk.OMEGA).get()

    ref = fft.FFTDF(cell, kpts=kpts).get_jk(dm, hermi=0, kpts=kpts, with_j=False)[1].get()
    assert abs(vk - ref).max() < 1e-8


@pytest.mark.parametrize('exxdiv', [None, 'ewald'])
@pytest.mark.parametrize('omega', [None, 0.5, -0.5])
def test_fft_vk_equivalent_bands(exxdiv, omega):
    # Converge the FFT boundary and grid overlap against PySCF 2.8's analytic Ewald correction.
    cell = pyscf.M(
        atom='H 0 0 0; H .73 0 0',
        a=np.eye(3) * 3.2,
        mesh=[37] * 3,
        basis='gth-szv',
        pseudo='gth-pbe',
        precision=1e-12,
        verbose=0,
    )
    kpts = cell.make_kpts([2, 1, 1], wrap_around=False)
    bands = cell.get_abs_kpts(np.array([[-0.5, 0, 0], [0.17, 0, 0], [0.5, 0, 0]]))
    dm = np.array([np.diag([0.1, 0.35]), np.diag([0.3, 0.29])])
    kwargs = dict(kpts=kpts, with_j=False, omega=omega, exxdiv=exxdiv)
    vk = fft.FFTDF(cell, kpts).get_jk(cp.asarray(dm), kpts_band=bands, **kwargs)[1].get()
    np.testing.assert_allclose(vk[0], vk[2], atol=1e-10, rtol=0, equal_nan=False)

    # Older FFTDF matches Ewald corrections by Cartesian coordinates only.
    if Version(pyscf.__version__) < Version('2.14'):
        bands[0] = bands[2]
    ref = fft_cpu.FFTDF(cell, kpts).get_jk(dm, kpts_band=bands, **kwargs)[1]
    np.testing.assert_allclose(vk, ref, atol=1e-10, rtol=0, equal_nan=False)


def test_vk_hermi1_gamma_point_vs_fft():
    cell = pyscf.M(
        atom = '''
        O   0.000    0.    0.1174
        H   1.757    0.    0.4696
        H   0.757    0.    0.4696
        C   1.      1.    0.
        H   4.      0.    3.
        H   0.      1.    .6
        ''',
        a=np.eye(3)*4.,
        basis=[[0, [.55, .5, .1], [.35, .6, .2], [.1, .1, .8]], [1, [.3, 1]]],
    )
    np.random.seed(9)
    nao = cell.nao
    dm = np.random.rand(nao, nao)*.1 - .05
    dm = dm.dot(dm.T)
    vk = rsjk.get_k(cell, dm, hermi=1, exxdiv='ewald').get()

    cell.precision = 1e-10
    cell.build(0, 0)
    ref = fft.FFTDF(cell).get_jk(dm, with_j=False, exxdiv='ewald')[1].get()
    assert abs(vk - ref).max() < 1e-8

def test_vk_hermi1_kpts_vs_fft():
    cell = pyscf.M(
        atom = '''
        O   0.000    0.    0.1174
        H   1.757    0.    0.4696
        H   0.757    0.    0.4696
        C   1.      1.    0.
        ''',
        a=np.eye(3)*4.,
        basis=[[0, [.55, .5, .1], [.35, .6, .2], [.15, .1, .8]], [1, [.3, 1]]],
    )
    kpts = cell.make_kpts([3,2,1])
    dm = np.asarray(cell.pbc_intor('int1e_ovlp', kpts=kpts)) * .2
    vhfopt = rsjk.PBCJKMatrixOpt(cell, 0.7).build()
    vk = rsjk.get_k(cell, dm, hermi=1, kpts=kpts, exxdiv='ewald', vhfopt=vhfopt).get()

    cell.precision = 1e-10
    cell.build(0, 0)
    ref = fft.FFTDF(cell).get_jk(dm, hermi=1, with_j=False, kpts=kpts, exxdiv='ewald')[1].get()
    assert abs(vk - ref).max() < 1e-8

def test_vj_hermi1_gamma_point_vs_fft():
    cell = pyscf.M(
        atom = '''
        O   0.000    0.    0.1174
        H   1.757    0.    0.4696
        H   0.757    0.    0.4696
        C   1.      1.    0.
        H   4.      0.    3.
        H   0.      1.    .6
        ''',
        a=np.eye(3)*4.,
        basis=[[0, [.15, 1]], [1, [.3, 1]]],
    )
    np.random.seed(9)
    nao = cell.nao
    dm = np.random.rand(nao, nao)*.1 - .05
    dm = dm.dot(dm.T)
    vhfopt = rsjk.PBCJKMatrixOpt(cell, 0.7)
    vj = rsjk.get_j(cell, dm, vhfopt=vhfopt).get()

    cell.precision = 1e-10
    cell.build(0, 0)
    ref = fft.FFTDF(cell).get_jk(dm, with_k=False)[0].get()
    assert abs(vj - ref).max() < 1e-8

def test_vj_hermi1_kpts_vs_fft():
    cell = pyscf.M(
        atom = '''
        O   0.000    0.    0.1174
        H   1.757    0.    0.4696
        H   0.757    0.    0.4696
        C   1.      1.    0.
        H   4.      0.    3.
        H   0.      1.    .6
        ''',
        a=np.eye(3)*4.,
        basis=[[0, [.25, 1]], [1, [.3, 1]]],
    )
    kpts = cell.make_kpts([3,2,1])
    dm = np.asarray(cell.pbc_intor('int1e_ovlp', kpts=kpts)) * .2
    vj = rsjk.get_j(cell, dm, hermi=1, kpts=kpts).get()

    cell.precision = 1e-10
    cell.build(0, 0)
    ref = fft.FFTDF(cell, kpts=kpts).get_jk(
        dm, hermi=1, with_k=False, kpts=kpts)[0].get()
    assert abs(vj - ref).max() < 1e-8

def test_vk_hermi1_kpts_vs_aft():
    cell = pyscf.M(
        atom = '''
        C   0.000    0.    0.1174
        C   1.757    0.    0.4696
        C   0.757    0.    0.4696
        C   1.      1.    0.
        ''',
        a=np.eye(3)*3.,
        basis=[[0, [2.05, 1]], [1, [.9, 1]]],
    )
    kpts = cell.make_kpts([3,1,1])
    dm = cp.asarray(cell.pbc_intor('int1e_ovlp', kpts=kpts)) * .2
    try:
        bak = aft_jk.get_avail_mem
        aft_jk.get_avail_mem = lambda **kw: 100000000
        vk = rsjk.get_k(cell, dm, hermi=1, kpts=kpts, exxdiv='ewald')
    finally:
        aft_jk.get_avail_mem = bak

    mydf = aft.AFTDF(cell)
    ref = mydf.get_jk(dm, hermi=1, kpts=kpts, exxdiv='ewald', with_j=False)[1]
    assert abs(vk - ref).max().get() < 1e-8

def test_vk_hermi0_gamma_point_vs_fft():
    cell = pyscf.M(
        atom = '''
        O   0.000    0.    0.1174
        H   1.757    0.    0.4696
        H   0.757    0.    0.4696
        C   1.      1.    0.
        H   4.      0.    3.
        H   0.      1.    .6
        ''',
        a=np.eye(3)*4.,
        basis=[[0, [.25, 1]], [1, [.3, 1]]],
    )
    np.random.seed(9)
    nao = cell.nao
    dm = np.random.rand(nao, nao)*.2
    vk = rsjk.get_k(cell, dm, hermi=0).get()

    cell.precision = 1e-10
    cell.build(0, 0)
    ref = fft.FFTDF(cell).get_jk(dm, hermi=0, with_j=False)[1].get()
    assert abs(vk - ref).max() < 3e-8

def test_vk_hermi0_kpts_vs_fft():
    cell = pyscf.M(
        atom = '''
        O   0.000    0.    0.1174
        H   1.757    0.    0.4696
        H   0.757    0.    0.4696
        C   1.      1.    0.
        H   4.      0.    3.
        H   0.      1.    .6
        ''',
        a=np.eye(3)*4.,
        basis=[[0, [.25, 1]], [1, [.3, 1]]],
    )
    kpts = cell.make_kpts([3,2,1])
    nkpts = len(kpts)
    np.random.seed(9)
    nao = cell.nao
    dm = np.random.rand(nkpts, nao, nao)*.2
    dm[4:6] = dm[2:4].conj()
    vk = rsjk.get_k(cell, dm, hermi=0, kpts=kpts).get()

    cell.precision = 1e-10
    cell.build(0, 0)
    ref = fft.FFTDF(cell, kpts=kpts).get_jk(
        dm, hermi=0, kpts=kpts, with_j=False)[1].get()
    assert abs(vk - ref).max() < 1e-8

def test_ejk_sr_derivatives_gamma_point():
    cell = pyscf.M(
        atom = '''
        H   1.757    0.    0.4696
        H   0.757    0.    0.4696
        O   1.      1.    0.
        H   4.      0.    3.
        H   0.      1.    .6
        ''',
        a=np.eye(3)*4.,
        basis={'H': [[0, [.25, 1]], [1, [.3, 1]]],
               'O': [[0, [.3,  1]], [2, [.2, 1]]]},
    )
    dm = cell.pbc_intor('int1e_ovlp')
    omega = 0.3
    with_rsjk = rsjk.PBCJKMatrixOpt(cell)
    with_rsjk.exclude_dd_block = False
    ejk = with_rsjk._get_ejk_derivatives(
        dm, j_factor=1, exxdiv=None, omega=omega, lr_factor=0, sr_factor=1)
    assert abs(ejk[:-3].sum(axis=0)).max() < 1e-8

    with_rsjk = rsjk.PBCJKMatrixOpt(cell, omega=omega)
    with_rsjk.exclude_dd_block = False
    ek = with_rsjk._get_ejk_derivatives(
        dm, j_factor=0, exxdiv=None, omega=omega, lr_factor=0, sr_factor=1)
    assert abs(ek[:-3].sum(axis=0)).max() < 1e-8

    vj = fft_cpu.FFTDF(cell).get_j_e1(dm)
    cell.omega = -omega
    vk = fft_cpu.FFTDF(cell).get_k_e1(dm, exxdiv=None)
    vhf = vj - vk * .5
    aoslices = cell.aoslice_by_atom()
    ref = np.empty((cell.natm, 3))
    for i in range(cell.natm):
        p0, p1 = aoslices[i, 2:]
        ref[i] = np.einsum('xpq,qp->x', vhf[:,p0:p1], dm[:,p0:p1])
    ref *= 2
    assert abs(ejk[:-3] - ref).max() < 1e-6

    for i in range(cell.natm):
        p0, p1 = aoslices[i, 2:]
        ref[i] = np.einsum('xpq,qp->x', vk[:,p0:p1], dm[:,p0:p1]) * -.5
    ref *= 2
    assert abs(ek[:-3] - ref).max() < 1e-6

    def eval_ejk(cell1):
        cell1.omega = 0
        vj = fft.FFTDF(cell1).get_jk(dm, hermi=1, with_k=False)[0]
        cell1.omega = -omega
        _, vk = fft.FFTDF(cell1).get_jk(dm, hermi=1, exxdiv=None, with_j=False)
        return cp.einsum('ij,ji->', vj-.5*vk, cp.asarray(dm)).real * .5
    _check_strain(ejk[-3:], cell, eval_ejk, tol=1e-6)

    def eval_ejk(cell1):
        cell1.omega = -omega
        _, vk = fft.FFTDF(cell1).get_jk(dm, hermi=1, exxdiv=None, with_j=False)
        return cp.einsum('ij,ji->', vk, dm).real * -.5 * .5
    _check_strain(ek[-3:], cell, eval_ejk, tol=2e-6)

def test_ejk_sr_derivatives_kpts_high_cost():
    cell = pyscf.M(
        atom = '''
        H   1.757    0.    0.4696
        H   0.757    0.    0.4696
        O   1.      1.    0.
        H   4.      0.    3.
        H   0.      1.    .6
        ''',
        a=np.eye(3)*4.,
        basis={'H': [[0, [.35, 1]], [1, [.3, 1]]],
               'O': [[0, [.35, 1]], [2, [.3, 1]]]},
    )
    kmesh = [3,1,1]
    kpts = cell.make_kpts(kmesh)
    dm = np.asarray(cell.pbc_intor('int1e_ovlp', kpts=kpts))
    if Version(pyscf.__version__) > Version('2.11'):
        exxdiv = 'ewald'
    else:
        exxdiv = None
    omega = 0.3
    with_rsjk = rsjk.PBCJKMatrixOpt(cell, omega)
    with_rsjk.exclude_dd_block = False
    with_rsjk.build(kpts=kpts)
    ejk = with_rsjk._get_ejk_derivatives(
        dm, kpts=kpts, exxdiv=exxdiv, omega=omega, j_factor=0, lr_factor=0, sr_factor=1)
    assert abs(ejk[:-3].sum(axis=0)).max() < 1e-8

    cell.omega = -omega
    vk = fft_cpu.FFTDF(cell, kpts=kpts).get_k_e1(dm, kpts=kpts, exxdiv=exxdiv)
    vhf = -.5 * vk
    aoslices = cell.aoslice_by_atom()
    ref = np.empty((cell.natm, 3))
    for i in range(cell.natm):
        p0, p1 = aoslices[i, 2:]
        ref[i] = np.einsum('xkpq,kqp->x', vhf[:,:,p0:p1], dm[:,:,p0:p1]).real
    ref *= 2 / len(kpts)
    # Reduced accuracy because integral screening is set to cell.precision**.5 in rsjk
    assert abs(ejk[:-3] - ref).max() < 1e-6

    def eval_ejk(cell1):
        cell1.omega = -omega
        kpts1 = cell1.make_kpts(kmesh)
        nkpts = len(kpts1)
        _, vk = fft.FFTDF(cell1, kpts=kpts1).get_jk(
            dm, hermi=1, kpts=kpts1, exxdiv=exxdiv, with_j=False)
        return cp.einsum('kij,kji->', vk, dm).real *-.5 * .5 / nkpts
    _check_strain(ejk[-3:], cell, eval_ejk, tol=1e-6)

def test_ejk_ip1_per_atom_gamma_point():
    cell = pyscf.M(
        atom = '''
        O   0.000    0.    0.1174
        C   1.      1.    0.
        H   4.      0.    3.
        H   0.      1.    .6
        ''',
        a=np.eye(3)*4.,
        basis=[[0, [.15, 1]], [1, [.3, 1]]],
    )
    kpt = np.zeros(3)
    np.random.seed(9)
    nao = cell.nao
    dm = np.random.rand(2, nao, nao) * .5
    dm = np.array([dm[0].dot(dm[0].T), dm[1].dot(dm[1].T)])

    with_rsjk = rsjk.PBCJKMatrixOpt(cell, 0.7).build()
    ejk = with_rsjk._get_ejk_derivatives(dm[0], kpts=kpt)[:-3]
    assert abs(ejk.sum(axis=0)).max() < 1e-8

    pcell = cell.copy()
    pcell.precision = 1e-10
    pcell.build(0, 0)
    with_fft = fft_cpu.FFTDF(pcell)
    vj, vk = with_fft.get_jk_e1(dm[0])
    vhf = vj - vk*.5
    aoslices = cell.aoslice_by_atom()
    ref = np.empty((cell.natm, 3))
    for i in range(cell.natm):
        p0, p1 = aoslices[i, 2:]
        ref[i] = np.einsum('xpq,qp->x', vhf[:,p0:p1], dm[0,:,p0:p1])
    ref *= 2
    assert abs(ejk - ref).max() < 1e-6

    if Version(pyscf.__version__) > Version('2.11'):
        exxdiv = 'ewald'
    else:
        exxdiv = None
    ejk = with_rsjk._get_ejk_derivatives(dm, kpts=kpt, exxdiv=exxdiv)[:-3]
    assert abs(ejk.sum(axis=0)).max() < 1e-8

    vj, vk = with_fft.get_jk_e1(dm, exxdiv=exxdiv)
    vhf = vj[:,:1] + vj[:,1:] - vk
    aoslices = cell.aoslice_by_atom()
    ref = np.empty((cell.natm, 3))
    for i in range(cell.natm):
        p0, p1 = aoslices[i, 2:]
        ref[i] = np.einsum('xnpq,nqp->x', vhf[:,:,p0:p1], dm[:,:,p0:p1])
    ref *= 2
    assert abs(ejk - ref).max() < 1e-6

def test_ejk_ip1_per_atom_kpts_high_cost():
    cell = pyscf.M(
        atom = '''
        O   0.000    0.    0.1174
        C   1.      1.    0.
        H   4.      0.    3.
        H   0.      1.    .6
        ''',
        a=np.eye(3)*4.,
        basis=[[0, [.15, 1]], [1, [.3, 1]]],
    )
    kpts = cell.make_kpts([3,2,1])
    dm = np.asarray(cell.pbc_intor('int1e_ovlp', kpts=kpts))
    with_rsjk = rsjk.PBCJKMatrixOpt(cell, 0.7).build()
    ejk = with_rsjk._get_ejk_derivatives(dm, kpts=kpts, exxdiv=None)[:-3]
    assert abs(ejk.sum(axis=0)).max() < 1e-8

    nkpts = len(kpts)
    def eval_ejk(cell):
        with_rsjk = rsjk.PBCJKMatrixOpt(cell, 0.7).build()
        vj = rsjk.get_j(cell, dm, 1, kpts, vhfopt=with_rsjk)
        vk = rsjk.get_k(cell, dm, 1, kpts, vhfopt=with_rsjk)
        return cp.einsum('kpq,kqp->', vj-vk*.5, dm).real.get() / (2*nkpts)
    _check_gradient(ejk, cell, eval_ejk)

    vj, vk = fft_cpu.FFTDF(cell, kpts=kpts).get_jk_e1(dm, kpts=kpts, exxdiv=None)
    vhf = vj - vk * .5
    aoslices = cell.aoslice_by_atom()
    ref = np.empty((cell.natm, 3))
    for i in range(cell.natm):
        p0, p1 = aoslices[i, 2:]
        ref[i] = np.einsum('xkpq,kqp->x', vhf[:,:,p0:p1], dm[:,:,p0:p1]).real
    ref /= len(kpts)
    ref *= 2
    assert abs(ejk - ref).max() < 1e-7

    def rsjk_deriv(dm, omega, exxdiv, lr_factor, sr_factor):
        with_rsjk = rsjk.PBCJKMatrixOpt(cell, 0.7).build(kpts=kpts)
        de = with_rsjk._get_ejk_derivatives(
            dm, kpts=kpts, omega=omega, lr_factor=lr_factor, sr_factor=sr_factor, exxdiv=exxdiv)
        return de[:-3]

    # exxdiv=None, omega != 0, lr != 0, sr == 0
    omega = 0.5
    exxdiv = None
    lr_factor = 0
    sr_factor = 0.8
    ejk = rsjk_deriv(dm, omega, exxdiv, lr_factor, sr_factor)
    mydf = aft.AFTDF(cell)
    ref = aft_jk.get_ej_ip1(mydf, dm, kpts=kpts)
    ref-= aft_jk.get_ek_ip1(mydf, dm, kpts=kpts, omega=-omega, exxdiv=exxdiv) * .5 * sr_factor
    assert abs(ref - ejk).max() < 1e-6

    # exxdiv='ewald', omega != 0, lr != 0, sr == 0
    omega = 0.5
    exxdiv = 'ewald'
    lr_factor = 0
    sr_factor = 0.8
    ejk = rsjk_deriv(dm, omega, exxdiv, lr_factor, sr_factor)
    mydf = aft.AFTDF(cell)
    ref = aft_jk.get_ej_ip1(mydf, dm, kpts=kpts)
    ref-= aft_jk.get_ek_ip1(mydf, dm, kpts=kpts, omega=-omega, exxdiv=exxdiv) * .5 * sr_factor
    assert abs(ref - ejk).max() < 1e-6

    # exxdiv=None, omega != 0, lr != 0, sr == 0
    omega = 0.5
    exxdiv = None
    lr_factor = 0.8
    sr_factor = 0
    ejk = rsjk_deriv(dm, omega, exxdiv, lr_factor, sr_factor)
    mydf = aft.AFTDF(cell)
    ref = aft_jk.get_ej_ip1(mydf, dm, kpts=kpts)
    ref-= aft_jk.get_ek_ip1(mydf, dm, kpts=kpts, omega=omega, exxdiv=exxdiv) * .5 * lr_factor
    assert abs(ref - ejk).max() < 1e-6

    # exxdiv='ewald', omega != 0, lr != 0, sr == 0
    omega = 0.5
    exxdiv = 'ewald'
    lr_factor = 0.8
    sr_factor = 0
    ejk = rsjk_deriv(dm, omega, exxdiv, lr_factor, sr_factor)
    mydf = aft.AFTDF(cell)
    ref = aft_jk.get_ej_ip1(mydf, dm, kpts=kpts)
    ref-= aft_jk.get_ek_ip1(mydf, dm, kpts=kpts, omega=omega, exxdiv=exxdiv) * .5 * lr_factor
    assert abs(ref - ejk).max() < 1e-6

    # exxdiv=None, omega != 0, lr != 0, sr != 0
    omega = 0.5
    exxdiv = None
    lr_factor = 0.5
    sr_factor = 0.8
    ejk = rsjk_deriv(dm, omega, exxdiv, lr_factor, sr_factor)
    mydf = aft.AFTDF(cell)
    ref = aft_jk.get_ej_ip1(mydf, dm, kpts=kpts)
    ref-= aft_jk.get_ek_ip1(mydf, dm, kpts=kpts, omega=omega, exxdiv=exxdiv) * .5 * lr_factor
    ref-= aft_jk.get_ek_ip1(mydf, dm, kpts=kpts, omega=-omega, exxdiv=exxdiv) * .5 * sr_factor
    assert abs(ref - ejk).max() < 1e-6

    # exxdiv='ewald', omega != 0, lr != 0, sr != 0
    omega = 0.5
    exxdiv = 'ewald'
    lr_factor = 0.5
    sr_factor = 0.8
    ejk = rsjk_deriv(dm, omega, exxdiv, lr_factor, sr_factor)
    mydf = aft.AFTDF(cell)
    ref = aft_jk.get_ej_ip1(mydf, dm, kpts=kpts)
    ref-= aft_jk.get_ek_ip1(mydf, dm, kpts=kpts, omega=omega, exxdiv=exxdiv) * .5 * lr_factor
    ref-= aft_jk.get_ek_ip1(mydf, dm, kpts=kpts, omega=-omega, exxdiv=exxdiv) * .5 * sr_factor
    assert abs(ref - ejk).max() < 1e-6

    # exxdiv='ewald', rsjk_omega = omega != 0, lr != 0, sr == 0
    omega = 0.5
    exxdiv = 'ewald'
    lr_factor = 0.8
    sr_factor = 0.
    with_rsjk = rsjk.PBCJKMatrixOpt(cell, omega).build(kpts=kpts)
    ejk = with_rsjk._get_ejk_derivatives(
        dm, kpts=kpts, omega=omega, lr_factor=lr_factor, sr_factor=sr_factor, exxdiv=exxdiv)[:-3]
    mydf = aft.AFTDF(cell)
    ref = aft_jk.get_ej_ip1(mydf, dm, kpts=kpts)
    ref-= aft_jk.get_ek_ip1(mydf, dm, kpts=kpts, omega=omega, exxdiv=exxdiv) * .5 * lr_factor
    assert abs(ref - ejk).max() < 1e-6

    # exxdiv='ewald', rsjk_omega = omega != 0, lr == 0, sr != 0
    omega = 0.5
    exxdiv = 'ewald'
    lr_factor = 0.
    sr_factor = 0.8
    with_rsjk = rsjk.PBCJKMatrixOpt(cell, omega).build(kpts=kpts)
    ejk = with_rsjk._get_ejk_derivatives(
        dm, kpts=kpts, omega=omega, lr_factor=lr_factor, sr_factor=sr_factor, exxdiv=exxdiv)[:-3]
    mydf = aft.AFTDF(cell)
    ref = aft_jk.get_ej_ip1(mydf, dm, kpts=kpts)
    ref-= aft_jk.get_ek_ip1(mydf, dm, kpts=kpts, omega=-omega, exxdiv=exxdiv) * .5 * sr_factor
    assert abs(ref - ejk).max() < 1e-6

    # exxdiv='ewald', rsjk_omega = omega != 0, lr != 0, sr != 0
    omega = 0.5
    exxdiv = 'ewald'
    lr_factor = 0.8
    sr_factor = 0.5
    with_rsjk = rsjk.PBCJKMatrixOpt(cell, omega).build(kpts=kpts)
    ejk = with_rsjk._get_ejk_derivatives(
        dm, kpts=kpts, omega=omega, lr_factor=lr_factor, sr_factor=sr_factor, exxdiv=exxdiv)[:-3]
    mydf = aft.AFTDF(cell)
    ref = aft_jk.get_ej_ip1(mydf, dm, kpts=kpts)
    ref-= aft_jk.get_ek_ip1(mydf, dm, kpts=kpts, omega=omega, exxdiv=exxdiv) * .5 * lr_factor
    ref-= aft_jk.get_ek_ip1(mydf, dm, kpts=kpts, omega=-omega, exxdiv=exxdiv) * .5 * sr_factor
    assert abs(ref - ejk).max() < 1e-6

def test_ejk_sr_strain_deriv():
    a = np.eye(3) * 6.
    np.random.seed(5)
    a += np.random.rand(3, 3) - .5
    cell = pyscf.M(
        atom='He 1 1 1; He 2 1.5 2.4',
        basis=[[0, [1.5, 1]]], a=a, unit='Bohr')

    omega = 0.3
    ### gamma point calculations
    nao = cell.nao
    dm = np.random.rand(nao, nao) - .5
    dm = dm.dot(dm.T)
    with_rsjk = rsjk.PBCJKMatrixOpt(cell, omega)
    with_rsjk.exclude_dd_block = False
    with_rsjk.build()
    sigma = with_rsjk._get_ejk_sr_derivatives(dm, omega=-omega)[-3:]
    #sigma_w_exxdiv = with_rsjk._get_ejk_sr_derivatives(dm, exxdiv='ewald')[-3:]

    Ls = cell.get_lattice_Ls(rcut=cell.rcut+4)
    Ls = Ls[np.argsort(np.linalg.norm(Ls-.1, axis=1))]
    scell = cell.copy()
    scell = pbctools._build_supcell_(scell, cell, Ls)
    scell.omega = -omega
    nimgs = len(Ls)
    aoslices = cell.aoslice_by_atom()
    ao_repeats = aoslices[:,3] - aoslices[:,2]
    bas_coords = np.repeat(cell.atom_coords(), ao_repeats, axis=0)
    sc_eri = scell.intor('int2e_ip1').reshape(3,nimgs,nao,nimgs,nao,nimgs,nao,nimgs,nao)
    eri1 = np.einsum('xokplinj,oky->xyijkl', sc_eri[:,:,:,:,:,0], bas_coords+Ls[:,None])
    eri1+= np.einsum('xplokinj,ply->xyijkl', sc_eri[:,:,:,:,:,0], bas_coords+Ls[:,None])
    eri1+= np.einsum('xinjokpl,iy->xyijkl', sc_eri[:,0], bas_coords)
    eri1+= np.einsum('xnjiokpl,njy->xyijkl', sc_eri[:,:,:,0], bas_coords+Ls[:,None])
    ej = -.5 * np.einsum('xyijkl,ji,lk->xy', eri1, dm, dm)
    ek = -.5 * np.einsum('xyijkl,jk,li->xy', eri1, dm, dm)
    #ref_w_exxdiv = ej - ek*.5

    #wcoulG_SR_at_G0 = np.pi/scell.omega**2/cell.vol
    #sc_s1 = scell.intor('int1e_ipovlp').reshape(3,nimgs,nao,nimgs,nao)
    #s1 = np.einsum('xmij,miy->xyij', sc_s1[:,:,:,0], bas_coords+Ls[:,None])
    #s1+= np.einsum('xinj,iy->xyij', sc_s1[:,0], bas_coords)
    #s0 = cell.pbc_intor('int1e_ovlp')
    #j_dm = np.einsum('ij,ji->', s0, dm)
    #ej += np.einsum('xyij,ji->xy', s1, dm) * wcoulG_SR_at_G0 * j_dm
    #ej += .5 * j_dm * wcoulG_SR_at_G0 * j_dm * np.eye(3)
    #ek += np.einsum('xyij,jk,kl,li->xy', s1, dm, s0, dm) * wcoulG_SR_at_G0
    #ek += .5 *np.einsum('ij,jk,kl,li->', s0, dm, s0, dm) * wcoulG_SR_at_G0 * np.eye(3)
    ref = ej - ek*.5
    assert abs(ref - sigma).max() < 1e-6

    ### kpts calculations
    kpts = cell.make_kpts([3,1,1])
    dm = np.array(cell.pbc_intor('int1e_ovlp', kpts=kpts))
    sigma = with_rsjk._get_ejk_sr_derivatives(dm, kpts)[-3:]
    #sigma_w_exxdiv = with_rsjk._get_ejk_sr_derivatives(dm, exxdiv='ewald')[-3:]

    eri1 = np.einsum('xokplinj,oky->xyinjokpl', sc_eri[:,:,:,:,:,0], bas_coords+Ls[:,None])
    eri1+= np.einsum('xplokinj,ply->xyinjokpl', sc_eri[:,:,:,:,:,0], bas_coords+Ls[:,None])
    eri1+= np.einsum('xinjokpl,iy->xyinjokpl', sc_eri[:,0], bas_coords)
    eri1+= np.einsum('xnjiokpl,njy->xyinjokpl', sc_eri[:,:,:,0], bas_coords+Ls[:,None])
    expLk = np.exp(1j*Ls.dot(kpts.T))
    eri1 = np.einsum('xyiNjOkPl,Nn,Oo,Pp->xyinjokpl', eri1, expLk, expLk.conj(), expLk, optimize=True)
    nkpts = len(kpts)
    ej = -.5 * np.einsum('xyinjokpl,op,nji,plk->xy', eri1, np.eye(nkpts), dm, dm).real
    ek = -.5 * np.einsum('xyinjokpl,no,ojk,pli->xy', eri1, np.eye(nkpts), dm, dm).real
    #ref_w_exxdiv = ej - ek*.5

    #wcoulG_SR_at_G0 = np.pi/scell.omega**2/cell.vol
    #sc_s1 = scell.intor('int1e_ipovlp').reshape(3,nimgs,nao,nimgs,nao)
    #s1 = np.einsum('xmij,miy,mk->xykij', sc_s1[:,:,:,0], bas_coords+Ls[:,None], expLk)
    #s1+= np.einsum('xinj,iy,nk->xykij', sc_s1[:,0], bas_coords, expLk)
    #s0 = np.array(cell.pbc_intor('int1e_ovlp', kpts=kpts))
    #j_dm = np.einsum('kij,kji->', s0, dm).real
    #ej += np.einsum('xykij,kji->xy', s1, dm).real * wcoulG_SR_at_G0 * j_dm
    #ej += .5 * j_dm * wcoulG_SR_at_G0 * j_dm * np.eye(3)
    #ek += np.einsum('xytij,tjk,tkl,tli->xy', s1, dm, s0, dm).real * wcoulG_SR_at_G0
    #ek += .5 *np.einsum('tij,tjk,tkl,tli->', s0, dm, s0, dm).real * wcoulG_SR_at_G0 * np.eye(3)
    ref = ej - ek*.5
    ref /= nkpts**2
    assert abs(ref - sigma).max() < 2e-5

def test_ejk_strain_deriv_gamma_point():
    cell = pyscf.M(
        atom = '''
        C   1.      1.    0.
        H   4.      0.    3.
        H   0.      1.    .6
        ''',
        a=np.eye(3)*4.,
        basis=[[0, [.15, 1]], [1, [.3, 1]]],
    )
    np.random.seed(9)
    nao = cell.nao
    dm = np.random.rand(nao, nao) * .5
    dm = dm.dot(dm.T)
    with_rsjk = rsjk.PBCJKMatrixOpt(cell, rsjk.OMEGA).build()
    sigma = with_rsjk._get_ejk_sr_strain_deriv(dm, exxdiv='ewald')

    mydf = aft.AFTDF(cell)
    #ref = aft_jk.get_ej_strain_deriv(mydf, dm, omega=-rsjk.OMEGA)
    #ref-= aft_jk.get_ek_strain_deriv(mydf, dm, omega=-rsjk.OMEGA, exxdiv='ewald') * .5
    # The error might be above 1e-7, to 1e-6 due to the reduced precision
    # settings estimate_cutoff_with_penalty(cell.precision**.5*1e-2)
    # in _get_ejk_sr_strain_deriv
    #assert abs(ref - sigma).max() < 1e-7

    sigma += with_rsjk._get_ejk_lr_strain_deriv(dm, exxdiv='ewald')
    ref = aft_jk.get_ej_strain_deriv(mydf, dm)
    ref-= aft_jk.get_ek_strain_deriv(mydf, dm, exxdiv='ewald') * .5
    # The error might be above 1e-7, to 1e-6 due to the reduced precision
    # settings estimate_cutoff_with_penalty(cell.precision**.5*1e-2)
    # in _get_ejk_sr_strain_deriv
    assert abs(ref - sigma).max() < 5e-6

    dm = cp.array([dm, dm])
    sigma = with_rsjk._get_ejk_derivatives(dm)[-3:]
    ref = aft_jk.get_ej_strain_deriv(mydf, dm)
    ref-= aft_jk.get_ek_strain_deriv(mydf, dm)
    assert abs(ref - sigma).max() < 2e-5

def test_ejk_strain_deriv_kpts():
    cell = pyscf.M(atom='He .2 .3 .4; He 1.2 1.5 1.8', a=np.eye(3)*4.,
                   basis=[[0, [.25, 1]], [1, [.3, 1]]], precision=1e-10,
                   verbose=0)
    kmesh = [2,1,1]
    kpts = cell.make_kpts(kmesh)
    dm = cp.asarray(cell.pbc_intor('int1e_ovlp', kpts=kpts))
    opt = rsjk.PBCJKMatrixOpt(cell).build()
    deriv = opt._get_ejk_derivatives(dm, kpts=kpts)
    assert deriv.shape == (cell.natm+3, 3)
    mydf = aft.AFTDF(cell)
    ref = aft_jk.get_ej_strain_deriv(mydf, dm, kpts=kpts)
    ref -= .5 * aft_jk.get_ek_strain_deriv(mydf, dm, kpts=kpts)
    assert abs(ref - deriv[-3:]).max() < 1e-6

    def eval_ejk(displaced):
        displaced_kpts = displaced.make_kpts(kmesh)
        vj, vk = fft.FFTDF(displaced, kpts=displaced_kpts).get_jk(
            dm, hermi=1, kpts=displaced_kpts)
        return cp.einsum('kij,kji->', vj-.5*vk, dm).real * .5 / len(kpts)

    _check_gradient(deriv[:-3], cell, eval_ejk)
    _check_strain(deriv[-3:], cell, eval_ejk, tol=1e-6)


def test_ejk_strain_deriv_kpts_high_cost():
    from gpu4pyscf.pbc.grad.rhf import _finite_diff_cells
    cell = pyscf.M(
        atom = '''
        C   1.      1.    0.
        H   4.      0.    3.
        H   0.      1.    .6
        ''',
        a=np.eye(3)*4.,
        basis=[[0, [.15, 1]], [1, [.3, 1]]],
    )
    cell.precision = 1e-10
    np.random.seed(9)
    nao = cell.nao
    dm = np.random.rand(nao, nao) * .5
    dm = dm.dot(dm.T)

    kmesh = [3,2,1]
    kpts = cell.make_kpts(kmesh)
    dm_kpts = cp.asarray(cell.pbc_intor('int1e_ovlp', kpts=kpts))

    # exxdiv=None, omega == 0, lr == sr == 1
    with_rsjk = rsjk.PBCJKMatrixOpt(cell).build()
    grad_sigma = with_rsjk._get_ejk_sr_derivatives(dm_kpts, kpts=kpts)
    assert grad_sigma.shape == (cell.natm+3, 3)
    grad_sigma += with_rsjk._get_ejk_lr_derivatives(dm_kpts, kpts=kpts)
    assert grad_sigma.shape == (cell.natm+3, 3)
    grad, sigma = grad_sigma[:-3], grad_sigma[-3:]
    mydf = aft.AFTDF(cell)
    ref = aft_jk.get_ej_strain_deriv(mydf, dm_kpts, kpts=kpts)
    ref-= aft_jk.get_ek_strain_deriv(mydf, dm_kpts, kpts=kpts) * .5
    assert abs(ref - sigma).max() < 1e-6

    def eval_ejk(cell1):
        kpts1 = cell1.make_kpts(kmesh)
        nkpts = len(kpts1)
        vj, vk = fft.FFTDF(cell1, kpts=kpts1).get_jk(dm_kpts, hermi=1, kpts=kpts1)
        return cp.einsum('kij,kji->', vj-vk*.5, dm_kpts).real * .5 / nkpts
    _check_gradient(grad, cell, eval_ejk)
    _check_strain(sigma, cell, eval_ejk, tol=1e-6)

    dat = with_rsjk._get_ejk_derivatives(
        dm_kpts, kpts=kpts, j_factor=0, lr_factor=0, sr_factor=0)
    assert dat.shape == (cell.natm+3, 3)
    assert np.count_nonzero(dat) == 0

    # exxdiv='ewald', omega == 0, lr == sr == 1
    dm1 = cp.array([dm_kpts, dm_kpts])
    grad_sigma = with_rsjk._get_ejk_derivatives(dm1, kpts=kpts, exxdiv='ewald')
    assert grad_sigma.shape == (cell.natm+3, 3)
    grad, sigma = grad_sigma[:-3], grad_sigma[-3:]
    ref = aft_jk.get_ej_strain_deriv(mydf, dm1, kpts=kpts)
    ref-= aft_jk.get_ek_strain_deriv(mydf, dm1, kpts=kpts, exxdiv='ewald')
    assert abs(ref - sigma).max() < 3e-6

    def eval_ejk(cell1):
        kpts1 = cell1.make_kpts(kmesh)
        nkpts = len(kpts1)
        vj, vk = fft.FFTDF(cell1, kpts=kpts1).get_jk(dm1, hermi=1, kpts=kpts1, exxdiv='ewald')
        vj = vj[0] + vj[1]
        return cp.einsum('skij,skji->', vj-vk, dm1).real * .5 / nkpts

    _check_gradient(grad, cell, eval_ejk)
    _check_strain(sigma, cell, eval_ejk, tol=1e-6)

    def rsjk_sigma(dm, omega, exxdiv, lr_factor, sr_factor, kpts=None):
        with_rsjk = rsjk.PBCJKMatrixOpt(cell, 0.7).build(kpts=kpts)
        sigma = with_rsjk._get_ejk_derivatives(
            dm, kpts=kpts, omega=omega, lr_factor=lr_factor, sr_factor=sr_factor, exxdiv=exxdiv)[-3:]
        return sigma

    # exxdiv=None, omega != 0, lr != 0, sr == 0
    omega = 0.5
    exxdiv = None
    lr_factor = 0
    sr_factor = 0.8
    sigma = rsjk_sigma(dm, omega, exxdiv, lr_factor, sr_factor)
    mydf = aft.AFTDF(cell)
    ref = aft_jk.get_ej_strain_deriv(mydf, dm)
    ref-= aft_jk.get_ek_strain_deriv(mydf, dm, omega=-omega, exxdiv=exxdiv) * .5 * sr_factor
    assert abs(ref - sigma).max() < 1e-6

    # exxdiv='ewald', omega != 0, lr != 0, sr == 0
    omega = 0.2
    exxdiv = 'ewald'
    lr_factor = 0
    sr_factor = 0.8
    with_rsjk = rsjk.PBCJKMatrixOpt(cell, omega).build()
    grad_sigma = with_rsjk._get_ejk_derivatives(
        dm, omega=omega, j_factor=0, lr_factor=0, sr_factor=sr_factor, exxdiv=exxdiv)
    assert grad_sigma.shape == (cell.natm+3, 3)
    grad, sigma = grad_sigma[:-3], grad_sigma[-3:]
    mydf = aft.AFTDF(cell)
    grad_ref = aft_jk.get_ek_ip1(mydf, dm, omega=-omega, exxdiv=exxdiv) * -.5 * sr_factor
    sigma_ref = aft_jk.get_ek_strain_deriv(mydf, dm, omega=-omega, exxdiv=exxdiv) * -.5 * sr_factor
    assert abs(grad_ref - grad).max() < 1e-6
    assert abs(sigma_ref - sigma).max() < 1e-6

    def eval_ejk(cell1):
        mydf = aft.AFTDF(cell1)
        vk = aft_jk.get_k_kpts(mydf, dm, exxdiv=exxdiv)
        vk -= aft_jk.get_k_kpts(mydf, dm, omega=omega, exxdiv=exxdiv)
        return cp.einsum('ij,ji->', vk, dm).real * -.25 * sr_factor

    _check_gradient(grad, cell, eval_ejk)
    _check_strain(sigma, cell, eval_ejk, tol=1e-6)

    # exxdiv='ewald', omega != 0, lr != 0, sr == 0
    omega = 0.5
    exxdiv = 'ewald'
    lr_factor = 0
    sr_factor = 0.8
    sigma = rsjk_sigma(dm, omega, exxdiv, lr_factor, sr_factor)
    mydf = aft.AFTDF(cell)
    ref = aft_jk.get_ej_strain_deriv(mydf, dm)
    ref-= aft_jk.get_ek_strain_deriv(mydf, dm, omega=-omega, exxdiv=exxdiv) * .5 * sr_factor
    assert abs(ref - sigma).max() < 1e-6
    for (i, j) in [(0, 0), (0, 1)]:
        cell1, cell2 = _finite_diff_cells(cell, i, j, disp=1e-3)
        mydf = aft.AFTDF(cell1)
        refj = aft_jk.get_jk(mydf, dm, with_k=False)[0]
        refk = aft_jk.get_k_kpts(mydf, dm, omega=omega, exxdiv=exxdiv, lr_factor=lr_factor, sr_factor=sr_factor)
        e1 = cp.einsum('ij,ji->', refj-refk*.5, dm) * .5
        mydf = aft.AFTDF(cell2)
        refj = aft_jk.get_jk(mydf, dm, with_k=False)[0]
        refk = aft_jk.get_k_kpts(mydf, dm, omega=omega, exxdiv=exxdiv, lr_factor=lr_factor, sr_factor=sr_factor)
        e2 = cp.einsum('ij,ji->', refj-refk*.5, dm) * .5
        assert abs(sigma[i,j] - (e1-e2)/2e-3) < 1e-5

    # exxdiv=None, omega != 0, lr != 0, sr == 0
    omega = 0.5
    exxdiv = None
    lr_factor = 0.8
    sr_factor = 0
    sigma = rsjk_sigma(dm, omega, exxdiv, lr_factor, sr_factor)
    mydf = aft.AFTDF(cell)
    ref = aft_jk.get_ej_strain_deriv(mydf, dm)
    ref-= aft_jk.get_ek_strain_deriv(mydf, dm, omega=omega, exxdiv=exxdiv) * .5 * lr_factor
    assert abs(ref - sigma).max() < 1e-6

    # exxdiv='ewald', omega != 0, lr != 0, sr == 0
    omega = 0.5
    exxdiv = 'ewald'
    lr_factor = 0.8
    sr_factor = 0
    sigma = rsjk_sigma(dm, omega, exxdiv, lr_factor, sr_factor)
    mydf = aft.AFTDF(cell)
    ref = aft_jk.get_ej_strain_deriv(mydf, dm)
    ref-= aft_jk.get_ek_strain_deriv(mydf, dm, omega=omega, exxdiv=exxdiv) * .5 * lr_factor
    assert abs(ref - sigma).max() < 1e-6

    # exxdiv=None, omega != 0, lr != 0, sr != 0
    omega = 0.5
    exxdiv = None
    lr_factor = 0.5
    sr_factor = 0.8
    sigma = rsjk_sigma(dm_kpts, omega, exxdiv, lr_factor, sr_factor, kpts)
    mydf = aft.AFTDF(cell)
    ref = aft_jk.get_ej_strain_deriv(mydf, dm_kpts, kpts=kpts)
    ref-= aft_jk.get_ek_strain_deriv(mydf, dm_kpts, kpts=kpts, omega=omega, exxdiv=exxdiv) * .5 * lr_factor
    ref-= aft_jk.get_ek_strain_deriv(mydf, dm_kpts, kpts=kpts, omega=-omega, exxdiv=exxdiv) * .5 * sr_factor
    assert abs(ref - sigma).max() < 1e-6

    # exxdiv='ewald', omega != 0, lr != 0, sr != 0
    omega = 0.5
    exxdiv = 'ewald'
    lr_factor = 0.5
    sr_factor = 0.8
    sigma = rsjk_sigma(dm_kpts, omega, exxdiv, lr_factor, sr_factor, kpts)
    mydf = aft.AFTDF(cell)
    ref = aft_jk.get_ej_strain_deriv(mydf, dm_kpts, kpts=kpts)
    ref-= aft_jk.get_ek_strain_deriv(mydf, dm_kpts, kpts=kpts, omega=omega, exxdiv=exxdiv) * .5 * lr_factor
    ref-= aft_jk.get_ek_strain_deriv(mydf, dm_kpts, kpts=kpts, omega=-omega, exxdiv=exxdiv) * .5 * sr_factor
    assert abs(ref - sigma).max() < 1e-6

    # exxdiv='ewald', rsjk_omega = omega != 0, lr != 0, sr == 0
    omega = 0.5
    exxdiv = 'ewald'
    lr_factor = 0.8
    sr_factor = 0.
    with_rsjk = rsjk.PBCJKMatrixOpt(cell, omega).build(kpts=kpts)
    sigma = with_rsjk._get_ejk_derivatives(
        dm_kpts, kpts=kpts, omega=omega, lr_factor=lr_factor, sr_factor=sr_factor, exxdiv=exxdiv)[-3:]
    mydf = aft.AFTDF(cell)
    ref = aft_jk.get_ej_strain_deriv(mydf, dm_kpts, kpts=kpts)
    ref-= aft_jk.get_ek_strain_deriv(mydf, dm_kpts, kpts=kpts, omega=omega, exxdiv=exxdiv) * .5 * lr_factor
    assert abs(ref - sigma).max() < 1e-6

    # exxdiv='ewald', rsjk_omega = omega != 0, lr == 0, sr != 0
    omega = 0.5
    exxdiv = 'ewald'
    lr_factor = 0.
    sr_factor = 0.8
    with_rsjk = rsjk.PBCJKMatrixOpt(cell, omega).build(kpts=kpts)
    sigma = with_rsjk._get_ejk_derivatives(
        dm_kpts, kpts=kpts, omega=omega, lr_factor=lr_factor, sr_factor=sr_factor, exxdiv=exxdiv)[-3:]
    mydf = aft.AFTDF(cell)
    ref = aft_jk.get_ej_strain_deriv(mydf, dm_kpts, kpts=kpts)
    ref-= aft_jk.get_ek_strain_deriv(mydf, dm_kpts, kpts=kpts, omega=-omega, exxdiv=exxdiv) * .5 * sr_factor
    assert abs(ref - sigma).max() < 1e-6

    # exxdiv='ewald', rsjk_omega = omega != 0, lr != 0, sr != 0
    omega = 0.5
    exxdiv = 'ewald'
    lr_factor = 0.8
    sr_factor = 0.5
    with_rsjk = rsjk.PBCJKMatrixOpt(cell, omega).build(kpts=kpts)
    sigma = with_rsjk._get_ejk_derivatives(
        dm_kpts, kpts=kpts, omega=omega, lr_factor=lr_factor, sr_factor=sr_factor, exxdiv=exxdiv)[-3:]
    mydf = aft.AFTDF(cell)
    ref = aft_jk.get_ej_strain_deriv(mydf, dm_kpts, kpts=kpts)
    ref-= aft_jk.get_ek_strain_deriv(mydf, dm_kpts, kpts=kpts, omega=omega, exxdiv=exxdiv) * .5 * lr_factor
    ref-= aft_jk.get_ek_strain_deriv(mydf, dm_kpts, kpts=kpts, omega=-omega, exxdiv=exxdiv) * .5 * sr_factor
    assert abs(ref - sigma).max() < 1e-6

def test_sort_pair_ij():
    libpbc = rsjk.libpbc
    tile = 3
    pair_ij_kern = libpbc.PBCsort_pair_ij
    pair_ij_kern.restype = ctypes.c_int
    ish = cp.arange(4, dtype=np.int32)
    jsh = cp.arange(5, dtype=np.int32)
    nish = len(ish)
    njsh = len(jsh)
    pair_ij = cp.empty(nish*njsh, dtype=np.int64)
    pair_ij_kern(
        ctypes.cast(pair_ij.data.ptr, ctypes.c_void_p),
        ctypes.cast(ish.data.ptr, ctypes.c_void_p),
        ctypes.cast(jsh.data.ptr, ctypes.c_void_p),
        ctypes.c_int(nish), ctypes.c_int(njsh),
        ctypes.c_int(rsjk.NBAS_MAX), ctypes.c_int(tile),
        ctypes.c_void_p(cp.cuda.get_current_stream().ptr))
    i, j = divmod(pair_ij, rsjk.NBAS_MAX)
    assert np.array_equal(i.get(), [0,0,0,1,1,1,2,2,2,0,0,1,1,2,2,3,3,3,3,3])
    assert np.array_equal(j.get(), [0,1,2,0,1,2,0,1,2,3,4,3,4,3,4,0,1,2,3,4])

def test_rsh_exxdiv():
    from pyscf.pbc.df.fft import FFTDF
    cell = pyscf.M(
        atom = '''
        H   1.      0.    1.
        H   0.      1.    .6
        ''',
        a=np.eye(3)*4.,
        basis=[[0, [.8, 1]]]
    )
    kpts = cell.make_kpts([2,1,1])
    dm = np.asarray(cell.pbc_intor('int1e_ovlp', kpts=kpts)) * .2

    # exxdiv=None, omega == 0, lr == sr == 1
    omega = None
    exxdiv = None
    vk = rsjk.get_k(cell, dm, hermi=1, kpts=kpts, omega=omega, sr_factor=1,
                    lr_factor=1, exxdiv=exxdiv)
    ref = FFTDF(cell, kpts=kpts).get_jk(dm, kpts=kpts, with_j=False, omega=omega, exxdiv=exxdiv)[1]
    assert abs(vk.get() - ref).max() < 1e-9

    # exxdiv='ewald', omega == 0, lr == sr == 1
    omega = None
    exxdiv = 'ewald'
    vk = rsjk.get_k(cell, dm, hermi=1, kpts=kpts, omega=omega, sr_factor=1,
                    lr_factor=1, exxdiv=exxdiv)
    ref = FFTDF(cell, kpts=kpts).get_jk(dm, kpts=kpts, with_j=False, omega=omega, exxdiv=exxdiv)[1]
    assert abs(vk.get() - ref).max() < 1e-9

    # exxdiv=None, omega != 0, lr != 0, sr == 0
    omega = 0.3
    exxdiv = None
    vk = rsjk.get_k(cell, dm, hermi=1, kpts=kpts, omega=omega, sr_factor=0,
                    lr_factor=1, exxdiv=exxdiv)
    ref = FFTDF(cell, kpts=kpts).get_jk(dm, kpts=kpts, with_j=False, omega=omega, exxdiv=exxdiv)[1]
    assert abs(vk.get() - ref).max() < 1e-9

    # exxdiv='ewald', omega != 0, lr != 0, sr == 0
    omega = 0.3
    exxdiv = 'ewald'
    vk = rsjk.get_k(cell, dm, hermi=1, kpts=kpts, omega=omega, sr_factor=0,
                    lr_factor=1, exxdiv=exxdiv)
    ref = FFTDF(cell, kpts=kpts).get_jk(dm, kpts=kpts, with_j=False, omega=omega, exxdiv=exxdiv)[1]
    assert abs(vk.get() - ref).max() < 1e-9

    # exxdiv='ewald', omega != 0, lr != 0, sr == 0
    omega = 0.3
    exxdiv = None
    vk = rsjk.get_k(cell, dm, hermi=1, kpts=kpts, omega=omega, sr_factor=1,
                    lr_factor=0, exxdiv=exxdiv)
    ref = FFTDF(cell, kpts=kpts).get_jk(dm, kpts=kpts, with_j=False, omega=-omega, exxdiv=exxdiv)[1]
    assert abs(vk.get() - ref).max() < 1e-9

    # exxdiv='ewald', omega != 0, lr != 0, sr == 0
    omega = 0.3
    exxdiv = 'ewald'
    vk = rsjk.get_k(cell, dm, hermi=1, kpts=kpts, omega=omega, sr_factor=1,
                    lr_factor=0, exxdiv=exxdiv)
    ref = FFTDF(cell, kpts=kpts).get_jk(dm, kpts=kpts, with_j=False, omega=-omega, exxdiv=exxdiv)[1]
    assert abs(vk.get() - ref).max() < 1e-9

    # exxdiv=None, omega != 0, lr != 0, sr != 0
    omega = 0.3
    exxdiv = None
    vk = rsjk.get_k(cell, dm, hermi=1, kpts=kpts, omega=omega, sr_factor=.5,
                    lr_factor=.8, exxdiv=exxdiv)
    ref1 = FFTDF(cell, kpts=kpts).get_jk(dm, kpts=kpts, with_j=False, exxdiv=exxdiv)[1]
    ref2 = FFTDF(cell, kpts=kpts).get_jk(dm, kpts=kpts, with_j=False, omega=omega, exxdiv=exxdiv)[1]
    ref = ref1 * .5 + ref2 * .3
    assert abs(vk.get() - ref).max() < 1e-9

    # exxdiv='ewald', omega != 0, lr != 0, sr != 0
    omega = 0.3
    exxdiv = 'ewald'
    vk = rsjk.get_k(cell, dm, hermi=1, kpts=kpts, omega=omega, sr_factor=.5,
                    lr_factor=.8, exxdiv=exxdiv)
    ref1 = FFTDF(cell, kpts=kpts).get_jk(dm, kpts=kpts, with_j=False, exxdiv=exxdiv)[1]
    ref2 = FFTDF(cell, kpts=kpts).get_jk(dm, kpts=kpts, with_j=False, omega=omega, exxdiv=exxdiv)[1]
    ref = ref1 * .5 + ref2 * .3
    assert abs(vk.get() - ref).max() < 1e-9


    # exxdiv=None, rsjk_omega = omega != 0, lr != 0, sr == 0
    omega = 0.3
    exxdiv = None
    vhfopt = rsjk.PBCJKMatrixOpt(cell, omega)
    vk = rsjk.get_k(cell, dm, hermi=1, kpts=kpts, omega=omega, sr_factor=0,
                    lr_factor=1, exxdiv=exxdiv, vhfopt=vhfopt)
    ref = FFTDF(cell, kpts=kpts).get_jk(dm, kpts=kpts, with_j=False, omega=omega, exxdiv=exxdiv)[1]
    assert abs(vk.get() - ref).max() < 1e-9

    # exxdiv='ewald', rsjk_omega = omega != 0, lr != 0, sr == 0
    omega = 0.3
    exxdiv = 'ewald'
    vhfopt = rsjk.PBCJKMatrixOpt(cell, omega)
    vk = rsjk.get_k(cell, dm, hermi=1, kpts=kpts, omega=omega, sr_factor=0,
                    lr_factor=1, exxdiv=exxdiv, vhfopt=vhfopt)
    ref = FFTDF(cell, kpts=kpts).get_jk(dm, kpts=kpts, with_j=False, omega=omega, exxdiv=exxdiv)[1]
    assert abs(vk.get() - ref).max() < 1e-9

    # exxdiv='ewald', rsjk_omega = omega != 0, lr != 0, sr == 0
    omega = 0.3
    exxdiv = None
    vhfopt = rsjk.PBCJKMatrixOpt(cell, omega)
    vk = rsjk.get_k(cell, dm, hermi=1, kpts=kpts, omega=omega, sr_factor=1,
                    lr_factor=0, exxdiv=exxdiv, vhfopt=vhfopt)
    ref = FFTDF(cell, kpts=kpts).get_jk(dm, kpts=kpts, with_j=False, omega=-omega, exxdiv=exxdiv)[1]
    assert abs(vk.get() - ref).max() < 1e-9

    # exxdiv='ewald', rsjk_omega = omega != 0, lr != 0, sr == 0
    omega = 0.3
    exxdiv = 'ewald'
    vhfopt = rsjk.PBCJKMatrixOpt(cell, omega)
    vk = rsjk.get_k(cell, dm, hermi=1, kpts=kpts, omega=omega, sr_factor=1,
                    lr_factor=0, exxdiv=exxdiv, vhfopt=vhfopt)
    ref = FFTDF(cell, kpts=kpts).get_jk(dm, kpts=kpts, with_j=False, omega=-omega, exxdiv=exxdiv)[1]
    assert abs(vk.get() - ref).max() < 1e-9

    # exxdiv=None, rsjk_omega = omega != 0, lr != 0, sr != 0
    omega = 0.3
    exxdiv = None
    vhfopt = rsjk.PBCJKMatrixOpt(cell, omega)
    vk = rsjk.get_k(cell, dm, hermi=1, kpts=kpts, omega=omega, sr_factor=.5,
                    lr_factor=.8, exxdiv=exxdiv, vhfopt=vhfopt)
    ref1 = FFTDF(cell, kpts=kpts).get_jk(dm, kpts=kpts, with_j=False, exxdiv=exxdiv)[1]
    ref2 = FFTDF(cell, kpts=kpts).get_jk(dm, kpts=kpts, with_j=False, omega=omega, exxdiv=exxdiv)[1]
    ref = ref1 * .5 + ref2 * .3
    assert abs(vk.get() - ref).max() < 1e-9

    # exxdiv='ewald', rsjk_omega = omega != 0, lr != 0, sr != 0
    omega = 0.3
    exxdiv = 'ewald'
    vhfopt = rsjk.PBCJKMatrixOpt(cell, omega)
    vk = rsjk.get_k(cell, dm, hermi=1, kpts=kpts, omega=omega, sr_factor=.5,
                    lr_factor=.8, exxdiv=exxdiv, vhfopt=vhfopt)
    ref1 = FFTDF(cell, kpts=kpts).get_jk(dm, kpts=kpts, with_j=False, exxdiv=exxdiv)[1]
    ref2 = FFTDF(cell, kpts=kpts).get_jk(dm, kpts=kpts, with_j=False, omega=omega, exxdiv=exxdiv)[1]
    ref = ref1 * .5 + ref2 * .3
    assert abs(vk.get() - ref).max() < 1e-9

def test_supmol_double_lattice_sum_kpts():
    cell = pyscf.M(
        atom = '''
        H   1.      0.    1.
        H   1.      1.    .6
        ''',
        a=np.eye(3)*5.,
        basis=[[0, [1.6, 1]]]
    )
    kpts = cell.make_kpts([3,3,1])
    nkpts = len(kpts)
    np.random.seed(9)
    nao = cell.nao
    dm = np.random.rand(nkpts, nao, nao)*.2
    vk = rsjk.get_k(cell, dm, hermi=0, kpts=kpts).get()

    cell.precision = 1e-10
    cell.build(0, 0)
    ref = fft.FFTDF(cell, kpts).get_jk(dm, hermi=0, kpts=kpts, with_j=False)[1].get()
    assert abs(vk - ref).max() < 1e-8

def test_q_cond():
    cell = pyscf.M(
        atom = '''
        C   1.    0.    1.
        C   1.    1.    .6
        ''',
        a=np.eye(3)*5.,
        basis='ccpvdz')
    ref = rsjk.PBCJKMatrixOpt(cell, 0.2).build()
    try:
        bak, rsjk._Q_COND_BUFSIZE = 1000000, rsjk._Q_COND_BUFSIZE
        vhfopt = rsjk.PBCJKMatrixOpt(cell, 0.2).build()
    finally:
        rsjk._Q_COND_BUFSIZE = bak

    for k, v in ref.bas_pair_cache.items():
        pair_kl, q_cond, s_estimator = vhfopt.bas_pair_cache[k][3:]
        assert cp.array_equal(pair_kl, v[3])
        assert cp.array_equal(q_cond, v[4])
        assert cp.array_equal(s_estimator, v[5])

# issue 846
def test_lr_jk_contracted_basis():
    cell = pyscf.M(atom='He 0 0 0', a=np.eye(3)*5,
                   basis=('aug-cc-pvdz', [[2, [.4, 1.]]]), verbose=0)
    kpts = cell.make_kpts([2,1,1])
    omega = .3
    jk_opt = rsjk.PBCJKMatrixOpt(cell, omega)
    jk_opt.mesh = [13]*3
    jk_opt.exclude_dd_block = False
    jk_opt.build(kpts)
    overlap = np.asarray(cell.pbc_intor('int1e_ovlp', kpts=kpts))
    dm = overlap * .1
    dat = jk_opt._get_j_lr(dm, hermi=1, kpts=kpts).get()

    with cell.with_range_coulomb(omega):
        ref = aft_cpu.AFTDF(cell, kpts).set(mesh=[13]*3).get_jk(
            dm, hermi=1, kpts=kpts, with_k=False)[0]
    charge = np.einsum('kij,kji->', overlap, dm) / len(kpts)
    # The short-range engine includes the finite G=0 contribution.
    ref -= np.pi / omega**2 / cell.vol * charge * overlap
    assert abs(dat - ref).max() < 1e-8

def test_get_ek_lr_off_gamma():
    from gpu4pyscf.pbc.lib.kpts import KPointSampling

    cell = pyscf.M(
        atom='He .2 .3 .4; He 1.2 1.5 1.8',
        a=np.diag([5., 5.5, 6.]), unit='Bohr',
        basis=[[0, [1., 1.]], [1, [.6, 1.]]],
        mesh=[15]*3, precision=1e-9, verbose=0)
    kpts = cell.make_kpts([2, 3, 1], with_gamma_point=False)
    dm = np.asarray(cell.pbc_intor('int1e_ovlp', kpts=kpts))
    omega = .5
    opt = rsjk.PBCJKMatrixOpt(cell, omega)
    opt.mesh = cell.mesh
    opt.exclude_dd_block = False
    opt.build(kpts)

    with cell.with_range_coulomb(omega):
        ref = aft_cpu.AFTDF(cell, kpts).get_jk(
            dm, kpts=kpts, with_j=False, exxdiv='ewald')[1]
    sampling = KPointSampling.from_kpts(cell, kpts)
    for time_reversal in (True, False):
        sampling.time_reversal = time_reversal
        vk = opt._get_k_lr(dm, hermi=1, kpts=sampling, exxdiv='ewald',
                          omega=omega, lr_factor=1., sr_factor=0.)
        np.testing.assert_allclose(vk.get(), ref, atol=1e-8, rtol=0)

def test_get_ejk_lr_derivatives_off_gamma():
    cell = pyscf.M(
        atom='He .2 .3 .4; He 1.2 1.5 1.8',
        a=np.diag([5., 5.5, 6.]), unit='Bohr',
        basis=[[0, [1., 1.]], [1, [.6, 1.]]],
        mesh=[15]*3, precision=1e-9, verbose=0)
    kpts = cell.make_kpts([2, 3, 1], with_gamma_point=False)
    dm = np.asarray(cell.pbc_intor('int1e_ovlp', kpts=kpts))
    omega = .5
    opt = rsjk.PBCJKMatrixOpt(cell, omega)
    opt.mesh = cell.mesh
    opt.exclude_dd_block = False
    opt.build(kpts)

    grad_sigma = opt._get_ejk_lr_derivatives(
        dm, kpts=kpts, exxdiv='ewald', omega=omega,
        j_factor=0., lr_factor=1., sr_factor=0.)
    # RSJK includes the RHF exchange factor -1/2 in its energy derivatives.
    ref = -.5 * aft.AFTDF(cell, kpts).get_ek_derivatives(
        dm, kpts=kpts, exxdiv='ewald', omega=omega,
        lr_factor=1., sr_factor=0.)
    np.testing.assert_allclose(grad_sigma, ref, atol=1e-8, rtol=0)

def test_j_sr_kpts_single_and_batch():
    cell = pyscf.M(atom='He .2 .3 .4; He 1.7 1.1 .8', a=np.eye(3)*5,
                   unit='Bohr', basis=[[0, [.8, 1.]], [1, [.6, 1.]]],
                   pseudo='gth-pade', mesh=[15]*3, precision=1e-9, verbose=0)
    kpts = cell.make_kpts([3, 1, 1])
    opt = rsjk.PBCJKMatrixOpt(cell).build(kpts=kpts)
    dm = int1e.int1e_ovlp(cell, kpts) * .1
    for spin in (True, False):
        dm_kpts = cp.stack([dm*.6, dm*.4]) if spin else dm
        single_dm = dm_kpts[..., 1, :, :]
        batch_dm = dm_kpts[..., 1:2, :, :]
        single = opt._get_j_sr(single_dm, hermi=1, kpts=kpts[1])
        batch = opt._get_j_sr(batch_dm, hermi=1, kpts=kpts[1:2])
        assert single.shape == single_dm.shape
        assert batch.shape == batch_dm.shape
        assert single.dtype == batch.dtype == np.complex128
        assert abs(single - batch.reshape(single.shape)).max() < 1e-10

        result = opt._get_j_sr(dm_kpts, hermi=1, kpts=kpts)
        assert result.shape == dm_kpts.shape
        assert result.dtype == np.complex128
        assert abs(result - result.swapaxes(-1, -2).conj()).max() < 1e-10

def test_k_sr_kpts_single_and_batch():
    cell = pyscf.M(atom='He .2 .3 .4; He 1.7 1.1 .8', a=np.eye(3)*5,
                   unit='Bohr', basis=[[0, [.8, 1.]], [1, [.6, 1.]]],
                   pseudo='gth-pade', mesh=[15]*3, precision=1e-9, verbose=0)
    kpts = cell.make_kpts([3, 1, 1])
    opt = rsjk.PBCJKMatrixOpt(cell).build(kpts=kpts)
    dm = int1e.int1e_ovlp(cell, kpts) * .1
    for spin in (True, False):
        dm_kpts = cp.stack([dm*.6, dm*.4]) if spin else dm
        single_dm = dm_kpts[..., 1, :, :]
        batch_dm = dm_kpts[..., 1:2, :, :]
        single = opt._get_k_sr(single_dm, hermi=1, kpts=kpts[1])
        batch = opt._get_k_sr(batch_dm, hermi=1, kpts=kpts[1:2])
        assert single.shape == single_dm.shape
        assert batch.shape == batch_dm.shape
        assert single.dtype == batch.dtype == np.complex128
        assert abs(single - batch.reshape(single.shape)).max() < 1e-10

        result = opt._get_k_sr(dm_kpts, hermi=1, kpts=kpts)
        assert result.shape == dm_kpts.shape
        assert result.dtype == np.complex128
        assert abs(result - result.swapaxes(-1, -2).conj()).max() < 1e-10


@pytest.mark.parametrize('factory', [hf.RHF, uhf.UHF, ghf.GHF])
def test_scf_jk_gamma_density_layout(factory):
    cell = pyscf.M(atom='He .2 .3 .4; He 1.7 1.1 .8', a=np.eye(3)*5,
                   unit='Bohr', basis=[[0, [.8, 1.]], [1, [.6, 1.]]],
                   pseudo='gth-pade', mesh=[15]*3, precision=1e-9, verbose=0)
    mf = factory(cell, exxdiv=None)
    dm = cp.eye(cell.nao)
    if factory is uhf.UHF:
        dm = cp.stack([dm*.6, dm*.4])
    elif factory is ghf.GHF:
        dm = ghf._block_diag(dm).astype(np.complex128)
        dm[0, cell.nao] = .1j
        dm[cell.nao, 0] = -.1j
    vj, vk = mf.get_jk(dm=dm)
    assert vj.shape == vk.shape == dm.shape
    refj, refk = mf.get_jk(dm=dm, kpt=np.zeros(3))
    assert abs(vj - refj).max() < 1e-11
    assert abs(vk - refk).max() < 1e-11
    assert mf.get_veff(dm=dm).shape == dm.shape


@pytest.mark.parametrize('factory', [khf.KRHF, kuhf.KUHF, kghf.KGHF])
def test_kscf_jk_stored_sampling_density_layout(factory):
    cell = pyscf.M(atom='He .2 .3 .4; He 1.7 1.1 .8', a=np.eye(3)*5,
                   unit='Bohr', basis=[[0, [.8, 1.]], [1, [.6, 1.]]],
                   pseudo='gth-pade', mesh=[15]*3, precision=1e-9, verbose=0)
    kpts = cell.make_kpts([1, 1, 1])
    mf = factory(cell, kpts=kpts, exxdiv=None)
    dm = int1e.int1e_ovlp(cell, kpts) * .1
    if factory is kuhf.KUHF:
        dm = cp.stack([dm*.6, dm*.4])
    elif factory is kghf.KGHF:
        dm = ghf._block_diag(dm).astype(np.complex128)
        dm[:, 0, cell.nao] = .1j
        dm[:, cell.nao, 0] = -.1j
    vj, vk = mf.get_jk(dm_kpts=dm)
    assert vj.shape == vk.shape == dm.shape
    refj, refk = mf.get_jk(dm_kpts=dm, kpts=kpts)
    assert abs(vj - refj).max() < 1e-11
    assert abs(vk - refk).max() < 1e-11
    assert mf.get_veff(dm_kpts=dm).shape == dm.shape


def test_k_sr_gamma_without_mesh_symmetry():
    from gpu4pyscf.pbc.lib.kpts import KPointSampling
    cell = pyscf.M(atom='He 0 0 0; He 1.2 .3 .1', a=np.eye(3)*5,
                   basis='gth-szv', pseudo='gth-pade', verbose=0)
    mesh = KPointSampling.from_mesh(cell, [1, 1, 1], time_reversal_symmetry=False)
    opt = rsjk.PBCJKMatrixOpt(cell).build(kpts=mesh)
    dm = cp.asarray([[[1., .5j], [-.5j, 1.]]])
    vk = opt._get_k_sr(dm, hermi=1, kpts=mesh)
    real = opt._get_k_sr(dm.real.copy(), hermi=1, kpts=mesh)
    imag = opt._get_k_sr(dm.imag.copy(), hermi=0, kpts=mesh)
    assert float(abs(imag).max()) > 1e-5
    cp.testing.assert_allclose(vk, real + 1j*imag, atol=1e-10)
