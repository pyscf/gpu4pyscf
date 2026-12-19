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

import ctypes
import numpy as np
import cupy as cp
import pyscf
import pytest
from pyscf import lib, gto
from gpu4pyscf.scf import jk
from pyscf.scf.hf import get_jk

def test_jk_hermi1():
    mol = pyscf.M(
        atom = '''
        O   0.000   -0.    0.1174
        H  -0.757    4.   -0.4696
        H   0.757    4.   -0.4696
        C   1.      1.    0.
        H   4.      0.    3.
        H   0.      1.    .6
        ''',
        basis='def2-tzvp',
        unit='B',)

    np.random.seed(9)
    nao = mol.nao
    dm = np.random.rand(nao, nao)
    dm = dm.dot(dm.T)

    vj, vk = jk.get_jk(mol, dm, hermi=1)
    vj1 = vj.get()
    vk1 = vk.get()
    ref = get_jk(mol, dm, hermi=1)
    assert abs(vj1 - ref[0]).max() < 1e-9
    assert abs(vk1 - ref[1]).max() < 1e-9
    assert abs(lib.fp(vj1) - -2327.4715195591784) < 1e-9
    assert abs(lib.fp(vk1) - -4069.3170008260583) < 1e-9

    vj = jk.get_j(mol, dm, hermi=1).get()
    assert abs(vj - ref[0]).max() < 1e-9
    assert abs(lib.fp(vj) - -2327.4715195591784) < 1e-9

    vk = jk.get_k(mol, dm, hermi=1).get()
    assert abs(vk - ref[1]).max() < 1e-9
    assert abs(lib.fp(vk) - -4069.3170008260583) < 1e-9

    mol.omega = 0.2
    vj, vk = jk.get_jk(mol, dm, hermi=1)
    vj2 = vj.get()
    vk2 = vk.get()
    ref = get_jk(mol, dm, hermi=1)
    assert abs(vj2 - ref[0]).max() < 1e-9
    assert abs(vk2 - ref[1]).max() < 1e-9
    assert abs(lib.fp(vj2) -  1163.932604635460) < 1e-9
    assert abs(lib.fp(vk2) - -1269.969109438691) < 1e-9

    mol.omega = -0.2
    vj, vk = jk.get_jk(mol, dm, hermi=1)
    vj3 = vj.get()
    vk3 = vk.get()
    ref = get_jk(mol, dm, hermi=1)
    assert abs(vj3 - ref[0]).max() < 1e-8
    assert abs(vk3 - ref[1]).max() < 1e-9
    assert abs(lib.fp(vj3) - -3491.404124194866) < 1e-9
    assert abs(lib.fp(vk3) - -2799.347891387202) < 1e-9

    assert abs(vj2+vj3 - vj1).max() < 1e-9
    assert abs(vk2+vk3 - vk1).max() < 1e-9

def test_jk_hermi1_cart():
    mol = pyscf.M(
        atom = '''
        O   0.000   -0.    0.1174
        H  -0.757    4.   -0.4696
        H   0.757    4.   -0.4696
        C   1.      1.    0.
        H   4.      0.    3.
        H   0.      1.    .6
        ''',
        cart=True,
        basis='def2-tzvp',
        unit='B',)

    np.random.seed(9)
    nao = mol.nao
    dm = np.random.rand(nao, nao)*.1 - .03
    dm = dm.dot(dm.T)

    vj, vk = jk.get_jk(mol, dm, hermi=1)
    vj1 = vj.get()
    vk1 = vk.get()
    ref = get_jk(mol, dm, hermi=1)
    assert abs(vj1 - ref[0]).max() < 1e-10
    assert abs(vk1 - ref[1]).max() < 1e-10
    assert abs(lib.fp(vj1) - 88.88500592206657) < 1e-10
    assert abs(lib.fp(vk1) - 48.57434458906684) < 1e-10

    try:
        vj = jk.get_j(mol, dm, hermi=1).get()
        assert abs(vj - ref[0]).max() < 1e-10
    except AttributeError:
        pass

def test_jk_hermi0():
    mol = pyscf.M(
        atom = '''
        O   0.000   -0.    0.1174
        H  -0.757    4.   -0.4696
        H   0.757    4.   -0.4696
        C   1.      1.    0.
        H   4.      0.    3.
        H   0.      1.    .6
        ''',
        basis='def2-tzvp',
        unit='B',)

    np.random.seed(9)
    nao = mol.nao
    dm = np.random.rand(nao, nao)

    vj, vk = jk.get_jk(mol, dm, hermi=0)
    vj1 = vj.get()
    vk1 = vk.get()
    ref = get_jk(mol, dm, hermi=0)
    assert abs(vj1 - ref[0]).max() < 5e-10
    assert abs(vk1 - ref[1]).max() < 5e-10
    assert abs(lib.fp(vj1) - -53.489298042359046) < 5e-10
    assert abs(lib.fp(vk1) - -115.11792498085259) < 5e-10

    try:
        vj = jk.get_j(mol, dm, hermi=0).get()
        assert abs(vj - ref[0]).max() < 1e-9
        assert abs(lib.fp(vj) - -53.489298042359046) < 5e-10
    except AttributeError:
        pass

    mol.omega = 0.2
    vj, vk = jk.get_jk(mol, dm, hermi=0)
    vj2 = vj.get()
    vk2 = vk.get()
    ref = get_jk(mol, dm, hermi=0)
    assert abs(vj2 - ref[0]).max() < 1e-9
    assert abs(vk2 - ref[1]).max() < 1e-9
    assert abs(lib.fp(vj2) -  24.18519249677608) < 5e-10
    assert abs(lib.fp(vk2) - -34.15933205656134) < 5e-10

    mol.omega = -0.2
    vj, vk = jk.get_jk(mol, dm, hermi=0)
    vj3 = vj.get()
    vk3 = vk.get()
    ref = get_jk(mol, dm, hermi=0)
    assert abs(vj3 - ref[0]).max() < 1e-8
    assert abs(vk3 - ref[1]).max() < 1e-9
    assert abs(lib.fp(vj3) - -77.67449053914103) < 5e-10
    assert abs(lib.fp(vk3) - -80.95859292428769) < 5e-10

    assert abs(vj2+vj3 - vj1).max() < 1e-9
    assert abs(vk2+vk3 - vk1).max() < 1e-9

def test_jk_hermi0_l5():
    mol = pyscf.M(
        atom = '''
        O   0.000   -0.    0.1174
        H  -0.757    4.   -0.4696
        H   0.757    4.   -0.4696
        C   1.      1.    0.
        H   4.      0.    3.
        H   0.      1.    .6
        ''',
        basis={'default': 'def2-tzvp', 'O': [[5, [1., 1.]]]},
        unit='B',)

    np.random.seed(9)
    nao = mol.nao
    dm = np.random.rand(nao, nao)
    vj, vk = jk.get_jk(mol, dm, hermi=0)
    vj = vj.get()
    vk = vk.get()
    ref = get_jk(mol, dm, hermi=0)
    assert abs(vj - ref[0]).max() < 1e-9
    assert abs(vk - ref[1]).max() < 1e-9
    assert abs(lib.fp(vj) - -61.28856847097108) < 1e-9
    assert abs(lib.fp(vk) - -76.38373664249241) < 1e-9

    try:
        vj = jk.get_j(mol, dm, hermi=0).get()
        assert abs(vj - ref[0]).max() < 1e-9
        assert abs(lib.fp(vj) - -61.28856847097108) < 1e-9
    except AttributeError:
        pass

def test_k_hermi1():
    mol = pyscf.M(
        atom = '''
        O   0.000   -0.    0.1174
        H  -0.757    4.   -0.4696
        H   0.757    4.   -0.4696
        C   1.      1.    0.
        H   4.      0.    3.
        H   0.      1.    .6
        ''',
        basis=('def2-tzvp', [[4, [1, 1]]]),
        unit='B',)

    np.random.seed(9)
    nao = mol.nao
    dm = np.random.rand(nao, nao)
    dm = dm.dot(dm.T)

    ref = jk.get_jk(mol, dm, hermi=1)[1].get()
    vk = jk.get_k(mol, dm, hermi=1).get()
    assert abs(vk - ref).max() < 1e-9
    assert abs(lib.fp(vk) - 5580.092102968194) < 1e-9

    np.random.seed(9)
    nao = mol.nao
    dm = np.random.rand(2, nao, nao) - .5
    dm = cp.asarray(dm)
    dm = cp.einsum('nij,nkj->nik', dm, dm)

    ref = jk.get_jk(mol, dm, hermi=1)[1].get()
    vk = jk.get_k(mol, dm, hermi=1).get()
    assert abs(vk - ref).max() < 1e-9
    assert abs(lib.fp(vk) - 327.9485135045478) < 1e-9

def test_general_contraction():
    mol = pyscf.M(
        atom = '''
        O   0.000   -0.    0.1174
        C   1.      1.    0.
        ''',
        basis=('ccpvdz', [[3, [2., 1., .5], [1., .5, 1.]]]),
        unit='B',)

    np.random.seed(9)
    nao = mol.nao
    dm = np.random.rand(nao, nao)
    dm = dm.dot(dm.T)

    vj, vk = jk.get_jk(mol, dm, hermi=1)
    vj1 = vj.get()
    vk1 = vk.get()
    ref = get_jk(mol, dm, hermi=1)
    assert abs(vj1 - ref[0]).max() < 1e-9
    assert abs(vk1 - ref[1]).max() < 1e-9

def q_cond_reference(mol, direct_scf_tol=1e-13):
    #assert isinstance(mol, SortedMole)
    nbas = mol.nbas
    ao_loc = mol.ao_loc
    q_cond = np.empty((nbas,nbas))
    intor = mol._add_suffix('int2e')
    with mol.with_integral_screen(direct_scf_tol**2):
        jk._vhf.libcvhf.CVHFnr_int2e_q_cond(
            getattr(jk._vhf.libcvhf, intor), lib.c_null_ptr(),
            q_cond.ctypes, ao_loc.ctypes,
            mol._atm.ctypes, ctypes.c_int(mol.natm),
            mol._bas.ctypes, ctypes.c_int(mol.nbas), mol._env.ctypes)
    q_cond = np.log(q_cond + 1e-300).astype(np.float32)

    s_estimator = None
    if mol.omega < 0:
        # CVHFnr_sr_int2e_q_cond in pyscf has bugs in upper bound estimator.
        # Use the local version of s_estimator instead

        # FIXME: To avoid changing the CUDA kernel function signature,
        # temporarily attach the extra information to the s_estimator array and
        # pass it along with s_estimator.
        # This is a workaround and should be addressed in the future.
        s_estimator = np.empty((nbas+2,nbas), dtype=np.float32)
        # The most diffuse pGTO in each shell is used to estimate the
        # asymptotic value of SR integrals. In a contracted shell, the
        # diffuse_ctr_coef for the diffuse_exps may only represent a portion
        # of the AO basis. Using this ctr_coef can introduce errors in the SR
        # integral estimation. The diffuse pGTO is normalized to approximate the
        # entire shell.
        diffuse_exps, _ = jk.extract_pgto_params(mol, 'diffuse')
        l = mol._bas[:,gto.ANG_OF]
        diffuse_ctr_coef = gto.gto_norm(l, diffuse_exps)
        diffuse_exps = diffuse_exps.astype(np.float32)
        diffuse_ctr_coef = diffuse_ctr_coef.astype(np.float32)
        s_estimator[nbas] = diffuse_exps
        s_estimator[nbas+1] = diffuse_ctr_coef
        jk.libvhf_rys.sr_eri_s_estimator(
            s_estimator.ctypes, ctypes.c_float(mol.omega),
            diffuse_exps.ctypes, diffuse_ctr_coef.ctypes,
            mol._atm.ctypes, ctypes.c_int(mol.natm),
            mol._bas.ctypes, ctypes.c_int(mol.nbas), mol._env.ctypes)
    return q_cond, s_estimator

def test_q_cond():
    from gpu4pyscf.gto.mole import group_basis
    mol = pyscf.M(
        atom = '''
        O   0.000   -0.    0.1174
        H   4.      0.    3.
        H   0.      1.    .6
        C   -3.2258  -0.1262  2.6126
        H   -5.7987   0.2177  4.1423
        H   -5.8042  -1.0067  4.1503
        ''',
        basis=('def2-tzvp', [[0, [30, .2], [9.1, -.4], [5.1, -.5]], [4, [1, 1]]]),
    )

    jkopt = jk._VHFOpt(mol).build()
    sorted_mol = jkopt.sorted_mol
    qref, sref = q_cond_reference(sorted_mol)
    nbas = sorted_mol.nbas
    thrd = np.log(jkopt.direct_scf_tol)
    mask = qref > thrd
    mask[np.arange(nbas)[:,None]<np.arange(nbas)] = False

    bas_ij = cp.hstack([x[0] for x in jkopt.bas_pair_cache.values()])
    q_cond = cp.hstack([x[1] for x in jkopt.bas_pair_cache.values()])
    q_cond = q_cond[bas_ij.argsort()]
    assert abs(qref[mask] - q_cond.get()).max() < 1e-3

    mol.omega = .25
    jkopt = jk._VHFOpt(mol).build()
    sorted_mol = jkopt.sorted_mol
    qref, sref = q_cond_reference(sorted_mol)
    nbas = sorted_mol.nbas
    thrd = np.log(jkopt.direct_scf_tol)
    mask = qref > thrd
    mask[np.arange(nbas)[:,None]<np.arange(nbas)] = False

    bas_ij = cp.hstack([x[0] for x in jkopt.bas_pair_cache.values()])
    q_cond = cp.hstack([x[1] for x in jkopt.bas_pair_cache.values()])
    q_cond = q_cond[bas_ij.argsort()]
    assert abs(qref[mask] - q_cond.get()).max() < 1e-3

    mol.omega = -.25
    jkopt = jk._VHFOpt(mol).build()
    sorted_mol = jkopt.sorted_mol
    qref, sref = q_cond_reference(sorted_mol)
    nbas = sorted_mol.nbas
    thrd = np.log(jkopt.direct_scf_tol)
    mask = qref > thrd
    mask[np.arange(nbas)[:,None]<np.arange(nbas)] = False

    bas_ij = cp.hstack([x[0] for x in jkopt.bas_pair_cache.values()])
    q_cond = cp.hstack([x[1] for x in jkopt.bas_pair_cache.values()])
    q_cond = q_cond[bas_ij.argsort()]
    assert abs(qref[mask] - q_cond.get()).max() < 1e-3

def test_get_k_rsh_distant_centers():
    # A finite interatomic density retains LR exchange even when SR integrals
    # are negligible. Mixed RSH operators must not use SR-only screening.
    mol = pyscf.M(atom='H 0 0 0; H 0 0 10', basis='sto-3g', verbose=0)
    dm = pyscf.scf.RHF(mol).get_init_guess(key='1e')
    omega = .33
    k_lr = get_jk(mol, dm, hermi=1, with_j=False, omega=omega)[1]
    k_sr = get_jk(mol, dm, hermi=1, with_j=False, omega=-omega)[1]
    assert abs(k_lr[0, 1]) > .05
    for lr_factor, sr_factor in ((.65, .19), (1., 0.), (0., 1.), (1., 1.), (1., 5.)):
        ref = lr_factor * k_lr + sr_factor * k_sr
        vk = jk.get_k(mol, cp.asarray(dm), hermi=1, omega=omega,
                      lr_factor=lr_factor, sr_factor=sr_factor)
        assert abs(vk.get() - ref).max() < 1e-10

    for lr_factor, sr_factor in ((.9, .1), (-.2, .7), (1e-9, 1.)):
        with pytest.raises(ValueError, match='LR/SR'):
            jk.get_k(mol, cp.asarray(dm), hermi=1, omega=omega,
                     lr_factor=lr_factor, sr_factor=sr_factor)

def test_mixed_schwarz_tight_shells():
    from gpu4pyscf import scf as gpu_scf
    mol = gto.M(atom='He 0 0 0', basis=[[0, [1e5, 1.]], [1, [1e3, 1.]]], verbose=0)
    dm = np.diag([1e-3, 0., 0., 0.])
    mf = gpu_scf.RHF(mol)
    j = get_jk(mol, dm, with_k=False)[0]
    lr = get_jk(mol, dm, omega=.3)[1]
    sr = get_jk(mol, dm, omega=-.3)[1]
    # Warm both pure caches. LR screening would discard the mixed (sp|sp).
    for omega, ref in ((.3, lr), (-.3, sr)):
        assert abs(mf.get_k(mol, dm, omega=omega) - ref).max() < 1e-10
    for omega in (.3, -.3):
        ref = lr + .15 * sr
        k = mf.get_k(mol, dm, omega=omega, lr_factor=1., sr_factor=.15)
        assert abs(k - ref).max() < 1e-10
        opt = mf._opt_gpu[omega, 1., .15]
        assert opt.rsh == (-.3, 1., .15)
        assert opt.sorted_mol.omega == 0.
        vj, vk = mf.get_jk(mol, dm, omega=omega, lr_factor=1., sr_factor=.15)
        assert mf._opt_gpu[omega, 1., .15] is opt
        assert abs(vj - j).max() < 1e-10
        assert abs(vk - ref).max() < 1e-10

    with pytest.raises(ValueError, match='LR/SR'):
        mf.get_k(mol, dm, omega=.3, lr_factor=1., sr_factor=.1)
    assert (.3, 1., .1) not in mf._opt_gpu
    assert mf._opt_gpu[.3, 1., .15].rsh == (-.3, 1., .15)

def test_get_jk_rsh_stacked_dms():
    from gpu4pyscf import scf as gpu_scf
    mol = pyscf.M(atom='''
    N  0.000  0.000  0.000
    H  0.000  0.802  0.583
    H  0.000 -0.802  0.583
    ''', basis='def2-svp', spin=1, verbose=0)
    np.random.seed(5)
    nao = mol.nao
    dms = np.random.rand(2, nao, nao) - .5
    dms = np.einsum('xij,xkj->xik', dms, dms)
    ref_j_full = get_jk(mol, dms, hermi=1, with_k=False)[0]
    mf = gpu_scf.UHF(mol)
    mf.get_jk(mol, dms, with_k=False)
    fr_opt = mf._opt_gpu[0., None, None]
    for omega in (.3, -.3):
        _, ref_k = get_jk(mol, dms, hermi=1, omega=omega)
        for with_k in (False, True):
            vj, vk = jk.get_jk(mol, cp.asarray(dms), hermi=1, with_k=with_k,
                               omega=omega)
            assert vj.shape == dms.shape
            assert abs(vj.get() - ref_j_full).max() < 1e-9
            if with_k:
                assert abs(vk.get() - ref_k).max() < 1e-9
            vj, vk = mf.get_jk(mol, cp.asarray(dms), hermi=1, with_k=with_k, omega=omega)
            assert mf._opt_gpu[0., None, None] is fr_opt
            assert ((omega, None, None) in mf._opt_gpu) == with_k
            assert abs(vj.get() - ref_j_full).max() < 1e-9
            if with_k:
                assert abs(vk.get() - ref_k).max() < 1e-9

def test_jk_get_k_sr():
    mol = pyscf.M(atom='''
    O  0.0000  0.7375 -0.0528
    O  0.0000 -0.7375 -0.1528
    ''', basis='def2-svp')
    np.random.seed(12)
    nao = mol.nao
    dm = np.random.rand(nao, nao) - .5
    dm = cp.asarray(dm.dot(dm.T))
    mol.omega = -.3
    vk = jk.get_k(mol, dm, hermi=1)
    ref = get_jk(mol, dm.get(), hermi=1, with_j=False)[1]
    assert abs(vk.get() - ref).max() < 5e-12
    assert abs(lib.fp(vk.get()) - -1.86539673124179) < 1e-13

def test_jk_get_k_hermi2():
    mol = pyscf.M(atom='''
    O  0.0000  0.7375 -0.0528
    O  0.0000 -0.7375 -0.1528
    ''', basis='sto-3g')
    np.random.seed(1)
    nao = mol.nao
    dm = np.random.rand(2, nao, nao)
    dm = dm - dm.transpose(0,2,1)
    jref, kref = get_jk(mol, dm, hermi=0)
    dm = cp.asarray(dm)
    vj, vk = jk.get_jk(mol, dm, hermi=2)
    assert abs(jref - vj.get()).max() < 1e-12
    assert abs(kref - vk.get()).max() < 1e-12
    assert abs(lib.fp(vk.get()) - 2.0697365797774125) < 1e-12
    assert abs(vj.get().sum()) < 1e-12

def test_jk_energy_per_atom():
    from gpu4pyscf.grad.rhf import _jk_energy_per_atom
    mol = pyscf.M(atom='''
    O  0.0000  0.7375 -0.0528
    O  0.0000 -0.7375 -0.1528
    ''', basis='def2-svp')
    np.random.seed(12)
    nao = mol.nao
    dm = np.random.rand(nao, nao) - .5
    dm1 = dm - dm.T

    opt = jk._VHFOpt(mol).build()
    ejk = _jk_energy_per_atom(opt, dm1, j_factor=0, k_factor=1.)
    eri1 = mol.intor('int2e_ip1')
    ref = np.einsum('xijkl,jk,li->x', eri1[:,:nao//2], dm1, dm1[:,:nao//2])
    assert abs(ejk[0] - ref).max() < 5e-12

    dm = dm.dot(dm.T)
    mol.omega = -.3
    opt = jk._VHFOpt(mol).build()
    ejk = _jk_energy_per_atom(opt, dm, j_factor=0, k_factor=1.) * .5
    eri1 = mol.intor('int2e_ip1')
    ref = .5 * np.einsum('xijkl,jk,li->x', eri1[:,:nao//2], dm, dm[:,:nao//2])
    assert abs(ejk[0] - ref).max() < 5e-12
    ref = np.array([0.24806416996637, 1.11003753769452, 0.19967171093782])
    assert abs(ejk[0] - ref).max() < 1e-13


@pytest.fixture(scope='module', params=[False, True], ids=['spd', 'high-angular'])
def small_jk_model(request):
    if request.param:
        mol = gto.M(atom='He 0 0 0; H 0.2 -.1 1.2', charge=1,
                    basis={'He': [[0, [1.2, 1.]], [5, [.8, 1.]]],
                           'H': [[0, [.7, 1.]]]}, verbose=0)
    else:
        mol = gto.M(atom='He 0 0 0; H 0.2 -.1 1.2', charge=1,
                    basis={'He': [[0, [1.2, 1.]], [1, [.9, 1.]], [2, [.8, 1.]]],
                           'H': [[0, [.7, 1.]]]}, verbose=0)
    vectors = np.random.default_rng(92).normal(size=(mol.nao, 3))
    density = vectors @ vectors.T
    density *= mol.nelectron / np.einsum('ij,ji', density, mol.intor('int1e_ovlp'))
    transition = np.outer(vectors[:, 0], vectors[:, 1]) / mol.nao
    return mol, density, transition


@pytest.mark.parametrize('lr,sr', [(1., 0.), (0., 1.), (.7, .2), (.4, .4), (.7, .1), (0., -.3)])
def test_weighted_exchange_and_full_coulomb(small_jk_model, lr, sr):
    mol, density, _ = small_jk_model
    omega = .3
    ref_j = get_jk(mol, density, hermi=1)[0]
    ref_k = (lr * get_jk(mol, density, hermi=1, omega=omega)[1]
             + sr * get_jk(mol, density, hermi=1, omega=-omega)[1])
    before = density.copy()
    opt = jk._VHFOpt(mol).build()
    vj, vk = jk.get_jk(mol, density, hermi=1, vhfopt=opt,
                       omega=omega, lr_factor=lr, sr_factor=sr)
    np.testing.assert_allclose(vj.get(), ref_j, atol=1e-10, rtol=1e-10)
    np.testing.assert_allclose(vk.get(), ref_k, atol=1e-10, rtol=1e-10)
    separate = jk.get_k(mol, density, hermi=1, vhfopt=opt,
                         omega=omega, lr_factor=lr, sr_factor=sr)
    np.testing.assert_allclose(separate.get(), ref_k, atol=1e-10, rtol=1e-10)
    assert opt.rsh == (0., 1., 1.)
    np.testing.assert_array_equal(density, before)


@pytest.mark.parametrize('lr,sr', [(1., 0.), (0., .5), (.7, .2), (.4, .4)])
def test_optimizer_operator(small_jk_model, lr, sr):
    mol, dm, _ = small_jk_model
    # CPU contractions must select their own range and restore the shared basis.
    with mol.with_range_coulomb(.17):
        opt = jk._VHFOpt(mol, omega=.3, lr_factor=lr, sr_factor=sr).build()
    dms = opt.apply_coeff_C_mat_CT(cp.asarray(dm)[None])
    ref = (lr * np.asarray(get_jk(mol, dm, omega=.3)) +
           sr * np.asarray(get_jk(mol, dm, omega=-.3)))
    vj, vk = opt.get_jk(dms, 1, None)
    for v, expected in ((vj, ref[0]), (vk, ref[1]), (opt.get_j(dms, None), ref[0]),
                        (opt.get_k(dms, 1, None), ref[1])):
        actual = opt.apply_coeff_CT_mat_C(v)[0]
        np.testing.assert_allclose(actual.get(), expected, atol=1e-10, rtol=1e-10)
    assert opt.sorted_mol.omega == .17


@pytest.mark.parametrize('hermi', [0, 1, 2])
def test_jk_selectors_and_exchange_symmetry(small_jk_model, hermi):
    mol, density, transition = small_jk_model
    dm = [transition, density, transition - transition.T][hermi]
    ref_j, ref_k = get_jk(mol, dm, hermi=0)
    opt = jk._VHFOpt(mol).build()
    for with_j, with_k in ((True, True), (True, False), (False, True)):
        vj, vk = jk.get_jk(mol, cp.asarray(dm), hermi=hermi, vhfopt=opt,
                           with_j=with_j, with_k=with_k)
        if with_j:
            np.testing.assert_allclose(vj.get(), ref_j, atol=1e-10, rtol=1e-10)
        else:
            assert vj is None
        if with_k:
            np.testing.assert_allclose(vk.get(), ref_k, atol=1e-10, rtol=1e-10)
        else:
            assert vk is None
    separate = jk.get_k(mol, dm, hermi=hermi, vhfopt=opt)
    np.testing.assert_allclose(separate.get(), ref_k, atol=1e-10, rtol=1e-10)
    if hermi == 2:
        np.testing.assert_allclose(separate.get() + separate.get().T, 0, atol=1e-12)


def test_optimizer_lazy_density(small_jk_model):
    import io
    from gpu4pyscf.lib import logger
    mol, density, _ = small_jk_model
    ref_j, ref_k = get_jk(mol, density, hermi=1)
    opt = jk._VHFOpt(mol)
    stream = io.StringIO()
    calls = []

    def sorted_density():
        calls.append(True)
        return opt.apply_coeff_C_mat_CT(cp.asarray(density)[None])

    with lib.temporary_env(mol, stdout=stream):
        vj, vk = opt.get_jk(sorted_density, 1, logger.DEBUG1)
        assert calls == [True]
        np.testing.assert_allclose(opt.apply_coeff_CT_mat_C(vj)[0].get(),
                                   ref_j, atol=1e-10, rtol=1e-10)
        np.testing.assert_allclose(opt.apply_coeff_CT_mat_C(vk)[0].get(),
                                   ref_k, atol=1e-10, rtol=1e-10)

        calls.clear()
        vj = opt.get_j(sorted_density, logger.DEBUG1)
        assert calls == [True]
        np.testing.assert_allclose(opt.apply_coeff_CT_mat_C(vj)[0].get(),
                                   ref_j, atol=1e-10, rtol=1e-10)

        calls.clear()
        vk = opt.get_k(sorted_density, 1, logger.DEBUG1)
        assert calls == [True]
        np.testing.assert_allclose(opt.apply_coeff_CT_mat_C(vk)[0].get(),
                                   ref_k, atol=1e-10, rtol=1e-10)

    assert 'kernel launches' in stream.getvalue()


def test_optimizer_geometry_reset(small_jk_model):
    mol, density, _ = small_jk_model
    original_coords = mol.atom_coords().copy()
    opt = jk._VHFOpt(mol)
    jk.get_jk(mol, density, hermi=1, vhfopt=opt)
    assert opt.sorted_mol is not None
    assert opt._rys_envs
    moved = mol.set_geom_(original_coords + np.arange(mol.natm)[:, None] * [.1, -.05, .02], unit='Bohr', inplace=False)
    opt.reset(moved)
    assert opt.sorted_mol is None
    assert opt._rys_envs == {}
    actual = jk.get_jk(moved, density, hermi=1, vhfopt=opt)
    expected = get_jk(moved, density, hermi=1)
    for value, ref in zip(actual, expected):
        np.testing.assert_allclose(value.get(), ref, atol=1e-10, rtol=1e-10)
    np.testing.assert_array_equal(mol.atom_coords(), original_coords)


@pytest.mark.parametrize('hermi', [0, 1])
def test_range_separated_exchange_batch(small_jk_model, hermi):
    mol, density, transition = small_jk_model
    dm = density if hermi else density + .02*transition
    batch = np.stack([dm, .4*dm])[:, None, ::-1, ::-1]
    before = batch.copy()
    _, actual = jk.get_jk(mol, batch, hermi=hermi, omega=.3,
                          lr_factor=.7, sr_factor=.2, with_j=False)
    expected = (.7*get_jk(mol, batch, hermi=0, omega=.3)[1]
                + .2*get_jk(mol, batch, hermi=0, omega=-.3)[1])
    assert actual.shape == batch.shape
    np.testing.assert_allclose(actual.get(), expected, atol=1e-10, rtol=1e-10)
    np.testing.assert_array_equal(batch, before)
