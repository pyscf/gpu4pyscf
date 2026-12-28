
import numpy as np
import cupy as cp
import scipy.linalg
import pytest
import pyscf
from pyscf import lib
from pyscf.df import incore
from gpu4pyscf.df import int3c2e_bdiv
from gpu4pyscf.lib.cupy_helper import contract

def test_int3c2e():
    mol = pyscf.M(
        atom='''C1   1.3    .2       .3
                C2   .19   .1      1.1
        ''',
        basis={'C1': [[3, [1.5, 1.], [.9, 1.]],
                      [4, [2., 1.]]],
               'C2': 'ccpvdz'})
    auxmol = mol.copy()
    auxmol.basis = {
        'C1': '''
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
    auxmol.build()
    dat = int3c2e_bdiv.aux_e2(mol, auxmol)
    ref = incore.aux_e2(mol, auxmol)
    assert abs(dat.get()-ref).max() < 1e-10

def test_int3c2e_1():
    mol = pyscf.M(
        atom='''C1   1.3    .2       .3
                C2   .19   .1      1.1
                C2   1.    .3      1.1
                C2   .1    1.1     -.1
                C2   .4    -.1     -.1
                C2   -.3    .2     -.7
        ''',
        basis={'C1': ('ccpvdz',
                      [[3, [1.5, 1.], [.9, 1.]],
                       [4, [2., 1.]]]),
               'C2': 'ccpvdz'},
    )
    auxmol = mol.copy()
    auxmol.basis = {
        'C1': '''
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
    auxmol.build()
    for cart in (True, False):
        mol.cart = cart
        auxmol.cart = cart
        nao = mol.nao
        naux = auxmol.nao
        int3c2e_opt = int3c2e_bdiv.Int3c2eOpt(mol, auxmol).build()
        results = []
        for reorder_aux in (True, False):
            eval_j3c, aux_sorting = int3c2e_opt.int3c2e_evaluator(
                reorder_aux=reorder_aux, cart=mol.cart)[:2]
            j3c = eval_j3c()
            aux_coef = int3c2e_opt.auxmol.ctr_coeff
            aux_coef, tmp = cp.empty_like(aux_coef), aux_coef
            aux_coef[aux_sorting] = tmp
            j3c = j3c.dot(aux_coef)
            pair_address = int3c2e_opt.pair_and_diag_indices()[0]
            rows, cols = divmod(pair_address, nao)
            dat = cp.zeros((nao, nao, naux))
            dat[cols,rows] = j3c
            dat[rows,cols] = j3c
            results.append(dat)
        #ref = incore.aux_e2(mol, auxmol)
        assert abs(results[0]-results[1]).max() < 1e-10
        if cart:
            assert abs(lib.fp(results[0].get()) - 1331.2232227224067) < 1e-9
        else:
            assert abs(lib.fp(results[0].get()) - 27.77438089588688) < 1e-10

def test_int3c2e_batch_evaluation():
    mol = pyscf.M(
        atom='''C1   1.3    .2       .3
                C2   .19   .1      1.1
                C2   1.    .3      1.1
                C2   .1    1.1     -.1
                C2   .4    -.1     -.1
                C2   -.3    .2     -.7
        ''',
        basis={'C1': ('ccpvdz',
                      [[3, [1.5, 1.], [.9, 1.]],
                       [4, [2., 1.]]]),
               'C2': 'ccpvdz'},
    )
    auxmol = mol.copy()
    auxmol.basis = {
        'C1': '''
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
    auxmol.build()
    for cart in (True, False):
        mol.cart = cart
        auxmol.cart = cart
        opt = int3c2e_bdiv.Int3c2eOpt(mol, auxmol).build()
        for reorder_aux in (True, False):
            eval_j3c, aux_sorting = opt.int3c2e_evaluator(
                reorder_aux=reorder_aux, cart=mol.cart)[:2]
            ref = eval_j3c()[:,aux_sorting]
            batch_size = int(ref.shape[0] *.23)

            eval_j3c, aux_sorting, ao_pair_offsets = opt.int3c2e_evaluator(
                ao_pair_batch_size=batch_size, reorder_aux=reorder_aux, cart=mol.cart)[:3]
            dat = cp.empty_like(ref)
            for i, (p0, p1) in enumerate(zip(ao_pair_offsets[:-1],
                                             ao_pair_offsets[1:])):
                dat[p0:p1] = eval_j3c(i)
            assert abs(dat[:,aux_sorting] - ref).max() < 1e-12

            batch_size = int(ref.shape[1] * 0.22)
            eval_j3c, aux_sorting, ao_pair_offsets, aux_offsets = opt.int3c2e_evaluator(
                aux_batch_size=batch_size, reorder_aux=reorder_aux, cart=mol.cart)[:4]
            dat = cp.empty_like(ref)
            for i, (p0, p1) in enumerate(zip(aux_offsets[:-1], aux_offsets[1:])):
                dat[:,p0:p1] = eval_j3c(aux_batch_id=i)
            assert abs(dat[:,aux_sorting] - ref).max() < 1e-12

def test_int3c2e_bdiv():
    mol = pyscf.M(
        atom='''C1   1.3    .2       .3
                C2   .19   .1      1.1
        ''',
        basis={'C1': [[3, [1.5, 1.], [.9, 1.]],
                      [4, [2., 1.]]],
               'C2': 'ccpvdz'})

    auxmol = mol.copy()
    auxmol.basis = {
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
        'C2':[[0, [.5, 1.]], [1, [.8, 1.]], [3, [.9, 1]]],
    }
    auxmol.build()
    int3c2e_opt = int3c2e_bdiv.Int3c2eOpt(mol, auxmol).build()

    nao = mol.nao
    naux = auxmol.nao
    out = cp.zeros((nao, nao, naux))
    eri3c = next(int3c2e_opt.int3c2e_bdiv_generator())
    eri3c = eri3c.dot(int3c2e_opt.aux_coeff)
    ao_pair_mapping = int3c2e_opt.create_ao_pair_mapping()
    i, j = divmod(ao_pair_mapping, nao)
    out[j, i] = eri3c
    out[i, j] = eri3c
    ref = incore.aux_e2(mol, auxmol)
    assert abs(out.get()-ref).max() < 1e-10


def test_int3c2e_sparse():
    mol = pyscf.M(
        atom='''
O       0.873    5.017    1.816
H       1.128    5.038    2.848
H       0.173    4.317    1.960
O       3.665    1.316    1.319
H       3.904    2.233    1.002
H       4.224    0.640    0.837
''',
        basis='def2-tzvp'
    )
    auxmol = mol.copy()
    auxmol.basis = 'ccpvdz-jkfit'
    auxmol.build()
    int3c2e_opt = int3c2e_bdiv.Int3c2eOpt(mol, auxmol).build()
    dat = int3c2e_bdiv.aux_e2(mol, auxmol)
    ref = incore.aux_e2(mol, auxmol)
    assert abs(dat.get()-ref).max() < 1e-10

    nao = mol.nao
    naux = auxmol.nao
    eri3c = [x for x in int3c2e_opt.int3c2e_bdiv_generator(batch_size=8)]
    eri3c = cp.hstack(eri3c)
    eri3c = eri3c.dot(int3c2e_opt.aux_coeff)
    ao_pair_mapping = int3c2e_opt.create_ao_pair_mapping()
    i, j = divmod(ao_pair_mapping, nao)
    out = cp.zeros((nao, nao, naux))
    out[j, i] = eri3c
    out[i, j] = eri3c
    assert abs(out.get()-ref).max() < 1e-10

    eri3c, rows, cols = int3c2e_bdiv.compressed_aux_e2(mol, auxmol)
    out = cp.zeros((nao, nao, auxmol.nao))
    out[rows,cols] = eri3c
    out[cols,rows] = eri3c
    assert abs(out.get()-ref).max() < 1e-10

# issue 540
def test_int3c2e_sparse1():
    mol = pyscf.M(
        atom='C 1. 1. 0.; O 8. 0. 0.',
        basis={
            'C': [[0, [1e4, -.2], [1e3, .8]],
                  [0, [10., 1]]],
            'O': [[0, [1e4, -.2], [3e3, .2], [1e3, .8]],
                  [0, [10., 1]]],},
    )
    dat = int3c2e_bdiv.aux_e2(mol, mol)
    ref = incore.aux_e2(mol, mol)
    assert abs(dat.get() - ref).max() < 1e-9

    nao = mol.nao
    int3c2e_opt = int3c2e_bdiv.Int3c2eOpt(mol, mol).build()
    ao_pair_mapping = int3c2e_opt.create_ao_pair_mapping()
    i, j = divmod(ao_pair_mapping, nao)
    eri3c = next(int3c2e_opt.int3c2e_bdiv_generator())
    eri3c = eri3c.dot(int3c2e_opt.aux_coeff)
    dat = cp.zeros((nao, nao, nao))
    dat[j, i] = eri3c
    dat[i, j] = eri3c
    dat = dat.reshape(nao,nao,nao)
    assert abs(dat.get() - ref).max() < 1e-9

def test_contract_int3c2e():
    from gpu4pyscf.df.int3c2e_bdiv import contract_int3c2e_auxvec, contract_int3c2e_dm
    from gpu4pyscf.df import j_engine_3c2e
    mol = pyscf.M(
        atom = '''
        O   0.000   -0.    0.1174
        H  -0.757    8.   -0.4696
        H   0.757    4.   -0.4696
        C   1.      1.    0.
        ''',
        basis=('ccpvtz', [[1, [3.7, 1, .1]], [1, [2., .5, .3]], [1, [.8, .5, .8]],
                          [4, [1.2, 1.]]])
    )
    auxmol = mol.copy()
    auxmol.basis = ('weigend', [[3, [2, 1, .5], [1, .2, 1]]])
    auxmol.build(0, 0)
    np.random.seed(10)
    nao = mol.nao
    dm = np.random.rand(nao,nao) - .5
    dm = dm.dot(dm.T)
    eri3c = incore.aux_e2(mol, auxmol)

    dat = j_engine_3c2e.contract_int3c2e_dm(mol, auxmol, dm)
    ref = np.einsum('ijP,ji->P', eri3c, dm)
    assert abs(dat.get() - ref).max() < 1e-9

    dat = contract_int3c2e_dm(mol, auxmol, dm)
    assert abs(dat.get() - ref).max() < 3e-9

    auxvec = np.random.rand(auxmol.nao)
    dat = contract_int3c2e_auxvec(mol, auxmol, auxvec)
    ref = np.einsum('ijP,P->ij', eri3c, auxvec)
    assert abs(dat.get() - ref).max() < 1e-9

    dat = j_engine_3c2e.contract_int3c2e_auxvec(mol, auxmol, auxvec)
    assert abs(dat.get() - ref).max() < 1e-9

    dm = np.random.rand(6, nao, nao)
    dat = contract_int3c2e_dm(mol, auxmol, dm)
    ref = np.einsum('ijP,nji->nP', eri3c, dm)
    assert abs(dat.get() - ref).max() < 1e-9

def test_contract_int3c2e_irregular_angular_momemtum():
    from gpu4pyscf.df.int3c2e_bdiv import contract_int3c2e_auxvec, contract_int3c2e_dm
    from gpu4pyscf.df import j_engine_3c2e
    mol = pyscf.M(
        atom = '''
        O   0.000   -0.    0.1174
        H  -0.757    4.   -0.4696
        H   0.757    4.   -0.4696
        C   1.      1.    0.
        ''',
        basis=[[0, [2., 1., .5], [1., .5, 1.]], [3, [.5, 1]]],
        unit='B',)

    auxmol = mol.copy()
    auxmol.basis = ('sto3g', [[3, [2, 1, .5], [1, .2, 1]]])
    auxmol.build(0, 0)
    np.random.seed(10)
    nao = mol.nao
    dm = np.random.rand(nao,nao) - .5
    dm = dm.dot(dm.T)
    eri3c = incore.aux_e2(mol, auxmol)

    dat = j_engine_3c2e.contract_int3c2e_dm(mol, auxmol, dm)
    ref = np.einsum('ijP,ji->P', eri3c, dm)
    assert abs(dat.get() - ref).max() < 1e-9

    dat = contract_int3c2e_dm(mol, auxmol, dm)
    assert abs(dat.get() - ref).max() < 1e-9

    auxvec = np.random.rand(auxmol.nao)
    dat = contract_int3c2e_auxvec(mol, auxmol, auxvec)
    ref = np.einsum('ijP,P->ij', eri3c, auxvec)
    assert abs(dat.get() - ref).max() < 1e-9

    dat = j_engine_3c2e.contract_int3c2e_auxvec(mol, auxmol, auxvec)
    assert abs(dat.get() - ref).max() < 1e-9

    dm = np.random.rand(6, nao, nao)
    dat = contract_int3c2e_dm(mol, auxmol, dm)
    ref = np.einsum('ijP,nji->nP', eri3c, dm)
    assert abs(dat.get() - ref).max() < 1e-9

def test_int2c2e():
    mol = pyscf.M(
        atom='''C1   1.3   .2       .3
                C2   .19   .1      1.1
                C1   .5   -.1      0.2
                C2   .04   .6       .5
        ''',
        basis={'C1': ('ccpvdz',
                      [[3, [1.1, 1.]],
                       [4, [2., 1.]],
                       [5, [.6, 1.]],
                       [6, [.6, 1.]],
                      ]
                     ),
               'C2': 'ccpvtz'}
    )
    j2c = int3c2e_bdiv.int2c2e(mol)
    ref = mol.intor('int2c2e')
    assert abs(j2c.get() - ref).max() < 3e-11

    j2c = int3c2e_bdiv.int2c2e_ip1(mol)
    ref = mol.intor('int2c2e_ip1')
    assert abs(j2c.get() - ref).max() < 1e-11

@pytest.mark.parametrize('lr,sr', [(-.2, .6), (.1, .6), (.9, .1)])
def test_unsupported_mixed_rys(lr, sr):
    mol = pyscf.M(atom='He 0 0 0', basis='sto-3g', verbose=0)
    opt = int3c2e_bdiv.Int3c2eOpt(mol, mol).build()
    for evaluate in (int3c2e_bdiv.int2c2e, int3c2e_bdiv.int2c2e_ip1):
        with pytest.raises(ValueError, match='LR/SR'):
            evaluate(mol, omega=.3, lr_factor=lr, sr_factor=sr)
    with pytest.raises(ValueError, match='LR/SR'):
        opt.int3c2e_evaluator(omega=.3, lr_factor=lr, sr_factor=sr)

def test_int2c2e_rsh():
    mol = pyscf.M(
        atom='''C1   1.3   .2       .3
                C2   .19   .1      1.1
                C1   .5   -.1      0.2
                C2   .04   .6       .5
        ''',
        basis={'C1': ('ccpvdz',
                      [[3, [1.1, 1.]],
                       [4, [2., 1.]],
                       [5, [.6, 1.]],
                       [6, [.6, 1.]],
                      ]
                     ),
               'C2': 'ccpvtz'}
    )
    omega, lr_factor, sr_factor = 0.33, 0.2, 0.6
    j2c = int3c2e_bdiv.int2c2e(mol, omega=omega, lr_factor=lr_factor,
                               sr_factor=sr_factor)
    with mol.with_range_coulomb(omega):
        ref = mol.intor('int2c2e') * lr_factor
    with mol.with_range_coulomb(-omega):
        ref += mol.intor('int2c2e') * sr_factor
    assert abs(j2c.get() - ref).max() < 3e-11

    j2c = int3c2e_bdiv.int2c2e_ip1(mol, omega=omega, lr_factor=lr_factor,
                                   sr_factor=sr_factor)
    with mol.with_range_coulomb(omega):
        ref = mol.intor('int2c2e_ip1') * lr_factor
    with mol.with_range_coulomb(-omega):
        ref += mol.intor('int2c2e_ip1') * sr_factor
    assert abs(j2c.get() - ref).max() < 1e-11

def test_int3c2e_rsh():
    mol = pyscf.M(
        atom='''C1   1.3    .2       .3
                C2   .19   .1      1.1
        ''',
        basis='ccpvdz'
    )
    auxmol = mol.copy()
    auxmol.basis = 'ccpvdz-jkfit'
    auxmol.build()
    int3c2e_opt = int3c2e_bdiv.Int3c2eOpt(mol, auxmol).build()

    nao = mol.nao
    naux = auxmol.nao
    out = cp.zeros((nao, nao, naux))
    omega = 0.33
    lr_factor = 0.65
    sr_factor = 0.19
    eval_j3c, aux_sorting = int3c2e_opt.int3c2e_evaluator(
        omega=omega, lr_factor=lr_factor, sr_factor=sr_factor)[:2]
    # Reuse the environment and replace the cached mixed table before launch.
    eval_other = int3c2e_opt.int3c2e_evaluator(
        omega=omega, lr_factor=0.4, sr_factor=0.2)[0]
    other = eval_other()
    eri3c = eval_j3c()
    assert not cp.allclose(eri3c, other)
    eri3c = eri3c[:,aux_sorting].dot(int3c2e_opt.aux_coeff)
    cp.cuda.get_current_stream().synchronize()
    pair_address = int3c2e_opt.pair_and_diag_indices()[0]
    i, j = divmod(pair_address, nao)
    out[j, i] = eri3c
    out[i, j] = eri3c
    with mol.with_range_coulomb(omega):
        ref = incore.aux_e2(mol, auxmol) * lr_factor
    with mol.with_range_coulomb(-omega):
        ref += incore.aux_e2(mol, auxmol) * sr_factor
    assert abs(out.get()-ref).max() < 1e-12

def test_make_cderi():
    from gpu4pyscf.gto.mole import SortedMole
    from gpu4pyscf.df import df
    from pyscf.df.incore import aux_e2
    mol = pyscf.M(
        atom='''
O    0.873    5.017    1.816
H    1.128    5.038    2.848
H    0.173    4.317    1.960
O    3.665    1.316    1.319
H    3.904    2.233    1.002
H    4.224    0.640    0.837
C1   1.3    .2       .3
C1   .19   .1      1.1
C2   1.    .3      1.1
C2   .1    1.1     -.1
C2   .4    -.1     -.1
C2   -.3    .2     -.7''',
        basis={
            'default': 'ccpvdz',
            'C1': [[1, [7.7, 1, .1], [4., .2, .8], [.8, .2, .1]]],
        },
    )
    auxmol = mol.copy()
    auxmol.auxbasis = 'weigend'
    auxmol.build(0, 0)

    nao = mol.nao
    def _unpack(a, row, col):
        out = cp.zeros((a.shape[0],nao,nao))
        out[:,col,row] = out[:,row,col] = a
        return out

    cp.random.seed(12)
    dm = cp.random.rand(nao,nao)

    j3c = aux_e2(mol, auxmol)
    j2c = auxmol.intor_symmetric('int2c2e')
    ref = np.einsum('ijp,ij->p', j3c, dm.get())
    ref = np.einsum('ijp,p->ij', j3c, scipy.linalg.solve(j2c, ref))

    opt = int3c2e_bdiv.Int3c2eOpt(SortedMole.from_mol(mol, decontract=True), auxmol)
    cderi, (pair_address, diags) = df._cholesky_eri(opt)
    row, col = divmod(pair_address, nao)
    cderi = cp.vstack([cp.asarray(x) for x in cderi])
    cderi = _unpack(cderi, row, col)
    dat = cp.einsum('pij,p->ij', cderi, cp.einsum('pij,ij->p', cderi, dm))
    assert abs(dat.get() - ref).max() < 1e-10

    opt = int3c2e_bdiv.Int3c2eOpt(SortedMole.from_mol(mol, decontract=False), auxmol)
    cderi, (pair_address, diags) = df._cholesky_eri(opt)
    row, col = divmod(pair_address, nao)
    cderi = cp.vstack([cp.asarray(x) for x in cderi])
    cderi = _unpack(cderi, row, col)
    dat = cp.einsum('pij,p->ij', cderi, cp.einsum('pij,ij->p', cderi, dm))
    assert abs(dat.get() - ref).max() < 1e-10

def test_cholesky_eri_rsh():
    mol = pyscf.M(
        atom='''C1   1.3    .2       .3
                C2   .19   .1      1.1
        ''')
    mf = mol.RHF().to_gpu().density_fit()
    omega = 0.33
    lr_factor = 0.65
    sr_factor = 0.19

    with mol.with_range_coulomb(omega):
        ref = mol.intor('int2e', aosym='s4') * lr_factor
    with mol.with_range_coulomb(-omega):
        ref += mol.intor('int2e', aosym='s4') * sr_factor

    with_df = mf.with_df.build(omega=omega, lr_factor=lr_factor,
                               sr_factor=sr_factor)
    with_df._cderi[0] = cp.vstack([cp.asarray(x) for x in with_df._cderi])
    i, j = cp.tril_indices(mol.nao)
    for cderi, _ in with_df.loop():
        cderi = cderi[:,i,j]
        out = cderi.T.dot(cderi)
    assert abs(out.get()-ref).max() < .5e-4

    with_df = mf.with_df.build(omega=0)
    with_df._cderi[0] = cp.vstack([cp.asarray(x) for x in with_df._cderi])
    for cderi, _ in with_df.loop():
        cderi = cderi[:,i,j]
        out = cderi.T.dot(cderi) * sr_factor
    with_df = mf.with_df.build(omega=omega)
    with_df._cderi[0] = cp.vstack([cp.asarray(x) for x in with_df._cderi])
    for cderi, _ in with_df.loop():
        cderi = cderi[:,i,j]
        out += cderi.T.dot(cderi) * (lr_factor - sr_factor)
    assert abs(out.get()-ref).max() < .5e-4

    omega = 0.33
    lr_factor = 0.3
    sr_factor = 0.6
    with mol.with_range_coulomb(omega):
        ref = mol.intor('int2e', aosym='s4') * lr_factor
    with mol.with_range_coulomb(-omega):
        ref += mol.intor('int2e', aosym='s4') * sr_factor

    with_df = mf.with_df.build(omega=omega, lr_factor=lr_factor,
                               sr_factor=sr_factor)
    with_df._cderi[0] = cp.vstack([cp.asarray(x) for x in with_df._cderi])
    for cderi, _ in with_df.loop():
        cderi = cderi[:,i,j]
        out = cderi.T.dot(cderi)
    assert abs(out.get()-ref).max() < 1e-4

def test_general_contraction():
    from gpu4pyscf.gto.mole import SortedMole
    auxmol = pyscf.M(
        atom='''
O    0.873    5.017    1.816
H    1.128    5.038    2.848
H    0.173    4.317    1.960
C    .1    1.1     -.1
C    -.3    .2     -.7''',
        basis=[[0,[1,1]]])
    naux = auxmol.nao

    def eval_j3c(mol, decontract):
        int3c2e_opt = int3c2e_bdiv.Int3c2eOpt(
            SortedMole.from_mol(mol, decontract=decontract), auxmol).build()
        eval_j3c, _, _, _, clone_context = int3c2e_opt.int3c2e_evaluator(
            cart=mol.cart, return_clone_context=True)
        aux_coef = int3c2e_opt.aux_coeff
        j3c = eval_j3c()
        j3c = j3c.dot(aux_coef)
        if decontract:
            recontract, ao_pair_counts, contracted_ao_pair_counts, pair_addresses = \
                    int3c2e_bdiv._create_pair_recontractor(int3c2e_opt.mol, clone_context)
            j3c = recontract(0, j3c)
        else:
            pair_addresses = int3c2e_opt.pair_and_diag_indices()[0]
        nao = mol.nao
        rows, cols = divmod(pair_addresses, nao)
        out = cp.zeros((nao, nao, naux))
        out[cols,rows] = j3c
        out[rows,cols] = j3c
        return out

    mol = auxmol.copy()
    mol.basis = 'ano'
    mol.build(0,0)
    ref = incore.aux_e2(mol, auxmol)
    dat = eval_j3c(mol, True)
    assert abs(dat.get() - ref).max() < 1e-10
    dat = eval_j3c(mol, False)
    assert abs(dat.get() - ref).max() < 1e-10

    mol = auxmol.copy()
    mol.basis = 'def2-tzvp'
    mol.build(0,0)
    ref = incore.aux_e2(mol, auxmol)
    dat = eval_j3c(mol, True)
    assert abs(dat.get() - ref).max() < 1e-10
    dat = eval_j3c(mol, False)
    assert abs(dat.get() - ref).max() < 1e-10

    mol = auxmol.copy()
    mol.basis = 'd-aug-cc-pvdz'
    mol.build(0,0)
    ref = incore.aux_e2(mol, auxmol)
    dat = eval_j3c(mol, True)
    assert abs(dat.get() - ref).max() < 1e-10
    dat = eval_j3c(mol, False)
    assert abs(dat.get() - ref).max() < 1e-10

def test_contract_Et():
    import ctypes
    from gpu4pyscf.df import j_engine_3c2e
    mol = pyscf.M(
        atom = '''
        O   0.000   -0.    0.1174
        H  -0.757    0.   -0.4696
        H   0.757    0.   -0.4696
        ''',
        basis=[[l, [1., 1.]] for l in range(5)])
    opt = j_engine_3c2e.Int3c2eOpt(mol, mol).build()
    ao_loc = opt.mol.ao_loc
    nao = ao_loc[-1]
    np.random.seed(10)
    dm = np.random.rand(nao,nao) - .5
    dm = dm.dot(dm.T)

    ref = j_engine_3c2e._dm_to_Rt(opt.mol, dm, opt.shl_pair_idx, opt.pair_loc)
    dm_xyz = j_engine_3c2e._dm_to_Rt(opt.mol, dm, opt.shl_pair_idx,
                                     opt.pair_loc, opt.int3c2e_envs)
    assert abs(dm_xyz - ref).max().get() < 1e-12

    ref = j_engine_3c2e._Rt_to_dm(opt.mol, dm_xyz, opt.shl_pair_idx, opt.pair_loc)
    dm = j_engine_3c2e._Rt_to_dm(opt.mol, dm_xyz, opt.shl_pair_idx,
                                 opt.pair_loc, opt.int3c2e_envs)
    assert abs(dm - ref).max().get() < 1e-12

def test_short_range_contract_auxvec():
    from gpu4pyscf.df import j_engine_3c2e
    mol = pyscf.M(atom='He 0 0 0; He 0 0 2', basis='cc-pvdz', verbose=0)
    auxmol = pyscf.M(atom=mol.atom, basis='weigend', verbose=0)
    auxvec = np.random.default_rng(20).random(auxmol.nao)
    with mol.with_range_coulomb(-.3):
        eri = incore.aux_e2(mol, auxmol)
        actual = j_engine_3c2e.contract_int3c2e_auxvec(mol, auxmol, auxvec)
    ref = np.einsum('ijP,P->ij', eri, auxvec)
    assert abs(actual.get() - ref).max() < 1e-12

@pytest.mark.parametrize('cart', [False, True])
@pytest.mark.parametrize('reorder_aux', [False, True])
def test_int3c2e_evaluator_clone_and_batches(cart, reorder_aux):
    mol = pyscf.M(atom='He .1 .2 0; He .7 -.2 .9', verbose=0, cart=cart,
                  basis=[[0, [1.2, 1.]], [1, [.8, 1.]], [2, [.6, 1.]]])
    auxmol = pyscf.df.addons.make_auxmol(mol,
        {'He': [[0, [.9, 1.]], [1, [.7, 1.]], [2, [.5, 1.]]]})
    opt = int3c2e_bdiv.Int3c2eOpt(mol, auxmol)
    assert opt.int3c2e_envs is None
    whole = opt.int3c2e_evaluator(cart=cart)[0]()
    largest_group = 0
    for (i, j), shells in opt.mol.iter_pair_by_l(opt.bas_ij_cache):
        li, lj = opt.mol.uniq_l_ctr[[i, j], 0]
        ni = (li+1)*(li+2)//2 if cart else 2*li+1
        nj = (lj+1)*(lj+2)//2 if cart else 2*lj+1
        largest_group = max(largest_group, len(shells)*ni*nj)
    evaluator, sorting, pairs, aux, context = opt.int3c2e_evaluator(
        ao_pair_batch_size=largest_group+1, aux_batch_size=7,
        cart=cart, reorder_aux=reorder_aux,
        return_clone_context=True)
    clone, sorting2, pairs2, aux2 = opt.int3c2e_evaluator(
        clone_context=context, reorder_aux=reorder_aux)
    np.testing.assert_array_equal(pairs2, pairs)
    np.testing.assert_array_equal(aux2, aux)
    if reorder_aux:
        np.testing.assert_array_equal(sorting2.get(), sorting.get())
    else:
        assert sorting2 == sorting
    assert len(pairs) > 2 and len(aux) > 2
    actual = cp.empty_like(whole)
    storage = cp.empty(max(np.diff(pairs))*max(np.diff(aux)))
    for i, (p0, p1) in enumerate(zip(pairs[:-1], pairs[1:])):
        for k, (q0, q1) in enumerate(zip(aux[:-1], aux[1:])):
            block = evaluator(i, k, out=storage)
            assert block.data.ptr == storage.data.ptr
            actual[p0:p1, q0:q1] = block
            np.testing.assert_allclose(clone(i, k).get(), block.get(), atol=1e-12, rtol=0)
    np.testing.assert_allclose(actual[:, sorting].get(), whole.get(), atol=1e-12, rtol=0)
    addresses = opt.pair_and_diag_indices(cart=cart)[0].get()
    transformed = actual[:, sorting].dot(opt.auxmol.ctr_coeff).get()
    reference = incore.aux_e2(mol, auxmol).reshape(mol.nao**2, auxmol.nao)
    np.testing.assert_allclose(transformed, reference[addresses], atol=1e-10, rtol=0)
    # Same-device access should preserve the existing native environment object.
    assert opt.int3c2e_envs is opt._int3c2e_envs


def test_compressed_orbital_pair_cart2sph():
    mol = pyscf.M(atom='He .1 .2 0; He .7 -.2 .9', verbose=0,
                  basis=[[0, [1.2, 1.]], [1, [.8, 1.]], [2, [.6, 1.]]])
    auxmol = pyscf.df.addons.make_auxmol(mol, {'He': [[0, [.9, 1.]], [1, [.7, 1.]]]})
    opt = int3c2e_bdiv.Int3c2eOpt(mol, auxmol).build()
    cart = opt.int3c2e_evaluator(cart=True)[0]()
    sphere = opt.int3c2e_evaluator(cart=False)[0]()
    converted = opt.orbital_pair_cart2sph(cart)
    np.testing.assert_allclose(converted.get(), sphere.get(), atol=1e-11, rtol=0)
    addresses = opt.pair_and_diag_indices(cart=False)[0].get()
    reference = incore.aux_e2(mol, auxmol).reshape(mol.nao**2, auxmol.nao)
    np.testing.assert_allclose(converted.dot(opt.auxmol.ctr_coeff).get(),
                               reference[addresses], atol=1e-10, rtol=0)


def test_int3c2e_contraction_group_batches():
    from gpu4pyscf.gto.mole import SortedMole
    mol = pyscf.M(
        atom='He 0 0 0; He 0 0 2; He 1 0 0', cart=False,
        basis=[[0, [3., .5], [.8, .4], [.1, .2]],
               [2, [3., .5, .2], [.8, .4, -.3], [.1, .2, .7]]])
    sorted_mol = SortedMole.from_mol(
        mol, group_size=[4, 1, 4], decontract=True, diffuse_cutoff=.25)
    auxmol = pyscf.M(atom=mol.atom, basis=[[0, [.9, 1.]]])
    opt = int3c2e_bdiv.Int3c2eOpt(sorted_mol, auxmol).build()
    # Each d group has three spherical shells: 225 AO pairs fit exactly,
    # whereas a batch containing all d-d pairs would exceed this limit.
    evaluate, _, offsets, _, context = opt.int3c2e_evaluator(
        cart=False, ao_pair_batch_size=225,
        return_clone_context=True)
    assert max(np.diff(offsets)) == 225
    bas_ij, shell_offsets, splits = context[:3]
    labels = np.repeat(sorted_mol.contraction_group_ids, sorted_mol.l_ctr_counts)
    group_pairs = []
    for p0, p1 in zip(shell_offsets[splits[:-1]].get(),
                      shell_offsets[splits[1:]].get()):
        ish, jsh = divmod(bas_ij[p0:p1].get(), sorted_mol.nbas)
        pairs = np.unique(np.column_stack((labels[ish], labels[jsh])), axis=0)
        assert len(pairs) == 1
        group_pairs.append(tuple(pairs[0]))
    # No contraction-group pair is split across batches, even when its
    # primitive contributions have different primitive-count patterns.
    assert len(set(group_pairs)) == len(group_pairs)
    recontract, _, _, addresses = int3c2e_bdiv._create_pair_recontractor(
        sorted_mol, context)
    blocks = [evaluate(i) for i in range(len(offsets)-1)]
    actual = cp.concatenate([recontract(i, block).dot(opt.aux_coeff)
                             for i, block in enumerate(blocks)]).get()
    reference = incore.aux_e2(mol, auxmol).reshape(mol.nao**2, auxmol.nao)
    np.testing.assert_allclose(actual, reference[addresses], atol=1e-11, rtol=0)
    # Cartesian conversion must use the same group-pair ordering as batching.
    cart = opt.int3c2e_evaluator(cart=True)[0]()
    np.testing.assert_allclose(opt.orbital_pair_cart2sph(cart).get(),
                               cp.concatenate(blocks).get(), atol=1e-11, rtol=0)
