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

import cupy as cp
import numpy as np
import pytest
from pyscf import df, gto
from gpu4pyscf import dft
from gpu4pyscf.df.isdf import ISDF, isdf_fit


def water():
    return gto.M(atom='O 0 0 0; H 0 .76 .59; H 0 -.76 .59', basis='sto-3g', verbose=0)


def ri_reference(mol, dm, omega):
    auxmol = df.addons.make_auxmol(mol, 'def2-universal-jkfit')
    with mol.with_range_coulomb(omega), auxmol.with_range_coulomb(omega):
        e, u = np.linalg.eigh(auxmol.intor('int2c2e'))
        keep = e > df.incore.LINEAR_DEP_THR
        c = df.incore.aux_e2(mol, auxmol) @ (u[:, keep] / np.sqrt(e[keep]))
    eri = np.einsum('ijp,klp->ijkl', c, c)
    return (np.einsum('ijkl,...lk->...ij', eri, dm),
            np.einsum('ijkl,...jk->...il', eri, dm))


@pytest.mark.parametrize('hermi', [0, 1])
def test_complex_batch(hermi):
    mol = water()
    fit = ISDF(mol)
    rng = np.random.default_rng(12)
    shape = (2, 3, mol.nao, mol.nao)
    dm = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    if hermi:
        dm += dm.swapaxes(-1, -2).conj()
    for w in (0., -.11, .33, 0.):
        jk = fit.get_jk(dm, hermi, omega=w)
        for a, b in zip(jk, ri_reference(mol, dm, w)):
            np.testing.assert_allclose(a.get(), b, atol=1e-8)
        if not hermi:
            other = fit.get_jk(1j * dm, hermi, omega=w)
            for a, b in zip(jk, other):
                cp.testing.assert_allclose(1j * a, b, atol=1e-9)


def test_ranges_reset():
    mol = water()
    mf = isdf_fit(dft.RKS(mol))
    dm = cp.eye(mol.nao)
    j = mf.get_j(dm=dm)
    k = mf.get_k(dm=dm)
    klr = mf.get_k(dm=dm, omega=.33)
    short = mf.get_k(dm=dm, omega=-.11)
    cp.testing.assert_allclose(mf.get_k(dm=dm, omega=.11, sr_factor=.25), .25*short)
    cp.testing.assert_allclose(mf.get_k(dm=dm, omega=.33, lr_factor=.65, sr_factor=.19),
                               .19*k + .46*klr, atol=1e-10)
    moved = mol.set_geom_('O 0 0 0; H 0 .76 .72; H 0 -.76 .59', inplace=False)
    new = mf.copy().reset(moved).get_j(dm=dm)
    cp.testing.assert_allclose(mf.get_j(dm=dm), j, atol=1e-10)
    assert abs(new-j).max() > 1e-3
    cp.testing.assert_allclose(new, ISDF(moved).get_jk(dm)[0], atol=1e-10)


@pytest.mark.parametrize('spin,xc', [(0, 'cam-b3lyp'), (1, 'hse06')])
def test_scf_and_response(spin, xc):
    mol = water() if not spin else gto.M(
        atom='N 0 0 0; H 0 .805 .62; H 0 -.805 .62', spin=1, basis='sto-3g', verbose=0)
    ref = (dft.UKS if spin else dft.RKS)(mol, xc=xc)
    ref.grids.level = 0
    ref.run()
    assert ref.converged
    fixed = isdf_fit(ref, response_only=True)
    cp.testing.assert_allclose(ref.get_veff(), fixed.get_veff(), atol=1e-10)
    fitted = isdf_fit(ref).run()
    assert fitted.converged
    assert abs(fitted.e_tot - ref.e_tot) < 1e-3
    for method in ('TDA', 'TDDFT'):
        energies = []
        for mf in (ref, fixed, fitted):
            td = getattr(mf, method)()
            e = td.kernel(nstates=1)[0]
            assert np.all(cp.asnumpy(td.converged))
            energies.append(float(e[0]))
        assert np.ptp(energies) < 1e-3


def test_ecp():
    mol = gto.M(atom='Ru 0 0 0; C 0 0 1.9; O 0 0 3.05',
                basis='def2-svp', ecp={'Ru': 'def2-svp'}, verbose=0)
    ref = dft.RKS(mol, xc='pbe0')
    fit = isdf_fit(ref)
    dm = cp.eye(mol.nao)
    cp.testing.assert_allclose(ref.get_hcore(), fit.get_hcore(), atol=1e-11)
    ri = ref.density_fit(auxbasis='def2-universal-jkfit')
    assert abs(fit.get_k(dm=dm) - ri.get_k(mol, dm)).max() < 1e-3


def test_separated_fragments():
    # Cross multiple pivot groups. A directed transition between distant
    # fragments must survive the short-range fit and range-cache changes.
    mol = gto.M(atom=[('He', (0, 0, 2*i)) for i in range(16)],
                basis='def2-svp', verbose=0)
    mf = isdf_fit(dft.RKS(mol))
    dm = cp.zeros((3, mol.nao, mol.nao))
    dm[0, 0, -1] = dm[1, -1, 0] = 1
    dm[2] = dm[0] + dm[1]
    for w in (-.11, 0., .33, -.11):
        k = mf.get_k(dm=dm, hermi=0, omega=w)
        cp.testing.assert_allclose(k[1], k[0].T, atol=1e-9)
        cp.testing.assert_allclose(k[2], k[0] + k[1], atol=1e-9)
        ref = dft.RKS(mol).get_k(mol, dm, hermi=0, omega=w)
        cp.testing.assert_allclose(k, ref, atol=1e-4)
