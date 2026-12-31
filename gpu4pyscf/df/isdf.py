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

"""Molecular interpolative separable density fitting for SCF and TDDFT."""

import cupy as cp
import numpy as np
from scipy.linalg.lapack import dpstrf
from cupyx.scipy.linalg import solve_triangular
from pyscf import lib, df, dft
from pyscf.ao2mo.outcore import balance_partition
from gpu4pyscf.df.int3c2e_bdiv import Int3c2eOpt
from gpu4pyscf.lib.cupy_helper import get_avail_mem
from gpu4pyscf.lib.cusolver import eigh_std
from gpu4pyscf.lib.rys import _check_rsh_factors


def _select_points(mol, level, ratio):
    """Pivot normalized AO products in the orthonormal AO basis."""
    grid = dft.gen_grid.Grids(mol)
    grid.level = level
    # Keep the Becke grids grouped by atom for the local pivot selections.
    coords, weights = grid.get_partition(
        mol,
        radii_adjust=grid.radii_adjust,
        atomic_radii=grid.atomic_radii,
        becke_scheme=grid.becke_scheme,
        concat=False,
    )
    chol = cp.linalg.cholesky(cp.asarray(mol.intor_symmetric('int1e_ovlp')))
    offsets = np.append(mol.aoslice_by_atom()[:, 2], mol.nao)
    # Bound each CPU pivot matrix to about 64 MiB, sampling twice the
    # requested number of points before the rank-revealing factorization.
    group = max(1, int(np.sqrt((64 << 20) / 8) / (2 * ratio)))
    rows = []
    for a, b, n in balance_partition(offsets, group):
        ao = cp.asarray(mol.eval_gto('GTOval', np.vstack(coords[a:b])))
        y = solve_triangular(chol, ao.T, lower=True).T
        norm = cp.linalg.norm(y, axis=1)
        # Equal-probability quantiles of the Becke-weighted AO density.
        count = int(np.ceil(n * ratio))
        cdf = np.cumsum(abs(np.hstack(weights[a:b])) * norm.get() ** 2)
        if not cdf[-1]:
            continue
        q = (np.arange(2 * count) + 0.5) * (cdf[-1] / (2 * count))
        idx = np.unique(np.searchsorted(cdf, q))
        y = y[idx] / norm[idx, None]
        gram = (y @ y.T).get()
        np.square(gram, out=gram)
        # LAPACK's default stopping criterion is n * eps * max(diag).
        _, piv, rank, _ = dpstrf(gram.T, overwrite_a=True)
        if rank:
            rows.append(y[piv[: min(rank, count)] - 1])
    if not rows:
        raise ValueError('No AO products on the integration grid')
    y, metric = _product_metric(rows)
    # X is the normalized AO table, dual = X S^{-1}.
    x = y @ chol.T
    dual = solve_triangular(chol, y.T, trans='T', lower=True).T
    return x, cp.ascontiguousarray(dual), metric


def _product_metric(rows):
    """Eliminate dependencies between local pivots by blocked Cholesky."""
    y = cp.concatenate(rows)
    n = len(y)
    # The normalized product Gram has unit diagonal. Use the LAPACK
    # rank criterion on the scale of the original, unshifted matrix.
    tol = n * np.finfo(y.dtype).eps
    factor = cp.zeros((n, n))
    indices = []
    start = rank = 0
    for block in rows:
        end = start + len(block)
        col = y[start:] @ block.T
        cp.square(col, out=col)
        if rank:
            col -= factor[start:, :rank] @ factor[start:end, :rank].T
        diag = col[: len(block)].get()
        l, piv, size, _ = dpstrf(diag, lower=True, tol=tol)
        if size:
            idx = piv[:size] - 1
            cols = slice(rank, rank + size)
            l = cp.asarray(np.tril(l[:size, :size]))
            factor[start + idx, cols] = l
            if end < n:
                factor[end:, cols] = solve_triangular(l, col[len(block) :, idx].T, lower=True).T
            indices.append(start + idx)
            rank += size
        start = end
    idx = np.concatenate(indices)
    # Reuse this range-independent factor without occupying device memory
    # during the subsequent SCF and Davidson iterations.
    return y[idx], factor[idx, :rank].get(order='F')


_pair_products = cp.ElementwiseKernel(
    'raw float64 dual, raw int64 row, raw int64 col, raw float64 scale, int64 nao, int64 npair',
    'float64 out',
    """
    long long p = i % npair;
    long long g = (i / npair) * nao;
    out = dual[g + row[p]] * dual[g + col[p]] * scale[p];
    """,
    'isdf_pair_products',
)


def _project(mol, auxmol, dual, omega):
    """Project analytical three-centre integrals without forming CDERI."""
    opt = Int3c2eOpt(mol, auxmol).build()
    # The evaluator splits at complete contraction-group pairs. Further
    # tile the product table independently of those boundaries.
    evaluate, _, offsets, _ = opt.int3c2e_evaluator(ao_pair_batch_size=1, cart=mol.cart, omega=omega)
    addr, diag = opt.pair_and_diag_indices(cart=mol.cart)
    i, j = divmod(addr.astype(cp.int64), mol.nao)
    # Every diagonal shell block includes both AO pair orientations.
    scale = cp.full(len(addr), 2.0)
    scale[diag] = 1.0
    coeff = opt.aux_coeff
    proj = cp.zeros((len(dual), len(coeff)))
    block = max(1, (512 << 20) // (8 * len(dual)))
    for k, (lo, hi) in enumerate(zip(offsets, offsets[1:])):
        eri = evaluate(k)
        for start in range(lo, hi, block):
            stop = min(start + block, hi)
            pair = _pair_products(
                dual,
                i[start:stop],
                j[start:stop],
                scale[start:stop],
                mol.nao,
                stop - start,
                size=len(dual) * (stop - start),
            )
            proj += pair.reshape(len(dual), -1) @ eri[start - lo : stop - lo]
            del pair
        del eri
    return proj @ coeff


def _fit(mol, auxmol, dual, metric, omega):
    """Least-squares fit of RI factors in the requested Coulomb metric."""
    with auxmol.with_range_coulomb(omega):
        coul = cp.asarray(auxmol.intor('int2c2e', hermi=1))
    e, u = eigh_std(coul)
    keep = e > df.incore.LINEAR_DEP_THR
    transform = u[:, keep] / cp.sqrt(e[keep])
    del coul, u
    rhs = _project(mol, auxmol, dual, omega) @ transform
    del transform
    l = cp.asarray(metric)
    tmp = solve_triangular(l, rhs, lower=True, overwrite_b=True)
    return solve_triangular(l, tmp, lower=True, trans='T', overwrite_b=True)


_scale_pairs = cp.ElementwiseKernel(
    'float64 v, int64 nset, int64 stride',
    'raw T pairs',
    """
    for (long long a = 0; a < nset; ++a)
        pairs[a * stride + i] *= v;
    """,
    'isdf_scale_pairs',
)


def _contract(x, v, dm, with_j, with_k):
    """J = X.T diag(V diag(X D X.T)) X, K = X.T (V * (X D X.T)) X."""
    npt, nao = x.shape
    dtype = cp.result_type(x.dtype, dm.dtype)
    dms = dm.reshape(-1, nao, nao)
    vj = cp.empty(dms.shape, dtype=dtype) if with_j else None
    vk = cp.empty(dms.shape, dtype=dtype) if with_k else None
    # Budget one panel each for X D, its contiguous row tile, the pair
    # workspace and the result. Cap each at 1 GiB for large batches.
    work = min(get_avail_mem() // 4, 1 << 30) // dtype.itemsize
    batch = max(1, work // (npt * nao))
    for start in range(0, len(dms), batch):
        d = dms[start : start + batch]
        xd = x @ d
        if with_j:
            rho = cp.einsum('bpi,pi->bp', xd, x)
            vj[start : start + batch] = x.T @ ((rho @ v)[:, :, None] * x)
        if with_k:
            block = max(1, work // (len(d) * npt))
            for p in range(0, npt, block):
                rows = slice(p, p + block)
                panel = xd[:, rows]
                pair = panel.reshape(-1, nao) @ x.T
                _scale_pairs(v[rows], len(d), v[rows].size, pair)
                panel[:] = (pair @ x).reshape(panel.shape)
                del pair, panel
            vk[start : start + batch] = x.T @ xd
        del xd
    return (vj.reshape(dm.shape) if with_j else None, vk.reshape(dm.shape) if with_k else None)


class ISDF:
    """Range-resolved molecular J/K on one set of interpolation points."""

    def __init__(self, mol, auxbasis='def2-universal-jkfit', ratio=20, level=1):
        if not np.isfinite(ratio) or ratio <= 0:
            raise ValueError('ratio must be finite and positive')
        self.mol = mol
        self.auxbasis = auxbasis
        self.ratio = ratio
        self.level = level
        self.reset()

    def reset(self, mol=None):
        if mol is not None:
            self.mol = mol
        self.x = self._dual = self._metric = self.auxmol = None
        self._kernels = {}
        return self

    def build(self, omega=None):
        """Build one bare (0), short-range (-) or long-range (+) interaction."""
        if omega is None:
            omega = self.mol.omega
        if omega in self._kernels:
            self._kernels[omega] = self._kernels.pop(omega)
            return self
        if self._metric is None:
            self.auxmol = df.addons.make_auxmol(self.mol, self.auxbasis)
            self.x, self._dual, self._metric = _select_points(self.mol, self.level, self.ratio)
        # A range-separated hybrid needs two kernels. When SCF uses erfc
        # but TDDFT requests full and erf, retire the least recently used.
        if len(self._kernels) == 2:
            del self._kernels[next(iter(self._kernels))]
        f = _fit(self.mol, self.auxmol, self._dual, self._metric, omega)
        # Even for erfc, distant entries of the fitted interaction can
        # cancel. Never truncate V by the distance of its sample points.
        self._kernels[omega] = f @ f.T
        return self

    def get_jk(self, dm, hermi=1, with_j=True, with_k=True, omega=None, lr_factor=None, sr_factor=None):
        if not (with_j or with_k):
            return None, None
        dm = cp.asarray(dm)
        if dm.shape[-2:] != (self.mol.nao, self.mol.nao):
            raise ValueError('Density matrix dimensions do not match the AO basis')
        w, lr, sr = _check_rsh_factors(self.mol, omega, lr_factor, sr_factor)
        if w and lr and sr:
            # Express a mixed operator in the same two ranges used by
            # gen_response, independent of the functional's mixing fractions.
            terms = [(0.0, sr), (abs(w), lr - sr)]
        else:
            terms = [(w, lr if w > 0 else sr)]
        vj = vk = None
        for key, weight in terms:
            self.build(key)
            j, k = _contract(self.x, self._kernels[key], dm, with_j, with_k)
            if with_j:
                if weight != 1:
                    j *= weight
                vj = j if vj is None else vj + j
            if with_k:
                if weight != 1:
                    k *= weight
                vk = k if vk is None else vk + k
        return vj, vk


class _ISDFBase:
    _keys = {'with_isdf'}

    def reset(self, mol=None):
        # SCF.copy() is shallow. Leave the original reference's cache intact.
        fit = self.with_isdf
        self.with_isdf = ISDF(self.mol if mol is None else mol, fit.auxbasis, fit.ratio, fit.level)
        return super().reset(mol)


class _ISDF(_ISDFBase):
    __name_mixin__ = 'ISDF'

    def get_jk(self, mol=None, dm=None, hermi=1, with_j=True, with_k=True, omega=None, lr_factor=None, sr_factor=None):
        if self.mol is not self.with_isdf.mol or mol is not None and mol is not self.mol:
            raise ValueError('Call reset(mol) before changing the ISDF molecule')
        if dm is None:
            dm = self.make_rdm1()
        return self.with_isdf.get_jk(dm, hermi, with_j, with_k, omega, lr_factor, sr_factor)

    def get_j(self, mol=None, dm=None, hermi=1, omega=None):
        return self.get_jk(mol, dm, hermi, True, False, omega)[0]

    def get_k(self, mol=None, dm=None, hermi=1, omega=None, lr_factor=None, sr_factor=None):
        return self.get_jk(mol, dm, hermi, False, True, omega, lr_factor, sr_factor)[1]


class _ISDFResponse(_ISDFBase):
    __name_mixin__ = 'ISDFResponse'

    def gen_response(self, *args, **kwargs):
        # Only the closure contracting transition densities sees fitted J/K.
        # Keep the original SCF method for all ground-state operators.
        mf = lib.view(self, lib.drop_class(type(self), _ISDFResponse))
        return lib.set_class(mf, (_ISDF, type(mf))).gen_response(*args, **kwargs)


def isdf_fit(mf, auxbasis='def2-universal-jkfit', *, ratio=20, level=1, response_only=False):
    """Return a copy of a molecular GPU RKS or UKS object with ISDF J/K.

    ratio sets the target points per AO, level the Becke grid for selection.
    Use response_only=True on a converged reference to retain its orbitals,
    eigenvalues and ground-state potential. Otherwise run SCF on the returned
    object before TDA or TDDFT. Call reset(mol) after changing the molecule.

    >>> from gpu4pyscf import dft
    >>> mf = dft.RKS(mol, xc='pbe0')
    >>> fitted = isdf_fit(mf).run()
    >>> td = fitted.TDDFT().run()
    >>> td_fixed = isdf_fit(mf.run(), response_only=True).TDA().run()
    """
    from gpu4pyscf.dft import rks, uks

    if not isinstance(mf, (rks.RKS, uks.UKS)):
        raise TypeError('Expected a molecular GPU RKS or UKS object')
    obj = mf.copy()
    if isinstance(obj, _ISDFBase):
        cls = _ISDFResponse if isinstance(obj, _ISDFResponse) else _ISDF
        obj = lib.view(obj, lib.drop_class(type(obj), cls))
    if getattr(obj, 'with_df', None) is not None and not response_only:
        obj = obj.undo_df()
    obj.with_isdf = ISDF(obj.mol, auxbasis, ratio, level)
    cls = _ISDFResponse if response_only else _ISDF
    return lib.set_class(obj, (cls, type(obj)))
