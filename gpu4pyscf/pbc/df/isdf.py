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

'''Interpolative separable density fitting on a uniform k-point mesh.'''

import contextlib
import itertools
import numpy as np
import cupy as cp
from cupyx.scipy.linalg import solve_triangular
from pyscf import __config__, lib
from pyscf.pbc.lib.kpts_helper import KPT_DIFF_TOL, is_zero
from pyscf.pbc.symm import geom
from gpu4pyscf.lib import logger
from gpu4pyscf.lib.cupy_helper import get_avail_mem
from gpu4pyscf.pbc import tools
from gpu4pyscf.pbc.df import fft, fft_jk
from gpu4pyscf.pbc.lib.kpts_helper import (
    _format_kpts_array, conjugate_kmesh_indices)

CHOLESKY_TOL = getattr(__config__, 'pbc_df_isdf_cholesky_tol', 1e-12)
METRIC_REG = getattr(__config__, 'pbc_df_isdf_metric_reg', 1e-12)
ISDF_RATIO = getattr(__config__, 'pbc_df_isdf_ratio', 12)


def _voronoi(cell, coords, memory):
    '''Nearest atom on the periodic lattice, including skew cells.'''
    a = cell.lattice_vectors()
    b = cell.reciprocal_vectors() / (2*np.pi)
    metric = a @ a.T
    shifts = [(0, 0, 0)]
    if np.any(metric != np.diag(metric.diagonal())):
        # After folding, the zero image is at most a corner radius R away.
        # Any closer image n satisfies |n_i| <= 1/2 + R |b_i|.
        corners = np.array(list(itertools.product((-.5, .5), repeat=3)))
        radius = np.linalg.norm(corners @ a, axis=1).max()
        bound = np.floor(.5 + radius * np.linalg.norm(b, axis=1)).astype(int)
        shifts = list(itertools.product(*(range(-n, n+1) for n in bound)))
    a, b = cp.asarray(a), cp.asarray(b)
    atoms = cp.asarray(cell.atom_coords()) @ b.T
    labels = cp.empty(len(coords), dtype=int)
    # Fractional, displaced and Cartesian vectors, norms and minimum.
    block = max(1, memory // (atoms.itemsize * cell.natm * (3*3 + 2)))
    for i, j in lib.prange(0, len(coords), block):
        dr = (coords[i:j] @ b.T)[:,None,:] - atoms
        dr -= cp.rint(dr)
        best = cp.full(dr.shape[:2], cp.inf)
        for shift in shifts:
            r = (dr - cp.asarray(shift)) @ a
            cp.minimum(best, cp.einsum('gai,gai->ga', r, r), out=best)
        labels[i:j] = best.argmin(axis=1)
    return labels


def _pivots(ao, ranks, orbit=None):
    '''Batched pivoted Cholesky of sum_k |AO_k AO_k^H|^2, column by column.'''
    nb, _, ng, _ = ao.shape
    rank = min(ng, max(ranks))
    diag = (cp.linalg.norm(ao, axis=-1)**4).sum(axis=1)
    threshold = CHOLESKY_TOL * diag.max(axis=1)
    history = cp.empty((nb, rank, ng))
    pivots = cp.empty((nb, rank), dtype=int)
    batch = cp.arange(nb)
    for i in range(rank):
        p = diag.argmax(axis=1)
        if i and orbit is not None:
            # Finish the current symmetry orbit before choosing the next one.
            local = cp.where(orbit == orbit[pivots[0,i-1]], diag, 0.)
            p = cp.where(local.max(axis=1) > threshold, local.argmax(axis=1), p)
        d = diag[batch, p]
        keep = d > threshold
        pivots[:,i] = cp.where(keep, p, -1)
        x = ao[batch,:,p,:].conj()
        col = (abs(ao @ x[...,None])**2).sum(axis=1)[:,:,0]
        if i:
            prev = history[:,:i]
            col -= (prev[batch,:,p][:,None,:] @ prev)[:,0]
        col *= cp.where(keep, d, 1.)[:,None]**(-.5)
        history[:,i] = col
        diag -= col**2
        diag[batch,p] = 0
    return pivots


def _orbits(cell, mesh):
    # Use space-group operations preserving the mesh and its FFT cutoff box.
    ops = [op for op in geom.search_space_group_ops(cell)
           if np.array_equal(abs(op.rot) @ mesh, mesh) and
           abs(op.trans * mesh - np.rint(op.trans * mesh)).max() < geom.SYMPREC]
    if len(ops) <= 1:
        return None
    rot = cp.asarray([op.rot for op in ops], dtype=float)
    trans = cp.asarray(np.rint([op.trans * mesh for op in ops]))
    ijk = cp.indices(tuple(mesh), dtype=float).reshape(3,-1)
    images = (rot @ ijk + trans[:,:,None]).astype(int) % cp.asarray(mesh)[None,:,None]
    images = (images[:,0]*mesh[1] + images[:,1])*mesh[2] + images[:,2]
    return images.min(axis=0)


def _select_points(cell, coords, ao, ratio, partition, memory, mesh=None):
    if partition is None:
        rank = int(np.ceil(ratio * cell.nao))
        orbit = _orbits(cell, cell.mesh if mesh is None else mesh)
        pivots = _pivots(ao[None], [rank], orbit)[0]
        points = pivots[pivots >= 0]
        if orbit is None or not len(points):
            return points
        # Drop a partial final orbit. A linearly dependent orbit can contain
        # more grid sites than independent columns.
        groups, first = cp.unique(orbit[points], return_index=True)
        groups = groups[first.argsort()]
        counts = cp.bincount(orbit)[groups].cumsum()
        return cp.where(cp.isin(orbit, groups[counts <= cp.maximum(rank, counts[0])]))[0]
    if partition != 'voronoi':
        raise ValueError(f'Unknown ISDF partition {partition!r}')
    labels = _voronoi(cell, coords, memory)
    counts = cp.bincount(labels, minlength=cell.natm).get()
    ranks = np.ceil(ratio * np.diff(cell.aoslice_by_atom()[:,2:])).astype(int).ravel()
    order = cp.argsort(labels)
    grid = cp.arange(counts.max())
    valid = grid < cp.asarray(counts)[:,None]
    idx = cp.zeros(valid.shape, dtype=int)
    idx[valid] = order
    blocks = ao[:,idx].transpose(1,0,2,3)
    blocks *= valid[:,None,:,None]
    pivots = _pivots(blocks, ranks)
    keep = (pivots >= 0) & (cp.arange(pivots.shape[1]) < cp.asarray(ranks)[:,None])
    return cp.take_along_axis(idx, pivots, axis=1)[keep]


def _kmesh(cell, kpts):
    # A common offset cancels in k differences. Also accept permuted meshes.
    dk = cell.get_scaled_kpts(kpts - kpts[0])
    dk -= np.floor(dk + KPT_DIFF_TOL)
    mesh = tuple(1 + np.count_nonzero(np.diff(np.sort(x)) > KPT_DIFF_TOL)
                 for x in dk.T)
    idx = np.rint(dk * mesh).astype(int)
    order = np.ravel_multi_index(idx.T, mesh, mode='wrap')
    if (np.prod(mesh) != len(kpts) or len(np.unique(order)) != len(kpts) or
            abs(dk - idx/mesh).max() > KPT_DIFF_TOL):
        raise ValueError('ISDF requires a complete uniform k-point mesh')
    return mesh, order.argsort()


def _grams(ao, x, mesh, pairs, memory):
    '''C_q(g,p) is the circular autocorrelation of S_k = AO_k(g) X_k(p)*.'''
    nk, ng = ao.shape[:2]
    npt = x.shape[1]
    item = np.dtype(np.complex128).itemsize
    # Bound both the output batch and FFT work arrays.
    nq = max(1, memory // (2 * item * ng * npt))
    block = max(1, memory // (2 * 4 * item * nk * npt))
    xh = x.conj().transpose(0,2,1)
    for i, j in lib.prange(0, len(pairs), nq):
        batch = pairs[i:j]
        grams = cp.empty((j-i, ng, npt), dtype=ao.dtype)
        for g, h in lib.prange(0, ng, block):
            s = ao[:,g:h] @ xh
            if nk == 1:
                grams[0,g:h] = abs(s[0])**2
            else:
                s = cp.fft.fftn(s.reshape(*mesh, -1), axes=(0,1,2))
                c = cp.fft.ifftn(abs(s)**2, axes=(0,1,2))
                grams[:,g:h] = c.reshape(nk, h-g, npt)[batch[:,0]]
        for (q, qm), gram in zip(batch, grams):
            yield q, qm, gram.real if q == qm else gram


def _project(cell, mesh, coords, points, gram, q, omega, memory):
    '''Fit one transfer and apply its Coulomb operator to blocks of zeta.'''
    ng, npt = gram.shape
    metric = gram[points]
    metric = (metric + metric.conj().T) * .5
    metric[cp.diag_indices(npt)] += METRIC_REG * metric.diagonal().real.max()
    # Solve M^T zeta^T = C^T, keeping zeta in the Gram buffer.
    chol = cp.linalg.cholesky(metric.T)
    block = max(1, memory // (2 * npt * gram.itemsize))
    for i, j in lib.prange(0, ng, block):
        z = solve_triangular(chol, gram[i:j].T, lower=True)
        gram[i:j] = solve_triangular(chol, z, lower=True, trans='C', overwrite_b=True).T

    phase = None if is_zero(q) else cp.exp(-1j * (coords @ cp.asarray(q)))
    coul = tools.get_coulG(cell, q, mesh=mesh, omega=omega)
    # Phase-modulated functions, Fourier coefficients, inverse FFT and workspace.
    block = max(1, memory // (4 * ng * np.dtype(np.complex128).itemsize))
    v = cp.empty((npt, npt), dtype=gram.dtype)
    for i, j in lib.prange(0, npt, block):
        z = gram[:,i:j].T
        fg = tools.fft(z if phase is None else z * phase, mesh)
        fg *= coul
        potential = tools.ifft(fg, mesh)
        del fg
        if phase is not None:
            potential *= phase.conj()
        if gram.dtype == np.float64:
            potential = potential.real
        # Conjugate the block instead of the full interpolation table.
        v[i:j] = (potential.conj() @ gram).conj()
    return (v + v.conj().T) * (.5 * cell.vol / ng)


def _exchange(x, dm, kernel, mesh):
    '''Circular convolution over k. The kernel already includes 1/Nk.'''
    nk, npt = x.shape[:2]
    xh = x.conj().transpose(0,2,1)
    d = x @ dm @ xh
    if nk == 1:
        d *= kernel
    else:
        d = cp.fft.fftn(d.reshape(*mesh, -1), axes=(0,1,2))
        d *= kernel
        d = cp.fft.ifftn(d, axes=(0,1,2)).reshape(nk, npt, npt)
    return xh @ d @ x


class KISDF(fft.FFTDF):
    '''GPU ISDF for a complete uniform mesh of Bloch orbitals.

    Use as mf.with_df in GPU4PySCF or mf.rsjk in PySCF. NumPy density
    matrices request NumPy results. ratio sets the target points per AO.
    Global selection keeps complete grid symmetry orbits. partition='voronoi'
    selects points locally but fits globally. exact_j uses the underlying
    FFTDF Coulomb matrix. Off-mesh bands fall back to FFTDF.
    '''

    _keys = fft.FFTDF._keys | {'ratio', 'partition', 'exact_j'}

    def __init__(self, cell, kpts=None, ratio=ISDF_RATIO, partition=None, exact_j=False):
        super().__init__(cell, kpts)
        self.ratio = ratio
        self.partition = partition
        self.exact_j = exact_j
        self.reset()

    def reset(self, cell=None):
        self._signature = self._x = self._points = None
        self._kernels = {}
        return super().reset(cell)

    @contextlib.contextmanager
    def range_coulomb(self, omega):
        # Selection and interpolation do not depend on the Coulomb operator.
        with self.cell.with_range_coulomb(omega):
            yield self

    def build(self, omega=None):
        if omega is None:
            omega = self.cell.omega
        cell, kpts = self.cell, self.kpts.kpts
        signature = (tuple(self.mesh), kpts.tobytes(), self.ratio, self.partition)
        if signature == self._signature and omega in self._kernels:
            return self
        if self.ratio <= 0:
            raise ValueError('ISDF ratio must be positive')
        if cell.dimension != 3:
            raise NotImplementedError('ISDF requires a 3D cell')
        log = logger.new_logger(self)
        t0 = log.init_timer()
        coords = cp.asarray(self.grids.coords)
        ao = self._numint.eval_ao(cell, coords, kpts=self.kpts)
        memory = int(min(self.max_memory * 1e6, get_avail_mem()))
        if signature != self._signature:
            self.reset()
            self._mesh_k, self._order = _kmesh(cell, kpts)
            self._points = _select_points(cell, coords, ao, self.ratio, self.partition, memory, self.mesh)
            if not len(self._points):
                raise ValueError('No independent AO products on the ISDF mesh')
            self._signature = signature
        ao = cp.ascontiguousarray(ao[self._order])
        self._x = x = ao[:,self._points]
        nk, npt = x.shape[:2]
        t0 = log.timer('ISDF selection (%d points)' % npt, *t0)
        mesh = self._mesh_k
        pairs = conjugate_kmesh_indices(mesh, return_pair=True)
        qpts = cell.make_kpts(mesh, wrap_around=True)
        v = cp.empty((nk,npt,npt), dtype=x.dtype)
        for q, qm, gram in _grams(ao, x, mesh, pairs, memory):
            # K(k) uses V(k'-k), hence store V(q) at -q for convolution.
            v[qm] = _project(cell, self.mesh, coords, self._points, gram, qpts[q], omega, memory)
            if q != qm:
                v[q] = v[qm].conj()
        j = v[0].real
        if nk > 1:
            j = j.copy()
            v = cp.fft.fftn(v.reshape(*mesh, -1), axes=(0,1,2)).real.copy() / nk
        self._kernels[omega] = j, v
        log.timer('ISDF Coulomb projection', *t0)
        return self

    def get_jk(self, dm, hermi=1, kpts=None, kpts_band=None,
               with_j=True, with_k=True, omega=None, exxdiv=None):
        if omega is None:
            omega = self.cell.omega
        points = self.kpts.kpts
        if kpts is None:
            kpts = self.kpts if len(points) > 1 else points[0]
        ks = _format_kpts_array(kpts)[0]
        bands = None if kpts_band is None else _format_kpts_array(kpts_band)[0]
        host = isinstance(dm, np.ndarray)
        dm = cp.asarray(dm)
        dms = fft_jk._format_dms(dm, ks)
        vj = vk = None
        fallback = (points.shape != ks.shape or abs(points - ks).max() > KPT_DIFF_TOL
                    or exxdiv not in (None, 'ewald'))
        if bands is not None:
            diff = abs(bands[:,None] - ks).max(axis=-1)
            fallback |= (diff.min(axis=1) > KPT_DIFF_TOL).any()
        if fallback or (self.exact_j and with_j):
            # FFTDF contracts real charge densities. Split transition
            # densities into Hermitian parts to retain complex linearity.
            with self.range_coulomb(omega):
                if with_j and hermi == 0 and (cp.iscomplexobj(dm) or not is_zero(ks)):
                    adj = dms.conj().swapaxes(-1,-2)
                    parts = cp.stack(((dms+adj)*.5, (dms-adj)*(-.5j)))
                    jr, ji = super().get_jk(parts, 1, ks, bands, with_k=False)[0]
                    vj = jr + 1j*ji
                elif with_j:
                    vj = super().get_jk(dms, hermi, ks, bands, with_k=False)[0]
                if fallback and with_k:
                    vk = super().get_jk(dms, hermi, ks, bands, False, True, exxdiv=exxdiv)[1]
        if not fallback and (with_k or (with_j and not self.exact_j)):
            self.build(omega)
            j, kernel = self._kernels[omega]
            x, order = self._x, self._order
            xh = x.conj().transpose(0,2,1)
            if with_j and not self.exact_j:
                vj = cp.empty(dms.shape, dtype=cp.result_type(x, dms))
                for out, d in zip(vj, dms):
                    rho = cp.einsum('kpi,kpi->p', x @ d[order], x.conj()) / len(ks)
                    out[order] = xh @ (x * (j @ rho)[:,None])
                if bands is not None:
                    vj = vj[:,diff.argmin(axis=1)]
            if with_k:
                vk = cp.empty(dms.shape, dtype=cp.result_type(x, dms))
                for out, d in zip(vk, dms):
                    out[order] = _exchange(x, d[order], kernel, self._mesh_k)
                if exxdiv == 'ewald':
                    with self.range_coulomb(omega):
                        fft_jk._ewald_exxdiv_for_G0(self.cell, ks, dms, vk)
                if bands is not None:
                    vk = vk[:,diff.argmin(axis=1)]

        def format_output(v):
            if v is not None:
                v = fft_jk._format_jks(v, dm, bands, kpts)
                if bands is not None and np.ndim(kpts_band) == 1:
                    v = v[...,0,:,:]
                return v.get() if host else v
        return format_output(vj), format_output(vk)
