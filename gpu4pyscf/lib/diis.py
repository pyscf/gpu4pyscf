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
#
# Author: Qiming Sun <osirpt.sun@gmail.com>
#
# modified by Xiaojie Wu <wxj6000@gmail.com>; Jiashu Liang <jsliang25@gmail.com>

"""Direct Inversion in the Iterative Subspace (DIIS) for GPU4PySCF."""

import sys
import numpy as np
import cupy
from pyscf.lib import logger
from pyscf import __config__

# PCCP, 4, 11 (2002); DOI:10.1039/B108658H
# GEDIIS, JCTC, 2, 835 (2006); DOI:10.1021/ct050275a
# C2DIIS, IJQC, 45, 31 (1993); DOI:10.1002/qua.560450106
# SCF-EDIIS, JCP 116, 8255 (2002); DOI:10.1063/1.1470195


class DIIS(object):
    '''Direct inversion in the iterative subspace method.

    Attributes:
        space : int
            DIIS subspace size. The maximum number of the vectors to be stored.
        min_space
            The minimal size of subspace before DIIS extrapolation.

    Functions:
        update(x, xerr=None) :
            If xerr the error vector is given, this function will push the target
            vector and error vector in the DIIS subspace, and use the error vector
            to extrapolate the vector and return the extrapolated vector.
            If xerr is None, this function will take the difference between
            the current given vector and the last given vector as the error
            vector to extrapolate the vector.

    Examples:

    >>> from pyscf import gto, scf, lib
    >>> mol = gto.M(atom='H 0 0 0; H 0 0 1', basis='ccpvdz')
    >>> mf = scf.RHF(mol)
    >>> h = mf.get_hcore()
    >>> s = mf.get_ovlp()
    >>> e, c = mf.eig(h, s)
    >>> occ = mf.get_occ(e, c)
    >>> # DIIS without error vector
    >>> adiis = lib.diis.DIIS()
    >>> for i in range(7):
    ...     dm = mf.make_rdm1(c, occ)
    ...     f = h + mf.get_veff(mol, dm)
    ...     if i > 1:
    ...         f = adiis.update(f)
    ...     e, c = mf.eig(f, s)
    ...     print('E_%d = %.12f' % (i, mf.energy_tot(dm, h, mf.get_veff(mol, dm))))
    E_0 = -1.050329433306
    E_1 = -1.098566175145
    E_2 = -1.100103795287
    E_3 = -1.100152104615
    E_4 = -1.100153706922
    E_5 = -1.100153764848
    E_6 = -1.100153764878

    >>> # Take Hartree-Fock gradients as the error vector
    >>> adiis = lib.diis.DIIS()
    >>> for i in range(7):
    ...     dm = mf.make_rdm1(c, occ)
    ...     f = h + mf.get_veff(mol, dm)
    ...     if i > 1:
    ...         f = adiis.update(f, mf.get_grad(c, occ, f))
    ...     e, c = mf.eig(f, s)
    ...     print('E_%d = %.12f' % (i, mf.energy_tot(dm, h, mf.get_veff(mol, dm))))
    E_0 = -1.050329433306
    E_1 = -1.098566175145
    E_2 = -1.100103795287
    E_3 = -1.100152104615
    E_4 = -1.100153763813
    E_5 = -1.100153764878
    E_6 = -1.100153764878
    '''

    incore = getattr(__config__, 'lib_diis_DIIS_incore', True)

    def __init__(self, dev=None, filename=None, incore=None):
        '''
        use incore by default
        '''

        if dev is not None:
            self.verbose = dev.verbose
            self.stdout = dev.stdout
        else:
            self.verbose = logger.INFO
            self.stdout = sys.stdout
        self.space = 6
        self.min_space = 1
        if incore is not None:
            self.incore = incore # Whether stored in GPU memory

        # data stored in GPU memory or host memory, not on disk
        assert filename is None
        self._diisfile = None
        self._buffer = {}
        self._bookkeep = [] # keep the ordering of input vectors
        self._head = 0
        self._H = None
        self._xprev = None
        self._err_vec_touched = False
        # Keep general lib.DIIS backward-compatible with complex weights;
        # Hermitian SCF subclasses (CDIIS/ODIIS) opt in to real_coeff=True.
        self.real_coeff = False
        # Expose active slot order and Pulay weights for inspection and subclasses.
        self._last_slots = []
        self._last_c = None

    def reset(self, mol=None):
        '''Clear all stored vectors, error Gram matrix, and bookkeeping state.'''
        self._buffer.clear()
        self._bookkeep = []
        self._head = 0
        self._H = None
        self._xprev = None
        self._err_vec_touched = False
        self._last_slots = []
        self._last_c = None

    def _store(self, key, value, own=False):
        if not self.incore and isinstance(value, cupy.ndarray):
            value = value.get()
        elif (not own) and hasattr(value, 'copy'):
            # Store an independent copy (for both device incore arrays and host
            # NumPy arrays when incore=False) so caller in-place edits never
            # mutate stored DIIS history.
            value = value.copy()
        self._buffer[key] = value

    def _next_slot(self):
        '''Select the ring-buffer slot for the next stored vector: overwrite the
        oldest slot when the window is full (even if _bookkeep is out-of-order
        after a prior wrap + space expansion), or pick a free slot otherwise.'''
        if self.space <= 0:
            return 0
        if len(self._bookkeep) >= self.space:
            return self._bookkeep[0]
        slot = 0 if self._head >= self.space else self._head
        if slot in self._bookkeep:
            for cand in range(self.space):
                if cand not in self._bookkeep:
                    return cand
        return slot

    def _push_err_vec(self, xerr, own=False):
        self._err_vec_touched = True
        self._head = self._next_slot()
        key = 'e%d' % self._head
        self._store(key, xerr.ravel(), own=own)

    def push_err_vec(self, xerr):
        self._push_err_vec(xerr, own=False)

    def _push_vec(self, x, own=False):
        x = x.ravel()

        if len(self._bookkeep) >= self.space:
            self._bookkeep = self._bookkeep[1-self.space:]

        if self._err_vec_touched:
            # Deduplicate slot indices when _head wraps after trimming/rollback.
            if self._head in self._bookkeep:
                self._bookkeep.remove(self._head)
            self._bookkeep.append(self._head)
            key = 'x%d' % (self._head)
            self._store(key, x, own=own)
            self._head += 1

        elif self._xprev is None:
            self._store('xprev', x, own=own)
            self._xprev = self._buffer['xprev']

        else:
            slot = self._next_slot()
            self._head = slot
            if self._head in self._bookkeep:
                self._bookkeep.remove(self._head)
            self._bookkeep.append(self._head)
            ekey = 'e%d' % self._head
            xkey = 'x%d' % self._head
            self._store(xkey, x, own=own)
            if (not self.incore) and isinstance(self._xprev, np.ndarray) and (xkey in self._buffer):
                self._buffer[ekey] = self._buffer[xkey] - self._xprev
            else:
                xprev = cupy.asarray(self._xprev) if isinstance(x, cupy.ndarray) else self._xprev
                self._store(ekey, x - xprev, own=True)
            self._head += 1

    def push_vec(self, x):
        self._push_vec(x, own=False)

    def get_err_vec(self, idx):
        if self._buffer:
            return self._buffer['e%d'%idx]
        else:
            return self._diisfile['e%d'%idx]

    def get_vec(self, idx):
        if self._buffer:
            return self._buffer['x%d'%idx]
        else:
            return self._diisfile['x%d'%idx]

    def get_num_vec(self):
        return len(self._bookkeep)

    def _clear_history(self):
        '''Clear stored subspace buffers/Gram matrix while keeping instance
        configuration (space, min_space, incore, Corth, etc.) intact.'''
        self._buffer.clear()
        self._bookkeep = []
        self._head = 0
        self._H = None
        self._xprev = None
        self._err_vec_touched = False
        self._last_slots = []
        self._last_c = None

    def _sync_space_capacity(self):
        '''Reconcile Gram matrix capacity and ring-buffer write pointer when
        self.space was modified between SCF runs (preserving history on window
        expansion and resetting cleanly on shrink).'''
        if self._H is not None and self._H.shape[0] != self.space + 1:
            old_h_dim = int(self._H.shape[0])
            if (
                self.space + 1 > old_h_dim
                and self._bookkeep
                and max(self._bookkeep) + 1 < old_h_dim
            ):
                new_H = np.zeros((self.space + 1, self.space + 1), dtype=self._H.dtype)
                new_H[0, 1:] = new_H[1:, 0] = 1
                new_H[:old_h_dim, :old_h_dim] = self._H
                self._H = new_H
                self._head = max(self._bookkeep) + 1
            else:
                self._clear_history()

    def update(self, x, xerr=None):
        '''Extrapolate vector

        * If xerr the error vector is given, this function will push the target
        vector and error vector in the DIIS subspace, and use the error vector
        to extrapolate the vector and return the extrapolated vector.
        * If xerr is None, this function will take the difference between
        the current given vector and the last given vector as the error
        vector to extrapolate the vector.
        '''
        return self._update_owned(x, xerr=xerr, own_x=False, own_xerr=False)

    def _update_owned(self, x, xerr=None, *, own_x=False, own_xerr=False):
        '''Internal update entry allowing native CDIIS/ODIIS to transfer
        ownership of freshly allocated exclusive ``pack_tril`` arrays without
        an extra device copy; public ``update`` always stores defensive copies.'''
        # WHY: When a caller reuses an external DIIS instance across geometry
        # steps where overlap linear-dependency truncation changes nmo (or nao),
        # existing packed error/Fock vectors have incompatible lengths. Discard
        # incompatible history BEFORE writing a new slot or updating _H, while
        # preserving all history untouched on compatible warm restarts.
        self._sync_space_capacity()
        if self._bookkeep:
            ref_slot = self._bookkeep[-1]
            x_old = self._buffer.get('x%d' % ref_slot)
            e_old = self._buffer.get('e%d' % ref_slot)
            incompat = (x_old is not None and int(np.size(x_old)) != int(x.size))
            if xerr is not None and e_old is not None and int(np.size(e_old)) != int(xerr.size):
                incompat = True
            if incompat:
                self._clear_history()
        elif self._xprev is not None and int(np.size(self._xprev)) != int(x.size):
            self._clear_history()

        inst_dict = getattr(self, '__dict__', {})
        if xerr is not None:
            if own_xerr and 'push_err_vec' not in inst_dict and type(self).push_err_vec is _ORIG_DIIS_PUSH_ERR_VEC:
                self._push_err_vec(xerr, own=True)
            else:
                self.push_err_vec(xerr)
        if own_x and 'push_vec' not in inst_dict and type(self).push_vec is _ORIG_DIIS_PUSH_VEC:
            self._push_vec(x, own=True)
        else:
            self.push_vec(x)

        nd = self.get_num_vec()
        if nd == 0:
            return x.copy().reshape(x.shape)

        # Populate Gram row/column for the newly pushed error vector BEFORE
        # checking nd < self.min_space (matching pyscf.lib.diis) so early slots
        # do not leave uninitialized zeros in self._H when min_space >= 2.
        dt = self.get_err_vec(self._head-1)
        real_coeff = getattr(self, 'real_coeff', False)
        # WHY: Accumulate Gram inner products in float64/complex128 even for
        # float32/complex64 error vectors so large-minus-large cancellation
        # does not round away small orthogonal error components, while hoisting
        # dt promotion outside the slot loop to avoid redundant conversions.
        dt_is_cplx = bool(np.iscomplexobj(dt))
        if self._H is None:
            h_dtype = np.float64 if real_coeff else (np.complex128 if dt_is_cplx else np.float64)
            self._H = np.zeros((self.space+1,self.space+1), h_dtype)
            self._H[0,1:] = self._H[1:,0] = 1
        elif (not real_coeff) and dt_is_cplx and (not np.iscomplexobj(self._H)):
            self._H = self._H.astype(np.complex128)
        active = self._bookkeep if len(self._bookkeep) == nd else range(nd)
        dt_f64 = None if dt_is_cplx else dt.astype(np.float64, copy=False)
        dt_c128 = dt.astype(np.complex128, copy=False) if dt_is_cplx else None
        head_slot = self._head - 1
        for i in active:
            dti = self.get_err_vec(i)
            if dt_is_cplx or np.iscomplexobj(dti):
                if dt_c128 is None:
                    dt_c128 = dt.astype(np.complex128, copy=False)
                dt_p = dt_c128
                dti_p = dt_c128 if i == head_slot else dti.astype(np.complex128, copy=False)
            else:
                dt_p = dt_f64
                dti_p = dt_f64 if i == head_slot else dti.astype(np.float64, copy=False)
            tmp = cupy.asnumpy(dt_p.conj().dot(dti_p))
            if real_coeff:
                # For real weights c, c^T B c = c^T Re(B) c because Im(B) is
                # skew-symmetric; solving over Re(B) keeps Pulay weights real so
                # complex Hermitian Fock matrices retain real diagonals after unpack_tril.
                tmp = float(np.real(tmp))
                self._H[self._head,i+1] = tmp
                self._H[i+1,self._head] = tmp
            else:
                if np.iscomplexobj(tmp) and (not np.iscomplexobj(self._H)):
                    self._H = self._H.astype(np.complex128)
                self._H[self._head,i+1] = tmp
                self._H[i+1,self._head] = tmp.conjugate()
        dt = dt_f64 = dt_c128 = None

        if nd < self.min_space:
            if (not self._err_vec_touched) and nd > 0 and self._bookkeep:
                # WHY: Advance _xprev during min_space > 1 warmup so each
                # auto-error step uses (x_k - x_{k-1}) rather than (x_k - x_0).
                last_xkey = 'x%d' % self._bookkeep[-1]
                if last_xkey in self._buffer:
                    self._buffer['xprev'] = self._buffer[last_xkey]
                else:
                    self._store('xprev', x.ravel(), own=False)
                self._xprev = self._buffer['xprev']
            self._last_slots = []
            self._last_c = None
            return x.copy().reshape(x.shape)

        if self._xprev is None:
            xnew = cupy.asarray(self.extrapolate(nd))
        else:
            self._xprev = None # release memory first
            self._buffer.pop('xprev', None)
            xext = self.extrapolate(nd)
            if (not self.incore) and isinstance(xext, np.ndarray) and self._diisfile is None:
                # xext is already an unaliased host array; keep it directly as
                # _xprev before uploading to device, saving one D2H per cycle.
                self._buffer['xprev'] = xext
                self._xprev = xext
                xnew = cupy.asarray(xext)
            else:
                xnew = cupy.asarray(xext)
                # _store makes one unaliased copy (or host copy when incore=False);
                # share that single private buffer with _xprev to avoid duplicating
                # the vector while keeping the returned array unaliased.
                self._store('xprev', xnew)
                self._xprev = self._buffer['xprev']
        return xnew.reshape(x.shape)

    def _combine_slots(self, slots, c):
        '''Linearly combine stored vectors with weights ``c`` into a fresh
        unaliased array: accumulate in high precision (float64/complex128) and
        preserve the active Fock history dtype (e.g., all-float32 returns
        float32 before H2D upload, expanding to complex only when history or
        weights are genuinely complex).'''
        vecs = [self.get_vec(s) for s in slots]
        vec_dt = np.result_type(*(v.dtype for v in vecs))
        if np.issubdtype(vec_dt, np.integer) or vec_dt == np.bool_:
            vec_dt = np.float64
        c_is_cplx = bool(np.iscomplexobj(c) and np.any(np.imag(c) != 0))
        if c_is_cplx and not np.iscomplexobj(np.empty(0, dtype=vec_dt)):
            out_dt = np.result_type(vec_dt, np.complex64)
        else:
            out_dt = vec_dt
        acc_dt = np.result_type(out_dt, np.asarray(c).dtype, np.float64)
        first = vecs[0]
        c0 = acc_dt.type(c[0])
        if first.dtype == acc_dt:
            xnew = first * c0
        else:
            xnew = first.astype(acc_dt, copy=True) * c0
        for vec, ci in zip(vecs[1:], c[1:]):
            v_acc = vec if vec.dtype == acc_dt else vec.astype(acc_dt, copy=False)
            xnew += v_acc * acc_dt.type(ci)
        if xnew.dtype != out_dt:
            if (not np.iscomplexobj(np.empty(0, dtype=out_dt))) and np.iscomplexobj(xnew):
                xnew = xnew.real
            # WHY: .real on complex128 produces a strided view (c_contiguous=False),
            # which breaks unpack_tril's C-pointer contiguity contract if uncopied.
            xnew = xnew.astype(out_dt, order='C', copy=not xnew.flags.c_contiguous)
        return xnew

    def extrapolate(self, nd=None):
        if nd is None:
            nd = self.get_num_vec()
        if nd == 0:
            raise RuntimeError('No vector found in DIIS object.')
        use_bookkeep = (len(self._bookkeep) == nd)
        slots = list(self._bookkeep) if use_bookkeep else list(range(nd))
        n_slots = len(slots)
        if slots == list(range(n_slots)):
            B_full = self._H[1 : n_slots + 1, 1 : n_slots + 1]
        else:
            idx1 = [s + 1 for s in slots]
            B_full = self._H[np.ix_(idx1, idx1)]
        if getattr(self, 'real_coeff', False):
            B_full = np.real(B_full).astype(np.float64, copy=False)

        h = np.zeros((n_slots + 1, n_slots + 1), dtype=B_full.dtype)
        h[0, 1:] = h[1:, 0] = 1
        h[1:, 1:] = B_full
        g = np.zeros(n_slots + 1, h.dtype)
        g[0] = 1

        w, v = np.linalg.eigh(h)
        if any(abs(w) < 1e-14):
            logger.debug(self, 'Linear dependence found in DIIS error vectors.')
            idx = abs(w) > 1e-14
            c_full = (v[:, idx] / w[idx]).dot(v[:, idx].T.conj().dot(g))
        else:
            try:
                c_full = np.linalg.solve(h, g)
            except np.linalg.LinAlgError as e:
                logger.warn(self, ' diis singular, eigh(h) %s', w)
                raise e
        c = c_full[1:]
        self._last_slots = slots
        self._last_c = c
        logger.debug1(self, 'diis-c %s', c_full)
        return self._combine_slots(slots, c)


_ORIG_DIIS_UPDATE = DIIS.update
_ORIG_DIIS_PUSH_ERR_VEC = DIIS.push_err_vec
_ORIG_DIIS_PUSH_VEC = DIIS.push_vec
