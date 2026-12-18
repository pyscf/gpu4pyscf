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
# modified by Xiaojie Wu <wxj6000@gmail.com>; Zhichen Pu <hoshishin@163.com>

"""
DIIS
"""

import numpy as np
import cupy as cp
import scipy.linalg
import scipy.optimize
import pyscf.scf.diis as cpu_diis
import gpu4pyscf.lib as lib
from gpu4pyscf.lib import logger
from gpu4pyscf.lib.cupy_helper import (
    contract, eigh, sandwich_dot, pack_tril, unpack_tril, get_avail_mem,
    asarray)

# J. Mol. Struct. 114, 31-34 (1984); DOI:10.1016/S0022-2860(84)87198-7
# PCCP, 4, 11 (2002); DOI:10.1039/B108658H
# GEDIIS, JCTC, 2, 835 (2006); DOI:10.1021/ct050275a
# C2DIIS, IJQC, 45, 31 (1993); DOI:10.1002/qua.560450106
# SCF-EDIIS, JCP 116, 8255 (2002); DOI:10.1063/1.1470195

# error vector = SDF-FDS
# error vector = F_ai ~ (S-SDS)*S^{-1}FDS = FDS - SDFDS ~ FDS-SDF in converge
class CDIIS(lib.diis.DIIS):
    """Commutator DIIS for SCF.

    Treat ``Corth`` as immutable once history is recorded; reassign ``Corth``
    or call ``reset()`` when changing the orthogonal basis.
    """

    incore = None
    real_coeff = True

    def __init__(self, mf=None, filename=None):
        lib.diis.DIIS.__init__(self, mf, filename)
        self.rollback = False
        self.Corth = None
        self._corth_id = None
        self.space = 8
        self.damp = 0

    def _clear_history(self):
        self._buffer = {}
        self._bookkeep = []
        self._head = 0
        self._H = None
        self._xprev = None
        self._err_vec_touched = False

    def _on_corth_change(self):
        self._clear_history()

    def reset(self, mol=None):
        self._clear_history()
        self.Corth = None
        self._corth_id = None

    def _combine(self, c):
        if np.any(c.imag):
            raise NotImplementedError('SCF DIIS requires real extrapolation coefficients')
        return super()._combine(c.real)

    def update(self, s, d, f, *args, **kwargs):
        if cp.iscomplexobj(d) or cp.iscomplexobj(f):
            s = s.astype(cp.complex128, copy=False)
            d = d.astype(cp.complex128, copy=False)
            f = f.astype(cp.complex128, copy=False)
        errvec = self._sdf_err_vec(s, d, f)
        if self._corth_id is None:
            self._corth_id = id(self.Corth)
        elif id(self.Corth) != self._corth_id:
            self._on_corth_change()
            self._corth_id = id(self.Corth)
        if self.incore is None:
            mem_avail = get_avail_mem()
            self.incore = errvec.nbytes*2 * (20+self.space) < mem_avail
            if not self.incore:
                logger.debug(self, 'Large system detected. DIIS intermediates '
                             'are saved in the host memory')
        if self.Corth.ndim == 3:
            nao, nmo = self.Corth.shape[-2:]
        else:
            assert self.Corth.ndim == 2
            nao, nmo = self.Corth.shape
        errvec = pack_tril(errvec.reshape(-1,nmo,nmo))
        f_prev = kwargs.get('f_prev', None)
        if not self.damp or abs(self.damp) < 1e-6 or f_prev is None:
            f_in = f
        else:
            if isinstance(f_prev, (tuple, list)):
                f_prev = cp.stack([asarray(x) for x in f_prev])
            else:
                f_prev = asarray(f_prev)
            f_in = f * (1 - self.damp) + f_prev * self.damp
        f_tril = pack_tril(f_in.reshape(-1,nao,nao))
        xnew = lib.diis.DIIS.update(self, f_tril, xerr=errvec)
        if self.rollback > 0 and len(self._bookkeep) == self.space:
            self._bookkeep = self._bookkeep[-self.rollback:]
        return unpack_tril(xnew).reshape(f.shape)

    def get_num_vec(self):
        if self.rollback:
            return self._head
        else:
            return len(self._bookkeep)

    def _sdf_err_vec(self, s, d, f):
        '''error vector = SDF - FDS'''
        if f.ndim == s.ndim+1: # UHF
            assert len(f) == 2
            if s.ndim == 2: # molecular SCF or single k-point
                if self.Corth is None:
                    self.Corth = eigh(f[0], s)[1]
                sdf = cp.empty_like(f)
                s.dot(d[0]).dot(f[0], out=sdf[0])
                s.dot(d[1]).dot(f[1], out=sdf[1])
                sdf = sandwich_dot(sdf, self.Corth)
                errvec = sdf - sdf.conj().transpose(0,2,1)
            else: # k-points
                if self.Corth is None:
                    self.Corth = cp.empty_like(s)
                    for k, (fk, sk) in enumerate(zip(f[0], s)):
                        self.Corth[k] = eigh(fk, sk)[1]
                Corth = asarray(self.Corth)
                assert f.ndim == 4
                nmo = Corth.shape[-1]
                sdf = cp.empty((f.shape[0], f.shape[1], nmo, nmo), dtype=f.dtype)
                tmp = contract('Kij,Kjk->Kik', d[0], f[0])
                sdf_a = contract('Kij,Kjk->Kik', s, tmp)
                tmp = contract('Kpq,Kqj->Kpj', sdf_a, Corth)
                contract('Kpj,Kpi->Kij', tmp, Corth.conj(), out=sdf[0])

                tmp = contract('Kij,Kjk->Kik', d[1], f[1])
                sdf_b = contract('Kij,Kjk->Kik', s, tmp)
                tmp = contract('Kpq,Kqj->Kpj', sdf_b, Corth)
                contract('Kpj,Kpi->Kij', tmp, Corth.conj(), out=sdf[1])
                errvec = sdf - sdf.conj().transpose(0,1,3,2)
        else: # RHF
            assert f.ndim == s.ndim
            if f.ndim == 2: # molecular SCF or single k-point
                if self.Corth is None:
                    self.Corth = eigh(f, s)[1]
                sdf = s.dot(d).dot(f)
                sdf = sandwich_dot(sdf, self.Corth)
                errvec = sdf - sdf.conj().T
            else: # k-points
                if self.Corth is None:
                    self.Corth = cp.empty_like(s)
                    for k, (fk, sk) in enumerate(zip(f, s)):
                        self.Corth[k] = eigh(fk, sk)[1]
                sd = contract('Kij,Kjk->Kik', s, d)
                sdf = contract('Kij,Kjk->Kik', sd, f)
                Corth = asarray(self.Corth)
                sdf = contract('Kpq,Kqj->Kpj', sdf, Corth)
                sdf = contract('Kpj,Kpi->Kij', sdf, Corth.conj())
                errvec = sdf - sdf.conj().transpose(0,2,1)
        return errvec.ravel()

SCFDIIS = SCF_DIIS = DIIS = CDIIS
