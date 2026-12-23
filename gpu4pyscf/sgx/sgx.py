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

'''
Seminumerical exchange (sgX, also known as COSX) on the GPU

On the grid r_g, w_g of pyscf.sgx (built on the CPU),

    K = X^T G,   G_g = A(r_g) F_g,   F = (X D) * w,

with X the values of the Cartesian AOs on the grid and A(r) the electrostatic
potential integrals of the AO pairs at r. On each block of 128 grid points,
shell pairs whose contribution is negligible for the given density matrix are
skipped. K agrees with pyscf.sgx with fit_ovlp=False and without P-junction
screening.

Supported: s, p and d shells, Cartesian and spherical basis, real symmetric
density matrices, Hartree-Fock and global hybrid functionals.
'''

import ctypes
import numpy as np
import cupy as cp
from pyscf import gto, lib
from pyscf.sgx import sgx as sgx_cpu
from gpu4pyscf.lib import logger
from gpu4pyscf.lib.cupy_helper import load_library
from gpu4pyscf.scf import hf, jk

libsgx = load_library('libsgx')

LMAX = 2
# sgx.cuh
GRID_POINTS_PER_BLOCK = 128
PAIR_CLASSES = ((0, 0), (1, 0), (1, 1), (2, 0), (2, 1), (2, 2))
# libcint keeps the angular factors of s and p functions out of the contraction
# coefficients (CINTcommon_fac_sp); the kernels evaluate plain Cartesian Gaussians.
_SP_FACTOR = {0: 0.282094791773878143, 1: 0.488602511902919921}

def _ptr(a):
    return ctypes.cast(a.data.ptr, ctypes.c_void_p)

def _cart_basis(mol):
    '''Shells as SGXpair_data takes them: (l, nprim, Cartesian AO offset) per
    contraction, centers, and the exponents and coefficients, shell by shell.'''
    ao_loc = mol.ao_loc_nr(cart=True)
    bas, centers, exponents, coefficients = [], [], [], []
    for ib in range(mol.nbas):
        l = mol.bas_angular(ib)
        if l > LMAX:
            raise NotImplementedError(f'SGX on GPU supports s, p and d shells; shell {ib} has l = {l}')
        nprim, nctr = mol.bas_nprim(ib), mol.bas_nctr(ib)
        ptr = mol._bas[ib, gto.PTR_COEFF]
        coeff = mol._env[ptr:ptr+nprim*nctr].reshape(nctr, nprim) * _SP_FACTOR.get(l, 1.)
        ncart = (l + 1) * (l + 2) // 2
        for ic in range(nctr):
            bas.append((l, nprim, ao_loc[ib] + ic * ncart))
            centers.append(mol.bas_coord(ib))
            exponents.append(mol.bas_exp(ib))
            coefficients.append(coeff[ic])
    return (np.asarray(bas, dtype=np.int32), np.asarray(centers, dtype=np.float64),
            np.concatenate(exponents), np.concatenate(coefficients))

class SGX(lib.StreamObject):
    '''Builds the sgX exchange matrix of one molecule on the GPU.

    Attributes, as in pyscf.sgx.SGX:
        grids_level_f : int
            Grid level of pyscf.sgx. Default is 2. The switch from a coarse
            grid (grids_level_i) to grids_level_f is not implemented.
        grids_thrd : float
            Grid points where all weighted AO values are below this in
            absolute value are dropped. Default is 1e-10.
    '''

    _keys = {'mol', 'grids_level_i', 'grids_level_f', 'grids_thrd', 'grids'}

    def __init__(self, mol):
        self.mol = mol
        self.stdout = mol.stdout
        self.verbose = mol.verbose
        self.grids_level_i = 2
        self.grids_level_f = 2
        self.grids_thrd = 1e-10
        self.grids = None
        self._data = None

    def build(self, level=None):
        if level is None:
            level = self.grids_level_f
        if self.grids_level_i != self.grids_level_f:
            raise NotImplementedError('SGX on GPU uses one grid: grids_level_i must equal grids_level_f')
        log = logger.new_logger(self)
        t0 = log.init_timer()
        mol = self.mol
        cpu = sgx_cpu.SGX(mol)
        cpu.grids_thrd = self.grids_thrd
        self.grids = grids = cpu.build(level=level).grids
        # Every point is kept: DFT grids have valid negative weights, and the
        # zero-weight padding of the grid adds nothing to K.
        coords = cp.asarray(grids.coords, order='C')
        weights = cp.asarray(grids.weights)

        bas, centers, exponents, coefficients = _cart_basis(mol)
        nshells = len(bas)
        args = (bas.ctypes, centers.ctypes, exponents.ctypes, coefficients.ctypes, ctypes.c_int(nshells))
        sizes = np.zeros(13, dtype=np.int32)
        if libsgx.SGXpair_data(sizes.ctypes, None, None, None, None, *args) != 0:
            raise RuntimeError('SGXpair_data failed')
        npairs, nprims, nhermite, size_shell, size_pair, size_prim = (int(x) for x in sizes[:6])
        shells = np.empty(nshells * size_shell, dtype=np.uint8)
        pairs = np.empty(npairs * size_pair, dtype=np.uint8)
        prims = np.empty(nprims * size_prim, dtype=np.uint8)
        hermite_E = np.empty(nhermite)
        if libsgx.SGXpair_data(sizes.ctypes, shells.ctypes, pairs.ctypes, prims.ctypes, hermite_E.ctypes,
                               *args) != 0:
            raise RuntimeError('SGXpair_data failed')

        ncart = (bas[:,0] + 1) * (bas[:,0] + 2) // 2
        data = {
            'coords': coords, 'weights': weights, 'nshells': nshells,
            'shells': cp.asarray(shells), 'pairs': cp.asarray(pairs), 'prims': cp.asarray(prims),
            'hermite_E': cp.asarray(hermite_E), 'size_pair': size_pair,
            'class_offset': sizes[6:].tolist(),
            'ao_shell': cp.asarray(np.repeat(np.arange(nshells, dtype=np.int32), ncart)),
            'cart2sph': None if mol.cart else cp.asarray(mol.cart2sph_coeff()),
        }
        ngrid = len(weights)
        nao = mol.nao_cart()
        ao = cp.empty((ngrid, nao))
        exponents = cp.asarray(exponents)
        coefficients = cp.asarray(coefficients)
        err = libsgx.SGXeval_ao(
            _ptr(ao), _ptr(data['shells']), ctypes.c_int(nshells),
            _ptr(exponents), _ptr(coefficients), _ptr(coords),
            ctypes.c_int(ngrid), ctypes.c_int(nao), ctypes.c_void_p(cp.cuda.get_current_stream().ptr))
        if err != 0:
            raise RuntimeError('SGXeval_ao failed')
        data['ao'] = ao
        self._data = data
        log.info('SGX on GPU: %d grid points, %d Cartesian AOs, %d of %d shell pairs kept',
                 ngrid, nao, npairs, nshells * (nshells + 1) // 2)
        log.timer('SGX build', *t0)
        return self

    def reset(self, mol=None):
        if mol is not None:
            self.mol = mol
        self.grids = None
        self._data = None
        return self

    def get_k(self, dm, hermi=1):
        '''K of a density matrix or a stack of them, as a CuPy array.'''
        if hermi != 1:
            raise NotImplementedError('SGX on GPU requires symmetric density matrices (hermi=1)')
        if self._data is None:
            self.build()
        dms = cp.asarray(dm)
        if dms.dtype.kind == 'c':
            raise NotImplementedError('SGX on GPU requires real density matrices')
        dms = dms.astype(np.float64, copy=False)
        dm_shape = dms.shape
        nao = dm_shape[-1]
        dms = dms.reshape(-1, nao, nao)
        c = self._data['cart2sph']
        if c is not None:
            dms = c @ dms @ c.T
        vk = cp.empty_like(dms)
        for i, d in enumerate(dms):
            vk[i] = self._get_k_cart(d)
        if c is not None:
            vk = c.T @ vk @ c
        return vk.reshape(dm_shape)

    def _get_k_cart(self, dm):
        data = self._data
        ao = data['ao']
        coords = data['coords']
        nshells = data['nshells']
        ngrid, nao = ao.shape
        nblocks = (ngrid + GRID_POINTS_PER_BLOCK - 1) // GRID_POINTS_PER_BLOCK
        stream = ctypes.c_void_p(cp.cuda.get_current_stream().ptr)

        F = ao.dot(dm)
        Fmax = cp.empty((nblocks, nshells), dtype=np.uint64)  # bits of the doubles
        err = libsgx.SGXscale_rows_fmax(
            _ptr(F), _ptr(data['weights']), ctypes.c_int(ngrid), ctypes.c_int(nao),
            _ptr(data['ao_shell']), ctypes.c_int(nshells), _ptr(Fmax), stream)
        if err != 0:
            raise RuntimeError('SGXscale_rows_fmax failed')

        G = cp.zeros_like(F)
        class_offset = data['class_offset']
        npairs = np.diff(class_offset)
        tasks = cp.empty(int(npairs.max()) * nblocks, dtype=np.int32)
        ntasks = cp.zeros(len(PAIR_CLASSES), dtype=np.int32)
        pairs = data['pairs'].data.ptr
        for c, (la, lb) in enumerate(PAIR_CLASSES):
            if npairs[c] == 0:
                continue
            pairs_c = ctypes.c_void_p(pairs + class_offset[c] * data['size_pair'])
            err = libsgx.SGXselect_tasks(
                _ptr(tasks), ctypes.c_void_p(ntasks.data.ptr + c * ntasks.itemsize), pairs_c,
                ctypes.c_int(int(npairs[c])), _ptr(Fmax), ctypes.c_int(nshells), ctypes.c_int(ngrid), stream)
            if err != 0:
                raise RuntimeError('SGXselect_tasks failed')
            err = libsgx.SGXcontract_potential(
                _ptr(G), _ptr(F), _ptr(coords), ctypes.c_int(ngrid), ctypes.c_int(nao),
                _ptr(data['shells']), pairs_c, _ptr(data['prims']), _ptr(data['hermite_E']),
                _ptr(tasks), ctypes.c_int(int(ntasks[c])), ctypes.c_int(la), ctypes.c_int(lb), stream)
            if err != 0:
                raise RuntimeError('SGXcontract_potential failed')
        if self.verbose >= logger.DEBUG1:
            logger.debug1(self, 'SGX: %d of %d (shell pair, grid block) tasks kept',
                          int(ntasks.sum()), int(npairs.sum()) * nblocks)
        vk = ao.T.dot(G)
        vk += vk.T
        vk *= .5
        return vk

def sgx_fit(mf, with_sgx=None):
    '''The SCF object mf with its exchange matrix from SGX on the GPU, like
    pyscf.sgx.sgx_fit with pjs=False.

    J and the exchange-correlation potential stay with mf's class: the J
    engine, or density fitting after mf.density_fit(). The SGX object is
    therefore mf.with_sgx rather than mf.with_df as in pyscf.sgx.

    Examples:

    >>> mol = pyscf.M(atom='O 0 0 0; H 0 -.757 .587; H 0 .757 .587', basis='6-31g*')
    >>> mf = sgx_fit(gpu4pyscf.scf.RHF(mol))
    >>> mf.kernel()
    '''
    assert isinstance(mf, hf.SCF)
    if with_sgx is None:
        with_sgx = SGX(mf.mol)
        with_sgx.stdout = mf.stdout
        with_sgx.verbose = mf.verbose
    if isinstance(mf, _SGXHF):
        mf = mf.copy()
        mf.with_sgx = with_sgx
        return mf
    return lib.set_class(_SGXHF(mf, with_sgx), (_SGXHF, mf.__class__))

class _SGXHF:

    __name_mixin__ = 'SGX'

    _keys = {'with_sgx', 'rebuild_nsteps'}

    def __init__(self, mf, with_sgx):
        self.__dict__.update(mf.__dict__)
        self.with_sgx = with_sgx
        # SCF steps between builds of K from the full density matrix, as in
        # pyscf.sgx; the steps in between build K of the change in the
        # density matrix. 0 builds from the full matrix only in the first step.
        self.rebuild_nsteps = 5
        self._nsteps_direct = 0

    def undo_sgx(self):
        obj = lib.view(self, lib.drop_class(self.__class__, _SGXHF))
        del obj.with_sgx
        del obj.rebuild_nsteps
        return obj

    def build(self, mol=None, **kwargs):
        self._nsteps_direct = 0
        self.with_sgx.build()
        return super().build(mol, **kwargs)

    def reset(self, mol=None):
        self._nsteps_direct = 0
        self.with_sgx.reset(mol)
        return super().reset(mol)

    def get_jk(self, mol=None, dm=None, hermi=1, with_j=True, with_k=True,
               omega=None, lr_factor=None, sr_factor=None):
        if mol is None:
            mol = self.mol
        if dm is None:
            dm = self.make_rdm1()
        vj = vk = None
        if with_j:
            vj = super().get_jk(mol, dm, hermi, True, False, omega)[0]
        if with_k:
            vk = self.get_k(mol, dm, hermi, omega, lr_factor, sr_factor)
        return vj, vk

    def get_k(self, mol=None, dm=None, hermi=1, omega=None, lr_factor=None, sr_factor=None):
        if mol is None:
            mol = self.mol
        if dm is None:
            dm = self.make_rdm1()
        omega, lr_factor, sr_factor = jk._check_rsh_factors(mol, omega, lr_factor, sr_factor)
        if omega != 0:
            raise NotImplementedError('SGX on GPU computes full-range exchange only (omega = 0)')
        vk = self.with_sgx.get_k(dm, hermi)
        if lr_factor != 1:
            vk *= lr_factor
        if not isinstance(dm, cp.ndarray):
            vk = vk.get()
        return vk

    def get_veff(self, mol=None, dm=None, dm_last=None, vhf_last=None, hermi=1):
        if self._nsteps_direct == 0:
            dm_last = vhf_last = None
        veff = super().get_veff(mol, dm, dm_last, vhf_last, hermi)
        self._nsteps_direct += 1
        if 0 < self.rebuild_nsteps <= self._nsteps_direct:
            self._nsteps_direct = 0
        return veff

    def method_not_implemented(self, *args, **kwargs):
        raise NotImplementedError

    to_cpu = method_not_implemented
    nuc_grad_method = method_not_implemented
    Gradients = method_not_implemented
    Hessian = method_not_implemented
