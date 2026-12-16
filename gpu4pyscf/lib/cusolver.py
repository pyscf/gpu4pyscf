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


import numpy as np
import cupy
import ctypes
from cupy_backends.cuda.libs import cusolver
from cupy_backends.cuda.libs import cublas
from cupy.cuda import device

from gpu4pyscf import BACKEND
from gpu4pyscf.lib.utils import load_library

from ctypes.util import find_library
# On ROCm/HIP, hipSOLVER is loaded in place of cuSOLVER (see below).
if BACKEND == 'cuda':
    libcusolver = find_library('cusolver')
    if libcusolver is not None:
        libcusolver = ctypes.CDLL(libcusolver)
    else:
        libcusolver = load_library('libcusolver', path='nvidia/cusolver/lib')

# workspace size (lwork) provided by the cusolver*_bufferSize is an 32-bit
# integer. For arrays above this dimension, the workspace size would overflow.
MAX_EIGH_DIM = 23150

CUSOLVER_EIG_TYPE_1 = 1
CUSOLVER_EIG_TYPE_2 = 2
CUSOLVER_EIG_TYPE_3 = 3

CUSOLVER_EIG_MODE_NOVECTOR = 0
CUSOLVER_EIG_MODE_VECTOR = 1

# Generalized-eigenproblem backend. On ROCm/HIP, use hipSOLVER's
# cuSOLVER-compatible "Dn" API (hipsolverDn*); on NVIDIA, use cuSOLVER
# (cusolverDn*). The Dn symbols have identical signatures, but the enum values
# differ between the two libraries, so both the library handle/symbol prefix and
# the enum constants are selected per backend below. The CUDA path is unchanged.
if BACKEND == 'hip':
    libcusolver = ctypes.CDLL(find_library('hipsolver') or 'libhipsolver.so')
    _DN_PREFIX = 'hipsolverDn'
    CUSOLVER_EIG_TYPE_1 = 211         # HIPSOLVER_EIG_TYPE_1
    CUSOLVER_EIG_TYPE_2 = 212
    CUSOLVER_EIG_TYPE_3 = 213
    CUSOLVER_EIG_MODE_NOVECTOR = 201  # HIPSOLVER_EIG_MODE_NOVECTOR
    CUSOLVER_EIG_MODE_VECTOR = 202    # HIPSOLVER_EIG_MODE_VECTOR
    _FILL_MODE_LOWER = 122            # HIPSOLVER_FILL_MODE_LOWER
    _FILL_MODE_UPPER = 121            # HIPSOLVER_FILL_MODE_UPPER
else:
    _DN_PREFIX = 'cusolverDn'
    _FILL_MODE_LOWER = cublas.CUBLAS_FILL_MODE_LOWER
    _FILL_MODE_UPPER = cublas.CUBLAS_FILL_MODE_UPPER

def _dn(name):
    '''Look up a cuSOLVER/hipSOLVER Dn symbol by suffix, e.g. _dn("Dsygvd").'''
    return getattr(libcusolver, _DN_PREFIX + name)

_dn('Dsygvd_bufferSize').restype = int
_dn('Dsygvd').restype = int

_buffersize = {}

# https://docs.nvidia.com/cuda/cusolver/index.html#cusolverdn-t-sygvd
_dn('Dsygvd_bufferSize').argtypes = [
    ctypes.c_void_p, # handle
    ctypes.c_int,    # itype
    ctypes.c_int,    # jobz
    ctypes.c_int,    # uplo
    ctypes.c_int,    # n
    ctypes.c_void_p, # *A
    ctypes.c_int,    # lda
    ctypes.c_void_p, # *B
    ctypes.c_int,    # ldb
    ctypes.c_void_p, # *w
    ctypes.c_void_p  # *lwork
]

_dn('Dsygvd').argtypes = [
    ctypes.c_void_p,  # handle
    ctypes.c_int,     # itype
    ctypes.c_int,     # jobz
    ctypes.c_int,     # uplo
    ctypes.c_int,     # n
    ctypes.c_void_p,  # *A
    ctypes.c_int,     # lda
    ctypes.c_void_p,  # *B
    ctypes.c_int,     # ldb
    ctypes.c_void_p,  # *w
    ctypes.c_void_p,  # *work
    ctypes.c_int,     # lwork
    ctypes.c_void_p   # *devInfo
]

# https://docs.nvidia.com/cuda/cusolver/index.html#cusolverdn-t-sygvd
_dn('Zhegvd_bufferSize').argtypes = [
    ctypes.c_void_p, # handle
    ctypes.c_int,    # itype
    ctypes.c_int,    # jobz
    ctypes.c_int,    # uplo
    ctypes.c_int,    # n
    ctypes.c_void_p, # *A
    ctypes.c_int,    # lda
    ctypes.c_void_p, # *B
    ctypes.c_int,    # ldb
    ctypes.c_void_p, # *w
    ctypes.c_void_p  # *lwork
]

_dn('Zhegvd').argtypes = [
    ctypes.c_void_p,  # handle
    ctypes.c_int,     # itype
    ctypes.c_int,     # jobz
    ctypes.c_int,     # uplo
    ctypes.c_int,     # n
    ctypes.c_void_p,  # *A
    ctypes.c_int,     # lda
    ctypes.c_void_p,  # *B
    ctypes.c_int,     # ldb
    ctypes.c_void_p,  # *w
    ctypes.c_void_p,  # *work
    ctypes.c_int,     # lwork
    ctypes.c_void_p   # *devInfo
]

# Standard (non-generalized) symmetric/hermitian eigensolver: syevd/heevd
# (divide-and-conquer). Signatures identical on cuSOLVER and hipSOLVER Dn.
for _name in ('Dsyevd', 'Zheevd'):
    _dn(_name + '_bufferSize').restype = int
    _dn(_name).restype = int
    _dn(_name + '_bufferSize').argtypes = [
        ctypes.c_void_p,  # handle
        ctypes.c_int,     # jobz
        ctypes.c_int,     # uplo
        ctypes.c_int,     # n
        ctypes.c_void_p,  # *A
        ctypes.c_int,     # lda
        ctypes.c_void_p,  # *w
        ctypes.c_void_p   # *lwork
    ]
    _dn(_name).argtypes = [
        ctypes.c_void_p,  # handle
        ctypes.c_int,     # jobz
        ctypes.c_int,     # uplo
        ctypes.c_int,     # n
        ctypes.c_void_p,  # *A
        ctypes.c_int,     # lda
        ctypes.c_void_p,  # *w
        ctypes.c_void_p,  # *work
        ctypes.c_int,     # lwork
        ctypes.c_void_p   # *devInfo
    ]


# hipSOLVER's Dn eigensolvers (syevd/heevd) leave the *shared* cusolver handle
# in a state that makes cupy's own subsequent cusolver calls (e.g.
# cupy.linalg.solve -> getrs) fail with rocblas_status_memory_error. syevd below,
# and eigh (sygvd/hegvd) on HIP, therefore use their own dedicated handle and
# never touch cupy's shared handle. (eigh keeps cupy's handle on CUDA, where
# eigh_std routes to cupy.linalg.eigh and syevd is unused.)
_dn('Create').restype = int
_dn('Create').argtypes = [ctypes.c_void_p]
_dn('SetStream').restype = int
_dn('SetStream').argtypes = [ctypes.c_void_p, ctypes.c_void_p]
if BACKEND == 'hip':
    # HIP still uses one global handle bound to the device active at import.
    # Unlike CUDA's per-device, per-thread handles, this does not support
    # multi-device execution or concurrent calls from multiple threads.
    # Operations on its previous stream must finish before switching streams.
    _dn_handle = ctypes.c_void_p()
    if _dn('Create')(ctypes.byref(_dn_handle)) != 0:
        raise RuntimeError('failed to create dedicated cusolver handle')
    _dn_stream = None


def _get_handle():
    global _dn_stream
    stream = cupy.cuda.get_current_stream()
    if BACKEND != 'hip':
        handle = device.get_cusolver_handle()
        cusolver.setStream(handle, stream.ptr)
        return handle

    handle = _dn_handle
    if _dn('SetStream')(handle, ctypes.c_void_p(stream.ptr)) != 0:
        raise RuntimeError('failed to set dedicated cusolver stream')
    if _dn_stream is None:
        _dn_stream = stream
    return handle


def eigh(h, s, overwrite=False):
    '''Solve the generalized Hermitian eigenproblem with positive-definite s.
    '''
    assert h.dtype == s.dtype
    assert h.dtype in (np.float64, np.complex128)
    assert h.flags.c_contiguous and s.flags.c_contiguous
    n = h.shape[0]
    if h.dtype == np.complex128 and h.flags.c_contiguous:
        # zhegvd requires the matrices in F-order. For hermitian matrices,
        # .T.copy() is equivalent to .conj()
        A = h.conj()
        B = s.conj()
    elif overwrite:
        A = h
        B = s
    else:
        A = h.copy()
        B = s.copy()
    _handle = _get_handle()
    w = cupy.zeros(n)

    # TODO: reuse workspace
    if (h.dtype, n) in _buffersize:
        lwork = _buffersize[h.dtype, n]
    else:
        lwork = ctypes.c_int(0)
        if h.dtype == np.float64:
            fn = _dn('Dsygvd_bufferSize')
        else:
            fn = _dn('Zhegvd_bufferSize')
        status = fn(
            _handle,
            CUSOLVER_EIG_TYPE_1,
            CUSOLVER_EIG_MODE_VECTOR,
            _FILL_MODE_LOWER,
            n,
            A.data.ptr,
            n,
            B.data.ptr,
            n,
            w.data.ptr,
            ctypes.byref(lwork)
        )
        lwork = lwork.value
        _buffersize[h.dtype, n] = lwork

        if status != 0:
            raise LinAlgError("failed in buffer size")

    if h.dtype == np.float64:
        fn = _dn('Dsygvd')
    else:
        fn = _dn('Zhegvd')
    work = cupy.empty(lwork, dtype=h.dtype)
    devInfo = cupy.empty(1, dtype=np.int32)
    status = fn(
        _handle,
        CUSOLVER_EIG_TYPE_1,
        CUSOLVER_EIG_MODE_VECTOR,
        _FILL_MODE_LOWER,
        n,
        A.data.ptr,
        n,
        B.data.ptr,
        n,
        w.data.ptr,
        work.data.ptr,
        lwork,
        devInfo.data.ptr,
    )

    if status != 0:
        raise LinAlgError("failed in eigh kernel")
    # API success only confirms execution; devInfo reports numerical failure.
    info = int(devInfo.get()[0])
    if info < 0:
        raise LinAlgError(f'eigh failed: cuSOLVER argument {-info} is invalid (devInfo={info})')
    if info > n:
        raise LinAlgError('eigh failed: overlap matrix is not positive definite '
                          f'(leading minor {info-n}, devInfo={info})')
    if info != 0:
        raise LinAlgError(f'eigh failed to converge (devInfo={info})')
    return w, A.T

def syevd(a, overwrite=False):
    '''Standard symmetric/hermitian eigenproblem via cuSOLVER/hipSOLVER syevd/heevd
    (divide-and-conquer). Eigenvectors are returned; UPLO is 'L'. Mirrors the
    layout/return of cupy.linalg.eigh (ascending eigenvalues, columns are vectors).
    '''
    assert a.ndim == 2 and a.shape[0] == a.shape[1]
    assert a.dtype in (np.float64, np.complex128)
    n = a.shape[0]
    if a.dtype == np.complex128:
        # heevd expects F-order. For a hermitian matrix, the C-ordered conjugate
        # is the F-ordered representation (same as the sygvd path). Writing it
        # into a new C-contiguous array also handles views such as a[:3,:3].
        A = cupy.empty((n, n), dtype=a.dtype)
        cupy.conj(a, out=A)
    elif overwrite and a.flags.c_contiguous:
        A = a
    else:
        A = a.copy()
    _handle = _get_handle()
    w = cupy.zeros(n)

    if a.dtype == np.float64:
        buffn, fn = _dn('Dsyevd_bufferSize'), _dn('Dsyevd')
    else:
        buffn, fn = _dn('Zheevd_bufferSize'), _dn('Zheevd')

    key = ('syevd', a.dtype, n)
    if key in _buffersize:
        lwork = _buffersize[key]
    else:
        lwork = ctypes.c_int(0)
        status = buffn(_handle, CUSOLVER_EIG_MODE_VECTOR, _FILL_MODE_LOWER,
                       n, A.data.ptr, n, w.data.ptr, ctypes.byref(lwork))
        if status != 0:
            raise LinAlgError("failed in syevd buffer size")
        lwork = lwork.value
        _buffersize[key] = lwork

    work = cupy.empty(lwork, dtype=a.dtype)
    devInfo = cupy.empty(1, dtype=np.int32)
    status = fn(_handle, CUSOLVER_EIG_MODE_VECTOR, _FILL_MODE_LOWER,
                n, A.data.ptr, n, w.data.ptr, work.data.ptr, lwork, devInfo.data.ptr)
    if status != 0:
        raise LinAlgError("failed in syevd kernel")
    return w, A.T

def eigh_std(a):
    '''Drop-in for cupy.linalg.eigh (standard symmetric/hermitian eigendecomposition).

    On ROCm/HIP, cupy.linalg.eigh falls back to the Jacobi solver (syevj) because
    its divide-and-conquer binding is unimplemented there; syevj is ~15-80x slower
    for large matrices and can even OOM. Route HIP through hipSOLVER's syevd/heevd
    (divide-and-conquer) instead. On NVIDIA/CUDA, cupy.linalg.eigh already uses the
    fast syevd, so it is left byte-for-byte unchanged. Batched (ndim > 2) and
    single-precision inputs, which syevd does not take, also stay on
    cupy.linalg.eigh.
    '''
    if (BACKEND == 'hip' and a.ndim == 2 and
            a.dtype in (np.float64, np.complex128)):
        return syevd(a)
    return cupy.linalg.eigh(a)

def cholesky(A):
    n = len(A)
    if A.flags.f_contiguous:
        A = A.T
    x = A.copy(order='C')
    handle = device.get_cusolver_handle()
    cusolver.setStream(handle, cupy.cuda.get_current_stream().ptr)
    if A.dtype == np.float64:
        potrf = cusolver.dpotrf
        potrf_bufferSize = cusolver.dpotrf_bufferSize
    else:
        potrf = cusolver.zpotrf
        potrf_bufferSize = cusolver.zpotrf_bufferSize
    buffersize = potrf_bufferSize(handle, cublas.CUBLAS_FILL_MODE_UPPER, n, x.data.ptr, n)
    workspace = cupy.empty(buffersize, dtype=A.dtype)
    dev_info = cupy.empty(1, dtype=np.int32)
    potrf(handle, cublas.CUBLAS_FILL_MODE_UPPER, n, x.data.ptr, n,
        workspace.data.ptr, buffersize, dev_info.data.ptr)

    if dev_info[0] != 0:
        raise LinAlgError('failed to perform Cholesky Decomposition')
    cupy.linalg._util._tril(x,k=0)
    return x

class LinAlgError(RuntimeError):
    pass
