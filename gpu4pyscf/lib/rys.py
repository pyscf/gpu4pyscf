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

import ctypes
import weakref
from threading import Lock
import cupy as cp
from gpu4pyscf.lib.cupy_helper import load_library

librys = load_library('librys')
librys.free_mixed_rys_table.restype = None

_rys_tables = {}
_mixed_tables = {}
_rys_lock = Lock()

# Match RysType and RysDesc in rys/rys_desc.h.
_FR = 0
_LR = 1
_SR = 2
_MIXED = 3


class RysDesc(ctypes.Structure):
    """Per-launch Coulomb operator and pointer to its table in librys."""
    _fields_ = [('table', ctypes.c_void_p),
                ('omega', ctypes.c_double),
                ('factor', ctypes.c_double),
                ('type', ctypes.c_int)]


def _check_rsh_factors(mol, omega, lr_factor, sr_factor):
    '''
    The exchange operator of the range-separation hybrid functional is

        lr_factor * erf(|omega|r12)/r12 + sr_factor * erfc(|omega|r12)/r12.

    Negative omega indicates an SR contribution to the Python callers.
    The CUDA kernels receive the operator type through RysDesc.
    '''
    if omega is None:
        omega = mol.omega
    if lr_factor is None and sr_factor is None:
        lr_factor = float(omega >= 0)
        sr_factor = float(omega <= 0)
    elif lr_factor is None:
        lr_factor = sr_factor if omega == 0 else 0.
    elif sr_factor is None:
        assert omega >= 0
        sr_factor = lr_factor if omega == 0 else 0.
    elif omega == 0:
        assert lr_factor == sr_factor
    if lr_factor == sr_factor:
        omega = 0.
    elif sr_factor != 0:
        omega = -abs(omega)
    return omega, lr_factor, sr_factor


def _mixed_rys_supported(lr_factor, sr_factor):
    return .2 <= lr_factor / sr_factor <= 7.


def _get_rys_table(nroots=0, omega=0., lr_factor=None, sr_factor=None):
    """Build a launch descriptor, extending the selected 2D table as needed."""
    omega, lr_factor, sr_factor = _check_rsh_factors(None, omega, lr_factor, sr_factor)
    if omega == 0:
        kind, factor = _FR, lr_factor
    elif sr_factor == 0:
        kind, factor = _LR, lr_factor
    elif lr_factor == 0:
        kind, factor = _SR, sr_factor
    elif not _mixed_rys_supported(lr_factor, sr_factor):
        raise ValueError('Mixed Rys quadrature requires 0.2 <= LR/SR <= 7')
    else:
        kind, factor = _MIXED, max((lr_factor, sr_factor), key=abs)

    if kind in (_SR, _MIXED) and not 1 <= nroots <= 10:
        raise ValueError('Rys tables support 1 to 10 roots')
    device = cp.cuda.runtime.getDevice()
    with _rys_lock:
        stream = ctypes.c_void_p(cp.cuda.get_current_stream().ptr)
        if device not in _rys_tables:
            tables = ctypes.c_void_p()
            regular = ctypes.c_void_p()
            err = librys.init_rys_table(ctypes.byref(tables), ctypes.byref(regular), stream)
            if err:
                raise RuntimeError('Failed to initialize regular Rys table')
            _rys_tables[device] = tables, regular, None, 0
        tables, regular, sr, ready = _rys_tables[device]
        table = regular
        if kind == _SR:
            if nroots > ready:
                sr = ctypes.c_void_p()
                err = librys.init_sr_rys_table(
                    tables, ctypes.byref(sr), ctypes.c_int(ready + 1), ctypes.c_int(nroots), stream)
                if err:
                    raise RuntimeError('Failed to initialize short-range Rys table')
                _rys_tables[device] = tables, regular, sr, nroots
            table = sr
        elif kind == _MIXED:
            ratio = lr_factor / sr_factor
            old_ratio, ptr, initialized = _mixed_tables.get(device, (None, None, 0))
            if ratio != old_ratio:
                ptr, initialized = None, 0
            if nroots > initialized:
                new = ctypes.c_void_p()
                err = librys.init_mixed_rys_table(
                    ctypes.byref(new), ptr, ctypes.c_int(initialized + 1),
                    ctypes.c_int(nroots), ctypes.c_double(ratio), stream)
                if err:
                    raise RuntimeError('Failed to initialize mixed-range Rys table')
                release = weakref.finalize(new, librys.free_mixed_rys_table, ctypes.c_void_p(new.value))
                release.atexit = False
                _mixed_tables[device] = ratio, new, nroots
                ptr = new
            table = ptr
        desc = RysDesc(table, abs(omega), factor, kind)
        if kind == _MIXED:
            desc._table_ref = table
        return desc


def _rsh_rys_envs(envs, nroots, omega, lr_factor=None, sr_factor=None):
    # ctypes copies the pointers by value. Keep the original arrays and table
    # alive for deferred launches without changing the optimizer's environment.
    desc = _get_rys_table(nroots, omega, lr_factor, sr_factor)
    local = type(envs).from_buffer_copy(envs)
    local._rys_refs = envs, desc
    local.rys = desc
    return local
