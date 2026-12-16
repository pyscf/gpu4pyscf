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


class RysDesc(ctypes.Structure):
    """Device pointers owned by librys and shared by all operators."""
    _fields_ = [('regular', ctypes.c_void_p),
                ('sr', ctypes.c_void_p)]


def _rys_two_rules(omega, lr_factor, sr_factor):
    """Keep in sync with rys_two_rules in rsh_rys_roots.cuh."""
    return (omega < 0 and lr_factor != 0 and
            (sr_factor == 0 or not .2 <= lr_factor / sr_factor <= 7.))


def _get_rys_table(nroots=0, lr_factor=0., sr_factor=1.):
    """Request regular, SR or mixed quadrature on the current GPU.

    nroots=0 requests only regular quadrature. The second pointer holds
    the operator-specific 2D table. Its shape depends only on LR/SR.
    """
    if not 0 <= nroots <= 10:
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
            _rys_tables[device] = tables, RysDesc(regular, None), 0
        tables, desc, ready = _rys_tables[device]
        if nroots and lr_factor:
            if lr_factor == sr_factor or _rys_two_rules(-1., lr_factor, sr_factor):
                return desc
            ratio = lr_factor / sr_factor
            old_ratio, old, initialized = _mixed_tables.get(device, (None, None, 0))
            if ratio != old_ratio:
                initialized = 0
            if nroots <= initialized:
                return old
            ptr = ctypes.c_void_p()
            previous = ctypes.c_void_p(old.sr) if initialized else None
            err = librys.init_mixed_rys_table(
                ctypes.byref(ptr), previous, ctypes.c_int(initialized + 1),
                ctypes.c_int(nroots), ctypes.c_double(ratio), stream)
            if err:
                raise RuntimeError('Failed to initialize mixed-range Rys table')
            mixed = RysDesc(desc.regular, ptr)
            # Deferred evaluators retain the previous descriptor until their last launch.
            weakref.finalize(mixed, librys.free_mixed_rys_table, ptr).atexit = False
            _mixed_tables[device] = ratio, mixed, nroots
            return mixed
        if nroots > ready:
            sr = ctypes.c_void_p()
            err = librys.init_sr_rys_table(
                tables, ctypes.byref(sr), ctypes.c_int(ready + 1), ctypes.c_int(nroots), stream)
            if err:
                raise RuntimeError('Failed to initialize short-range Rys table')
            desc.sr = sr
            _rys_tables[device] = tables, desc, nroots
        return desc


def _rsh_rys_envs(envs, nroots, omega, lr_factor, sr_factor):
    if omega >= 0 or _rys_two_rules(omega, lr_factor, sr_factor):
        return envs
    desc = _get_rys_table(nroots, lr_factor, sr_factor)
    if lr_factor:
        # ctypes copies pointer values into the environment. Keep the descriptor
        # alive and isolate it from other operators using the same optimizer.
        local = type(envs).from_buffer_copy(envs)
        local._rys_refs = envs, desc
        envs = local
    envs.rys = desc
    return envs
