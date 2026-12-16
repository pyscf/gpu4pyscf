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
from threading import Lock
import cupy as cp
from gpu4pyscf.lib.cupy_helper import load_library

librys = load_library('librys')

_rys_tables = {}
_rys_lock = Lock()


class RysDesc(ctypes.Structure):
    """Device pointers owned by librys and shared by all operators."""
    _fields_ = [('regular', ctypes.c_void_p),
                ('sr', ctypes.c_void_p)]


def _get_rys_table(nroots=0):
    """Return the current GPU's tables, extending SR through nroots if requested."""
    if not 0 <= nroots <= 10:
        raise ValueError('SR Rys tables support 1 to 10 roots')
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
        if nroots > ready:
            sr = ctypes.c_void_p()
            err = librys.init_sr_rys_table(
                tables, ctypes.byref(sr), ctypes.c_int(ready + 1), ctypes.c_int(nroots), stream)
            if err:
                raise RuntimeError('Failed to initialize short-range Rys table')
            desc.sr = sr
            _rys_tables[device] = tables, desc, nroots
        return desc
