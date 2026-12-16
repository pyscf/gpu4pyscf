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


def _get_rys_table(nroots=0, sr_factor=1., lr_factor=0.):
    """Return the GPU's Rys descriptor, optionally adding SR orders 1..nroots.

    The regular table covers orders 1..10. Its device pointer is passed
    directly to the integral environments, including the legacy GINT cache.
    """
    if sr_factor != 1. or lr_factor != 0.:
        raise NotImplementedError('Only pure SR tables are supported')
    if not 0 <= nroots <= 8:
        raise ValueError('SR Rys tables support 1 to 8 roots')
    device = cp.cuda.runtime.getDevice()
    with _rys_lock:
        desc, ready, sr, lr = _rys_tables.get(device, (None, 0, None, None))
        if desc is None:
            desc = ctypes.c_void_p()
            desc.regular = ctypes.c_void_p()
            err = librys.init_rys_table(
                ctypes.byref(desc), ctypes.byref(desc.regular),
                ctypes.c_void_p(cp.cuda.get_current_stream().ptr))
            if err:
                raise RuntimeError('Failed to initialize regular Rys table')
            _rys_tables[device] = desc, 0, sr_factor, lr_factor
        elif (sr, lr) != (sr_factor, lr_factor):
            ready = 0
        if nroots > ready:
            err = librys.init_sr_rys_table(
                desc, ctypes.c_int(ready + 1), ctypes.c_int(nroots),
                ctypes.c_double(sr_factor), ctypes.c_double(lr_factor),
                ctypes.c_void_p(cp.cuda.get_current_stream().ptr))
            if err:
                raise RuntimeError('Failed to initialize Rys table')
            _rys_tables[device] = desc, nroots, sr_factor, lr_factor
        return desc
