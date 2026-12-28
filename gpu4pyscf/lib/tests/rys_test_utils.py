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

from pathlib import Path

import cupy as cp
import numpy as np

_lib = Path(__file__).resolve().parents[1]
_module = cp.RawModule(code=(_lib / 'tests/rys_test.cu').read_text(), backend='nvcc',
                       options=('-std=c++17', f'-I{_lib}', f'-I{_lib}/compat'))


def eval_rys(desc, n, x):
    rw = cp.empty((x.size, n, 2))
    kernel = _module.get_function('eval_rys_test')
    kernel(((n*x.size + 127)//128,), (128,),
           (np.array(bytes(desc), dtype=np.void), np.int32(n), np.int32(x.size), cp.asarray(x), rw))
    return rw.get().transpose(2, 0, 1)


def eval_sr_rys(desc, n, t, low):
    roots = cp.zeros((t.size, n))
    weights = cp.zeros_like(roots)
    used = cp.empty(t.size, dtype=cp.int32)
    kernel = _module.get_function('eval_sr_rys_test')
    kernel(((t.size + 127)//128,), (128,),
           (np.array(bytes(desc), dtype=np.void), np.int32(n), np.int32(t.size),
            cp.asarray(t), cp.asarray(low), roots, weights, used))
    return roots.get(), weights.get(), used.get()
