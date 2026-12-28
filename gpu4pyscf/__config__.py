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

import cupy
from gpu4pyscf import BACKEND

num_devices = cupy.cuda.runtime.getDeviceCount()

props = cupy.cuda.runtime.getDeviceProperties(0)
GB = 1024*1024*1024
min_ao_blksize = 256        # maxisum batch size of AOs
min_grid_blksize = 64*64    # maximum batch size of grids for DFT
ao_aligned = 32             # global AO alignment for slicing
grid_aligned = 256          # 256 alignment for grids globally

# Use smaller blksize for old gaming GPUs
if props['totalGlobalMem'] < 16 * GB:
    min_ao_blksize = 64
    min_grid_blksize = 64*64

# Use 90% of the global memory for CuPy memory pool
mem_fraction = 0.9
cupy.get_default_memory_pool().set_limit(fraction=mem_fraction)

# `sharedMemPerBlockOptin` is a CUDA opt-in attribute for requesting more than
# the default dynamic shared memory; it is not reported by HIP/ROCm. Fall back to
# the regular shared-memory (LDS) size when it is absent.
shared_mem_optin = props.get('sharedMemPerBlockOptin', 0)
if shared_mem_optin > 65536:
    shm_size = shared_mem_optin
    # Resever space for system use
    shm_size -= 2048
else:
    shm_size = props['sharedMemPerBlock']
    if BACKEND == 'hip':
        # The kernels' static __shared__ variables count against the same
        # 64 KB as the dynamic buffer sized from shm_size.
        shm_size -= 1024

# Check P2P data transfer is available
_p2p_access = True
if num_devices > 1:
    for src in range(num_devices):
        for dst in range(num_devices):
            if src != dst:
                can_access_peer = cupy.cuda.runtime.deviceCanAccessPeer(src, dst)
                _p2p_access &= can_access_peer

# Set to True to let supported kernels combine single and double precision for
# speed. False keeps the full FP64 computation.
mixed_precision = False

# Overwrite the above settings using the global pyscf configs
from pyscf.__config__ import * # noqa

del shared_mem_optin
