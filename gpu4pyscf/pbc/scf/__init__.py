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

'''Hartree-Fock for periodic systems
'''

from .import hf
from . import uhf
from .rohf import ROHF
from . import khf
from . import kuhf
from . import ghf
from . import kghf

rhf = hf
krhf = khf

KRHF = krhf.KRHF
KUHF = kuhf.KUHF
KGHF = kghf.KGHF

def GHF(cell, *args, **kwargs):
    '''Generalized HF at one k-point, or KGHF when kpts is supplied.'''
    if 'kpts' in kwargs:
        return KGHF(cell, *args, **kwargs)
    return ghf.GHF(cell, *args, **kwargs)

def RHF(cell, *args, **kwargs):
    if 'kpts' in kwargs:
        return KRHF(cell, *args, **kwargs)
    if cell.spin == 0:
        return rhf.RHF(cell, *args, **kwargs)
    else:
        return ROHF(cell, *args, **kwargs)

def UHF(cell, *args, **kwargs):
    if 'kpts' in kwargs:
        return KUHF(cell, *args, **kwargs)
    return uhf.UHF(cell, *args, **kwargs)

def HF(cell, *args, **kwargs):
    if cell.spin == 0:
        return RHF(cell, *args, **kwargs)
    else:
        return UHF(cell, *args, **kwargs)

def KHF(cell, *args, **kwargs):
    '''K-point HF, restricted for spin zero and unrestricted otherwise.'''
    if cell.spin == 0:
        return KRHF(cell, *args, **kwargs)
    else:
        return KUHF(cell, *args, **kwargs)
