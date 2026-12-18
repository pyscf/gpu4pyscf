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

from . import hf
from .hf_lowmem import RHF as LRHF
from .uhf import UHF
from .ghf import GHF
from .rohf import ROHF
from .odiis import ODIIS, ODIIS_SCF, odiis
from .ssscf_fast import SSSCF_FAST, ssscf_fast
from .ssscf import SSSCF, ssscf
from . import dispersion

def HF(mol, *args):
    if mol.spin == 0:
        return hf.RHF(mol, *args)
    elif mol.nelectron == 1:
        from .rohf import HF1e
        return HF1e(mol, *args)
    else:
        return UHF(mol, *args)

def RHF(mol, *args):
    if mol.spin == 0:
        return hf.RHF(mol, *args)
    elif mol.nelectron == 1:
        from .rohf import HF1e
        return HF1e(mol, *args)
    else:
        return ROHF(mol, *args)
