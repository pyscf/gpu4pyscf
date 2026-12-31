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

"""Restricted open-shell Hartree-Fock at the Gamma point."""

from pyscf import lib
from pyscf.pbc.scf import rohf as rohf_cpu
from gpu4pyscf.lib import utils
from gpu4pyscf.lib.cupy_helper import to_cupy
from gpu4pyscf.scf import rohf as mol_rohf
from gpu4pyscf.pbc.scf import hf, uhf


class ROHF(hf.SCF, mol_rohf.ROHF):
    _keys = rohf_cpu.ROHF._keys
    nelec = rohf_cpu.ROHF.nelec

    def __init__(self, cell, kpt=None, exxdiv='ewald'):
        super().__init__(cell, kpt, exxdiv)
        self.nelec = None

    dump_flags = uhf.UHF.dump_flags
    get_init_guess = uhf.UHF.get_init_guess
    spin_square = mol_rohf.ROHF.spin_square
    density_fit = hf.RHF.density_fit
    get_bands = to_ks = newton = NotImplemented

    def get_veff(self, cell=None, dm=None, dm_last=None, vhf_last=None,
                 hermi=1, kpt=None, kpts_band=None):
        if dm is None:
            dm = self.make_rdm1()
        dm = mol_rohf._to_uhf_dm(to_cupy(dm))
        return uhf.UHF.get_veff(self, cell, dm, dm_last, vhf_last, hermi, kpt, kpts_band)

    def to_cpu(self):
        mf = rohf_cpu.ROHF(self.cell)
        with lib.temporary_env(self, _numint=None):
            utils.to_cpu(self, out=mf)
        return mf
