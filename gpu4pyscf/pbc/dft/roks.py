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

"""Restricted open-shell Kohn-Sham DFT at the Gamma point."""

from pyscf.pbc.dft import roks as roks_cpu
from gpu4pyscf.lib import utils
from gpu4pyscf.lib.cupy_helper import to_cupy
from gpu4pyscf.scf.rohf import _to_uhf_dm
from gpu4pyscf.pbc.scf.rohf import ROHF
from gpu4pyscf.pbc.dft import rks, uks


class ROKS(rks.KohnShamDFT, ROHF):
    def __init__(self, cell, kpt=None, xc='LDA,VWN', exxdiv='ewald'):
        ROHF.__init__(self, cell, kpt, exxdiv)
        rks.KohnShamDFT.__init__(self, xc)

    def dump_flags(self, verbose=None):
        ROHF.dump_flags(self, verbose)
        rks.KohnShamDFT.dump_flags(self, verbose)
        return self

    density_fit = rks.RKS.density_fit
    multigrid_numint = rks.RKS.multigrid_numint
    energy_elec = uks.UKS.energy_elec
    get_rho = ROHF.get_rho
    to_hf = NotImplemented

    def get_veff(self, cell=None, dm=None, dm_last=None, vhf_last=None,
                 hermi=1, kpt=None, kpts_band=None):
        if dm is None:
            dm = self.make_rdm1()
        dm = _to_uhf_dm(to_cupy(dm))
        return uks.get_veff(self, cell, dm, dm_last, vhf_last, hermi, kpt, kpts_band)

    def to_cpu(self):
        mf = roks_cpu.ROKS(self.cell)
        utils.to_cpu(self, out=mf)
        return mf
