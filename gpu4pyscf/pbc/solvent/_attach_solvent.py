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

"""
Method-independent periodic solvent SCF attachment (RKS/KRKS only).
"""

import copy
from pyscf import lib
from gpu4pyscf.lib.cupy_helper import tag_array


def _check_scf(mf):
    from gpu4pyscf.pbc.dft import rks, krks
    from pyscf.pbc.lib.kpts import KPoints
    from gpu4pyscf.pbc.scf.slabgate import SlabGateCharge
    from gpu4pyscf.pbc.scf.slabdipole import SlabDipoleCorrection
    if not isinstance(mf, (rks.RKS, krks.KRKS)):
        raise NotImplementedError('Periodic PCM currently supports RKS/KRKS only.')
    if isinstance(mf, (SlabGateCharge, SlabDipoleCorrection)):
        raise NotImplementedError('PCM with gate/dipole corrections is not validated.')
    if isinstance(getattr(mf, 'kpts', None), KPoints):
        raise NotImplementedError('Periodic PCM requires explicit equal-weight k-points.')
    if hasattr(mf, '_scf'):
        raise NotImplementedError('Attach PCM to a first-order SCF object, not SOSCF.')
    if getattr(mf, 'mu0', None) is not None:
        raise NotImplementedError('Periodic PCM requires fixed electron number.')
    if getattr(mf, 'with_x2c', None) is not None:
        raise NotImplementedError('Periodic PCM with X2C is not supported.')


def _for_scf(mf, solvent):
    _check_scf(mf)
    if solvent.cell is not mf.cell:
        raise ValueError('Solvent and SCF must refer to the same cell.')
    out = mf.copy()
    out.scf_summary = dict(mf.scf_summary)
    out.scf_summary.pop('e_solvent', None)
    out.converged = False
    out.with_solvent = copy.copy(solvent).reset(mf.cell)
    if not isinstance(out, SCFWithSolvent):
        out = lib.set_class(out, (SCFWithSolvent, out.__class__))
    return out


class SCFWithSolvent:
    _keys = {'with_solvent'}

    def copy(self):
        out = super().copy()
        out.with_solvent = copy.copy(self.with_solvent).reset()
        out.scf_summary = dict(self.scf_summary)
        return out

    def smearing(self, *args, **kwargs):
        out = super().smearing(*args, **kwargs)
        if out is not self:
            out.with_solvent = copy.copy(self.with_solvent).reset()
            out.scf_summary = dict(self.scf_summary)
        _check_scf(out)
        return out

    def undo_solvent(self):
        out = lib.view(self, lib.drop_class(self.__class__, SCFWithSolvent))
        del out.with_solvent
        out.scf_summary = dict(self.scf_summary)
        out.scf_summary.pop('e_solvent', None)
        out.converged = False
        return out

    def reset(self, cell=None):
        # density_fit() copies the SCF shallowly before calling reset().
        # Detach the solvent state so resetting a copy cannot affect its parent.
        self.with_solvent = copy.copy(self.with_solvent).reset(cell)
        return super().reset(cell)

    def get_veff(self, cell=None, dm=None, dm_last=None, vhf_last=None,
                 hermi=1, kpts=None, kpts_band=None, *, kpt=None):
        _check_scf(self)
        if hermi != 1 or kpts_band is not None:
            raise NotImplementedError('PCM supports Hermitian ground-state DMs only.')
        if cell is None:
            cell = self.cell
        if cell is not self.cell or self.with_solvent.cell is not cell:
            raise ValueError('Use mf.reset(cell) before changing the cell.')
        if dm is None:
            dm = self.make_rdm1()
        is_kpts = self.istype('KSCF')
        if kpts is None:
            kpts = self.kpts if is_kpts else (self.kpt if kpt is None else kpt)
        # Never feed the previous solvent potential into incremental vacuum J/K.
        last = getattr(vhf_last, '_solvent_vacuum', vhf_last)
        vacuum = super().get_veff(cell, dm, dm_last, last, hermi, kpts, kpts_band)
        e, v = self.with_solvent.kernel(dm, kpts)
        # Add before DIIS/level shifting through the ordinary get_fock path.
        veff = tag_array(vacuum + v, **getattr(vacuum, '__dict__', {}))
        return tag_array(veff, e_solvent=e, v_solvent=v, _solvent_vacuum=vacuum)

    def energy_elec(self, dm=None, h1e=None, vhf=None):
        if dm is None:
            dm = self.make_rdm1()
        if getattr(vhf, '_solvent_vacuum', None) is None:
            vhf = self.get_veff(self.cell, dm)
        e, e2 = super().energy_elec(dm, h1e, vhf._solvent_vacuum)
        self.scf_summary['e_solvent'] = vhf.e_solvent
        # Not 1/2 Tr(D V_solv): e_solvent also contains the ionic reaction energy.
        return e + vhf.e_solvent, e2

    def _unsupported(self, *args, **kwargs):
        raise NotImplementedError('Periodic PCM currently supports ground-state '
                                  'energies and Fock matrices only.')

    Gradients = nuc_grad_method = Hessian = gen_response = _unsupported
    get_bands = newton = TDA = TDDFT = to_cpu = _unsupported
