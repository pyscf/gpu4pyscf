# Copyright 2021-2026 The PySCF Developers. All Rights Reserved.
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
#
# Author: Jiashu Liang <jsliang25@gmail.com>
#

"""Public wrapper and DIIS class export for Optimal-Damping Accelerated DIIS (ODIIS).

Exposes two idioms:
  1. Direct DIIS class assignment on standard first-order molecular SCF objects
     (RHF/RKS, UHF/UKS, ROHF/ROKS, GHF):
         mf.DIIS = ODIIS
         mf.kernel()
  2. Solver wrapper matching ``gdm(mf)`` / ``ssscf_fast(mf)`` / ``ssscf(mf)``
     (which also validates against unsupported low-memory, k-point, CDFT, or
     second-order SOSCF/Newton drivers):
         solver = odiis(mf)
         solver.kernel()
         mf = solver.undo_odiis()

ODIIS is the pure DIIS base solver (standard Pulay KKT, soft VRAM-capped
``space <= 15``, coupled energy-aware ODA damping + Barzilai-Borwein BB2
spectral mixing), without symmetry-breaking orbital seeds or GDM handoff.
"""

from gpu4pyscf.lib import utils
from gpu4pyscf.scf.diis import ODIIS

__all__ = ['ODIIS', 'ODIIS_SCF', 'odiis']


def _validate_mf(mf, solver='ODIIS'):
    """Check supported drivers before integral work or checkpoint writes."""
    from gpu4pyscf.scf import ghf, hf, hf_lowmem, rohf, smearing, soscf, uhf
    from gpu4pyscf.dft.ucdft import CDFTBaseMixin

    if not isinstance(mf, hf.SCF):
        raise TypeError(f'{solver} requires a gpu4pyscf SCF object, got {type(mf)}')
    if isinstance(mf, rohf.HF1e):
        raise NotImplementedError(f'{solver} does not support HF1e')
    if isinstance(mf, hf_lowmem.RHF) or type(mf).kernel is hf_lowmem.kernel:
        raise NotImplementedError(f'{solver} does not support low-memory SCF')
    if any(cls.__module__.startswith('gpu4pyscf.sem.') for cls in type(mf).__mro__):
        raise NotImplementedError(f'{solver} does not support semi-empirical SCF')
    if isinstance(mf, soscf._CIAH_SOSCF) or hasattr(mf, 'undo_newton'):
        raise NotImplementedError(f'{solver} does not support Newton/SOSCF')
    if isinstance(mf, CDFTBaseMixin) or getattr(mf, 'n_constraints', 0):
        raise NotImplementedError(f'{solver} does not support constrained DFT')
    if getattr(mf, 'kpts', None) is not None or hasattr(mf, 'cell'):
        raise NotImplementedError(f'{solver} does not support periodic SCF')
    if isinstance(mf, smearing._SmearingSCF) or hasattr(mf, 'smearing_method'):
        raise NotImplementedError(f'{solver} does not support fractional occupations')
    if solver != 'ODIIS':
        if isinstance(mf, rohf.ROHF):
            raise NotImplementedError(f'{solver} does not support ROHF/ROKS; use ODIIS')
        if not isinstance(mf, (hf.RHF, uhf.UHF)):
            raise NotImplementedError(f'{solver} requires molecular RHF/RKS or UHF/UKS')
    if getattr(mf.get_occ, '__func__', None) not in (
            hf.get_occ, uhf.UHF.get_occ, rohf.ROHF.get_occ, ghf.GHF.get_occ):
        raise NotImplementedError(f'{solver} does not support custom get_occ or MOM')


def _selects_odiis(mf):
    """Return True iff direct ``mf`` DIIS selection resolves to ``ODIIS``,
    honoring external ``mf.diis`` instance precedence and falsy disablement."""
    from gpu4pyscf.lib.diis import DIIS as LibDIIS

    mf_diis_attr = getattr(mf, 'diis', True)
    if isinstance(mf_diis_attr, LibDIIS):
        return isinstance(mf_diis_attr, ODIIS)
    if mf_diis_attr:
        diis_cls = getattr(mf, 'DIIS', None)
        return isinstance(diis_cls, type) and issubclass(diis_cls, ODIIS)
    return False


def _validate_direct_odiis_entry(mf):
    """Fail fast before ``get_veff`` or ``chkfile`` writes when ``mf`` selects ``ODIIS``."""
    if _selects_odiis(mf):
        _validate_mf(mf)


class ODIIS_SCF:
    """Thin solver wrapper running ``mf.kernel`` with ``mf.DIIS = ODIIS`` and
    restoring caller attributes upon completion, mirroring ``gdm`` / ``ssscf``."""

    _keys = {}

    def __init__(self, mf):
        _validate_mf(mf)
        self.mf = mf

    to_gpu = utils.to_gpu
    device = utils.device

    def to_cpu(self):
        raise NotImplementedError('ODIIS is not implemented in CPU mode')

    def build(self, mol=None):
        self.mf.build(mol)
        return self

    def reset(self, mol=None):
        self.mf.reset(mol)
        return self

    def undo_odiis(self):
        return self.mf

    def _error_undo_first(self, *args, **kwargs):
        raise ValueError('Please call undo_odiis() first to get the mean-field object back!')

    nuc_grad_method = _error_undo_first
    Gradients = _error_undo_first
    Hessian = _error_undo_first

    def kernel(self, dm0=None, **kwargs):
        """Run the molecular SCF driver with ODIIS and return the total energy."""
        mf = self.mf
        # Restore instance overrides without shadowing inherited class defaults.
        saved = {k: mf.__dict__[k] for k in ('DIIS', 'diis') if k in mf.__dict__}
        mf.DIIS = ODIIS
        mf.diis = mf.diis if isinstance(mf.diis, ODIIS) else True
        try:
            return mf.kernel(dm0=dm0, **kwargs)
        finally:
            del mf.DIIS, mf.diis
            mf.__dict__.update(saved)


def odiis(mf):
    """Wrap a GPU4PySCF SCF object so ``solver.kernel()`` runs ``ODIIS``.

    Reuses an existing external ``ODIIS`` instance on ``mf.diis``; otherwise
    temporarily activates ``ODIIS`` during ``kernel()`` (including when
    ``mf.diis`` is ``False`` or a non-``ODIIS`` instance) and restores
    ``mf.diis`` and ``mf.DIIS`` on exit.
    """
    if isinstance(mf, ODIIS_SCF):
        return mf
    return ODIIS_SCF(mf)
