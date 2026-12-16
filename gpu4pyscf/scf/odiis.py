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


def _is_native_odiis_get_occ(mf):
    """Return True only when ``mf.get_occ`` is an unmodified built-in molecular
    Aufbau occupation rule (``RHF/RKS``, ``UHF/UKS``, ``ROHF/ROKS``, or ``GHF``)."""
    if 'get_occ' in getattr(mf, '__dict__', {}):
        return False
    from gpu4pyscf.scf.diis import _is_unmodified_builtin_func

    for cls in type(mf).__mro__:
        if 'get_occ' in cls.__dict__:
            fn = cls.__dict__['get_occ']
            return (
                _is_unmodified_builtin_func(fn, 'gpu4pyscf.scf.hf', 'get_occ')
                or _is_unmodified_builtin_func(fn, 'gpu4pyscf.scf.uhf', 'UHF.get_occ')
                or _is_unmodified_builtin_func(fn, 'gpu4pyscf.scf.rohf', 'ROHF.get_occ')
                or _is_unmodified_builtin_func(fn, 'gpu4pyscf.scf.ghf', 'GHF.get_occ')
            )
    return False


def _validate_mf_odiis(mf):
    """Validate that ``mf`` is a supported molecular GPU4PySCF SCF object for
    both ``odiis(mf)`` and direct ``mf.DIIS = ODIIS`` / ``mf.diis = ODIIS()``."""
    from gpu4pyscf.scf.hf import SCF
    from gpu4pyscf.scf import hf_lowmem, rohf, smearing, soscf

    if not isinstance(mf, SCF):
        raise TypeError(f'ODIIS requires a gpu4pyscf SCF object, got {type(mf)}')
    if isinstance(mf, rohf.HF1e) or mf.istype('HF1e'):
        raise NotImplementedError('ODIIS does not support 1-electron HF1e solvers')
    lm_kern = getattr(hf_lowmem, 'kernel', None)
    is_lowmem = isinstance(mf, hf_lowmem.RHF) or (lm_kern is not None and getattr(type(mf), 'kernel', None) is lm_kern)
    if not is_lowmem:
        try:
            from gpu4pyscf.dft import rks_lowmem
            is_lowmem = isinstance(mf, rks_lowmem.RKS)
        except ImportError:
            pass
    if is_lowmem or any('lowmem' in cls.__module__ for cls in type(mf).__mro__):
        raise NotImplementedError('ODIIS is not supported for low-memory SCF')
    if any(cls.__module__.startswith('gpu4pyscf.sem.') for cls in type(mf).__mro__):
        raise NotImplementedError('ODIIS does not support semi-empirical SCF objects')
    if isinstance(mf, soscf._CIAH_SOSCF) or hasattr(mf, 'undo_newton'):
        raise NotImplementedError('ODIIS does not support second-order Newton/SOSCF objects')
    try:
        from gpu4pyscf.dft.ucdft import CDFTBaseMixin
        if isinstance(mf, CDFTBaseMixin):
            raise NotImplementedError('ODIIS does not support constrained DFT (CDFT)')
    except ImportError:
        pass
    if getattr(mf, 'n_constraints', 0) > 0:
        raise NotImplementedError('ODIIS does not support constrained DFT (CDFT)')
    if getattr(mf, 'kpts', None) is not None or any(
        cls.__module__.startswith(('gpu4pyscf.pbc.', 'pyscf.pbc.')) for cls in type(mf).__mro__
    ):
        raise NotImplementedError('ODIIS does not support k-point / periodic SCF')
    if mf.istype('KRHF') or mf.istype('KUHF') or mf.istype('KGHF') or mf.istype('KROHF'):
        raise NotImplementedError('ODIIS does not support k-point / periodic SCF')
    smear_cls = getattr(smearing, '_SmearingSCF', ())
    if (smear_cls and isinstance(mf, smear_cls)) or hasattr(mf, 'smearing_method') or any(
        '_Smearing' in cls.__name__ for cls in type(mf).__mro__
    ):
        raise NotImplementedError('ODIIS does not support fractional-occupation smearing')
    if not _is_native_odiis_get_occ(mf):
        raise NotImplementedError(
            'ODIIS does not support custom get_occ / non-Aufbau root tracking (e.g., MOM)'
        )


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
        _validate_mf_odiis(mf)


class ODIIS_SCF:
    """Thin solver wrapper running ``mf.kernel`` with ``mf.DIIS = ODIIS`` and
    restoring caller attributes upon completion, mirroring ``gdm`` / ``ssscf``."""

    _keys = {}

    def __init__(self, mf):
        _validate_mf_odiis(mf)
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
        import inspect

        _validate_mf_odiis(self.mf)
        has_dump_arg = 'dump_chk' in kwargs
        dump_chk = kwargs.pop('dump_chk', True)
        had_cls = 'DIIS' in self.mf.__dict__
        prev_cls = self.mf.__dict__.get('DIIS')
        had_inst = 'diis' in self.mf.__dict__
        prev_inst = self.mf.__dict__.get('diis')
        had_dump_fn = 'dump_chk' in self.mf.__dict__
        prev_dump_fn = self.mf.__dict__.get('dump_chk')
        mutated_dump = False
        if has_dump_arg:
            accepts_dump = True
            try:
                cur = self.mf.kernel
                seen = set()
                while cur is not None and id(cur) not in seen:
                    seen.add(id(cur))
                    params = inspect.signature(cur, follow_wrapped=False).parameters
                    if 'dump_chk' in params:
                        accepts_dump = True
                        break
                    if not any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
                        accepts_dump = False
                        break
                    nxt = getattr(cur, '__wrapped__', None)
                    if nxt is None:
                        accepts_dump = True
                        break
                    self_obj = getattr(cur, '__self__', None)
                    if self_obj is not None and getattr(nxt, '__self__', None) is None and hasattr(nxt, '__get__'):
                        nxt = nxt.__get__(self_obj, type(self_obj))
                    cur = nxt
            except (TypeError, ValueError):
                accepts_dump = True
            if accepts_dump:
                kwargs['dump_chk'] = dump_chk
            elif not dump_chk:
                # WHY: Keep self.mf.chkfile intact as a read source for
                # init_guess='chkfile' while suppressing checkpoint writes.
                self.mf._odiis_suppress_dump_chk = True
                self.mf.dump_chk = lambda *a, **kw: None
                mutated_dump = True
        self.mf.DIIS = ODIIS
        if not isinstance(getattr(self.mf, 'diis', True), ODIIS):
            self.mf.diis = True
        try:
            return self.mf.kernel(dm0=dm0, **kwargs)
        finally:
            if mutated_dump:
                self.mf.__dict__.pop('_odiis_suppress_dump_chk', None)
                if had_dump_fn:
                    self.mf.dump_chk = prev_dump_fn
                else:
                    self.mf.__dict__.pop('dump_chk', None)
            if had_cls:
                self.mf.DIIS = prev_cls
            else:
                self.mf.__dict__.pop('DIIS', None)
            if had_inst:
                self.mf.diis = prev_inst
            else:
                self.mf.__dict__.pop('diis', None)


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
