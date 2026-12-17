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

import itertools
import functools
import numpy as np
import scipy.linalg
import cupy
import h5py
from pyscf import gto
from pyscf import lib as pyscf_lib
from pyscf.data.nist import HARTREE2EV
from pyscf.scf import hf as hf_cpu
from pyscf.scf import chkfile
from pyscf.lib import StreamObject
from gpu4pyscf.gto.ecp import get_ecp
from gpu4pyscf import lib
from gpu4pyscf.lib import utils
from gpu4pyscf.lib import logger
from gpu4pyscf.lib.cupy_helper import (
    eigh, tag_array, return_cupy_array, cond, asarray, get_avail_mem,
    block_diag, sandwich_dot, stack_with_padding)
from gpu4pyscf.scf import diis, jk, j_engine
from . import dispersion, gcp
from gpu4pyscf.scf.smearing import smearing
from gpu4pyscf import __config__

WITH_META_LOWDIN = getattr(__config__, 'scf_analyze_with_meta_lowdin', True)

remove_overlap_zero_eigenvalue = getattr(__config__, 'scf_hf_remove_overlap_zero_eigenvalue', True)
overlap_zero_eigenvalue_threshold = getattr(__config__, 'scf_hf_overlap_zero_eigenvalue_threshold', 1e-6)

__all__ = [
    'get_jk', 'get_occ', 'get_grad', 'damping', 'level_shift', 'get_fock',
    'energy_elec', 'RHF', 'SCF'
]

@pyscf_lib.with_doc(jk.get_jk.__doc__)
def get_jk(mol, dm, hermi=1, vhfopt=None, with_j=True, with_k=True,
           omega=None, lr_factor=None, sr_factor=None, verbose=None):
    with mol.with_range_coulomb(omega):
        vj, vk = jk.get_jk(mol, dm, hermi, vhfopt, with_j, with_k, omega,
                           lr_factor, sr_factor, verbose)
    if not isinstance(dm, cupy.ndarray):
        if with_j: vj = vj.get()
        if with_k: vk = vk.get()
    return vj, vk

def make_rdm1(mo_coeff, mo_occ):
    mo_coeff = cupy.asarray(mo_coeff)
    mo_occ = cupy.asarray(mo_occ)
    is_occ = mo_occ > 0
    mocc = mo_coeff[:, is_occ]
    dm = cupy.dot(mocc*mo_occ[is_occ], mocc.conj().T)
    occ_coeff = mo_coeff[:, is_occ]
    return tag_array(dm, occ_coeff=occ_coeff, mo_occ=mo_occ, mo_coeff=mo_coeff)

def get_occ(mf, mo_energy=None, mo_coeff=None):
    if mo_energy is None: mo_energy = mf.mo_energy
    mo_energy = cupy.asarray(mo_energy)
    e_idx = cupy.argsort(mo_energy)
    nmo = mo_energy.size
    mo_occ = cupy.zeros(nmo)
    nocc = mf.mol.nelectron // 2

    if nocc < nmo:
        homo, lumo = mo_energy[e_idx[nocc-1:nocc+1]].get()
        gap = (lumo - homo) * HARTREE2EV
        mf.scf_summary['gap'] = gap
        if mf.verbose >= logger.INFO:
            if homo+1e-3 > lumo:
                logger.warn(mf, 'HOMO %.15g == LUMO %.15g', homo, lumo)
            else:
                logger.info(mf, '  HOMO = %.15g  LUMO = %.15g  gap/eV = %.5f',
                            homo, lumo, gap)
    elif nocc > nmo:
        raise RuntimeError(f'Failed to assign mo_occ. Nocc ({nocc}) > Nmo ({nmo})')
    mo_occ[e_idx[:nocc]] = 2
    return mo_occ

def get_veff(mf, mol=None, dm=None, dm_last=None, vhf_last=None, hermi=1):
    if mol is None: mol = mf.mol
    if dm is None: dm = mf.make_rdm1()
    ddm = cupy.asarray(dm)
    if dm_last is not None and mf.direct_scf:
        assert vhf_last is not None
        dm_last = cupy.asarray(dm_last)
        ddm = ddm - dm_last
    else:
        dm_last = None
    vj = mf.get_j(mol, ddm, hermi)
    ecoul = _trace_ecoul(vj, ddm, dm_last, vhf_last)
    vhf = mf.get_k(mol, ddm, hermi)
    vhf *= -.5
    vhf += vj
    if dm_last is not None:
        vhf += cupy.asarray(vhf_last)
    if ecoul is not None:
        vhf = tag_array(vhf, ecoul=ecoul)
    return vhf

def _trace_ecoul(vj, ddm, dm_last=None, vhf_last=None):
    ecoul = None
    if dm_last is not None:
        if hasattr(vhf_last, 'ecoul') and ddm.ndim == 2:
            # Ecoul = 1/2 (dm_last+ddm)*J[dm_last+ddm]
            # = 1/2 (dm_last*J[dm_last] + 2 dm_last*J[ddm] + ddm*J[ddm])
            # = Ecoul_last + dm_last*J[ddm] + 1/2 ddm*J[ddm]
            ecoul = float(cupy.einsum('ij,ji->', dm_last, vj).real.get())
            ecoul += float(cupy.einsum('ij,ji->', ddm, vj).real.get()) * .5
            ecoul += vhf_last.ecoul
    elif ddm.ndim == 2:
        ecoul = float(cupy.einsum('ij,ji->', ddm, vj).real.get()) * .5
    return ecoul

def get_grad(mo_coeff, mo_occ, fock_ao):
    occidx = mo_occ > 0
    viridx = ~occidx
    g = mo_coeff[:,viridx].conj().T.dot(fock_ao.dot(mo_coeff[:,occidx])) * 2
    return g.ravel()

def damping(f, f_prev, factor):
    return f*(1-factor) + f_prev*factor

def level_shift(s, d, f, factor):
    dm_vir = s - s.dot(d).dot(s)
    return f + dm_vir * factor

def get_hcore(mol):
    from gpu4pyscf.pbc.gto.int1e import int1e_kin
    if mol._pseudo:
        # Although mol._pseudo for GTH PP is only available in Cell, GTH PP
        # may exist if mol is converted from cell object.
        from pyscf.gto import pp_int
        h = asarray(pp_int.get_gth_pp(mol))
    else:
        assert not mol.nucmod
        #from gpu4pyscf.df.int3c2e_bdiv import contract_int3c2e_auxvec
        from gpu4pyscf.df.j_engine_3c2e import contract_int3c2e_auxvec
        nucmol = gto.mole.fakemol_for_charges(mol.atom_coords())
        Z = cupy.asarray(mol.atom_charges(), dtype=np.float64)
        #:h = mol.intor_symmetric('int1e_nuc')
        h = contract_int3c2e_auxvec(mol, nucmol, -Z)
    h += int1e_kin(mol)
    if len(mol._ecpbas) > 0:
        h += get_ecp(mol)
    return h

_NATIVE_CDIIS_UPDATE = diis.CDIIS.update
_NATIVE_ODIIS_UPDATE = diis.ODIIS.update


def _effective_update_signature(upd):
    '''Return the effective inspect.Signature for a DIIS.update callable.

    WHY: Walk ``__wrapped__`` through standard transparent forwarding
    decorators (``(*args, **kwargs)``, ``(s, d, f, *a, **kw)``, or
    ``(s, d, f, mf, h, v, **kw)`` whose explicit positional count does not
    exceed the wrapped callable's positional capacity) while stopping at any
    explicit-adapter wrapper that declares strictly more positional arguments
    than its inner helper (e.g., a 6-arg adapter with ``@functools.wraps``
    around a 3-arg legacy update). When a single-layer wrapper explicitly
    declares ``f_prev`` alongside ``*args`` / ``**kw``, synthesize a signature
    preserving ``f_prev`` while bounding positional and keyword forwarding to
    the wrapped callable's actual capacity.
    '''
    import inspect
    self_obj = getattr(upd, '__self__', None)
    cur = upd
    seen = set()
    seen_refs = []
    sig_cur = None
    while cur is not None:
        cur_self = getattr(cur, '__self__', None)
        if cur_self is not None:
            self_obj = cur_self
        key = getattr(cur, '__func__', cur)
        if id(key) in seen:
            break
        seen.add(id(key))
        seen_refs.append(key)
        try:
            sig_cur = inspect.signature(cur, follow_wrapped=False)
        except (TypeError, ValueError):
            return sig_cur
        if not hasattr(cur, '__wrapped__'):
            return sig_cur
        cur_params = list(sig_cur.parameters.values())
        cur_has_varpos = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in cur_params)
        cur_has_var = cur_has_varpos or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in cur_params
        )
        cur_has_fprev = 'f_prev' in sig_cur.parameters
        if not cur_has_var:
            return sig_cur
        nxt = getattr(cur, '__wrapped__', None)
        if self_obj is not None and nxt is not None and getattr(nxt, '__self__', None) is None:
            if hasattr(nxt, '__get__'):
                nxt = nxt.__get__(self_obj, type(self_obj))
        if nxt is None:
            return sig_cur
        try:
            sig_nxt = inspect.signature(nxt, follow_wrapped=False)
        except (TypeError, ValueError):
            return sig_cur
        cur_pos_params = [
            p for p in cur_params
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        nxt_params = list(sig_nxt.parameters.values())
        nxt_has_varpos = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in nxt_params)
        nxt_has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in nxt_params)
        nxt_pos_params = [
            p for p in nxt_params
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        # Stop at an adapting outer wrapper that consumes more non-f_prev
        # positional args than its wrapped non-varpos helper (e.g., 6-arg +
        # *args wrapping 3-arg), while still letting (s, d, f, f_prev=None, **kw)
        # bound **kw to the wrapped callable.
        cur_non_fprev_pos_n = sum(1 for p in cur_pos_params if p.name != 'f_prev')
        if (not nxt_has_varpos) and cur_non_fprev_pos_n > len(nxt_pos_params):
            return sig_cur
        if cur_has_fprev:
            # WHY: A single-layer @wraps wrapper that explicitly consumes f_prev
            # while forwarding *args/**kw must keep f_prev while bounding both
            # positional arity (to avoid stuffing extra args into a 3-arg inner)
            # and **kw forwarding (so ROHF oda_dm/oda_fock kwargs do not crash a
            # non-varkw wrapped update).
            # Reserve all outer parameter names (including KEYWORD_ONLY such as
            # mf=None) so synthesized wrapped positional slots never collide.
            used_names = {p.name for p in cur_params}
            pos_out = list(cur_pos_params)
            if cur_has_varpos and not nxt_has_varpos:
                has_prev_default = any(p.default is not inspect.Parameter.empty for p in pos_out)
                for idx in range(len(cur_pos_params), len(nxt_pos_params)):
                    np_i = nxt_pos_params[idx]
                    pname = np_i.name
                    if pname in used_names or pname == 'f_prev':
                        pname = f'_pos_{idx}'
                        while pname in used_names:
                            pname = f'_{pname}'
                    used_names.add(pname)
                    pdef = np_i.default
                    if has_prev_default and pdef is inspect.Parameter.empty:
                        pdef = None
                    if pdef is not inspect.Parameter.empty:
                        has_prev_default = True
                    pos_out.append(
                        inspect.Parameter(
                            pname,
                            inspect.Parameter.POSITIONAL_OR_KEYWORD,
                            default=pdef,
                        )
                    )
            elif cur_has_varpos:
                pos_out.extend(p for p in cur_params if p.kind == inspect.Parameter.VAR_POSITIONAL)
            kw_out = [p for p in cur_params if p.kind == inspect.Parameter.KEYWORD_ONLY]
            kw_names = used_names | {p.name for p in kw_out}
            cur_has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in cur_params)
            if cur_has_varkw:
                for np_k in nxt_params:
                    if np_k.kind == inspect.Parameter.KEYWORD_ONLY and np_k.name not in kw_names:
                        kw_out.append(np_k)
                        kw_names.add(np_k.name)
                if nxt_has_varkw:
                    kw_out.extend(p for p in cur_params if p.kind == inspect.Parameter.VAR_KEYWORD)
            return sig_cur.replace(parameters=pos_out + kw_out)
        cur = nxt
    return sig_cur

def _is_native_get_fock(mf):
    '''Identify unmodified built-in gpu4pyscf ``get_fock`` implementations
    (including ``SCFWithSolvent.get_fock`` chaining to its superclass) without
    reading mutable class attributes, so runtime class-level monkey-patches or
    ``@functools.wraps`` overrides are never mistaken for built-ins.'''
    if 'get_fock' in getattr(mf, '__dict__', {}):
        return False
    from gpu4pyscf.scf import diis as _diis_mod
    check_fn = _diis_mod._is_unmodified_builtin_func
    specs = (
        ('gpu4pyscf.scf.hf', 'get_fock'),
        ('gpu4pyscf.scf.uhf', 'get_fock'),
        ('gpu4pyscf.scf.rohf', 'ROHF.get_fock'),
        ('gpu4pyscf.scf.hf_lowmem', 'RHF.get_fock'),
        ('gpu4pyscf.dft.ucdft', 'CDFT_UKS.get_fock'),
        ('gpu4pyscf.pbc.scf.khf', 'get_fock'),
        ('gpu4pyscf.pbc.scf.kuhf', 'get_fock'),
        ('gpu4pyscf.pbc.scf.ghf', 'GHF.get_fock'),
        ('gpu4pyscf.pbc.dft.kucdft', 'CDFT_KUKS.get_fock'),
    )
    for cls in type(mf).__mro__:
        if 'get_fock' in cls.__dict__:
            fn = cls.__dict__['get_fock']
            if check_fn(fn, 'gpu4pyscf.solvent._attach_solvent', 'SCFWithSolvent.get_fock'):
                continue
            return any(check_fn(fn, m, q) for m, q in specs)
    return False


def _can_own_diis_corth(mf, mf_diis, callback=None):
    '''Return True only when the SCF driver exclusively owns mf_diis and every
    hook receiving it or the shared x_orth buffer (callback, check_convergence,
    get_fock, eig/_eigh, DIIS.update) is an unmodified built-in implementation
    so Corth cannot be mutated in place.'''
    if callback is not None or getattr(mf, 'callback', None) is not None or getattr(mf, 'check_convergence', None) is not None:
        return False
    mf_dict = getattr(mf, '__dict__', {})
    if 'update' in getattr(mf_diis, '__dict__', {}) or 'eig' in mf_dict or '_eigh' in mf_dict:
        return False
    if not _is_native_get_fock(mf):
        return False
    import sys
    from gpu4pyscf.scf import diis as _diis_mod
    check_fn = _diis_mod._is_unmodified_builtin_func
    eig_specs = (
        ('gpu4pyscf.scf.hf', 'SCF.eig'),
        ('gpu4pyscf.scf.uhf', 'UHF.eig'),
        ('gpu4pyscf.scf.rohf', 'ROHF.eig'),
        ('gpu4pyscf.pbc.scf.khf', 'KSCF.eig'),
        ('gpu4pyscf.pbc.scf.kuhf', 'KUHF.eig'),
        ('gpu4pyscf.pbc.scf.kghf', 'KGHF.eig'),
        ('pyscf.scf.hf', 'SCF.eig'),
        ('pyscf.scf.uhf', 'UHF.eig'),
        ('pyscf.scf.rohf', 'ROHF.eig'),
    )
    for attr_eig in ('eig', '_eigh'):
        for cls in type(mf).__mro__:
            if attr_eig in cls.__dict__:
                fn_e = cls.__dict__[attr_eig]
                if isinstance(fn_e, staticmethod):
                    fn_e = fn_e.__func__
                if not any(check_fn(fn_e, m, q) for m, q in eig_specs):
                    return False
                break
    upd_fn = getattr(getattr(mf_diis, 'update', None), '__func__', None)
    d_cls = type(mf_diis)
    if (d_cls is diis.CDIIS and upd_fn is _NATIVE_CDIIS_UPDATE) or (
        d_cls is diis.ODIIS and upd_fn is _NATIVE_ODIIS_UPDATE
    ):
        return True
    lm_mod = sys.modules.get('gpu4pyscf.scf.hf_lowmem')
    lm_cdiis = getattr(lm_mod, 'CDIIS', None) if lm_mod is not None else None
    return bool(
        lm_cdiis is not None
        and d_cls is lm_cdiis
        and check_fn(upd_fn, 'gpu4pyscf.scf.hf_lowmem', 'CDIIS.update')
    )


def _needs_fock_last(mf, mf_diis, callback=None):
    '''Return True only when the SCF loop genuinely consumes fock_last.

    WHY: Retaining the previous Fock matrix across mf.get_veff holds an
    extra full AO matrix (e.g., 576 MB for 6000-AO UHF) in GPU VRAM.
    Unmodified native CDIIS and ODIIS with damp=None, diis_damp < 1e-6, and no
    user callback/check_convergence never read external f_prev (ODIIS manages
    its own raw/output Fock history), matching upstream peak-VRAM behavior
    while preserving fock_last whenever a hook could dynamically enable damping.
    '''
    if mf.damp is not None or (not _is_native_get_fock(mf)):
        return True
    if (
        callback is not None
        or getattr(mf, 'callback', None) is not None
        or callable(getattr(mf, 'check_convergence', None))
    ):
        return True
    if mf_diis is None:
        return False
    upd = getattr(mf_diis, 'update', None)
    # WHY: Built-in ODIIS manages its own unshifted raw/output Fock history
    # (including when diis_damp > 0, offloading to host under tight VRAM) and
    # never reads external f_prev; dropping outer fock_last across mf.get_veff
    # saves 576-864 MB on large UHF/ROHF systems.
    if (
        type(mf_diis) is diis.ODIIS
        and 'update' not in getattr(mf_diis, '__dict__', {})
        and 'record_raw_fock' not in getattr(mf_diis, '__dict__', {})
        and getattr(upd, '__func__', None) is _NATIVE_ODIIS_UPDATE
    ):
        return False
    if abs(getattr(mf_diis, 'damp', 0) or 0) >= 1e-6:
        return True
    if (
        type(mf_diis) is diis.CDIIS
        and 'update' not in getattr(mf_diis, '__dict__', {})
        and getattr(upd, '__func__', None) is _NATIVE_CDIIS_UPDATE
    ):
        return False
    if callable(upd):
        import inspect
        sig = _effective_update_signature(upd)
        if sig is None:
            return False
        for p in sig.parameters.values():
            if p.name == 'f_prev' or p.kind == inspect.Parameter.VAR_KEYWORD:
                return True
    return False

def _is_s_orthonormal_corth(corth, s1e):
    '''Verify Corth^H @ S @ Corth == I within dtype machine tolerance across
    2D molecular and 3D k-point (including stack_with_padding) layouts so an
    external Corth remains valid on the same geometry but resets cleanly when
    reused across geometry changes.'''
    if s1e is None:
        return True
    c_shape = getattr(corth, 'shape', None)
    s_shape = getattr(s1e, 'shape', None)
    if c_shape is None or s_shape is None or len(c_shape) != len(s_shape) or c_shape[:-1] != s_shape[:-1]:
        return False
    nmo_c = int(c_shape[-1])
    nao_c = int(c_shape[-2])
    if nmo_c <= 0 or nmo_c > nao_c:
        return False
    c_eps = float(np.finfo(np.result_type(corth.dtype, np.float32)).eps)
    s_eps = float(np.finfo(np.result_type(s1e.dtype, np.float32)).eps)
    orth_tol = 3.0 * float(np.sqrt(max(c_eps, s_eps)))
    if len(s_shape) == 2:
        c_gpu = cupy.asarray(corth)
        s_gpu = cupy.asarray(s1e)
        gram = sandwich_dot(s_gpu, c_gpu)
        eye_m = cupy.eye(nmo_c, dtype=gram.dtype)
        err = float(cupy.max(cupy.abs(gram - eye_m)))
        return bool(np.isfinite(err) and err <= orth_tol)
    if len(s_shape[1:]) != 2:
        return False
    # WHY: sandwich_dot expects 2D Corth, and k-point stack_with_padding pads
    # trailing [nmo_k : max_nmo] columns with zeros when linear dependency drops
    # modes at a subset of k-points; validate each 2D k-point slice in place.
    max_nmo_seen = 0
    for k in range(int(s_shape[0])):
        ck = cupy.asarray(corth[k])
        sk = cupy.asarray(s1e[k])
        if not bool(cupy.all(cupy.isfinite(ck))):
            return False
        nz = np.flatnonzero(cupy.asnumpy(cupy.any(ck != 0, axis=0)))
        if len(nz) == 0:
            return False
        nmo_k = int(nz[-1]) + 1
        max_nmo_seen = max(max_nmo_seen, nmo_k)
        gram_k = sandwich_dot(sk, ck[:, :nmo_k])
        eye_k = cupy.eye(nmo_k, dtype=gram_k.dtype)
        err_k = float(cupy.max(cupy.abs(gram_k - eye_k)))
        if not (np.isfinite(err_k) and err_k <= orth_tol):
            return False
    return max_nmo_seen == nmo_c

def _refresh_diis_corth(mf_diis, x_orth, s1e=None):
    '''Refresh driver-managed Corth on a caller-supplied DIIS instance while
    preserving explicit caller-supplied S-orthonormal Corth projections (e.g.,
    frozen-core subspaces) on the current geometry.'''
    if x_orth is None or not hasattr(mf_diis, 'Corth'):
        return
    if isinstance(x_orth, list):  # k-point
        new_corth = stack_with_padding(x_orth)
    else:
        new_corth = cupy.asarray(x_orth)
    cur_corth = mf_diis.Corth
    driver_corth = getattr(mf_diis, '_driver_corth_obj', None)
    if cur_corth is not None and cur_corth is not driver_corth:
        cur_shape = getattr(cur_corth, 'shape', None)
        if (
            cur_shape is not None
            and len(cur_shape) == new_corth.ndim
            and cur_shape[:-1] == new_corth.shape[:-1]
            and _is_s_orthonormal_corth(cur_corth, s1e)
        ):
            mf_diis._driver_corth_obj = None
            return
        if hasattr(mf_diis, 'reset'):
            mf_diis.reset()
    same_gauge = False
    old_ref = getattr(mf_diis, '_corth_ref', None)
    old_corth = old_ref if old_ref is not None else cur_corth
    if old_corth is not None:
        if hasattr(mf_diis, '_corth_exact_equal'):
            same_gauge = mf_diis._corth_exact_equal(old_corth, new_corth)
        else:
            old_arr = cupy.asarray(old_corth)
            same_gauge = (
                old_arr.shape == new_corth.shape
                and bool(cupy.array_equal(old_arr, new_corth))
            )
        if not same_gauge and hasattr(mf_diis, 'reset'):
            mf_diis.reset()
    # WHY: Isolate external mf.diis.Corth from driver x_orth so in-place user
    # hook mutations to diis.Corth cannot corrupt mf.eig(..., x=x_orth).
    mf_diis.Corth = new_corth.copy()
    mf_diis._driver_corth_obj = mf_diis.Corth
    # Only eagerly snapshot when storage placement is already known (incore != None);
    # otherwise CDIIS/ODIIS.update will place _corth_ref after deciding offload.
    # Reuse the existing snapshot on compatible warm restarts with matching
    # host/device residency to avoid a redundant full-matrix D2H/copy.
    if hasattr(mf_diis, '_snapshot_corth') and getattr(mf_diis, 'incore', None) is not None:
        want_host = (mf_diis.incore is False) or isinstance(new_corth, np.ndarray)
        ref_matches_residency = (
            same_gauge
            and old_ref is not None
            and (isinstance(old_ref, np.ndarray) == want_host)
        )
        if not ref_matches_residency:
            mf_diis._corth_ref = mf_diis._snapshot_corth(new_corth)

_ORIG_SCF_DIIS_SPACE = hf_cpu.SCF.diis_space

def _has_custom_diis_space(mf):
    '''Detect explicit diis_space overrides on mf, any subclass above SCF, or
    PySCF global config (PYSCF_CONFIG_FILE ``scf_hf_SCF_diis_space``) so a
    DIIS class default_space (e.g., ODIIS.default_space=15) never silently
    overrides user-configured diis_space.'''
    if 'diis_space' in mf.__dict__:
        return True
    from pyscf import __config__ as pyscf_config
    if hasattr(pyscf_config, 'scf_hf_SCF_diis_space') or hasattr(__config__, 'scf_hf_SCF_diis_space'):
        return True
    for cls in type(mf).__mro__:
        if cls is SCF:
            return SCF.diis_space != _ORIG_SCF_DIIS_SPACE
        if 'diis_space' in cls.__dict__:
            return True
    return False

def _call_diis_update(diis_obj, s1e, dm, f, mf, h1e, vhf, fock_last, **diis_kwargs):
    '''Forward SCF context (mf, h1e, vhf, f_prev, ...) to CDIIS/ODIIS and
    PySCF-standard DIIS subclasses while preserving legacy 3-argument
    ``update(s, d, f)``, keyword-only ``f_prev``, and standard transparent
    ``@functools.wraps`` decorators. Opaque multi-layer forwarding proxies
    should expose an accurate ``__signature__``.'''
    upd = getattr(diis_obj, 'update', None)
    if callable(upd):
        import inspect
        sig = _effective_update_signature(upd)
        if sig is not None:
            params = list(sig.parameters.values())
            pos_names = [
                p.name for p in params
                if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            ]
            has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params)
            has_conflict_pos4 = (
                len(pos_names) >= 4
                and (pos_names[3] == 'f_prev' or pos_names[3] in diis_kwargs)
            )
            # Bind candidate signatures inside try/except TypeError, then invoke
            # upd() once outside the catch so runtime TypeError inside user code
            # propagates unmodified.
            candidates = []
            if not has_conflict_pos4:
                candidates.append(((s1e, dm, f, mf, h1e, vhf), {'f_prev': fock_last, **diis_kwargs}))
                if diis_kwargs:
                    candidates.append(((s1e, dm, f, mf, h1e, vhf), {'f_prev': fock_last}))
                candidates.append(((s1e, dm, f, mf, h1e, vhf), {}))
            fprev_param = sig.parameters.get('f_prev')
            if fprev_param is not None:
                if fprev_param.kind in (
                    inspect.Parameter.KEYWORD_ONLY,
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                ):
                    if diis_kwargs:
                        candidates.append(((s1e, dm, f), {'f_prev': fock_last, **diis_kwargs}))
                    candidates.append(((s1e, dm, f), {'f_prev': fock_last}))
                elif fprev_param.kind == inspect.Parameter.POSITIONAL_ONLY and len(pos_names) >= 4 and pos_names[3] == 'f_prev':
                    candidates.append(((s1e, dm, f, fock_last), {}))
            elif has_varkw:
                if diis_kwargs:
                    candidates.append(((s1e, dm, f), {'f_prev': fock_last, **diis_kwargs}))
                candidates.append(((s1e, dm, f), {'f_prev': fock_last}))
            candidates.append(((s1e, dm, f), {}))
            call_plan = None
            for c_args, c_kw in candidates:
                try:
                    sig.bind(*c_args, **c_kw)
                except TypeError:
                    continue
                call_plan = (c_args, c_kw)
                break
            if call_plan is not None:
                return upd(*call_plan[0], **call_plan[1])
    return diis_obj.update(s1e, dm, f)

def get_fock(mf, h1e=None, s1e=None, vhf=None, dm=None, cycle=-1, diis=None,
             diis_start_cycle=None, level_shift_factor=None, damp_factor=None,
             fock_last=None):
    if h1e is None: h1e = mf.get_hcore()
    if vhf is None: vhf = mf.get_veff(mf.mol, dm)
    h1e = cupy.asarray(h1e)
    vhf = cupy.asarray(vhf)
    f = h1e + vhf
    if cycle < 0 and diis is None:  # Not inside the SCF iteration
        return f

    if s1e is None: s1e = mf.get_ovlp()
    if dm is None: dm = mf.make_rdm1()
    s1e = cupy.asarray(s1e)
    dm = cupy.asarray(dm)
    if diis_start_cycle is None:
        diis_start_cycle = mf.diis_start_cycle
    if damp_factor is None:
        damp_factor = mf.damp
    # Preserve the raw unshifted, undamped Fock matrix for pre-DIIS energy-aware
    # history recording (e.g., ODIIS ODA slopes) before damping/level-shifting.
    f_raw = f
    if damp_factor is not None and 0 <= cycle < diis_start_cycle-1 and fock_last is not None:
        f = damping(f, fock_last, damp_factor)
    if diis is not None and cycle >= diis_start_cycle:
        f = _call_diis_update(diis, s1e, dm, f, mf, h1e, vhf, fock_last)
    elif diis is not None and 0 <= cycle < diis_start_cycle and hasattr(diis, 'record_raw_fock'):
        diis.record_raw_fock(dm, f_raw, mf, h1e, vhf)
    f_raw = None

    if level_shift_factor is None:
        level_shift_factor = mf.level_shift
    if level_shift_factor is not None:
        f = level_shift(s1e, dm*.5, f, level_shift_factor)
    return f

def energy_elec(mf, dm=None, h1e=None, vhf=None):
    '''
    electronic energy
    '''
    if dm is None: dm = mf.make_rdm1()
    if h1e is None: h1e = mf.get_hcore()
    if vhf is None or getattr(vhf, 'ecoul', None) is None:
        vhf = mf.get_veff(mf.mol, dm)
    e1 = cupy.einsum('ij,ji->', h1e, dm).real.item()
    e2 = cupy.einsum('ij,ji->', vhf, dm).real.item() * .5
    ecoul = vhf.ecoul.real
    exx = e2 - ecoul
    mf.scf_summary['e1'] = e1
    mf.scf_summary['e2'] = e2
    mf.scf_summary['coul'] = ecoul
    mf.scf_summary['exc'] = exx
    logger.debug(mf, 'E1 = %s  E2 = %s  Ecoul = %s  Exc = %s', e1, e2, ecoul, exx)
    return e1+e2, e2

def _kernel(mf, conv_tol=1e-10, conv_tol_grad=None,
           dump_chk=True, dm0=None, callback=None, conv_check=True, **kwargs):
    # Reject unsupported ODIIS drivers before integral work or checkpoint writes.
    from gpu4pyscf.scf.odiis import _validate_direct_odiis_entry
    _validate_direct_odiis_entry(mf)
    conv_tol = mf.conv_tol
    mol = mf.mol
    verbose = mf.verbose
    log = logger.new_logger(mf, verbose)
    t0 = t1 = log.init_timer()
    if(conv_tol_grad is None):
        conv_tol_grad = conv_tol**.5
        log.info('Set gradient conv threshold to %g', conv_tol_grad)

    if dm0 is None:
        dm0 = mf.get_init_guess(mol, mf.init_guess)
        t1 = log.timer_debug1('generating initial guess', *t1)

    if hasattr(dm0, 'mo_coeff') and hasattr(dm0, 'mo_occ'):
        mo_coeff = cupy.asarray(dm0.mo_coeff)
        mo_occ = cupy.asarray(dm0.mo_occ)
        dm0 = cupy.asarray(dm0, order='C')
        if (mf.istype('UHF') or mf.istype('ROHF')) and dm0.ndim == 2:
            # Split 2D closed-shell dm0 into (2, nao, nao) spin blocks before the
            # first get_veff so direct-SCF uhf._trace_ecoul (also used by ROHF/ROKS)
            # receives a 3D dm_last on Cycle 1.
            dm_half = dm0 * .5
            dm0 = cupy.stack((dm_half, dm_half), axis=0)
            del dm_half
            if mo_coeff.ndim == 2 and mo_occ.ndim == 1:
                mo_coeff = cupy.stack((mo_coeff, mo_coeff), axis=0)
                mo_occ = cupy.stack((mo_occ * .5, mo_occ * .5), axis=0)
                dm0 = tag_array(dm0, mo_occ=mo_occ, mo_coeff=mo_coeff)
        else:
            dm0 = tag_array(dm0, mo_occ=mo_occ, mo_coeff=mo_coeff)
    else:
        dm0 = cupy.asarray(dm0, order='C')
        if (mf.istype('UHF') or mf.istype('ROHF')) and dm0.ndim == 2:
            dm_half = dm0 * .5
            dm0 = cupy.stack((dm_half, dm_half), axis=0)
            del dm_half

    assert isinstance(dm0, cupy.ndarray)

    dm, dm0 = dm0, None
    # Call get_veff before get_hcore. In PBC, the initialization for
    # two-electron integrals can be reused by get_hcore, avoiding redundant
    # initialization.
    vhf = mf.get_veff(mol, dm)

    h1e = cupy.asarray(mf.get_hcore())
    s1e = cupy.asarray(mf.get_ovlp())

    e_tot = mf.energy_tot(dm, h1e, vhf)
    log.info('init E= %.15g', e_tot)
    x_orth = mf.check_linear_dependency(s1e, log)
    t1 = log.timer('SCF initialization', *t0)
    scf_conv = False

    # Skip SCF iterations. Compute only the total energy of the initial density
    if mf.max_cycle <= 0:
        fock = mf.get_fock(h1e, s1e, vhf, dm)  # = h1e + vhf, no DIIS
        mo_energy, mo_coeff = mf.eig(fock, s1e, x=x_orth)
        mo_occ = mf.get_occ(mo_energy, mo_coeff)
        return scf_conv, e_tot, mo_energy, mo_coeff, mo_occ

    if isinstance(mf.diis, lib.diis.DIIS):
        # WHY: Preserve caller-supplied DIIS instances and compatible warm
        # history without blind reset(), matching PySCF warm-start semantics.
        # Refresh Corth via _refresh_diis_corth so any orthogonalizer shape,
        # basis, or column-sign gauge change clears stale MO-basis errors.
        mf_diis = mf.diis
        _refresh_diis_corth(mf_diis, x_orth, s1e)
    elif mf.diis:
        assert issubclass(mf.DIIS, lib.diis.DIIS)
        mf_diis = mf.DIIS(mf, mf.diis_file)
        has_custom_space = _has_custom_diis_space(mf)
        if has_custom_space or not hasattr(mf_diis, 'default_space'):
            mf_diis.space = mf.diis_space
            if has_custom_space and hasattr(mf_diis, '_auto_space'):
                mf_diis._auto_space = False
        mf_diis.rollback = mf.diis_space_rollback
        mf_diis.damp = mf.diis_damp
        # CDIIS just require a C that's orthonormal (C.T@S@C==I), and X satisfies that.
        can_own_corth = _can_own_diis_corth(mf, mf_diis, callback=callback)
        if isinstance(x_orth, list): # k point
            mf_diis.Corth = stack_with_padding(x_orth)
        elif can_own_corth:
            mf_diis.Corth = cupy.asarray(x_orth)
        else:
            mf_diis.Corth = cupy.asarray(x_orth).copy()
        if can_own_corth:
            mf_diis._corth_driver_owned = True
            mf_diis._corth_obj = mf_diis.Corth
    else:
        mf_diis = None
    # Initialize per-run energy/secant state on energy-aware DIIS subclasses
    # (e.g., ODIIS) so ODA avoids redundant energy_elec evaluations and warm-
    # started instances clear stale secant pairs while keeping Pulay vectors.
    if mf_diis is not None:
        if hasattr(mf_diis, 'begin_trajectory'):
            mf_diis.begin_trajectory(float(e_tot))
        elif hasattr(mf_diis, '_e0') and (
            (not isinstance(mf.diis, lib.diis.DIIS)) or mf_diis._e0 is None
        ):
            mf_diis._e0 = float(e_tot)

    dump_chk = dump_chk and mf.chkfile is not None
    if dump_chk:
        # Explicit overwrite the mol object in chkfile
        # Note in pbc.scf, mf.mol == mf.cell, cell is saved under key "mol"
        chkfile.save_mol(mol, mf.chkfile)

    fock_last = None
    mf.cycles = 0
    for cycle in range(mf.max_cycle):
        t0 = log.init_timer()
        mo_coeff = mo_occ = mo_energy = fock = None
        dm_last = dm
        last_hf_e = e_tot

        if mf_diis is not None and hasattr(mf_diis, '_e_curr'):
            mf_diis._e_curr = float(e_tot)
        fock = mf.get_fock(h1e, s1e, vhf, dm, cycle, mf_diis, fock_last=fock_last)
        t1 = log.timer_debug1('DIIS', *t0)
        mo_energy, mo_coeff = mf.eig(fock, s1e, x=x_orth)
        if _needs_fock_last(mf, mf_diis, callback=callback):
            fock_last = fock
        else:
            fock_last = None
        fock = None
        t1 = log.timer_debug1('eig', *t1)

        mo_occ = mf.get_occ(mo_energy, mo_coeff)
        dm = mf.make_rdm1(mo_coeff, mo_occ)
        vhf = mf.get_veff(mol, dm, dm_last, vhf)
        dm = asarray(dm) # Remove the attached attributes
        t1 = log.timer_debug1('veff', *t1)

        fock = mf.get_fock(h1e, s1e, vhf, dm)  # = h1e + vhf, no DIIS
        e_tot = mf.energy_tot(dm, h1e, vhf)
        norm_gorb = cupy.linalg.norm(mf.get_grad(mo_coeff, mo_occ, fock))

        norm_ddm = cupy.linalg.norm(dm-dm_last)
        t1 = log.timer(f'cycle={cycle+1}', *t0)

        log.info('cycle= %d E= %.15g  delta_E= %4.3g  |g|= %4.3g  |ddm|= %4.3g',
                 cycle+1, e_tot, e_tot-last_hf_e, norm_gorb, norm_ddm)

        if callable(mf.check_convergence):
            scf_conv = mf.check_convergence(locals())
        elif abs(e_tot-last_hf_e) < conv_tol and norm_gorb < conv_tol_grad:
            scf_conv = True

        if dump_chk:
            mf.dump_chk({
                'mol': mol,
                'mo_energy': mo_energy,
                'mo_occ': mo_occ,
                'mo_coeff': mo_coeff,
                'e_tot': e_tot,
            })

        if callable(callback):
            callback(locals())

        if scf_conv:
            break
    else:
        log.warn("SCF failed to converge")

    mf.cycles = cycle + 1
    if scf_conv and mf.level_shift is not None:
        mo_coeff = mo_occ = mo_energy = mf_diis = None
        # An extra diagonalization, to remove level shift
        mo_energy, mo_coeff = mf.eig(fock, s1e, x=x_orth)
        fock = None
        mo_occ = mf.get_occ(mo_energy, mo_coeff)
        dm, dm_last = mf.make_rdm1(mo_coeff, mo_occ), dm
        vhf = mf.get_veff(mol, dm, dm_last, vhf)
        e_tot, last_hf_e = mf.energy_tot(dm, h1e, vhf), e_tot

        fock = mf.get_fock(h1e, s1e, vhf, dm, level_shift_factor=0)
        norm_gorb = cupy.linalg.norm(mf.get_grad(mo_coeff, mo_occ, fock))
        norm_ddm = cupy.linalg.norm(dm-dm_last)

        conv_tol = conv_tol * 10
        conv_tol_grad = conv_tol_grad * 3
        if callable(mf.check_convergence):
            scf_conv = mf.check_convergence(locals())
        elif abs(e_tot-last_hf_e) < conv_tol or norm_gorb < conv_tol_grad:
            scf_conv = True
        else:
            scf_conv = False
        if not scf_conv:
            log.warn("Level-shifted SCF extra cycle failed to converge")
        logger.info(mf, 'Extra cycle  E= %.15g  delta_E= %4.3g  |g|= %4.3g  |ddm|= %4.3g',
                    e_tot, e_tot-last_hf_e, norm_gorb, norm_ddm)
        if dump_chk:
            mf.dump_chk(locals())

    return scf_conv, e_tot, mo_energy, mo_coeff, mo_occ


def energy_tot(mf, dm=None, h1e=None, vhf=None):
    r'''Total Hartree-Fock energy, electronic part plus nuclear repulstion
    See :func:`scf.hf.energy_elec` for the electron part

    Note this function has side effects which cause mf.scf_summary updated.

    '''
    nuc = mf.energy_nuc()
    e_tot = mf.energy_elec(dm, h1e, vhf)[0] + nuc
    if mf.do_disp():
        if 'dispersion' in mf.scf_summary:
            e_tot += mf.scf_summary['dispersion']
        else:
            e_disp = mf.get_dispersion()
            mf.scf_summary['dispersion'] = e_disp
            e_tot += e_disp
    if mf.do_gcp():
        if 'gcp' in mf.scf_summary:
            e_tot += mf.scf_summary['gcp']
        else:
            e_gcp = mf.get_gcp()
            mf.scf_summary['gcp'] = e_gcp
            e_tot += e_gcp
    mf.scf_summary['nuc'] = nuc.real
    if isinstance(e_tot, cupy.ndarray):
        e_tot = e_tot.get()
    return e_tot

def scf(mf, dm0=None, **kwargs):
    # WHY: Validate direct mf.DIIS=ODIIS / mf.diis=ODIIS() BEFORE mf.build() so
    # unsupported periodic KSCF objects never reset prebuilt GDF _cderi caches.
    from gpu4pyscf.scf.odiis import _validate_direct_odiis_entry
    _validate_direct_odiis_entry(mf)
    if getattr(mf, '_odiis_suppress_dump_chk', False):
        kwargs['dump_chk'] = False
    cput0 = logger.init_timer(mf)

    mf.dump_flags()
    mf.build(mf.mol)

    if dm0 is None and mf.mo_coeff is not None and mf.mo_occ is not None:
        # Initial guess from existing wavefunction
        dm0 = mf.make_rdm1()

    if mf.max_cycle > 0 or mf.mo_coeff is None:
        mf.converged, mf.e_tot, \
                mf.mo_energy, mf.mo_coeff, mf.mo_occ = \
                _kernel(mf, mf.conv_tol, mf.conv_tol_grad,
                        dm0=dm0, callback=mf.callback,
                        conv_check=mf.conv_check, **kwargs)
    else:
        # Avoid to update SCF orbitals in the non-SCF initialization
        # (issue #495).  But run regular SCF for initial guess if SCF was
        # not initialized.
        mf.e_tot = _kernel(mf, mf.conv_tol, mf.conv_tol_grad,
                            dm0=dm0, callback=mf.callback,
                            conv_check=mf.conv_check, **kwargs)[1]

    logger.timer(mf, 'SCF', *cput0)
    mf._finalize()
    return mf.e_tot

def canonicalize(mf, mo_coeff, mo_occ, fock=None):
    '''Canonicalization diagonalizes the Fock matrix within occupied, open,
    virtual subspaces separatedly (without change occupancy).
    '''
    if fock is None:
        dm = mf.make_rdm1(mo_coeff, mo_occ)
        fock = mf.get_fock(dm=dm)
    coreidx = mo_occ == 2
    viridx = mo_occ == 0
    openidx = ~(coreidx | viridx)
    mo = cupy.empty_like(mo_coeff)
    mo_e = cupy.empty(mo_occ.size)
    for idx in (coreidx, openidx, viridx):
        if cupy.any(idx) > 0:
            orb = mo_coeff[:,idx]
            f1 = orb.conj().T.dot(fock).dot(orb)
            e, c = eigh(f1)
            mo[:,idx] = orb.dot(c)
            mo_e[idx] = e
    return mo_e, mo

def init_guess_by_minao(mol, high_spin=False):
    '''Generate initial guess density matrix based on ANO basis, then project
    the density matrix to the basis set defined by ``mol``

    Note: this function is inconsistent with the latest PySCF (v2.9) and eariler versions.
    This function returns block diagonal density matrix associated with each atom.
    While the function in PySCF projects the density matrix into the full space of atomic basis

    Args:
        high_spin : bool
            Split the atomic RHF occupations into aligned high-spin channels.

    Returns:
        Density matrix, a tagged CuPy array, shape (nao, nao), or (2, nao, nao) if high_spin.
    '''
    atm_conf = _atomic_minao_configs(mol)
    spin_signs = None
    if high_spin:
        spin_signs = [1] * mol.natm
    return _build_sad_dm(mol, atm_conf, spin_signs)

def _infer_afm_cluster_spin_signs(mol, threshold=5., mag_elements=None):
    """Infer atomic spin signs for nearest-neighbor AFM clusters.

    Only elements in the B and N columns, and the 3d, 4d and 5d
    transition-metals are considered. Other atoms remain zero.

    Returns a list of -1, 0 or 1 in molecular atom order.
    """
    spin_signs = [0] * mol.natm
    coords = mol.atom_coords()
    dist = np.linalg.norm(coords[:,None] - coords, axis=2)
    Z = [gto.charge(a[0]) for a in mol._atom]
    if mag_elements is None:
        mag_elements = [
            5, 13, 31, 49, 81,  # B column
            7, 15, 33, 51, 83,  # N column
            21, 22, 23, 24, 25, 26, 27, 28, 29, 30,  # 3d
            39, 40, 41, 42, 43, 44, 45, 46, 47, 48,  # 4d
            71, 72, 73, 74, 75, 76, 77, 78, 79, 80]  # 5d

    remaining = np.where(np.isin(Z, mag_elements))[0].tolist()
    while remaining:
        current = remaining.pop(0)
        spin_signs[current] = 1
        while remaining:
            nearest = int(np.argmin(dist[current, remaining]))
            ia = remaining[nearest]
            if dist[current, ia] >= threshold:
                break
            spin_signs[ia] = -spin_signs[current]
            current = remaining.pop(nearest)

    if sum(spin_signs) < 0:
        spin_signs = [-x for x in spin_signs]
    return spin_signs

def _infer_fm_cluster_spin_signs(mol, threshold=5., mag_elements=None):
    """Infer atomic spin signs for nearest-neighbor FM clusters.

    Only elements in the B and N columns, and the 3d, 4d and 5d
    transition-metals are considered. Other atoms remain zero.

    Returns a list of -1, 0 or 1 in molecular atom order.
    """
    spin_signs = [0] * mol.natm
    coords = mol.atom_coords()
    dist = np.linalg.norm(coords[:,None] - coords, axis=2)
    Z = [gto.charge(a[0]) for a in mol._atom]
    if mag_elements is None:
        mag_elements = [
            5, 13, 31, 49, 81,  # B column
            7, 15, 33, 51, 83,  # N column
            21, 22, 23, 24, 25, 26, 27, 28, 29, 30,  # 3d
            39, 40, 41, 42, 43, 44, 45, 46, 47, 48,  # 4d
            71, 72, 73, 74, 75, 76, 77, 78, 79, 80]  # 5d

    remaining = np.where(np.isin(Z, mag_elements))[0].tolist()
    spin_sign = 1
    while remaining:
        current = remaining.pop(0)
        spin_signs[current] = spin_sign
        while remaining:
            nearest = int(np.argmin(dist[current, remaining]))
            ia = remaining[nearest]
            if dist[current, ia] >= threshold:
                break
            spin_signs[ia] = spin_sign
            current = remaining.pop(nearest)
        spin_sign = -spin_sign

    if sum(spin_signs) < 0:
        spin_signs = [-x for x in spin_signs]
    return spin_signs

def _build_sad_dm(mol, atm_conf, spin_signs=None):
    """Build a superposition-of-atomic-densities (SAD) initial guess.

    Args:
        mol :
            Mole or Cell instance
        atm_conf : dict
            Maps atom symbols to spin-summed (occ, c, dm)
        spin_signs : sequence or None
            One spin sign per atom: 1 for alpha-aligned high spin,
            -1 for beta-aligned high spin, or 0 for equal spin populations.
            None assembles a spin-summed density without splitting occupations.

    Returns:
        A tagged density matrix with atom-diagonal blocks.
    """
    if spin_signs is not None:
        assert len(spin_signs) == mol.natm

    atm_dms = []
    for ia in range(mol.natm):
        element = mol.atom_symbol(ia)
        if spin_signs is None:
            atm_dms.append(atm_conf[element])
            continue

        occ, c, dm = atm_conf[element]
        if spin_signs[ia] == 0:
            occ_a = occ_b = occ * .5
            dm_a = dm_b = dm * .5
        else:
            occ_a = cupy.minimum(occ, 1.)
            occ_b = occ - occ_a
            dm_a = (c * occ_a).dot(c.conj().T)
            dm_b = dm - dm_a
            if spin_signs[ia] == -1:
                occ_a, occ_b = occ_b, occ_a
                dm_a, dm_b = dm_b, dm_a
        atm_dms.append(((occ_a, occ_b), (c, c), (dm_a, dm_b)))

    if spin_signs is None: # spin-summed dm
        dm = block_diag([d for _, _, d in atm_dms])
        mo_coeff = block_diag([c for _, c, _ in atm_dms])
        mo_occ = cupy.hstack([o for o, _, _ in atm_dms])
    else:
        dm_a = block_diag([d[0] for _, _, d in atm_dms])
        dm_b = block_diag([d[1] for _, _, d in atm_dms])
        mo_a = block_diag([c[0] for _, c, _ in atm_dms])
        mo_b = block_diag([c[1] for _, c, _ in atm_dms])
        occ_a = cupy.hstack([o[0] for o, _, _ in atm_dms])
        occ_b = cupy.hstack([o[1] for o, _, _ in atm_dms])
        dm = cupy.stack([dm_a, dm_b])
        mo_coeff = cupy.stack([mo_a, mo_b])
        mo_occ = cupy.stack([occ_a, occ_b])
    return tag_array(dm, mo_coeff=mo_coeff, mo_occ=mo_occ)

def _atomic_minao_configs(mol, max_z=96):
    """Return unique atom-symbol -> (occ, c, dm) MINAO configurations on the GPU.

    Atoms with nuclear charge above max_z are handled using atomic HF.
    """
    from pyscf.scf import atom_hf

    def minao_basis(symb, nelec_ecp):
        occ = []
        basis_ano = []
        if gto.is_ghost_atom(symb):
            return occ, basis_ano

        stdsymb = gto.mole._std_symbol(symb)
        basis_add = gto.basis.load('ano', stdsymb)
# coreshl defines the core shells to be removed in the initial guess
        coreshl = gto.ecp.core_configuration(nelec_ecp, atom_symbol=stdsymb)
        # coreshl = (0,0,0,0)  # it keeps all core electrons in the initial guess
        for l in range(4):
            ndocc, frac = atom_hf.frac_occ(stdsymb, l)
            if ndocc >= coreshl[l]:
                degen = l * 2 + 1
                occ_l = [2, ]*(ndocc-coreshl[l]) + [frac, ]
                occ.append(np.repeat(occ_l, degen))
                basis_ano.append([l] + [b[:1] + b[1+coreshl[l]:ndocc+2]
                                        for b in basis_add[l][1:]])
            else:
                logger.debug(mol, '*** ECP incorporates partially occupied '
                             'shell of l = %d for atom %s ***', l, symb)
        occ = np.hstack(occ)

        if nelec_ecp > 0:
            if symb in mol._basis:
                input_basis = mol._basis[symb]
            elif stdsymb in mol._basis:
                input_basis = mol._basis[stdsymb]
            else:
                raise KeyError(symb)

            basis4ecp = [[] for i in range(4)]
            for bas in input_basis:
                l = bas[0]
                if l < 4:
                    basis4ecp[l].append(bas)

            occ4ecp = []
            for l in range(4):
                nbas_l = sum((len(bas[1]) - 1) for bas in basis4ecp[l])
                ndocc, frac = atom_hf.frac_occ(stdsymb, l)
                ndocc -= coreshl[l]
                assert ndocc <= nbas_l

                if nbas_l > 0:
                    occ_l = np.zeros(nbas_l)
                    occ_l[:ndocc] = 2
                    if frac > 0:
                        occ_l[ndocc] = frac
                    occ4ecp.append(np.repeat(occ_l, l * 2 + 1))

            occ4ecp = np.hstack(occ4ecp)
            basis4ecp = list(itertools.chain.from_iterable(basis4ecp))

# Compared to ANO valence basis, to check whether the ECP basis set has
# reasonable AO-character contraction.  The ANO valence AO should have
# significant overlap to ECP basis if the ECP basis has AO-character.
            atm1 = gto.Mole()
            atm2 = gto.Mole()
            atom = [[symb, (0.,0.,0.)]]
            atm1._atm, atm1._bas, atm1._env = atm1.make_env(atom, {symb:basis4ecp}, [])
            atm2._atm, atm2._bas, atm2._env = atm2.make_env(atom, {symb:basis_ano}, [])
            atm1._built = True
            atm2._built = True
            s12 = gto.intor_cross('int1e_ovlp', atm1, atm2)
            if abs(np.linalg.det(s12[occ4ecp>0][:,occ>0])) > .1:
                occ, basis_ano = occ4ecp, basis4ecp
            else:
                logger.debug(mol, 'Density of valence part of ANO basis '
                             'will be used as initial guess for %s', symb)
        return occ, basis_ano

    mol1 = gto.Mole()
    mol1._built = True
    mol2 = mol.copy()

    aoslice = mol.aoslice_by_atom()
    # Preallocate a buffer in cupy memory pool for small arrays held in atm_conf
    workspace = cupy.empty(50**2*12)
    workspace = None # noqa: F841

    atm_conf = {}
    heavy_atoms = [i for i, a in enumerate(mol._atom) if gto.charge(a[0]) > max_z]
    if heavy_atoms:
        logger.debug(mol, 'MINAO initial guess is not available for %s. '
                     'Using atomic HF instead.', heavy_atoms)
        fake_mol = mol.copy()
        fake_mol.atom = [mol._atom[ia] for ia in heavy_atoms]
        fake_mol.unit = 'Bohr'
        fake_mol.spin = None
        fake_mol.build(False, False)
        atm_conf = _atomic_hf_configs(fake_mol)

    for ia, (p0, p1) in enumerate(aoslice[:,2:]):
        symb = mol.atom_symbol(ia)
        if symb in atm_conf:
            continue
        if gto.is_ghost_atom(symb) or p0 == p1:
            n = p1 - p0
            atm_conf[symb] = (cupy.zeros(0), cupy.zeros((n, 0)),
                             cupy.zeros((n, n)))
            continue

        i0, i1 = aoslice[ia,:2]
        nelec_ecp = mol.atom_nelec_core(ia)
        occ, basis = minao_basis(symb, nelec_ecp)
        mol1._atm, mol1._bas, mol1._env = mol1.make_env(
            [mol._atom[ia]], {symb: basis}, [])
        mol2._bas = mol._bas[i0:i1]
        s22 = mol2.intor_symmetric('int1e_ovlp')
        s21 = gto.mole.intor_cross('int1e_ovlp', mol2, mol1)
        c = pyscf_lib.cho_solve(s22, s21, strict_sym_pos=False)
        c = cupy.asarray(c[:,occ>0], order='C')
        occ = cupy.asarray(occ[occ>0], order='C')
        atm_conf[symb] = occ, c, (c*occ).dot(c.conj().T)

    return atm_conf

def init_guess_by_atom(mol, high_spin=False):
    '''Generate initial guess density matrix from superposition of atomic HF
    density matrices. By default, use occupation-averaged atomic RHF.

    Args:
        high_spin : bool
            Use high-spin ground-state atomic configurations for each atom.

    Returns:
        Density matrix, a tagged CuPy array, shape (nao, nao), or (2, nao, nao) if high_spin.
    '''
    atm_conf = _atomic_hf_configs(mol, high_spin=high_spin)
    spin_signs = None
    if high_spin:
        spin_signs = [1] * mol.natm
    return _build_sad_dm(mol, atm_conf, spin_signs)

def _atomic_hf_configs(mol, high_spin=False):
    """Return unique atom-symbol -> (occ, c, dm) atomic HF configurations on the GPU.

    high_spin selects the atomic ground-state configuration. Occupations and
    densities are spin-summed; spin splitting is performed during assembly.
    """
    from pyscf.scf import atom_hf
    from pyscf.data import elements

    configuration = (elements.CONFIGURATION if high_spin else
                     elements.NRSRHF_CONFIGURATION)

    atm_scf = atom_hf.get_atm_nrhf(mol, configuration)
    aoslice = mol.aoslice_by_atom()
    if mol.cart:
        c2s_l = {l: gto.cart2sph(l, normalized='sp')
                 for l in set(mol._bas[:,gto.ANG_OF])}

    atm_conf = {}
    for ia in range(mol.natm):
        symb = key = mol.atom_symbol(ia)
        if key in atm_conf:
            continue
        if symb not in atm_scf:
            symb = mol.atom_pure_symbol(ia)
        if symb in atm_scf:
            e_hf, e, c, occ = atm_scf[symb]
            c = asarray(c[:,occ>0])
            occ = asarray(occ[occ>0])
            if mol.cart:
                b0, b1 = aoslice[ia,:2]
                c2s = [c2s_l[mol.bas_angular(ib)]
                       for ib in range(b0, b1) for _ in range(mol.bas_nctr(ib))]
                c2s = asarray(scipy.linalg.block_diag(*c2s))
                c = c2s.dot(c)
        else:  # symb's basis is not specified in the input
            nao_atm = aoslice[ia,3] - aoslice[ia,2]
            c = cupy.zeros((nao_atm, 0))
            occ = cupy.zeros(0)
        atm_conf[key] = occ, c, (c*occ).dot(c.conj().T)

    return atm_conf

def _init_guess_by_qchem_sad(mol, mf_template, uhf_for_atom=False, high_spin=True):
    '''
        Generate initial guess density matrix from superposition of atomic density matrix.

        If uhf_for_atom is True, use atomic UHF calculations in vacuum.
        Otherwise, use the unrestricted version of mf_template's method.
        The basis, ECP, and auxiliary basis (if applicable) are preserved.

        If high_spin is True, retain aligned atomic spins in unrestricted
        guesses. Otherwise, average the alpha and beta densities. Closed-shell
        restricted guesses always use the spin-summed density.

        The Q-Chem-style presets combine these independent options: AUTOSAD
        uses the molecular method for the atomic calculations and retains
        aligned spins (uhf_for_atom=False, high_spin=True). SAD uses atomic
        UHF calculations and spin-averaged densities (uhf_for_atom=True,
        high_spin=False).
    '''
    from pyscf.data.elements import NEUTRAL_ATOM_SPIN
    from pyscf.data.elements import charge as charge_of_element
    from gpu4pyscf.scf.uhf import UHF
    from gpu4pyscf.scf.rohf import ROHF
    from gpu4pyscf.dft.rks import RKS
    from gpu4pyscf.dft.uks import UKS
    assert isinstance(mf_template, RHF) or isinstance(mf_template, UHF) # GHF not supported

    elements = [mol.atom_symbol(ia) for ia in range(mol.natm)]
    unique_elements = list(dict.fromkeys(elements))

    mf_per_element = {}
    for element in unique_elements:
        Z = charge_of_element(element)
        if Z == 0: # Ghost atom
            mf_per_element[element] = None
            continue
        assert 0 < Z <= len(NEUTRAL_ATOM_SPIN)
        spin = NEUTRAL_ATOM_SPIN[Z - 1]
        assert spin >= 0 # So extra electron is always put in alpha orbitals, and we can guarantee high spin configuration
        charge = 0 # Only support neutral atoms for now

        mol_atom = mol.copy()
        mol_atom.atom = f"{element} 0 0 0"
        mol_atom.charge = charge
        mol_atom.spin = spin
        # Temporary workaround for a PySCF Mole.build bug: rebuilding a copied
        # molecule as an atom without an ECP leaves the old _ecpbas table intact.
        # Its pointers refer to the previous _env and can cause invalid integral
        # reads. Clear it here until the fix is available in supported PySCF versions.
        mol_atom._ecpbas = np.zeros((0, gto.BAS_SLOTS), dtype=np.int32)
        mol_atom.magmom = []
        mol_atom.build(False, False)

        mf_atom = mf_template.copy()
        mf_atom.init_guess = 'minao'
        for key, attr in mf_template.__dict__.items():
            if isinstance(attr, StreamObject):
                setattr(mf_atom, key, attr.copy())

        if isinstance(mf_template, RKS):
            mf_atom = mf_atom.to_uks()
        elif isinstance(mf_template, RHF):
            mf_atom = mf_atom.to_uhf()
        assert isinstance(mf_atom, UHF)

        if uhf_for_atom:
            mf_atom = mf_atom.to_uhf()
            assert not isinstance(mf_atom, UKS)

        if hasattr(mf_atom, 'with_solvent'):
            mf_atom = mf_atom.undo_solvent()

        mf_atom = mf_atom.reset(mol_atom)
        mf_atom.chkfile = None

        mf_atom.kernel()

        mf_per_element[element] = mf_atom

    dm0 = cupy.zeros((2, mol.nao, mol.nao))

    for i_atom, (_, _, p0, p1) in enumerate(mol.aoslice_by_atom()):
        element = elements[i_atom]
        mf_atom = mf_per_element[element]
        if mf_atom is None: # Ghost atom
            continue # Keep corresponding block of density matrix zero.
        nao_atom = mf_atom.mol.nao

        dm_atom = mf_atom.make_rdm1()
        assert dm_atom.shape == (2, nao_atom, nao_atom)

        assert not mf_atom.mol.cart, "Spherical averaging for Cartesian basis not supported yet"

        ao_loc = mf_atom.mol.ao_loc_nr()
        for i_bas in range(mf_atom.mol.nbas):
            nctr_i = mf_atom.mol._bas[i_bas, gto.NCTR_OF]
            li = mf_atom.mol._bas[i_bas, gto.ANG_OF]
            nao_li = 2 * li + 1
            iao_li = ao_loc[i_bas]
            for j_bas in range(mf_atom.mol.nbas):
                nctr_j = mf_atom.mol._bas[j_bas, gto.NCTR_OF]
                lj = mf_atom.mol._bas[j_bas, gto.ANG_OF]
                nao_lj = 2 * lj + 1
                iao_lj = ao_loc[j_bas]

                if li != lj:
                    dm_atom[:, iao_li:iao_li + nao_li * nctr_i, iao_lj:iao_lj + nao_lj * nctr_j] = 0
                else:
                    for i_ctr in range(nctr_i):
                        for j_ctr in range(nctr_j):
                            for i_dm in range(2):
                                dm_l_trace = float(cupy.trace(dm_atom[i_dm,
                                                                      iao_li + i_ctr * nao_li : iao_li + (i_ctr + 1) * nao_li,
                                                                      iao_lj + j_ctr * nao_lj : iao_lj + (j_ctr + 1) * nao_lj]))
                                dm_atom[i_dm,
                                        iao_li + i_ctr * nao_li : iao_li + (i_ctr + 1) * nao_li,
                                        iao_lj + j_ctr * nao_lj : iao_lj + (j_ctr + 1) * nao_lj] = cupy.eye(nao_li) * (dm_l_trace / nao_li)

        dm0[:, p0:p1, p0:p1] = dm_atom

    if isinstance(mf_template, RHF) and not isinstance(mf_template, ROHF):
        dm0 = dm0[0] + dm0[1]
    else:
        if not high_spin: # Reproduce Q-Chem SCF_GUESS SAD behavior
            dm_averaged = (dm0[0] + dm0[1]) * 0.5
            dm0[0] = dm0[1] = dm_averaged

    mf_template.reset(mol)

    return dm0

def init_guess_by_qchem_sad(mol, mf_template):
    return _init_guess_by_qchem_sad(mol, mf_template, uhf_for_atom=False, high_spin=True)

def init_guess_by_qchem_sad_hf(mol, mf_template):
    return _init_guess_by_qchem_sad(mol, mf_template, uhf_for_atom=True, high_spin=False)

def get_vsap(ni, mol, grids):
    assert not mol.has_ecp(), 'ECP or PP not supported for SAP guess'

    if grids.coords is None:
        grids.build()
    opt = getattr(ni, 'gdftopt', None)
    if opt is None:
        ni.build(mol, grids.coords)
        opt = ni.gdftopt
    _sorted_mol = opt._sorted_mol

    nao = _sorted_mol.nao
    vmat = cupy.zeros((nao, nao))

    from pyscf.data.elements import charge as charge_of_element
    atom_Zs = [charge_of_element(e) for e in mol.elements]
    atom_coords = cupy.asarray(mol.atom_coords())

    from pyscf.dft.sap_data import sap_Zeff as sap_Zeff_cpu
    sap_Zeff = cupy.asarray(sap_Zeff_cpu)

    from gpu4pyscf.lib.cupy_helper import add_sparse
    from gpu4pyscf.dft.numint import _scale_ao
    for ao, mask, weight, coords in ni.block_loop(_sorted_mol, grids, nao, 0):
        vxc = cupy.zeros(weight.size)
        for i_atom, Z in enumerate(atom_Zs):
            if Z < 1:
                continue
            if Z >= sap_Zeff.shape[0]:
                raise ValueError('Atoms beyond Og are not supported')
            r_nuc_grid = cupy.linalg.norm(atom_coords[i_atom] - coords, axis=1)
            r_nuc_grid = r_nuc_grid[r_nuc_grid > 1e-12]

            Zeff = cupy.interp(r_nuc_grid, sap_Zeff[0,:], sap_Zeff[Z,:], right = 0.0)

            vxc -= Zeff / r_nuc_grid

        aow = _scale_ao(ao, weight * vxc)
        add_sparse(vmat, ao.dot(aow.T), mask)
        vxc = None
    vmat = opt.unsort_orbitals(vmat, axis=[0, 1])

    return vmat

def make_sap(mol, sap_basis):
    atom_coords = mol.atom_coords()
    elements = mol.elements

    # charge sumcheck
    Z_eff = sum([np.sum(sap_basis[e][:,1]) for e in elements])
    if np.abs(Z_eff + mol.nelectron) > 1e-6:
        logger.warn(
            mol,
            '\n'.join(['SAP basis coefficients must be equal or close'
            + f'to total electronic charge: {Z_eff} !≃ {mol.nelectron}',
            f'Check fails with value {np.abs(Z_eff + mol.nelectron)}']))

    auxmol = None

    from pyscf.gto.mole import fakemol_for_cgtf_charge
    for i_atom, element in enumerate(elements):
        expnt = sap_basis[element][:,0]
        coeff = sap_basis[element][:,1]
        nucleon_fakemol = fakemol_for_cgtf_charge(
            np.asarray([atom_coords[i_atom]], dtype=float),
            expnt,
            coeff
        )

        if auxmol is None:
            auxmol = nucleon_fakemol
        else:
            auxmol = auxmol + nucleon_fakemol

    from gpu4pyscf.df import int3c2e_bdiv

    aux_coeff = cupy.ones(auxmol.nao)
    V = -int3c2e_bdiv.contract_int3c2e_auxvec(mol, auxmol, aux_coeff)

    return V

def process_sap_basis(mf, mol, sap_basis):
    logger.info(mf, '''Initial guess from superposition of atomic potentials (doi:10.1021/acs.jctc.8b01089)
This is the Gaussian fit version as described in doi:10.1063/5.0004046.''')
    if isinstance(sap_basis, str):
        atoms = [coord[0] for coord in mol._atom]
        sapbas = {}
        for atom in set(atoms):
            single_element_bs = gto.basis.load(sap_basis, atom)
            if isinstance(single_element_bs, dict):
                sapbas[atom] = np.asarray(single_element_bs[atom][0][1:], dtype=float)
            else:
                sapbas[atom] = np.asarray(single_element_bs[0][1:], dtype=float)
        logger.note(mf, f'Found SAP basis {sap_basis.split("/")[-1]}')
    elif isinstance(sap_basis, dict):
        sapbas = {}
        for key in sap_basis:
            sapbas[key] = np.asarray(sap_basis[key][0][1:], dtype=float)
    else:
        logger.error(mf, 'sap_basis is of an unexpected datatype.')

    return sapbas

def _cast_rhf_init_guess(fn):
    @functools.wraps(fn)
    def fn_init_guess(mf, mol=None, breaksym=None):
        if mol is None: mol = mf.mol
        dm = fn(mf, mol)
        assert dm.ndim == 2
        if hasattr(dm, 'mo_coeff'):
            idx = np.where(cupy.asnumpy(dm.mo_occ) > 0)[0]
            mo_coeff = asarray(dm.mo_coeff[:,idx])
            mo_occ = asarray(dm.mo_occ[idx])
            dm = tag_array(asarray(dm), mo_coeff=mo_coeff, mo_occ=mo_occ)
        else:
            dm = asarray(dm)
        return dm
    return fn_init_guess

def check_linear_dependency(s, log=None):
    e, v = eigh(s)
    if log is not None:
        abs_e = abs(e).get()
        emax = abs_e.max()
        emin = abs_e.min()
        c = emax / emin
        log.debug('cond(S) = %s', c)
        if c > 1e10:
            log.warn('Singularity detected in the overlap matrix. '
                     'SCF may be inaccurate and difficult to converge.')
    if remove_overlap_zero_eigenvalue:
        mask = e > overlap_zero_eigenvalue_threshold
        x = v[:,mask] / cupy.sqrt(e[mask])
    else:
        x = v / cupy.sqrt(e)
    return x

def canonical_orthogonalization(s):
    return check_linear_dependency(s)

def as_scanner(mf):
    if isinstance(mf, pyscf_lib.SinglePointScanner):
        return mf

    logger.info(mf, 'Create scanner for %s', mf.__class__)
    name = mf.__class__.__name__ + SCF_Scanner.__name_mixin__
    return pyscf_lib.set_class(SCF_Scanner(mf), (SCF_Scanner, mf.__class__), name)

class SCF_Scanner(pyscf_lib.SinglePointScanner):
    def __init__(self, mf_obj):
        self.__dict__.update(mf_obj.__dict__)
        self._last_mol_fp = mf_obj.mol.ao_loc

    def __call__(self, mol_or_geom, **kwargs):
        if isinstance(mol_or_geom, gto.MoleBase):
            mol = mol_or_geom
        else:
            mol = self.mol.set_geom_(mol_or_geom, inplace=False)

        # Cleanup intermediates associated to the previous mol object
        self.reset(mol)

        if 'dm0' in kwargs:
            dm0 = kwargs.pop('dm0')
        elif self.mo_coeff is None:
            dm0 = None
        else:
            dm0 = None
            if np.array_equal(self._last_mol_fp, mol.ao_loc):
                dm0 = self.make_rdm1()
            elif self.chkfile and h5py.is_hdf5(self.chkfile):
                dm0 = self.from_chk(self.chkfile)
        self.mo_coeff = None  # To avoid last mo_coeff being used by SOSCF
        e_tot = self.kernel(dm0=dm0, **kwargs)
        self._last_mol_fp = mol.ao_loc
        return e_tot

class SCF(pyscf_lib.StreamObject):

    # attributes
    conv_tol            = hf_cpu.SCF.conv_tol
    conv_tol_grad       = hf_cpu.SCF.conv_tol_grad
    max_cycle           = hf_cpu.SCF.max_cycle
    init_guess          = hf_cpu.SCF.init_guess
    conv_tol_cpscf      = 1e-6   # TODO: reuse the default value in PySCF
    sap_basis           = 'sapgrasplarge'

    disp                = None
    DIIS                = diis.SCF_DIIS
    diis                = hf_cpu.SCF.diis
    diis_space          = hf_cpu.SCF.diis_space
    diis_damp           = hf_cpu.SCF.diis_damp
    diis_start_cycle    = hf_cpu.SCF.diis_start_cycle
    diis_file           = hf_cpu.SCF.diis_file
    diis_space_rollback = hf_cpu.SCF.diis_space_rollback
    damp                = None
    level_shift         = None
    direct_scf          = hf_cpu.SCF.direct_scf
    direct_scf_tol      = hf_cpu.SCF.direct_scf_tol
    conv_check          = hf_cpu.SCF.conv_check
    callback            = hf_cpu.SCF.callback

    _keys = {
        'conv_tol', 'conv_tol_grad', 'conv_tol_cpscf', 'max_cycle', 'init_guess',
        'sap_basis', 'DIIS', 'diis', 'diis_space', 'diis_damp', 'diis_start_cycle',
        'diis_file', 'diis_space_rollback', 'damp', 'level_shift',
        'direct_scf', 'direct_scf_tol', 'conv_check', 'callback',
        'mol', 'chkfile', 'mo_energy', 'mo_coeff', 'mo_occ',
        'e_tot', 'converged', 'cycles', 'scf_summary',
        'disp', 'disp_with_3body',
    }

    # methods
    def __init__(self, mol):
        if not mol._built:
            mol.build()
        self.mol = mol
        self.verbose = mol.verbose
        self.max_memory = mol.max_memory
        self.stdout = mol.stdout

        # The chkfile part is different from pyscf, we turn off chkfile by default.
        self.chkfile = None

##################################################
# don't modify the following attributes, they are not input options
        self.mo_energy = None
        self.mo_coeff = None
        self.mo_occ = None
        self.e_tot = 0
        self.converged = False
        self.cycles = 0
        self.scf_summary = {}

        self._opt_gpu = {None: None}
        self._opt_jengine = {None: None}
        self._eri = None # Note: self._eri requires large amount of memory

    __getstate__, __setstate__ = pyscf_lib.generate_pickle_methods(
        excludes=('_eri', '_numint', '_opt', '_opt_gpu', '_opt_jengine',
                  'chkfile', '_chkfile', 'callback'))

    def build(self, mol=None):
        if mol is None: mol = self.mol
        self.check_sanity()
        return self

    def check_linear_dependency(self, s, verbose=None):
        log = logger.new_logger(self, verbose)
        x = check_linear_dependency(s, log)
        nao, nmo = x.shape
        if nmo < nao:
            log.warn(f"{nao - nmo} small eigenvectors of overlap matrix removed "
                     "because of linear dependency between AOs.\n"
                     "The support for low-rank overlap matrix is not fully tested. "
                     "Please report any bug you encountered to the developers.")
        return x

    def eig(self, h, s, overwrite=False, x=None):
        '''
        Solve generalized eigenvalue problem.

        When overwrite is specified, both fock and s matrices are overwritten.

        Kwargs:
            overwrite: bool
                whether to allow modifying the h and s matrices in the input (to
                reduce memory footprint)
            x: ndarray
                The matrix that orthogonalizes the s matrix: x^dagger s x = 1 .
                When x is specified, the input s can be skipped.
        '''
        if x is None:
            if h.dtype != s.dtype:
                s = s.astype(h.dtype)
            # In DIIS, h and overlap matrices are temporarily constructed
            # and discarded, they can be overwritten in the eigh solver.
            mo_energy, mo_coeff = eigh(h, s, overwrite=overwrite)
        else:
            x = cupy.asarray(x)
            mo_energy, C = eigh(x.conj().T.dot(h).dot(x))
            mo_coeff = x @ C
        return mo_energy, mo_coeff
    _eigh = eig

    def dump_flags(self, verbose=None):
        log = logger.new_logger(self, verbose)
        if log.verbose < logger.INFO:
            return self

        log.info('\n')
        log.info('******** %s ********', self.__class__)
        log.info('method = %s', self.__class__.__name__)
        log.info('initial guess = %s', self.init_guess)
        log.info('damping factor = %s', self.damp)
        log.info('level_shift factor = %s', self.level_shift)
        if isinstance(self.diis, lib.diis.DIIS):
            log.info('DIIS = %s', self.diis)
            log.info('diis_start_cycle = %d', self.diis_start_cycle)
            log.info('diis_space = %d', self.diis.space)
            if getattr(self.diis, 'damp', None):
                log.info('diis_damp = %g', self.diis.damp)
        elif self.diis:
            log.info('DIIS = %s', self.DIIS)
            log.info('diis_start_cycle = %d', self.diis_start_cycle)
            diis_space = (self.diis_space if _has_custom_diis_space(self)
                          else getattr(self.DIIS, 'default_space', self.diis_space))
            log.info('diis_space = %d', diis_space)
            log.info('diis_damp = %g', self.diis_damp)
        else:
            log.info('DIIS disabled')
        log.info('SCF conv_tol = %g', self.conv_tol)
        log.info('SCF conv_tol_grad = %s', self.conv_tol_grad)
        log.info('SCF max_cycles = %d', self.max_cycle)
        log.info('direct_scf = %s', self.direct_scf)
        if self.direct_scf:
            log.info('direct_scf_tol = %g', self.direct_scf_tol)
        if self.chkfile:
            log.info('chkfile to save SCF result = %s', self.chkfile)
        return self

    opt                      = NotImplemented
    get_fock                 = get_fock
    get_occ                  = get_occ
    get_grad                 = staticmethod(get_grad)
    init_guess_by_1e         = _cast_rhf_init_guess(hf_cpu.SCF.init_guess_by_1e)
    init_guess_by_huckel     = _cast_rhf_init_guess(hf_cpu.SCF.init_guess_by_huckel)
    init_guess_by_mod_huckel = _cast_rhf_init_guess(hf_cpu.SCF.init_guess_by_mod_huckel)
    init_guess_by_chkfile    = return_cupy_array(hf_cpu.SCF.init_guess_by_chkfile)
    from_chk                 = return_cupy_array(hf_cpu.SCF.from_chk)
    make_rdm2                = NotImplemented
    energy_elec              = NotImplemented
    energy_tot               = energy_tot
    energy_nuc               = hf_cpu.SCF.energy_nuc
    check_convergence        = None
    do_disp                  = dispersion.check_disp
    get_dispersion           = dispersion.get_dispersion
    do_gcp                   = gcp.check_gcp
    get_gcp                  = gcp.get_gcp
    kernel = scf             = scf
    as_scanner               = hf_cpu.SCF.as_scanner
    _finalize                = hf_cpu.SCF._finalize
    init_direct_scf          = NotImplemented
    get_veff                 = NotImplemented
    mulliken_meta = pop      = NotImplemented
    _is_mem_enough           = NotImplemented
    density_fit              = NotImplemented
    newton                   = NotImplemented
    x2c = x2c1e = sfx2c1e    = NotImplemented
    update_                  = NotImplemented
    istype                   = hf_cpu.SCF.istype

    def to_rhf(self):
        '''Convert the input mean-field object to a RHF/ROHF object.

        Note this conversion only changes the class of the mean-field object.
        The total energy and wave-function are the same as them in the input
        mean-field object.
        '''
        from gpu4pyscf.scf import addons
        return addons.convert_to_rhf(self)

    def to_uhf(self):
        '''Convert the input mean-field object to a UHF object.

        Note this conversion only changes the class of the mean-field object.
        The total energy and wave-function are the same as them in the input
        mean-field object.
        '''
        from gpu4pyscf.scf import addons
        return addons.convert_to_uhf(self)

    def to_ghf(self):
        '''Convert the input mean-field object to a GHF object.

        Note this conversion only changes the class of the mean-field object.
        The total energy and wave-function are the same as them in the input
        mean-field object.
        '''
        from gpu4pyscf.scf import addons
        return addons.convert_to_ghf(self)

    def to_rks(self, xc='HF'):
        '''Convert the input mean-field object to a RKS/ROKS object.

        Note this conversion only changes the class of the mean-field object.
        The total energy and wave-function are the same as them in the input
        mean-field object.
        '''
        return self.to_rhf().to_ks(xc)

    def to_uks(self, xc='HF'):
        '''Convert the input mean-field object to a UKS object.

        Note this conversion only changes the class of the mean-field object.
        The total energy and wave-function are the same as them in the input
        mean-field object.
        '''
        return self.to_uhf().to_ks(xc)

    def to_gks(self, xc='HF'):
        '''Convert the input mean-field object to a GKS object.

        Note this conversion only changes the class of the mean-field object.
        The total energy and wave-function are the same as them in the input
        mean-field object.
        '''
        return self.to_ghf().to_ks(xc)

    to_ks                    = NotImplemented
    canonicalize             = NotImplemented
    gen_response             = NotImplemented
    dump_scf_summary         = hf_cpu.dump_scf_summary

    smearing = smearing

    def init_guess_by_minao(self, mol=None, high_spin=False):
        if mol is None: mol = self.mol
        return init_guess_by_minao(mol, high_spin)

    def init_guess_by_atom(self, mol=None, high_spin=False):
        if mol is None: mol = self.mol
        return init_guess_by_atom(mol, high_spin)

    def init_guess_by_sap(self, mol=None):
        if mol is None: mol = self.mol
        sap_basis = process_sap_basis(self, mol, self.sap_basis)

        Vsap = make_sap(mol, sap_basis=sap_basis)
        Hcore = self.get_hcore(mol)
        S = self.get_ovlp(mol)
        Hsap = Hcore + Vsap
        mo_energy, mo_coeff = self.eig(Hsap, S)

        mo_occ = self.get_occ(mo_energy, mo_coeff)
        return self.make_rdm1(mo_coeff, mo_occ)

    def get_vsap(self, mol=None):
        if mol is None: mol = self.mol

        from gpu4pyscf.dft.gen_grid import Grids
        if hasattr(self, "grids"):
            grids = self.grids
        else:
            grids = Grids(mol)
            grids.atom_grid = (99,590)
            logger.info(self, f"DFT grid not found, set SAP grid to {grids.atom_grid}")
        assert isinstance(grids, Grids)

        from gpu4pyscf.dft.numint import NumInt
        if hasattr(self, "_numint"):
            ni = self._numint
        else:
            ni = NumInt()
        assert isinstance(ni, NumInt)

        return get_vsap(ni, mol, grids)

    def init_guess_by_vsap(self, mol=None):
        if mol is None: mol = self.mol

        Vsap = self.get_vsap()
        from gpu4pyscf.pbc.gto.int1e import int1e_kin
        T = int1e_kin(mol)
        S = self.get_ovlp(mol)
        Hsap = T + Vsap
        mo_energy, mo_coeff = self.eig(Hsap, S)

        mo_occ = self.get_occ(mo_energy, mo_coeff)
        return self.make_rdm1(mo_coeff, mo_occ)

    def get_init_guess(self, mol=None, key='minao', **kwargs):
        '''Dispatch initial guesses

        Args:
            mol : Mole or None
                Molecule for the guess. Defaults to self.mol.
            key : str or density matrix
                Case-insensitive initial-guess key:

                - 'minao' (default): project minimal atomic orbitals into
                  the molecular basis.
                - 'atom': superposition of atomic HF densities.
                - 'minao_high_spin': MINAO guess with aligned atomic spins.
                - 'atom_high_spin': atomic HF guess with aligned atomic spins.
                - 'qchem_sad': Q-Chem-style SAD using spin-averaged atomic UHF densities.
                - 'qchem_autosad': Q-Chem-style AUTOSAD using unrestricted
                  atomic calculations at the molecular method's level, with aligned spins.
                - '1e' or 'hcore': diagonalize the core Hamiltonian.
                - 'huckel': on-the-fly Huckel guess.
                - 'mod_huckel': modified Huckel guess.
                - 'vsap': superposition of atomic potentials, when the SCF
                  object provides init_guess_by_vsap (DFT only).
                - 'sap': superposition of fitted atomic potentials, when
                  the SCF object provides init_guess_by_sap; forwards kwargs.
                - 'chkfile' or any key starting with 'chk': read self.chkfile;
                  fall back to MINAO on OSError or KeyError.
                - 'SAD_FRAC_OCC': Psi4-style fractional atomic UHF; currently not supported.
        '''
        if not isinstance(key, str):
            return key
        if mol is None:
            mol = self.mol
        key = key.lower()
        logger.info(self, 'Initial guess from %s', key)

        if key == 'minao_high_spin':
            dm = self.init_guess_by_minao(mol, high_spin=True)
        elif key == 'atom_high_spin':
            dm = self.init_guess_by_atom(mol, high_spin=True)
        elif key == 'qchem_sad':
            return _init_guess_by_qchem_sad(mol, self, uhf_for_atom=True, high_spin=False)
        elif key == 'qchem_autosad':
            return _init_guess_by_qchem_sad(mol, self, uhf_for_atom=False, high_spin=True)
        elif key == 'sad_frac_occ':
            raise NotImplementedError('SAD_FRAC_OCC: Psi4-style high-spin fractional atomic UHF.')
        elif key == '1e' or key == 'hcore':
            dm = self.init_guess_by_1e(mol)
        elif key == 'huckel':
            dm = self.init_guess_by_huckel(mol)
        elif key == 'mod_huckel':
            dm = self.init_guess_by_mod_huckel(mol)
        elif getattr(mol, 'natm', 0) == 0:
            logger.info(self, 'No atom found in mol. Use 1e initial guess')
            dm = self.init_guess_by_1e(mol)
        elif key == 'atom':
            dm = self.init_guess_by_atom(mol)
        elif key == 'vsap':
            # Only available for DFT objects
            dm = self.init_guess_by_vsap(mol)
        elif key == 'sap':
            dm = self.init_guess_by_sap(mol, **kwargs)
        elif key[:3] == 'chk':
            try:
                dm = self.init_guess_by_chkfile()
            except (OSError, KeyError):
                logger.warn(self, 'Fail in reading %s. Use MINAO initial guess',
                            self.chkfile)
                dm = self.init_guess_by_minao(mol)
        else:
            dm = self.init_guess_by_minao(mol)
        return dm

    def get_hcore(self, mol=None):
        if mol is None: mol = self.mol
        return get_hcore(mol)

    def get_ovlp(self, mol=None):
        if mol is None: mol = self.mol
        from gpu4pyscf.pbc.gto.int1e import int1e_ovlp
        return int1e_ovlp(mol)

    def make_rdm1(self, mo_coeff=None, mo_occ=None, **kwargs):
        if mo_occ is None: mo_occ = self.mo_occ
        if mo_coeff is None: mo_coeff = self.mo_coeff
        return make_rdm1(mo_coeff, mo_occ)

    def dip_moment(self, mol=None, dm=None, unit='Debye', origin=None,
                   verbose=logger.NOTE):
        if mol is None: mol = self.mol
        if dm is None: dm = self.make_rdm1()
        return hf_cpu.dip_moment(mol, cupy.asnumpy(dm), unit, origin, verbose)

    def quad_moment(self, mol=None, dm=None, unit='DebyeAngstrom', origin=None,
                    verbose=logger.NOTE):
        if mol is None: mol = self.mol
        if dm is None: dm = self.make_rdm1()
        return hf_cpu.quad_moment(mol, cupy.asnumpy(dm), unit, origin, verbose)

    def soscf(self):
        return self.newton()

    def remove_soscf(self):
        if hasattr(self, 'undo_soscf'):
            return self.undo_soscf()
        return self

    def analyze(self, verbose=logger.DEBUG, with_meta_lowdin=WITH_META_LOWDIN,
                **kwargs):
        return self.to_cpu().analyze(
            verbose=verbose, with_meta_lowdin=with_meta_lowdin, **kwargs)

    def stability(self, internal=True, external=False, verbose=None, return_status=False, **kwargs):
        from gpu4pyscf.scf.stability import rhf_stability
        return rhf_stability(self, internal, external, verbose, return_status, **kwargs)

    def mulliken_pop(self, mol=None, dm=None, s=None, verbose=logger.DEBUG):
        '''Mulliken population analysis
        '''
        if mol is None: mol = self.mol
        if dm is None: dm = self.make_rdm1()
        if s is None: s = self.get_ovlp(mol)
        return hf_cpu.mulliken_pop(mol, cupy.asnumpy(dm), cupy.asnumpy(s), verbose)

    def reset(self, mol=None):
        if mol is not None:
            self.mol = mol
        self._opt_gpu = {None: None}
        self._opt_jengine = {None: None}
        self._eri = None
        self.scf_summary = {}
        return self

    def dump_chk(self, envs):
        if self.chkfile:
            assert isinstance(envs, dict)
            chkfile.dump_scf(
                self.mol, self.chkfile, envs['e_tot'],
                cupy.asnumpy(envs['mo_energy']), cupy.asnumpy(envs['mo_coeff']),
                cupy.asnumpy(envs['mo_occ']), overwrite_mol=False)

    @pyscf_lib.with_doc(jk.get_jk.__doc__)
    def get_jk(self, mol, dm=None, hermi=1, with_j=True, with_k=True,
               omega=None, lr_factor=None, sr_factor=None):
        if dm is None: dm = self.make_rdm1()
        if omega is None:
            omega = mol.omega
        vhfopt = self._opt_gpu.get(omega)
        if vhfopt is None:
            with mol.with_range_coulomb(omega):
                vhfopt = self._opt_gpu[omega] = jk._VHFOpt(
                    mol, self.direct_scf_tol).build()

        return get_jk(mol, dm, hermi, vhfopt, with_j, with_k,
                      omega, lr_factor, sr_factor)

    @pyscf_lib.with_doc(j_engine.get_j.__doc__)
    def get_j(self, mol, dm, hermi=1, omega=None):
        if omega is None:
            omega = mol.omega
        jopt = self._opt_jengine.get(omega)
        with mol.with_range_coulomb(omega):
            if jopt is None:
                jopt = j_engine._VHFOpt(mol, self.direct_scf_tol).build()
                self._opt_jengine[omega] = jopt
            vj = j_engine.get_j(mol, dm, hermi, jopt)
        if not isinstance(dm, cupy.ndarray):
            vj = vj.get()
        return vj

    @pyscf_lib.with_doc(jk.get_k.__doc__)
    def get_k(self, mol, dm, hermi=1, omega=None, lr_factor=None, sr_factor=None):
        if omega is None:
            omega = mol.omega
        vhfopt = self._opt_gpu.get(omega)
        with mol.with_range_coulomb(omega):
            if vhfopt is None:
                vhfopt = self._opt_gpu[omega] = jk._VHFOpt(
                    mol, self.direct_scf_tol).build()
            vk = jk.get_k(mol, dm, hermi, vhfopt, omega, lr_factor, sr_factor)
        if not isinstance(dm, cupy.ndarray):
            vk = vk.get()
        return vk

    def nuc_grad_method(self):
        return self.Gradients()

    def Gradients(self):
        raise NotImplementedError

    def Hessian(self):
        raise NotImplementedError

    def _transfer_attrs_(self, dst):
        '''This helper function transfers attributes from one SCF object to
        another SCF object. It is invoked by to_ks and to_hf methods.
        '''
        from gpu4pyscf.df.df_jk import _DFHF
        if isinstance(self, _DFHF) and not hasattr(dst, 'with_df'):
            # * Handle DF_SCF instances for to_xxx methods.
            # * Only the molecular SCF methods need to be explicitly converted.
            #   For PBC SCF methods, DF is enabled by default. calling density_fit()
            #   may alter the DF class. Conversion should be avoided here.
            dst = dst.density_fit(auxbasis=self.with_df.auxbasis)
        # Search for all tracked attributes, including those in base classes
        cls_keys = [getattr(cls, '_keys', ()) for cls in dst.__class__.__mro__[:-1]]
        dst_keys = set(dst.__dict__).union(*cls_keys)

        loc_dic = self.__dict__
        keys = set(loc_dic).intersection(dst_keys)
        dst.__dict__.update({k: loc_dic[k] for k in keys})
        dst.converged = False
        return dst

class KohnShamDFT:
    '''
    A mock DFT base class, to be compatible with PySCF
    '''

class RHF(SCF):

    to_gpu = utils.to_gpu
    device = utils.device

    _keys = {'e_disp', 'h1e', 's1e', 'e_mf', 'conv_tol_cpscf', 'disp_with_3body'}

    get_veff = get_veff
    canonicalize = canonicalize

    def check_sanity(self):
        mol = self.mol
        if mol.nelectron != 1 and mol.spin != 0:
            logger.warn(self, 'Invalid number of electrons %d for RHF method.',
                        mol.nelectron)
        mem = get_avail_mem()
        nao = mol.nao
        if nao**2*20*8 > mem:
            logger.warn(self, 'GPU memory may be insufficient for SCF of this system. '
                        'It is recommended to use the scf.LRHF or dft.LRKS class for this system.')
        return SCF.check_sanity(self)

    energy_elec = energy_elec

    def init_guess_by_minao(self, mol=None, high_spin=False):
        return SCF.init_guess_by_minao(self, mol, high_spin=False)

    def init_guess_by_atom(self, mol=None, high_spin=False):
        return SCF.init_guess_by_atom(self, mol, high_spin=False)

    def spin_square(self, mo_coeff=None, s=None):
        '''Spin square and multiplicity of a RHF determinant'''
        return 0, 1

    def Gradients(self):
        from gpu4pyscf.grad import rhf
        return rhf.Gradients(self)

    def density_fit(self, auxbasis=None, with_df=None, only_dfj=False):
        import gpu4pyscf.df.df_jk
        if self.istype('_Solvation'):
            raise RuntimeError(
                'It is recommended to call density_fit() before applying a solvent model. '
                'Calling density_fit() after the solvent model may result in '
                'incorrect nuclear gradients, TDDFT, and other methods.')
        return gpu4pyscf.df.df_jk.density_fit(self, auxbasis, with_df, only_dfj)

    def sfx2c1e(self):
        from gpu4pyscf.x2c.sfx2c1e import sfx2c1e
        return sfx2c1e(self)
    x2c = x2c1e = sfx2c1e

    def newton(self):
        from gpu4pyscf.scf.soscf import newton
        return newton(self)

    def to_cpu(self):
        mf = hf_cpu.RHF(self.mol)
        utils.to_cpu(self, out=mf)
        return mf

    def to_ks(self, xc='HF'):
        '''Convert to RKS object.
        '''
        from gpu4pyscf import dft
        return self._transfer_attrs_(dft.RKS(self.mol, xc=xc))
