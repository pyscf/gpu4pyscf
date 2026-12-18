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

"""Saddle-Safe SCF (SSSCF): First-order molecular SCF solver for RHF/RKS and UHF/UKS.

Combines an ODIIS front-end and Grassmannian secant switching into Geometric
Direct Minimization (GDM) with a bounded MINAO-projected first-order Krylov
curvature screen at stationary points. Because bounded Krylov probing is a
frontier heuristic rather than a full Hessian analysis, call ``mf.stability()``
to check local second-order stability within a chosen perturbation space.
References:
    P. Pulay, J. Comput. Chem. 3, 556 (1982).
    E. Cances and C. Le Bris, Int. J. Quantum Chem. 79, 82 (2000).
    T. Van Voorhis and M. Head-Gordon, Mol. Phys. 100, 1713 (2002).
"""

import math
import numpy as np
import cupy as cp
from pyscf import gto
from pyscf.scf import atom_hf
from gpu4pyscf.lib.cupy_helper import asarray, eigh as gpu_eigh
from gpu4pyscf.scf.ssscf_fast import (
    _HybridSCFBase,
    _build_kick_angles,
    _can_handoff_to_gdm,
    _commit_physical_semicanonical_orbitals,
    _continue_with_gdm,
    _get_unshifted_fock,
    _gram_sinc_rotate_contiguous_gpu,
    _kernel as _shared_hybrid_kernel,
    _preserve_mf_state,
    _refresh_scf_summary_gap,
    _release_owned_diis_buffers,
    _reset_hybrid_diis,
    _restore_mf_state,
    _is_native_replacing_solvent,
    _snapshot_mf_state,
    _validate_integer_occ,
)

__all__ = ['SSSCF', 'ssscf']


def _build_minao_cross_ovlp_cpu(mol):
    """Build two-center cross-overlap ``<AO_mol | AO_ref>`` on CPU.

    Retains up to ``ndocc + 1`` spherical ANO/ECP shells per angular momentum
    ``l = 0..3`` on each atom (valence plus first polarization shell) while
    excluding higher diffuse Rydberg shells. ``intor_cross`` handles both
    spherical and Cartesian molecular AO bases without forming ``S_mol`` on CPU.
    """
    basis_dict = getattr(mol, '_basis', None) or {}

    def _minao_atom_spec(symb, nelec_ecp):
        if hasattr(gto, 'is_ghost_atom') and gto.is_ghost_atom(symb):
            return np.zeros(0, dtype=bool), []
        stdsymb = gto.mole._std_symbol(symb) if hasattr(gto, 'mole') else symb
        try:
            basis_add = gto.basis.load('ano', stdsymb)
        except (KeyError, RuntimeError):
            # Elements beyond Cm (Z > 96) lack a built-in ANO basis in PySCF.
            return None, None
        coreshl = gto.ecp.core_configuration(nelec_ecp, atom_symbol=stdsymb)
        occ_parts = []
        basis_ano = []
        # Group ANO shells by angular momentum sh[0] == l_ang so segmented
        # multi-shell entries (such as Be dual d shells) keep their true l.
        for l_ang in range(min(4, len(coreshl))):
            shells_l = [sh for sh in basis_add if sh[0] == l_ang]
            if not shells_l:
                continue
            ndocc, frac = atom_hf.frac_occ(stdsymb, l_ang)
            if ndocc < coreshl[l_ang]:
                continue
            c_start = int(coreshl[l_ang])
            c_end = int(ndocc) + 1
            col_off = 0
            kept_shells = []
            n_kept = 0
            for sh in shells_l:
                n_c = len(sh[1]) - 1
                lo = max(0, c_start - col_off)
                hi = min(n_c, c_end - col_off)
                if hi > lo:
                    kept_shells.append([l_ang] + [b[:1] + b[1 + lo : 1 + hi] for b in sh[1:]])
                    n_kept += (hi - lo)
                col_off += n_c
            if n_kept > 0:
                degen = l_ang * 2 + 1
                n_docc_keep = min(max(0, int(ndocc) - c_start), n_kept)
                occ_l = [2.0] * n_docc_keep + [float(frac)] * (n_kept - n_docc_keep)
                occ_parts.append(np.repeat(occ_l, degen))
                basis_ano.extend(kept_shells)
        occ_vec = np.hstack(occ_parts) if occ_parts else np.zeros(0, dtype=np.float64)
        # Keep all ndocc + 1 truncated ANO contractions on all-electron atoms
        # (and on ECP atoms that fall back to basis_ano).
        keep_vec = np.ones(len(occ_vec), dtype=bool)

        if nelec_ecp > 0:
            at_bas = basis_dict.get(symb, basis_dict.get(stdsymb))
            if at_bas is None:
                raise KeyError(symb)
            basis4ecp = [[] for _ in range(4)]
            for bas in at_bas:
                l_ang = bas[0]
                if l_ang < 4:
                    basis4ecp[l_ang].append(bas)
            occ4ecp = []
            keep4ecp = []
            ecp_fit_ok = True
            for l_ang in range(4):
                nbas_l = sum(
                    ((len(bas[2]) - 1) if isinstance(bas[1], int) else (len(bas[1]) - 1))
                    for bas in basis4ecp[l_ang]
                )
                ndocc, frac = atom_hf.frac_occ(stdsymb, l_ang)
                ndocc -= coreshl[l_ang]
                need_l = ndocc + (1 if frac > 0 else 0)
                if nbas_l == 0:
                    if need_l > 0:
                        ecp_fit_ok = False
                        break
                    continue
                # Require every non-empty ECP angular shell to accommodate all
                # valence contractions so len(occ4ecp_vec) == atm1.nao_nr()
                # holds identically; otherwise fall back cleanly to basis_ano.
                if ndocc < 0 or need_l > nbas_l:
                    ecp_fit_ok = False
                    break
                # WHY separate occ4ecp_vec vs keep4ecp_vec: occ4ecp_vec (>0 only
                # on ground-state occupied valence shells) is matched 1-to-1
                # against basis_ano occupied shells to test |det(sub_s12)| > 0.1,
                # whereas keep4ecp_vec = min(ndocc + 1, nbas_l) retains the first
                # empty valence shell (e.g., np/nd on heavy s-block or d^10
                # coinage/Pd/Pt ECPs) without pulling in diffuse Rydberg tails.
                occ_l = np.zeros(nbas_l, dtype=np.float64)
                occ_l[:ndocc] = 2.0
                if frac > 0:
                    occ_l[ndocc] = float(frac)
                occ4ecp.append(np.repeat(occ_l, l_ang * 2 + 1))
                keep_l = np.zeros(nbas_l, dtype=bool)
                keep_l[:min(ndocc + 1, nbas_l)] = True
                keep4ecp.append(np.repeat(keep_l, l_ang * 2 + 1))
            if ecp_fit_ok and occ4ecp:
                occ4ecp_vec = np.hstack(occ4ecp)
                keep4ecp_vec = np.hstack(keep4ecp)
                basis4ecp_flat = [b for sub in basis4ecp for b in sub]
                atm1 = gto.Mole()
                atm2 = gto.Mole()
                atom_0 = [[symb, (0.0, 0.0, 0.0)]]
                atm1._atm, atm1._bas, atm1._env = atm1.make_env(atom_0, {symb: basis4ecp_flat}, [])
                atm2._atm, atm2._bas, atm2._env = atm2.make_env(atom_0, {symb: basis_ano}, [])
                atm1.cart = False
                atm2.cart = False
                atm1._built = True
                atm2._built = True
                s12 = gto.intor_cross('int1e_ovlp', atm1, atm2)
                sub_s12 = s12[occ4ecp_vec > 0][:, occ_vec > 0]
                if sub_s12.shape[0] == sub_s12.shape[1] and abs(float(np.linalg.det(sub_s12))) > 0.1:
                    keep_vec = keep4ecp_vec
                    basis_ano = basis4ecp_flat
        return keep_vec, basis_ano

    atms = []
    pmol_bas = {}
    keep_all = []

    spec_cache = {}
    for ia in range(mol.natm):
        symb = mol.atom_symbol(ia)
        if hasattr(gto, 'is_ghost_atom') and gto.is_ghost_atom(symb):
            continue
        nelec_ecp = mol.atom_nelec_core(ia)
        spec_key = (symb, nelec_ecp)
        if spec_key not in spec_cache:
            spec_cache[spec_key] = _minao_atom_spec(symb, nelec_ecp)
        keep_ia, bas_ia = spec_cache[spec_key]
        if keep_ia is None:
            return None
        if len(keep_ia) > 0:
            stdsymb = gto.mole._std_symbol(symb) if hasattr(gto, 'mole') else symb
            tag = f'{stdsymb}{ia}'
            pmol_bas[tag] = bas_ia
            atms.append([tag, mol.atom_coord(ia, unit='B')])
            keep_all.append(keep_ia)

    s21 = None
    if atms:
        pmol = gto.Mole()
        pmol._atm, pmol._bas, pmol._env = pmol.make_env(atms, pmol_bas, [])
        pmol.unit = 'B'
        pmol.cart = False
        pmol._built = True
        s21_raw = gto.mole.intor_cross('int1e_ovlp', mol, pmol)
        keep_flat = np.hstack(keep_all)
        if np.any(keep_flat):
            s21 = np.ascontiguousarray(s21_raw[:, keep_flat], dtype=np.float64)

    return s21


def _build_minao_dual_projector_fast(mol, s1e_gpu, x_orth_gpu, orth_tol=1e-6):
    """Construct the $S$-orthonormal dual projector $Q_{\\text{minao}}$ on GPU
    using precomputed `x_orth_gpu` (`x_orth^H S x_orth = I`) and sparse CPU
    cross-overlap `S_21`, avoiding `O(N_ao^3)` CPU `init_guess_by_minao(mol)`.
    """
    s21_np = _build_minao_cross_ovlp_cpu(mol)
    if s21_np is None or s21_np.shape[1] == 0:
        return None
    # Preserve complex dtype on x_orth_gpu and diagonalize the smaller Gram side.
    s21_gpu = asarray(s21_np)
    if cp.iscomplexobj(x_orth_gpu) or cp.iscomplexobj(s1e_gpu):
        x_use = x_orth_gpu.astype(cp.complex128, copy=False)
        s_use = s1e_gpu.astype(cp.complex128, copy=False)
        s21_gpu = s21_gpu.astype(cp.complex128, copy=False)
        g_dt = np.complex128
    else:
        x_use = x_orth_gpu
        s_use = s1e_gpu
        g_dt = np.float64
    a_mat = x_use.conj().T @ s21_gpu
    nmo = int(a_mat.shape[0])
    if nmo <= int(a_mat.shape[1]):
        gram_np = np.asarray(cp.asnumpy(a_mat @ a_mat.conj().T), dtype=g_dt)
        evals_np, evecs_np = np.linalg.eigh(0.5 * (gram_np + gram_np.conj().T))
        keep = evals_np > orth_tol
        if not np.any(keep):
            raise ValueError('MINAO reference projection has zero overlap with the active MO basis.')
        if int(np.sum(keep)) == nmo:
            # When the reference spans the full active MO space, weights equal 1 everywhere.
            return None
        u_orth = asarray(np.ascontiguousarray(evecs_np[:, keep]))
    else:
        gram_np = np.asarray(cp.asnumpy(a_mat.conj().T @ a_mat), dtype=g_dt)
        evals_np, evecs_np = np.linalg.eigh(0.5 * (gram_np + gram_np.conj().T))
        keep = evals_np > orth_tol
        if not np.any(keep):
            raise ValueError('MINAO reference projection has zero overlap with the active MO basis.')
        if int(np.sum(keep)) == nmo:
            return None
        inv_sqrt_w = asarray(np.ascontiguousarray(evecs_np[:, keep] / np.sqrt(evals_np[keep])))
        u_orth = a_mat @ inv_sqrt_w
    return s_use @ (x_use @ u_orth)


def _gram_sinc_rotate_channel_gpu(c_gpu, nocc, x_vo_gpu):
    """Exact S-orthogonal unitary MO rotation via shared Gram-sinc helper."""
    return _gram_sinc_rotate_contiguous_gpu(c_gpu, nocc, x_vo_gpu)


def _semicanonicalize_spin_list(mo_list, fock_list, noccs):
    """Diagonalize ``(occ, occ)`` and ``(vir, vir)`` Fock blocks per spin channel."""
    n_spin = len(mo_list)
    mo_semi_list = []
    mo_e_np_list = []

    for s in range(n_spin):
        c = mo_list[s]
        fk = fock_list[s]
        nmo = int(c.shape[1])
        nocc = noccs[s]

        parts_c = []
        parts_e = []
        if nocc > 0:
            co = c[:, :nocc]
            foo = co.conj().T @ (fk @ co)
            eo_gpu, uo_gpu = gpu_eigh(foo)
            parts_c.append(co @ uo_gpu)
            parts_e.append(np.asarray(cp.asnumpy(eo_gpu), dtype=np.float64))
        if nocc < nmo:
            cv = c[:, nocc:]
            fvv = cv.conj().T @ (fk @ cv)
            ev_gpu, uv_gpu = gpu_eigh(fvv)
            parts_c.append(cv @ uv_gpu)
            parts_e.append(np.asarray(cp.asnumpy(ev_gpu), dtype=np.float64))

        c_semi = parts_c[0] if len(parts_c) == 1 else cp.concatenate(parts_c, axis=1)
        e_semi_np = np.concatenate(parts_e) if parts_e else np.zeros(0, dtype=np.float64)

        mo_semi_list.append(c_semi)
        mo_e_np_list.append(e_semi_np)

    return mo_semi_list, mo_e_np_list


def _orbital_grad_host(mo_list, noccs, fock_list, is_cplx=False):
    """Compute Riemannian Grassmannian gradient on GPU via 2D GEMM and return
    a packed 1D float64 host vector of length sum_s nocc_s * nvir_s (x2 if complex)."""
    n_spin = len(mo_list)
    sc = 2.0 * np.sqrt(2.0 / n_spin)
    parts = []
    for s in range(n_spin):
        c = mo_list[s]
        nmo = int(c.shape[1])
        nocc = noccs[s]
        if nocc == 0 or nocc == nmo:
            continue
        f_vo = c[:, nocc:].conj().T @ (fock_list[s] @ c[:, :nocc])
        f_vo_np = cp.asnumpy(f_vo)
        if is_cplx:
            parts.append((sc * f_vo_np.real).ravel())
            parts.append((sc * f_vo_np.imag).ravel())
        else:
            parts.append((sc * np.asarray(f_vo_np, dtype=np.float64)).ravel())
    return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float64)


def _rotate_spin_list_gpu(mo_list, noccs, v_np, is_cplx=False):
    n_spin = len(mo_list)
    inv_sqrt_f = 1.0 / np.sqrt(2.0 / n_spin)
    out_list = []
    offset = 0
    for s in range(n_spin):
        c = mo_list[s]
        nmo = int(c.shape[1])
        nocc_s = noccs[s]
        nvir_s = nmo - nocc_s
        n_pairs = nocc_s * nvir_s
        if n_pairs == 0:
            out_list.append(c.copy())
            continue
        if is_cplx:
            v_re = v_np[offset : offset + n_pairs]
            v_im = v_np[offset + n_pairs : offset + 2 * n_pairs]
            offset += 2 * n_pairs
            x_vo_np = np.ascontiguousarray(((v_re + 1j * v_im) * inv_sqrt_f).reshape((nvir_s, nocc_s)))
        else:
            v_re = v_np[offset : offset + n_pairs]
            offset += n_pairs
            x_vo_np = np.ascontiguousarray((v_re * inv_sqrt_f).reshape((nvir_s, nocc_s)))
        out_list.append(_gram_sinc_rotate_channel_gpu(c, nocc_s, asarray(x_vo_np)))
    return out_list


def _spin_list_to_mf_coeff(mo_list, is_restricted):
    if is_restricted:
        return mo_list[0]
    return cp.concatenate([mo_list[0][None, ...], mo_list[1][None, ...]], axis=0)



def _build_spatial_multipole_weights_cpu(mol):
    """Build principal-frame atomic dipole weights ``w_ao`` from nuclear coordinates.

    Combining the two leading right singular vectors ``vt[0] + 0.5 * vt[1]``
    aligns the axis to the molecular geometry and breaks principal-axis symmetry.
    """
    coords = np.asarray(mol.atom_coords(), dtype=np.float64)
    rc = coords - coords.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(rc, full_matrices=False)
    u = vt[0] + 0.5 * vt[1] if vt.shape[0] >= 2 else vt[0]
    p1 = rc @ u
    m1 = float(np.max(np.abs(p1)))
    if m1 > 1e-12:
        p1 = p1 / m1
    w_ao = np.zeros(mol.nao, dtype=np.float64)
    for ia, (_, _, a0, a1) in enumerate(mol.aoslice_by_atom()):
        w_ao[a0:a1] = p1[ia]
    return w_ao


def _build_valence_weights_and_seed_host(
    mol,
    mo_semi_list,
    mo_e_np_list,
    noccs,
    s1e_gpu,
    q_minao_gpu,
    bg_floor,
    *,
    is_cplx=False,
    return_extra_seeds=False,
):
    """Build Koopmans diagonal, MINAO valence weights, and full-space probe seed.

    Uses ``W_pre_ai / max(h_ai, 0.03)^2`` amplitudes weighted by spatial
    multipole signs across all occupied-virtual pairs so low-gap localized
    instabilities are not masked by spectator pairs while diffuse continuum
    modes are damped.
    """
    n_spin = len(mo_semi_list)
    hdiag_blocks, w_val_blocks, w_pre_blocks, seed_blocks = [], [], [], []
    orth_blocks = []
    w_ao = _build_spatial_multipole_weights_cpu(mol)
    w_ao_gpu = asarray(w_ao)

    for s in range(n_spin):
        c = mo_semi_list[s]
        nmo = int(c.shape[1])
        nocc = noccs[s]
        nvir = nmo - nocc
        if nocc == 0 or nvir == 0:
            continue
        me_s = mo_e_np_list[s]
        hd_flat = (2.0 * (me_s[nocc:][:, None] - me_s[:nocc][None, :])).ravel()

        if q_minao_gpu is not None:
            q_cast = q_minao_gpu.astype(c.dtype, copy=False) if cp.iscomplexobj(c) else q_minao_gpu
            proj = q_cast.conj().T @ c
            p2_gpu = (
                cp.sum(proj.real * proj.real + proj.imag * proj.imag, axis=0)
                if cp.iscomplexobj(proj)
                else cp.sum(proj * proj, axis=0)
            )
            del proj
            p2_np = cp.asnumpy(p2_gpu)
            w_orb = np.clip(np.asarray(p2_np, dtype=np.float64), 0.0, 1.0)
            W_s = (w_orb[nocc:][:, None] * w_orb[:nocc][None, :]).ravel()
            W_pre_s = bg_floor + (1.0 - bg_floor) * W_s
        else:
            W_s = np.ones_like(hd_flat)
            W_pre_s = np.ones_like(hd_flat)

        c_o = c[:, :nocc]
        c_v = c[:, nocc:]
        sc_o = s1e_gpu @ c_o
        sc_v = s1e_gpu @ c_v
        wc_o = w_ao_gpu[:, None] * c_o
        wc_v = w_ao_gpu[:, None] * c_v
        m_raw = 0.5 * cp.asnumpy(sc_v.conj().T @ wc_o + wc_v.conj().T @ sc_o)

        alt_parity = np.where(
            ((np.arange(nvir)[:, None] + np.arange(nocc)[None, :]) % 2) == 0,
            1.0,
            -1.0,
        ).ravel()
        # When spatial dipole couplings vanish (such as homonuclear dimers with
        # zero dipole moment), fall back to an AO cumulative-sum operator.
        m_abs_check = np.abs(m_raw).ravel() if is_cplx else np.abs(m_raw.real).ravel()
        if np.any(m_abs_check <= 1e-12):
            nao_c = int(c.shape[0])
            w_fb = 1.0 + cp.arange(1, nao_c + 1, dtype=cp.float64) / float(nao_c + 1)
            co_s = c[:, :nocc]
            wx_fb = w_fb[:, None] * co_s
            cs_fb = cp.cumsum(wx_fb, axis=0)
            t_sk = w_fb[:, None] * ((cs_fb[-1:, :] - cs_fb) - (cs_fb - wx_fb))
            m_fb = np.asarray(
                cp.asnumpy(c[:, nocc:].conj().T @ t_sk).ravel(),
                dtype=(np.complex128 if is_cplx else np.float64),
            )
            del t_sk, cs_fb
            fb_abs = np.abs(m_fb)
            if np.any(fb_abs <= 1e-14):
                m_fb2 = np.asarray(
                    cp.asnumpy(c[:, nocc:].conj().T @ wx_fb).ravel(),
                    dtype=(np.complex128 if is_cplx else np.float64),
                )
                m_fb = np.where(fb_abs > 1e-14, m_fb, m_fb2)
                fb_abs = np.abs(m_fb)
            del wx_fb, w_fb
            # Keep fallback signs directly from the AO operator without alternating
            # index parity so degenerate virtual swaps preserve spin parity.
            if is_cplx:
                fallback_ph = np.where(fb_abs > 1e-14, m_fb / np.where(fb_abs > 1e-14, fb_abs, 1.0), 1.0 + 0.0j)
            else:
                fallback_ph = np.where(m_fb < 0.0, -1.0, 1.0)
        else:
            fallback_ph = alt_parity.astype(np.complex128) if is_cplx else alt_parity
        # Mildly modulate degenerate orbital pairs without flipping multipole signs.
        phi_mod = 1.0 + 0.10 * np.cos(1.618033988749895 * np.arange(hd_flat.size, dtype=np.float64))
        amp_s = (phi_mod * W_pre_s) / (np.maximum(hd_flat, 0.03) ** 2)
        spin_w = (-1.0) ** s

        if is_cplx:
            # Use the unit complex phase M_ai / |M_ai| to preserve orbital phase covariance.
            m_cplx = np.asarray(m_raw, dtype=np.complex128).ravel()
            m_abs = np.abs(m_cplx)
            signs_cplx = np.where(
                m_abs > 1e-12,
                m_cplx / np.where(m_abs > 1e-12, m_abs, 1.0),
                fallback_ph,
            )
            v_c = (spin_w * signs_cplx) * amp_s
            hdiag_blocks.extend([hd_flat, hd_flat])
            w_val_blocks.extend([W_s, W_s])
            w_pre_blocks.extend([W_pre_s, W_pre_s])
            seed_blocks.extend([v_c.real, v_c.imag])
            if return_extra_seeds:
                v_orth_c = (signs_cplx * alt_parity) * amp_s
                orth_blocks.extend([v_orth_c.real, v_orth_c.imag])
        else:
            m_elem = np.asarray(m_raw.real, dtype=np.float64).ravel()
            signs_base = np.where(m_elem > 1e-12, 1.0, np.where(m_elem < -1e-12, -1.0, fallback_ph))
            v_s = (spin_w * signs_base) * amp_s
            hdiag_blocks.append(hd_flat)
            w_val_blocks.append(W_s)
            w_pre_blocks.append(W_pre_s)
            seed_blocks.append(v_s)
            if return_extra_seeds:
                # Unified complementary seed: spin weight +1.0 across all channels
                # with opposite spatial parity on the same continuous amplitude.
                v_orth_s = (signs_base * alt_parity) * amp_s
                orth_blocks.append(v_orth_s)

    if not hdiag_blocks:
        z = np.zeros(0, dtype=np.float64)
        if return_extra_seeds:
            return z, z, z, z, None
        return z, z, z, z

    v_seed = np.concatenate(seed_blocks)
    vn = float(np.linalg.norm(v_seed))
    if vn > 1e-14:
        v_seed = v_seed / vn
    if not return_extra_seeds:
        return (
            np.concatenate(hdiag_blocks),
            np.concatenate(w_val_blocks),
            np.concatenate(w_pre_blocks),
            v_seed,
        )

    v_orth_2 = None
    if orth_blocks:
        vo_cat = np.concatenate(orth_blocks)
        vo_cat = vo_cat - float(np.dot(v_seed, vo_cat)) * v_seed
        vo_cat = vo_cat - float(np.dot(v_seed, vo_cat)) * v_seed
        von = float(np.linalg.norm(vo_cat))
        if von > 1e-12:
            v_orth_2 = vo_cat / von
    return (
        np.concatenate(hdiag_blocks),
        np.concatenate(w_val_blocks),
        np.concatenate(w_pre_blocks),
        v_seed,
        v_orth_2,
    )


def _imag_quadrature_seed(v_packed, noccs, nmo):
    """Multiply each complex channel's packed (Re, Im) vector by i -> (-Im, Re),
    yielding an exactly orthogonal imaginary-rotation partner in R^{2N}."""
    out = np.empty_like(v_packed)
    offset = 0
    for nocc_s in noccs:
        n_pairs = nocc_s * (nmo - nocc_s)
        if n_pairs == 0:
            continue
        v_re = v_packed[offset : offset + n_pairs]
        v_im = v_packed[offset + n_pairs : offset + 2 * n_pairs]
        out[offset : offset + n_pairs] = -v_im
        out[offset + n_pairs : offset + 2 * n_pairs] = v_re
        offset += 2 * n_pairs
    return out


def _stationary_first_order_probe_fast(
    mf,
    mo_coeff,
    occ_np,
    h1e,
    s1e,
    q_minao_gpu,
    fock_curr,
    *,
    max_probe_evals=8,
    min_probe_evals=1,
    truncated_by_cycle_budget=False,
    tau_pos_ha=0.020,
    eig_stationary_tol=-1.5e-4,
    bg_floor=0.02,
    eps=1.0e-3,
):
    """Stationary preconditioned Krylov curvature probe using standard
    first-order ``mf.get_veff`` evaluations only.

    Uses the valence-weighted exciton-shifted Schur-complement early-exit
    ``theta_0 - 2.5 * sum(r^2 / h_eff) > tau_pos_ha`` when
    ``min(h_eff) > 1e-12`` (factor 2.5 accounts for off-diagonal 2e
    couplings in H_perp), with Davidson expansion floored by ``tau_pos_ha``.
    """
    is_restricted = not mf.istype('UHF')
    if is_restricted:
        mo_list = [cp.asarray(mo_coeff).copy()]
        fock_list = [cp.asarray(fock_curr)]
        occ_2d = occ_np[None, :]
        noccs = [int(np.sum(occ_np > 0.5))]
    else:
        mo_list = [cp.asarray(mo_coeff[0]).copy(), cp.asarray(mo_coeff[1]).copy()]
        fock_list = [cp.asarray(fock_curr[0]), cp.asarray(fock_curr[1])]
        occ_2d = occ_np
        noccs = [int(np.sum(occ_np[0] > 0.5)), int(np.sum(occ_np[1] > 0.5))]

    nmo = int(mo_list[0].shape[1])
    is_cplx = any(cp.iscomplexobj(m) for m in mo_list) or any(cp.iscomplexobj(f) for f in fock_list)

    if max_probe_evals <= 0:
        # Signal an unperformed screen via NaN theta_0 rather than 1.0 so callers
        # with probe_saddle=True never mistake zero probe budget for a passed check.
        return False, float('nan'), mo_list, None, None, 0.0, 0, is_cplx

    for s_i, nocc_s in enumerate(noccs):
        if np.any(occ_2d[s_i, :nocc_s] <= 0.5):
            raise ValueError('SSSCF stationary probe requires occupied orbitals in leading columns')

    mo_semi_list, mo_e_np_list = _semicanonicalize_spin_list(mo_list, fock_list, noccs)
    mo_list = None

    if sum(nocc_s * (nmo - nocc_s) for nocc_s in noccs) == 0:
        return False, 1.0, mo_semi_list, mo_e_np_list, None, 0.0, 0, is_cplx

    if is_restricted:
        mo_occ_ord = asarray(np.array([2.0] * noccs[0] + [0.0] * (nmo - noccs[0]), dtype=np.float64))
    else:
        occ_ord_np = np.zeros((2, nmo), dtype=np.float64)
        occ_ord_np[0, : noccs[0]] = 1.0
        occ_ord_np[1, : noccs[1]] = 1.0
        mo_occ_ord = asarray(occ_ord_np)

    g0_np = _orbital_grad_host(mo_semi_list, noccs, fock_list, is_cplx=is_cplx)
    if g0_np.size == 0:
        return False, 1.0, mo_semi_list, mo_e_np_list, None, 0.0, 0, is_cplx

    hdiag, W_val, _, v_seed, v_orth_2 = _build_valence_weights_and_seed_host(
        mf.mol,
        mo_semi_list,
        mo_e_np_list,
        noccs,
        s1e,
        q_minao_gpu,
        bg_floor=bg_floor,
        is_cplx=is_cplx,
        return_extra_seeds=True,
    )
    if v_seed.size == 0 or float(np.linalg.norm(v_seed)) < 1e-14:
        return False, float('nan'), mo_semi_list, mo_e_np_list, None, 0.0, 0, is_cplx

    n_evals = 0

    def _eval_hv(v_u_np, step_eps=eps):
        nonlocal n_evals
        mo_p_list = _rotate_spin_list_gpu(mo_semi_list, noccs, step_eps * v_u_np, is_cplx=is_cplx)
        mo_p = _spin_list_to_mf_coeff(mo_p_list, is_restricted)
        # View into packed mo_p so separate per-spin copies are freed before get_veff.
        mo_p_list = [mo_p] if is_restricted else [mo_p[0], mo_p[1]]
        dm_p_tagged = mf.make_rdm1(mo_p, mo_occ_ord)
        with _preserve_mf_state(mf):
            vhf_p = mf.get_veff(mf.mol, dm_p_tagged)
            dm_p = asarray(dm_p_tagged)
            fk_p = mf.get_fock(h1e, s1e, vhf_p, dm_p)
        n_evals += 1
        fk_p_list = [fk_p] if is_restricted else [fk_p[0], fk_p[1]]
        gp_np = _orbital_grad_host(mo_p_list, noccs, fk_p_list, is_cplx=is_cplx)
        return (gp_np - g0_np) / step_eps

    dim = int(g0_np.size)
    min_evals_eff = min(max(1, int(min_probe_evals)), dim)
    if max_probe_evals < min_evals_eff:
        return False, float('nan'), mo_semi_list, mo_e_np_list, None, 0.0, 0, is_cplx
    # For complex orbitals, cover both v_seed and its orthogonal quadrature
    # direction i*v_seed before allowing early-exit so global/orbital U(1)
    # phase rotations leave stationary screening invariant.
    min_early_evals = (
        max(min_evals_eff, 2) if (is_cplx and dim >= 2 and max_probe_evals >= 2) else min_evals_eff
    )

    V_list, HV_list = [v_seed], []
    pending_orth = []
    if is_cplx:
        pending_orth.append(_imag_quadrature_seed(v_seed, noccs, nmo))
    if v_orth_2 is not None:
        pending_orth.append(v_orth_2)
        if is_cplx:
            pending_orth.append(_imag_quadrature_seed(v_orth_2, noccs, nmo))
    basis_order = np.argsort(hdiag, kind='mergesort')
    basis_cursor = [0]

    def _pop_orthogonal_seed(allow_basis_completion=False):
        while pending_orth:
            u = pending_orth.pop(0).copy()
            for vj in V_list:
                u = u - float(np.dot(vj, u)) * vj
            for vj in V_list:
                u = u - float(np.dot(vj, u)) * vj
            un = float(np.linalg.norm(u))
            if un >= 1e-12:
                return u / un
        if allow_basis_completion and len(V_list) < dim:
            while basis_cursor[0] < dim:
                idx_b = int(basis_order[basis_cursor[0]])
                basis_cursor[0] += 1
                u = np.zeros(dim, dtype=np.float64)
                u[idx_b] = 1.0
                for vj in V_list:
                    u = u - float(np.dot(vj, u)) * vj
                for vj in V_list:
                    u = u - float(np.dot(vj, u)) * vj
                un = float(np.linalg.norm(u))
                if un >= 1e-12:
                    return u / un
        return None

    theta_0 = 1.0
    v_ritz = v_seed
    screen_resolved = False
    cd_win = 6.0 * abs(float(eps))
    cd_lo = eig_stationary_tol - cd_win
    cd_hi = eig_stationary_tol + cd_win

    for step_idx in range(max_probe_evals):
        HV_list.append(_eval_hv(V_list[-1]))
        V_mat = np.stack(V_list, axis=1)
        HV_mat = np.stack(HV_list, axis=1)
        T_sub = 0.5 * (V_mat.T @ HV_mat + HV_mat.T @ V_mat)
        evals_sub, evecs_sub = np.linalg.eigh(T_sub)

        theta_0 = float(evals_sub[0])
        y0 = evecs_sub[:, 0]
        v_ritz = V_mat @ y0
        if v_ritz.size > 0:
            idx_max = int(np.argmax(np.abs(v_ritz)))
            if v_ritz[idx_max] < 0.0:
                y0 = -y0
                v_ritz = -v_ritz
        vn = float(np.linalg.norm(v_ritz))
        if vn > 1e-14:
            v_ritz = v_ritz / vn
        r = (HV_mat @ y0) - theta_0 * v_ritz

        # Shift the Koopmans diagonal by the valence-weighted exciton binding
        # observed along v_ritz without over-shifting diffuse Rydberg pairs.
        emp_shift = max(float(np.dot(v_ritz * v_ritz, hdiag)) - theta_0, 0.0)
        h_eff = hdiag - emp_shift * W_val
        # Once theta_0 lies below the O(eps) forward-difference bias band cd_lo,
        # v_ritz is already a certified negative-curvature direction.
        if (step_idx + 1) >= min_early_evals and theta_0 < cd_lo:
            screen_resolved = True
            break
        # Estimate a perturbative Schur lower bound on the minimum eigenvalue;
        # features narrower than step ``eps`` require lowering ``probe_eps``.
        if (step_idx + 1) >= min_early_evals and float(np.min(h_eff)) > 1e-12:
            pt2 = float(np.sum((r * r) / h_eff))
            early_stable = bool((theta_0 - 2.5 * pt2) > tau_pos_ha)
        else:
            early_stable = False

        if early_stable:
            if float(np.linalg.norm(r)) < 1e-12 and step_idx < max_probe_evals - 1:
                u_def = _pop_orthogonal_seed(allow_basis_completion=False)
                if u_def is not None:
                    V_list.append(u_def)
                    continue
            screen_resolved = True
            break

        next_cd_evals = min(len(V_list) + 1, 2 * max(1, int(np.sum(evals_sub <= cd_hi))))
        if (
            (step_idx + 1) >= min_early_evals
            and cd_lo <= theta_0 <= cd_hi
            and (n_evals + 1 + next_cd_evals) > max_probe_evals
        ):
            break
        if step_idx == max_probe_evals - 1:
            break

        # For complex orbitals, include i*v_seed as the second basis vector so
        # span{v_seed, i*v_seed} is covariant under orbital phase rotations.
        if is_cplx and step_idx == 0 and pending_orth:
            u_im = _pop_orthogonal_seed(allow_basis_completion=False)
            if u_im is not None:
                V_list.append(u_im)
                continue

        denom = np.maximum(h_eff, max(float(tau_pos_ha), 1e-12))
        t_vec = -r / denom
        for vj in V_list:
            t_vec = t_vec - float(np.dot(vj, t_vec)) * vj
        for vj in V_list:
            t_vec = t_vec - float(np.dot(vj, t_vec)) * vj
        tn = float(np.linalg.norm(t_vec))
        if tn < 1e-12:
            need_more_depth = len(V_list) < min_early_evals
            if need_more_depth or theta_0 >= cd_lo:
                u_next = _pop_orthogonal_seed(allow_basis_completion=need_more_depth)
                if u_next is not None:
                    V_list.append(u_next)
                    continue
            if len(V_list) >= min_evals_eff:
                screen_resolved = True
            break
        V_list.append(t_vec / tn)

    # Cancel O(eps) asymmetric third-derivative bias on [cd_lo, cd_hi].
    # Reuse stored forward HV_list[j] on the full Krylov basis whenever
    # rem_evals >= k_sub; otherwise refine band Ritz roots and mark
    # cd_unverified=True only if an actually NEGATIVE forward root
    # (ev_j < eig_stationary_tol) cannot be checked (avoiding false rejections
    # on true TM/f-block minima entering [0, cd_hi] near the end of budget).
    cd_unverified = False
    cd_confirmed_unstable = False
    if cd_lo <= theta_0 <= cd_hi:
        best_theta = float('inf')
        best_v = v_ritz
        cd_V, cd_HV = [], []
        k_sub = len(V_list)
        band_mask = evals_sub <= cd_hi
        use_basis_cd = (max_probe_evals - n_evals) >= k_sub
        if use_basis_cd:
            band_w = np.sum(evecs_sub[:, band_mask] ** 2, axis=1) if np.any(band_mask) else np.ones(k_sub)
            cd_order = [int(bj) for bj in np.argsort(-band_w, kind='mergesort')]
        else:
            cd_order = [int(rj) for rj in range(len(evals_sub)) if float(evals_sub[rj]) <= cd_hi]
        for idx_cd in cd_order:
            if use_basis_cd:
                vj = V_list[idx_cd]
                hv_cd_j = 0.5 * (HV_list[idx_cd] + _eval_hv(vj, step_eps=-eps))
            else:
                ev_j = float(evals_sub[idx_cd])
                vj = V_mat @ evecs_sub[:, idx_cd]
                if vj.size > 0 and vj[int(np.argmax(np.abs(vj)))] < 0.0:
                    vj = -vj
                vnj = float(np.linalg.norm(vj))
                if vnj > 1e-14:
                    vj = vj / vnj
                if k_sub == 1 and idx_cd == 0 and n_evals + 1 <= max_probe_evals:
                    sgn0 = 1.0 if float(np.dot(vj, V_list[0])) >= 0.0 else -1.0
                    hv_cd_j = 0.5 * (sgn0 * HV_list[0] + _eval_hv(vj, step_eps=-sgn0 * eps))
                elif n_evals + 2 <= max_probe_evals:
                    hv_cd_j = 0.5 * (_eval_hv(vj, step_eps=+eps) + _eval_hv(vj, step_eps=-eps))
                else:
                    if ev_j < eig_stationary_tol:
                        cd_unverified = True
                    break
            cd_V.append(vj)
            cd_HV.append(hv_cd_j)
            if len(cd_V) == 1:
                th_sub = float(np.dot(vj, hv_cd_j))
                v_sub = vj
            else:
                C_cd = np.column_stack(cd_V)
                HC_cd = np.column_stack(cd_HV)
                T_cd = C_cd.T @ HC_cd
                T_cd = 0.5 * (T_cd + T_cd.T)
                ev_cd, evec_cd = np.linalg.eigh(T_cd)
                th_sub = float(ev_cd[0])
                v_sub = C_cd @ evec_cd[:, 0]
                vsn = float(np.linalg.norm(v_sub))
                if vsn > 1e-14:
                    v_sub = v_sub / vsn
            if th_sub < best_theta:
                best_theta = th_sub
                best_v = v_sub
            if th_sub < eig_stationary_tol:
                cd_confirmed_unstable = True
                break
        if cd_unverified and (not cd_confirmed_unstable):
            # Do not trust an unverified one-sided Ritz value inside [cd_lo, cd_hi]
            # if the evaluation budget ended before central-difference confirmation.
            return False, float('nan'), mo_semi_list, mo_e_np_list, None, 0.0, n_evals, is_cplx
        if np.isfinite(best_theta):
            theta_0 = best_theta
            v_ritz = best_v

    unstable = bool(theta_0 < eig_stationary_tol)
    if (
        (not unstable)
        and (
            (not screen_resolved) and (truncated_by_cycle_budget or len(V_list) < min_evals_eff)
        )
    ):
        return False, float('nan'), mo_semi_list, mo_e_np_list, None, 0.0, n_evals, is_cplx

    slope_0 = float(np.dot(g0_np, v_ritz)) if unstable else 0.0
    return unstable, theta_0, mo_semi_list, mo_e_np_list, (v_ritz if unstable else None), slope_0, n_evals, is_cplx


def _kernel(
    mf,
    dm0,
    *,
    probe_saddle=True,
    max_probe_evals=8,
    min_probe_evals=1,
    tau_pos_ha=0.020,
    eig_stationary_tol=-1.5e-4,
    bg_floor=0.02,
    probe_eps=None,
    **hybrid_kwargs,
):
    if probe_saddle:
        if int(min_probe_evals) < 1:
            raise ValueError(f'min_probe_evals must be >= 1 when probe_saddle=True, got {min_probe_evals}')
        if int(max_probe_evals) > 0 and int(max_probe_evals) < int(min_probe_evals):
            raise ValueError(
                f'max_probe_evals ({max_probe_evals}) must be >= min_probe_evals ({min_probe_evals}) '
                'when probe_saddle=True'
            )
        bg_f = float(bg_floor)
        if (not math.isfinite(bg_f)) or bg_f <= 0.0 or bg_f > 1.0:
            raise ValueError(f'bg_floor must be finite and in (0, 1], got {bg_floor}')
        if probe_eps is not None:
            pe_f = float(probe_eps)
            if (not math.isfinite(pe_f)) or pe_f <= 0.0:
                raise ValueError(f'probe_eps must be finite and > 0, got {probe_eps}')

    def _guard_factory(ctx, state):
        mol = ctx['mol']
        h1e = ctx['h1e']
        s1e = ctx['s1e']
        x_orth = ctx['x_orth']
        max_cycle = ctx['max_cycle']
        conv_tol = ctx['conv_tol']
        grad_tol = ctx['grad_tol']
        kick_angle = ctx['kick_angle']
        dump_chk = ctx['dump_chk']
        diis_obj = ctx['diis_obj']
        owned_diis = ctx['owned_diis']
        log = ctx['log']
        cput0 = ctx['cput0']
        is_restricted = not mf.istype('UHF')

        # Build the MINAO dual projector lazily on the first stationary probe.
        q_minao_gpu = None
        q_minao_built = False
        stat_probes_run = 0
        total_probe_evals = 0
        escapes_done = 0

        def _stationary_kick_and_handoff(
            kick_entry, mo_e_np_list, v_unit_np, slope_0, theta_0, is_cplx,
        ):
            mo_semi_list = kick_entry.pop('mo_semi_list')
            on_step_verdict = kick_entry.pop('on_step_verdict', None)
            kick_entry.clear()
            # Check remaining max_cycle budget before modifying the stationary state.
            rem = max_cycle - (state['diis_cycles'] + state['gdm_cycles'])
            if rem <= 0:
                log.warn(
                    'SSSCF detected negative stationary curvature (theta_0=%.4g) '
                    'with no remaining max_cycle budget; preserving stationary state '
                    'and marking unconverged.',
                    theta_0,
                )
                if on_step_verdict is not None:
                    on_step_verdict(False)
                return 'escape_failed', None

            e_saddle = state['e_tot']
            copy_arr = not _is_native_replacing_solvent(mf)
            pre_snap = _snapshot_mf_state(mf, copy_arrays=copy_arr)
            occ_np = state['occ_np']
            noccs = [int(np.sum(occ_np > 0.5))] if is_restricted else [int(np.sum(occ_np[0] > 0.5)), int(np.sum(occ_np[1] > 0.5))]
            nmo = int(mo_semi_list[0].shape[1])

            if is_restricted:
                occ_ord_np = np.array([2.0] * noccs[0] + [0.0] * (nmo - noccs[0]), dtype=np.float64)
                mo_e_semi = asarray(mo_e_np_list[0])
            else:
                occ_ord_np = np.zeros((2, nmo), dtype=np.float64)
                occ_ord_np[0, : noccs[0]] = 1.0
                occ_ord_np[1, : noccs[1]] = 1.0
                mo_e_semi = asarray(np.stack(mo_e_np_list, axis=0))
            mo_occ_ord = asarray(occ_ord_np)

            init_sgn = -1.0 if slope_0 > 0.0 else 1.0
            trial_angles = _build_kick_angles(kick_angle, at_stationary=True, init_sgn=init_sgn)

            best_mo = best_dm = best_vhf = best_snap = None
            mo_t_list = mo_t = dm_t_tagged = vhf_t = dm_t = None
            best_e_k = float(e_saddle)
            try:
                for ang in trial_angles:
                    mo_t_list = _rotate_spin_list_gpu(mo_semi_list, noccs, ang * v_unit_np, is_cplx=is_cplx)
                    mo_t = _spin_list_to_mf_coeff(mo_t_list, is_restricted)
                    mo_t_list = None
                    dm_t_tagged = mf.make_rdm1(mo_t, mo_occ_ord)
                    vhf_t = mf.get_veff(mol, dm_t_tagged)
                    dm_t = asarray(dm_t_tagged)
                    dm_t_tagged = None
                    e_t = float(mf.energy_tot(dm_t, h1e, vhf_t))
                    if e_t < best_e_k:
                        best_mo, best_dm, best_vhf, best_e_k = mo_t, dm_t, vhf_t, e_t
                        best_snap = _snapshot_mf_state(mf, copy_arrays=copy_arr)
                        break
                    mo_t = vhf_t = dm_t = None
            except Exception:
                mo_t_list = mo_t = dm_t_tagged = vhf_t = dm_t = None
                _restore_mf_state(mf, pre_snap)
                raise

            _restore_mf_state(mf, pre_snap)
            if best_snap is None or best_e_k >= e_saddle:
                log.warn(
                    'SSSCF detected negative stationary curvature (theta_0=%.4g) '
                    'but line search found no energy descent; marking unconverged.',
                    theta_0,
                )
                if on_step_verdict is not None:
                    on_step_verdict(False)
                return 'escape_failed', None

            if on_step_verdict is not None:
                on_step_verdict(False)
            _restore_mf_state(mf, best_snap)
            try:
                fk_kick = _get_unshifted_fock(mf, h1e, s1e, best_vhf, best_dm)
            except Exception:
                _restore_mf_state(mf, pre_snap)
                raise
            log.info(
                'SSSCF stationary curvature probe escaped saddle (theta_0=%.4g, dE_kick=%.3e Ha)',
                theta_0,
                best_e_k - e_saddle,
            )

            if not _can_handoff_to_gdm(occ_ord_np):
                fk_kick_list = [fk_kick] if is_restricted else [fk_kick[0], fk_kick[1]]
                bm_list = [best_mo] if is_restricted else [best_mo[0], best_mo[1]]
                bm_semi, bm_e_np = _semicanonicalize_spin_list(bm_list, fk_kick_list, noccs)
                state['dm'] = best_dm
                state['vhf'] = best_vhf
                state['e_tot'] = best_e_k
                state['mo_coeff'] = _spin_list_to_mf_coeff(bm_semi, is_restricted)
                state['mo_energy'] = (
                    asarray(bm_e_np[0]) if is_restricted else asarray(np.stack(bm_e_np, axis=0))
                )
                state['mo_occ'] = mo_occ_ord
                state['occ_np'] = occ_ord_np
                state['fock_raw'] = fk_kick
                state['fock_last'] = fk_kick
                state['final_chk_dumped'][0] = False
                _reset_hybrid_diis(
                    diis_obj, owned_diis, x_orth, best_e_k,
                    isolate_corth=bool(callable(mf.callback) or callable(mf.check_convergence)),
                )
                return 'continue_diis', None

            state['final_chk_dumped'][0] = False

            # Release saddle and intermediate kick AO buffers before post-escape GDM.
            state['dm_hist'].clear()
            state['f_hist'].clear()
            state['best_state'] = None
            prev_dm_entry = None
            if callable(mf.check_convergence) or callable(mf.callback):
                prev_dm_entry = state['dm']
                if prev_dm_entry is None:
                    prev_dm_entry = asarray(mf.make_rdm1(state['mo_coeff'], state['mo_occ']))
            state['dm'] = None
            state['vhf'] = None
            state['fock_raw'] = None
            state['fock_last'] = None
            state['mo_coeff'] = None
            state['mo_energy'] = None
            state['mo_occ'] = None
            best_dm = None
            mo_semi_list = None
            pre_snap = None
            best_snap = None
            on_step_verdict = None
            mo_t_list = mo_t = dm_t_tagged = dm_t = vhf_t = None
            _release_owned_diis_buffers(diis_obj, owned_diis)
            gdm_entry = {
                'mo_coeff': best_mo, 'mo_energy': mo_e_semi, 'mo_occ': mo_occ_ord,
                'fock': fk_kick, 'vhf': best_vhf, 'prev_dm_entry': prev_dm_entry,
            }
            best_mo = mo_e_semi = mo_occ_ord = fk_kick = best_vhf = prev_dm_entry = None
            g_conv, g_etot, g_me, g_mc, g_mo, gc, fk_g, vhf_g, pending_gdm = _continue_with_gdm(
                mf,
                gdm_entry,
                h1e,
                s1e,
                best_e_k,
                rem,
                conv_tol,
                grad_tol,
                ctx['minimal_diagonal_hessian'],
                ctx['min_n_lbfgs_record'],
                ctx['max_n_lbfgs_record'],
                ctx['max_step_norm'],
                ctx['line_search_c'],
                ctx['line_search_tau'],
                ctx['max_n_line_search_attempt'],
                ctx['line_search_initial_scale'],
                log,
                cycle_offset=state['diis_cycles'] + state['gdm_cycles'],
                dump_chk=dump_chk,
                x_orth=x_orth,
                mf_diis=diis_obj,
                t0=cput0,
                defer_conv_emit=bool(probe_saddle),
                return_details=True,
                solver_tag='SSSCF',
                final_chk_box=state['final_chk_dumped'],
                prev_e_entry=float(e_saddle),
            )
            state['scf_conv'] = bool(g_conv)
            state['e_tot'] = float(g_etot)
            state['mo_energy'] = g_me
            state['mo_coeff'] = g_mc
            state['mo_occ'] = g_mo
            state['occ_np'] = _validate_integer_occ(g_mo, solver_name='SSSCF')
            state['vhf'] = vhf_g
            state['fock_raw'] = fk_g
            state['switched_to_gdm'] = True
            state['gdm_cycles'] += int(gc)
            if state['scf_conv'] and probe_saddle:
                return 'reprobe_gdm', pending_gdm
            if pending_gdm is not None:
                pending_gdm(bool(state['scf_conv']))
            return 'handoff_done', None

        def _run_stationary_guard(fk_st, on_step_verdict=None, from_gdm=False):
            nonlocal stat_probes_run, total_probe_evals, escapes_done, q_minao_gpu, q_minao_built
            if not probe_saddle:
                if (not from_gdm) and fk_st is not None:
                    _commit_physical_semicanonical_orbitals(mf, state, fk_st)
                state['scf_conv'] = True
                if on_step_verdict is not None:
                    on_step_verdict(True)
                return 'done'

            cur_fk, cur_verdict, cur_from_gdm = fk_st, on_step_verdict, bool(from_gdm)
            fk_st = on_step_verdict = None
            while True:
                if max_probe_evals <= 0:
                    log.warn(
                        'SSSCF stationary curvature screen requested (probe_saddle=True) '
                        'with max_probe_evals=%d; marking unconverged.',
                        max_probe_evals,
                    )
                    state['scf_conv'] = False
                    if cur_verdict is not None:
                        cur_verdict(False)
                    return 'done'

                state['dm_hist'].clear()
                state['f_hist'].clear()
                state['best_state'] = None
                if not callable(getattr(mf, 'callback', None)):
                    state['dm'] = None
                    state['vhf'] = None
                    if owned_diis:
                        _release_owned_diis_buffers(diis_obj, True)

                if not q_minao_built:
                    q_minao_gpu = _build_minao_dual_projector_fast(mol, s1e, x_orth)
                    q_minao_built = True

                unstable, th0, mo_semi_list, mo_e_np_list, v_unit_np, slope_0, nev, is_cplx = _stationary_first_order_probe_fast(
                    mf,
                    state['mo_coeff'],
                    state['occ_np'],
                    h1e,
                    s1e,
                    q_minao_gpu,
                    cur_fk,
                    max_probe_evals=int(max_probe_evals),
                    min_probe_evals=min_probe_evals,
                    tau_pos_ha=tau_pos_ha,
                    eig_stationary_tol=eig_stationary_tol,
                    bg_floor=bg_floor,
                    **({'eps': probe_eps} if probe_eps is not None else {}),
                )
                cur_fk = None
                if nev > 0:
                    stat_probes_run += 1
                    total_probe_evals += nev
                if math.isnan(th0):
                    log.warn(
                        'SSSCF stationary curvature screen did not complete within '
                        'probe budget (n_evals=%d/%d); marking unconverged.',
                        nev,
                        max_probe_evals,
                    )
                    state['scf_conv'] = False
                    if cur_verdict is not None:
                        cur_verdict(False)
                    return 'done'
                if not unstable:
                    # Commit semi-canonical orbitals and eigenvalues computed on
                    # undamped fock_raw during the probe.
                    if (not cur_from_gdm) and mo_e_np_list is not None:
                        is_rest = not mf.istype('UHF')
                        nmo_s = int(mo_semi_list[0].shape[1])
                        occ_cur = state['occ_np']
                        if is_rest:
                            nocc_0 = int(np.sum(occ_cur > 0.5))
                            occ_ord = np.array([2.0] * nocc_0 + [0.0] * (nmo_s - nocc_0), dtype=np.float64)
                            me_semi = asarray(mo_e_np_list[0])
                        else:
                            occ_ord = np.zeros((2, nmo_s), dtype=np.float64)
                            occ_ord[0, : int(np.sum(occ_cur[0] > 0.5))] = 1.0
                            occ_ord[1, : int(np.sum(occ_cur[1] > 0.5))] = 1.0
                            me_semi = asarray(np.stack(mo_e_np_list, axis=0))
                        state['mo_coeff'] = _spin_list_to_mf_coeff(mo_semi_list, is_rest)
                        state['mo_energy'] = me_semi
                        state['mo_occ'] = asarray(occ_ord)
                        state['occ_np'] = occ_ord
                        _refresh_scf_summary_gap(mf, me_semi, occ_ord)
                    state['scf_conv'] = True
                    if cur_verdict is not None:
                        cur_verdict(True)
                    return 'done'

                if escapes_done >= max(1, int(max_cycle)):
                    log.warn(
                        'SSSCF reached max_cycle escape budget (%d) with negative '
                        'curvature (theta_0=%.4g); marking unconverged.',
                        max_cycle,
                        th0,
                    )
                    state['scf_conv'] = False
                    if cur_verdict is not None:
                        cur_verdict(False)
                    return 'done'

                escapes_done += 1
                kick_entry = {'mo_semi_list': mo_semi_list, 'on_step_verdict': cur_verdict}
                mo_semi_list = cur_verdict = None
                act, next_pending = _stationary_kick_and_handoff(
                    kick_entry, mo_e_np_list, v_unit_np, slope_0, th0, is_cplx,
                )
                if act == 'reprobe_gdm':
                    if not callable(getattr(mf, 'callback', None)):
                        state['dm'] = None
                        state['vhf'] = None
                    cur_fk = state['fock_raw']
                    state['fock_raw'] = None
                    cur_verdict = next_pending
                    cur_from_gdm = True
                    continue
                if act == 'escape_failed':
                    state['scf_conv'] = False
                    return 'done'
                return act

        def _guard_stats():
            return {
                'n_probes': int(stat_probes_run),
                'probe_evals': int(total_probe_evals),
            }

        return _run_stationary_guard, _guard_stats, bool(probe_saddle)

    return _shared_hybrid_kernel(
        mf,
        dm0,
        **hybrid_kwargs,
        break_symmetry=False,
        symmetry_seed=0.0,
        solver_tag='SSSCF',
        stationary_guard_factory=_guard_factory,
        screen_subh_on_raw_conv=False,
    )


class SSSCF(_HybridSCFBase):
    """First-order Saddle-Safe SCF (``SSSCF``) solver for molecular ``RHF/RKS``
    and ``UHF/UKS``.

    Preserves initial symmetry during the ``ODIIS`` / ``GDM`` trajectory and
    applies a bounded ``MINAO``-projected first-order Krylov curvature screen at
    stationary points. Convergence tolerances, ``max_cycle``, ``diis_damp``,
    ``level_shift``, ``chkfile``, and ``callback`` are read from ``self.mf``.
    Call ``undo_ssscf()`` to recover ``self.mf`` before invoking ``Gradients()``
    or ``Hessian()``; call ``mf.stability()`` to check local second-order
    stability within a chosen perturbation space.
    Attributes:
        mf : gpu4pyscf.scf.hf.SCF
            Underlying molecular RHF/RKS or UHF/UKS object.
        probe_saddle : bool
            Run the stationary Krylov curvature screen on convergence (default True).
        max_probe_evals : int
            Maximum ``get_veff`` evaluations per stationary screen (default 8).
        min_probe_evals : int
            Minimum Krylov directions evaluated before early stability exit (default 1).
        tau_pos_ha : float
            Perturbative Schur lower-bound margin in Hartree required for early
            positive-curvature exit (default 0.020).
        eig_stationary_tol : float
            Curvature threshold in Hartree below which a stationary state is
            treated as a saddle and kicked into GDM (default ``-1.5e-4``).
        bg_floor : float
            Background weight in ``(0, 1]`` retained outside the MINAO valence
            subspace when preconditioning the probe seed (default 0.02).
        probe_eps : float or None
            Finite-difference orbital rotation step in radians; ``None`` uses
            ``1e-3`` rad.
        n_probes : int
            Number of stationary curvature screens executed in the last ``kernel()`` call.
        probe_evals : int
            Total probe ``get_veff`` evaluations executed in the last ``kernel()`` call.
        switched_to_gdm : bool
            Whether the last ``kernel()`` call switched into GDM.
        n_diis_cycles : int
            Number of ODIIS cycles executed in the last ``kernel()`` call.
        n_gdm_cycles : int
            Number of GDM cycles executed in the last ``kernel()`` call.
    """

    _keys = _HybridSCFBase._keys | {
        'probe_saddle', 'max_probe_evals', 'min_probe_evals', 'tau_pos_ha',
        'eig_stationary_tol', 'bg_floor', 'probe_eps', 'n_probes', 'probe_evals',
    }
    _solver_name = 'SSSCF'
    _undo_method_name = 'undo_ssscf'

    def __init__(self, mf):
        super().__init__(mf)
        self.probe_saddle = True
        self.max_probe_evals = 8
        self.min_probe_evals = 1
        self.tau_pos_ha = 0.020
        self.eig_stationary_tol = -1.5e-4
        self.bg_floor = 0.02
        self.probe_eps = None

        self.n_probes = 0
        self.probe_evals = 0

    def reset(self, mol=None):
        super().reset(mol)
        self.n_probes = 0
        self.probe_evals = 0
        return self

    def undo_ssscf(self):
        return self.mf

    def kernel(self, dm0=None, dump_chk=True):
        """Run SCF from an optional AO density and return the total energy in Hartree."""
        e_tot, stats = _kernel(
            self.mf,
            dm0,
            dump_chk=dump_chk,
            **self._common_kernel_kwargs(),
            probe_saddle=self.probe_saddle,
            max_probe_evals=self.max_probe_evals,
            min_probe_evals=self.min_probe_evals,
            tau_pos_ha=self.tau_pos_ha,
            eig_stationary_tol=self.eig_stationary_tol,
            bg_floor=self.bg_floor,
            probe_eps=self.probe_eps,
        )
        self.switched_to_gdm = stats['switched_to_gdm']
        self.n_diis_cycles = stats['n_diis_cycles']
        self.n_gdm_cycles = stats['n_gdm_cycles']
        self.n_probes = stats['n_probes']
        self.probe_evals = stats['probe_evals']
        return e_tot


def ssscf(mf):
    """Wrap a molecular ``RHF/RKS`` or ``UHF/UKS`` object in ``SSSCF``.

    Args:
        mf: Molecular GPU4PySCF RHF/RKS or UHF/UKS object.

    Returns:
        ``SSSCF`` solver wrapper. Call ``solver.undo_ssscf()`` before invoking
        ``Gradients()`` or ``Hessian()``.
    """
    if isinstance(mf, SSSCF):
        return mf
    return SSSCF(mf)
