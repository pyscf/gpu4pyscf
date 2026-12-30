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

'''
Second order SCF solver for PBC k-point SCF with fractional occupation number
'''

import numpy as np
import cupy as cp
from cupyx.scipy.linalg import expm
from cupyx.scipy.special import ndtri
from pyscf import lib
from pyscf.scf.addons import _fermi_smearing_occ, _gaussian_smearing_occ
from gpu4pyscf.lib.cupy_helper import contract
from gpu4pyscf.scf.smearing import _SmearingSCF, _smearing_optimize
from gpu4pyscf.scf.smearing_soscf import (
    _CIAH_SOSCF_FON,
    get_occupation_sum_constraint_projector,
    get_active_occupation_index,
    get_active_rotation_index,
    occupation_two,
    is_unrestricted,
)
from gpu4pyscf.pbc.lib.kpts_helper import conjugate_kpt_indices
from gpu4pyscf.pbc.scf import khf
from gpu4pyscf.pbc.scf.soscf import _time_reversal_symmetrize

def fock_ao2mo(fock_ao, mo_coeff):
    assert fock_ao.ndim == mo_coeff.ndim
    if mo_coeff.ndim == 3:
        fock = contract('kpq,kpi->kiq', fock_ao, mo_coeff.conj())
        return contract('kiq,kqj->kij', fock, mo_coeff)
    else:
        assert mo_coeff.ndim == 4 and mo_coeff.shape[0] == 2 and fock_ao.shape[0] == 2
        fock = contract('skpq,skpi->skiq', fock_ao, mo_coeff.conj())
        return contract('skiq,skqj->skij', fock, mo_coeff)

class KActiveOccupationRotationSpace:
    def __init__(self, nkpts, nmo, unrestricted, rotation_idx_is, rotation_idx_js, occupation_idx, mu0, fix_spin, mo_dtype):
        assert isinstance(nkpts, int) and nkpts > 0
        assert isinstance(nmo, int) and nmo > 0
        self.nkpts = nkpts
        self.nmo = nmo
        self.unrestricted = unrestricted
        self.mu0 = mu0
        self.fix_spin = fix_spin

        self.mo_dtype = np.dtype(mo_dtype)
        assert self.mo_dtype in (np.dtype(np.float64), np.dtype(np.complex128))

        if unrestricted:
            assert len(rotation_idx_is) == 2 and len(rotation_idx_js) == 2
            for s in range(2):
                assert len(rotation_idx_is[s]) == nkpts and len(rotation_idx_js[s]) == nkpts
                for k in range(nkpts):
                    assert isinstance(rotation_idx_is[s][k], cp.ndarray) and rotation_idx_is[s][k].dtype == np.int64
                    assert isinstance(rotation_idx_js[s][k], cp.ndarray) and rotation_idx_js[s][k].dtype == np.int64
                    assert rotation_idx_is[s][k].ndim == 1 and rotation_idx_js[s][k].ndim == 1
                    assert rotation_idx_is[s][k].shape == rotation_idx_js[s][k].shape
        else:
            assert len(rotation_idx_is) == nkpts and len(rotation_idx_js) == nkpts
            for k in range(nkpts):
                assert isinstance(rotation_idx_is[k], cp.ndarray) and rotation_idx_is[k].dtype == np.int64
                assert isinstance(rotation_idx_js[k], cp.ndarray) and rotation_idx_js[k].dtype == np.int64
                assert rotation_idx_is[k].ndim == 1 and rotation_idx_js[k].ndim == 1
                assert rotation_idx_is[k].shape == rotation_idx_js[k].shape
        self.rotation_idx_is = rotation_idx_is
        self.rotation_idx_js = rotation_idx_js

        if unrestricted:
            assert len(occupation_idx) == 2
            for s in range(2):
                assert len(occupation_idx[s]) == nkpts
                for k in range(nkpts):
                    assert isinstance(occupation_idx[s][k], cp.ndarray) and occupation_idx[s][k].dtype == np.int64
                    assert occupation_idx[s][k].ndim == 1
        else:
            assert len(occupation_idx) == nkpts
            for k in range(nkpts):
                assert isinstance(occupation_idx[k], cp.ndarray) and occupation_idx[k].dtype == np.int64
                assert occupation_idx[k].ndim == 1
        self.occupation_idx = occupation_idx

        if mu0 is None:
            if unrestricted:
                if fix_spin:
                    occupation_sum_constraint_projector = [None] * 2
                    for s in range(2):
                        n_active_f = sum([int(idx_k.size) for idx_k in occupation_idx[s]])
                        occupation_sum_constraint_projector[s] = get_occupation_sum_constraint_projector(n_active_f)
                        assert occupation_sum_constraint_projector[s].shape == (n_active_f, max(n_active_f - 1, 0))
                    self.occupation_sum_constraint_projector = occupation_sum_constraint_projector
                else:
                    n_active_f = sum([int(idx_ks.size) for s in range(2) for idx_ks in occupation_idx[s]])
                    self.occupation_sum_constraint_projector = get_occupation_sum_constraint_projector(n_active_f)
                    assert self.occupation_sum_constraint_projector.shape == (n_active_f, max(n_active_f - 1, 0))
            else:
                n_active_f = sum([int(idx_k.size) for idx_k in occupation_idx])
                self.occupation_sum_constraint_projector = get_occupation_sum_constraint_projector(n_active_f)
                assert self.occupation_sum_constraint_projector.shape == (n_active_f, max(n_active_f - 1, 0))
        else:
            self.occupation_sum_constraint_projector = None

    @classmethod
    def from_f(cls, f, equal_occupation_threshold, zero_occupation_threshold, mu0, fix_spin, mo_dtype, another_f=None):
        nkpts, nmo = f.shape[-2], f.shape[-1]
        assert f.ndim == 2 or f.ndim == 3
        if another_f is not None:
            assert f.shape == another_f.shape
        unrestricted = (f.ndim == 3)
        if unrestricted:
            assert f.shape[0] == 2
            rotation_idx_is = [[None] * nkpts, [None] * nkpts]
            rotation_idx_js = [[None] * nkpts, [None] * nkpts]
            occupation_idx = [[None] * nkpts, [None] * nkpts]
            for s in range(2):
                for k in range(nkpts):
                    another_f_sk = None if another_f is None else another_f[s, k]
                    rotation_idx_is[s][k], rotation_idx_js[s][k] = get_active_rotation_index(f[s, k], equal_occupation_threshold)
                    occupation_idx[s][k] = get_active_occupation_index(f[s, k], zero_occupation_threshold, another_f_sk)[0]
        else:
            rotation_idx_is = [None] * nkpts
            rotation_idx_js = [None] * nkpts
            occupation_idx = [None] * nkpts
            for k in range(nkpts):
                another_f_k = None if another_f is None else another_f[k]
                rotation_idx_is[k], rotation_idx_js[k] = get_active_rotation_index(f[k], equal_occupation_threshold)
                occupation_idx[k] = get_active_occupation_index(f[k], zero_occupation_threshold, another_f_k)[0]
        return cls(nkpts, nmo, unrestricted, rotation_idx_is, rotation_idx_js, occupation_idx, mu0, fix_spin, mo_dtype)

    def __eq__(self, other):
        if not isinstance(other, KActiveOccupationRotationSpace):
            return NotImplemented
        if (self.nkpts != other.nkpts or
            self.nmo != other.nmo or
            self.unrestricted != other.unrestricted or
            self.fix_spin != other.fix_spin or
            self.mo_dtype != other.mo_dtype):
            return False

        if np.isscalar(self.mu0) != np.isscalar(other.mu0):
            return False
        if np.isscalar(self.mu0):
            if self.mu0 != other.mu0:
                return False
        else:
            if not np.array_equal(np.asarray(self.mu0), np.asarray(other.mu0)):
                return False

        if (self.occupation_sum_constraint_projector is None) != (other.occupation_sum_constraint_projector is None):
            return False
        if self.unrestricted:
            for s in range(2):
                for k in range(self.nkpts):
                    if not (
                        bool(cp.array_equal(self.rotation_idx_is[s][k], other.rotation_idx_is[s][k])) and
                        bool(cp.array_equal(self.rotation_idx_js[s][k], other.rotation_idx_js[s][k])) and
                        bool(cp.array_equal(self.occupation_idx[s][k], other.occupation_idx[s][k]))
                    ):
                        return False
            return True
        else:
            for k in range(self.nkpts):
                if not (
                    bool(cp.array_equal(self.rotation_idx_is[k], other.rotation_idx_is[k])) and
                    bool(cp.array_equal(self.rotation_idx_js[k], other.rotation_idx_js[k])) and
                    bool(cp.array_equal(self.occupation_idx[k], other.occupation_idx[k]))
                ):
                    return False
            return True

    @property
    def n_full_kappa_per_k(self):
        if self.unrestricted:
            return ([int(idx_k.size) for idx_k in self.rotation_idx_is[0]],
                    [int(idx_k.size) for idx_k in self.rotation_idx_is[1]])
        else:
            return [int(idx_k.size) for idx_k in self.rotation_idx_is]

    @property
    def n_active_kappa(self):
        if self.unrestricted:
            na, nb = self.n_full_kappa_per_k
            return sum(na) + sum(nb)
        else:
            return sum(self.n_full_kappa_per_k)

    @property
    def n_full_f_per_k(self):
        if self.unrestricted:
            return ([int(idx_k.size) for idx_k in self.occupation_idx[0]],
                    [int(idx_k.size) for idx_k in self.occupation_idx[1]])
        else:
            return [int(idx_k.size) for idx_k in self.occupation_idx]

    @property
    def n_full_f(self):
        if self.unrestricted:
            na, nb = self.n_full_f_per_k
            return (sum(na), sum(nb))
        else:
            return sum(self.n_full_f_per_k)

    @property
    def n_active_f(self):
        if self.mu0 is not None:
            if self.unrestricted:
                na, nb = self.n_full_f
                return na + nb
            else:
                return self.n_full_f
        else:
            if self.unrestricted:
                na, nb = self.n_full_f
                if self.fix_spin:
                    return max(na - 1, 0) + max(nb - 1, 0)
                else:
                    return max(na + nb - 1, 0)
            else:
                return max(self.n_full_f - 1, 0)

    def apply_occupation_sum_constraint(self, f):
        if self.mu0 is not None:
            if self.unrestricted:
                return cp.concatenate((f[0], f[1]))
            else:
                return f
        else:
            if self.unrestricted:
                if self.fix_spin:
                    return cp.concatenate((self.occupation_sum_constraint_projector[0].T @ f[0], self.occupation_sum_constraint_projector[1].T @ f[1]))
                else:
                    return self.occupation_sum_constraint_projector.T @ cp.concatenate((f[0], f[1]))
            else:
                return self.occupation_sum_constraint_projector.T @ f

    def undo_occupation_sum_constraint(self, f):
        if self.mu0 is not None:
            if self.unrestricted:
                n_full_f_a, n_full_f_b = self.n_full_f
                assert f.shape == (n_full_f_a + n_full_f_b,)
                return f[:n_full_f_a], f[n_full_f_a:]
            else:
                return f
        else:
            if self.unrestricted:
                n_full_f_a, n_full_f_b = self.n_full_f
                if self.fix_spin:
                    n_active_f_a = max(n_full_f_a - 1, 0)
                    n_active_f_b = max(n_full_f_b - 1, 0)
                    assert f.shape == (n_active_f_a + n_active_f_b,)
                    f = [f[:n_active_f_a], f[n_active_f_a:]]
                    return self.occupation_sum_constraint_projector[0] @ f[0], self.occupation_sum_constraint_projector[1] @ f[1]
                else:
                    assert f.shape == (max(n_full_f_a + n_full_f_b - 1, 0),)
                    f = self.occupation_sum_constraint_projector @ f
                    return f[:n_full_f_a], f[n_full_f_a:]
            else:
                return self.occupation_sum_constraint_projector @ f

    def pack(self, kappa, f):
        if self.unrestricted:
            assert len(kappa) == 2
            for s in range(2):
                assert isinstance(kappa[s], cp.ndarray) and kappa[s].ndim == 1
                assert kappa[s].dtype == self.mo_dtype
                assert kappa[s].size == sum(self.n_full_kappa_per_k[s])
            kappa = cp.concatenate(kappa)
        else:
            assert isinstance(kappa, cp.ndarray) and kappa.ndim == 1
            assert kappa.dtype == self.mo_dtype
            assert kappa.size == self.n_active_kappa

        if self.unrestricted:
            assert len(f) == 2
            for s in range(2):
                assert isinstance(f[s], cp.ndarray) and f[s].ndim == 1
                assert f[s].size == self.n_full_f[s]
                assert f[s].dtype == np.float64
        else:
            assert isinstance(f, cp.ndarray) and f.ndim == 1
            assert f.size == self.n_full_f
            assert f.dtype == np.float64
        f = self.apply_occupation_sum_constraint(f)
        f = f.astype(self.mo_dtype, copy=False)
        return cp.concatenate((kappa, f))

    def unpack(self, vector):
        assert isinstance(vector, cp.ndarray) and vector.ndim == 1
        assert vector.dtype == self.mo_dtype
        assert vector.size == self.n_active_kappa + self.n_active_f

        kappa = vector[:self.n_active_kappa]
        if self.unrestricted:
            n_full_kappa_a = sum(self.n_full_kappa_per_k[0])
            kappa = (kappa[:n_full_kappa_a], kappa[n_full_kappa_a:])
        f = vector[self.n_active_kappa:].real
        f = self.undo_occupation_sum_constraint(f)
        return kappa, f

    def unpack_to_full(self, vector):
        kappa, f = self.unpack(vector)

        if self.unrestricted:
            rotation_generator = cp.zeros((2, self.nkpts, self.nmo, self.nmo), dtype=self.mo_dtype)
            occupation = cp.zeros((2, self.nkpts, self.nmo), dtype=np.float64)
            for s in range(2):
                offset = 0
                for k in range(self.nkpts):
                    n_kappa_sk = int(self.rotation_idx_is[s][k].size)
                    if n_kappa_sk > 0:
                        kappa_sk = kappa[s][offset:offset + n_kappa_sk]
                        rotation_generator[s, k, self.rotation_idx_is[s][k], self.rotation_idx_js[s][k]] = kappa_sk
                        rotation_generator[s, k, self.rotation_idx_js[s][k], self.rotation_idx_is[s][k]] = -kappa_sk.conj()
                        offset += n_kappa_sk

            occupation = cp.zeros((2, self.nkpts, self.nmo), dtype=np.float64)
            for s in range(2):
                offset = 0
                for k in range(self.nkpts):
                    n_f_sk = int(self.occupation_idx[s][k].size)
                    if n_f_sk > 0:
                        occupation[s, k, self.occupation_idx[s][k]] = f[s][offset:offset + n_f_sk]
                        offset += n_f_sk
        else:
            rotation_generator = cp.zeros((self.nkpts, self.nmo, self.nmo), dtype=self.mo_dtype)
            offset = 0
            for k in range(self.nkpts):
                n_kappa_k = int(self.rotation_idx_is[k].size)
                if n_kappa_k > 0:
                    kv = kappa[offset:offset + n_kappa_k]
                    rotation_generator[k, self.rotation_idx_is[k], self.rotation_idx_js[k]] = kv
                    rotation_generator[k, self.rotation_idx_js[k], self.rotation_idx_is[k]] = -kv.conj()
                    offset += n_kappa_k

            occupation = cp.zeros((self.nkpts, self.nmo), dtype=np.float64)
            offset = 0
            for k in range(self.nkpts):
                n_f_k = int(self.occupation_idx[k].size)
                if n_f_k > 0:
                    occupation[k, self.occupation_idx[k]] = f[offset:offset + n_f_k]
                    offset += n_f_k
        return rotation_generator, occupation

def get_mo_energy_occupation_from_fock_mo(mf, fock_mo):
    if mf.smearing_method.lower() == "fermi":
        f_occ = _fermi_smearing_occ
    else:
        f_occ = _gaussian_smearing_occ

    mo_energy, U = cp.linalg.eigh(fock_mo)
    mo_energy = mo_energy.real
    mo_energy_cpu = cp.asnumpy(mo_energy)

    nkpts = len(mf.kpts)

    if is_unrestricted(mf) and mf.fix_spin:
        nocc = mf.nelec # For nkpts supercell, charge accounted for supercell
        if mf.mu0 is None:
            mu_a, occa = _smearing_optimize(f_occ, mo_energy_cpu[0].ravel(), nocc[0], mf.sigma)
            mu_b, occb = _smearing_optimize(f_occ, mo_energy_cpu[1].ravel(), nocc[1], mf.sigma)
        else:
            if np.isscalar(mf.mu0):
                mu_a = mu_b = mf.mu0
            elif len(mf.mu0) == 2:
                mu_a, mu_b = mf.mu0
            else:
                raise TypeError(f"Unsupported mu0: {mf.mu0}")
            occa = f_occ(mu_a, mo_energy_cpu[0].ravel(), mf.sigma)
            occb = f_occ(mu_b, mo_energy_cpu[1].ravel(), mf.sigma)
        mu = (mu_a, mu_b)
        f = cp.asarray((occa.reshape(nkpts, -1), occb.reshape(nkpts, -1)))
    else:
        nelectron = mf.mol.tot_electrons(nkpts) # For nkpts supercell, charge accounted for supercell
        nelectron = nelectron / occupation_two(mf)
        assert isinstance(nelectron, float)

        if mf.mu0 is None:
            mu, f = _smearing_optimize(f_occ, mo_energy_cpu.ravel(), nelectron, mf.sigma)
        else:
            mu = mf.mu0
            assert np.isscalar(mu)
            f = f_occ(mu, mo_energy_cpu.ravel(), mf.sigma)
        f = cp.asarray(f.reshape(mo_energy_cpu.shape))

    return mo_energy, U, f, mu

def reset_active_rotation_occupation_space_from_distribution(mf, fock_mo, ref_f, mo_dtype):
    _, U, f_from_distribution, _ = get_mo_energy_occupation_from_fock_mo(mf, fock_mo)
    assert f_from_distribution.dtype == np.float64
    assert ref_f.shape == f_from_distribution.shape

    if is_unrestricted(mf):
        assert f_from_distribution.ndim == 3 and f_from_distribution.shape[0] == 2
        f_from_distribution_order_corrected = cp.einsum("skij,skj->ski", (U * U.conj()).real, f_from_distribution)
    else:
        assert f_from_distribution.ndim == 2
        f_from_distribution_order_corrected = cp.einsum("kij,kj->ki", (U * U.conj()).real, f_from_distribution)
    f_from_distribution_order_corrected = cp.clip(f_from_distribution_order_corrected, 0.0, 1.0)
    f_from_distribution = f_from_distribution_order_corrected
    del f_from_distribution_order_corrected

    ref_f = time_reversal_symmetrize_occupation(mf, ref_f.copy())
    f_from_distribution = time_reversal_symmetrize_occupation(mf, f_from_distribution)
    active_rotation_occupation_space = KActiveOccupationRotationSpace.from_f(
        ref_f, mf.equal_occupation_threshold, mf.zero_occupation_threshold, mf.mu0, mf.fix_spin, mo_dtype, f_from_distribution
    )

    return active_rotation_occupation_space

def time_reversal_symmetrize_occupation(mf, f):
    if is_unrestricted(mf):
        if mf.time_reversal_symmetry and not mf.kpts.time_reversal:
            spin_reverse_idx = conjugate_kpt_indices(mf.cell, mf.kpts)
            f_averaged = 0.5 * (f[0] + f[1, spin_reverse_idx])
            f[0] = f_averaged
            f[1] = f_averaged[spin_reverse_idx]

    if mf.kpts.time_reversal:
        for k, k_conj in mf.iter_kpt_pairs():
            if k_conj is not None and k != k_conj:
                f_averaged = 0.5 * (f[..., k, :] + f[..., k_conj, :])
                f[..., k, :] = f_averaged
                f[..., k_conj, :] = f_averaged
    return f

def gen_g_hop_krhf(mf, mo_coeff, mo_occ, fock_ao=None, h1e=None, with_nlc=False, active_rotation_occupation_space=None):
    assert mo_coeff.dtype in (np.float64, np.complex128)
    assert mo_occ.dtype == np.float64
    assert mo_occ.ndim == 2
    f = mo_occ * 0.5

    nkpts, nao, nmo = mo_coeff.shape
    mo_dtype = mo_coeff.dtype

    if fock_ao is None:
        dm0 = mf.make_rdm1(mo_coeff, mo_occ)
        fock_ao = mf.get_fock(h1e, None, None, dm0)
    fock = fock_ao2mo(fock_ao, mo_coeff)
    fock_diag = fock.diagonal(axis1=-2, axis2=-1).real

    if active_rotation_occupation_space is None:
        active_rotation_occupation_space = reset_active_rotation_occupation_space_from_distribution(mf, fock, f, mo_dtype)

    mf._active_rotation_occupation_space = active_rotation_occupation_space
    p = active_rotation_occupation_space.rotation_idx_is
    q = active_rotation_occupation_space.rotation_idx_js
    fq_minus_fp = [f[k, q[k]] - f[k, p[k]] for k in range(nkpts)]
    g_kappa = [2 * fq_minus_fp[k] * fock[k, p[k], q[k]] for k in range(nkpts)]
    g_kappa = cp.concatenate(g_kappa)

    occupation_idx = active_rotation_occupation_space.occupation_idx
    active_f = [f[k, occupation_idx[k]] for k in range(nkpts)]
    active_f = cp.concatenate(active_f)
    active_f = cp.clip(active_f, 0.0 + mf.zero_occupation_threshold, 1.0 - mf.zero_occupation_threshold)

    if mf.smearing_method.lower() == 'fermi':
        dSdf = cp.log(active_f) - cp.log1p(-active_f)
        d2Sdf2 = 1 / (active_f * (1.0 - active_f))
    else:
        inv_erfc_f = ndtri(active_f) / np.sqrt(2.0)
        dSdf = inv_erfc_f
        d2Sdf2 = np.sqrt(np.pi) * cp.exp(inv_erfc_f**2)

    fock_diag_active = [fock_diag[k, occupation_idx[k]] for k in range(nkpts)]
    fock_diag_active = cp.concatenate(fock_diag_active)
    g_f = fock_diag_active + mf.sigma * dSdf
    if mf.mu0 is not None:
        g_f -= mf.mu0

    g = active_rotation_occupation_space.pack(g_kappa, g_f)

    vind = mf.gen_response(mo_coeff, mo_occ, singlet=None, hermi=1, with_nlc=with_nlc)

    k_pairs = list(mf.iter_kpt_pairs())

    def h_op(x):
        rotation_generator, eta = active_rotation_occupation_space.unpack_to_full(x)
        rotation_generator = _time_reversal_symmetrize(rotation_generator, k_pairs)
        eta = time_reversal_symmetrize_occupation(mf, eta)
        dm1 = 2 * (rotation_generator * f[:, None, :] - f[:, :, None] * rotation_generator)
        diagonal_idx_nmo = cp.arange(nmo)
        dm1[:, diagonal_idx_nmo, diagonal_idx_nmo] += 2 * eta

        dm1_ao = contract('kpi,kij->kpj', mo_coeff, dm1)
        dm1_ao = contract('kpj,kqj->kpq', dm1_ao, mo_coeff.conj())
        dm1_ao = _time_reversal_symmetrize(dm1_ao, k_pairs)
        v1_ao = vind(dm1_ao.reshape(1, nkpts, nao, nao))[0]
        v1 = fock_ao2mo(v1_ao, mo_coeff)

        x_kappa = []
        x_f = []
        for k in range(nkpts):
            fock_rotation_commutator = (fock_diag[k, p[k]] - fock_diag[k, q[k]]) * rotation_generator[k, p[k], q[k]]
            x_kappa_k = 2 * (fq_minus_fp[k] * (fock_rotation_commutator + v1[k, p[k], q[k]]) + (eta[k, q[k]] - eta[k, p[k]]) * fock[k, p[k], q[k]])
            x_kappa.append(x_kappa_k)


            fock_rotation_commutator = fock[k] @ rotation_generator[k] - rotation_generator[k] @ fock[k]
            x_f_k = cp.diag(fock_rotation_commutator + v1[k]).real
            x_f_k = x_f_k[occupation_idx[k]]
            x_f.append(x_f_k)

        x_kappa = cp.concatenate(x_kappa)
        x_f = cp.concatenate(x_f)

        eta_active = [eta[k, occupation_idx[k]] for k in range(nkpts)]
        eta_active = cp.concatenate(eta_active)
        x_f += mf.sigma * d2Sdf2 * eta_active

        return active_rotation_occupation_space.pack(x_kappa, x_f)

    hdiag_kappa = [2 * fq_minus_fp[k] * (fock_diag[k, p[k]] - fock_diag[k, q[k]]) for k in range(nkpts)]
    hdiag_kappa = cp.concatenate(hdiag_kappa)
    hdiag_f = mf.sigma * d2Sdf2

    def hdiag_op(trial_vector, eigenvalue):
        assert np.isscalar(eigenvalue)
        shifted_hdiag_kappa = hdiag_kappa - (eigenvalue - mf.ah_level_shift)
        shifted_hdiag_kappa[cp.abs(shifted_hdiag_kappa) < 1e-8] = 1e-8
        shifted_hdiag_f = hdiag_f - (eigenvalue - mf.ah_level_shift)
        shifted_hdiag_f[cp.abs(shifted_hdiag_f) < 1e-8] = 1e-8

        kappa, eta = active_rotation_occupation_space.unpack(trial_vector)
        kappa = kappa / shifted_hdiag_kappa
        inv_shifted_hdiag_f = 1 / shifted_hdiag_f
        eta = eta * inv_shifted_hdiag_f
        if active_rotation_occupation_space.mu0 is None:
            if eta.size > 0:
                eta -= (cp.sum(eta) / cp.sum(inv_shifted_hdiag_f)) * inv_shifted_hdiag_f
        return active_rotation_occupation_space.pack(kappa, eta)

    return g, h_op, hdiag_op

def gen_g_hop_kuhf(mf, mo_coeff, mo_occ, fock_ao=None, h1e=None, with_nlc=False, active_rotation_occupation_space=None):
    assert mo_coeff.dtype in (np.float64, np.complex128)
    assert mo_occ.dtype == np.float64
    assert mo_coeff.ndim == 4 and mo_coeff.shape[0] == 2
    assert mo_occ.ndim == 3 and mo_occ.shape[0] == 2
    f = mo_occ

    nkpts, nao, nmo = mo_coeff.shape[1:]
    mo_dtype = mo_coeff.dtype

    if mf.time_reversal_symmetry and not mf.kpts.time_reversal:
        if mf.mu0 is None and mf.fix_spin and mf.nelec[0] != mf.nelec[1]:
            raise ValueError('time_reversal_symmetry requires equal alpha and beta electron numbers')
        if mf.mu0 is not None and not np.isscalar(mf.mu0) and mf.mu0[0] != mf.mu0[1]:
            raise ValueError('time_reversal_symmetry requires equal alpha and beta chemical potentials')

    if fock_ao is None:
        dm0 = mf.make_rdm1(mo_coeff, mo_occ)
        fock_ao = mf.get_fock(h1e, None, None, dm0)
    fock = fock_ao2mo(fock_ao, mo_coeff)
    fock_diag = fock.diagonal(axis1=-2, axis2=-1).real

    if active_rotation_occupation_space is None:
        active_rotation_occupation_space = reset_active_rotation_occupation_space_from_distribution(mf, fock, f, mo_dtype)

    mf._active_rotation_occupation_space = active_rotation_occupation_space
    ps = active_rotation_occupation_space.rotation_idx_is
    qs = active_rotation_occupation_space.rotation_idx_js
    fq_minus_fp = (
        [ f[0, k, qs[0][k]] - f[0, k, ps[0][k]] for k in range(nkpts) ],
        [ f[1, k, qs[1][k]] - f[1, k, ps[1][k]] for k in range(nkpts) ],
    )
    g_kappa = (
        [ 2 * fq_minus_fp[0][k] * fock[0, k, ps[0][k], qs[0][k]] for k in range(nkpts)],
        [ 2 * fq_minus_fp[1][k] * fock[1, k, ps[1][k], qs[1][k]] for k in range(nkpts)],
    )
    g_kappa = (cp.concatenate(g_kappa[0]), cp.concatenate(g_kappa[1]))

    occupation_idx = active_rotation_occupation_space.occupation_idx
    active_f = (
        [f[0, k, occupation_idx[0][k]] for k in range(nkpts)],
        [f[1, k, occupation_idx[1][k]] for k in range(nkpts)],
    )
    active_f = (cp.concatenate(active_f[0]), cp.concatenate(active_f[1]))
    active_f = cp.concatenate(active_f)
    active_f = cp.clip(active_f, 0.0 + mf.zero_occupation_threshold, 1.0 - mf.zero_occupation_threshold)

    if mf.smearing_method.lower() == 'fermi':
        dSdf = cp.log(active_f) - cp.log1p(-active_f)
        d2Sdf2 = 1 / (active_f * (1 - active_f))
    else:
        inv_erfc_f = ndtri(active_f) / np.sqrt(2.0)
        dSdf = inv_erfc_f
        d2Sdf2 = np.sqrt(np.pi) * cp.exp(inv_erfc_f**2)
    n_f_a, n_f_b = active_rotation_occupation_space.n_full_f
    dSdf = (dSdf[:n_f_a], dSdf[n_f_a:])
    d2Sdf2 = (d2Sdf2[:n_f_a], d2Sdf2[n_f_a:])

    fock_diag_active = (
        [fock_diag[0, k, occupation_idx[0][k]] for k in range(nkpts)],
        [fock_diag[1, k, occupation_idx[1][k]] for k in range(nkpts)],
    )
    fock_diag_active = (cp.concatenate(fock_diag_active[0]), cp.concatenate(fock_diag_active[1]))
    g_f = [
        fock_diag_active[0] + mf.sigma * dSdf[0],
        fock_diag_active[1] + mf.sigma * dSdf[1],
    ]
    if mf.mu0 is not None:
        if np.isscalar(mf.mu0):
            mu_a = mu_b = mf.mu0
        elif len(mf.mu0) == 2:
            mu_a, mu_b = mf.mu0
        else:
            raise TypeError(f"Unsupported mu0: {mf.mu0}")
        g_f[0] -= mu_a
        g_f[1] -= mu_b

    g = active_rotation_occupation_space.pack(g_kappa, g_f)

    vind = mf.gen_response(mo_coeff, mo_occ, hermi=1, with_nlc=with_nlc)

    k_pairs = list(mf.iter_kpt_pairs())
    spin_reverse_idx = None
    if mf.time_reversal_symmetry and not mf.kpts.time_reversal:
        spin_reverse_idx = conjugate_kpt_indices(mf.cell, mf.kpts)

    def h_op(x):
        rotation_generator, eta = active_rotation_occupation_space.unpack_to_full(x)
        rotation_generator = _time_reversal_symmetrize(rotation_generator, k_pairs, spin_reverse_idx)
        eta = time_reversal_symmetrize_occupation(mf, eta)
        dm1 = rotation_generator * f[:, :, None, :] - f[:, :, :, None] * rotation_generator
        diagonal_idx_nmo = cp.arange(nmo)
        dm1[:, :, diagonal_idx_nmo, diagonal_idx_nmo] += eta
        dm1_ao = contract('skpi,skij->skpj', mo_coeff, dm1)
        dm1_ao = contract('skpj,skqj->skpq', dm1_ao, mo_coeff.conj())
        dm1_ao = _time_reversal_symmetrize(dm1_ao, k_pairs, spin_reverse_idx)
        v1_ao = vind(dm1_ao[:, None])[:, 0]
        v1 = fock_ao2mo(v1_ao, mo_coeff)

        x_kappa = ([], [])
        x_f = ([], [])
        for s in range(2):
            for k in range(nkpts):
                fock_rotation_commutator = (fock_diag[s, k, ps[s][k]] - fock_diag[s, k, qs[s][k]]) * rotation_generator[s, k, ps[s][k], qs[s][k]]
                x_kappa_sk = 2 * (fq_minus_fp[s][k] * (fock_rotation_commutator + v1[s, k, ps[s][k], qs[s][k]]) + (eta[s, k, qs[s][k]] - eta[s, k, ps[s][k]]) * fock[s, k, ps[s][k], qs[s][k]])
                x_kappa[s].append(x_kappa_sk)

                fock_rotation_commutator = fock[s, k] @ rotation_generator[s, k] - rotation_generator[s, k] @ fock[s, k]
                x_f_sk = (fock_rotation_commutator + v1[s, k]).diagonal(axis1=-2, axis2=-1).real
                x_f_sk = x_f_sk[active_rotation_occupation_space.occupation_idx[s][k]]
                x_f[s].append(x_f_sk)

        x_kappa = (cp.concatenate(x_kappa[0]), cp.concatenate(x_kappa[1]))
        x_f = [cp.concatenate(x_f[0]), cp.concatenate(x_f[1])]

        for s in range(2):
            eta_active = [eta[s, k, occupation_idx[s][k]] for k in range(nkpts)]
            eta_active = cp.concatenate(eta_active)
            x_f[s] += mf.sigma * d2Sdf2[s] * eta_active

        return active_rotation_occupation_space.pack(x_kappa, x_f)

    hdiag_kappa = (
        [ 2 * fq_minus_fp[0][k] * (fock_diag[0, k, ps[0][k]] - fock_diag[0, k, qs[0][k]]) for k in range(nkpts) ],
        [ 2 * fq_minus_fp[1][k] * (fock_diag[1, k, ps[1][k]] - fock_diag[1, k, qs[1][k]]) for k in range(nkpts) ],
    )
    hdiag_kappa = (cp.concatenate(hdiag_kappa[0]), cp.concatenate(hdiag_kappa[1]))
    hdiag_f = (mf.sigma * d2Sdf2[0], mf.sigma * d2Sdf2[1])

    def hdiag_op(trial_vector, eigenvalue):
        assert np.isscalar(eigenvalue)

        shifted_hdiag_kappa = [None] * 2
        shifted_hdiag_f = [None] * 2
        for s in range(2):
            shifted_hdiag_kappa[s] = hdiag_kappa[s] - (eigenvalue - mf.ah_level_shift)
            shifted_hdiag_kappa[s][cp.abs(shifted_hdiag_kappa[s]) < 1e-8] = 1e-8
            shifted_hdiag_f[s] = hdiag_f[s] - (eigenvalue - mf.ah_level_shift)
            shifted_hdiag_f[s][cp.abs(shifted_hdiag_f[s]) < 1e-8] = 1e-8

        kappa, eta = active_rotation_occupation_space.unpack(trial_vector)
        kappa = list(kappa)
        eta = list(eta)

        inv_shifted_hdiag_f = [None] * 2
        for s in range(2):
            inv_shifted_hdiag_f[s] = 1 / shifted_hdiag_f[s]

        for s in range(2):
            kappa[s] = kappa[s] / shifted_hdiag_kappa[s]
            eta[s] = eta[s] * inv_shifted_hdiag_f[s]

        if mf.mu0 is None:
            if mf.fix_spin:
                for s in range(2):
                    if eta[s].size > 0:
                        eta[s] -= (cp.sum(eta[s]) / cp.sum(inv_shifted_hdiag_f[s])) * inv_shifted_hdiag_f[s]
            else:
                if eta[0].size + eta[1].size > 0:
                    correction_factor = (cp.sum(eta[0]) + cp.sum(eta[1])) / (cp.sum(inv_shifted_hdiag_f[0]) + cp.sum(inv_shifted_hdiag_f[1]))
                    for s in range(2):
                        eta[s] -= correction_factor * inv_shifted_hdiag_f[s]

        return active_rotation_occupation_space.pack(kappa, eta)

    return g, h_op, hdiag_op

def freeze_outofbound_occupation_direction(mf, mo_occ, dx, accumulated_dx, current_active_rotation_occupation_space):
    _, df = current_active_rotation_occupation_space.unpack_to_full(dx)
    df = time_reversal_symmetrize_occupation(mf, df)
    f = mo_occ * (1 / occupation_two(mf))
    assert isinstance(accumulated_dx, (float, cp.ndarray))
    if isinstance(accumulated_dx, cp.ndarray):
        _, accumulated_df = current_active_rotation_occupation_space.unpack_to_full(accumulated_dx)
        accumulated_df = time_reversal_symmetrize_occupation(mf, accumulated_df)
        f = f + accumulated_df

    space_to_freeze = (
        ((f <= mf.zero_occupation_threshold) & (df < 0) & (f < -df * mf.freeze_occupation_step_ratio))
        | ((f >= 1 - mf.zero_occupation_threshold) & (df > 0) & (1 - f < df * mf.freeze_occupation_step_ratio))
    )

    if is_unrestricted(mf):
        if mf.time_reversal_symmetry and not mf.kpts.time_reversal:
            spin_reverse_idx = conjugate_kpt_indices(mf.cell, mf.kpts)
            space_to_freeze_symmetrized = space_to_freeze[0] | space_to_freeze[1, spin_reverse_idx]
            space_to_freeze[0] = space_to_freeze_symmetrized
            space_to_freeze[1] = space_to_freeze_symmetrized[spin_reverse_idx]
    if mf.kpts.time_reversal:
        for k, k_conj in mf.iter_kpt_pairs():
            if k_conj is not None and k != k_conj:
                space_to_freeze_symmetrized = space_to_freeze[..., k, :] | space_to_freeze[..., k_conj, :]
                space_to_freeze[..., k, :] = space_to_freeze_symmetrized
                space_to_freeze[..., k_conj, :] = space_to_freeze_symmetrized

    nkpts = current_active_rotation_occupation_space.nkpts
    if current_active_rotation_occupation_space.unrestricted:
        assert f.ndim == 3 and f.shape[0] == 2
        new_occupation_idx = [[None] * nkpts, [None] * nkpts]
        space_unchanged = True
        for s in range(2):
            for k in range(nkpts):
                space_to_keep = ~space_to_freeze[s, k, current_active_rotation_occupation_space.occupation_idx[s][k]]
                new_occupation_idx[s][k] = current_active_rotation_occupation_space.occupation_idx[s][k][space_to_keep]
                space_unchanged &= bool(cp.all(space_to_keep))
    else:
        assert f.ndim == 2
        new_occupation_idx = [None] * nkpts
        space_unchanged = True
        for k in range(nkpts):
            space_to_keep = ~space_to_freeze[k, current_active_rotation_occupation_space.occupation_idx[k]]
            new_occupation_idx[k] = current_active_rotation_occupation_space.occupation_idx[k][space_to_keep]
            space_unchanged &= bool(cp.all(space_to_keep))

    if space_unchanged:
        return current_active_rotation_occupation_space
    else:
        return KActiveOccupationRotationSpace(
            current_active_rotation_occupation_space.nkpts,
            current_active_rotation_occupation_space.nmo,
            current_active_rotation_occupation_space.unrestricted,
            current_active_rotation_occupation_space.rotation_idx_is,
            current_active_rotation_occupation_space.rotation_idx_js,
            new_occupation_idx,
            mf.mu0,
            mf.fix_spin,
            current_active_rotation_occupation_space.mo_dtype,
        )

class _CIAH_KSOSCF_FON(_CIAH_SOSCF_FON):
    gen_g_hop = gen_g_hop_krhf

    def fock_ao2mo(self, fock_ao, mo_coeff):
        return fock_ao2mo(fock_ao, mo_coeff)

    def get_mo_energy_occupation_from_fock_mo(self, fock_mo):
        return get_mo_energy_occupation_from_fock_mo(self, fock_mo)

    def freeze_outofbound_occupation_direction(self, mo_occ, dx, accumulated_dx, current_active_rotation_occupation_space):
        return freeze_outofbound_occupation_direction(self, mo_occ, dx, accumulated_dx, current_active_rotation_occupation_space)

    def update_rotate_matrix(self, dx, mo_occ, u0=None, mo_coeff=None):
        nkpts, nmo = mo_occ.shape
        assert dx.shape == (nkpts, nmo, nmo)

        k_pairs = list(self.iter_kpt_pairs())
        dx = _time_reversal_symmetrize(dx.copy(), k_pairs)
        u = cp.empty_like(dx)
        for k in range(nkpts):
            u[k] = expm(dx[k])
        if isinstance(u0, cp.ndarray):
            u = contract('kpq,kqr->kpr', u0, u)
        return u

    def rotate_mo(self, mo_coeff, u, log=None):
        return contract('kpq,kqr->kpr', mo_coeff, u)

    def accumulate_occ(self, mo_occ, eta):
        f = mo_occ * 0.5 + eta
        f = time_reversal_symmetrize_occupation(self, f)
        if cp.any(f < 0) or cp.any(f > 1):
            raise RuntimeError('Occupation update left the interval [0, 1]')
        return 2 * f

class _SecondOrderFONKRHF(_CIAH_KSOSCF_FON):
    gen_g_hop = gen_g_hop_krhf

class _SecondOrderFONKUHF(_CIAH_KSOSCF_FON):
    gen_g_hop = gen_g_hop_kuhf

    def update_rotate_matrix(self, dx, mo_occ, u0=None, mo_coeff=None):
        nkpts, nmo = mo_occ.shape[1:]
        assert dx.shape == (2, nkpts, nmo, nmo)

        k_pairs = list(self.iter_kpt_pairs())
        if self.time_reversal_symmetry and not self.kpts.time_reversal:
            spin_reverse_idx = conjugate_kpt_indices(self.cell, self.kpts)
            dx = _time_reversal_symmetrize(dx.copy(), k_pairs, spin_reverse_idx)
        else:
            dx = _time_reversal_symmetrize(dx.copy(), k_pairs)
        u = cp.empty_like(dx)
        for s in range(2):
            for k in range(nkpts):
                u[s, k] = expm(dx[s, k])
        if isinstance(u0, cp.ndarray):
            u = contract('skpq,skqr->skpr', u0, u)
        return u

    def rotate_mo(self, mo_coeff, u, log=None):
        return contract('skpq,skqr->skpr', mo_coeff, u)

    def accumulate_occ(self, mo_occ, eta):
        f = mo_occ + eta
        f = time_reversal_symmetrize_occupation(self, f)
        if cp.any(f < 0) or cp.any(f > 1):
            raise RuntimeError('Occupation update left the interval [0, 1]')
        return f


def newton(mf):
    if isinstance(mf, _CIAH_KSOSCF_FON):
        return mf

    assert isinstance(mf, khf.KSCF)
    assert isinstance(mf, _SmearingSCF) and hasattr(mf, "sigma")

    if mf.istype('KROHF'):
        raise NotImplementedError
    elif mf.istype('KUHF'):
        cls = _SecondOrderFONKUHF
    elif mf.istype('KGHF'):
        raise NotImplementedError
    elif mf.istype('KRHF'):
        cls = _SecondOrderFONKRHF
    else:
        raise NotImplementedError(f'Smearing SOSCF solver for {mf.__class__}')
    return lib.set_class(cls(mf), (cls, mf.__class__))
