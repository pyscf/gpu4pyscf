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
Second order SCF solver for SCF with fractional occupation number
'''

import math
import numpy as np
import cupy as cp
from cupyx.scipy.linalg import expm
from cupyx.scipy.special import ndtri
from pyscf import lib
from pyscf.scf import chkfile
from pyscf.scf.addons import _fermi_smearing_occ, _gaussian_smearing_occ
from gpu4pyscf.lib import logger
from gpu4pyscf.scf.hf import SCF
from gpu4pyscf.scf.smearing import _SmearingSCF, _smearing_optimize
from gpu4pyscf.scf.soscf import _CIAH_SOSCF, _davidson_cc

def helmert_matrix(n):
    # Return a n*n orthonormal matrix, where the last column is 1/sqrt(n) * vector(1)
    assert n > 0
    H = np.zeros((n, n), dtype = np.float64)
    H[:, -1] = 1 / np.sqrt(n)
    for i in range(1, n):
        H[:i, i - 1] = 1 / np.sqrt(i * (i + 1))
        H[i, i - 1] = -i / np.sqrt(i * (i + 1))

    H = cp.asarray(H)
    return H

def get_occupation_sum_constraint_projector(n):
    if n == 0:
        return cp.empty((0, 0), dtype=np.float64)
    return helmert_matrix(n)[:, :-1]

def get_active_occupation_index(f, zero_occupation_threshold, another_f = None):
    assert isinstance(f, cp.ndarray)
    assert cp.all(f >= 0.0)
    assert cp.all(f <= 1.0)
    mask = (f > zero_occupation_threshold) & (f < 1.0 - zero_occupation_threshold)

    if another_f is not None:
        assert isinstance(another_f, cp.ndarray)
        assert f.shape == another_f.shape
        assert cp.all(another_f >= 0.0)
        assert cp.all(another_f <= 1.0)
        mask |= (another_f > zero_occupation_threshold) & (another_f < 1.0 - zero_occupation_threshold)

    if f.ndim != 1:
        raise NotImplementedError

    return cp.where(mask)

def get_active_rotation_index(f, equal_occupation_threshold):
    assert isinstance(f, cp.ndarray)
    assert cp.all(f >= 0.0)
    assert cp.all(f <= 1.0)

    nmo = f.shape[-1]
    idx_is, idx_js = cp.tril_indices(nmo, -1) # Strictly lower-triangular part

    if f.ndim != 1:
        raise NotImplementedError

    mask = cp.abs(f[idx_is] - f[idx_js]) > equal_occupation_threshold
    idx_is, idx_js = idx_is[mask], idx_js[mask]

    return idx_is, idx_js

class ActiveOccupationRotationSpace:
    def __init__(self, nmo, unrestricted, rotation_idx_is, rotation_idx_js, occupation_idx, mu0, fix_spin):
        assert isinstance(nmo, int) and nmo > 0
        self.nmo = nmo
        self.unrestricted = unrestricted
        self.mu0 = mu0
        self.fix_spin = fix_spin

        if unrestricted:
            assert len(rotation_idx_is) == 2 and len(rotation_idx_js) == 2
            for s in range(2):
                assert isinstance(rotation_idx_is[s], cp.ndarray) and rotation_idx_is[s].dtype == np.int64
                assert isinstance(rotation_idx_js[s], cp.ndarray) and rotation_idx_js[s].dtype == np.int64
                assert rotation_idx_is[s].ndim == 1 and rotation_idx_js[s].ndim == 1
                assert rotation_idx_is[s].shape == rotation_idx_js[s].shape
        else:
            assert isinstance(rotation_idx_is, cp.ndarray) and rotation_idx_is.dtype == np.int64
            assert isinstance(rotation_idx_js, cp.ndarray) and rotation_idx_js.dtype == np.int64
            assert rotation_idx_is.ndim == 1 and rotation_idx_js.ndim == 1
            assert rotation_idx_is.shape == rotation_idx_js.shape
        self.rotation_idx_is = rotation_idx_is
        self.rotation_idx_js = rotation_idx_js

        if unrestricted:
            assert len(occupation_idx) == 2
            for s in range(2):
                assert isinstance(occupation_idx[s], cp.ndarray) and occupation_idx[s].dtype == np.int64
                assert occupation_idx[s].ndim == 1
        else:
            assert isinstance(occupation_idx, cp.ndarray) and occupation_idx.dtype == np.int64
            assert occupation_idx.ndim == 1
        self.occupation_idx = occupation_idx

        if mu0 is None:
            if unrestricted:
                if fix_spin:
                    occupation_sum_constraint_projector = [None] * 2
                    for s in range(2):
                        n_active_f = int(occupation_idx[s].size)
                        occupation_sum_constraint_projector[s] = get_occupation_sum_constraint_projector(n_active_f)
                        assert occupation_sum_constraint_projector[s].shape == (n_active_f, max(n_active_f - 1, 0))
                else:
                    n_active_f = int(occupation_idx[0].size) + int(occupation_idx[1].size)
                    occupation_sum_constraint_projector = get_occupation_sum_constraint_projector(n_active_f)
                    assert occupation_sum_constraint_projector.shape == (n_active_f, max(n_active_f - 1, 0))
            else:
                n_active_f = int(occupation_idx.size)
                occupation_sum_constraint_projector = get_occupation_sum_constraint_projector(n_active_f)
                assert occupation_sum_constraint_projector.shape == (n_active_f, max(n_active_f - 1, 0))
        else:
            occupation_sum_constraint_projector = None
        self.occupation_sum_constraint_projector = occupation_sum_constraint_projector

    @classmethod
    def from_f(cls, f, equal_occupation_threshold, zero_occupation_threshold, mu0, fix_spin, another_f=None):
        nmo = f.shape[-1]
        assert f.ndim == 1 or f.ndim == 2
        if another_f is not None:
            assert f.shape == another_f.shape
        unrestricted = (f.ndim == 2)
        if unrestricted:
            assert f.shape[0] == 2
            rotation_idx_is = [None] * 2
            rotation_idx_js = [None] * 2
            occupation_idx = [None] * 2
            if another_f is None:
                another_f = [None] * 2
            for s in range(2):
                rotation_idx_is[s], rotation_idx_js[s] = get_active_rotation_index(f[s], equal_occupation_threshold)
                occupation_idx[s] = get_active_occupation_index(f[s], zero_occupation_threshold, another_f[s])[0]
        else:
            rotation_idx_is, rotation_idx_js = get_active_rotation_index(f, equal_occupation_threshold)
            occupation_idx = get_active_occupation_index(f, zero_occupation_threshold, another_f)[0]
        return cls(nmo, unrestricted, rotation_idx_is, rotation_idx_js, occupation_idx, mu0, fix_spin)

    def __eq__(self, other):
        if not isinstance(other, ActiveOccupationRotationSpace):
            return NotImplemented
        if self.nmo != other.nmo:
            return False
        if self.unrestricted != other.unrestricted:
            return False

        if np.isscalar(self.mu0) != np.isscalar(other.mu0):
            return False
        if np.isscalar(self.mu0):
            if self.mu0 != other.mu0:
                return False
        else:
            if not np.array_equal(np.asarray(self.mu0), np.asarray(other.mu0)):
                return False

        if self.fix_spin != other.fix_spin:
            return False
        if (self.occupation_sum_constraint_projector is None) != (other.occupation_sum_constraint_projector is None):
            return False
        if self.unrestricted:
            for s in range(2):
                if not (
                    bool(cp.array_equal(self.rotation_idx_is[s], other.rotation_idx_is[s])) and
                    bool(cp.array_equal(self.rotation_idx_js[s], other.rotation_idx_js[s])) and
                    bool(cp.array_equal(self.occupation_idx[s], other.occupation_idx[s]))
                ):
                    return False
            return True
        else:
            return (
                bool(cp.array_equal(self.rotation_idx_is, other.rotation_idx_is)) and
                bool(cp.array_equal(self.rotation_idx_js, other.rotation_idx_js)) and
                bool(cp.array_equal(self.occupation_idx, other.occupation_idx))
            )

    @property
    def n_full_kappa(self):
        if self.unrestricted:
            return (int(self.rotation_idx_is[0].size), int(self.rotation_idx_is[1].size))
        else:
            return int(self.rotation_idx_is.size)

    @property
    def n_active_kappa(self):
        if self.unrestricted:
            return self.n_full_kappa[0] + self.n_full_kappa[1]
        else:
            return self.n_full_kappa

    @property
    def n_full_f(self):
        if self.unrestricted:
            return (int(self.occupation_idx[0].size), int(self.occupation_idx[1].size))
        else:
            return int(self.occupation_idx.size)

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
                assert kappa[s].dtype == np.float64
                assert kappa[s].size == self.n_full_kappa[s]
            kappa = cp.concatenate(kappa)
        else:
            assert isinstance(kappa, cp.ndarray) and kappa.ndim == 1
            assert kappa.dtype == np.float64
            assert kappa.size == self.n_full_kappa

        if self.unrestricted:
            assert len(f) == 2
            for s in range(2):
                assert isinstance(f[s], cp.ndarray) and f[s].ndim == 1
                assert f[s].size == self.occupation_idx[s].size
                assert f[s].dtype == np.float64
        else:
            assert isinstance(f, cp.ndarray) and f.ndim == 1
            assert f.size == self.occupation_idx.size
            assert f.dtype == np.float64
        f = self.apply_occupation_sum_constraint(f)
        return cp.concatenate((kappa, f))

    def unpack(self, vector):
        assert isinstance(vector, cp.ndarray) and vector.ndim == 1
        assert vector.dtype == np.float64
        assert vector.size == self.n_active_kappa + self.n_active_f

        kappa = vector[:self.n_active_kappa]
        if self.unrestricted:
            kappa = (kappa[:self.n_full_kappa[0]], kappa[self.n_full_kappa[0]:])
        f = vector[self.n_active_kappa:]
        f = self.undo_occupation_sum_constraint(f)
        return kappa, f

    def unpack_to_full(self, vector):
        kappa, f = self.unpack(vector)

        if self.unrestricted:
            rotation_generator = cp.zeros((2, self.nmo, self.nmo), dtype=kappa[0].dtype)
            for s in range(2):
                rotation_generator[s, self.rotation_idx_is[s], self.rotation_idx_js[s]] = kappa[s]
                rotation_generator[s, self.rotation_idx_js[s], self.rotation_idx_is[s]] = -kappa[s].conj()

            occupation = cp.zeros((2, self.nmo), dtype=f[0].dtype)
            for s in range(2):
                occupation[s, self.occupation_idx[s]] = f[s]
        else:
            rotation_generator = cp.zeros((self.nmo, self.nmo), dtype=kappa.dtype)
            rotation_generator[self.rotation_idx_is, self.rotation_idx_js] = kappa
            rotation_generator[self.rotation_idx_js, self.rotation_idx_is] = -kappa.conj()

            occupation = cp.zeros(self.nmo, dtype=f.dtype)
            occupation[self.occupation_idx] = f

        return rotation_generator, occupation

def occupation_two(mf):
    if mf.istype('RHF') or mf.istype('KRHF'):
        return 2.0
    else:
        return 1.0

def is_unrestricted(mf):
    if mf.istype('UHF') or mf.istype('KUHF'):
        return True
    else:
        return False

def fock_ao2mo(fock_ao, mo_coeff):
    assert fock_ao.ndim == mo_coeff.ndim
    assert fock_ao.dtype == mo_coeff.dtype
    if mo_coeff.ndim == 2:
        return mo_coeff.conj().T @ fock_ao @ mo_coeff
    else:
        assert mo_coeff.ndim == 3
        assert mo_coeff.shape[0] == 2 and fock_ao.shape[0] == 2
        return cp.asarray((mo_coeff[0].conj().T @ fock_ao[0] @ mo_coeff[0], mo_coeff[1].conj().T @ fock_ao[1] @ mo_coeff[1]))

def get_mo_energy_occupation_from_fock_mo(mf, fock_mo):
    # The purpose of computing mo_energy and obtain a mo_occ from mo_energy is to unlock frozen occupations.
    if mf.smearing_method.lower() == "fermi":
        f_occ = _fermi_smearing_occ
    else:
        f_occ = _gaussian_smearing_occ

    # The diagonalization is necessary, because if two MOs are degenerate, the rotation within degenerate space is missing.
    # The diagonalization serves as canonicalization.
    mo_energy, U = cp.linalg.eigh(fock_mo)
    mo_energy = mo_energy.real
    mo_energy_cpu = cp.asnumpy(mo_energy)

    if is_unrestricted(mf) and mf.fix_spin:
        nocc = mf.nelec
        if mf.mu0 is None:
            mu_a, occa = _smearing_optimize(f_occ, mo_energy_cpu[0], nocc[0], mf.sigma)
            mu_b, occb = _smearing_optimize(f_occ, mo_energy_cpu[1], nocc[1], mf.sigma)
        else:
            if np.isscalar(mf.mu0):
                mu_a = mu_b = mf.mu0
            elif len(mf.mu0) == 2:
                mu_a, mu_b = mf.mu0
            else:
                raise TypeError(f"Unsupported mu0: {mf.mu0}")
            occa = f_occ(mu_a, mo_energy_cpu[0], mf.sigma)
            occb = f_occ(mu_b, mo_energy_cpu[1], mf.sigma)
        mu = (mu_a, mu_b)
        f = cp.asarray((occa, occb))
    else:
        nelectron = mf.mol.nelectron
        nelectron = nelectron / occupation_two(mf)
        assert isinstance(nelectron, float)

        if mf.mu0 is None:
            mu, f = _smearing_optimize(f_occ, mo_energy_cpu.ravel(), nelectron, mf.sigma)
        else:
            mu = mf.mu0
            assert np.isscalar(mu)
            f = f_occ(mu, mo_energy_cpu.ravel(), mf.sigma)
        if is_unrestricted(mf):
            f = f.reshape(2, -1)
        f = cp.asarray(f)

    return mo_energy, U, f, mu

def reset_active_rotation_occupation_space_from_distribution(mf, fock_mo, ref_f):
    _, U, f_from_distribution, _ = get_mo_energy_occupation_from_fock_mo(mf, fock_mo)
    assert f_from_distribution.dtype == np.float64
    assert ref_f.shape == f_from_distribution.shape

    if is_unrestricted(mf):
        assert f_from_distribution.ndim == 2 and f_from_distribution.shape[0] == 2
        f_from_distribution_order_corrected = cp.einsum("sij,sj->si", U * U.conj(), f_from_distribution)
    else:
        assert f_from_distribution.ndim == 1
        f_from_distribution_order_corrected = cp.einsum("ij,j->i", U * U.conj(), f_from_distribution)
    f_from_distribution_order_corrected = cp.clip(f_from_distribution_order_corrected, 0.0, 1.0) # Remove numerical error from einsum
    f_from_distribution = f_from_distribution_order_corrected
    del f_from_distribution_order_corrected

    active_rotation_occupation_space = ActiveOccupationRotationSpace.from_f(
        ref_f, mf.equal_occupation_threshold, mf.zero_occupation_threshold, mf.mu0, mf.fix_spin, f_from_distribution
    )

    return active_rotation_occupation_space

def gen_g_hop_rhf(mf, mo_coeff, mo_occ, fock_ao=None, h1e=None, with_nlc=False, active_rotation_occupation_space=None):
    '''Orbital gradient and Hessian action; NLC is optional for SOSCF.'''
    assert mo_coeff.dtype == np.float64
    assert mo_occ.dtype == np.float64
    assert mo_occ.ndim == 1
    f = mo_occ * 0.5

    if fock_ao is None:
        dm0 = mf.make_rdm1(mo_coeff, mo_occ)
        fock_ao = mf.get_fock(h1e, None, None, dm0)
    fock = fock_ao2mo(fock_ao, mo_coeff)
    fock_diag = fock.diagonal().real

    if active_rotation_occupation_space is None:
        active_rotation_occupation_space = reset_active_rotation_occupation_space_from_distribution(mf, fock, f)

    mf._active_rotation_occupation_space = active_rotation_occupation_space
    p = active_rotation_occupation_space.rotation_idx_is
    q = active_rotation_occupation_space.rotation_idx_js
    fq_minus_fp = f[q] - f[p]

    g_kappa = 2 * fq_minus_fp * fock[p, q]
    active_f = cp.clip(
        f[active_rotation_occupation_space.occupation_idx],
        0.0 + mf.zero_occupation_threshold,
        1.0 - mf.zero_occupation_threshold,
    )

    if mf.smearing_method.lower() == 'fermi':
        dSdf = cp.log(active_f) - cp.log1p(-active_f)
        d2Sdf2 = 1 / (active_f * (1.0 - active_f))
    else:
        # f = erfc(inv_erfc_f)/2, using ndtri to avoid cancellation in erfinv(1 - f).
        inv_erfc_f = ndtri(active_f) / np.sqrt(2.0)
        dSdf = inv_erfc_f
        d2Sdf2 = np.sqrt(np.pi) * cp.exp(inv_erfc_f**2)

    g_f = fock_diag[active_rotation_occupation_space.occupation_idx] + mf.sigma * dSdf
    if mf.mu0 is not None:
        g_f -= mf.mu0

    g = active_rotation_occupation_space.pack(g_kappa, g_f)

    vind = mf.gen_response(mo_coeff, mo_occ, singlet=None, hermi=1, with_nlc=with_nlc)

    def h_op(x):
        rotation_generator, eta = active_rotation_occupation_space.unpack_to_full(x)
        dm1 = 2 * (rotation_generator * f[None, :] - f[:, None] * rotation_generator + cp.diag(eta))
        dm1_ao = mo_coeff @ dm1 @ mo_coeff.conj().T
        v1_ao = vind(dm1_ao)
        v1 = fock_ao2mo(v1_ao, mo_coeff)

        # The Hessian needs to be symmetric.
        # Using the diagonal approximation of MO Fock matrix here is an easy way to get a symmetric approximated Hessian.
        fock_rotation_commutator = (fock_diag[p] - fock_diag[q]) * rotation_generator[p, q]
        x_kappa = 2 * (fq_minus_fp * (fock_rotation_commutator + v1[p, q]) + (eta[q] - eta[p]) * fock[p, q])

        # Cannot use the diagonal approximation of MO Fock matrix, because the diagonal of commutator is zero.
        fock_rotation_commutator = fock @ rotation_generator - rotation_generator @ fock
        x_f = cp.diag(fock_rotation_commutator + v1).real
        x_f = x_f[active_rotation_occupation_space.occupation_idx]
        x_f += mf.sigma * d2Sdf2 * eta[active_rotation_occupation_space.occupation_idx]

        return active_rotation_occupation_space.pack(x_kappa, x_f)

    hdiag_kappa = 2 * fq_minus_fp * (fock_diag[p] - fock_diag[q])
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
            # What we want to apply is (P.T @ diag(shifted_hdiag_f) @ P)^-1 @ eta
            # Using a diagonal approximation to (P.T @ diag(shifted_hdiag_f) @ P) breaks \sum eta = 0 constraint, and indeed yields worse convergence.
            # It can be determined from
            # 1^T @ P @ eta = 0, P^T @ P = I, P^T @ 1 = 0, new_eta = (P^T @ Hdiag @ P)^-1 @ eta
            # that
            # P @ new_eta = Hdiag^-1 @ (P @ eta - (1^T @ Hdiag^-1 @ P @ eta) / (1^T @ Hdiag^-1 @ 1) * 1)
            # Where the P and P^T are applied in pack and unpack functions
            if eta.size > 0:
                eta -= (cp.sum(eta) / cp.sum(inv_shifted_hdiag_f)) * inv_shifted_hdiag_f
        return active_rotation_occupation_space.pack(kappa, eta)

    return g, h_op, hdiag_op

def gen_g_hop_uhf(mf, mo_coeff, mo_occ, fock_ao=None, h1e=None, with_nlc=False, active_rotation_occupation_space=None):
    '''Orbital gradient and Hessian action; NLC is optional for SOSCF.'''
    assert mo_coeff.dtype == np.float64
    assert mo_occ.dtype == np.float64
    assert mo_coeff.ndim == 3 and mo_coeff.shape[0] == 2
    assert mo_occ.ndim == 2 and mo_occ.shape[0] == 2
    f = mo_occ

    if fock_ao is None:
        dm0 = mf.make_rdm1(mo_coeff, mo_occ)
        fock_ao = mf.get_fock(h1e, None, None, dm0)
    fock = fock_ao2mo(fock_ao, mo_coeff)
    fock_diag = fock.diagonal(axis1=-2, axis2=-1).real

    if active_rotation_occupation_space is None:
        active_rotation_occupation_space = reset_active_rotation_occupation_space_from_distribution(mf, fock, f)

    mf._active_rotation_occupation_space = active_rotation_occupation_space
    ps = active_rotation_occupation_space.rotation_idx_is
    qs = active_rotation_occupation_space.rotation_idx_js
    fq_minus_fp = (f[0, qs[0]] - f[0, ps[0]], f[1, qs[1]] - f[1, ps[1]])

    g_kappa = (2 * fq_minus_fp[0] * fock[0, ps[0], qs[0]], 2 * fq_minus_fp[1] * fock[1, ps[1], qs[1]])

    active_f = cp.concatenate((f[0, active_rotation_occupation_space.occupation_idx[0]], f[1, active_rotation_occupation_space.occupation_idx[1]]))
    active_f = cp.clip(
        active_f,
        0.0 + mf.zero_occupation_threshold,
        1.0 - mf.zero_occupation_threshold,
    )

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

    g_f = [
        fock_diag[0, active_rotation_occupation_space.occupation_idx[0]] + mf.sigma * dSdf[0],
        fock_diag[1, active_rotation_occupation_space.occupation_idx[1]] + mf.sigma * dSdf[1],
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

    def h_op(x):
        rotation_generator, eta = active_rotation_occupation_space.unpack_to_full(x)
        dm1 = rotation_generator * f[:, None, :] - f[:, :, None] * rotation_generator
        dm1[0] += cp.diag(eta[0])
        dm1[1] += cp.diag(eta[1])
        dm1_ao = cp.asarray((mo_coeff[0] @ dm1[0] @ mo_coeff[0].conj().T, mo_coeff[1] @ dm1[1] @ mo_coeff[1].conj().T))
        v1_ao = vind(dm1_ao)
        v1 = fock_ao2mo(v1_ao, mo_coeff)

        # The Hessian needs to be symmetric.
        # Using the diagonal approximation of MO Fock matrix here is an easy way to get a symmetric approximated Hessian.
        x_kappa = [None] * 2
        for s in range(2):
            fock_rotation_commutator = (fock_diag[s, ps[s]] - fock_diag[s, qs[s]]) * rotation_generator[s, ps[s], qs[s]]
            x_kappa[s] = 2 * (fq_minus_fp[s] * (fock_rotation_commutator + v1[s, ps[s], qs[s]]) + (eta[s, qs[s]] - eta[s, ps[s]]) * fock[s, ps[s], qs[s]])

        # Cannot use the diagonal approximation of MO Fock matrix, because the diagonal of commutator is zero.
        x_f = [None] * 2
        for s in range(2):
            fock_rotation_commutator = fock[s] @ rotation_generator[s] - rotation_generator[s] @ fock[s]
            x_f_s = (fock_rotation_commutator + v1[s]).diagonal(axis1=-2, axis2=-1).real
            x_f_s = x_f_s[active_rotation_occupation_space.occupation_idx[s]]
            x_f_s += mf.sigma * d2Sdf2[s] * eta[s, active_rotation_occupation_space.occupation_idx[s]]
            x_f[s] = x_f_s

        return active_rotation_occupation_space.pack(x_kappa, x_f)

    hdiag_kappa = (2 * fq_minus_fp[0] * (fock_diag[0, ps[0]] - fock_diag[0, qs[0]]), 2 * fq_minus_fp[1] * (fock_diag[1, ps[1]] - fock_diag[1, qs[1]]))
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

        # See rhf part for the correction formula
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

def scale_ah_step_preserve_occupation_range(mf, mo_occ, dx, accumulated_dx, active_rotation_occupation_space):
    scale = 1.0
    dxmax = abs(dx).max()
    if dxmax > mf.max_stepsize:
        scale = min(scale, float(mf.max_stepsize / dxmax))

    _, df = active_rotation_occupation_space.unpack_to_full(dx)
    maximum = abs(df).max()
    if maximum > mf.max_occupation_step:
        scale = min(scale, float(mf.max_occupation_step / maximum))

    assert mo_occ.dtype == np.float64
    f = mo_occ * (1 / occupation_two(mf))
    assert isinstance(accumulated_dx, (float, cp.ndarray))
    if isinstance(accumulated_dx, cp.ndarray):
        _, accumulated_df = active_rotation_occupation_space.unpack_to_full(accumulated_dx)
        f = f + accumulated_df

    assert 0.0 < mf.occupation_fraction_to_boundary < 1.0
    positive_mask = df > 0
    negative_mask = df < 0
    if cp.any(positive_mask):
        boundary_distance_ratio = cp.min((1.0 - f[positive_mask]) / df[positive_mask])
        scale = min(scale, float(mf.occupation_fraction_to_boundary * boundary_distance_ratio))
    if cp.any(negative_mask):
        boundary_distance_ratio = cp.min(-f[negative_mask] / df[negative_mask])
        scale = min(scale, float(mf.occupation_fraction_to_boundary * boundary_distance_ratio))

    scale = max(0., scale)
    return scale

def freeze_outofbound_occupation_direction(mf, mo_occ, dx, accumulated_dx, current_active_rotation_occupation_space):
    """Temporarily constrain boundary components that block an AH trial."""
    _, df = current_active_rotation_occupation_space.unpack_to_full(dx)
    f = mo_occ * (1 / occupation_two(mf))
    assert isinstance(accumulated_dx, (float, cp.ndarray))
    if isinstance(accumulated_dx, cp.ndarray):
        _, accumulated_df = current_active_rotation_occupation_space.unpack_to_full(accumulated_dx)
        f = f + accumulated_df

    space_to_freeze = (
        ((f <= mf.zero_occupation_threshold) & (df < 0) & (f < -df * mf.freeze_occupation_step_ratio))
        | ((f >= 1 - mf.zero_occupation_threshold) & (df > 0) & (1 - f < df * mf.freeze_occupation_step_ratio))
    )
    if current_active_rotation_occupation_space.unrestricted:
        assert f.ndim == 2 and f.shape[0] == 2
        new_occupation_idx = [None] * 2
        space_unchanged = True
        for s in range(2):
            space_to_keep = ~space_to_freeze[s, current_active_rotation_occupation_space.occupation_idx[s]]
            new_occupation_idx[s] = current_active_rotation_occupation_space.occupation_idx[s][space_to_keep]
            space_unchanged &= bool(cp.all(space_to_keep))
    else:
        assert f.ndim == 1
        space_to_keep = ~space_to_freeze[current_active_rotation_occupation_space.occupation_idx]
        new_occupation_idx = current_active_rotation_occupation_space.occupation_idx[space_to_keep]
        space_unchanged = bool(cp.all(space_to_keep))

    if space_unchanged:
        return current_active_rotation_occupation_space
    else:
        return ActiveOccupationRotationSpace(
            current_active_rotation_occupation_space.nmo,
            current_active_rotation_occupation_space.unrestricted,
            current_active_rotation_occupation_space.rotation_idx_is,
            current_active_rotation_occupation_space.rotation_idx_js,
            new_occupation_idx,
            mf.mu0,
            mf.fix_spin,
        )

def _rotate_orb_cc(mf, h1e, s1e, conv_tol_grad=None, verbose=None):
    log = logger.new_logger(mf, verbose)

    if conv_tol_grad is None:
        conv_tol_grad = (mf.conv_tol*.1)**.5
        #TODO: dynamically adjust max_stepsize, as done in mc1step.py

    t3m = log.init_timer()
    u = eta = g_kf = g_orb = norm_gorb = dxi = kfcount = jkcount = None
    active_rotation_occupation_space = reset_space = None
    dm0 = vhf0 = None
    g_op = lambda: g_orb
    while True:
        mo_coeff, mo_occ, dm0, vhf0, e_tot, restart_ah = (yield u, eta, g_kf, kfcount, jkcount, dm0, vhf0)
        if restart_ah:
            u = eta = g_kf = g_orb = norm_gorb = dxi = kfcount = jkcount = None
            active_rotation_occupation_space = reset_space = None
        fock_ao = mf.get_fock(h1e, s1e, vhf0, dm0)

        previous_active_rotation_occupation_space = active_rotation_occupation_space
        if reset_space is not None:
            active_rotation_occupation_space = reset_space
            g_kf, h_op, precond = mf.gen_g_hop(mo_coeff, mo_occ, fock_ao, active_rotation_occupation_space=active_rotation_occupation_space)
        else:
            g_kf, h_op, precond = mf.gen_g_hop(mo_coeff, mo_occ, fock_ao)
            active_rotation_occupation_space = mf._active_rotation_occupation_space
        reset_space = None
        if g_orb is not None and not active_rotation_occupation_space == previous_active_rotation_occupation_space:
            log.debug('    Restart AH because the FON active_rotation_occupation_space changed')
            g_orb = dxi = None
        norm_gkf = cp.linalg.norm(g_kf)
        if g_orb is None:
            log.debug('    |g|= %4.3g (keyframe)', norm_gkf)
            kf_trust_region = mf.kf_trust_region
            x0_guess = g_kf
        else:
            norm_dg = cp.linalg.norm(g_kf-g_orb)
            log.debug('    |g|= %4.3g (keyframe), |g-correction|= %4.3g',
                      norm_gkf, norm_dg)
            kf_trust_region = min(max(norm_gorb/(norm_dg+1e-9), mf.kf_trust_region), 10)
            log.debug1('Set  kf_trust_region = %g', kf_trust_region)
            x0_guess = dxi if (dxi is not None and cp.linalg.norm(dxi) > mf.ah_lindep) else g_kf
        g_orb = g_kf
        norm_gorb = norm_gkf

        problem_size = g_orb.size
        if cp.iscomplexobj(g_orb):
            # With real Davidson coefficients, N complex rotations span up to 2N
            # real directions. Using N would stop at an incomplete subspace.
            problem_size *= 2
        assert problem_size > 0

        ah_conv_tol = min(norm_gorb**2, mf.ah_conv_tol)
        # increase the AH accuracy when approach convergence
        ah_start_cycle = mf.ah_start_cycle
        imic = 0
        dr = 0.
        u = 1.
        eta = 0.
        ukf = None
        eta_kf = None
        jkcount = 0
        kfcount = 0
        ikf = 0
        ihop = 0

        for ah_end, ihop, w, dxi, hdxi, residual, seig \
                in _davidson_cc(h_op, g_op, precond, x0_guess,
                                tol=ah_conv_tol, max_cycle=mf.ah_max_cycle,
                                lindep=mf.ah_lindep, verbose=log):
            norm_residual = cp.linalg.norm(residual)
            ah_start_tol = min(norm_gorb*5, mf.ah_start_tol)
            if (ah_end or ihop == mf.ah_max_cycle or # make sure to use the last step
                ((norm_residual < ah_start_tol) and (ihop >= ah_start_cycle)) or
                (seig < mf.ah_lindep)):
                imic += 1
                dxmax = abs(dxi).max()
                if eta_kf is not None:
                    mo_occ_kf = mf.accumulate_occ(mo_occ, eta_kf)
                else:
                    mo_occ_kf = mo_occ
                scale = scale_ah_step_preserve_occupation_range(mf, mo_occ_kf, dxi, dr, active_rotation_occupation_space)
                if scale < mf.zero_occupation_threshold:
                    reduced_space = mf.freeze_outofbound_occupation_direction(mo_occ_kf, dxi, dr, active_rotation_occupation_space)
                    if reduced_space != active_rotation_occupation_space:
                        log.debug('    Freeze %d boundary occupations for the next macroiteration',
                                  active_rotation_occupation_space.n_active_f - reduced_space.n_active_f)
                        reset_space = reduced_space
                        break
                if ihop == problem_size:
                    log.debug1('... Hx=g fully converged for small systems')
                if scale < 1:
                    log.debug1('... scale rotation/occupation size %g', scale)
                    dxi *= scale
                    hdxi *= scale

                dr = dr + dxi
                g_orb = g_orb + hdxi
                norm_dr = cp.linalg.norm(dr)
                norm_gorb = cp.linalg.norm(g_orb)
                norm_dxi = cp.linalg.norm(dxi)
                log.debug('    imic %d(%d)  |g|= %4.3g  |dxi|= %4.3g  '
                          'max(|x|)= %4.3g  |dr|= %4.3g  eig= %4.3g  seig= %4.3g',
                          imic, ihop, norm_gorb, norm_dxi,
                          dxmax, norm_dr, w, seig)

                max_cycle = max(mf.max_cycle_inner,
                                mf.max_cycle_inner-int(math.log(norm_gkf+1e-9)*2))
                log.debug1('Set ah_start_tol %g, ah_start_cycle %d, max_cycle %d',
                           ah_start_tol, ah_start_cycle, max_cycle)
                ikf += 1
                if imic > 3 and norm_gorb > norm_gkf*mf.ah_grad_trust_region:
                    g_orb = g_orb - hdxi
                    dr -= dxi
                    norm_gorb = cp.linalg.norm(g_orb)
                    log.debug('|g| >> keyframe, Restore previouse step')
                    break

                elif (imic >= max_cycle or norm_gorb < conv_tol_grad/mf.ah_grad_trust_region):
                    break

                elif (ikf > 2 and # avoid frequent keyframe
                      #TODO: replace it with keyframe_scheduler
                      (ikf >= max(mf.kf_interval, mf.kf_interval-math.log(norm_dr+1e-9)) or
                       # Insert keyframe if the keyframe and the estimated g_orb are too different
                       norm_gorb < norm_gkf/kf_trust_region)):
                    ikf = 0
                    du, deta = mf._active_rotation_occupation_space.unpack_to_full(dr)
                    u = mf.update_rotate_matrix(du, mo_occ, mo_coeff=mo_coeff)
                    eta = deta
                    if ukf is not None:
                        u = mf.rotate_mo(ukf, u)
                    if eta_kf is not None:
                        eta += eta_kf
                    mo1 = mf.rotate_mo(mo_coeff, u)
                    mo_occ1 = mf.accumulate_occ(mo_occ, eta)
                    dm = mf.make_rdm1(mo1, mo_occ1)
                    # use mf._scf.get_veff to avoid density-fit mf polluting get_veff
                    vhf0 = mf._scf.get_veff(mf._scf.mol, dm, dm_last=dm0, vhf_last=vhf0)
                    dm0 = dm
                    # Use API to compute fock instead of "fock=h1e+vhf0". This is because get_fock
                    # is the hook being overloaded in many places.
                    fock_ao = mf.get_fock(h1e, s1e, vhf0, dm0)
                    g_kf1 = mf.gen_g_hop(mo1, mo_occ1, fock_ao, active_rotation_occupation_space=active_rotation_occupation_space)[0]
                    norm_gkf1 = cp.linalg.norm(g_kf1)
                    norm_dg = cp.linalg.norm(g_kf1-g_orb)
                    jkcount += 1
                    kfcount += 1
                    if log.verbose >= logger.DEBUG:
                        e_tot, e_last = mf._scf.energy_tot(dm, h1e, vhf0), e_tot
                        log.debug('Adjust keyframe g_orb to |g|= %4.3g  '
                                  '|g-correction|=%4.3g  E=%.12g dE=%.5g',
                                  norm_gkf1, norm_dg, e_tot, e_tot-e_last)

                    if (norm_dg < norm_gorb*mf.ah_grad_trust_region  # kf not too diff
                        #or norm_gkf1 < norm_gkf  # grad is decaying
                        # close to solution
                        or norm_gkf1 < conv_tol_grad*mf.ah_grad_trust_region):
                        kf_trust_region = min(max(norm_gorb/(norm_dg+1e-9), mf.kf_trust_region), 10)
                        log.debug1('Set kf_trust_region = %g', kf_trust_region)
                        g_orb = g_kf = g_kf1
                        norm_gorb = norm_gkf = norm_gkf1
                        ukf = u
                        eta_kf = eta
                        dr[:] = 0
                    else:
                        g_orb = g_orb - hdxi
                        dr -= dxi
                        norm_gorb = cp.linalg.norm(g_orb)
                        log.debug('Out of trust region. Restore previouse step')
                        break

        if ihop > 0:
            if isinstance(dr, float): # It happens when the step scale is small and the active_rotation_occupation_space is reset.
                assert dr == 0.0
                dr = cp.zeros_like(dxi)
            du, deta = mf._active_rotation_occupation_space.unpack_to_full(dr)
            u = mf.update_rotate_matrix(du, mo_occ, mo_coeff=mo_coeff)
            if ukf is not None:
                u = mf.rotate_mo(ukf, u)
            eta = deta
            if eta_kf is not None:
                eta += eta_kf
            dr[:] = 0
            mo1 = mf.rotate_mo(mo_coeff, u)
            mo_occ1 = mf.accumulate_occ(mo_occ, eta)
            dm = mf.make_rdm1(mo1, mo_occ1)
            jkcount += ihop + 1
            log.debug('    tot inner=%d  %d JK  |g|= %4.3g  |u-1|= %4.3g',
                      imic, jkcount, norm_gorb, cp.linalg.norm(dr))
        h_op = precond = None
        t3m = log.timer('aug_hess in %d inner iters' % imic, *t3m)

def get_free_energy(mf, e_tot, mo_occ):
    kpts = getattr(mf, 'kpts', [[0,0,0]])
    nkpts = len(kpts)
    f = mo_occ * (1 / occupation_two(mf))
    f = f[(f>0) & (f<1)]
    if mf.smearing_method.lower() == 'fermi':
        entropy = -cp.sum(f * cp.log(f) + (1.0 - f) * cp.log1p(-f))
    else:
        inv_erfc_f = ndtri(f) / np.sqrt(2.0)
        entropy = cp.sum(cp.exp(-inv_erfc_f**2)) / (2 * np.sqrt(np.pi))
    entropy *= occupation_two(mf) / nkpts
    mf.entropy = float(entropy)
    mf.e_free = e_tot - mf.sigma * mf.entropy
    mf.e_zero = e_tot - mf.sigma * mf.entropy * 0.5

    # Preserve PySCF's Helmholtz bookkeeping; optimize the grand potential at fixed mu.
    if mf.mu0 is not None:
        if is_unrestricted(mf):
            if np.isscalar(mf.mu0):
                mu_a = mu_b = mf.mu0
            elif len(mf.mu0) == 2:
                mu_a, mu_b = mf.mu0
            else:
                raise TypeError(f"Unsupported mu0: {mf.mu0}")
            grand_potential = mf.e_free - (float(mu_a) * float(cp.sum(mo_occ[0])) + float(mu_b) * float(cp.sum(mo_occ[1]))) / nkpts
        else:
            assert np.isscalar(mf.mu0)
            grand_potential = mf.e_free - float(mf.mu0) * float(cp.sum(mo_occ)) / nkpts
        return grand_potential
    else:
        return mf.e_free

def kernel(mf, mo_coeff=None, mo_occ=None, dm=None,
           conv_tol=1e-10, conv_tol_grad=None, max_cycle=50, dump_chk=True,
           callback=None, verbose=logger.NOTE):
    log = logger.new_logger(mf, verbose)
    cput0 = log.init_timer()
    energy_label = 'Free energy' if mf.mu0 is None else 'Grand potential'
    mol = mf._scf.mol
    assert mol is mf.mol

    if conv_tol_grad is None:
        conv_tol_grad = conv_tol**.5
        log.info('Set conv_tol_grad to %g', conv_tol_grad)

    # call mf._scf.get_hcore, mf._scf.get_ovlp because they might be overloaded
    h1e = mf._scf.get_hcore(mol)
    s1e = mf._scf.get_ovlp(mol)
    x_orth = mf._scf.check_linear_dependency(s1e, log)
    s1e = None

    if mo_coeff is not None and mo_occ is not None:
        dm = mf.make_rdm1(mo_coeff, mo_occ)
        # call mf._scf.get_veff, to avoid "newton().density_fit()" polluting get_veff
        vhf = mf._scf.get_veff(mol, dm)
        fock = mf.get_fock(h1e, s1e, vhf, dm, level_shift_factor=0)
        mo_energy, mo_tmp = mf.eig(fock, s1e, x=x_orth)
        mf.get_occ(mo_energy, mo_tmp)
        mo_tmp = None
    else:
        if dm is None:
            dm = mf.get_init_guess(mol, mf.init_guess)
        vhf = mf._scf.get_veff(mol, dm)
        fock = mf.get_fock(h1e, s1e, vhf, dm, level_shift_factor=0)
        mo_energy, mo_coeff = mf.eig(fock, s1e, x=x_orth)
        mo_occ = mf.get_occ(mo_energy, mo_coeff)
        dm, dm_last = mf.make_rdm1(mo_coeff, mo_occ), dm
        vhf = mf._scf.get_veff(mol, dm, dm_last=dm_last, vhf_last=vhf)

    # Save mo_coeff and mo_occ because they are needed by function rotate_mo
    mf.mo_coeff, mf.mo_occ = mo_coeff, mo_occ

    e_tot = mf._scf.energy_tot(dm, h1e, vhf)
    e_free = get_free_energy(mf, e_tot, mo_occ)
    fock = mf.get_fock(h1e, s1e, vhf, dm, level_shift_factor=0)
    gradient = mf.gen_g_hop(mo_coeff, mo_occ, fock)[0]
    g_kappa, g_f = mf._active_rotation_occupation_space.unpack(gradient)
    if mf._active_rotation_occupation_space.unrestricted:
        g_kappa, g_f = cp.concatenate(g_kappa), cp.concatenate(g_f)
    norm_gorb = cp.linalg.norm(g_kappa)
    norm_gocc = cp.linalg.norm(g_f)
    log.info('Initial guess E= %.15g  %s= %.15g  |g_orb|= %g  |g_occ|= %g',
             e_tot, energy_label, e_free, norm_gorb, norm_gocc)

    if dump_chk and mf.chkfile:
        chkfile.save_mol(mol, mf.chkfile)
    # Copy the integral file to soscf object to avoid the integrals being
    # cached twice.
    if mol is mf.mol and not getattr(mf, 'with_df', None) and hasattr(mf._scf, '_eri'):
        mf._eri = mf._scf._eri

    rotaiter = _rotate_orb_cc(mf, h1e, s1e, conv_tol_grad, verbose=log)
    next(rotaiter)  # start the iterator
    kftot = jktot = 0
    norm_gorb = 0.
    scf_conv = False
    cput1 = log.timer('initializing second order scf', *cput0)

    restart_ah = False
    for imacro in range(max_cycle):
        u, eta, g_orb, kfcount, jkcount, dm_last, vhf = \
                rotaiter.send((mo_coeff, mo_occ, dm, vhf, e_tot, restart_ah))
        restart_ah = False
        kftot += kfcount + 1
        jktot += jkcount + 1

        last_e_free = e_free
        norm_gorb = cp.linalg.norm(g_orb)
        mo_coeff = mf.rotate_mo(mo_coeff, u, log)
        mo_occ = mf.accumulate_occ(mo_occ, eta)
        dm = mf.make_rdm1(mo_coeff, mo_occ)
        vhf = mf._scf.get_veff(mol, dm, dm_last=dm_last, vhf_last=vhf)
        fock = mf.get_fock(h1e, s1e, vhf, dm, level_shift_factor=0)
        gradient = mf.gen_g_hop(mo_coeff, mo_occ, fock)[0]
        g_kappa, g_f = mf._active_rotation_occupation_space.unpack(gradient)
        if mf._active_rotation_occupation_space.unrestricted:
            g_kappa, g_f = cp.concatenate(g_kappa), cp.concatenate(g_f)
        norm_gorb = cp.linalg.norm(gradient)
        norm_gorb = cp.linalg.norm(g_kappa)
        norm_gocc = cp.linalg.norm(g_f)
        # NOTE: DO NOT change the initial guess mo_occ, mo_coeff
        if mf.verbose >= logger.DEBUG:
            mo_energy, mo_tmp = mf.eig(fock, s1e, x=x_orth)
            mf.get_occ(mo_energy, mo_tmp)
            # call mf._scf.energy_tot for dft, because the (dft).get_veff step saved _exc in mf._scf
        e_tot = mf._scf.energy_tot(dm, h1e, vhf)
        e_free = get_free_energy(mf, e_tot, mo_occ)

        log.info('macro= %d  E= %.15g  %s= %.15g  delta_free_energy= %g  |g_orb|= %g  |g_occ|= %g  %d KF %d JK',
                 imacro, e_tot, energy_label, e_free, e_free-last_e_free, norm_gorb, norm_gocc, kfcount+1, jkcount)
        cput1 = log.timer('cycle= %d'%(imacro+1), *cput1)

        restart_ah = False
        if callable(mf.check_convergence):
            scf_conv = mf.check_convergence(locals())
        elif abs(e_free-last_e_free) < conv_tol and norm_gorb < conv_tol_grad:
            fock_mo = mf.fock_ao2mo(fock, mo_coeff)
            mo_energy, U, new_f, _ = mf.get_mo_energy_occupation_from_fock_mo(fock_mo)
            new_mo_occ = new_f * occupation_two(mf)
            new_dm_mo = (U * new_mo_occ[..., None, :]) @ U.conj().swapaxes(-1, -2)
            old_dm_mo = cp.zeros_like(new_dm_mo)
            idx_diagonal = cp.arange(mo_occ.shape[-1])
            old_dm_mo[..., idx_diagonal, idx_diagonal] = mo_occ
            norm_occ_error = cp.linalg.norm(new_dm_mo - old_dm_mo)
            log.info('Smearing MO density fixed-point error = %g', norm_occ_error)
            scf_conv = bool(norm_occ_error < conv_tol_grad)

            if not scf_conv:
                # A restricted AH solve can converge with frozen, incorrect occupations.
                # Restore the distribution and restart at this new physical density.
                mo_coeff = mf.rotate_mo(mo_coeff, U)
                mo_occ = new_mo_occ
                dm_last = dm
                dm = mf.make_rdm1(mo_coeff, mo_occ)
                vhf = mf._scf.get_veff(mol, dm, dm_last=dm_last, vhf_last=vhf)
                e_tot = mf._scf.energy_tot(dm, h1e, vhf)
                e_free = get_free_energy(mf, e_tot, mo_occ)
                restart_ah = True
                log.info('Restart SOSCF with updated occupation distribution')

        if dump_chk:
            mf.dump_chk(locals())

        if callable(callback):
            callback(locals())

        if scf_conv:
            break

    if callable(callback):
        callback(locals())

    rotaiter.close()
    if not mf.canonicalization:
        log.info("For SOSCF with smearing, canonicalization is turned on regardless of mf.canonicalization option.")
    fock_mo = mf.fock_ao2mo(fock, mo_coeff)
    mo_energy, U, f, _ = mf.get_mo_energy_occupation_from_fock_mo(fock_mo)
    mo_coeff = mf.rotate_mo(mo_coeff, U)
    mo_occ = f * occupation_two(mf)
    log.info('macro X = %d  E=%.15g  %s=%.15g  |g_orb|= %g  |g_occ|= %g  total %d KF %d JK',
             imacro+1, e_tot, energy_label, e_free, norm_gorb, norm_gocc, kftot+1, jktot+1)
    mf.cycles = imacro + 1

    return scf_conv, e_tot, mo_energy, mo_coeff, mo_occ

# A tag to label the derived SCF class
class _CIAH_SOSCF_FON(_CIAH_SOSCF):
    equal_occupation_threshold = 1e-8
    zero_occupation_threshold = 1e-8
    freeze_occupation_step_ratio = 1e3 # If a occupation step times this value step outside the [0,1] occupation range, the exceed dimension is frozen.
    max_occupation_step = 0.1
    occupation_fraction_to_boundary = 0.95

    _keys = {
        'equal_occupation_threshold',
        'zero_occupation_threshold',
        'freeze_occupation_step_ratio',
        'max_occupation_step',
        'occupation_fraction_to_boundary',
        *_CIAH_SOSCF._keys,
    }

    def kernel(self, mo_coeff=None, mo_occ=None, dm0=None):
        if mo_coeff is None: mo_coeff = self.mo_coeff
        if mo_occ is None: mo_occ = self.mo_occ
        cput0 = logger.init_timer(self)
        self.build(self.mol)
        self.dump_flags()

        self.converged, self.e_tot, \
                self.mo_energy, self.mo_coeff, self.mo_occ = \
                kernel(self, mo_coeff, mo_occ, dm0, conv_tol=self.conv_tol,
                       conv_tol_grad=self.conv_tol_grad,
                       max_cycle=self.max_cycle,
                       callback=self.callback, verbose=self.verbose)

        logger.timer(self, 'Second order SCF with smearing', *cput0)
        self._finalize()
        return self.e_tot

    gen_g_hop = gen_g_hop_rhf

    def fock_ao2mo(self, fock_ao, mo_coeff):
        return fock_ao2mo(fock_ao, mo_coeff)

    def get_mo_energy_occupation_from_fock_mo(self, fock_mo):
        return get_mo_energy_occupation_from_fock_mo(self, fock_mo)

    def freeze_outofbound_occupation_direction(self, mo_occ, dx, accumulated_dx, current_active_rotation_occupation_space):
        return freeze_outofbound_occupation_direction(self, mo_occ, dx, accumulated_dx, current_active_rotation_occupation_space)

    def update_rotate_matrix(self, dx, mo_occ, u0=1, mo_coeff=None):
        nmo = mo_occ.shape[-1]
        assert dx.shape == (nmo, nmo)
        u = expm(dx)
        if isinstance(u0, cp.ndarray):
            u = u0.dot(u)
        return u

    def rotate_mo(self, mo_coeff, u, log=None):
        return mo_coeff.dot(u)

    def accumulate_occ(self, mo_occ, eta):
        f = mo_occ * 0.5 + eta
        if cp.any(f < 0) or cp.any(f > 1):
            raise RuntimeError('Occupation update left the interval [0, 1]')
        return 2 * f

    def to_cpu(self):
        raise NotImplementedError

    def approx_hessian(self, auxbasis=None, with_df=None, only_dfj=False):
        '''Approximate the orbital Hessian using density fitting integrals.'''
        import gpu4pyscf.df.df_jk
        logger.debug(self, 'Approximate the orbital hessian using DF integrals')
        return gpu4pyscf.df.df_jk.density_fit(self, auxbasis, with_df, only_dfj)


class _SecondOrderFONUHF(_CIAH_SOSCF_FON):
    gen_g_hop = gen_g_hop_uhf

    def update_rotate_matrix(self, dx, mo_occ, u0=1, mo_coeff=None):
        nmo = mo_occ.shape[-1]
        assert dx.shape == (2, nmo, nmo)
        u = cp.asarray((expm(dx[0]), expm(dx[1])))
        if isinstance(u0, cp.ndarray):
            u = cp.asarray((u0[0] @ u[0], u0[1] @ u[1]))
        return u

    def rotate_mo(self, mo_coeff, u, log=None):
        mo = cp.asarray((mo_coeff[0].dot(u[0]),
                         mo_coeff[1].dot(u[1])))
        return mo

    def accumulate_occ(self, mo_occ, eta):
        f = mo_occ + eta
        if cp.any(f < 0) or cp.any(f > 1):
            raise RuntimeError('Occupation update left the interval [0, 1]')
        return f

class _SecondOrderFONRHF(_CIAH_SOSCF_FON):
    gen_g_hop = gen_g_hop_rhf

def newton(mf):
    if isinstance(mf, _CIAH_SOSCF_FON):
        return mf

    assert isinstance(mf, SCF)
    assert isinstance(mf, _SmearingSCF) and hasattr(mf, "sigma")

    if mf.istype('ROHF'):
        raise NotImplementedError
    elif mf.istype('UHF'):
        cls = _SecondOrderFONUHF
    elif mf.istype('GHF'):
        raise NotImplementedError
    elif mf.istype('RDHF'):
        raise NotImplementedError
    elif mf.istype('DHF'):
        raise NotImplementedError
    else:
        cls = _SecondOrderFONRHF
    return lib.set_class(cls(mf), (cls, mf.__class__))
