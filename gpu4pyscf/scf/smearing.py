# Copyright 2021-2025 The PySCF Developers. All Rights Reserved.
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

import numpy as np
import cupy as cp
import scipy
from scipy.special import log_ndtr, logsumexp
from pyscf import __config__, lib
from pyscf.scf import addons as cpu_addons
from pyscf.scf.addons import (_fermi_smearing_occ, _gaussian_smearing_occ,
                              _get_fermi)
from pyscf.pbc.tools import print_mo_energy_occ
from gpu4pyscf.lib import logger

SMEARING_METHOD = getattr(__config__, "pbc_scf_addons_smearing_method", "fermi")

def _get_grad_tril(mo_coeff, mo_occ, fock):
    f_mo = mo_coeff.conj().T.dot(fock).dot(mo_coeff)
    return f_mo[cp.tril_indices_from(f_mo, -1)]

def smearing(mf, sigma=None, method=SMEARING_METHOD, mu0=None, fix_spin=False):
    """Fermi-Dirac or Gaussian smearing"""
    if isinstance(mf, _SmearingSCF):
        mf.sigma = sigma
        mf.smearing_method = method
        mf.mu0 = mu0
        mf.fix_spin = fix_spin
        return mf

    assert not mf.istype("KSCF")
    if mf.istype('ROHF'):
        # ROHF leads to two Fock matrices. It's not clear how to define the
        # Roothaan effective Fock matrix from the two.
        raise NotImplementedError("Smearing-ROHF")

    return lib.set_class(
        _SmearingSCF(mf, sigma, method, mu0, fix_spin), (_SmearingSCF, mf.__class__)
    )


def smearing_(mf, *args, **kwargs):
    mf1 = smearing(mf, *args, **kwargs)
    mf.__class__ = mf1.__class__
    mf.__dict__ = mf1.__dict__
    return mf


def _smearing_optimize(f_occ, mo_es, nocc, sigma):
    """Find the chemical potential for one set of orbitals sharing a fixed count.

    ``mo_es`` is a flat NumPy array of physical orbital energies in Hartree.
    ``sigma`` is the positive smearing width in Hartree. ``f_occ`` is PySCF's
    Fermi-Dirac or Gaussian occupation function. Each orbital has unit capacity
    here: for a spin-restricted calculation the caller passes N/2 as ``nocc``
    and doubles the returned occupations, even when N is odd.

    Return (mu, occupations) in Hartree and in the original orbital order,
    respectively. Empty and full channels have no finite solution at positive
    width; return their limiting chemical potentials and exact occupations.
    Raise ValueError if the requested count exceeds the available capacity
    or is negative.
    """
    if not 0 <= nocc <= mo_es.size:
        raise ValueError(f'Cannot fit {nocc} occupations in {mo_es.size} orbitals')
    if nocc == 0:
        return -np.inf, np.zeros_like(mo_es)
    if nocc == mo_es.size:
        return np.inf, np.ones_like(mo_es)

    if nocc == int(nocc):
        # For the n lowest levels L and the remaining levels U, sum(f) = n
        # is equivalent to sum_U(f) = sum_L(1-f). This partition is only for
        # evaluating the residual; it does not force integer occupations or
        # break a degeneracy at the filling index.
        n = int(nocc)
        energies = np.partition(mo_es, n)
        filled, empty = energies[:n], energies[n:]

        def log_occ(x):
            # x = (mu - energy) / sigma. Both smearings obey 1-f(x) = f(-x),
            # so the hole probability never requires subtracting from one.
            if f_occ is _fermi_smearing_occ:
                return -np.logaddexp(0., -x)
            # 0.5 * erfc(-x) is the normal CDF at sqrt(2) * x.
            return log_ndtr(np.sqrt(2.) * x)

        def rootfn(m):
            # In a wide gap sum(f) rounds to n over a range of mu. Comparing
            # log populations retains the asymmetry of the two band edges
            # even if both populations underflow in ordinary arithmetic.
            electrons = logsumexp(log_occ((m - empty) / sigma))
            holes = logsumexp(log_occ((filled - m) / sigma))
            return electrons - holes
    else:
        # A fractional target requires partial filling, not equal populations
        # of electrons and holes across an integer partition.
        def rootfn(m):
            return f_occ(m, mo_es, sigma).sum() - nocc

    # Retain the 10 Ha bracket for narrow smearings and extend it for large
    # sigma. Near mu = 0 the absolute tolerance controls the error in mu/sigma.
    margin = max(10., 64 * sigma)
    mu = scipy.optimize.brentq(rootfn, mo_es.min()-margin, mo_es.max()+margin,
                               xtol=np.finfo(float).eps * sigma, maxiter=10000)

    cur_err = abs(rootfn(mu))

    # Brent's relative tolerance can leave mu a few floats from the best
    # representable root. At small sigma even one ULP can change the count.
    iters, maxiter = 0, 1000

    while abs(rootfn(np.nextafter(mu, np.inf))) < cur_err and iters < maxiter:
        mu = np.nextafter(mu, np.inf)
        cur_err = abs(rootfn(mu))
        iters += 1

    while abs(rootfn(np.nextafter(mu, -np.inf))) < cur_err and iters < maxiter:
        mu = np.nextafter(mu, -np.inf)
        cur_err = abs(rootfn(mu))
        iters += 1

    # Use the untruncated tails only to locate mu. Returning PySCF's own
    # occupations preserves its 40-sigma Fermi cutoff for mo_occ > 0 masks.
    return mu, f_occ(mu, mo_es, sigma)

class _SmearingSCF:

    __name_mixin__ = "Smearing"

    _keys = {
        "sigma",
        "smearing_method",
        "mu0",
        "fix_spin",
        "entropy",
        "e_free",
        "e_zero",
    }

    def __init__(self, mf, sigma, method, mu0, fix_spin):
        self.__dict__.update(mf.__dict__)
        self.sigma = sigma
        self.smearing_method = method
        self.mu0 = mu0
        self.fix_spin = fix_spin
        self.entropy = None
        self.e_free = None
        self.e_zero = None

    def undo_smearing(self):
        obj = lib.view(self, lib.drop_class(self.__class__, _SmearingSCF))
        del obj.sigma
        del obj.smearing_method
        del obj.fix_spin
        del obj.entropy
        del obj.e_free
        del obj.e_zero
        return obj

    def get_occ(self, mo_energy=None, mo_coeff=None):
        """Label the occupancies for each orbital"""
        from gpu4pyscf import scf
        if hasattr(self, '_get_gate_occ'):
            return self._get_gate_occ(mo_energy, mo_coeff)
        if (self.sigma == 0) or (not self.sigma) or (not self.smearing_method):
            mo_occ = super().get_occ(mo_energy, mo_coeff)
            return mo_occ

        is_uhf = self.istype("UHF")
        is_rhf = self.istype("RHF")

        sigma = self.sigma
        if self.smearing_method.lower() == "fermi":
            f_occ = _fermi_smearing_occ
        else:
            f_occ = _gaussian_smearing_occ

        # Intentional GPU->CPU transfer: smearing routines (_fermi_smearing_occ,
        # _gaussian_smearing_occ, _smearing_optimize) are PySCF CPU-only numpy
        # implementations. mo_occs is uploaded back to GPU at the end of this method.
        mo_energy = mo_energy.get()
        if self.fix_spin and is_uhf:  # spin separated fermi level
            mo_es = mo_energy
            nocc = self.nelec
            if self.mu0 is None:
                mu_a, occa = _smearing_optimize(f_occ, mo_es[0], nocc[0], sigma)
                mu_b, occb = _smearing_optimize(f_occ, mo_es[1], nocc[1], sigma)
            else:
                if np.isscalar(self.mu0):
                    mu_a = mu_b = self.mu0
                elif len(self.mu0) == 2:
                    mu_a, mu_b = self.mu0
                else:
                    raise TypeError(f"Unsupported mu0: {self.mu0}")
                occa = f_occ(mu_a, mo_es[0], sigma)
                occb = f_occ(mu_b, mo_es[1], sigma)
            mu = [mu_a, mu_b]
            mo_occs = [occa, occb]
            self.entropy = self._get_entropy(mo_es[0], mo_occs[0], mu[0])
            self.entropy += self._get_entropy(mo_es[1], mo_occs[1], mu[1])
            if self.verbose >= logger.INFO:
                fermi = (_get_fermi(mo_es[0], nocc[0]), _get_fermi(mo_es[1], nocc[1]))
                logger.debug(
                    self,
                    "    Alpha-spin Fermi level %g  Sum mo_occ = %s  should equal nelec = %s",
                    fermi[0],
                    mo_occs[0].sum(),
                    nocc[0],
                )
                logger.debug(
                    self,
                    "    Beta-spin  Fermi level %g  Sum mo_occ = %s  should equal nelec = %s",
                    fermi[1],
                    mo_occs[1].sum(),
                    nocc[1],
                )
                logger.info(
                    self,
                    "    sigma = %g  Optimized mu_alpha = %.12g  entropy = %.12g",
                    sigma,
                    mu[0],
                    self.entropy,
                )
                logger.info(
                    self,
                    "    sigma = %g  Optimized mu_beta  = %.12g  entropy = %.12g",
                    sigma,
                    mu[1],
                    self.entropy,
                )
            if self.verbose >= logger.DEBUG:
                print_mo_energy_occ(self, mo_energy, mo_occs, True)
        else:  # all orbitals treated with the same fermi level
            nelectron = self.mol.nelectron
            mo_es = mo_energy.ravel()
            if is_rhf:
                nelectron = nelectron / 2

            if self.mu0 is None:
                mu, mo_occs = _smearing_optimize(f_occ, mo_es, nelectron, sigma)
            else:
                # If mu0 is given, fix mu instead of electron number. XXX -Chong Sun
                mu = self.mu0
                assert np.isscalar(mu)
                mo_occs = f_occ(mu, mo_es, sigma)
            self.entropy = self._get_entropy(mo_es, mo_occs, mu)
            if is_rhf:
                mo_occs *= 2
                self.entropy *= 2

            if self.verbose >= logger.INFO:
                fermi = _get_fermi(mo_es, nelectron)
                logger.debug(
                    self,
                    "    Fermi level %g  Sum mo_occ = %s  should equal nelec = %s",
                    fermi,
                    mo_occs.sum(),
                    nelectron,
                )
                logger.info(
                    self,
                    "    sigma = %g  Optimized mu = %.12g  entropy = %.12g",
                    sigma,
                    mu,
                    self.entropy,
                )
            if is_uhf:
                mo_occs = mo_occs.reshape(2, -1)
            if self.verbose >= logger.DEBUG:
                print_mo_energy_occ(self, mo_energy, mo_occs, is_uhf)
        return cp.asarray(mo_occs)  # CPU->GPU: upload smearing-computed occupancies

    _get_entropy = cpu_addons._SmearingSCF._get_entropy

    def get_grad(self, mo_coeff, mo_occ, fock=None):
        if hasattr(self, '_get_gate_grad'):
            return self._get_gate_grad(mo_coeff, mo_occ, fock)
        if (self.sigma == 0) or (not self.sigma) or (not self.smearing_method):
            return super().get_grad(mo_coeff, mo_occ, fock)

        if fock is None:
            dm1 = self.make_rdm1(mo_coeff, mo_occ)
            fock = self.get_hcore() + self.get_veff(self.mol, dm1)
        if self.istype("UHF"):
            ga = _get_grad_tril(mo_coeff[0], mo_occ[0], fock[0])
            gb = _get_grad_tril(mo_coeff[1], mo_occ[1], fock[1])
            return cp.hstack((ga, gb))
        else:  # rhf and ghf
            return _get_grad_tril(mo_coeff, mo_occ, fock)

    def energy_tot(self, dm=None, h1e=None, vhf=None):
        e_tot = self.energy_elec(dm, h1e, vhf)[0] + self.energy_nuc()
        if self.sigma and self.smearing_method and self.entropy is not None:
            self.e_free = e_tot - self.sigma * self.entropy
            self.e_zero = e_tot - self.sigma * self.entropy * 0.5
            logger.info(
                self,
                "    Total E(T) = %.15g  Free energy = %.15g  E0 = %.15g",
                e_tot,
                self.e_free,
                self.e_zero,
            )
        return e_tot

    def newton(self):
        from gpu4pyscf.scf.smearing_soscf import newton
        return newton(self)

    def to_cpu(self):
        from pyscf.scf.addons import smearing
        obj = smearing(self.undo_smearing().to_cpu(), self.sigma,
                       self.smearing_method, self.mu0, self.fix_spin)
        obj.entropy = self.entropy
        obj.e_free = self.e_free
        obj.e_zero = self.e_zero
        return obj

def from_cpu(method):
    from pyscf.scf.addons import _SmearingSCF
    assert isinstance(method, _SmearingSCF)
    return smearing(method.undo_smearing().to_gpu(), method.sigma,
                    method.smearing_method, method.mu0, method.fix_spin)
