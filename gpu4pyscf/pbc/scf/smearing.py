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
from pyscf import lib
from pyscf.pbc.lib.kpts import KPoints
from gpu4pyscf.lib import logger
from gpu4pyscf.scf import smearing as mol_smearing
from gpu4pyscf.lib.cupy_helper import contract

SMEARING_METHOD = mol_smearing.SMEARING_METHOD

def smearing(mf, sigma=None, method=SMEARING_METHOD, mu0=None, fix_spin=False):
    '''Fermi-Dirac or Gaussian smearing'''
    from gpu4pyscf.pbc.scf import khf
    assert not mf.istype('KROHF'), 'Smearing for KROHF/KROKS is not supported'
    if not isinstance(mf, khf.KSCF):
        return mol_smearing.smearing(mf, sigma, method, mu0, fix_spin)

    if isinstance(mf, mol_smearing._SmearingSCF):
        mf.sigma = sigma
        mf.smearing_method = method
        mf.mu0 = mu0
        mf.fix_spin = fix_spin
        return mf

    if mf.istype('ROHF'):
        # ROHF leads to two Fock matrices. It's not clear how to define the
        # Roothaan effective Fock matrix from the two.
        raise NotImplementedError('Smearing-ROHF')

    return lib.set_class(_SmearingKSCF(mf, sigma, method, mu0, fix_spin),
                         (_SmearingKSCF, mf.__class__))

def _get_grad_tril(mo_coeff_kpts, mo_occ_kpts, fock):
    nmo = mo_occ_kpts.shape[-1]
    i, j = cp.tril_indices(nmo, -1)
    fc = contract('kpq,kqj->kpj', fock, mo_coeff_kpts)
    grad_kpts = contract('kpi,kpj->kij', mo_coeff_kpts.conj(), fc)
    return grad_kpts[:,i,j].ravel()

class _SmearingKSCF(mol_smearing._SmearingSCF):
    def get_occ(self, mo_energy_kpts=None, mo_coeff_kpts=None):
        '''Assign smeared occupations across an equally weighted k-point mesh.

        For KRHF/KRKS, ``mo_energy_kpts`` has shape (nkpts, nmo). KUHF/KUKS
        adds a leading spin axis. Energies and chemical potentials are in
        Hartree. Pass the matching coefficients (..., nao, nmo) to identify
        zero columns left by overlap projection. With explicit energies alone
        there is no way to distinguish finite padding from physical levels.
        With neither argument, use the stored energies and coefficients.

        By default one chemical potential fixes the total electron count over
        the mesh. For unrestricted calculations with ``fix_spin``, solve for
        the two spin populations separately. Supplying ``mu0`` fixes the
        chemical potential instead, so the electron count can change.

        Return a CuPy array in the input energy layout, with zero occupation
        on discarded orbitals. Store the smearing entropy per cell in
        ``self.entropy``.
        '''
        if hasattr(self, '_get_gate_occ'):
            return self._get_gate_occ(mo_energy_kpts, mo_coeff_kpts)
        if (self.sigma == 0) or (not self.sigma) or (not self.smearing_method):
            mo_occ_kpts = super().get_occ(mo_energy_kpts, mo_coeff_kpts)
            return mo_occ_kpts

        is_uhf = self.istype('KUHF')
        is_rhf = self.istype('KRHF')

        sigma = self.sigma
        if self.smearing_method.lower() == 'fermi':
            f_occ = mol_smearing._fermi_smearing_occ
        else:
            f_occ = mol_smearing._gaussian_smearing_occ

        kpts = getattr(self, 'kpts', None)
        if isinstance(kpts, KPoints):
            raise NotImplementedError
        else:
            nkpts = len(kpts)

        if mo_energy_kpts is None:
            mo_energy_kpts = self.mo_energy
            if mo_coeff_kpts is None:
                mo_coeff_kpts = self.mo_coeff
        if mo_coeff_kpts is not None:
            # KSCF.eig keeps a rectangular spectrum even if the overlap rank
            # varies with k. Its padding energies are finite, so use the zero
            # coefficient columns, not an energy threshold. Mark a temporary
            # spectrum on device to avoid transferring a separate mask.
            active = cp.any(mo_coeff_kpts, axis=-2)
            mo_energy_kpts = cp.where(active, mo_energy_kpts, cp.inf)

        # The solver counts unit-capacity states. For nine electrons, a
        # restricted calculation needs 4.5 per spin: rounding to 5 would
        # produce ten electrons when the spin degeneracy is restored.
        weight = 2 if is_rhf else 1
        if self.fix_spin and is_uhf:
            targets = self.nelec
        else:
            targets = (self.mol.tot_electrons(nkpts) / weight,)
        if self.mu0 is None or np.isscalar(self.mu0):
            mus = (self.mu0,) * len(targets)
        elif len(targets) == 2 and len(self.mu0) == 2:
            mus = self.mu0
        else:
            raise TypeError(f'Unsupported mu0: {self.mu0}')

        # One row per chemical potential. Flattening both spins into one row
        # lets electrons redistribute between them when fix_spin is false.
        energies = mo_energy_kpts.get().reshape(len(targets), -1)
        occupations = np.zeros_like(energies)
        entropy = 0.
        for i, (nocc, mu) in enumerate(zip(targets, mus)):
            # Exclude padding from both the capacity and the entropy sum.
            # Scatter back into the original slots so k and MO indices survive.
            valid = energies[i] != np.inf
            es = energies[i, valid]
            if mu is None:
                mu, occ = mol_smearing._smearing_optimize(f_occ, es, nocc, sigma)
            else:
                occ = f_occ(mu, es, sigma)
            occupations[i, valid] = weight * occ
            entropy += self._get_entropy(es, occ, mu)
            if self.verbose >= logger.DEBUG and 0 < nocc <= es.size:
                logger.debug(self, '    Fermi level %g  Sum mo_occ_kpts = %g',
                             mol_smearing._get_fermi(es, nocc), weight * occ.sum())
            logger.info(self, '    sigma = %g  mu%s = %.12g', sigma,
                        ('_alpha', '_beta')[i] if len(targets) == 2 else '', mu)
        # _get_entropy takes probabilities in [0, 1], before spin weighting.
        # Only entropy is reported per cell; occupations retain the mesh sum.
        self.entropy = weight * entropy / nkpts
        logger.info(self, '    entropy = %.12g', self.entropy)
        return cp.asarray(occupations.reshape(mo_energy_kpts.shape))

    def get_grad(self, mo_coeff_kpts, mo_occ_kpts, fock=None):
        if hasattr(self, '_get_gate_grad'):
            return self._get_gate_grad(mo_coeff_kpts, mo_occ_kpts, fock)
        if (self.sigma == 0) or (not self.sigma) or (not self.smearing_method):
            return super().get_grad(mo_coeff_kpts, mo_occ_kpts, fock)

        if fock is None:
            dm1 = self.make_rdm1(mo_coeff_kpts, mo_occ_kpts)
            fock = self.get_hcore() + self.get_veff(self.mol, dm1)
        if self.istype('KUHF'):
            ga = _get_grad_tril(mo_coeff_kpts[0], mo_occ_kpts[0], fock[0])
            gb = _get_grad_tril(mo_coeff_kpts[1], mo_occ_kpts[1], fock[1])
            return cp.hstack((ga, gb))
        else: # rhf and ghf
            return _get_grad_tril(mo_coeff_kpts, mo_occ_kpts, fock)

    def to_cpu(self):
        from pyscf.pbc.scf.addons import smearing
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
