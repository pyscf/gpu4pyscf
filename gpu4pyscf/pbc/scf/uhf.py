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

'''
Unrestricted Hartree-Fock for periodic systems at a single k-point
'''

__all__ = [
    'UHF'
]

import numpy as np
import cupy as cp
from pyscf import lib
from pyscf.pbc.scf import uhf as uhf_cpu
from gpu4pyscf.lib import logger, utils
from gpu4pyscf.scf import uhf as mol_uhf
from gpu4pyscf.pbc.scf import hf as pbchf


def _normalize_spin_dm_(dm, ne, nelec):
    """Normalize spin densities and their orbital tags to the target populations.

    Args:
        dm : CuPy array
            Alpha/beta densities, shape (2, nao, nao) or (2, nkpts, nao, nao).
            Updated in place together with any mo_occ tags; mo_coeff is unchanged.
        ne : array of length 2
            Current alpha/beta electron counts obtained by tracing dm with
            the overlap. Empty channels remain zero even if their target is nonzero.
        nelec : sequence of length 2
            Target alpha/beta electron counts. For k-point densities, both
            ne and nelec count electrons summed over all k-points.

    Returns:
        The input dm after normalization.
    """
    scale_a = nelec[0] / ne[0] if ne[0] != 0 else 0.
    scale_b = nelec[1] / ne[1] if ne[1] != 0 else 0.
    dm[0] *= scale_a
    dm[1] *= scale_b
    if hasattr(dm, 'mo_coeff'):
        dm.mo_occ[0] *= scale_a
        dm.mo_occ[1] *= scale_b
    return dm


class UHF(pbchf.SCF):
    '''UHF class for PBCs.
    '''

    _keys = uhf_cpu.UHF._keys

    init_guess_breaksym = uhf_cpu.UHF.init_guess_breaksym

    def __init__(self, cell, kpt=None, exxdiv='ewald'):
        pbchf.SCF.__init__(self, cell, kpt, exxdiv)
        self.nelec = None

    nelec = uhf_cpu.UHF.nelec

    def dump_flags(self, verbose=None):
        pbchf.SCF.dump_flags(self, verbose)
        logger.info(self, 'number of electrons per cell  '
                    'alpha = %d beta = %d', *self.nelec)
        return self

    def get_veff(self, cell=None, dm=None, dm_last=None, vhf_last=None, hermi=1,
                 kpt=None, kpts_band=None):
        from gpu4pyscf.pbc.scf.kuhf import _get_veff
        if dm is None: dm = self.make_rdm1()
        if kpt is None: kpt = self.kpt
        assert dm.ndim == 3 and len(dm) == 2
        return _get_veff(self, cell, dm, dm_last, vhf_last, hermi, kpt, kpts_band)

    def get_bands(self, kpts_band, cell=None, dm=None, kpt=None):
        if cell is None: cell = self.cell
        if dm is None: dm = self.make_rdm1()
        if kpt is None: kpt = self.kpt

        kpts_band = np.asarray(kpts_band)
        single_kpt_band = kpts_band.ndim == 1
        kpts_band = kpts_band.reshape(-1,3)

        fock = self.get_veff(cell, dm, kpt=kpt, kpts_band=kpts_band)
        fock += self.get_hcore(cell, kpts_band)
        s1e = self.get_ovlp(cell, kpts_band)
        nkpts, nao = s1e.shape[:2]
        # Pad discarded orbitals since the overlap rank can vary with k.
        mo_energy = cp.full((2, nkpts, nao), 1e9)
        mo_coeff = cp.zeros((2, nkpts, nao, nao), dtype=fock.dtype)
        for k in range(nkpts):
            x = self.check_linear_dependency(s1e[k])
            e, c = self.eig(fock[:,k], s1e[k], x=x)
            nmo = x.shape[1]
            mo_energy[:,k,:nmo] = e
            mo_coeff[:,k,:,:nmo] = c

        if single_kpt_band:
            mo_energy = mo_energy[:,0]
            mo_coeff = mo_coeff[:,0]
        return mo_energy, mo_coeff

    def get_init_guess(self, cell=None, key='minao', s1e=None):
        assert isinstance(key, str)
        if cell is None:
            cell = self.cell
        dm = mol_uhf.UHF.get_init_guess(self, cell, key)

        if s1e is None:
            s1e = self.get_ovlp(cell)
        ne = cp.einsum('xij,ji->x', cp.asarray(dm), s1e).real.get()
        nelec = self.nelec
        if any(abs(ne - nelec) > 0.01):
            logger.debug(self, 'Big error detected in the electron number '
                         'of initial guess density matrix (Ne/cell = %s)!\n'
                         '  This can cause huge error in Fock matrix and '
                         'lead to instability in SCF for low-dimensional '
                         'systems.\n  DM is normalized wrt the number '
                         'of electrons %s', ne, nelec)
            _normalize_spin_dm_(dm, ne, nelec)
        return dm

    init_guess_by_minao = mol_uhf.UHF.init_guess_by_minao
    init_guess_by_atom = mol_uhf.UHF.init_guess_by_atom
    init_guess_by_1e = mol_uhf.UHF.init_guess_by_1e
    init_guess_by_huckel = mol_uhf.UHF.init_guess_by_huckel
    init_guess_by_mod_huckel = mol_uhf.UHF.init_guess_by_mod_huckel
    init_guess_by_chkfile = mol_uhf.UHF.init_guess_by_chkfile
    eig = mol_uhf.UHF.eig
    get_fock = mol_uhf.UHF.get_fock
    get_grad = mol_uhf.UHF.get_grad
    get_occ = mol_uhf.UHF.get_occ
    make_rdm1 = mol_uhf.UHF.make_rdm1
    make_rdm2 = mol_uhf.UHF.make_rdm2
    energy_elec = mol_uhf.UHF.energy_elec
    _finalize = mol_uhf.UHF._finalize
    get_rho = pbchf.get_rho
    mulliken_pop = NotImplemented
    mulliken_meta = NotImplemented
    mulliken_meta_spin = NotImplemented
    canonicalize = mol_uhf.UHF.canonicalize
    spin_square = mol_uhf.UHF.spin_square
    stability = NotImplemented
    newton = mol_uhf.UHF.newton

    dip_moment = NotImplemented
    to_ks = NotImplemented
    convert_from_ = NotImplemented

    density_fit = pbchf.RHF.density_fit
    x2c = x2c1e = sfx2c1e = pbchf.RHF.sfx2c1e

    def get_fermi(self):
        nocc_a, nocc_b = self.nelec
        return (float(self.mo_energy[0][nocc_a-1].get()),
                float(self.mo_energy[1][nocc_b-1].get()))

    def Gradients(self):
        from gpu4pyscf.pbc.grad.uhf import Gradients
        return Gradients(self)

    def to_cpu(self):
        mf = uhf_cpu.UHF(self.cell)
        with lib.temporary_env(self, _numint=None):
            utils.to_cpu(self, out=mf)
        return mf

    def analyze(self, verbose=logger.DEBUG, with_meta_lowdin=True, **kwargs):
        '''Analyze the given SCF object:  print orbital energies, occupancies;
        print orbital coefficients; Mulliken population analysis; Diople moment.
        '''
        from pyscf.scf.hf import MO_BASE
        from pyscf.scf.uhf import mulliken_meta, mulliken_pop
        log = logger.new_logger(self, verbose)
        cell = self.cell
        mo_energy = self.mo_energy.get()
        mo_occ = self.mo_occ.get()

        if log.verbose >= logger.NOTE:
            self.dump_scf_summary(log)
            mo_e_a, mo_e_b = mo_energy
            mo_occ_a, mo_occ_b = mo_occ
            nmo = len(mo_occ_a)
            log.note('**** MO energy ****')
            log.note('                             alpha | beta                alpha | beta')
            for i in range(nmo):
                log.note('MO #%-3d energy= %-18.15g | %-18.15g occ= %g | %g',
                         i+MO_BASE, mo_e_a[i], mo_e_b[i], mo_occ_a[i], mo_occ_b[i])

        s = self.get_ovlp().get()
        dm = self.make_rdm1().get()
        if with_meta_lowdin:
            pop = mulliken_meta(cell, dm, s=s, verbose=log)
        else:
            pop = mulliken_pop(cell, dm, s=s, verbose=log)
        dip = None
        return pop, dip

    def gen_response(self, mo_coeff=None, mo_occ=None,
                     with_j=True, hermi=0, max_memory=None, with_nlc=False):
        from gpu4pyscf.pbc.scf.kuhf import _get_veff
        cell = self.cell
        kpts = self.kpt.reshape(1, 3)
        with_j = with_j and hermi != 2
        def vind(dm1):
            dm1_shape = dm1.shape
            nao = dm1_shape[-1]
            dm1 = dm1.reshape(2,1,1,nao,nao)
            vhf = _get_veff(self, cell, dm1, hermi=hermi, kpts=kpts,
                            with_j=with_j, with_ecoul=False)
            return vhf.view(cp.ndarray).reshape(dm1_shape)
        return vind
