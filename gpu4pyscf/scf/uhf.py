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

import functools
import numpy as np
import cupy
from pyscf.scf import uhf as uhf_cpu
from pyscf.scf import hf as hf_cpu
from pyscf.data.nist import HARTREE2EV
from gpu4pyscf.lib import logger
from gpu4pyscf.lib.cupy_helper import tag_array, asarray
from gpu4pyscf.scf.hf import eigh, damping, level_shift, process_sap_basis, make_sap
from gpu4pyscf.scf import hf
from gpu4pyscf.gto.mole import groupby
from gpu4pyscf import __config__


def make_rdm1(mo_coeff, mo_occ, **kwargs):
    '''One-particle density matrix in AO representation

    Args:
        mo_coeff : tuple of 2D ndarrays
            Orbital coefficients for alpha and beta spins. Each column is one orbital.
        mo_occ : tuple of 1D ndarrays
            Occupancies for alpha and beta spins.
    Returns:
        A list of 2D ndarrays for alpha and beta spins
    '''
    mo_a = mo_coeff[0]
    mo_b = mo_coeff[1]
    dm_a = cupy.dot(mo_a*mo_occ[0], mo_a.conj().T)
    dm_b = cupy.dot(mo_b*mo_occ[1], mo_b.conj().T)
    return tag_array((dm_a, dm_b), mo_coeff=mo_coeff, mo_occ=mo_occ)


def spin_square(mo, s=None):
    r'''Spin square and multiplicity of UHF determinant

    Detailed derivataion please refers to the cpu pyscf.

    '''
    mo_a, mo_b = mo
    nocc_a = mo_a.shape[1]
    nocc_b = mo_b.shape[1]
    if s is None:
        s = mo_a.conj().T.dot(mo_b)
    else:
        s = mo_a.conj().T.dot(s).dot(mo_b)
    ssxy = (nocc_a+nocc_b) * .5 - cupy.einsum('ij,ij->', s.conj(), s).real.get()
    ssz = (nocc_b-nocc_a)**2 * .25
    ss = float(ssxy) + ssz
    s = (ss+.25)**.5 - .5
    return ss, s*2+1


def get_fock(mf, h1e=None, s1e=None, vhf=None, dm=None, cycle=-1, diis=None,
             diis_start_cycle=None, level_shift_factor=None, damp_factor=None,
             fock_last=None):
    if h1e is None: h1e = mf.get_hcore()
    if vhf is None: vhf = mf.get_veff(mf.mol, dm)
    h1e = cupy.asarray(h1e)
    vhf = cupy.asarray(vhf)
    f = h1e + vhf
    if f.ndim == 2:
        f = (f, f)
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
    f_raw = f
    if damp_factor is not None and 0 <= cycle < diis_start_cycle-1 and fock_last is not None:
        if isinstance(damp_factor, (tuple, list, np.ndarray)):
            dampa, dampb = damp_factor
        else:
            dampa = dampb = damp_factor
        f = cupy.asarray((asarray(damping(f[0], fock_last[0], dampa)),
                          asarray(damping(f[1], fock_last[1], dampb))))
    if diis and cycle >= diis_start_cycle:
        f = hf._call_diis_update(diis, s1e, dm, f, mf, h1e, vhf, fock_last)
    elif diis and 0 <= cycle < diis_start_cycle and hasattr(diis, 'record_raw_fock'):
        diis.record_raw_fock(dm, f_raw, mf, h1e, vhf)
    f_raw = None

    if level_shift_factor is None:
        level_shift_factor = mf.level_shift
    if level_shift_factor is not None:
        if isinstance(level_shift_factor, (tuple, list, np.ndarray)):
            shifta, shiftb = level_shift_factor
        else:
            shifta = shiftb = level_shift_factor
        f = (level_shift(s1e, dm[0], f[0], shifta),
             level_shift(s1e, dm[1], f[1], shiftb))
    return f

def get_grad(mo_coeff, mo_occ, fock_ao):
    '''UHF Gradients'''
    occidxa = mo_occ[0] > 0
    occidxb = mo_occ[1] > 0
    viridxa = ~occidxa
    viridxb = ~occidxb

    ga = mo_coeff[0][:,viridxa].conj().T.dot(fock_ao[0].dot(mo_coeff[0][:,occidxa]))
    gb = mo_coeff[1][:,viridxb].conj().T.dot(fock_ao[1].dot(mo_coeff[1][:,occidxb]))
    return cupy.hstack((ga.ravel(), gb.ravel()))

def energy_elec(mf, dm=None, h1e=None, vhf=None):
    '''Electronic energy of Unrestricted Hartree-Fock

    Note this function has side effects which cause mf.scf_summary updated.

    Returns:
        Hartree-Fock electronic energy and the 2-electron part contribution
    '''
    if dm is None: dm = mf.make_rdm1()
    if h1e is None:
        h1e = mf.get_hcore()
    if isinstance(dm, cupy.ndarray) and dm.ndim == 2:
        dm = cupy.array((dm*.5, dm*.5))
    if vhf is None or getattr(vhf, 'ecoul', None) is None:
        vhf = mf.get_veff(mf.mol, dm)
    if h1e[0].ndim < dm[0].ndim:  # get [0] because h1e and dm may not be ndarrays
        e1 = cupy.einsum('ij,nji->', h1e, dm)
    else:
        e1 = cupy.einsum('nij,nji->', h1e, dm)
    e2 = cupy.einsum('nij,nji->', vhf, dm) * .5
    e1 = float(e1.real.get())
    e2 = float(e2.real.get())
    e_elec = e1 + e2
    ecoul = vhf.ecoul.real
    exx = e2 - ecoul
    mf.scf_summary['e1'] = e1
    mf.scf_summary['e2'] = e2
    mf.scf_summary['coul'] = ecoul
    mf.scf_summary['exc'] = exx
    logger.debug(mf, 'E1 = %s  E2 = %s  Ecoul = %s  Exc = %s', e1, e2, ecoul, exx)
    return e_elec, e2

def canonicalize(mf, mo_coeff, mo_occ, fock=None):
    '''Canonicalization diagonalizes the UHF Fock matrix within occupied,
    virtual subspaces separatedly (without change occupancy).
    '''
    mo_occ = cupy.asarray(mo_occ)
    assert mo_occ.ndim == 2
    if fock is None:
        dm = mf.make_rdm1(mo_coeff, mo_occ)
        fock = mf.get_fock(dm=dm)
    occidxa = mo_occ[0] == 1
    occidxb = mo_occ[1] == 1
    viridxa = mo_occ[0] == 0
    viridxb = mo_occ[1] == 0

    def eig_(fock, mo_coeff, idx, es, cs):
        if cupy.any(idx) > 0:
            orb = mo_coeff[:,idx]
            f1 = orb.conj().T.dot(fock).dot(orb)
            e, c = eigh(f1)
            es[idx] = e
            cs[:,idx] = cupy.dot(orb, c)

    mo = cupy.empty_like(mo_coeff)
    mo_e = cupy.empty(mo_occ.shape)
    eig_(fock[0], mo_coeff[0], occidxa, mo_e[0], mo[0])
    eig_(fock[0], mo_coeff[0], viridxa, mo_e[0], mo[0])
    eig_(fock[1], mo_coeff[1], occidxb, mo_e[1], mo[1])
    eig_(fock[1], mo_coeff[1], viridxb, mo_e[1], mo[1])
    return mo_e, mo

def _cast_rhf_init_guess(fn):
    @functools.wraps(fn)
    def uhf_from_rhf_init_guess(mf, mol=None, breaksym=None, **kwargs):
        if mol is None: mol = mf.mol
        dm = fn(mf, mol, **kwargs)
        if dm.ndim == 3:
            return dm
        assert dm.ndim == 2

        neleca, nelecb = mf.nelec
        ne = neleca + nelecb
        fac_a = neleca / ne
        fac_b = nelecb / ne
        if breaksym is None: breaksym = mf.init_guess_breaksym
        if breaksym and mol.spin == 0 and neleca != 1:
            fac_a = (neleca+1) / ne
            fac_b = (neleca-1) / ne
        if hasattr(dm, 'mo_coeff'):
            scale = ne / dm.mo_occ.sum()
            idx = np.where(cupy.asnumpy(dm.mo_occ) > 0)[0]
            mo_coeff = cupy.repeat(asarray(dm.mo_coeff[None,:,idx]), 2, axis=0)
            mo_occ = cupy.repeat(asarray(dm.mo_occ[None,idx]), 2, axis=0)
            mo_occ[0] *= fac_a * scale
            mo_occ[1] *= fac_b * scale
            dm = cupy.repeat(asarray(dm[None]), 2, axis=0)
            dm[0] *= fac_a * scale
            dm[1] *= fac_b * scale
            dm = tag_array(dm, mo_coeff=mo_coeff, mo_occ=mo_occ)
        else:
            dm = cupy.repeat(asarray(dm[None]), 2, axis=0)
            dm[0] *= fac_a
            dm[1] *= fac_b
        return dm
    return uhf_from_rhf_init_guess

def _trace_ecoul(vj, ddm, dm_last, vhf_last):
    ecoul = None
    if dm_last is not None:
        if hasattr(vhf_last, 'ecoul') and ddm.ndim == 3:
            ecoul = float(cupy.einsum('nij,ji->', dm_last, vj).real.get())
            ecoul += float(cupy.einsum('nij,ji->', ddm, vj).real.get()) * .5
            ecoul += vhf_last.ecoul
    elif ddm.ndim == 3:
        ecoul = float(cupy.einsum('nij,ji->', ddm, vj).real.get()) * .5
    return ecoul

class UHF(hf.SCF):
    from gpu4pyscf.lib.utils import to_gpu, device

    _keys = {'e_disp', 'conv_tol_cpscf', 'h1e', 's1e', 'init_guess_breaksym'}

    init_guess_breaksym = getattr(__config__, 'scf_uhf_init_guess_breaksym', 0)

    def __init__(self, mol):
        hf.SCF.__init__(self, mol)
        self.nelec = None

    @property
    def nelec(self):
        if self._nelec is not None:
            return self._nelec
        else:
            return self.mol.nelec
    @nelec.setter
    def nelec(self, x):
        self._nelec = x

    @property
    def nelectron_alpha(self):
        return self.nelec[0]

    @nelectron_alpha.setter
    def nelectron_alpha(self, x):
        logger.warn(self, 'WARN: Attribute .nelectron_alpha is deprecated. '
                    'Set .nelec instead')
        #raise RuntimeError('API updates')
        self.nelec = (x, self.mol.nelectron-x)

    def dump_flags(self, verbose=None):
        return

    get_fock = get_fock

    def get_occ(self, mo_energy=None, mo_coeff=None):
        if mo_energy is None: mo_energy = self.mo_energy
        mo_energy = cupy.asarray(mo_energy)
        e_idx_a = cupy.argsort(mo_energy[0])
        e_idx_b = cupy.argsort(mo_energy[1])
        nmo = len(e_idx_a)
        n_a, n_b = self.nelec

        if n_a > nmo or n_b > nmo:
            raise RuntimeError('Failed to assign mo_occ. '
                               f'nelec ({n_a}, {n_b}) > Nmo ({nmo})')
        elif (n_a > 0 or n_b > 0) and (n_a < nmo or n_b < nmo):
            homo_a = mo_energy[0, e_idx_a[n_a-1]].item() if n_a > 0 else None
            homo_b = mo_energy[1, e_idx_b[n_b-1]].item() if n_b > 0 else None
            lumo_a = mo_energy[0, e_idx_a[n_a]].item() if n_a < nmo else None
            lumo_b = mo_energy[1, e_idx_b[n_b]].item() if n_b < nmo else None
            homo = max(h for h in (homo_a, homo_b) if h is not None)
            lumo = min(l for l in (lumo_a, lumo_b) if l is not None)
            gap = (lumo - homo) * HARTREE2EV
            self.scf_summary['gap'] = gap
            if self.verbose >= logger.INFO:
                if homo_a is not None and lumo_a is not None:
                    logger.info(self, 'alpha HOMO = %.12g  LUMO = %.12g', homo_a, lumo_a)
                elif homo_a is not None:
                    logger.info(self, 'alpha HOMO = %.12g  (no LUMO because of small basis) ', homo_a)
                elif lumo_a is not None:
                    logger.info(self, 'alpha              LUMO = %.12g', lumo_a)
                if homo_b is not None and lumo_b is not None:
                    logger.info(self, 'beta HOMO = %.12g  LUMO = %.12g', homo_b, lumo_b)
                elif homo_b is not None:
                    logger.info(self, 'beta HOMO = %.12g  (no LUMO because of small basis) ', homo_b)
                elif lumo_b is not None:
                    logger.info(self, 'beta               LUMO = %.12g', lumo_b)
                if homo+1e-3 > lumo:
                    logger.warn(self, 'HOMO %.15g >= LUMO %.15g', homo, lumo)
                else:
                    logger.info(self, '  HOMO = %.15g  LUMO = %.15g  gap/eV = %.5f',
                                homo, lumo, gap)

        mo_occ = cupy.zeros((2, nmo))
        mo_occ[0, e_idx_a[:n_a]] = 1
        mo_occ[1, e_idx_b[:n_b]] = 1

        if mo_coeff is not None and self.verbose >= logger.DEBUG:
            ss, s = self.spin_square((mo_coeff[0][:,mo_occ[0]>0],
                                      mo_coeff[1][:,mo_occ[1]>0]))
            logger.debug(self, 'multiplicity <S^2> = %.8g  2S+1 = %.8g', ss, s)
        return mo_occ

    def get_grad(self, mo_coeff, mo_occ, fock=None):
        if fock is None:
            dm1 = self.make_rdm1(mo_coeff, mo_occ)
            fock = self.get_hcore(self.mol) + self.get_veff(self.mol, dm1)
        return get_grad(mo_coeff, mo_occ, fock)

    def mulliken_pop(self, mol=None, dm=None, s=None, verbose=logger.DEBUG):
        '''Mulliken population analysis
        '''
        if mol is None: mol = self.mol
        if dm is None: dm = self.make_rdm1()
        if s is None: s = self.get_ovlp(mol)
        return uhf_cpu.mulliken_pop(mol, cupy.asnumpy(dm), cupy.asnumpy(s), verbose)

    make_asym_dm             = NotImplemented
    make_rdm2                = NotImplemented
    energy_elec              = energy_elec
    canonicalize             = canonicalize
    _finalize                = uhf_cpu.UHF._finalize

    # TODO: Enable followings after testing
    mulliken_spin_pop       = NotImplemented
    mulliken_meta_spin      = NotImplemented
    det_ovlp                = NotImplemented

    density_fit             = hf.RHF.density_fit
    x2c = x2c1e = sfx2c1e   = hf.RHF.sfx2c1e
    newton                  = hf.RHF.newton

    init_guess_by_minao      = _cast_rhf_init_guess(hf.SCF.init_guess_by_minao)
    init_guess_by_atom       = _cast_rhf_init_guess(hf.SCF.init_guess_by_atom)
    init_guess_by_chkfile    = hf.return_cupy_array(uhf_cpu.UHF.init_guess_by_chkfile)

    def init_guess_by_1e(self, mol=None, breaksym=None):
        logger.info(self, 'Initial guess from hcore.')
        h = self.get_hcore(mol)
        s = self.get_ovlp(mol)
        e, c = self.eig((h, h), s)
        mo_occ = self.get_occ(e, c)
        nocc = int((mo_occ > 0).sum(axis=1).max())
        dm = self.make_rdm1(c[:,:,:nocc], mo_occ[:,:nocc])

        if breaksym is None: breaksym = self.init_guess_breaksym
        if breaksym and mol.spin == 0:
            neleca, nelecb = self.nelec
            dm[0] *= (neleca+1) / neleca
            dm[1] *= (neleca-1) / neleca
        return dm

    @_cast_rhf_init_guess
    def init_guess_by_huckel(self, mol=None, breaksym=None):
        if mol is None: mol = self.mol
        return hf_cpu.init_guess_by_huckel(mol)

    @_cast_rhf_init_guess
    def init_guess_by_mod_huckel(self, mol=None, breaksym=None):
        if mol is None: mol = self.mol
        return hf_cpu.init_guess_by_mod_huckel(mol)

    def init_guess_by_sap(self, mol=None, breaksym=None):
        if mol is None: mol = self.mol
        assert breaksym is None
        sap_basis = process_sap_basis(self, mol, self.sap_basis)

        Vsap = make_sap(mol, sap_basis=sap_basis)
        Vsap = cupy.asarray([Vsap, Vsap])
        Hcore = self.get_hcore(mol)
        S = self.get_ovlp(mol)
        Hsap = Hcore + Vsap
        mo_energy, mo_coeff = self.eig(Hsap, S)

        mo_occ = self.get_occ(mo_energy, mo_coeff)
        return self.make_rdm1(mo_coeff, mo_occ)

    def init_guess_by_vsap(self, mol=None):
        if mol is None: mol = self.mol

        Vsap = self.get_vsap()
        Vsap = cupy.asarray([Vsap, Vsap])
        from gpu4pyscf.pbc.gto.int1e import int1e_kin
        T = int1e_kin(mol)
        S = self.get_ovlp(mol)
        Hsap = T + Vsap
        mo_energy, mo_coeff = self.eig(Hsap, S)

        mo_occ = self.get_occ(mo_energy, mo_coeff)
        return self.make_rdm1(mo_coeff, mo_occ)

    def get_init_guess(self, mol=None, key='minao', **kwargs):
        if not isinstance(key, str):
            return key
        dm = hf.SCF.get_init_guess(self, mol, key, **kwargs)
        if self.verbose >= logger.DEBUG1:
            nelec = cupy.einsum('nij,ji->n', dm, self.get_ovlp(mol)).real
            logger.debug1(self, 'Nelec from initial guess = %s', nelec)
        return dm

    def make_rdm1(self, mo_coeff=None, mo_occ=None, **kwargs):
        if mo_coeff is None:
            mo_coeff = self.mo_coeff
        if mo_occ is None:
            mo_occ = self.mo_occ
        return make_rdm1(mo_coeff, mo_occ, **kwargs)

    def eig(self, fock, s, overwrite=False, x=None):
        e_a, c_a = self._eigh(fock[0], s, x=x)
        e_b, c_b = self._eigh(fock[1], s, overwrite, x)
        nao, nmo = c_a.shape
        c = cupy.empty((2, nmo, nao), dtype=c_a.dtype).transpose(0,2,1)
        c[0] = c_a
        c[1] = c_b
        return cupy.stack((e_a,e_b)), c

    def get_veff(self, mol=None, dm=None, dm_last=None, vhf_last=None, hermi=1):
        if mol is None: mol = self.mol
        if dm is None: dm = self.make_rdm1()
        if isinstance(dm, cupy.ndarray) and dm.ndim == 2:
            dm = cupy.repeat(dm[None]*.5, 2, axis=0)
        ddm = dm = cupy.asarray(dm)
        if dm_last is not None and self.direct_scf:
            dm_last = cupy.asarray(dm_last)
            ddm = ddm - dm_last
        else:
            dm_last = None
        vj = self.get_j(mol, ddm[0]+ddm[1], hermi)
        ecoul = _trace_ecoul(vj, ddm, dm_last, vhf_last)
        vhf = self.get_k(mol, ddm, hermi)
        vhf *= -1
        vhf += vj
        if dm_last is not None:
            vhf += cupy.asarray(vhf_last)
        if ecoul is not None:
            vhf = tag_array(vhf, ecoul=ecoul)
        return vhf

    def spin_square(self, mo_coeff=None, s=None):
        if mo_coeff is None:
            mo_coeff = (self.mo_coeff[0][:,self.mo_occ[0]>0],
                        self.mo_coeff[1][:,self.mo_occ[1]>0])
        if s is None:
            s = self.get_ovlp()
        return spin_square(mo_coeff, s)

    def Gradients(self):
        from gpu4pyscf.grad import uhf
        return uhf.Gradients(self)

    def to_cpu(self):
        from gpu4pyscf.lib import utils
        mf = uhf_cpu.UHF(self.mol)
        utils.to_cpu(self, mf)
        return mf

    def to_ks(self, xc='HF'):
        '''Convert to UKS object.
        '''
        from gpu4pyscf import dft
        return self._transfer_attrs_(dft.UKS(self.mol, xc=xc))

    def stability(self, internal=True, external=False, verbose=None, return_status=False, **kwargs):
        from gpu4pyscf.scf.stability import uhf_stability
        return uhf_stability(self, internal, external, verbose, return_status, **kwargs)
