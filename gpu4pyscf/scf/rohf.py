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

from functools import reduce
import numpy as np
import cupy
from pyscf.scf import rohf as rohf_cpu
from gpu4pyscf.scf import hf, uhf
from gpu4pyscf.lib.cupy_helper import tag_array, contract
from gpu4pyscf.lib import logger


def _to_uhf_dm(dm):
    """Adapt shared-orbital density tags for unrestricted J/K and DFT routines."""
    mo_coeff = getattr(dm, 'mo_coeff', None)
    mo_occ = getattr(dm, 'mo_occ', None)
    if dm.ndim == 2:
        # A spin-summed density is split equally, including its orbital tags.
        dm = cupy.repeat(cupy.asarray(dm)[None]*.5, 2, axis=0)
        if mo_coeff is not None:
            mo_coeff = cupy.repeat(mo_coeff[None], 2, axis=0)
            mo_occ = cupy.repeat(mo_occ[None]*.5, 2, axis=0)
    elif mo_coeff is not None and mo_coeff.ndim == 2:
        mo_coeff = cupy.repeat(mo_coeff[None], 2, axis=0)
        if mo_occ.ndim == 1:
            mo_occa = cupy.minimum(mo_occ, 1.)
            mo_occb = mo_occ - mo_occa
            mo_occ = cupy.stack([mo_occa, mo_occb])
    if mo_coeff is not None:
        dm = tag_array(dm, mo_coeff=mo_coeff, mo_occ=mo_occ)
    return dm


def get_roothaan_fock(focka_fockb, dma_dmb, s):
    '''Roothaan's effective fock.
    Ref. http://www-theor.ch.cam.ac.uk/people/ross/thesis/node15.html

    ======== ======== ====== =========
    space     closed   open   virtual
    ======== ======== ====== =========
    closed      Fc      Fb     Fc
    open        Fb      Fc     Fa
    virtual     Fc      Fa     Fc
    ======== ======== ====== =========

    where Fc = (Fa + Fb) / 2

    Returns:
        Roothaan effective Fock matrix
    '''
    nao = s.shape[0]
    focka, fockb = focka_fockb
    dma, dmb = dma_dmb
    fc = (focka + fockb) * .5
# Projector for core, open-shell, and virtual
    pc = cupy.dot(dmb, s)
    po = cupy.dot(dma-dmb, s)
    pv = cupy.eye(nao) - cupy.dot(dma, s)
    fock  = reduce(cupy.dot, (pc.conj().T, fc, pc)) * .5
    fock += reduce(cupy.dot, (po.conj().T, fc, po)) * .5
    fock += reduce(cupy.dot, (pv.conj().T, fc, pv)) * .5
    fock += reduce(cupy.dot, (po.conj().T, fockb, pc))
    fock += reduce(cupy.dot, (po.conj().T, focka, pv))
    fock += reduce(cupy.dot, (pv.conj().T, fc, pc))
    fock = fock + fock.conj().T
    fock = tag_array(fock, focka=focka, fockb=fockb)
    return fock

def canonicalize(mf, mo_coeff, mo_occ, fock=None):
    '''Canonicalization diagonalizes the Fock matrix within occupied, open,
    virtual subspaces separatedly (without change occupancy).
    '''
    if getattr(fock, 'focka', None) is None:
        dm = mf.make_rdm1(mo_coeff, mo_occ)
        fock = mf.get_fock(dm=dm)
    mo_e, mo_coeff = hf.canonicalize(mf, mo_coeff, mo_occ, fock)
    fa, fb = fock.focka, fock.fockb
    mo_ea = contract('pi,pi->i', mo_coeff.conj(), fa.dot(mo_coeff)).real
    mo_eb = contract('pi,pi->i', mo_coeff.conj(), fb.dot(mo_coeff)).real
    mo_e = tag_array(mo_e, mo_ea=mo_ea, mo_eb=mo_eb)
    return mo_e, mo_coeff

_ROHF_GET_OCC_IMPL = hf.return_cupy_array(rohf_cpu.ROHF.get_occ)


class ROHF(hf.RHF):
    from gpu4pyscf.lib.utils import to_cpu, to_gpu, device

    nelec = rohf_cpu.ROHF.nelec
    check_sanity = hf.SCF.check_sanity
    get_jk = hf.RHF.get_jk
    scf = kernel = hf.RHF.kernel
    # FIXME: Needs more tests for get_fock and get_occ
    def get_occ(self, mo_energy=None, mo_coeff=None):
        return _ROHF_GET_OCC_IMPL(self, mo_energy, mo_coeff)
    get_hcore = hf.RHF.get_hcore
    get_ovlp = hf.RHF.get_ovlp
    init_guess_by_huckel     = hf.return_cupy_array(rohf_cpu.ROHF.init_guess_by_huckel)
    init_guess_by_mod_huckel = hf.return_cupy_array(rohf_cpu.ROHF.init_guess_by_mod_huckel)
    init_guess_by_1e         = hf.return_cupy_array(rohf_cpu.ROHF.init_guess_by_1e)
    init_guess_by_chkfile    = hf.return_cupy_array(rohf_cpu.ROHF.init_guess_by_chkfile)
    make_rdm2 = NotImplemented
    x2c = x2c1e = sfx2c1e = NotImplemented
    stability = NotImplemented
    mulliken_meta = NotImplemented
    nuc_grad_method = NotImplemented

    canonicalize = canonicalize

    def init_guess_by_minao(self, mol=None, high_spin=False):
        dm = hf.SCF.init_guess_by_minao(self, mol, high_spin=high_spin)
        if high_spin:
            return tag_array(dm, mo_coeff=dm.mo_coeff[0],
                             mo_occ=dm.mo_occ[0]+dm.mo_occ[1])
        # Explicit spin occupations preserve the spin-averaged atomic guess.
        return tag_array(cupy.stack([dm*.5, dm*.5]), mo_coeff=dm.mo_coeff,
                         mo_occ=cupy.stack([dm.mo_occ*.5, dm.mo_occ*.5]))

    def init_guess_by_atom(self, mol=None, high_spin=False):
        dm = hf.SCF.init_guess_by_atom(self, mol, high_spin=high_spin)
        if high_spin:
            return tag_array(dm, mo_coeff=dm.mo_coeff[0],
                             mo_occ=dm.mo_occ[0]+dm.mo_occ[1])
        return tag_array(cupy.stack([dm*.5, dm*.5]), mo_coeff=dm.mo_coeff,
                         mo_occ=cupy.stack([dm.mo_occ*.5, dm.mo_occ*.5]))

    get_init_guess = hf.SCF.get_init_guess

    def make_rdm1(self, mo_coeff=None, mo_occ=None, **kwargs):
        '''One-particle density matrix from shared spatial orbitals.

        A 1D mo_occ gives total occupations, split into aligned alpha/beta
        channels. Fractional occupations are supported for atomic guesses.
        '''
        if mo_coeff is None: mo_coeff = self.mo_coeff
        if mo_occ is None: mo_occ = self.mo_occ
        if isinstance(mo_occ, cupy.ndarray) and mo_occ.ndim == 1:
            mo_occa = cupy.minimum(mo_occ, 1.)
            mo_occb = mo_occ - mo_occa
        else:
            mo_occa, mo_occb = mo_occ
        dm_a = cupy.dot(mo_coeff*mo_occa, mo_coeff.conj().T)
        dm_b = cupy.dot(mo_coeff*mo_occb, mo_coeff.conj().T)
        return tag_array((dm_a, dm_b), mo_coeff=mo_coeff, mo_occ=mo_occ)

    def eig(self, fock, s, overwrite=False, x=None):
        e, c = self._eigh(fock, s, overwrite, x)
        if getattr(fock, 'focka', None) is not None:
            mo_ea = contract('pi,pi->i', c.conj(), fock.focka.dot(c)).real
            mo_eb = contract('pi,pi->i', c.conj(), fock.fockb.dot(c)).real
            e = tag_array(e, mo_ea=mo_ea, mo_eb=mo_eb)
        return e, c

    def energy_elec(self, dm=None, h1e=None, vhf=None):
        if dm is None: dm = self.make_rdm1()
        elif isinstance(dm, cupy.ndarray) and dm.ndim == 2:
            dm = cupy.repeat(dm[None]*.5, 2, axis=0)
        return uhf.energy_elec(self, dm, h1e, vhf)

    def get_veff(self, mol=None, dm=None, dm_last=None, vhf_last=None, hermi=1):
        if dm is None:
            dm = self.make_rdm1()
        dm = _to_uhf_dm(dm)
        return uhf.UHF.get_veff(self, mol, dm, dm_last, vhf_last, hermi)

    def get_fock(self, h1e=None, s1e=None, vhf=None, dm=None, cycle=-1, diis=None,
                 diis_start_cycle=None, level_shift_factor=None, damp_factor=None,
                 fock_last=None):
        '''Build fock matrix based on Roothaan's effective fock.
        See also :func:`get_roothaan_fock`
        '''
        if h1e is None: h1e = self.get_hcore()
        if s1e is None: s1e = self.get_ovlp()
        if vhf is None: vhf = self.get_veff(self.mol, dm)
        if dm is None: dm = self.make_rdm1()
        if isinstance(dm, cupy.ndarray) and dm.ndim == 2:
            dm = cupy.repeat(dm[None]*.5, 2, axis=0)
# To Get orbital energy in get_occ, we saved alpha and beta fock, because
# Roothaan effective Fock cannot provide correct orbital energy with `eig`
# TODO, check other treatment  J. Chem. Phys. 133, 141102
        # Build one contiguous (2, nao, nao) spin Fock array and expose slices
        # as focka/fockb so native ODIIS receives oda_fock directly without an
        # extra 2*nao^2 cp.stack copy per cycle, while custom DIIS subclasses
        # retain the (focka, fockb) tuple contract.
        if isinstance(vhf, (tuple, list)):
            fock_ab = cupy.stack([cupy.asarray(h1e) + cupy.asarray(v) for v in vhf], axis=0)
        else:
            fock_ab = cupy.asarray(h1e) + cupy.asarray(vhf)
        focka, fockb = fock_ab[0], fock_ab[1]
        f = get_roothaan_fock((focka,fockb), dm, s1e)
        if cycle < 0 and diis is None:  # Not inside the SCF iteration
            return f

        if diis_start_cycle is None:
            diis_start_cycle = self.diis_start_cycle
        if damp_factor is None:
            damp_factor = self.damp

        dm_tot = dm[0] + dm[1]
        if damp_factor is not None:
            raise NotImplementedError('ROHF Fock-damping')
        is_native_odiis = (
            diis is not None
            and type(diis) is hf.diis.ODIIS
            and 'update' not in getattr(diis, '__dict__', {})
            and getattr(getattr(diis, 'update', None), '__func__', None) is hf._NATIVE_ODIIS_UPDATE
        )
        oda_fock_arg = fock_ab if is_native_odiis else (focka, fockb)
        if diis and cycle >= diis_start_cycle:
            # Pass spin-resolved (dm_a, dm_b) and (focka, fockb) alongside Roothaan
            # effective Fock f so ODIIS evaluates exact spin-summed ODA slopes
            # Tr[dD_a F_a + dD_b F_b] instead of approximate Tr[dD_tot F_roothaan].
            f = hf._call_diis_update(
                diis, s1e, dm_tot, f, self, h1e, vhf, fock_last,
                oda_dm=dm, oda_fock=oda_fock_arg,
            )
        elif diis and 0 <= cycle < diis_start_cycle and hasattr(diis, 'record_raw_fock'):
            diis.record_raw_fock(
                dm_tot, f, self, h1e, vhf,
                oda_dm=dm, oda_fock=oda_fock_arg,
            )

        if level_shift_factor is None:
            level_shift_factor = self.level_shift
        if level_shift_factor is not None:
            f = hf.level_shift(s1e, dm_tot*.5, f, level_shift_factor)
        f = tag_array(f, focka=focka, fockb=fockb)
        return f

    def get_grad(self, mo_coeff, mo_occ, fock):
        '''ROHF gradients is the off-diagonal block [co + cv + ov], where
        [ cc co cv ]
        [ oc oo ov ]
        [ vc vo vv ]
        '''
        occidxa = mo_occ > 0
        occidxb = mo_occ == 2
        viridxa = ~occidxa
        viridxb = ~occidxb
        uniq_var_a = viridxa.reshape(-1,1) & occidxa
        uniq_var_b = viridxb.reshape(-1,1) & occidxb

        if getattr(fock, 'focka', None) is not None:
            focka = fock.focka
            fockb = fock.fockb
        elif isinstance(fock, (tuple, list)) or getattr(fock, 'ndim', None) == 3:
            focka, fockb = fock
        else:
            focka = fockb = fock
        focka = mo_coeff.conj().T.dot(focka).dot(mo_coeff)
        fockb = mo_coeff.conj().T.dot(fockb).dot(mo_coeff)

        g = cupy.zeros_like(focka)
        g[uniq_var_a]  = focka[uniq_var_a]
        g[uniq_var_b] += fockb[uniq_var_b]
        return g[uniq_var_a | uniq_var_b]

    def newton(self):
        from gpu4pyscf.scf.soscf import newton
        return newton(self)

    def spin_square(self, mo_coeff=None, s=None):
        '''Spin square and multiplicity of a ROHF determinant'''
        neleca, nelecb = self.nelec
        ms = (neleca - nelecb) * .5
        ss = ms * (ms + 1)
        return ss, ms*2+1

    def to_ks(self, xc='HF'):
        '''Convert to UKS object.
        '''
        from gpu4pyscf import dft
        return self._transfer_attrs_(dft.ROKS(self.mol, xc=xc))




class HF1e(ROHF):
    def kernel(self, *args):
        # Preserve the caller-selected DIIS instance before rejecting HF1e.
        from gpu4pyscf.scf.odiis import _validate_direct_odiis_entry
        _validate_direct_odiis_entry(self)
        logger.info(self, '\n')
        logger.info(self, '******** 1 electron system ********')
        h = self.get_hcore()
        s = self.get_ovlp()
        self.mo_energy, self.mo_coeff = self.eig(h, s)
        self.mo_occ = self.get_occ(self.mo_energy, self.mo_coeff)
        self.e_tot = self.mo_energy[0].real.get() + self.mol.energy_nuc()
        if self.chkfile:
            self.dump_chk({
                'e_tot': self.e_tot,
                'mo_energy': self.mo_energy,
                'mo_coeff': self.mo_coeff,
                'mo_occ': self.mo_occ
            })
        self.converged = True
        self._finalize()
        return self.e_tot
    scf = kernel
