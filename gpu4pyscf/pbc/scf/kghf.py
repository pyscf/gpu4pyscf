# Copyright 2026 The PySCF Developers. All Rights Reserved.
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

"""Generalized Hartree-Fock for periodic systems with k-point sampling."""

__all__ = ['KGHF']

from functools import reduce
import numpy as np
import cupy as cp
from pyscf import gto, lib, __config__
from pyscf.data import nist
from pyscf.pbc.scf import kghf as kghf_cpu
from pyscf.pbc.scf import addons, chkfile as chkfile_cpu, kuhf as kuhf_cpu
from gpu4pyscf.lib import logger, utils
from gpu4pyscf.lib.cupy_helper import eigh, tag_array
from gpu4pyscf.lib.cusolver import eigh_std
from gpu4pyscf.scf import hf as mol_hf
from gpu4pyscf.scf import ghf as mol_ghf
from gpu4pyscf.pbc.scf import khf, ghf
from gpu4pyscf.pbc.gto.pseudo.pp_int import get_pp_soc
from gpu4pyscf.pbc.lib.kpts_helper import _as_kpts_array, _normalize_kpts


def get_jk(mf, cell=None, dm_kpts=None, hermi=0, kpts=None, kpts_band=None,
           with_j=True, with_k=True, omega=None, **kwargs):
    if dm_kpts is None: dm_kpts = mf.make_rdm1()
    if kpts is None: kpts = mf.kpts
    return ghf._get_jk(mf, dm_kpts, hermi, kpts, kpts_band, with_j, with_k, omega)


def get_occ(mf, mo_energy_kpts=None, mo_coeff_kpts=None):
    '''Label the occupancies for each orbital for sampled k-points.

    This is a k-point version of scf.hf.SCF.get_occ
    '''
    if mo_energy_kpts is None: mo_energy_kpts = mf.mo_energy
    assert isinstance(mo_energy_kpts, cp.ndarray)

    nkpts = len(mo_energy_kpts)
    nocc = mf.cell.tot_electrons(nkpts)
    nmo = mo_energy_kpts.size
    if nocc == 0:
        return cp.zeros_like(mo_energy_kpts)

    if nocc > nmo:
        raise RuntimeError('Failed to assign occupancies. '
                           f'Nocc ({nocc}) > Nmo ({nmo})')

    mo_energy = cp.sort(cp.hstack(mo_energy_kpts))
    fermi = mo_energy[nocc-1]
    mo_occ_kpts = (mo_energy_kpts <= fermi).astype(cp.float64)

    if int(mo_occ_kpts.sum()) != nocc:
        excess = int(mo_occ_kpts.sum()) - nocc
        k, orb = cp.where(mo_energy_kpts == fermi)
        mo_occ_kpts[k[-excess:], orb[-excess:]] = 0
        logger.warn(mf, 'Degenerate Fermi level. Removed %d excess occupations.', excess)

    if nocc < nmo:
        homo, lumo = mo_energy[nocc-1:nocc+1].get()
        gap = (lumo - homo) * nist.HARTREE2EV
        mf.scf_summary['gap'] = gap
        if mf.verbose >= logger.INFO:
            if homo+1e-3 > lumo:
                logger.warn(mf, 'HOMO %.12g == LUMO %.12g', homo, lumo)
            else:
                logger.info(mf, '  HOMO = %.12g  LUMO = %.12g  gap/eV = %.5f',
                            homo, lumo, gap)

        if mf.kpts.time_reversal and homo+1e-5 > lumo:
            idx = np.array([(k, k_conj) for k, k_conj in mf.iter_kpt_pairs()
                            if k_conj is not None])
            if not cp.array_equal(mo_occ_kpts[idx[:,0]], mo_occ_kpts[idx[:,1]]):
                logger.warn(mf, 'Time-reversal symmetry in the k-sampling is broken. '
                            'k/-k pairs have unequal occupations.')
        if mf.time_reversal_symmetry and homo+1e-5 > lumo:
            # Kramers pairs are degenerated, must be both occupied or unoccupied
            for k, (energies, occ) in enumerate(zip(mo_energy_kpts, mo_occ_kpts)):
                occupied = energies[occ > 0]
                virtual = energies[occ == 0]
                if occupied.size and virtual.size and virtual.min() - occupied.max() < 1e-5:
                    logger.warn(mf, f'Degenerate HOMO and LUMO at k-point {k}')
    else:
        logger.info(mf, 'HOMO = %.12g (no LUMO)', mo_energy[nocc-1])

    if mf.verbose >= logger.DEBUG:
        np.set_printoptions(threshold=len(mo_energy))
        logger.debug(mf, '     k-point                  mo_energy')
        for k,kpt in enumerate(mf.kpts.kpts_scaled):
            logger.debug(mf, '  %2d (%6.3f %6.3f %6.3f)   %s %s',
                         k, kpt[0], kpt[1], kpt[2],
                         mo_energy_kpts[k][mo_occ_kpts[k]> 0],
                         mo_energy_kpts[k][mo_occ_kpts[k]==0])
        np.set_printoptions(threshold=1000)

    # GPU KSCF stores occupations as a dense CuPy array.
    return mo_occ_kpts


def _cast_mol_init_guess(fn):
    def fn_init_guess(mf, cell=None, kpts=None):
        if cell is None: cell = mf.cell
        if kpts is None: kpts = mf.kpts
        kpts, _ = _normalize_kpts(cell, kpts)
        dm = mol_ghf._from_rhf_init_dm(fn(cell))
        nkpts = len(kpts)
        dm_kpts = cp.stack([dm] * nkpts)
        return dm_kpts
    fn_init_guess.__name__ = fn.__name__
    fn_init_guess.__doc__ = (
        'Generates initial guess density matrix and the orbitals of the initial '
        'guess DM ' + fn.__doc__)
    return fn_init_guess


def _time_reversal_rotation(c):
    """Apply operator T = i sigma_y K to MO coefficents."""
    nao = c.shape[0] // 2
    a = c[:nao]
    b = c[nao:]
    return cp.vstack((b, -a)).conj()


class KGHF(khf.KSCF):

    time_reversal_symmetry = False
    with_soc = None

    _keys = {'with_soc'}

    def __init__(self, cell, kpts=None,
                 exxdiv=getattr(__config__, 'pbc_scf_SCF_exxdiv', 'ewald')):
        khf.KSCF.__init__(self, cell, kpts, exxdiv)
        self.with_soc = None

    get_bands = kghf_cpu.KGHF.get_bands
    get_jk = get_jk
    get_occ = get_occ
    init_guess_by_1e = khf.KRHF.init_guess_by_1e
    init_guess_by_huckel = khf._cast_mol_init_guess(ghf.GHF.init_guess_by_huckel)
    init_guess_by_mod_huckel = khf._cast_mol_init_guess(ghf.GHF.init_guess_by_mod_huckel)
    density_fit = khf.KRHF.density_fit
    stability = gen_response = nuc_grad_method = Gradients = NotImplemented
    newton = canonicalize = NotImplemented
    smearing = NotImplemented
    _transfer_attrs_ = ghf.GHF._transfer_attrs_

    init_guess_by_minao = khf._cast_mol_init_guess(mol_ghf.GHF.init_guess_by_minao)
    init_guess_by_atom = khf._cast_mol_init_guess(mol_ghf.GHF.init_guess_by_atom)

    def get_init_guess(self, cell=None, key='minao', s1e=None):
        assert isinstance(key, str)
        key = key.lower()
        if cell is None: cell = self.cell
        dm = mol_hf.SCF.get_init_guess(self, cell, key)
        nkpts = len(self.kpts)
        assert dm.ndim == 3 and len(dm) == nkpts

        if s1e is None:
            s1e = self.get_ovlp(cell, self.kpts)
        ne = float(cp.einsum('kij,kji->', dm, s1e).real)
        nelectron = float(cell.tot_electrons(nkpts))
        if abs(ne - nelectron) > 0.01*nkpts:
            logger.debug(self, 'Normalizing initial guess from %g to %g electrons per cell',
                         ne/nkpts, nelectron/nkpts)
            dm *= nelectron / ne
            if hasattr(dm, 'mo_coeff'):
                dm.mo_occ *= nelectron / ne
        return dm

    def init_guess_by_chkfile(self, chkfile=None, project=None, kpts=None):
        '''Read periodic HF/KS orbitals into a spin-AO density on kpts.

        project controls projection onto the current AO basis; None projects
        when the basis differs. Spinor projection normalizes both spin blocks
        together. Different k-point meshes use PySCF's density projection.
        kpts is an (nkpts, 3) array in inverse Bohr, defaulting to self.kpts.
        The returned CuPy density has shape (nkpts, 2*nao, 2*nao).
        '''
        # CPU KGHF currently binds the molecular checkpoint reader, which
        # cannot restore k-point spinors. Reuse its periodic projection tools.
        if chkfile is None: chkfile = self.chkfile
        if kpts is None: kpts = self.kpts
        kpts = np.asarray(_as_kpts_array(kpts)).reshape(-1, 3)
        cell = self.cell
        chk_cell, scf_rec = chkfile_cpu.load_scf(chkfile)
        mo = scf_rec['mo_coeff']
        occ = scf_rec['mo_occ']
        chk_kpts = np.asarray(scf_rec.get('kpts', scf_rec.get('kpt', np.zeros(3))))
        chk_kpts = chk_kpts.reshape(-1, 3)
        if 'kpts' not in scf_rec and np.ndim(mo) == 2:
            mo = [mo]
            occ = [occ]
        if np.ndim(mo[0]) != 2 or mo[0].shape[0] != 2*chk_cell.nao:
            # Reuse the periodic reader for restricted/unrestricted orbitals.
            dm = cp.asarray(kuhf_cpu.init_guess_by_chkfile(
                cell, chkfile, project, kpts))
            return ghf._block_diag(dm[0], dm[1])

        if project is None:
            project = not gto.same_basis_set(chk_cell, cell)
        if project:
            nao = chk_cell.nao
            moa = addons.project_mo_nr2nr(chk_cell, [c[:nao] for c in mo],
                                         cell, chk_kpts)
            mob = addons.project_mo_nr2nr(chk_cell, [c[nao:] for c in mo],
                                         cell, chk_kpts)
            ovlp = cell.pbc_intor('int1e_ovlp', hermi=1, kpts=chk_kpts)
            mo = []
            for a, b, s in zip(moa, mob, ovlp):
                norm = (np.einsum('pi,pi->i', a.conj(), s.dot(a)) +
                        np.einsum('pi,pi->i', b.conj(), s.dot(b))).real
                mo.append(np.vstack((a, b)) / np.sqrt(norm))
        dm = cp.stack([mol_hf.make_rdm1(c, o) for c, o in zip(mo, occ)])
        if chk_kpts.shape != kpts.shape or not np.allclose(chk_kpts, kpts):
            dm = cp.asarray(addons.project_dm_k2k(
                cell, cp.asnumpy(dm), chk_kpts, kpts))
        # Spinor densities may be complex even at Gamma.
        return dm

    def get_hcore(self, cell=None, kpts=None):
        if cell is None: cell = self.cell
        if kpts is None: kpts = self.kpts
        h = ghf._block_diag(khf.KSCF.get_hcore(self, cell, kpts))
        if self.with_soc and cell._pseudo:
            vl_soc = get_pp_soc(cell, kpts)
            s = .5 * cp.asarray(lib.PauliMatrices)
            vl_soc = cp.einsum('sxy,kspq->kxpyq', 1j * s, vl_soc)
            h = h + vl_soc.reshape(h.shape)
        if self.with_soc and cell.has_ecp_soc():
            raise NotImplementedError('ECP in PBC SCF')
        return h

    def get_ovlp(self, cell=None, kpts=None):
        return ghf._block_diag(khf.KSCF.get_ovlp(self, cell, kpts))

    def eig(self, h_kpts, s_kpts, overwrite=False, x=None, time_reversal_symmetry=None):
        # If time_reversal_symmetry is disabled, handle every k-point separately
        if time_reversal_symmetry is False:
            return super().eig(h_kpts, s_kpts, overwrite, x, False)

        # when mesh_symmetry is available, k/-k symmetry should always hold
        mesh_symmetry = self.kpts.time_reversal
        if mesh_symmetry:
            return super().eig(h_kpts, s_kpts, overwrite, x, mesh_symmetry)

        if time_reversal_symmetry is None:
            time_reversal_symmetry = self.time_reversal_symmetry

        # Neither physical TRS nor k-mesh TRS is available, handle every k-point separately
        if not time_reversal_symmetry and not mesh_symmetry:
            return super().eig(h_kpts, s_kpts, overwrite, x, False)

        # The remaining case: physical_TRS=True, k-mesh_TRS=False
        nkpts, nao = h_kpts.shape[:2]
        eig_kpts = cp.empty((nkpts, nao))
        mo_coeff_kpts = cp.empty((nkpts, nao, nao), dtype=h_kpts.dtype)

        count = 0
        if x is None:
            for k, k_conj in self.iter_kpt_pairs(time_reversal_symmetry=True):
                h_k = h_kpts[k]
                s_k = s_kpts[k]
                e, c = eigh(h_k, s_k, overwrite)
                eig_kpts[k] = e
                mo_coeff_kpts[k] = c
                count += 1
                if k_conj is not None and k != k_conj:
                    eig_kpts[k_conj] = e
                    mo_coeff_kpts[k_conj] = _time_reversal_rotation(c)
                    count += 1
        else:
            for k, k_conj in self.iter_kpt_pairs(time_reversal_symmetry=True):
                h_k = h_kpts[k]
                xk = x[k]
                e, c = eigh_std(xk.conj().T @ h_k @ xk)
                nmo = len(e)
                eig_kpts[k, :nmo] = e
                mo_coeff_kpts[k, :, :nmo] = xk @ c
                if nmo < nao:
                    eig_kpts[k, nmo:] = abs(e.max()) * 2 + khf.PBC_LINDEP_MO_ENERGY_OFFSET
                    mo_coeff_kpts[k, :, nmo:] = 0
                count += 1
                if k_conj is not None and k != k_conj:
                    eig_kpts[k_conj] = eig_kpts[k]
                    mo_coeff_kpts[k_conj] = _time_reversal_rotation(mo_coeff_kpts[k])
                    count += 1
        assert count == nkpts, 'mf.kpts and the input h matrices are inconsistent'
        return eig_kpts, mo_coeff_kpts

    def get_j(self, cell=None, dm_kpts=None, hermi=0, kpts=None, kpts_band=None,
              omega=None):
        return self.get_jk(cell, dm_kpts, hermi, kpts, kpts_band, True, False, omega)[0]

    def get_k(self, cell=None, dm_kpts=None, hermi=0, kpts=None, kpts_band=None,
              omega=None):
        return self.get_jk(cell, dm_kpts, hermi, kpts, kpts_band, False, True, omega)[1]

    def get_veff(self, cell=None, dm_kpts=None, dm_last=None, vhf_last=None, hermi=1,
                 kpts=None, kpts_band=None):
        if dm_kpts is None: dm_kpts = self.make_rdm1()
        vj, vk = self.get_jk(cell, dm_kpts, hermi, kpts, kpts_band, True, True)
        vhf = vj - vk
        if dm_kpts.ndim == 3 and kpts_band is None:
            nkpts = len(dm_kpts)
            ecoul = float(cp.einsum('Kij,Kji->', dm_kpts, vj).real) * .5/nkpts
            vhf = tag_array(vhf, ecoul=ecoul)
        return vhf

    def get_grad(self, mo_coeff_kpts, mo_occ_kpts, fock=None):
        '''
        returns 1D array of gradients, like non K-pt version
        note that occ and virt indices of different k pts now occur
        in sequential patches of the 1D array
        '''
        if fock is None:
            dm1 = self.make_rdm1(mo_coeff_kpts, mo_occ_kpts)
            fock = self.get_hcore(self.cell, self.kpts) + self.get_veff(self.cell, dm1)

        def grad(mo, mo_occ, fock):
            occidx = mo_occ > 0
            viridx = ~occidx
            g = reduce(cp.dot, (mo[:,viridx].conj().T, fock, mo[:,occidx]))
            return g.ravel()

        grad_kpts = [grad(mo, mo_occ_kpts[k], fock[k])
                     for k, mo in enumerate(mo_coeff_kpts)]
        return cp.hstack(grad_kpts)

    def get_fermi(self, mo_energy_kpts=None, mo_occ_kpts=None):
        '''Fermi level
        '''
        if mo_energy_kpts is None: mo_energy_kpts = self.mo_energy
        if mo_occ_kpts is None: mo_occ_kpts = self.mo_occ

        # GHF occupations count one electron per spin orbital.
        assert (mo_energy_kpts[0].ndim == 1)
        assert (mo_occ_kpts[0].ndim == 1)

        # occ array in mo_occ_kpts may have different size. See issue #250
        nocc = sum(mo_occ.sum() for mo_occ in mo_occ_kpts)
        # nocc may not be perfect integer when smearing is enabled
        nocc = int(nocc.round(3))
        fermi = cp.sort(cp.hstack(mo_energy_kpts))[nocc-1]

        for k, mo_e in enumerate(mo_energy_kpts):
            mo_occ = mo_occ_kpts[k]
            if mo_occ[mo_e > fermi].sum() > 1.:
                logger.warn(self, 'Occupied band above Fermi level: \n'
                            'k=%d, mo_e=%s, mo_occ=%s', k, mo_e, mo_occ)
        return float(fermi)

    def get_rho(self, dm=None, grids=None, kpts=None):
        if kpts is None: kpts = self.kpts
        return ghf.GHF.get_rho(self, dm, grids, kpts)

    x2c1e = x2c = ghf.GHF.x2c1e

    def to_ghf(self):
        '''Return a copy of this periodic KGHF object.'''
        return self.copy()

    def to_ks(self, xc='HF'):
        '''Convert to periodic KGKS with the requested XC functional.'''
        from gpu4pyscf.pbc.dft.kgks import KGKS
        return self._transfer_attrs_(KGKS(self.cell, self.kpts, xc=xc))

    to_gks = to_ks

    def to_cpu(self):
        mf = kghf_cpu.KGHF(self.cell, self.kpts.kpts)
        with lib.temporary_env(self, _numint=None):
            utils.to_cpu(self, out=mf)
        return mf
