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
Non-relativistic Restricted Kohn-Sham for periodic systems at a single k-point
'''

__all__ = [
    'RKS', 'KohnShamDFT',
]

import numpy as np
import cupy as cp
from pyscf import lib
from pyscf.pbc.dft import rks as rks_cpu
from gpu4pyscf.lib import logger, utils
from gpu4pyscf.dft import rks as mol_ks
from gpu4pyscf.pbc.gto import int1e
from gpu4pyscf.pbc.scf import hf as pbchf, khf
from gpu4pyscf.pbc.df.df import GDF
from gpu4pyscf.pbc.dft import gen_grid
from gpu4pyscf.pbc.dft import numint
from gpu4pyscf.pbc.dft import multigrid, multigrid_v3
from gpu4pyscf.pbc.lib.kpts import KPointSampling
from gpu4pyscf.lib.cupy_helper import tag_array, get_avail_mem
from pyscf import __config__

def get_veff(ks, cell=None, dm=None, dm_last=None, vhf_last=None, hermi=1,
             kpt=None, kpts_band=None):
    '''Coulomb + XC functional

    .. note::
        This function will change the ks object.

    Args:
        ks : an instance of :class:`RKS`
            XC functional are controlled by ks.xc attribute.  Attribute
            ks.grids might be initialized.
        dm : ndarray or list of ndarrays
            A density matrix or a list of density matrices

    Returns:
        matrix Veff = J + Vxc.  Veff can be a list matrices, if the input
        dm is a list of density matrices.
    '''
    from gpu4pyscf.pbc.dft.krks import _get_jk

    if cell is None: cell = ks.cell
    if dm is None: dm = ks.make_rdm1()
    if kpt is None: kpt = ks.kpt

    log = logger.new_logger(ks)
    t0 = log.init_timer()
    mem_avail = get_avail_mem()
    log.debug1('available GPU memory for rks.get_veff: %.3f GB', mem_avail/1e9)

    assert hermi != 2
    ground_state = kpts_band is None
    ni = ks._numint
    hybrid = ni.libxc.is_hybrid_xc(ks.xc)
    exx = enlc = 0

    if isinstance(ni, multigrid.MultiGridNumIntBase):
        if ks.do_nlc():
            raise NotImplementedError(f'MultiGrid for NLC functional {ks.xc} + {ks.nlc}')
        n, exc, vxc = ni.nr_rks(
            cell, ks.grids, ks.xc, dm, 0, hermi, kpt, kpts_band, with_j=True)
        log.debug('nelec by numeric integration = %s', n)
        j_in_xc = True
        ecoul = vxc.ecoul
    else:
        j_in_xc = False
        ks.initialize_grids(cell, dm, kpt)
        n, exc, vxc = ni.nr_rks(cell, ks.grids, ks.xc, dm, 0, hermi, kpt, kpts_band)
        log.debug('nelec by numeric integration = %s', n)
        if ks.do_nlc():
            warning_message = "ATTENTION!!! VV10 is only valid for open boundary, and it is incorrect for actual periodic system! " \
                              "Lattice summation is not performed for the double integration. " \
                              "Please use only under open boundary, i.e. neighbor images are well separated, and " \
                              "all atoms belonging to one image is placed in the same image in the input."
            log.warn(warning_message)
            print(warning_message) # This is an important warning, so print even if verbose == 0.

            if ni.libxc.is_nlc(ks.xc):
                xc = ks.xc
            else:
                assert ni.libxc.is_nlc(ks.nlc)
                xc = ks.nlc
            n, enlc, vnlc = ni.nr_nlc_vxc(cell, ks.nlcgrids, xc, dm, 0, hermi, kpt)
            exc += enlc
            vxc += vnlc
            log.debug('nelec with nlc grids = %s', n)
        log.timer_debug1('vxc', *t0)

    vj, vk, vj_sr, vk_sr = _get_jk(
        ks, cell, dm, hermi, kpt, kpts_band, not j_in_xc, dm_last, vhf_last)
    if not j_in_xc:
        vxc += vj
        ecoul = None
        if ground_state:
            ecoul = float(cp.einsum('ij,ji->', dm, vj).real.get()) * .5
    if hybrid:
        vxc -= .5 * vk
        if ground_state:
            exx = -float(cp.einsum('ij,ji->', dm, vk).real.get()) * .25
            exc += exx
    vxc = tag_array(vxc, ecoul=ecoul, exc=exc, exx=exx, enlc=enlc)
    if vj_sr is not None:
        vxc.vj = vj_sr
    if vk_sr is not None:
        vxc.vk = vk_sr
    logger.timer(ks, 'veff', *t0)
    return vxc

NELEC_ERROR_TOL = getattr(__config__, 'pbc_dft_rks_prune_error_tol', 0.02)
def prune_small_rho_grids_(mf, cell, dm, grids, kpts):
    rho = mf.get_rho(dm, grids, kpts)
    n = rho.dot(grids.weights)
    if abs(n-cell.nelectron) < NELEC_ERROR_TOL*n:
        rho *= grids.weights
        size0 = grids.weights.size
        idx = abs(rho) > mf.small_rho_cutoff / size0
        grids.coords  = grids.coords [idx]
        grids.weights = grids.weights[idx]
        grids.quadrature_weights = grids.quadrature_weights[idx]
        grids.supatm_idx = grids.supatm_idx[idx]
        logger.debug(mf, 'Drop grids %d', size0 - grids.weights.size)
    return grids

class KohnShamDFT(mol_ks.KohnShamDFT):
    '''PBC-KS'''

    _keys = rks_cpu.KohnShamDFT._keys

    small_rho_cutoff = getattr(__config__, 'dft_rks_RKS_small_rho_cutoff', 0)

    def __init__(self, xc='LDA,VWN'):
        self.xc = xc
        self.grids = gen_grid.UniformGrids(self.cell)
        self.nlc = ''
        self.nlcgrids = gen_grid.UniformGrids(self.cell)
        if isinstance(self, khf.KSCF):
            self._numint = numint.KNumInt()
        else:
            self._numint = numint.NumInt()

    def PCM(self, solvent_obj=None, *, method='SSCS'):
        from gpu4pyscf.pbc.solvent import PCM
        return PCM(self, solvent_obj, method=method)

    def build(self, cell=None):
        # kpts is a property of KSCF class, must be assigned via setattr.
        if 'kpts_sampling' in self.__dict__:
            self.kpts = KPointSampling.loads(self.__dict__.pop('kpts_sampling'))
            self.__dict__.pop('kpts', None)
        elif 'kpts' in self.__dict__:
            self.kpts = self.__dict__.pop('kpts')
        elif 'kpt' in self.__dict__:
            self.kpt = self.__dict__.pop('kpt')

        kpts = self.kpts
        # for GDF and MDF
        with_df = self.with_df
        if (isinstance(with_df, GDF) and
            self._numint.libxc.is_hybrid_xc(self.xc) and
            len(kpts) > 1 and getattr(with_df, '_j_only', False)):
            logger.warn(self, 'df.j_only cannot be used with hybrid functional')
            self.with_df._j_only = False
            self.with_df.reset()

        if isinstance(with_df, GDF):
            if isinstance(self.grids, gen_grid.UniformGrids):
                cell = self.cell
                logger.warn(cell, 'Uniform grids are used for the PBC GDF method. '
                            'Note: this differs from PySCF default settings which employ the Becke grids.')
                ngrids = np.prod(cell.mesh)
                if ngrids > 150000 * cell.natm:
                    logger.warn(cell, '''
Compact basis functions are found in the system. It is recommended to use Becke grids as that in PySCF:
    from gpu4pyscf.pbc.dft import BeckeGrids
    mf.grids = BeckeGrids(cell)
    mf.nlcgrids = BeckeGrids(cell).set(level=1)''')

        if self.verbose >= logger.WARN:
            self.check_sanity()
        return self

    def reset(self, cell=None):
        if cell is not None:
            self.cell = cell
        pbchf.SCF.reset(self, cell)
        self.grids.reset(cell)
        self.nlcgrids.reset(cell)
        if hasattr(self, 'cphf_grids'):
            self.cphf_grids.reset(cell)
        return self

    def dump_flags(self, verbose=None):
        logger.info(self, 'XC functionals = %s', self.xc)
        logger.info(self, 'small_rho_cutoff = %g', self.small_rho_cutoff)
        self.grids.dump_flags(verbose)
        return self

    get_veff = NotImplemented
    get_rho = NotImplemented

    density_fit = NotImplemented
    rs_density_fit = NotImplemented

    jk_method = NotImplemented

    to_rks = NotImplemented
    to_uks = NotImplemented
    to_gks = NotImplemented
    to_hf = NotImplemented

    def initialize_grids(self, cell, dm, kpts, ground_state=True):
        '''Initialize self.grids the first time call get_veff'''
        if self.grids.coords is None:
            t0 = (logger.process_clock(), logger.perf_counter())
            self.grids.build()
            if (isinstance(self.grids, gen_grid.BeckeGrids) and
                self.small_rho_cutoff > 1e-20 and ground_state):
                self.grids = prune_small_rho_grids_(
                    self, self.cell, dm, self.grids, kpts)
            t0 = logger.timer(self, 'setting up grids', *t0)
        is_nlc = self.do_nlc()
        if is_nlc and self.nlcgrids.coords is None:
            t0 = (logger.process_clock(), logger.perf_counter())
            self.nlcgrids.build()
            if (isinstance(self.grids, gen_grid.BeckeGrids) and
                self.small_rho_cutoff > 1e-20 and ground_state):
                self.nlcgrids = prune_small_rho_grids_(
                    self, self.cell, dm, self.nlcgrids, kpts)
            t0 = logger.timer(self, 'setting up nlc grids', *t0)
        return self

    to_gpu = utils.to_gpu
    device = utils.device
    to_cpu = NotImplemented

# Update the KohnShamDFT label in pbc.scf.hf module
pbchf.KohnShamDFT = KohnShamDFT

class RKS(KohnShamDFT, pbchf.RHF):
    '''RKS class adapted for PBCs.

    This is a literal duplication of the molecular RKS class with some `mol`
    variables replaced by `cell`.
    '''

    def __init__(self, cell, kpt=None, xc='LDA,VWN', exxdiv='ewald'):
        pbchf.RHF.__init__(self, cell, kpt, exxdiv=exxdiv)
        KohnShamDFT.__init__(self, xc)

    def dump_flags(self, verbose=None):
        pbchf.RHF.dump_flags(self, verbose)
        KohnShamDFT.dump_flags(self, verbose)
        return self

    get_veff = get_veff
    energy_elec = mol_ks.energy_elec
    get_rho = pbchf.RHF.get_rho
    density_fit = pbchf.RHF.density_fit
    to_hf = NotImplemented

    def multigrid_numint(self, mesh=None):
        '''Apply the MultiGrid algorithm for XC numerical integartion'''
        mf = self.copy()
        mf._numint = multigrid_v3.MultiGridNumInt(self.cell)
        if mesh is not None:
            mf._numint.mesh = mesh
        return mf

    def Gradients(self):
        from gpu4pyscf.pbc.grad.rks import Gradients
        return Gradients(self)

    def to_cpu(self):
        mf = rks_cpu.RKS(self.cell)
        utils.to_cpu(self, out=mf)
        return mf

    def gen_response(self, mo_coeff=None, mo_occ=None,
                     singlet=None, hermi=0, max_memory=None, with_nlc=False):
        from gpu4pyscf.pbc.dft.krks import _get_jk
        if mo_coeff is None: mo_coeff = self.mo_coeff
        if mo_occ is None: mo_occ = self.mo_occ
        cell = self.cell
        kpts = self.kpt.reshape(1, 3)

        if with_nlc and self.do_nlc():
            raise NotImplementedError

        ni = self._numint
        hybrid = ni.libxc.is_hybrid_xc(self.xc)

        if singlet is None:  # for newton solver
            spin = 0
        else:
            spin = 1
        dm0 = self.make_rdm1(mo_coeff, mo_occ)
        rho0, vxc, fxc = ni.cache_xc_kernel1(
            cell, self.grids, self.xc, dm0[None], spin, kpts, is_rhf=True)
        if singlet is not None:
            fxc *= .5
        nao = dm0.shape[-1]
        dm0 = None

        with_j = (singlet is None or singlet) and hermi != 2
        j_in_xc = isinstance(ni, multigrid.MultiGridNumIntBase)

        def vind(dm1):
            dm1_shape = dm1.shape
            dm1 = dm1.reshape(1,1,nao,nao)
            if with_j:
                if singlet is None:
                    v1 = ni.nr_rks_fxc(cell, self.grids, self.xc, dm0, dm1, hermi,
                                       fxc, kpts, with_j=j_in_xc)
                else:
                    v1 = ni.nr_rks_fxc(cell, self.grids, self.xc, dm0, dm1, hermi,
                                       singlet, fxc, kpts, with_j=j_in_xc)
            else:
                v1 = cp.zeros_like(dm1)

            vj, vk = _get_jk(self, cell, dm1, hermi, kpts, with_j=not j_in_xc)[:2]
            if with_j and not j_in_xc:
                v1 += vj
            if hybrid:
                v1 -= .5 * vk
            return v1.reshape(dm1_shape)
        return vind
