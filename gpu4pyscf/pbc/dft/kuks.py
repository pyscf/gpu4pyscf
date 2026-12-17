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
Unrestricted Kohn-Sham for periodic systems with k-point sampling
'''

__all__ = [
    'KUKS',
]

import numpy as np
import cupy as cp
from pyscf import lib
from pyscf.pbc.dft import kuks as kuks_cpu
from gpu4pyscf.lib import logger, utils
from gpu4pyscf.lib.cupy_helper import tag_array, get_avail_mem
from gpu4pyscf.pbc.scf import khf, kuhf
from gpu4pyscf.pbc.dft import rks, krks
from gpu4pyscf.pbc.dft import multigrid
from gpu4pyscf.pbc.lib.kpts_helper import _normalize_kpts


def get_veff(ks, cell=None, dm=None, dm_last=None, vhf_last=None, hermi=1,
             kpts=None, kpts_band=None):
    if cell is None: cell = ks.cell
    if dm is None: dm = ks.make_rdm1()
    assert dm.ndim == 4
    if kpts is None: kpts = ks.kpts
    kpts, _ = _normalize_kpts(cell, kpts)
    log = logger.new_logger(ks)
    t0 = log.init_timer()
    mem_avail = get_avail_mem()
    log.debug1('available GPU memory for kuks.get_veff: %.3f GB', mem_avail/1e9)

    assert hermi != 2
    ground_state = kpts_band is None
    ni = ks._numint
    hybrid = ni.libxc.is_hybrid_xc(ks.xc)
    nkpts = len(kpts)
    weight = 1. / nkpts
    ehfk = enlc = 0

    if isinstance(ni, multigrid.MultiGridNumIntBase):
        if ks.do_nlc():
            raise NotImplementedError(f'MultiGrid for NLC functional {ks.xc} + {ks.nlc}')
        n, exc, vxc = ni.nr_uks(
            cell, ks.grids, ks.xc, dm, 0, hermi, kpts, kpts_band, with_j=True)
        log.debug('nelec by numeric integration = %s', n)
        j_in_xc = True
        ecoul = vxc.ecoul
    else:
        j_in_xc = False
        ks.initialize_grids(cell, dm, kpts)
        n, exc, vxc = ni.nr_uks(cell, ks.grids, ks.xc, dm, 0, hermi, kpts, kpts_band)
        log.debug('nelec by numeric integration = %s', n)
        if ks.do_nlc():
            raise NotImplementedError("VV10 not implemented for periodic system")
        log.timer('vxc', *t0)

    vj, vk, vj_sr, vk_sr = krks._get_jk(
        ks, cell, dm, hermi, kpts, kpts_band, not j_in_xc, dm_last, vhf_last)
    if not j_in_xc:
        vxc = vxc + vj[0] + vj[1]
        ecoul = None
        if ground_state:
            ecoul = cp.einsum('nKij,mKji->', dm, vj).get() * .5 * weight
    if hybrid:
        vxc = vxc - vk
        if ground_state:
            ehfk = -float(cp.einsum('nKij,nKji->', dm, vk).real.get()) * .5 * weight
            exc += ehfk
    vxc = tag_array(vxc, ecoul=ecoul, exc=exc, ehfk=ehfk, enlc=enlc)
    if vj_sr is not None:
        vxc.vj = vj_sr
    if vk_sr is not None:
        vxc.vk = vk_sr
    logger.timer(ks, 'veff', *t0)
    return vxc

def energy_elec(mf, dm_kpts=None, h1e_kpts=None, vhf=None):
    if h1e_kpts is None: h1e_kpts = mf.get_hcore(mf.cell, mf.kpts)
    if dm_kpts is None: dm_kpts = mf.make_rdm1()
    if vhf is None or getattr(vhf, 'ecoul', None) is None:
        vhf = mf.get_veff(mf.cell, dm_kpts)

    weight = 1./len(h1e_kpts)
    e1 = weight * cp.einsum('kij,nkji->', h1e_kpts, dm_kpts).get()
    ecoul = vhf.ecoul
    exc = vhf.exc.real
    ehfk = vhf.ehfk
    enlc = vhf.enlc
    e2 = ecoul + exc
    tot_e = e1 + e2
    mf.scf_summary['e1'] = e1.real
    mf.scf_summary['e2'] = e2.real
    mf.scf_summary['coul'] = ecoul.real
    mf.scf_summary['exc'] = exc
    mf.scf_summary['ehfk'] = ehfk # Attention: ehfk is also included in exc
    mf.scf_summary['enlc'] = enlc # Attention: enlc is also included in exc
    logger.debug(mf, 'E1 = %s  E2 = %s  Ecoul = %s  Exc = %s', e1, e2, ecoul, exc)
    if abs(ecoul.imag) > mf.cell.precision*10:
        logger.warn(mf, "Coulomb energy has imaginary part %s. "
                    "Coulomb integrals (e-e, e-N) may not converge !",
                    ecoul.imag)
    return tot_e.real, e2.real


class KUKS(rks.KohnShamDFT, kuhf.KUHF):
    '''UKS class adapted for PBCs with k-point sampling.
    '''

    def __init__(self, cell, kpts=None, xc='LDA,VWN', exxdiv='ewald'):
        kuhf.KUHF.__init__(self, cell, kpts, exxdiv=exxdiv)
        rks.KohnShamDFT.__init__(self, xc)

    def dump_flags(self, verbose=None):
        kuhf.KUHF.dump_flags(self, verbose)
        rks.KohnShamDFT.dump_flags(self, verbose)
        return self

    get_veff = get_veff
    energy_elec = energy_elec
    get_rho = kuhf.KUHF.get_rho
    density_fit = krks.KRKS.density_fit

    def Gradients(self):
        from gpu4pyscf.pbc.grad.kuks import Gradients
        return Gradients(self)

    to_hf = NotImplemented
    multigrid_numint = krks.KRKS.multigrid_numint

    def to_cpu(self):
        mf = kuks_cpu.KUKS(self.cell)
        utils.to_cpu(self, out=mf)
        return mf

    def gen_response(self, mo_coeff=None, mo_occ=None,
                     with_j=True, hermi=0, max_memory=None, with_nlc=False):
        if mo_coeff is None: mo_coeff = self.mo_coeff
        if mo_occ is None: mo_occ = self.mo_occ
        cell = self.cell
        kpts = self.kpts

        if with_nlc and self.do_nlc():
            raise NotImplementedError

        ni = self._numint
        hybrid = ni.libxc.is_hybrid_xc(self.xc)

        spin = 1
        dm0 = self.make_rdm1(mo_coeff, mo_occ)
        rho0, vxc, fxc = ni.cache_xc_kernel1(
            cell, self.grids, self.xc, dm0, spin, kpts)
        nao = dm0.shape[-1]
        dm0 = None
        nkpts = len(kpts)

        with_j = with_j and hermi != 2
        j_in_xc = isinstance(ni, multigrid.MultiGridNumIntBase)

        def vind(dm1, kshift=0):
            assert kshift == 0
            if with_j:
                v1 = ni.nr_uks_fxc(cell, self.grids, self.xc, dm0, dm1, hermi,
                                   fxc, kpts, with_j=j_in_xc)
            else:
                v1 = cp.zeros_like(dm1)

            vj, vk = krks._get_jk(self, cell, dm1.reshape(-1,nkpts,nao,nao),
                                  hermi, kpts, with_j=not j_in_xc)[:2]
            if with_j and not j_in_xc:
                v1 += vj.reshape(dm1.shape).sum(axis=0)
            if hybrid:
                v1 -= vk.reshape(dm1.shape)
            return v1
        return vind
