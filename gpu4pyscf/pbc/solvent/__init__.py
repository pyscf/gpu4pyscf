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

'''
Charge-neutral, salt-free SSCS and periodic Poisson helpers.
'''

from gpu4pyscf.pbc.solvent import lpb_helper
from gpu4pyscf.pbc.solvent import sscs



def PCM(method_or_cell, solvent_obj=None, *, method='SSCS'):
    """Create a periodic solvent model or attach it to GPU RKS/KRKS.

    Examples: PCM(cell), PCM(mf), mf.PCM(method='SSCS').
    Only neutral, salt-free GTH SSCS is currently implemented. This is not
    the molecular surface-charge PCM implementation. density_fit() may be
    applied before or after PCM(). Gradients and response are not supported.
    """
    from pyscf.pbc.gto import Cell
    from gpu4pyscf.pbc.solvent import _attach_solvent
    if not isinstance(method, str) or method.upper() != 'SSCS':
        raise NotImplementedError(f'Unknown periodic solvent method: {method}')
    if isinstance(method_or_cell, Cell):
        if solvent_obj is not None:
            raise ValueError('Pass a solvent object only when attaching to SCF.')
        sscs._check_cell(method_or_cell)
        return sscs.SSCS(method_or_cell)
    _attach_solvent._check_scf(method_or_cell)
    if solvent_obj is None:
        solvent_obj = PCM(method_or_cell.cell, method=method)
    if not isinstance(solvent_obj, sscs.SSCS):
        raise TypeError('Expected a periodic SSCS solvent object.')
    sscs._check_cell(method_or_cell.cell)
    return _attach_solvent._for_scf(method_or_cell, solvent_obj)
