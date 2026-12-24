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

'''Optional history tracking for the ordinary external-field SCF driver.'''
import cupy as cp


def scf_history(env):
    '''Assign to mf.callback to append physical SCF diagnostics to mf.history.

    The driver supplies its usual locals dictionary. To combine logging with
    another callback, call this helper explicitly from that callback.
    '''
    mf = env['mf']
    # The temporary ordinary zero-field bootstrap uses the same callback, and
    # the CG/Newton solvers (which pass their history ``row``) record it themselves.
    if getattr(mf, '_field_state', None) is None or 'row' in env:
        return
    # The driver's vhf and the KS hcore give the KS Fock matrix; the field
    # gradient is added by the mixin.
    gradient = mf._gradient(mf.mo_coeff, mf._basis.hcore + env['vhf'], mf._result)
    result = mf._result
    mf.history.append(dict(
        cycle=env['cycle']+1, enthalpy=float(env['e_tot']), e_ks=mf.e_ks,
        delta_e=float(env['e_tot']-env['last_hf_e']),
        gradient_norm=float(cp.linalg.norm(gradient)),
        density_norm=float(env['norm_ddm']),
        polarization=None if result.polarization is None else result.polarization.tolist(),
        polarization_complete=result.polarization_complete,
        solver='scf'))
