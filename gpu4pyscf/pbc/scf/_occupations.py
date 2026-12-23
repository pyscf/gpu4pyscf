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

"""
Fixed-electron-number occupations shared by fractional gate SCF and FCP.
"""

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, xlogy


def fermi_occupations(energies, nelec, sigma):
    """
    Return chemical potential, restricted occupations and entropy per cell.

    energies is a CPU array of shape (nkpts, nmo), with equal k-point weights.
    nelec is the real electron count per primitive cell, not summed over k-points.
    """
    energies = np.asarray(energies, dtype=float)
    if energies.ndim != 2 or not energies.size or not np.isfinite(energies).all():
        raise ValueError('Orbital energies must be a finite nonempty (nkpts, nmo) array')
    if sigma is None or not np.isfinite(sigma) or sigma <= 0:
        raise ValueError('Fermi smearing requires sigma > 0')
    nkpts, nmo = energies.shape
    if not np.isfinite(nelec) or not 0 <= nelec <= 2*nmo:
        raise ValueError('Electron number exceeds the available orbital capacity')
    if nelec == 0 or nelec == 2*nmo:
        eta = -np.inf if nelec == 0 else np.inf
        return eta, np.full_like(energies, nelec/nmo), 0.

    def residual(eta):
        return 2*expit((eta-energies)/sigma).sum()/nkpts - nelec

    eta = brentq(residual, energies.min()-50*sigma,
                 energies.max()+50*sigma, xtol=1e-14)
    occ = expit((eta-energies)/sigma)
    entropy = -2*np.sum(xlogy(occ, occ) + xlogy(1-occ, 1-occ))/nkpts
    return eta, 2*occ, float(entropy)
