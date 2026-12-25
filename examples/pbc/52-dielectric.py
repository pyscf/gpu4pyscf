#!/usr/bin/env python
# Copyright 2026 The PySCF Developers. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
# http://www.apache.org/licenses/LICENSE-2.0

"""Clamped-ion electronic dielectric tensor of silicon (atomic units).

This small demonstration is not converged in basis or k-point sampling.
Increase the basis, integration mesh and k mesh for quantitative results.
"""

import numpy as np
from pyscf.pbc import gto
from gpu4pyscf.pbc import dft
from gpu4pyscf.pbc.lib.kpts import KPointSampling
from gpu4pyscf.pbc.properties.dielectric import eval_dielectric
from gpu4pyscf.lib import logger

a = 10.26  # Bohr
# Conventional cubic axes also preserve cubic symmetry of the finite-k stencil.
fcc = np.array([[0, 0, 0], [0, .5, .5], [.5, 0, .5], [.5, .5, 0]])
positions = np.vstack([fcc, fcc+.25])*a
cell = gto.M(
    atom=[('Si', r) for r in positions], a=np.eye(3)*a,
    unit='Bohr', basis='gth-szv', pseudo='gth-pade',
    precision=1e-9, mesh=[29]*3, verbose=4)
mf = dft.KRKS(cell, KPointSampling.from_mesh(cell, [2]*3), xc='lda,vwn').multigrid_numint()
mf.conv_tol = 1e-13
mf.conv_tol_grad = 1e-10
mf.kernel()
result = eval_dielectric(mf, tol=1e-8, return_details=True)
logger.note(mf, 'epsilon_inf (Cartesian, dimensionless):\n%s', result.epsilon_inf)
logger.note(mf, 'CPKS relative residuals: %s', result.residual_norm)
logger.note(mf, 'Raw tensor asymmetry: %.3g',
            np.max(np.abs(result.epsilon_inf-result.epsilon_inf.T)))
