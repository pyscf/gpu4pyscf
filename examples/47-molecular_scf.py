"""Compare three molecular SCF solvers on stretched H2."""

import cupy as cp
from pyscf import gto
from gpu4pyscf import scf

mol = gto.M(atom='H 0 0 0; H 0 0 3.0', unit='Angstrom', basis='sto-3g')
rhf = scf.RHF(mol)
rhf.kernel()
# Start each UHF calculation with identical alpha and beta densities.
dm = rhf.make_rdm1() * .5
dm0 = cp.stack((dm, dm))

# ODIIS damps unstable steps but does not introduce a spin perturbation.
mf = scf.UHF(mol)
mf.DIIS = scf.ODIIS
print('ODIIS (Ha):', mf.kernel(dm0=dm0), 'converged:', mf.converged)

# Rotate frontier orbitals by 0.015 rad to break the initial symmetry.
fast = scf.ssscf_fast(scf.UHF(mol), break_symmetry=True, symmetry_seed=.015)
print('SSSCF_FAST (Ha):', fast.kernel(dm0=dm0), 'converged:', fast.mf.converged)
print('Switched to GDM:', fast.switched_to_gdm)

# SSSCF probes the stationary point for negative curvature. This bounded
# search is not a full stability analysis.
solver = scf.ssscf(scf.UHF(mol))
solver.max_probe_evals = 8
print('SSSCF (Ha):', solver.kernel(dm0=dm0), 'converged:', solver.mf.converged)
print('Stationary probes:', solver.n_probes)
