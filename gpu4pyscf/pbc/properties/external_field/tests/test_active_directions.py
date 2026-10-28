"""Active-only functional evaluation and complete final branch observables."""
import numpy as np
import cupy as cp
import pytest
from gpu4pyscf.pbc.properties.external_field.tests.test_operator import model


def test_active_only_skips_transverse_links_and_preserves_energy():
    state, coeff, overlap, nocc = model(mesh=(3,2,2))
    # An oblique Cartesian field coupling exactly one lattice string.
    state.field = np.linalg.solve(state.lattice, [.001,0.,0.])
    state.active = np.array([0])
    state.gamma = -1j*state.topology.kmesh*(state.lattice@state.field)/(4*np.pi)
    full = state.evaluate(coeff[:,:,:nocc], overlap)
    state.accept(full)
    original = state.ao_links.copy()
    state.ao_links[1:] = 0  # Any accidental inverse/phase evaluation must fail.
    partial = state.evaluate(coeff[:,:,:nocc], overlap, reference=full.phases,
                              full_polarization=False)
    assert not partial.polarization_complete
    assert partial.polarization is None and partial.electronic is None
    assert partial.links[0] is not None and partial.links[1:] == (None,None)
    assert partial.dual_forward[1:] == (None,None)
    np.testing.assert_allclose(partial.enthalpy, full.enthalpy, atol=1e-14)
    cp.testing.assert_allclose(partial.gradient, full.gradient, atol=1e-13)
    cp.testing.assert_allclose(partial.hamiltonian, full.hamiltonian, atol=1e-13)
    for d in (1,2):
        np.testing.assert_array_equal(partial.phases[d], full.phases[d])
    with pytest.raises(np.linalg.LinAlgError):
        state.evaluate(coeff[:,:,:nocc], overlap)
    state.accept(partial)
    state.ao_links[:] = original
    restored = state.evaluate(coeff[:,:,:nocc], overlap, reference=state.branch)
    assert restored.polarization_complete
    np.testing.assert_allclose(restored.polarization, full.polarization, atol=1e-13)


def test_partial_branch_not_saved_as_complete(tmp_path):
    state, coeff, overlap, nocc = model()
    state.active = np.array([0])
    result=state.evaluate(coeff[:,:,:nocc], overlap, full_polarization=False)
    state.accept(result)
    with pytest.raises(RuntimeError, match='Complete the polarization'):
        state.save_branch(tmp_path/'branch.json',nocc)
    completed=state.evaluate(coeff[:,:,:nocc],overlap,reference=state.branch)
    state.accept(completed)
    state.save_branch(tmp_path/'branch.json',nocc)
    assert all(p is not None for p in completed.phases)
