# Copyright 2026 The PySCF Developers. All Rights Reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
# http://www.apache.org/licenses/LICENSE-2.0

import unittest
import numpy as np
import cupy as cp
from scipy.linalg import expm
from pyscf.pbc import gto
from gpu4pyscf.pbc import dft
from gpu4pyscf.pbc.scf import cphf
from gpu4pyscf.pbc.lib.kpts import KPointSampling
from gpu4pyscf.pbc.scf.tests.test_pbc_cphf import make_mf
from gpu4pyscf.pbc.properties import dielectric
from gpu4pyscf.pbc.properties.berry.overlap import (
    KPointMesh, build_ao_links, periodic_ao_overlap, build_mmn)


class BerryDerivative(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mf = make_mf('v3', 'lda,vwn')

    def test_forward_backward_links(self):
        mf = self.mf
        topology = KPointMesh.from_ksampling(mf.cell, mf.kpts)
        links = build_ao_links(mf.cell, mf.kpts, topology=topology)
        co, cv = cphf._orbitals(mf.mo_coeff, mf.mo_occ)
        mmn = build_mmn(mf.cell, co, mf.kpts)
        for d in range(3):
            forward = topology.neighbors(d)[0]
            backward = np.argsort(forward)
            for k in range(len(topology)):
                step = topology.reciprocal_step(d)
                direct = periodic_ao_overlap(mf.cell, topology.kpts[k],
                                             topology.kpts[k]-step)
                reverse = links[d,backward[k]].conj().T
                np.testing.assert_allclose(direct.get(), reverse.get(), atol=2e-8)
            expected = co.swapaxes(-1,-2).conj() @ links[d] @ co[forward]
            np.testing.assert_allclose(mmn[d].get(), expected.get(), atol=1e-12)

    def test_enthalpy_orbital_derivative_and_gauge(self):
        mf = self.mf
        topology = KPointMesh.from_ksampling(mf.cell, mf.kpts)
        co, cv = cphf._orbitals(mf.mo_coeff, mf.mo_occ)
        links = build_ao_links(mf.cell, mf.kpts, topology=topology)
        r = dielectric._covariant_position(mf.cell, topology, co, cv, links, 1e-10)
        rng = np.random.default_rng(77)
        nk, nao, no = co.shape
        nv = cv.shape[-1]
        u = rng.normal(size=(nk,nv,no)) + 1j*rng.normal(size=(nk,nv,no))
        field = np.array([.3, -.2, .4])
        coeff = cp.concatenate([co, cv], axis=-1).get()

        def enthalpy(step):
            displaced = []
            for k in range(nk):
                rotation = np.zeros((nao,nao), dtype=np.complex128)
                rotation[no:,:no] = step*u[k]
                rotation[:no,no:] = -step*u[k].conj().T
                displaced.append((coeff[k] @ expm(rotation))[:,:no])
            displaced = cp.asarray(displaced)
            omega_p = np.zeros(3)
            for d in range(3):
                plus = topology.neighbors(d)[0]
                m = displaced.swapaxes(-1,-2).conj() @ links[d] @ displaced[plus]
                phase = float(cp.angle(cp.linalg.det(m)).sum())/nk
                omega_p += mf.cell.lattice_vectors()[d]*topology.kmesh[d]/np.pi*phase
            return -field @ omega_p

        step = 1e-5
        fd = (enthalpy(step)-enthalpy(-step))/(2*step)
        analytic = float(4/nk*cp.einsum(
            'b,bkai,kai->', cp.asarray(field), r.conj(), cp.asarray(u)).real)
        self.assertAlmostEqual(fd, analytic, delta=2e-7)
        gauge = np.stack([np.linalg.qr(rng.normal(size=(no,no)) +
                                      1j*rng.normal(size=(no,no)))[0]
                          for k in range(nk)])
        gauge = cp.asarray(gauge)
        rotated = dielectric._covariant_position(
            mf.cell, topology, co @ gauge, cv, links, 1e-10)
        np.testing.assert_allclose(rotated.get(), (r @ gauge).get(), atol=2e-10)

    def test_invalid_inputs(self):
        mf = self.mf.copy()
        mf.converged = False
        with self.assertRaisesRegex(ValueError, 'Converge'):
            dielectric.eval_dielectric(mf)
        with self.assertRaisesRegex(ValueError, 'kmesh'):
            dielectric.eval_covariant_position(self.mf, kmesh=[1.5, 1, 1])
        with self.assertRaises(ValueError):
            dielectric.eval_covariant_position(self.mf, singular_tol=0)
        with self.assertRaises(np.linalg.LinAlgError):
            dielectric.eval_covariant_position(self.mf, singular_tol=2)


class Dielectric(unittest.TestCase):
    def test_cubic_silicon(self):
        # A cubic conventional cell makes the three-link PEAD stencil cubic.
        # On primitive fcc axes the finite-mesh stencil is not cubic invariant.
        a = 10.26
        fcc = np.array([[0,0,0], [0,.5,.5], [.5,0,.5], [.5,.5,0]])
        positions = np.vstack([fcc, fcc+.25])*a
        cell = gto.M(atom=[('Si', r) for r in positions], a=np.eye(3)*a,
                     basis='gth-szv', pseudo='gth-pade', unit='Bohr',
                     mesh=[29]*3, precision=1e-9, verbose=0)
        mf = dft.KRKS(cell, KPointSampling.from_mesh(cell, [2]*3), xc='lda,vwn').multigrid_numint()
        mf.conv_tol = 1e-13
        mf.conv_tol_grad = 1e-10
        mf.kernel()
        self.assertTrue(mf.converged)
        result = dielectric.eval_dielectric(mf, tol=1e-8, return_details=True)
        eps = result.epsilon_inf
        np.testing.assert_allclose(eps, eps.T, atol=2e-7)
        np.testing.assert_allclose(eps, np.eye(3)*np.trace(eps)/3, atol=2e-5)
        self.assertTrue(np.all(np.linalg.eigvalsh(eps) > 1))
        self.assertLess(result.residual_norm.max(), 1e-8)

    def test_anisotropic_symmetry_and_phase_invariance(self):
        mf = make_mf('v3', 'lda,vwn')
        coeff_before = mf.mo_coeff.copy()
        result = dielectric.eval_dielectric(mf, tol=1e-8, return_details=True)
        np.testing.assert_array_equal(mf.mo_coeff.get(), coeff_before.get())
        eps = result.epsilon_inf
        np.testing.assert_allclose(eps, eps.T, atol=2e-7)
        self.assertGreater(np.linalg.eigvalsh(eps).min(), 1)
        self.assertGreater(np.ptp(np.linalg.eigvalsh(eps)), 1e-4)
        rotated = mf.copy()
        phases = np.exp(1j*np.random.default_rng(9).uniform(
            -np.pi,np.pi,size=mf.mo_occ.shape))
        rotated.mo_coeff = mf.mo_coeff*cp.asarray(phases[:,None])
        actual = dielectric.eval_dielectric(rotated, tol=1e-8)
        np.testing.assert_allclose(actual, eps, atol=2e-7)
        np.testing.assert_allclose(result.chi_e, -4*np.pi/mf.cell.vol *
                                   result.energy_second, atol=1e-13)

    def test_multigrid_gdf_rsjk_consistency(self):
        # Same discretization of XC on Becke grids for both exact-J backends;
        # MultiGrid uses a uniform grid, so use converged grids and a finite
        # integration tolerance rather than requiring bitwise equality.
        # Include diffuse and f functions to converge intercenter pair fitting.
        auxbasis = {'He': [[l, (e, 1.)] for l in range(4)
                           for e in .1*2**np.arange(7)]}
        results = []
        for backend in ('v3', 'gdf', 'rsjk'):
            mf = make_mf(backend, 'lda,vwn', auxbasis=auxbasis)
            results.append(dielectric.eval_dielectric(mf, tol=1e-8))
        np.testing.assert_allclose(results[1], results[2], atol=2e-6)
        np.testing.assert_allclose(results[0], results[1], atol=2e-3, rtol=2e-3)


if __name__ == '__main__':
    unittest.main()
