# Copyright 2026 The PySCF Developers. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.

"""CPU tests of the actual host/device formula; no GPU4PySCF import or GPU needed.

These test implementation fidelity and sss limits, not lattice-sum accuracy.
On GPU-less hosts use pytest --noconftest to bypass the repository's GPU setup.
"""
import ctypes
import math
from pathlib import Path
import random
import shutil
import subprocess

import pytest


@pytest.fixture(scope='module')
def estimate(tmp_path_factory):
    compiler = shutil.which('c++')
    if compiler is None:
        pytest.skip('a C++ compiler is required for the host/device header test')
    directory = tmp_path_factory.mktemp('sr_estimator')
    include = Path(__file__).resolve().parents[3] / 'lib/pbc'
    source = directory / 'estimate.cpp'
    source.write_text('''
#include "sr_int3c2e_estimator.cuh"
extern "C" double amplitude(double a, double b, double c,
    double ci, double cj, double ck, int li, int lj, int lk,
    double omega, double dref)
{
    auto e = SRInt3c2eEstimator::make(a,b,c,ci,cj,ck,li,lj,lk,omega);
    return e.log_k+e.cached_log_angular(li,lj,lk,omega,dref);
}
extern "C" double cutoff_upper(double logamp, double logeps, double theta, double gamma)
{
    return SRConditionalTail::cutoff_upper2(logamp,logeps,theta,gamma);
}
extern "C" int cache_size() { return sizeof(SRCachedEstimator); }
extern "C" double tail_radius(double logamp, double logeps, double theta, double gamma)
{
    return SRConditionalTail::radius2(logamp,logeps,theta,gamma);
}
extern "C" double aux_coefficient(double p, double omega, double c0,
    const double *exps, const double *coeffs, int n, double scale)
{
    return SRInt3c2eEstimator::aux_s_coefficient(p,omega,c0,exps,coeffs,n,scale);
}
''')
    library = directory / 'estimate.so'
    subprocess.run([compiler, '-std=c++17', '-O2', '-shared', '-fPIC',
                    '-I', str(include), str(source), '-o', str(library)], check=True)
    dll = ctypes.CDLL(str(library))
    function = dll.amplitude
    function.argtypes = [ctypes.c_double]*6 + [ctypes.c_int]*3 + [ctypes.c_double]*2
    function.restype = ctypes.c_double
    function.aux = dll.aux_coefficient
    function.aux.argtypes = [ctypes.c_double]*3 + [ctypes.POINTER(ctypes.c_double)]*2 + [ctypes.c_int, ctypes.c_double]
    function.aux.restype = ctypes.c_double
    function.radius = dll.tail_radius
    function.radius.argtypes = [ctypes.c_double]*4
    function.radius.restype = ctypes.c_double
    function.cutoff = dll.cutoff_upper
    function.cutoff.argtypes = [ctypes.c_double]*4
    function.cutoff.restype = ctypes.c_double
    assert dll.cache_size() == 7*ctypes.sizeof(ctypes.c_double)
    return function


def test_fixed_cached_amplitude(estimate):
    rng = random.Random(61907)
    for li in range(5):
        for lj in range(5):
            for lk in range(7):
                a, b, c = [rng.uniform(.1, 1.) for _ in range(3)]
                coeff = [rng.uniform(.2, 2.) for _ in range(3)]
                dref = rng.uniform(0, 3)
                for omega in (.1, .2, .3):
                    p = a+b
                    rho = 1/(1/p+1/c)
                    theta = 1/(1/p+1/c+1/omega**2)
                    delta = math.sqrt(rho)-math.sqrt(theta)
                    norm = math.prod(math.sqrt((2*l+1)/(4*math.pi)) if l<2 else 1.
                                     for l in (li,lj,lk))
                    k = math.prod(coeff)*norm*(math.pi**2/(p*c))**1.5*2*delta/math.sqrt(math.pi)
                    r = 6/math.sqrt(theta)
                    di = dref/2+omega**2/(omega**2+p)*r
                    dk = omega**2/(omega**2+c)*r
                    angular = max(1.,di*di+(li+lj)/(2*p))**((li+lj)/2)
                    angular *= max(1.,dk*dk+lk/(2*c))**(lk/2)
                    actual = estimate(a,b,c,*coeff,li,lj,lk,omega,dref)
                    assert actual == pytest.approx(math.log(3*k*angular), abs=2e-13, rel=0)
                    assert estimate(a,b,c,*coeff,li,lj,lk,-omega,dref) == actual
    assert estimate(.3,.8,.5,0.,1.,1.,0,0,0,.3,0.) == -math.inf


def test_tail_seed_radius(estimate):
    from scipy.optimize import brentq
    rng = random.Random(721)
    for _ in range(80):
        theta, gamma = [10**rng.uniform(-3,0) for _ in range(2)]
        logamp, logeps = rng.uniform(-40,5), rng.uniform(-40,-15)
        b = max(0.,logamp-logeps)
        root = 0. if not b else brentq(lambda x: theta*x+math.log1p(gamma*x)-b,0,b/theta)
        assert estimate.radius(logamp,logeps,theta,gamma) == pytest.approx(root, abs=2e-10, rel=2e-12)


def test_auxiliary_s_contraction_coefficient(estimate):
    # Independently integrate the exact radial interval: this tests the envelope,
    # not only its coefficient algebra. No higher-l or lattice bound is implied.
    import numpy as np
    from scipy.special import roots_legendre
    rng = random.Random(72501)
    x, weights = roots_legendre(96)
    for _ in range(60):
        p = rng.uniform(.08, 1.)
        omega = rng.choice((.1, .2, .3))
        exps = np.array([10**rng.uniform(-1, 2) for _ in range(5)])
        coeffs = np.array([rng.uniform(-2, 3) for _ in range(5)])
        c0 = float(exps.min())
        ptr = lambda a: a.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
        effective = estimate.aux(p, -omega, c0, ptr(exps), ptr(coeffs), len(exps), 1.)
        rho = 1/(1/p+1/exps)
        theta = 1/(1/p+1/exps+1/omega**2)
        delta = np.sqrt(rho)-np.sqrt(theta)
        rho0 = 1/(1/p+1/c0)
        theta0 = 1/(1/p+1/c0+1/omega**2)
        delta0 = math.sqrt(rho0)-math.sqrt(theta0)
        expected = np.sum(abs(coeffs)*(c0/exps)**1.5*delta/delta0)
        assert effective == pytest.approx(expected, rel=2e-14)
        scaled = coeffs/math.sqrt(4*math.pi)
        assert estimate.aux(p, omega, c0, ptr(exps), ptr(scaled), len(exps), math.sqrt(4*math.pi)) == pytest.approx(effective, rel=2e-14)
        for z in (0., 1., 10., 30.):
            r2 = z/theta0
            u = np.sqrt(theta)[:, None]+delta[:, None]*(x+1)/2
            hs = delta*np.sum(weights*np.exp(-u*u*r2), axis=1)/math.sqrt(math.pi)
            u0 = math.sqrt(theta0)+delta0*(x+1)/2
            h0 = delta0*np.sum(weights*np.exp(-u0*u0*r2))/math.sqrt(math.pi)
            lhs = abs(np.sum(coeffs*exps**(-1.5)*hs))
            rhs = effective*c0**(-1.5)*h0
            assert lhs <= rhs*(1+3e-14)


def test_upper_radial_cutoff(estimate):
    import numpy as np
    from scipy.optimize import brentq
    rng=random.Random(6119)
    for _ in range(1000):
        theta=10**rng.uniform(-4,1)
        gamma=10**rng.uniform(-5,1)
        eps=rng.uniform(-50,-10)
        amp=eps+rng.uniform(-5,80)
        r2=estimate.cutoff(amp,eps,theta,gamma)
        b=amp-eps
        if b<0:
            assert r2<0
            continue
        exact=brentq(lambda x: theta*x+math.log1p(gamma*x)-b,0,b/theta,xtol=1e-12)
        assert r2>=exact-2e-12*max(1,exact)
        assert r2-exact<2e-6*max(1,exact)
        for rr in np.asarray([exact*(1-1e-6),exact,exact*(1+1e-6)],dtype=np.float32):
            logvalue=amp-theta*float(rr)-math.log1p(gamma*float(rr))
            if logvalue>=eps:assert float(rr)<=r2
    assert estimate.cutoff(-math.inf,-30,.05,.03)<0
    assert estimate.cutoff(math.nan,-30,.05,.03)==math.inf
    assert estimate.cutoff(0.,-math.inf,.05,.03)==math.inf
    assert estimate.cutoff(-30.,-30.,.05,.03)>=0
