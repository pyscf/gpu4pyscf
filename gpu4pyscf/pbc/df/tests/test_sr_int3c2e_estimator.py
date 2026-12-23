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
extern "C" double estimate(double a, double b, double c,
    double ci, double cj, double ck, int li, int lj, int lk,
    double omega, double scale, double d2, double r2)
{
    auto estimator = SRInt3c2eEstimator::make(a, b, c, ci, cj, ck,
                                             li, lj, lk, omega, scale);
    return estimator.log_value(d2, r2, li, lj, lk);
}
extern "C" double cached(double a, double b, double c,
    double ci, double cj, double ck, int li, int lj, int lk,
    double omega, double scale, double dref, double log_eps, int mode)
{
    auto e = SRInt3c2eEstimator::make(a,b,c,ci,cj,ck,li,lj,lk,omega,scale);
    double old = SRInt3c2eEstimator::legacy_log_prefactor(a,b,c,ci,cj,ck,omega);
    return e.cache_angular(li,lj,lk,omega,dref,log_eps,old,mode);
}
extern "C" double tail_mass(double logamp, double logeps,
    double theta, double gamma, double volume)
{
    return SRConditionalTail::mass(logamp,logeps,theta,gamma,volume);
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
    function = dll.estimate
    function.argtypes = [ctypes.c_double]*6 + [ctypes.c_int]*3 + [ctypes.c_double]*4
    function.restype = ctypes.c_double
    function.cached = dll.cached
    function.cached.argtypes = function.argtypes + [ctypes.c_int]
    function.cached.restype = ctypes.c_double
    function.aux = dll.aux_coefficient
    function.aux.argtypes = [ctypes.c_double]*3 + [ctypes.POINTER(ctypes.c_double)]*2 + [ctypes.c_int, ctypes.c_double]
    function.aux.restype = ctypes.c_double
    function.tail = dll.tail_mass
    function.tail.argtypes = [ctypes.c_double]*5
    function.tail.restype = ctypes.c_double
    function.radius = dll.tail_radius
    function.radius.argtypes = [ctypes.c_double]*4
    function.radius.restype = ctypes.c_double
    function.cutoff = dll.cutoff_upper
    function.cutoff.argtypes = [ctypes.c_double]*4
    function.cutoff.restype = ctypes.c_double
    assert dll.cache_size() == 7*ctypes.sizeof(ctypes.c_double)
    return function


def direct_expression(a, b, c, coeff, angular, omega, scale, d, r):
    # Independently form the multiplicative equation, not the C++ log expression.
    p = a+b
    rho = p*c/(p+c)
    theta = 1/(1/p+1/c+1/omega**2)
    delta = math.sqrt(rho)-math.sqrt(theta)
    norm = math.prod(math.sqrt((2*l+1)/(4*math.pi)) if l < 2 else 1.
                     for l in angular)
    k = abs(math.prod(coeff))*norm*(math.pi**2/(p*c))**1.5*2*delta/math.sqrt(math.pi)
    shifts = (b/p*d+theta/p*r, a/p*d+theta/p*r, theta/c*r)
    variances = (1/(2*p), 1/(2*p), 1/(2*c))
    angular_factor = math.prod((u*u+l*v)**(l/2)
                              for l, u, v in zip(angular, shifts, variances) if l)
    return scale*k*angular_factor*math.exp(-a*b/p*d*d-theta*r*r)/(1+2*math.sqrt(theta)*delta*r*r)


def test_matches_direct_expression(estimate):
    rng = random.Random(61907)
    # All supported l_i/l_j/l_k, at normal and stress omega ratios.
    for li in range(5):
        for lj in range(5):
            for lk in range(7):
                a, b, c = [rng.uniform(.1, 1.) for _ in range(3)]
                coeff = [rng.uniform(.2, 2.) for _ in range(3)]
                d, r = rng.uniform(0, 3), rng.uniform(0, 5)
                for ratio in (.5, 1., 2.):
                    omega = ratio*math.sqrt(min(a, b, c))
                    expected = direct_expression(a, b, c, coeff, (li, lj, lk), omega, 3., d, r)
                    actual = estimate(a, b, c, *coeff, li, lj, lk, -omega, 3., d*d, r*r)
                    assert actual == pytest.approx(math.log(expected), abs=2e-13, rel=0)


def test_sss_exact_limits(estimate):
    a, b, c, omega, d = .4, .6, .7, .5, 1.2
    p = a+b
    rho = p*c/(p+c)
    theta = 1/(1/p+1/c+1/omega**2)
    q = (math.pi**2/(p*c))**1.5/(4*math.pi)**1.5
    # Exact SR sss: Q exp(-mu*d^2) [erfc(sqrt(theta)R)-erfc(sqrt(rho)R)]/R.
    exact_origin = q*math.exp(-a*b/p*d*d)*2*(math.sqrt(rho)-math.sqrt(theta))/math.sqrt(math.pi)
    actual = estimate(a, b, c, 1., 1., 1., 0, 0, 0, -omega, 1., d*d, 0.)
    assert math.exp(actual) == pytest.approx(exact_origin, rel=2e-14)
    r2 = 1e8
    tail = estimate(a, b, c, 1., 1., 1., 0, 0, 0, -omega, 1., d*d, r2)
    tail += a*b/p*d*d + theta*r2 + math.log(r2)
    assert tail == pytest.approx(math.log(q/math.sqrt(math.pi*theta)), abs=2e-7, rel=0)


def test_symmetry_scale_and_native_omega(estimate):
    args = (.3, .8, .5, -.7, 1.1, .9, 2, 3, 4)
    value = estimate(*args, -.4, 1., 2., 9.)
    assert estimate(*args, .4, 1., 2., 9.) == value
    assert estimate(*args, -.4, 3., 2., 9.)-value == pytest.approx(math.log(3), abs=2e-14)
    assert estimate(.8, .3, .5, 1.1, -.7, .9, 3, 2, 4, -.4, 1., 2., 9.) == pytest.approx(value, abs=2e-14)


def test_zero_coefficient_and_zero_angular_powers(estimate):
    assert estimate(.3, .8, .5, 0., 1., 1., 0, 0, 0, -.4, 1., 0., 0.) == -math.inf
    assert math.isfinite(estimate(.3, .8, .5, 1., 1., 1., 0, 0, 0, -.4, 1., 0., 0.))


def test_cached_angular_variants(estimate):
    # Independent multiplicative evaluation of the ORIGINAL angular polynomial.
    a, b, c = .17, .43, .22
    coeff = (.7, 1.2, .8)
    li, lj, lk = 2, 1, 4
    p = a+b
    dref = 2.3
    for omega in (.1, .2, .3):
        theta = 1/(1/p+1/c+1/omega**2)
        rho = 1/(1/p+1/c)
        gamma = 2*math.sqrt(theta)*(math.sqrt(rho)-math.sqrt(theta))
        k = direct_expression(a,b,c,coeff,(0,0,0),omega,3.,0.,0.)
        # Undo sss normalization and apply the actual shell normalizations.
        k *= math.prod(math.sqrt((2*l+1)/(4*math.pi)) if l<2 else 1.
                       for l in (li,lj,lk)) / (4*math.pi)**(-1.5)
        old_k = math.prod(coeff)*math.exp(2*1.717+.5)/(p*c)**1.5
        old_k *= omega**(-.5)*(.6366*p)**.25
        def angular(r):
            di = dref/2+omega**2/(omega**2+p)*r
            dk = omega**2/(omega**2+c)*r
            return max(1.,di*di+(li+lj)/(2*p))**((li+lj)/2) * max(1.,dk*dk+lk/(2*c))**(lk/2)
        for eps in (1e-10, 1e-12, 1e-14):
            for mode in (1,2,3,4):
                r2 = 36/theta if mode==2 else abs(math.log(eps/old_k))/theta
                for _ in range(max(0,mode-2)):
                    value = k*angular(math.sqrt(r2))*math.exp(-a*b/p*dref*dref-theta*r2)/(1+gamma*r2)
                    r2 = max(0., r2+math.log(value/eps)/theta)
                expected = math.log(angular(math.sqrt(r2)))
                actual = estimate.cached(a,b,c,*coeff,li,lj,lk,-omega,3.,dref,math.log(eps),mode)
                assert actual == pytest.approx(expected, abs=2e-13, rel=0)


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


def test_continuum_tail_envelope(estimate):
    import numpy as np
    from scipy.integrate import quad
    from scipy.optimize import brentq
    rng = random.Random(721)
    for _ in range(80):
        theta = 10**rng.uniform(-3, 0)
        gamma = 10**rng.uniform(-3, 0)
        logamp = rng.uniform(-40, 5)
        logeps = rng.uniform(-40, -15)
        volume = rng.uniform(20, 1000)
        u = max(0., logamp-logeps)
        r2 = 0. if not u else brentq(
            lambda x: theta*x+math.log1p(gamma*x)-u, 0., u/theta)
        assert estimate.radius(logamp,logeps,theta,gamma) == pytest.approx(r2, abs=2e-10, rel=2e-12)
        z = theta*r2
        # Remove the small exponential scale before independent quadrature.
        integral = quad(lambda x: math.sqrt(z+x)*math.exp(-x)/(1+gamma/theta*(z+x)),
                        0., np.inf, epsabs=1e-12, epsrel=1e-12)[0]
        exact = 2*math.pi/volume/theta**1.5*math.exp(logamp-z)*integral
        upper = estimate.tail(logamp,logeps,theta,gamma,volume)
        assert upper >= exact*(1-2e-12)
    # Explicit no-root row: its tail must not vanish at R=0.
    assert estimate.tail(-40.,-30.,.05,.03,200.) > 0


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
