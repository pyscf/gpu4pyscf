/* Copyright 2026 The PySCF Developers. All Rights Reserved.
 * Licensed under the Apache License, Version 2.0.
 */

#pragma once
#include <math.h>
#include <float.h>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define SR_ESTIMATOR_HD __host__ __device__
#else
#define SR_ESTIMATOR_HD
#endif

// Experimental pointwise estimate, NOT a rigorous integral/error bound:
//
//   I_hat = scale * K * A(R,d) * exp(-mu*d^2-theta*R^2) / (1+gamma*R^2)
//   p = a+b, mu = a*b/p, rho = (1/p+1/c)^-1
//   theta = (1/p+1/c+1/omega^2)^-1, delta = sqrt(rho)-sqrt(theta)
//   K = |ci*cj*ck| * N(li)*N(lj)*N(lk) * (pi^2/(p*c))^1.5 * 2*delta/sqrt(pi)
//   gamma = 2*sqrt(theta)*delta
//
// ci,cj,ck are representative RADIAL coefficients, before _scale_sp_ctr_coeff.
// N(0)=1/sqrt(4*pi), N(1)=sqrt(3/(4*pi)), N(l>=2)=1 in this kernel convention.
// The sss radial factor matches R=0 and the leading R->infinity asymptote.
// The angular factors below are a heuristic, including for contracted shells.
// scale=1 is the raw formula; scale=3 is the previously tested cushion.
struct SRInt3c2eEstimator {
    double inv_p, inv_c, aj_p, mu, theta, gamma, log_k;

    SR_ESTIMATOR_HD static double log_norm(int l)
    {
        constexpr double pi = 3.14159265358979323846;
        return l < 2 ? .5 * log((2*l+1)/(4*pi)) : 0.;
    }

    SR_ESTIMATOR_HD static SRInt3c2eEstimator make(
        double a, double b, double c, double ci, double cj, double ck,
        int li, int lj, int lk, double omega, double scale)
    {
        constexpr double pi = 3.14159265358979323846;
        double p = a+b;
        double rho = 1/(1/p+1/c);
        double omega2 = omega*omega; // RysDesc stores |omega|; the formula is sign-independent
        double theta = 1/(1/p+1/c+1/omega2);
        // Rationalize the difference of square roots; avoid rho-theta cancellation.
        double delta = (rho/(1+omega2/rho))/(sqrt(rho)+sqrt(theta));
        double log_k = log(fabs(ci))+log(fabs(cj))+log(fabs(ck))
                     + log_norm(li)+log_norm(lj)+log_norm(lk)
                     + 3*log(pi)-1.5*(log(p)+log(c))
                     + log(2*delta/sqrt(pi))+log(scale);
        return {1/p, 1/c, b/p, (a/p)*b, theta, 2*sqrt(theta)*delta, log_k};
    }

    // Auxiliary s-shell contraction allowance, setup only. For c0=min(exps),
    // H_cv(R) <= (Delta_cv/Delta_c0)*H_c0(R) for the EXACT primitive sss
    // radial functions. Absolute coefficients avoid geometry-dependent cancellation.
    // Applying this to our rational radial interpolation and to non-s bra shells
    // remains an approximation, not a general contracted/high-l error certificate.
    SR_ESTIMATOR_HD static double aux_s_coefficient(
        double p, double omega, double c0, const double *exps,
        const double *coeffs, int nprim, double coefficient_scale=1.)
    {
        double w2=omega*omega;
        double rho0=1/(1/p+1/c0), theta0=1/(1/p+1/c0+1/w2);
        double delta0=(rho0/(1+w2/rho0))/(sqrt(rho0)+sqrt(theta0));
        double sum=0.;
        for (int n=0; n<nprim; ++n) {
            double c=exps[n];
            double rho=1/(1/p+1/c), theta=1/(1/p+1/c+1/w2);
            double delta=(rho/(1+w2/rho))/(sqrt(rho)+sqrt(theta));
            sum += fabs(coeffs[n])*pow(c0/c,1.5)*(delta/delta0);
        }
        return sum*coefficient_scale;
    }

    // Original angular formula, including merged bra momentum and log floors.
    // This method is called ONLY during task setup by cached variants.
    SR_ESTIMATOR_HD double cached_log_angular(
        int li, int lj, int lk, double omega, double dref, double r) const
    {
        double w2 = omega*omega;
        double di = .5*dref + w2/(w2+1/inv_p)*r;
        double dk = w2/(w2+1/inv_c)*r;
        int lij = li+lj;
        double value = 0.;
        if (lij) value += .5*lij*log(fmax(1., di*di+.5*lij*inv_p));
        if (lk) value += .5*lk*log(fmax(1., dk*dk+.5*lk*inv_c));
        return value;
    }

    SR_ESTIMATOR_HD static double legacy_log_prefactor(
        double a, double b, double c, double ci, double cj, double ck, double omega)
    {
        double p = a+b;
        return log(fabs(ci))+log(fabs(cj))+log(fabs(ck)) + 2*1.717
             - 1.5*log(p*c) + .5 - .25*log(omega*omega) + .25*log(.6366*p);
    }

    // mode 1: threshold-dependent original radius; 2: fixed theta*R^2=36;
    // 3/4: one/two fixed-point updates of the COMPLETE estimator, starting at
    // the threshold-dependent radius. These updates are experiments, not bounds.
    // Keep the prefactor, reference bra distance, and epsilon identical in all modes.
    SR_ESTIMATOR_HD double cache_angular(int li, int lj, int lk, double omega,
        double dref, double log_epsilon, double log_k_old, int mode) const
    {
        double r2 = fabs(log_epsilon-log_k_old)/theta;
        if (mode == 2) r2 = 36/theta;
        int updates = mode >= 3 ? mode-2 : 0;
        for (int n=0; n<updates; ++n) {
            double log_a = cached_log_angular(li, lj, lk, omega, dref, sqrt(r2));
            double rhs = log_k-log_epsilon+log_a-mu*dref*dref-log1p(gamma*r2);
            r2 = fmax(0., rhs)/theta;
        }
        return cached_log_angular(li, lj, lk, omega, dref, sqrt(r2));
    }

    SR_ESTIMATOR_HD double log_value(double d2, double r2, int li, int lj, int lk) const
    {
        // d=|A-B| and R=|P-C| use the ACTUAL translated centers, P=(a*A+b*B)/p.
        // A = [(b*d/p+theta*R/p)^2+li/(2*p)]^(li/2)
        //   * [(a*d/p+theta*R/p)^2+lj/(2*p)]^(lj/2)
        //   * [(theta*R/c)^2+lk/(2*c)]^(lk/2).
        // Skip zero powers instead of evaluating 0*log(0). Do not floor A at 1.
        double d = sqrt(d2), theta_r = theta*sqrt(r2);
        double ui = aj_p*d + theta_r*inv_p;
        double uj = (1-aj_p)*d + theta_r*inv_p;
        double uk = theta_r*inv_c;
        double log_a = 0.;
        if (li) log_a += .5*li*log(ui*ui + .5*li*inv_p);
        if (lj) log_a += .5*lj*log(uj*uj + .5*lj*inv_p);
        if (lk) log_a += .5*lk*log(uk*uk + .5*lk*inv_c);
        return log_k + log_a - mu*d2 - theta*r2 - log1p(gamma*r2);
    }
};

// Seven double-sized words per task, including the current bra-row cutoff cache.
struct SRCachedEstimator {
    double mu, theta, gamma, log_amplitude, log_cutoff;
    double row_cutoff2;
    int row_image; // task-local, persists across 31-image pool chunks
    SR_ESTIMATOR_HD double log_value(double d2, double r2) const
    {
        return log_amplitude-mu*d2-theta*r2-log1p(gamma*r2);
    }
};

// Analytic upper estimate of the CONTINUUM tail of the cached radial model.
// Not a bound on angular underestimation, discrete lattice sums, or earlier gates.
struct SRConditionalTail {
    // Upper bracket for theta*x+log1p(gamma*x)=logamp-logeps. Unlike the
    // Newton seed used for T, this endpoint is used to REJECT images. Never
    // return an unconverged lower/Newton estimate. Padding handles arithmetic
    // near the boundary empirically; this is not a floating-point certificate.
    SR_ESTIMATOR_HD static double cutoff_upper2(double logamp, double logeps,
                                                double theta, double gamma)
    {
        double b = logamp-logeps;
        if (isnan(b) || !(theta > 0.) || !(gamma >= 0.)) return INFINITY;
        if (b == -INFINITY) return -1.;
        if (b == INFINITY) return INFINITY;
        b += 64*DBL_EPSILON*(fabs(logamp)+fabs(logeps)+fabs(b)+1.);
        if (b < 0.) return -1.;
        double lo = 0., hi = nextafter(b/theta, double(INFINITY));
        if (!isfinite(hi)) return INFINITY;
        double x = hi;
        for (int n=0; n<48; ++n) {
            double f = theta*x+log1p(gamma*x)-b;
            double residual_pad = 64*DBL_EPSILON*(fabs(theta*x)+fabs(b)+1.);
            if (fabs(f) <= residual_pad) {
                // F'(x)>=theta converts the residual to an upper root bound.
                return nextafter(x+(fabs(f)+residual_pad)/theta, double(INFINITY));
            }
            if (f > 0.) hi=x;
            else lo=x;
            if (hi-lo <= 16*DBL_EPSILON*fmax(1.,hi)) break;
            double step = x-f/(theta+gamma/(1+gamma*x));
            x = step > lo && step < hi ? step : .5*(lo+hi);
        }
        return nextafter(hi, double(INFINITY));
    }

    SR_ESTIMATOR_HD static double radius2(double logamp, double logeps,
                                          double theta, double gamma)
    {
        double u = fmax(0., logamp-logeps);
        double x = u/theta;
        // Newton starts above the root; the function is increasing and concave.
        // Clamp to the physical interval; stop only after resolving the log residual.
        for (int it=0; it<12; ++it) {
            double f = theta*x+log1p(gamma*x)-u;
            if (fabs(f) < 1e-13) break;
            x = fmax(0., fmin(u/theta, x-f/(theta+gamma/(1+gamma*x))));
        }
        return x;
    }

    SR_ESTIMATOR_HD static double mass(double logamp, double logeps,
                                       double theta, double gamma, double volume)
    {
        constexpr double pi = 3.14159265358979323846;
        double r2 = radius2(logamp,logeps,theta,gamma);
        double r = sqrt(r2), z = sqrt(theta*r2);
        // For r'>=r, replace 1/(1+gamma*r'^2) by its value at r.
        // Integrate the remaining Gaussian r'^2 exactly. erfcx(z)<=1/(sqrt(pi)*z)
        // avoids overflow at large z and is a (slightly looser) upper estimate.
        double correction = z > 20. ? 1/(2*theta*r)
            : sqrt(pi)/(2*sqrt(theta))*exp(z*z)*erfc(z);
        return exp(logamp-theta*r2-log1p(gamma*r2))
             * (2*pi/(volume*theta))*(r+correction);
    }
};

#undef SR_ESTIMATOR_HD
