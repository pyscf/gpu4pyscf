/*
 * Copyright 2026 The PySCF Developers. All Rights Reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

#include "rys/rys_roots.cuh"

// Gauss-Legendre nodes and weights on [0, 1], split into high and low parts.
constexpr int RYS_GL_NODES = 52;
DEVICE_CONST double c_sr_u_init_hi[RYS_GL_NODES] = {
    5.24444448024860913e-04, 2.76120453539198526e-03, 6.77690217422507925e-03, 1.25580578891277481e-02,
    2.00840865334567242e-02, 2.93280731793204713e-02, 4.02569355417877334e-02, 5.28315547327523408e-02,
    6.70069185769662096e-02, 8.27322838366327390e-02, 9.99513582847658399e-02, 1.18602502403127516e-01,
    1.38618950125008411e-01, 1.59929047886416154e-01, 1.82456511152377043e-01, 2.06120697510210477e-01,
    2.30836895357086291e-01, 2.56516627150951970e-01, 2.83067966140619187e-01, 3.10395865441953189e-01,
    3.38402498282596109e-01, 3.66987608197499093e-01, 3.96048867921816983e-01, 4.25482245696525430e-01,
    4.55182377675549699e-01, 4.85042945101330614e-01, 5.14957054898669386e-01, 5.44817622324450301e-01,
    5.74517754303474626e-01, 6.03951132078183073e-01, 6.33012391802500907e-01, 6.61597501717403946e-01,
    6.89604134558046811e-01, 7.16932033859380868e-01, 7.43483372849048085e-01, 7.69163104642913709e-01,
    7.93879302489789551e-01, 8.17543488847622957e-01, 8.40070952113583846e-01, 8.61381049874991644e-01,
    8.81397497596872470e-01, 9.00048641715234132e-01, 9.17267716163367219e-01, 9.32993081423033832e-01,
    9.47168445267247638e-01, 9.59743064458212225e-01, 9.70671926820679487e-01, 9.79915913466543276e-01,
    9.87441942110872217e-01, 9.93223097825774892e-01, 9.97238795464608030e-01, 9.99475555551975092e-01
};
DEVICE_CONST double c_sr_u_init_lo[RYS_GL_NODES] = {
    4.20142388974678351e-20, 1.15678711893154329e-19, 4.22572856997325568e-19, 3.66106540634186879e-19,
    -4.98861532292798959e-19, 2.69503977483743010e-19, -3.31484471953913261e-18, -2.02433475700497089e-18,
    -2.18859379285000726e-18, -6.47448486666307141e-18, -2.11288645923336110e-18, 3.84293852931420014e-18,
    -7.90569277977819986e-18, -4.59161624421736034e-18, -5.46568145476970773e-18, -1.15394676440336667e-17,
    -1.05573173634879239e-17, -9.09554695197657556e-18, -2.23087581260442832e-17, -2.39131884978879731e-17,
    -2.19531074879323534e-17, -7.07968268405000470e-18, -1.25833016885412183e-17, -1.98345127193565901e-17,
    1.86187582991706576e-17, 3.28954243486072110e-18, -3.28954243486072110e-18, -1.86187582991706576e-17,
    -3.56766385119012400e-17, -4.29278495427166118e-17, 7.07968268405000470e-18, -3.35580437433254767e-17,
    2.39131884978879731e-17, -3.32023931052135469e-17, -4.64156042792812515e-17, 1.05573173634879239e-17,
    -1.62161079715952484e-17, 5.46568145476970773e-18, 4.59161624421736034e-18, -4.76054584514796287e-17,
    1.00348492785002558e-17, 2.98684620748622723e-17, 4.81078482901064424e-17, -3.94447696305933653e-17,
    2.28410164687266564e-17, 4.49482081429825013e-17, 4.13638594459596257e-17, 4.98861532292798959e-19,
    3.43283629789019561e-17, 2.82003644966199893e-17, -1.52945091266902155e-17, 4.67955196124763233e-17
};
DEVICE_CONST double c_sr_w_init_hi[RYS_GL_NODES] = {
    1.34565847502355566e-03, 3.12776198148663866e-03, 4.90131728973137570e-03, 6.65755749117048073e-03,
    8.39001169815036842e-03, 1.00924457539903964e-02, 1.17587567769922314e-02, 1.33829768732520067e-02,
    1.49592905735719730e-02, 1.64820545448594001e-02, 1.79458174175486165e-02, 1.93453391552119887e-02,
    2.06756097502801342e-02, 2.19318671295002030e-02, 2.31096141863923951e-02, 2.42046348720374484e-02,
    2.52130092831711894e-02, 2.61311276919534950e-02, 2.69557034663786312e-02, 2.76837848346513267e-02,
    2.83127654511842984e-02, 2.88403937262634129e-02, 2.92647808859069353e-02, 2.95844077330214839e-02,
    2.97981300856240798e-02, 2.99051828726459301e-02, 2.99051828726459301e-02, 2.97981300856240798e-02,
    2.95844077330214839e-02, 2.92647808859069353e-02, 2.88403937262634129e-02, 2.83127654511842984e-02,
    2.76837848346513267e-02, 2.69557034663786312e-02, 2.61311276919534950e-02, 2.52130092831711894e-02,
    2.42046348720374484e-02, 2.31096141863923951e-02, 2.19318671295002030e-02, 2.06756097502801342e-02,
    1.93453391552119887e-02, 1.79458174175486165e-02, 1.64820545448594001e-02, 1.49592905735719730e-02,
    1.33829768732520067e-02, 1.17587567769922314e-02, 1.00924457539903964e-02, 8.39001169815036842e-03,
    6.65755749117048073e-03, 4.90131728973137570e-03, 3.12776198148663866e-03, 1.34565847502355566e-03
};
DEVICE_CONST double c_sr_w_init_lo[RYS_GL_NODES] = {
    -9.77034848171581158e-20, -2.10224626447252058e-19, 3.34204818642822777e-19, -4.06298951922932571e-19,
    -5.77077401092577335e-19, -2.93910809652360718e-19, -5.93006826470566769e-19, 8.26058895533075092e-21,
    3.30255608553146005e-19, -1.15060937765155632e-18, -6.37347886166388850e-20, 8.07182817891401622e-19,
    1.63700431833034783e-18, 1.04668900156898132e-18, 1.63508190265688176e-18, 5.38080274939145448e-20,
    -7.80599464302355830e-19, 1.49359470039700016e-18, 1.21973184975429167e-18, -4.20533605357166245e-19,
    1.85656067789499138e-19, 9.44550305670281921e-19, -9.95345392405797570e-19, 1.32962560012990892e-18,
    -6.75573752404071133e-19, 9.46243224284460751e-21, 9.46243224284460751e-21, -6.75573752404071133e-19,
    1.32962560012990892e-18, -9.95345392405797570e-19, 9.44550305670281921e-19, 1.85656067789499138e-19,
    -4.20533605357166245e-19, 1.21973184975429167e-18, 1.49359470039700016e-18, -7.80599464302355830e-19,
    5.38080274939145448e-20, 1.63508190265688176e-18, 1.04668900156898132e-18, 1.63700431833034783e-18,
    8.07182817891401622e-19, -6.37347886166388850e-20, -1.15060937765155632e-18, 3.30255608553146005e-19,
    8.26058895533075092e-21, -5.93006826470566769e-19, -2.93910809652360718e-19, -5.77077401092577335e-19,
    -4.06298951922932571e-19, 3.34204818642822777e-19, -2.10224626447252058e-19, -9.77034848171581158e-20
};
// theta_j = pi * (j + 0.5) / 10. The first DCT row has half the normalization.
DEVICE_CONST double c_sr_cheb_u10[10] = {
    9.87688340595137770350e-01, 8.91006524188367898809e-01, 7.07106781186547572737e-01, 4.53990499739546804481e-01,
    1.56434465040230868960e-01, -1.56434465040230868960e-01, -4.53990499739546804481e-01, -7.07106781186547572737e-01,
    -8.91006524188367898809e-01, -9.87688340595137770350e-01,
};
DEVICE_CONST double c_sr_T10[100] = {
    1.00000000000000005551e-01, 1.00000000000000005551e-01, 1.00000000000000005551e-01, 1.00000000000000005551e-01,
    1.00000000000000005551e-01, 1.00000000000000005551e-01, 1.00000000000000005551e-01, 1.00000000000000005551e-01,
    1.00000000000000005551e-01, 1.00000000000000005551e-01, 1.97537668119027537417e-01, 1.78201304837673574211e-01,
    1.41421356237309503445e-01, 9.07980999479093553450e-02, 3.12868930080461710164e-02, -3.12868930080461710164e-02,
    -9.07980999479093553450e-02, -1.41421356237309503445e-01, -1.78201304837673574211e-01, -1.97537668119027537417e-01,
    1.90211303259030711788e-01, 1.17557050458494627421e-01, 0.00000000000000000000e+00, -1.17557050458494627421e-01,
    -1.90211303259030711788e-01, -1.90211303259030711788e-01, -1.17557050458494627421e-01, 0.00000000000000000000e+00,
    1.17557050458494627421e-01, 1.90211303259030711788e-01, 1.78201304837673574211e-01, 3.12868930080461710164e-02,
    -1.41421356237309503445e-01, -1.97537668119027537417e-01, -9.07980999479093553450e-02, 9.07980999479093553450e-02,
    1.97537668119027537417e-01, 1.41421356237309503445e-01, -3.12868930080461710164e-02, -1.78201304837673574211e-01,
    1.61803398874989484701e-01, -6.18033988749894860892e-02, -2.00000000000000011102e-01, -6.18033988749894860892e-02,
    1.61803398874989484701e-01, 1.61803398874989484701e-01, -6.18033988749894860892e-02, -2.00000000000000011102e-01,
    -6.18033988749894860892e-02, 1.61803398874989484701e-01, 1.41421356237309503445e-01, -1.41421356237309503445e-01,
    -1.41421356237309503445e-01, 1.41421356237309503445e-01, 1.41421356237309503445e-01, -1.41421356237309503445e-01,
    -1.41421356237309503445e-01, 1.41421356237309503445e-01, 1.41421356237309503445e-01, -1.41421356237309503445e-01,
    1.17557050458494627421e-01, -1.90211303259030711788e-01, 0.00000000000000000000e+00, 1.90211303259030711788e-01,
    -1.17557050458494627421e-01, -1.17557050458494627421e-01, 1.90211303259030711788e-01, 0.00000000000000000000e+00,
    -1.90211303259030711788e-01, 1.17557050458494627421e-01, 9.07980999479093553450e-02, -1.97537668119027537417e-01,
    1.41421356237309503445e-01, 3.12868930080461710164e-02, -1.78201304837673574211e-01, 1.78201304837673574211e-01,
    -3.12868930080461710164e-02, -1.41421356237309503445e-01, 1.97537668119027537417e-01, -9.07980999479093553450e-02,
    6.18033988749894860892e-02, -1.61803398874989484701e-01, 2.00000000000000011102e-01, -1.61803398874989484701e-01,
    6.18033988749894860892e-02, 6.18033988749894860892e-02, -1.61803398874989484701e-01, 2.00000000000000011102e-01,
    -1.61803398874989484701e-01, 6.18033988749894860892e-02, 3.12868930080461710164e-02, -9.07980999479093553450e-02,
    1.41421356237309503445e-01, -1.78201304837673574211e-01, 1.97537668119027537417e-01, -1.97537668119027537417e-01,
    1.78201304837673574211e-01, -1.41421356237309503445e-01, 9.07980999479093553450e-02, -3.12868930080461710164e-02,
};

// Double-double (106-bit) arithmetic for table initialization
struct sr_dd {
    double hi;
    double lo;
};

__device__ __forceinline__ sr_dd sr_dd_make(double hi, double lo = 0.0) { return {hi, lo}; }

__device__ __forceinline__ sr_dd sr_quick_two_sum(double a, double b) {
    double s = a + b;
    double e = b - (s - a);
    return {s, e};
}

__device__ __forceinline__ sr_dd sr_two_sum(double a, double b) {
    double s = a + b;
    double v = s - a;
    double e = (a - (s - v)) + (b - v);
    return {s, e};
}

__device__ __forceinline__ sr_dd sr_dd_add(sr_dd a, sr_dd b) {
    sr_dd s = sr_two_sum(a.hi, b.hi);
    s.lo += a.lo + b.lo;
    return sr_quick_two_sum(s.hi, s.lo);
}

__device__ __forceinline__ sr_dd sr_dd_sub(sr_dd a, sr_dd b) {
    return sr_dd_add(a, {-b.hi, -b.lo});
}

__device__ __forceinline__ sr_dd sr_two_prod(double a, double b) {
#ifndef USE_SYCL
    double p = __fma_rn(a, b, 0.0);
    double e = __fma_rn(a, b, -p);
#else
    double p = a * b;
    double e = fma(a, b, -p);
#endif
    return {p, e};
}

__device__ __forceinline__ sr_dd sr_dd_mul(sr_dd a, sr_dd b) {
    sr_dd p = sr_two_prod(a.hi, b.hi);
    p.lo = fma(a.hi, b.lo, fma(a.lo, b.hi, p.lo));
    return sr_quick_two_sum(p.hi, p.lo);
}

__device__ __forceinline__ sr_dd sr_dd_div(sr_dd a, sr_dd b) {
    double q1 = a.hi / b.hi;
    sr_dd r = sr_dd_sub(a, sr_dd_mul(b, {q1, 0.0}));
    double q2 = r.hi / b.hi;
    r = sr_dd_sub(r, sr_dd_mul(b, {q2, 0.0}));
    double q3 = r.hi / b.hi;
    sr_dd s = sr_quick_two_sum(q1, q2);
    return sr_dd_add(s, {q3, 0.0});
}

__device__ __forceinline__ sr_dd sr_dd_sqrt(sr_dd a) {
    if (a.hi <= 0.0) return {0.0, 0.0};
    double x = sqrt(a.hi);
    sr_dd x2 = sr_two_prod(x, x);
    sr_dd rem = sr_dd_sub(a, x2);
    double dx = rem.hi / (2.0 * x);
    sr_dd y = sr_quick_two_sum(x, dx);
    sr_dd y2 = sr_dd_mul(y, y);
    rem = sr_dd_sub(a, y2);
    return sr_quick_two_sum(y.hi, y.lo + rem.hi / (2.0 * y.hi));
}

// Accurate 106-bit exp(-x) for x >= 0 via range reduction x = k * ln(2) + r, |r| <= 0.347
__device__ __forceinline__ sr_dd sr_dd_exp_neg(sr_dd x) {
    if (x.hi > 710.0) return {0.0, 0.0};
    // ln(2) split to 106 bits
    constexpr double LN2_HI = 6.93147180559945309417e-01;
    constexpr double LN2_LO = 2.31904681384629955842e-17;
    constexpr double INV_LN2 = 1.44269504088896340736e+00;
    int k = (int)rint(x.hi * INV_LN2);
    sr_dd k_ln2 = sr_dd_mul({(double)k, 0.0}, {LN2_HI, LN2_LO});
    sr_dd r = sr_dd_sub(x, k_ln2); // exp(-x) = 2^(-k) * exp(-r)
    sr_dd nr = {-r.hi, -r.lo};
    sr_dd p = {1.0, 0.0};
    // Unroll so the compiler can evaluate the double-double reciprocals at compile time.
#pragma unroll
    for (int m = 15; m >= 1; --m) {
        sr_dd inv_m = sr_dd_div({1.0, 0.0}, {(double)m, 0.0});
        p = sr_dd_add({1.0, 0.0}, sr_dd_mul(nr, sr_dd_mul(p, inv_m)));
    }
    return {ldexp(p.hi, -k), ldexp(p.lo, -k)};
}

__device__ static void sr_tql2_first_row_dd(int n, sr_dd *d, sr_dd *e, sr_dd *z2_out)
{
    sr_dd z[RYS_MAX_ROOTS];
    for (int i = 0; i < n; ++i) {
        z[i] = (i == 0) ? sr_dd_make(1.0) : sr_dd_make(0.0);
    }
    e[n - 1] = sr_dd_make(0.0);

    for (int l = 0; l < n; ++l) {
        int iter = 0;
        while (1) {
            int m = l;
            for (; m < n - 1; ++m) {
                double dd = fabs(d[m].hi) + fabs(d[m + 1].hi);
                if (fabs(e[m].hi) <= 1e-29 * dd) break;
            }
            if (m == l) break;
            if (++iter > 80) break;

            sr_dd g = sr_dd_div(sr_dd_sub(d[l + 1], d[l]), sr_dd_mul({2.0, 0.0}, e[l]));
            sr_dd r = sr_dd_sqrt(sr_dd_add(sr_dd_mul(g, g), {1.0, 0.0}));
            sr_dd denom = (g.hi >= 0.0) ? sr_dd_add(g, r) : sr_dd_sub(g, r);
            g = sr_dd_add(sr_dd_sub(d[m], d[l]), sr_dd_div(e[l], denom));
            sr_dd s = {1.0, 0.0};
            sr_dd c = {1.0, 0.0};
            sr_dd p = {0.0, 0.0};
            int i = m - 1;
            for (; i >= l; --i) {
                sr_dd f = sr_dd_mul(s, e[i]);
                sr_dd b = sr_dd_mul(c, e[i]);
                r = sr_dd_sqrt(sr_dd_add(sr_dd_mul(f, f), sr_dd_mul(g, g)));
                e[i + 1] = r;
                if (r.hi == 0.0) {
                    d[i + 1] = sr_dd_sub(d[i + 1], p);
                    e[m] = {0.0, 0.0};
                    break;
                }
                s = sr_dd_div(f, r);
                c = sr_dd_div(g, r);
                g = sr_dd_sub(d[i + 1], p);
                r = sr_dd_add(sr_dd_mul(sr_dd_sub(d[i], g), s), sr_dd_mul({2.0, 0.0}, sr_dd_mul(c, b)));
                p = sr_dd_mul(s, r);
                d[i + 1] = sr_dd_add(g, p);
                g = sr_dd_sub(sr_dd_mul(c, r), b);
                sr_dd fz = z[i + 1];
                z[i + 1] = sr_dd_add(sr_dd_mul(s, z[i]), sr_dd_mul(c, fz));
                z[i] = sr_dd_sub(sr_dd_mul(c, z[i]), sr_dd_mul(s, fz));
            }
            if (r.hi == 0.0 && i >= l) continue;
            d[l] = sr_dd_sub(d[l], p);
            e[l] = g;
            e[m] = {0.0, 0.0};
        }
    }

    for (int i = 0; i < n - 1; ++i) {
        int k = i;
        for (int j = i + 1; j < n; ++j) {
            if (d[j].hi < d[k].hi || (d[j].hi == d[k].hi && d[j].lo < d[k].lo)) {
                k = j;
            }
        }
        if (k != i) {
            sr_dd td = d[i]; d[i] = d[k]; d[k] = td;
            sr_dd tz = z[i]; z[i] = z[k]; z[k] = tz;
        }
    }
    for (int i = 0; i < n; ++i) {
        z2_out[i] = sr_dd_mul(z[i], z[i]);
    }
}

template <bool MIXED = false>
__device__ static void rys_stieltjes_node_dd(int n, sr_dd T, sr_dd low, double *rt_out, double *wt_out,
                                               double ratio = 0.)
{
    constexpr int nodes = MIXED ? 2 * RYS_GL_NODES : RYS_GL_NODES;
    sr_dd p_prev[nodes];
    sr_dd p_curr[nodes];
    sr_dd v_arr[nodes];
    sr_dd w_arr[nodes];
    sr_dd one = {1.0, 0.0};
    sr_dd one_m_low = sr_dd_sub(one, low);
    sr_dd inv_1plow = sr_dd_div(one, sr_dd_add(one, low));
    sr_dd two_low = {2.0 * low.hi, 2.0 * low.lo};

    for (int q = 0; q < nodes; ++q) {
        int i = q % RYS_GL_NODES;
        sr_dd u = {c_sr_u_init_hi[i], c_sr_u_init_lo[i]};
        sr_dd w0 = {c_sr_w_init_hi[i], c_sr_w_init_lo[i]};
        if (MIXED) {
            // Integrate [0,low] and [low,1] as one positive discrete measure.
            bool lr = q < RYS_GL_NODES;
            sr_dd length = lr ? low : one_m_low;
            u = sr_dd_mul(length, u);
            if (!lr) u = sr_dd_add(low, u);
            v_arr[q] = sr_dd_mul(u, u);
            double factor = (lr ? ratio : 1.) / fmax(1., ratio);
            w0 = sr_dd_mul(sr_dd_mul(w0, length), sr_dd_make(factor));
        } else {
            v_arr[q] = sr_dd_mul(sr_dd_mul(u, sr_dd_add(two_low, sr_dd_mul(one_m_low, u))), inv_1plow);
        }
        w_arr[q] = sr_dd_mul(w0, sr_dd_exp_neg(sr_dd_mul(T, v_arr[q])));
        p_prev[q] = {0.0, 0.0};
        p_curr[q] = one;
    }

    sr_dd alpha[RYS_MAX_ROOTS];
    sr_dd off[RYS_MAX_ROOTS];
    sr_dd beta0 = {0.0, 0.0};
    sr_dd norm_prev = one;

    for (int k = 0; k < n; ++k) {
        sr_dd norm_curr = {0.0, 0.0};
        sr_dd v_dot = {0.0, 0.0};
        for (int q = 0; q < nodes; ++q) {
            sr_dd p2 = sr_dd_mul(p_curr[q], p_curr[q]);
            sr_dd wp2 = sr_dd_mul(w_arr[q], p2);
            norm_curr = sr_dd_add(norm_curr, wp2);
            v_dot = sr_dd_add(v_dot, sr_dd_mul(wp2, v_arr[q]));
        }
        sr_dd ak = sr_dd_div(v_dot, norm_curr);
        sr_dd bk = sr_dd_div(norm_curr, norm_prev);
        alpha[k] = ak;
        if (k == 0) {
            beta0 = bk;
        } else {
            off[k - 1] = sr_dd_sqrt(bk);
        }
        if (k + 1 < n) {
            sr_dd bk_use = (k > 0) ? bk : sr_dd_make(0.0);
            for (int q = 0; q < nodes; ++q) {
                sr_dd p_next = sr_dd_sub(sr_dd_mul(sr_dd_sub(v_arr[q], ak), p_curr[q]),
                                         sr_dd_mul(bk_use, p_prev[q]));
                p_prev[q] = p_curr[q];
                p_curr[q] = p_next;
            }
        }
        norm_prev = norm_curr;
    }

    sr_dd z2[RYS_MAX_ROOTS];
    sr_tql2_first_row_dd(n, alpha, off, z2);
    for (int i = 0; i < n; ++i) {
        sr_dd wt = sr_dd_mul(beta0, z2[i]);
        rt_out[i] = alpha[i].hi + alpha[i].lo;
        wt_out[i] = wt.hi + wt.lo;
    }
}

__device__ static void fit_rys_pair(const double *Fz, const double *Fw, double *out_bin)
{
    const int M9[10][10] = {
        { 1,   0,    0,    0,    0,    0,    0,    0,   0,   0},
        { 0,   1,    0,    0,    0,    0,    0,    0,   0,   0},
        {-1,   0,    2,    0,    0,    0,    0,    0,   0,   0},
        { 0,  -3,    0,    4,    0,    0,    0,    0,   0,   0},
        { 1,   0,   -8,    0,    8,    0,    0,    0,   0,   0},
        { 0,   5,    0,  -20,    0,   16,    0,    0,   0,   0},
        {-1,   0,   18,    0,  -48,    0,   32,    0,   0,   0},
        { 0,  -7,    0,   56,    0, -112,    0,   64,   0,   0},
        { 1,   0,  -32,    0,  160,    0, -256,    0, 128,   0},
        { 0,   9,    0, -120,    0,  432,    0, -576,   0, 256}
    };

    sr_dd Cz[10], Cw[10];
    for (int k = 0; k < 10; ++k) {
        sr_dd cz = sr_dd_make(0.0), cw = sr_dd_make(0.0);
        for (int j = 0; j < 10; ++j) {
            double tkj = c_sr_T10[k * 10 + j];
            cz = sr_dd_add(cz, sr_dd_mul(sr_dd_make(tkj), sr_dd_make(Fz[j])));
            cw = sr_dd_add(cw, sr_dd_mul(sr_dd_make(tkj), sr_dd_make(Fw[j])));
        }
        Cz[k] = cz;
        Cw[k] = cw;
    }
    // Project degree-9 Chebyshev fit to monomials h = M9^T * c in 106-bit sr_dd and pack
    // into 128B (1 cache line): degrees 9..6 in 2x float4 (32B) + degrees 5..0 in 6x double2 (96B).
    float *out_f32 = (float *)out_bin;
    double *out_f64 = out_bin + 4;
    int fi = 0, di = 0;
    for (int m = 9; m >= 0; --m) {
        sr_dd hz = sr_dd_make(0.0), hw = sr_dd_make(0.0);
        for (int k = m; k < 10; ++k) {
            int c = M9[k][m];
            if (c != 0) {
                hz = sr_dd_add(hz, sr_dd_mul(Cz[k], sr_dd_make((double)c)));
                hw = sr_dd_add(hw, sr_dd_mul(Cw[k], sr_dd_make((double)c)));
            }
        }
        if (m >= 6) {
            out_f32[fi++] = (float)(hz.hi + hz.lo);
            out_f32[fi++] = (float)(hw.hi + hw.lo);
        } else {
            out_f64[di++] = hz.hi + hz.lo;
            out_f64[di++] = hw.hi + hw.lo;
        }
    }
}
