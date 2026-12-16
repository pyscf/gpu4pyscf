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

#include <stdio.h>
#include <math.h>
#include "rys/rys_generator.cuh"
#include "rys/rsh_rys_roots.cuh"

DEVICE_CONST double c_sr_s_asymp_hi[96] = {
    1.64168289031106184699e-03, 8.63309307283899839136e-03, 2.11426466474961410880e-02, 3.90563544373561874479e-02,
    6.22073065403687258668e-02, 9.03794317604580121905e-02, 1.23309722419234560342e-01, 1.60690728755826184315e-01,
    2.02173439841870888900e-01, 2.47370545655542589669e-01, 2.95860054640662339942e-01, 3.47189234321618800383e-01,
    4.00878838630723433045e-01, 4.56427582648717744540e-01, 5.13316823050322112998e-01, 5.71015400587357002671e-01,
    6.28984599412642952920e-01, 6.86683176949677842593e-01, 7.43572417351282211051e-01, 7.99121161369276578057e-01,
    8.52810765678381210719e-01, 9.04139945359337615649e-01, 9.52629454344457449189e-01, 9.97826560158129094447e-01,
    1.03930927124417382679e+00, 1.07669027758076540913e+00, 1.10962056823954191564e+00, 1.13779269345963118809e+00,
    1.16094364556264384447e+00, 1.17885735335250396716e+00, 1.19136690692716107343e+00, 1.19835831710968898633e+00,
    1.20451462794835539860e+00, 1.22374100595030732563e+00, 1.25814227828061442338e+00, 1.30740497470272942770e+00,
    1.37107009298601401071e+00, 1.44854343734125956544e+00, 1.53910173665289495837e+00, 1.64189950407852203185e+00,
    1.75597695956514487925e+00, 1.88026900055274226453e+00, 2.01361515026182136268e+00, 2.15477039438445183706e+00,
    2.30241680623448941034e+00, 2.45517585228397372532e+00, 2.61162126338838573858e+00, 2.77029235161523157416e+00,
    2.92970764838476815939e+00, 3.08837873661161399497e+00, 3.24482414771602600823e+00, 3.39758319376551076729e+00,
    3.54522960561554834058e+00, 3.68638484973817837087e+00, 3.81973099944725769106e+00, 3.94402304043485507634e+00,
    4.05810049592147770170e+00, 4.16089826334710455313e+00, 4.25145656265874016810e+00, 4.32892990701398616693e+00,
    4.39259502529727008380e+00, 4.44185772171938531017e+00, 4.47625899404969285200e+00, 4.49548537205164500108e+00,
    4.51846893251599901475e+00, 4.59712229706943897867e+00, 4.73785477478433136866e+00, 4.93938398742025697175e+00,
    5.19983219857914846784e+00, 5.51676860730515272735e+00, 5.88723437721638909181e+00, 6.30777069850304439314e+00,
    6.77445119822104757645e+00, 7.28291863862485389092e+00, 7.82842561470745135210e+00, 8.40587888611821121287e+00,
    9.00988693459563805277e+00, 9.63481030479807465383e+00, 1.02748142593161233549e+01, 1.09239232566077664188e+01,
    1.15760767433922335812e+01, 1.22251857406838766451e+01, 1.28651896952019253462e+01, 1.34901130654043619472e+01,
    1.40941211138817887871e+01, 1.46715743852925477597e+01, 1.52170813613751452209e+01, 1.57255488017789524235e+01,
    1.61922293014969547187e+01, 1.66127656227836126845e+01, 1.69832313926948472727e+01, 1.73001678014208515322e+01,
    1.75606160125797430283e+01, 1.77621452252156686313e+01, 1.79028777029305601332e+01, 1.79815310674839992089e+01,
};
DEVICE_CONST double c_sr_s_asymp_lo[96] = {
    2.60256043189584718821e-20, 3.68534318982734560387e-19, 4.47749903364923993914e-19, -9.50423227955041433205e-19,
    -2.45947446161339935974e-19, 5.72924420781363689646e-18, -4.52004113983292615438e-18, 7.45231880963274731238e-18,
    -9.48510191114072881819e-18, 1.29063569509232824606e-17, 2.60437260326314246665e-17, -7.60140754938628919719e-18,
    -2.29131832339893237570e-17, 1.07331591634143877253e-17, -9.08900151388208298675e-18, 7.58832718014856941944e-18,
    3.68205938048576931220e-17, 5.34979224988883455281e-17, 3.36757618215918717346e-17, 1.18109529877377592772e-17,
    -3.50082269686527605297e-18, 1.83651949523748363342e-17, -5.17641628128037650732e-17, 2.61384472805180778490e-17,
    -1.85545490558843117922e-17, 3.50511743170247280886e-17, 6.64352523928215414666e-17, 8.62882318546109686988e-17,
    -3.09684887300182104906e-17, -1.08694494804317692020e-16, -7.21860862244225510520e-17, -4.82079701495747764214e-17,
    2.15496154488149780349e-17, -7.90440190391271258759e-17, -3.41570466756733244794e-17, 8.51633440075500711455e-17,
    -1.52480326751488650814e-17, -1.61634903864857487252e-17, 7.01427243219554711161e-17, -4.48614132757596805196e-18,
    3.91415724410909430391e-17, -1.07448732805449870726e-16, 1.43784743190371596966e-16, -1.56906191277393974036e-16,
    -3.24801207162788391678e-17, 1.01680684300024744222e-16, 4.71697424374594474532e-17, 2.04054698808559387909e-16,
    6.23988271014781719320e-17, 2.19283783472578124714e-16, 1.64772841610012840270e-16, -1.45155563223746217161e-16,
    -2.07294926626310730477e-17, 1.22668782719665987527e-16, 1.51857653790456134808e-16, 5.26734854391532027262e-18,
    2.70939667237613554086e-16, 4.18355406513113409135e-16, 2.82617016296523308566e-16, -1.62387651264876182003e-16,
    4.03334786827518821432e-16, 3.00610572585710884320e-16, -9.85916649008979181267e-17, -4.21229904313871327041e-16,
    4.31317361720200549883e-16, -2.42618403369145032556e-16, 2.23612344385933090296e-16, 1.26350893287673555313e-16,
    -3.04608793589279504422e-16, -2.57516234128905532464e-17, -3.38814559835270405576e-16, 2.64249828109956359335e-16,
    -1.83035229443312724840e-16, 3.88057802334639953255e-16, 2.65236342251474612447e-16, 2.05917709033507827993e-16,
    3.11215988738012803886e-16, 9.29924649727829510952e-17, 3.14082367203260243250e-16, -5.34091973014731550361e-17,
    5.34091973014731550361e-17, -3.14082367203260243250e-16, -9.29924649727829510952e-17, -3.11215988738012803886e-16,
    -2.05917709033507827993e-16, 6.22942077448650619892e-16, 5.00120617365485328388e-16, 1.83035229443312724840e-16,
    6.23928591590168873004e-16, -1.43754227956498015771e-15, 2.57516234128905532464e-17, 3.04608793589279504422e-16,
    -1.26350893287673555313e-16, -2.23612344385933090296e-16, 1.13079682306927036350e-15, 1.34503947768004996410e-15,
};
DEVICE_CONST double c_sr_w_asymp_hi[96] = {
    4.21116600568205781685e-03, 9.76463683854340153134e-03, 1.52352391855572356222e-02, 2.05643177478128588720e-02,
    2.57015388133360091205e-02, 3.05988355574257041292e-02, 3.52104560871213251305e-02, 3.94933336658171083022e-02,
    4.34074764653091041411e-02, 4.69163374722421852581e-02, 4.99871545361680533204e-02, 5.25912558026422893853e-02,
    5.47043272174583330991e-02, 5.63066394484827426048e-02, 5.73832320475649165781e-02, 5.79240531088366789048e-02,
    5.79240531088366789048e-02, 5.73832320475649165781e-02, 5.63066394484827426048e-02, 5.47043272174583330991e-02,
    5.25912558026422893853e-02, 4.99871545361680533204e-02, 4.69163374722421852581e-02, 4.34074764653091041411e-02,
    3.94933336658171083022e-02, 3.52104560871213251305e-02, 3.05988355574257041292e-02, 2.57015388133360091205e-02,
    2.05643177478128588720e-02, 1.52352391855572356222e-02, 9.76463683854340153134e-03, 4.21116600568205781685e-03,
    1.15807065156256598637e-02, 2.68527513059943559459e-02, 4.18969077602823966600e-02, 5.65518738064853671021e-02,
    7.06792317366740224793e-02, 8.41467977829206958962e-02, 9.68287542395836475784e-02, 1.08606667580997046096e-01,
    1.19370560279600038123e-01, 1.29019928048665993847e-01, 1.37464674974462158774e-01, 1.44625953457266281932e-01,
    1.50436899848010396941e-01, 1.54843258483327528285e-01, 1.57803888130803510181e-01, 1.59291146049300863519e-01,
    1.59291146049300863519e-01, 1.57803888130803510181e-01, 1.54843258483327528285e-01, 1.50436899848010396941e-01,
    1.44625953457266281932e-01, 1.37464674974462158774e-01, 1.29019928048665993847e-01, 1.19370560279600038123e-01,
    1.08606667580997046096e-01, 9.68287542395836475784e-02, 8.41467977829206958962e-02, 7.06792317366740224793e-02,
    5.65518738064853671021e-02, 4.18969077602823966600e-02, 2.68527513059943559459e-02, 1.15807065156256598637e-02,
    4.73756175639231530416e-02, 1.09852164433613272432e-01, 1.71396440837518898581e-01, 2.31348574662894684861e-01,
    2.89142311650030070513e-01, 3.44236900021039182729e-01, 3.96117630980114932004e-01, 4.44300003740442484013e-01,
    4.88334110234727392097e-01, 5.27808796562724613644e-01, 5.62355488531890546078e-01, 5.91651627779725686196e-01,
    6.15423681196406224814e-01, 6.33449693795430812671e-01, 6.45561360535105266401e-01, 6.51645597474412641148e-01,
    6.51645597474412641148e-01, 6.45561360535105266401e-01, 6.33449693795430812671e-01, 6.15423681196406224814e-01,
    5.91651627779725686196e-01, 5.62355488531890546078e-01, 5.27808796562724613644e-01, 4.88334110234727392097e-01,
    4.44300003740442484013e-01, 3.96117630980114932004e-01, 3.44236900021039182729e-01, 2.89142311650030070513e-01,
    2.31348574662894684861e-01, 1.71396440837518898581e-01, 1.09852164433613272432e-01, 4.73756175639231530416e-02,
};
DEVICE_CONST double c_sr_w_asymp_lo[96] = {
    1.43394077040674377950e-19, 8.31759457161930833119e-19, 5.12700383071809355989e-20, 9.89620747022544850560e-19,
    -7.26386548584088661293e-19, 1.58853380112999602965e-18, 3.15665233638854034814e-18, -1.99641692252542450295e-19,
    -4.05848556194182499330e-19, -1.37501994390434048334e-18, -1.87057979835000046380e-19, -2.69965513084778941361e-18,
    -2.27139929146994640180e-18, -3.22128756069975389167e-18, -9.26625954617108072552e-19, 1.43530055420490879190e-18,
    1.43530055420490879190e-18, -9.26625954617108072552e-19, -3.22128756069975389167e-18, -2.27139929146994640180e-18,
    -2.69965513084778941361e-18, -1.87057979835000046380e-19, -1.37501994390434048334e-18, -4.05848556194182499330e-19,
    -1.99641692252542450295e-19, 3.15665233638854034814e-18, 1.58853380112999602965e-18, -7.26386548584088661293e-19,
    9.89620747022544850560e-19, 5.12700383071809355989e-20, 8.31759457161930833119e-19, 1.43394077040674377950e-19,
    -4.73028026126549049973e-19, 5.52615031218502744814e-19, 1.44203521232735297646e-18, -2.48271337361842270346e-18,
    6.04522205358966847137e-19, -5.17251116476494998588e-18, 5.21134697311487109448e-18, 1.18570882228231530795e-18,
    -2.85080700551080888331e-18, 1.18312064380543274242e-17, -1.26574737763839005287e-17, 6.45373619798303596417e-18,
    1.28356101842025260114e-17, 5.01924701589013345690e-18, 7.86011948066379507806e-18, 7.41652347601711302951e-18,
    7.41652347601711302951e-18, 7.86011948066379507806e-18, 5.01924701589013345690e-18, 1.28356101842025260114e-17,
    6.45373619798303596417e-18, -1.26574737763839005287e-17, 1.18312064380543274242e-17, -2.85080700551080888331e-18,
    1.18570882228231530795e-18, 5.21134697311487109448e-18, -5.17251116476494998588e-18, 6.04522205358966847137e-19,
    -2.48271337361842270346e-18, 1.44203521232735297646e-18, 5.52615031218502744814e-19, -4.73028026126549049973e-19,
    -9.88901847257623991995e-19, 4.15312346514130044491e-18, 2.74519227592679434686e-18, -1.14181717836948617437e-17,
    2.39205356339999334941e-17, 6.59530266886320965321e-18, 1.12262101206957779577e-17, -1.78584803216323667526e-17,
    2.49245028344211684625e-17, -4.49592734605295517167e-17, 5.16720254821372674971e-17, 3.90178188170346527771e-17,
    -3.00183684133840421512e-18, 5.39387836557113985126e-18, 3.46782683859545166163e-17, 1.26776842828516089015e-17,
    1.26776842828516089015e-17, 3.46782683859545166163e-17, 5.39387836557113985126e-18, -3.00183684133840421512e-18,
    3.90178188170346527771e-17, 5.16720254821372674971e-17, -4.49592734605295517167e-17, 2.49245028344211684625e-17,
    -1.78584803216323667526e-17, 1.12262101206957779577e-17, 6.59530266886320965321e-18, 2.39205356339999334941e-17,
    -1.14181717836948617437e-17, 2.74519227592679434686e-18, 4.15312346514130044491e-18, -9.88901847257623991995e-19,
};
DEVICE_CONST double c_sr_cheb_u8[8] = {
    9.80785280403230430579e-01, 8.31469612302545235671e-01, 5.55570233019602177649e-01, 1.95090322016128275839e-01,
    -1.95090322016128275839e-01, -5.55570233019602177649e-01, -8.31469612302545235671e-01, -9.80785280403230430579e-01,
};
DEVICE_CONST double c_sr_T8[64] = {
    1.25000000000000000000e-01, 1.25000000000000000000e-01, 1.25000000000000000000e-01, 1.25000000000000000000e-01,
    1.25000000000000000000e-01, 1.25000000000000000000e-01, 1.25000000000000000000e-01, 1.25000000000000000000e-01,
    2.45196320100807607645e-01, 2.07867403075636308918e-01, 1.38892558254900544412e-01, 4.87725805040320689598e-02,
    -4.87725805040320689598e-02, -1.38892558254900544412e-01, -2.07867403075636308918e-01, -2.45196320100807607645e-01,
    2.30969883127821684621e-01, 9.56708580912724454448e-02, -9.56708580912724454448e-02, -2.30969883127821684621e-01,
    -2.30969883127821684621e-01, -9.56708580912724454448e-02, 9.56708580912724454448e-02, 2.30969883127821684621e-01,
    2.07867403075636308918e-01, -4.87725805040320689598e-02, -2.45196320100807607645e-01, -1.38892558254900544412e-01,
    1.38892558254900544412e-01, 2.45196320100807607645e-01, 4.87725805040320689598e-02, -2.07867403075636308918e-01,
    1.76776695296636893184e-01, -1.76776695296636893184e-01, -1.76776695296636893184e-01, 1.76776695296636893184e-01,
    1.76776695296636893184e-01, -1.76776695296636893184e-01, -1.76776695296636893184e-01, 1.76776695296636893184e-01,
    1.38892558254900544412e-01, -2.45196320100807607645e-01, 4.87725805040320689598e-02, 2.07867403075636308918e-01,
    -2.07867403075636308918e-01, -4.87725805040320689598e-02, 2.45196320100807607645e-01, -1.38892558254900544412e-01,
    9.56708580912724454448e-02, -2.30969883127821684621e-01, 2.30969883127821684621e-01, -9.56708580912724454448e-02,
    -9.56708580912724454448e-02, 2.30969883127821684621e-01, -2.30969883127821684621e-01, 9.56708580912724454448e-02,
    4.87725805040320689598e-02, -1.38892558254900544412e-01, 2.07867403075636308918e-01, -2.45196320100807607645e-01,
    2.45196320100807607645e-01, -2.07867403075636308918e-01, 1.38892558254900544412e-01, -4.87725805040320689598e-02,
};

__device__ static void sr_stieltjes_1d_asymp_node_dd(int n, sr_dd a, double *Z_out, double *W_out)
{
    sr_dd p_prev[96];
    sr_dd p_curr[96];
    sr_dd u_arr[96];
    sr_dd w_arr[96];
    sr_dd one = {1.0, 0.0};
    sr_dd two_a = {2.0 * a.hi, 2.0 * a.lo};

    for (int q = 0; q < 96; ++q) {
        sr_dd s = {c_sr_s_asymp_hi[q], c_sr_s_asymp_lo[q]};
        sr_dd ws = {c_sr_w_asymp_hi[q], c_sr_w_asymp_lo[q]};
        sr_dd u = sr_dd_mul(s, sr_dd_add(two_a, s));
        u_arr[q] = u;
        w_arr[q] = sr_dd_mul(ws, sr_dd_exp_neg(u));
        p_prev[q] = {0.0, 0.0};
        p_curr[q] = one;
    }

    sr_dd alpha[SR_RYS_MAX_ORDER];
    sr_dd off[SR_RYS_MAX_ORDER];
    sr_dd beta0 = {0.0, 0.0};
    sr_dd norm_prev = one;

    for (int k = 0; k < n; ++k) {
        sr_dd norm_curr = {0.0, 0.0};
        sr_dd u_dot = {0.0, 0.0};
        for (int q = 0; q < 96; ++q) {
            sr_dd p2 = sr_dd_mul(p_curr[q], p_curr[q]);
            sr_dd wp2 = sr_dd_mul(w_arr[q], p2);
            norm_curr = sr_dd_add(norm_curr, wp2);
            u_dot = sr_dd_add(u_dot, sr_dd_mul(wp2, u_arr[q]));
        }
        sr_dd ak = sr_dd_div(u_dot, norm_curr);
        sr_dd bk = sr_dd_div(norm_curr, norm_prev);
        alpha[k] = ak;
        if (k == 0) {
            beta0 = bk;
        } else {
            off[k - 1] = sr_dd_sqrt(bk);
        }
        if (k + 1 < n) {
            sr_dd bk_use = (k > 0) ? bk : sr_dd_make(0.0);
            for (int q = 0; q < 96; ++q) {
                sr_dd p_next = sr_dd_sub(sr_dd_mul(sr_dd_sub(u_arr[q], ak), p_curr[q]),
                                         sr_dd_mul(bk_use, p_prev[q]));
                p_prev[q] = p_curr[q];
                p_curr[q] = p_next;
            }
        }
        norm_prev = norm_curr;
    }

    sr_dd z2[SR_RYS_MAX_ORDER];
    sr_tql2_first_row_dd(n, alpha, off, z2);
    for (int i = 0; i < n; ++i) {
        sr_dd wt = sr_dd_mul(beta0, z2[i]);
        Z_out[i] = alpha[i].hi + alpha[i].lo;
        W_out[i] = wt.hi + wt.lo;
    }
}

struct SR_GridTaskSpan {
    int task_start[SR_RYS_MAX_ORDER + 2];
};

template <bool MIXED>
__global__ static void init_rsh_rys_2d_kernel(double *table_2d, RysTableDesc desc,
                                                SR_GridTaskSpan span, double ratio)
{
    setup_context();
    // One block per grid cell, one thread per Chebyshev node.
    int cell = blockIdx_x;
    int n = 1;
    while (n < SR_RYS_MAX_ORDER && cell >= span.task_start[n + 1]) {
        ++n;
    }
    const RysOrderDesc &ord = desc.ord[n];
    int local = cell - span.task_start[n];
    int is_ = local / ord.nt;
    int it = local - is_ * ord.nt;

    double t0 = it * ord.dtau;
    double t1 = (it + 1) * ord.dtau;
    double s0 = is_ * ord.dsig;
    double s1 = (is_ + 1) * ord.dsig;

    DECLARE_SHARED(double, Fr, [SR_RYS_MAX_ORDER][64]);
    DECLARE_SHARED(double, Fw, [SR_RYS_MAX_ORDER][64]);
    int node = threadIdx_x;
    int ia = node / 8;
    int ib = node % 8;
    double tau = 0.5 * (t1 - t0) * c_sr_cheb_u8[ia] + 0.5 * (t1 + t0);
    double sig = 0.5 * (s1 - s0) * c_sr_cheb_u8[ib] + 0.5 * (s1 + s0);
    sr_dd tau_dd = sr_dd_make(tau);
    sr_dd T_dd = sr_dd_div(sr_dd_mul(sr_dd_make(MIXED ? MIX_RYS_CT : SR_RYS_CT), tau_dd),
                           sr_dd_sub(sr_dd_make(1.0), tau_dd));
    sr_dd sig_dd = sr_dd_make(sig);
    sr_dd low_dd = sr_dd_mul(sig_dd, sig_dd);
    if (MIXED) {
        if (sig < .25) low_dd = sr_dd_make((8./3)*sig*sig);
        else if (sig > .75) low_dd = sr_dd_make(1. - (8./3)*(1.-sig)*(1.-sig));
        else low_dd = sr_dd_make((4.*sig - .5)/3.);
    }
    double rt_tmp[SR_RYS_MAX_ORDER], wt_tmp[SR_RYS_MAX_ORDER];
    rys_stieltjes_node_dd<MIXED>(n, T_dd, low_dd, rt_tmp, wt_tmp, ratio);
    for (int r = 0; r < n; ++r) {
        Fr[r][node] = rt_tmp[r];
        Fw[r][node] = wt_tmp[r];
    }
    __syncthreads();

    // The first n threads each fit one root-weight pair across all 64 nodes.
    int r = threadIdx_x;
    if (r >= n) return;

    // Exact integer Chebyshev-to-monomial matrix M7[k][j] = coeff of u^j in T_k(u)
    const int M7[8][8] = {
        { 1,   0,   0,    0,   0,    0,  0,  0},
        { 0,   1,   0,    0,   0,    0,  0,  0},
        {-1,   0,   2,    0,   0,    0,  0,  0},
        { 0,  -3,   0,    4,   0,    0,  0,  0},
        { 1,   0,  -8,    0,   8,    0,  0,  0},
        { 0,   5,   0,  -20,   0,   16,  0,  0},
        {-1,   0,  18,    0, -48,    0, 32,  0},
        { 0,  -7,   0,   56,   0, -112,  0, 64}
    };

    // Truncate the 2D Chebyshev expansion before converting to monomials.
    constexpr int degree = MIXED ? 9 : 7;
    constexpr int fp32_start = MIXED ? 6 : 5;
    sr_dd Gr[8][8];
    sr_dd Gw[8][8];
    for (int ia = 0; ia < 8; ++ia) {
        for (int kb = 0; kb < 8; ++kb) {
            sr_dd sr = sr_dd_make(0.0), sw = sr_dd_make(0.0);
            for (int ib = 0; ib < 8; ++ib) {
                sr_dd t_kb = sr_dd_make(c_sr_T8[kb * 8 + ib]);
                sr = sr_dd_add(sr, sr_dd_mul(t_kb, sr_dd_make(Fr[r][ia * 8 + ib])));
                sw = sr_dd_add(sw, sr_dd_mul(t_kb, sr_dd_make(Fw[r][ia * 8 + ib])));
            }
            Gr[ia][kb] = sr;
            Gw[ia][kb] = sw;
        }
    }
    sr_dd Cr[8][8];
    sr_dd Cw[8][8];
    for (int ka = 0; ka <= 7; ++ka) {
        for (int kb = 0; kb <= 7; ++kb) {
            if (ka + kb <= degree) {
                sr_dd cr = sr_dd_make(0.0), cw = sr_dd_make(0.0);
                for (int ia = 0; ia < 8; ++ia) {
                    sr_dd t_ka = sr_dd_make(c_sr_T8[ka * 8 + ia]);
                    cr = sr_dd_add(cr, sr_dd_mul(t_ka, Gr[ia][kb]));
                    cw = sr_dd_add(cw, sr_dd_mul(t_ka, Gw[ia][kb]));
                }
                Cr[ka][kb] = cr;
                Cw[ka][kb] = cw;
            } else {
                Cr[ka][kb] = sr_dd_make(0.0);
                Cw[ka][kb] = sr_dd_make(0.0);
            }
        }
    }
    // Project Chebyshev C -> reverse-Horner monomials H = M7^T * C * M7 in 106-bit sr_dd
    sr_dd Tr[8][8];
    sr_dd Tw[8][8];
    for (int ka = 0; ka <= 7; ++ka) {
        for (int jb = 0; jb <= min(7, degree - ka); ++jb) {
            sr_dd sr = sr_dd_make(0.0), sw = sr_dd_make(0.0);
            for (int kb = jb; kb <= min(7, degree - ka); ++kb) {
                int m = M7[kb][jb];
                if (m != 0) {
                    sr = sr_dd_add(sr, sr_dd_mul(Cr[ka][kb], sr_dd_make((double)m)));
                    sw = sr_dd_add(sw, sr_dd_mul(Cw[ka][kb], sr_dd_make((double)m)));
                }
            }
            Tr[ka][jb] = sr;
            Tw[ka][jb] = sw;
        }
    }
    size_t patch_idx = (size_t)ord.patch_base + ((size_t)r * ord.ns + is_) * ord.nt + it;
    double *out_patch = table_2d + patch_idx * (MIXED ? MIX_RYS_PATCH_DOUBLES : SR_RYS_PATCH_DOUBLES);
    float *out_f32 = (float *)out_patch;
    double *out_f64 = out_patch + (MIXED ? 28 : 22);
    int fi = 0;
    int di = 0;
    for (int ja = 7; ja >= 0; --ja) {
        for (int jb = min(7, degree - ja); jb >= 0; --jb) {
            sr_dd hr = sr_dd_make(0.0), hw = sr_dd_make(0.0);
            for (int ka = ja; ka <= min(7, degree - jb); ++ka) {
                int m = M7[ka][ja];
                if (m != 0) {
                    hr = sr_dd_add(hr, sr_dd_mul(Tr[ka][jb], sr_dd_make((double)m)));
                    hw = sr_dd_add(hw, sr_dd_mul(Tw[ka][jb], sr_dd_make((double)m)));
                }
            }
            if (ja + jb >= fp32_start) {
                out_f32[fi++] = (float)(hr.hi + hr.lo);
                out_f32[fi++] = (float)(hw.hi + hw.lo);
            } else {
                out_f64[di++] = hr.hi + hr.lo;
                out_f64[di++] = hw.hi + hw.lo;
            }
        }
    }
    if (!MIXED) out_f32[42] = out_f32[43] = 0.0f;
}

__global__ static void init_sr_rys_1d_asymp_kernel(double *table_asymp, RysTableDesc desc,
                                                 int first, int last)
{
    setup_context();
    int tid = global_x;
    int total_tasks = (last - first + 1) * SR_RYS_NA;
    if (tid >= total_tasks) return;

    int ord_idx = tid / SR_RYS_NA;
    int ia = tid - ord_idx * SR_RYS_NA;
    int n = ord_idx + first;
    int asymp_base = desc.ord[n].asymp_base;

    double a0 = ia * SR_RYS_DA;
    double a1 = (ia + 1) * SR_RYS_DA;

    double Fz[SR_RYS_MAX_ORDER][10];
    double Fw[SR_RYS_MAX_ORDER][10];
    double Z_tmp[SR_RYS_MAX_ORDER];
    double W_tmp[SR_RYS_MAX_ORDER];

    for (int j = 0; j < 10; ++j) {
        double a = 0.5 * (a1 - a0) * c_sr_cheb_u10[j] + 0.5 * (a1 + a0);
        sr_stieltjes_1d_asymp_node_dd(n, sr_dd_make(a), Z_tmp, W_tmp);
        for (int r = 0; r < n; ++r) {
            Fz[r][j] = Z_tmp[r];
            Fw[r][j] = W_tmp[r];
        }
    }

    for (int r = 0; r < n; ++r) {
        size_t bin = (asymp_base + r) * SR_RYS_NA + ia;
        fit_rys_pair(Fz[r], Fw[r], table_asymp + bin * SR_RYS_ASYMP_DOUBLES);
    }
}

extern "C" {

// An extended table copies the existing orders. Previously returned descriptors
// can still be used by other streams and by deferred integral evaluators.
int init_mixed_rys_table(RysTableDesc **device, const RysTableDesc *previous,
                         int first, int last, double ratio, cudaStream_t stream)
{
    if (first < 1 || first > last || last > RYS_MAX_ROOTS) return 1;
    RysTableDesc desc = {};
    SR_GridTaskSpan span = {};
    int patches = 0;
    for (int n = 1; n <= RYS_MAX_ROOTS; ++n) {
        RysOrderDesc &ord = desc.ord[n];
        ord.nt = n == 1 ? 100 : 88;
        ord.ns = n == 1 ? 256 : 224 + 24 * (n > 6 ? n-6 : 0);
        ord.dtau = MIX_RYS_CUT / (MIX_RYS_CUT + MIX_RYS_CT) / ord.nt;
        ord.inv_dtau = 1. / ord.dtau;
        ord.dsig = 1. / ord.ns;
        ord.patch_base = patches;
        if (n <= last) patches += n * ord.nt * ord.ns;
        span.task_start[n+1] = span.task_start[n];
        if (first <= n && n <= last) span.task_start[n+1] += ord.nt * ord.ns;
    }

    constexpr size_t offset = (sizeof(RysTableDesc) + 127) / 128 * 128;
    constexpr size_t patch_bytes = MIX_RYS_PATCH_DOUBLES * sizeof(double);
    char *buf = nullptr;
    cudaError_t err = cudaMalloc((void **)&buf, offset + patches * patch_bytes);
    if (err != cudaSuccess) return 1;
    double *data = reinterpret_cast<double *>(buf + offset);
    desc.table_2d = data;
    if (first > 1) {
        err = cudaMemcpyAsync(data, reinterpret_cast<const char *>(previous) + offset,
                              desc.ord[first].patch_base * patch_bytes, cudaMemcpyDeviceToDevice, stream);
    }
    if (err == cudaSuccess) {
        auto grid = make_grid(span.task_start[last+1]);
        auto block = make_block(64);
        LAUNCH_KERNEL(init_rsh_rys_2d_kernel<true>, grid, block, 0, stream, data, desc, span, ratio);
        err = cudaGetLastError();
    }
    if (err == cudaSuccess) {
        err = cudaMemcpyAsync(buf, &desc, sizeof(desc), cudaMemcpyHostToDevice, stream);
    }
    if (err == cudaSuccess) err = cudaStreamSynchronize(stream);
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA Error initializing mixed Rys table: %s\n", cudaGetErrorString(err));
        cudaFree(buf);
        return 1;
    }
    *device = reinterpret_cast<RysTableDesc *>(buf);
    return 0;
}

void free_mixed_rys_table(RysTableDesc *device)
{
    cudaFree(device);
}

int init_sr_rys_table(RysTableDesc *out, RysTableDesc **device, int first, int last,
                      cudaStream_t stream)
{
    if (first < 1 || first > last || last > SR_RYS_MAX_ORDER) return 1;

    // Fixed offsets keep previously published descriptors valid as orders are added.
    RysTableDesc desc = *out;
    SR_GridTaskSpan span = {};
    int patch_cursor = 0;
    int asymp_slice_cursor = 0;

    for (int n = 1; n <= SR_RYS_MAX_ORDER; ++n) {
        RysOrderDesc &ord = desc.ord[n];
        ord.tcut = 35.0 + 5.0 * n;
        double tau_max = ord.tcut / (ord.tcut + SR_RYS_CT);
        ord.nt = (int)ceil(tau_max / 0.0110);
        if (ord.nt < 48) ord.nt = 48;
        ord.dtau = tau_max / ord.nt;
        ord.inv_dtau = ord.nt / tau_max;

        // Higher orders need finer sigma spacing near the large-T transition.
        ord.ns = n >= 5 ? 46 : 40;
        ord.dsig = 1.0 / ord.ns;
        ord.inv_dsig = ord.ns;

        ord.patch_base = patch_cursor;
        ord.asymp_base = asymp_slice_cursor;
        patch_cursor += n * ord.ns * ord.nt;
        asymp_slice_cursor += n;
        span.task_start[n + 1] = span.task_start[n];
        if (first <= n && n <= last) span.task_start[n + 1] += ord.ns * ord.nt;
    }

    // Align table_asymp start to 16 doubles (128 bytes) so every 128B asymptotic bin fits in 1 cache line
    size_t doubles_2d = ((size_t)patch_cursor * SR_RYS_PATCH_DOUBLES + 15) & ~(size_t)15;
    size_t doubles_asymp = (size_t)asymp_slice_cursor * SR_RYS_NA * SR_RYS_ASYMP_DOUBLES;
    size_t total_doubles = doubles_2d + doubles_asymp;

    double *buf = const_cast<double *>(desc.table_2d);
    cudaError_t err;
    if (!buf) {
        err = cudaMalloc((void **)&buf, total_doubles * sizeof(double) + sizeof(RysTableDesc));
        if (err != cudaSuccess) {
            fprintf(stderr, "CUDA Error allocating SR Rys table: %s\n", cudaGetErrorString(err));
            return 1;
        }
    }
    desc.table_2d = buf;
    desc.table_asymp = buf + doubles_2d;

    int total_2d_tasks = span.task_start[SR_RYS_MAX_ORDER + 1];
    auto grid2d = make_grid(total_2d_tasks);
    auto blk2d = make_block(64);
    LAUNCH_KERNEL(init_rsh_rys_2d_kernel<false>, grid2d, blk2d, 0, stream, buf, desc, span, 0.);
    auto grid1d = make_grid(((last - first + 1) * SR_RYS_NA + 63) / 64);
    auto blk1d = make_block(64);
    LAUNCH_KERNEL(init_sr_rys_1d_asymp_kernel, grid1d, blk1d, 0, stream,
                  buf + doubles_2d, desc, first, last);
    err = cudaGetLastError();
    // Grid metadata and offsets are immutable while later orders are appended.
    auto metadata = reinterpret_cast<RysTableDesc *>(buf + total_doubles);
    if (err == cudaSuccess && !out->table_2d) {
        err = cudaMemcpyAsync(metadata, &desc, sizeof(desc), cudaMemcpyHostToDevice, stream);
    }
    // Publish the table only after both kernels finish, so other streams can use it.
    if (err == cudaSuccess) err = cudaStreamSynchronize(stream);
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA Error initializing SR Rys table: %s\n", cudaGetErrorString(err));
        if (!out->table_2d) cudaFree(buf);
        return 1;
    }
    if (!out->table_2d) *out = desc;
    *device = metadata;
    return 0;
}

__global__ static void test_eval_sr_rys_kernel(int n, int M, RysDesc desc,
                                               const double *T_in, const double *low_in,
                                               double *r_out, double *w_out, int *n_used_out)
{
    setup_context();
    int idx = global_x;
    if (idx >= M) return;
    double T = T_in[idx];
    double low = low_in[idx];
    double oml2 = (1.0 - low) * (1.0 + low);
    // At low = 0 use the Coulomb limit. At low = 1 the interval is empty.
    if (low == 1.0) {
        n_used_out[idx] = 0;
        return;
    }
    double omega = low == 0.0 ? 0.0 : 1.0;
    double theta = low == 0.0 ? 1.0 : (omega * omega) * oml2 / (low * low);
    double rr = (T / oml2) / theta;
    double rw_loc[2 * SR_RYS_MAX_ORDER];
    int n_used = sr_rys_roots_coop<false>(n, theta, rr, omega, *desc.sr, rw_loc, 1, 0, 1, 1.0);
    n_used_out[idx] = n_used;
    for (int k = 0; k < n_used; ++k) {
        r_out[idx * (2 * n) + k] = rw_loc[2 * k];
        w_out[idx * (2 * n) + k] = rw_loc[2 * k + 1];
    }
}

int eval_sr_rys_test(const RysDesc *desc, int n, int M,
                         const double *h_T, const double *h_low,
                         double *h_r, double *h_w, int *h_n_used)
{
    double *d_T = nullptr, *d_low = nullptr, *d_r = nullptr, *d_w = nullptr;
    int *d_nu = nullptr;
    cudaMalloc((void **)&d_T, M * sizeof(double));
    cudaMalloc((void **)&d_low, M * sizeof(double));
    cudaMalloc((void **)&d_r, (size_t)M * 2 * n * sizeof(double));
    cudaMalloc((void **)&d_w, (size_t)M * 2 * n * sizeof(double));
    cudaMalloc((void **)&d_nu, M * sizeof(int));
    cudaMemcpy(d_T, h_T, M * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(d_low, h_low, M * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemset(d_r, 0, (size_t)M * 2 * n * sizeof(double));
    cudaMemset(d_w, 0, (size_t)M * 2 * n * sizeof(double));
    auto grid = make_grid((M + 127) / 128);
    auto blk = make_block(128);
    LAUNCH_KERNEL(test_eval_sr_rys_kernel, grid, blk, 0, 0,
                  n, M, *desc, d_T, d_low, d_r, d_w, d_nu);
    cudaMemcpy(h_r, d_r, (size_t)M * 2 * n * sizeof(double), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_w, d_w, (size_t)M * 2 * n * sizeof(double), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_n_used, d_nu, M * sizeof(int), cudaMemcpyDeviceToHost);
    cudaFree(d_T); cudaFree(d_low); cudaFree(d_r); cudaFree(d_w); cudaFree(d_nu);
    return (int)cudaGetLastError();
}

} // extern "C"
