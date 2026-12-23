# SR int3c2e screening and radial-cutoff

## Purpose: control the sum, not just each integral

A periodic three-center tensor contains two translation sums, schematically

$$
J_{ijP}=\sum_{\mathbf L,\mathbf M}
(i_{\mathbf0}j_{\mathbf L}|P_{\mathbf M})_{\rm SR}.
$$

An accurate estimate for one term does not by itself control the sum of many
omitted terms. Conversely, a tighter pointwise estimate can save integrals while
**increasing** the final error if its screening threshold is not recalibrated.
This study separates three questions:

1. **Integral model:** how do overlap, angular momentum and the SR interaction
   determine the size of one term?
2. **Lattice allowance:** how many omitted tails accumulate in one output?
3. **Filter:** how can the same model be evaluated cheaply inside the image loop?

The selected candidate is a cached angular/radial model with a leading
conditional-tail allowance and a per-bra-image cutoff. This is now the default for Gamma SR tensor
integrals, with a 5x internal budget. The global image radius and overlap lists
are unchanged; non-Gamma/Coulomb calls and direct contractions retain their
existing screening. The candidates below describe the study, not selectable
production modes. The formulas below are estimates unless explicitly stated
otherwise; continuum tails do not certify discrete-lattice errors.

## 1. Physical structure of an SR three-center integral

For positive primitive exponents `a`, `b`, `c`, define

$$
p=a+b,\quad \mu=ab/p,\quad P=(aA+bB)/p,\quad
d=|A-B|,\quad R=|P-C|,
$$

$$
\rho=(1/p+1/c)^{-1},\qquad
\theta=(1/p+1/c+1/\omega^2)^{-1}.
$$

The Gaussian product theorem gives
`exp(-a|r-A|^2-b|r-B|^2) = exp(-mu*d^2) exp(-p|r-P|^2)`.
Thus `exp(-mu*d^2)` measures orbital overlap. The smaller exponent `theta`
combines the two charge-distribution widths with the SR interaction length
`1/|omega|`. Their joint decay `exp(-mu*d^2-theta*R^2)` must be preserved:
separately maximizing the two factors loses the correlation between the two
lattice translations.

For primitive sss functions, the radial dependence is known exactly:

$$
I_{sss}=Qe^{-\mu d^2}H(R),\qquad
H(R)=\frac{\operatorname{erfc}(\sqrt\theta R)
              -\operatorname{erfc}(\sqrt\rho R)}{R}
=\frac{2}{\sqrt\pi}\int_{\sqrt\theta}^{\sqrt\rho}e^{-t^2R^2}\,dt.
$$

Here `Q` includes signed coefficients, normalization and `(pi^2/(pc))^(3/2)`.
The interval is the full Coulomb interaction minus its long-range part.
Writing `Delta=sqrt(rho)-sqrt(theta)` makes its meaning clear:

$$
H(0)=\frac{2\Delta}{\sqrt\pi},\qquad
H(R)\sim\frac{e^{-\theta R^2}}{\sqrt{\pi\theta}R^2}
\quad(R\to\infty).
$$

`Delta` is therefore a physical radial normalization, not a fitted safety factor.
The far-field `1/R^2` comes from the erfc tail together with the Coulomb `1/R`.

## 2. Baseline: cached angular growth and Gaussian decay

Master uses the inexpensive model

$$
\widehat I_{\rm old}=K_{\rm old}A_{\rm old}
 e^{-\mu d^2-\theta R^2},\qquad
R_{\rm old}^2=\frac{|\log\epsilon_0-\log K_{\rm old}|}{\theta}.
$$

In analytical constants, its prefactor is approximately

$$
K_{\rm old}\simeq |c_i c_j c_k|
\left(\frac{\pi^2}{pc}\right)^{3/2}
\sqrt{\frac{e}{|\omega|}}\left(\frac{2p}{\pi}\right)^{1/4}.
$$

The implementation retains `1.717 ~ log(pi^(3/2))` and `0.6366 ~ 2/pi`;
the displayed expression is not a literal replacement of those constants.
`R_old` is an angular-evaluation seed, not the actual image distance or global
image cutoff. There is no explicit radial denominator in the image predicate.

Let `L=l_i+l_j`. The shared cached angular heuristic is

$$
u_i(r)=d_{\rm ref}/2+\frac{\omega^2}{\omega^2+p}r,\qquad
u_k(r)=\frac{\omega^2}{\omega^2+c}r,
$$

$$
A_{\rm old}(r)=\max(1,u_i(r)^2+L/(2p))^{L/2}
               \max(1,u_k(r)^2+l_k/(2c))^{l_k/2}.
$$

Cartesian angular factors are polynomial moments of displaced Gaussians:
the `u` terms represent displacement, and the inverse-exponent terms represent
Gaussian width. Freezing this slow polynomial variation near a boundary leaves
only the fast exponential decay in the image loop. The floors and merged bra
angular momentum are heuristics, not exact moment bounds.

The legacy threshold is `epsilon0 = cell.precision/S0`, where

$$
S_0=\frac{2\pi R_g(2l_{\rm AO,*}+l_{\rm aux,*}+1)}{V\theta_*}
 +4\pi(R_g/V^{1/3}+1)^2.
$$

`R_g` is the global image radius and `V` the cell volume in this Gamma-point
discussion. The starred exponents/angular momenta come from `most_diffuse_pgto`:
it selects a representative by estimated spatial extent, including coefficient
and angular dependence, not simply the smallest exponent or largest `l`.
`theta_*=(1/(2*a_*)+1/c_*+1/omega^2)^(-1)`. This is a continuum-tail plus
surface allowance.
The new candidates test whether it adequately represents **multiple conditional
boundaries** after changing the local radial model.

## 3. Pointwise candidates: improve the radial physics

### Rational radial interpolation

Match the exact sss origin and far-field limits with

$$
\widehat H(R)=\frac{2\Delta}{\sqrt\pi}
 \frac{e^{-\theta R^2}}{1+\gamma R^2},\qquad
\gamma=2\sqrt\theta\Delta.
$$

The numerator restores the finite value at the origin; the denominator recovers
`1/R^2` without a singular near-field expression. The common candidate becomes

$$
\widehat I=sK A\frac{e^{-\mu d^2-\theta R^2}}{1+\gamma R^2},\qquad
K=|c_i c_j c_k|N(l_i)N(l_j)N(l_k)
 \left(\frac{\pi^2}{pc}\right)^{3/2}\frac{2\Delta}{\sqrt\pi}.
$$

The coefficients are radial coefficients before s/p kernel scaling;
`N(0)=1/sqrt(4*pi)`, `N(1)=sqrt(3/(4*pi))`, `N(l>=2)=1` in this convention.
`s=3` is the tested estimator cushion. Matching two limits does not make this
interpolation an upper bound at intermediate distances or for higher angular
momenta. It removes some conservatism that the baseline supplied implicitly.

### Direct angular candidate: follow the actual geometry

The direct control evaluates a displacement/width model at every image:

$$
A_{\rm direct}=\left[(bd/p+\theta R/p)^2+l_i/(2p)\right]^{l_i/2}
 \left[(ad/p+\theta R/p)^2+l_j/(2p)\right]^{l_j/2}
 \left[(\theta R/c)^2+l_k/(2c)\right]^{l_k/2}.
$$

Zero powers are omitted. This probes whether following angular growth improves
the estimate, but costs square roots/logarithms in the image loop. It is not
simply an uncached version of `A_old`: the angular formulas differ.

### Four cached-angular candidates: keep image filtering cheap

All four use `A = A_old(R_A)`, the same rational radial model and the same
reference bra distance. Only the setup radius changes:

| Candidate | Radius used for the angular factor | Purpose |
|---|---|---|
| `threshold` | `R_A = R_old` | Retain the baseline's threshold-dependent seed; isolate the radial/prefactor change. |
| `fixed` | `R_A = 6/sqrt(theta)` | Use a dimensionless decay scale, `theta*R_A^2=36`, independent of the threshold. |
| `refine1` | One update below, starting at `R_old` | Let the complete candidate adjust the angular-evaluation radius. |
| `refine2` | Two such updates | Test whether a second cheap setup correction is worthwhile. |

The update is

$$
R_{n+1}^2=\frac{\left[\log(sK/\epsilon_0)+\log A_{\rm old}(R_n)
 -\mu d_{\rm ref}^2-\log(1+\gamma R_n^2)\right]_+}{\theta}.
$$

Here `[z]_+=max(0,z)`. These are fixed-point guesses for caching the polynomial, not certified roots
or rejecting bounds. None repairs an incorrectly counted lattice tail. In
particular, `A=1` for sss at every radius: observed sss failures ruled out
"increase the angular radius" as a complete explanation or fix.

### Auxiliary-contraction candidate: repair amplitude, not image multiplicity

A single diffuse primitive need not represent a contracted auxiliary shell's
amplitude. For an auxiliary s shell with `c0=min(c_v)`, use

$$
c_{\rm eff}=\sum_v|c_{kv}|(c_0/c_v)^{3/2}\frac{\Delta_v}{\Delta_0},
$$

and replace the representative exponent/coefficient by `c0, c_eff`. The volume
ratio accounts for each primitive's charge extent; `Delta_v/Delta_0` accounts
for its SR radial normalization. Absolute coefficients avoid assuming
cancellation. For exact primitive sss radial functions, the diffuse envelope
and triangle inequality justify this construction. Its use with the rational
interpolation and higher-l bra functions remains approximate.

This is not a universal fitted multiplier. Orbital reconstruction is handled
separately by `G` below. Correcting auxiliary amplitude helped distinguish
normalization errors from the remaining **sum over bra images**; it did not by
itself fix final lattice-sum errors.

## 4. Lattice candidates: count conditional tails

Fix one shell triplet and write

$$
C=sKA_{\rm cached},\qquad C_j=C e^{-\mu d_j^2},\qquad
f_j(r)=\frac{C_j e^{-\theta r^2}}{1+\gamma r^2}.
$$

For threshold `epsilon`, let `R_j(epsilon)` solve `f_j(R_j)=epsilon` when
`C_j>epsilon`, and set it to zero otherwise. Each retained bra image `j` defines
an auxiliary-image boundary. Even if every single boundary is harmless, their
omitted contributions can add to an unacceptable output error.

### Counting controls: how many bra images matter?

The historical component-level pilots kept the old threshold `epsilon0` and
tried the following extra allowances (`j` ranges over overlap-retained images):

| Candidate | Threshold | Idea and limitation |
|---|---|---|
| Raw/active count | `epsilon0/max(1,N)` | Count all retained rows, or only rows with `C_j>epsilon0`; simple but ignores unequal tail sizes. |
| Gaussian effective count | `epsilon0/max(1,sum_j w_j)`, `w_j=exp(-mu*d_j^2)` | Weight by overlap; inexpensive, but boundary errors are not proportional to peak amplitudes. |
| Gaussian budget partition | `epsilon_j=epsilon0*w_j/sum_j w_j` | Allocate a fixed budget to each row instead of using one effective count; introduces row-dependent thresholds. |

**Why overlap weights can fail:** after a row reaches its own boundary,
`f_j(R_j)=epsilon`. Its tail is controlled by the boundary radius and shell
volume, not by another factor `exp(-mu*d_j^2)`. A smaller peak mainly moves the
boundary inward; multiplying its boundary error by the peak weight again can
under-count many contributing rows. The Gaussian count was therefore a useful
cheap control, not the selected allowance.

### Conditional leading tails: count boundaries rather than peaks

At large radius, a Gaussian decays over thickness approximately
`1/(2*theta*R_j)`. Multiplying this thickness by the boundary area and lattice
point density gives

$$
\frac{4\pi R_j^2}{V}\frac{1}{2\theta R_j}
=\frac{2\pi R_j}{V\theta}\equiv t_j,\qquad
E_j\approx\epsilon t_j.
$$

The rational denominator varies slowly in this far-field argument. Thus
`T(epsilon)=sum_j t_j(epsilon)` estimates the multiplicity of the **double**
lattice sum. It is task-local but needs no dense orbital-pair threshold table.

Several conservative intermediate candidates retained `S0`. With
`T0=T(epsilon0)` and `U0=sum_active[t_j+4*pi*(R_j/V^(1/3)+1)^2]`, they used:

| Candidate | Threshold in the component pilot | Why introduce it? |
|---|---|---|
| Capped conditional tail | `min(epsilon0, tau/max(1,T0))` | Test explicit bra-boundary counting without loosening the old gate; effectively retain `max(S0,1,T0)`. |
| Old allowance plus tail | `tau/(S0+T0)` | Preserve the existing allowance and add the missing conditional tails; potentially double-counts conservatism. |
| Conditional tail plus surface | `min(epsilon0, tau/max(1,U0))` | Include a discrete-boundary proxy for every active row instead of only one global surface. |

The pilots also recomputed these radii once at the revised threshold, and
partitioned `epsilon0` using weights `max(1,t_j+surface_j)`. These were diagnostic
controls, not full-crystal-qualified API modes. Their purpose was to locate the
missing accumulation mechanism before removing the old allowance.

### Leading T alone: the selected inexpensive allowance

Remove the old threshold cap and use

$$
\epsilon=\frac{\tau_{\rm native}}{T(\epsilon_0)},\qquad
\tau_{\rm native}=\frac{m\tau}{G},\qquad
G=\max(1,2g_{\rm AO}^2g_{\rm aux}).
$$

Each `g` is the maximum absolute column sum of the reconstruction matrix; the
factor two covers transpose accumulation. `tau` is the minimum requested cell
and auxiliary precision. `G` transports a native-tensor error allowance through
linear reconstruction; it is not a fitted orbital normalization correction.

The old `epsilon0` **only seeds the radii used in T**: `S0` is neither multiplied
in again nor used to cap the new threshold. `T` is evaluated once, not iterated
to self-consistency. If it is zero, the code sets the threshold above the task
peak. Both this case and wholly subthreshold rows expose a limitation of a
boundary-only approximation: a zero boundary radius does not imply zero tail
mass. The next candidate tests that limitation explicitly.

### Self-consistent continuum envelope: include whole discarded rows

For each row, bound the denominator outside its boundary by its boundary value:

$$
B_j(\epsilon)=\frac{4\pi C_j}{V(1+\gamma R_j^2)}
 \int_{R_j}^{\infty}r^2e^{-\theta r^2}\,dr,
$$

$$
\int_R^{\infty}r^2e^{-\theta r^2}\,dr
=\frac{R e^{-\theta R^2}}{2\theta}
 +\frac{\sqrt\pi\,\operatorname{erfc}(\sqrt\theta R)}{4\theta^{3/2}}.
$$

Choose a threshold satisfying `sum_j B_j(epsilon) <= tau_native`, recomputing
`R_j` at the same threshold. This retains the Gaussian-tail correction and gives
a nonzero contribution at `R_j=0`, including wholly discarded rows. The code
brackets the budget solution; a large-argument erfc upper estimate avoids
numerical overflow. This is an upper estimate for the **continuum cached model**,
not for angular errors, the discrete lattice, or earlier screening omissions.
It is the `envelope` control, rather than an extra factor multiplying leading T.

## 5. Budget scale and fast cutoff: two different changes

### 1x, 3x and 5x internal budgets

The multiplier `m` in `tau_native=m*tau/G` spends more of the observed accuracy
headroom. It is independent of the estimator cushion `s=3`: increasing `s`
retains more integrals at a fixed threshold, whereas increasing `m` loosens the
threshold. Neither `cell.precision` nor the final acceptance limit changes.
A 5x budget is an empirical setting, not permission for a final error of `5*tau`.
Signed lattice sums and reconstruction can also make measured error nonmonotonic
as the threshold changes.

### Per-bra cutoff: preserve the model while removing per-image logarithms

For the final task threshold, form `b_j=log(C_j)-log(epsilon)` and solve

$$
F(x)=\theta x+\log(1+\gamma x)=b_j,\qquad x=R_{j,\rm cut}^2.
$$

`F'(x)=theta+gamma/(1+gamma*x)>0`, so the radial model crosses a threshold only
once. A bracket starts at `0 <= x <= b_j/theta` for `b_j>=0`. The safeguarded
solver returns an upper cutoff with numerical padding, never an unconverged
lower Newton estimate. This final rejecting cutoff is distinct from both the
angular radius `R_A` and the leading-T seed radii.

The inner loop then uses `keep = !(r2 > row_cutoff2)`. The cutoff persists across
image-pool refills, and wholly rejected bra rows can be skipped. Only a cutoff
and an image index are added per task. This is a computational reformulation,
not a new radial approximation: freezing `log(1+gamma*R^2)` at a guessed radius
was considered but **not used**. Padding is numerically tested, not formally
certified floating-point arithmetic.

## 6. Candidate map and evidence

The four principal crystal schemes can now be read as combinations:

| Scheme | Local model | Lattice threshold | Question answered |
|---|---|---|---|
| Legacy | `K_old*A_old(R_old)*exp(-mu*d^2-theta*R^2)` | `epsilon0` | Existing inexpensive baseline. |
| Fixed-cache control | Rational model, `R_A=6/sqrt(theta)`, auxiliary-s allowance | `epsilon0` | Does the improved local model suffice without a new sum allowance? No. |
| Leading T | Same fixed-cache model | `tau_native/T(epsilon0)` | Can explicit bra-boundary counting control accumulation cheaply? |
| Continuum envelope | Same fixed-cache model | Solve `sum_j B_j(epsilon)<=tau_native` | Do self-consistency and wholly discarded rows matter? |

In the study, `leading_radius` used the root-based filter and `leading` the
exact per-image logarithm. The angular controls were `threshold`, `fixed`,
`refine1`, `refine2`, and `direct`. These selectors and all profiling modes have
been removed from production: normal `sr_aux_e2`/`int3c2e_evaluator` calls use
the selected Gamma SR algorithm automatically. The 3x estimator cushion and 5x
tail budget are fixed implementation constants, not user-facing controls.

The important observations are conceptual: auxiliary amplitude correction did
not repair bra-image multiplicity; increasing an angular radius cannot repair
sss failures; and a final-radius solve removes image-loop logarithms without
changing the intended estimator. These explain why the selected combination is
**fixed cached A + auxiliary-s allowance + reconstruction-aware leading T +
per-bra radial cutoff**, rather than merely a larger angular guess.

Validation uses the maximum error in the fully reconstructed lattice-summed
three-center tensor, plus reference convergence uncertainty, compared with the
original `tau`. References use tighter legacy GPU calculations and enlarged
image domains. The 5x configuration passed 71/71 qualified Gamma MOLOPT-UZH
TZVP/Weigend settings over `omega=0.1,0.2,0.3` and `tau=1e-7,1e-9,1e-11`, with a
worst ratio of 0.843. One planned reference (primitive MgO, `omega=0.1`,
`tau=1e-11`) is incomplete. Eighteen selected 1x/3x fast-versus-exact comparisons
had identical survivors and zero measured tensor difference. This is not a
universal bound, non-Gamma qualification, or SCF-energy validation; nor has an
overall speedup over master been established.
