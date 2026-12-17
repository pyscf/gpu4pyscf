# Mixed-range Rys quadrature

Each CUDA launch uses one $n$-root quadrature. Python selects a full-range
(FR), long-range (LR), short-range (SR), or mixed table through `RysDesc`.
FR and LR share the regular table. The direct mixed rule covers
$0.2\le\beta/\alpha\le7$ for nonzero coefficients of the same sign.

Only `_VHFOpt.get_k` splits unsupported mixed operators into two calls
using $\alpha\,\mathrm{FR}+(\beta-\alpha)\,\mathrm{LR}$. It also uses this
decomposition for mixed operators when high angular momentum requires CPU
integrals. Direct derivative kernels and DF `mix_inside_kernel` raise
`ValueError` for unsupported mixed ratios.

The default DF mode `mix_outside_kernel` supports arbitrary ratios by
combining separately fitted exchange matrices.
The two modes generally differ because fitting involves a metric inverse.

## Operator and moments

Let $\alpha$ and $\beta$ be `sr_factor` and `lr_factor`. For a primitive
pair with reduced exponent $\theta$ and separation $R$, define

$$
V(r)=\frac{\alpha\,\mathrm{erfc}(|\omega|r)+\beta\,\mathrm{erf}(|\omega|r)}{r},
\qquad x=\theta R^2,\qquad a=\frac{|\omega|}{\sqrt{\omega^2+\theta}}.
$$

Here $a$ is `low` in the [SR algorithm](sr_rys_roots.md). The target moments are

$$
M_k=\beta\int_0^a u^{2k}e^{-xu^2}\,du+
    \alpha\int_a^1 u^{2k}e^{-xu^2}\,du
   =\sum_{i=1}^n w_i r_i^k,\qquad 0\le k<2n.
$$

The Rys roots $r_i$ are squared abscissae. The order remains
$n=\lfloor(\sum_i l_i+d)/2\rfloor+1$ for derivative order $d$.

- Equal factors give scaled full-range Coulomb. A zero factor selects the
  other component. At $a=0$ only SR remains, and at $a=1$ only LR remains.
- For nonzero factors of the same sign, divide both by
  $c=\mathrm{sign}(\alpha)\max(|\alpha|,|\beta|)$ and multiply the final
  weights by $c$. The normalized coefficients $A=\alpha/c$ and $B=\beta/c$
  are positive. Only the ratio $\rho=B/A$ changes the table. The value of
  $\omega$ enters the lookup through $a$.
- Opposite signs give a signed measure. The positive-measure recurrence
  below can break down. The mixed table excludes these coefficients.

## Generating a rule at one table node

For $0\le x\le100$, apply the same 52-point Gauss–Legendre rule
$(v_j,q_j)$ on $[0,1]$ to each panel. Combine the samples before
constructing the recurrence.

| Panel | $u_j$ | Discrete mass $m_j$ |
|---|---|---|
| LR | $a v_j$ | $B a q_j \exp(-x u_j^2)$ |
| SR | $a+(1-a)v_j$ | $A(1-a)q_j \exp(-x u_j^2)$ |

Use $z_j=u_j^2$, $P_{-1}=0$, $P_0=1$ and $b_0=0$. For $k=0,\ldots,n-1$,
evaluate the monic Stieltjes recurrence on these 104 samples.

$$
h_k=\sum_j m_j P_k(z_j)^2,\quad
d_k=\frac{\sum_j m_j z_j P_k(z_j)^2}{h_k},\quad
b_k=\frac{h_k}{h_{k-1}}\quad(k>0),
$$

$$
P_{k+1}(z_j)=(z_j-d_k)P_k(z_j)-b_kP_{k-1}(z_j).
$$

The Jacobi matrix has diagonal $d_0,\ldots,d_{n-1}$ and off-diagonal
$\sqrt{b_1},\ldots,\sqrt{b_{n-1}}$. The tridiagonal QL routine
`sr_tql2_first_row_dd` gives sorted eigenvalues $r_i$ and squared
first-row eigenvector entries $Q_{0i}^2$. Set $w_i=h_0 Q_{0i}^2$.
Only two polynomial vectors are needed. Explicit power moments and a
Hankel matrix are unnecessary.

## Interpolating the finite interval

The SR coordinate $T=(1-a^2)x$ loses information at $a=1$. There all
$x$ map to $T=0$, yet the LR moments still vary with $x$. Also, factoring
out $e^{-a^2x}$ or applying the SR cutoff to the whole mixture can discard
a substantial LR contribution.

The grid uses $\tau=x/(x+36)$ and a coordinate $s$ that gives
smaller steps near both ends of the $a$ interval.

$$
a(s)=\begin{cases}
8s^2/3 & 0\le s<1/4,\\
(4s-1/2)/3 & 1/4\le s\le3/4,\\
1-8(1-s)^2/3 & 3/4<s\le1.
\end{cases}
$$

For lookup, use $s=\sqrt{3a/8}$ below $a=1/6$,
$s=(3a+1/2)/4$ in the middle and $s=1-\sqrt{3(1-a)/8}$ above $a=5/6$.
Both joins lie on cell boundaries.

| Orders | Uniform cells in $\tau\in[0,100/136]$ | Uniform cells in $s\in[0,1]$ | Chebyshev nodes per cell |
|---|---:|---:|---:|
| 1 | 100 | 256 | $8\times8$ |
| 2 | 84 | 208 | $8\times8$ |
| 3–5 | 80 | 208 | $8\times8$ |
| 6–10 | 80 | $224+24(n-6)$ | $8\times8$ |

A tensor product cosine transform fits each sorted root and weight.
Retain the 49 terms with $i,j\le7$ and $i+j\le9$. Convert the fit to
monomials and store the 21 coefficient pairs with $i+j<6$ in FP64 and
the remaining 28 in FP32. Each patch occupies 560 bytes per root.
The coefficient tables occupy 196.4 MiB through order 6 and 614.1 MiB
through order 10.

## Large $x$

For $x>100$, take $h=10/\sqrt{x}$ and substitute $u=hv$. The Gaussian
becomes $\exp(-100v^2)$. Truncate at $v=1$, set $a'=\min(a/h,1)$ and use
the edge of the same 2D table at $x=100$ and $a'$.
If $(r_i',w_i')$ is the normalized rule, return

$$r_i=h^2r_i',\qquad w_i=c h w_i'.$$

At $a'=1$ the retained interval is entirely LR. For normalized coefficients
the absolute truncation error for $k\le19$ is at most

$$
\int_h^\infty u^{2k}e^{-xu^2}\,du
\le h^{2k+1}\frac{e^{-100}}{2(100-k)}.
$$

This follows by setting $y=v^2-1$ and using $(1+y)^{k-1/2}\le e^{ky}$.

## Table lifetime

Each GPU caches one mixed table for the current ratio. Changing only
$\omega$ or the overall scale reuses it. Increasing the maximum order
copies the old orders and generates the missing ones. Changing the ratio
builds a new table. Python keeps the previous allocation alive until its
last launch descriptor is released.

## Earlier interpolation experiments

The results below describe the original tensor-product fit and separate
1D tail, including the earlier grid sizes and timings. The current
49-term fit uses the grid above.

The standalone CUDA probe used the GL52 constants, double-double arithmetic
and QL routine from `gpu4pyscf/lib/rys/rys_generator.cuh` at `27d39186`.
An independent CPU reference used long-double Boys functions
$F_k(x)=\int_0^1 t^{2k}e^{-xt^2}\,dt$ and

$$ M_k/c=A F_k(x)+(B-A)a^{2k+1} F_k(a^2x). $$

The reference used a positive series for $x\le k+1$ and upward recurrence
from the error function otherwise. Errors below are maximum **absolute
errors in normalized moments** through $2n-1$. They do not bound relative
errors in tiny weights or errors in contracted integrals.

| Experiment | Largest observed error |
|---|---:|
| Direct two-panel GL52, orders 1–10, 71,390 cases with $x\le100$ | $8.1\times10^{-17}$ |
| Raw mixed roots and weights on the SR grid, total degree 7, $n=10,\ \rho=2$ | $2.3\times10^{-5}$ |
| Proposed 2D grid, orders 1–10, 11 ratios | $1.15\times10^{-15}$ |
| Proposed 1D tail, same orders and ratios | $4.88\times10^{-17}$ |

The direct sweep sampled both endpoints, points within $10^{-12}$ of
them, and 11 ratios from $10^{-12}$ to $10^{12}$. All direct roots were
ordered and in $(0,1)$ with positive weights. At $x=10^6$, applying
two-panel GL52 on the original interval missed the narrow Gaussian peak
by up to $1.37\times10^{-4}$ in $M_0/c$. Rescaling reduced this to
$1.3\times10^{-19}$ for the tested orders 1, 5 and 10.

### Practical coefficient range

The interpolation sweep tested
$\rho=0.1,0.125,0.19,0.25,0.5,0.8,1.25,2,3,4,5$.
For these ratios the smaller normalized factor is at least $0.1$, so
$0.1 F_k(x)\le M_k/c\le F_k(x)$. This gives a useful check on the
measure even when one panel shrinks to zero width.

The 2D checks used local cell coordinates and excluded inverse mapping.
They covered four corners, the center, two edge midpoints and two
interior points per cell, totaling 2,376,000 evaluations. All sampled
2D rules retained positive weights and ordered roots in $(0,1)$.
The tail checks used five points per cell at $100$, the next FP64
number above $100$, $10^3$, $10^4$ and $10^6$.

| LR/SR ratio | Worst 2D moment error | Worst tail moment error |
|---:|---:|---:|
| 0.1 | $1.15\times10^{-15}$ | $4.08\times10^{-17}$ |
| 4 | $1.08\times10^{-15}$ | $4.88\times10^{-17}$ |
| 5 | $7.87\times10^{-16}$ | $4.59\times10^{-17}$ |

The two ends of the ratio range behave differently. At $n=10$ and
$\rho=0.1$, reducing the $s$ grid from 96 to 64 cells increased the
error from $8.75\times10^{-16}$ to $1.63\times10^{-13}$ near $a=1$.
At $\rho=4$ the 64-cell grid still achieved $7.64\times10^{-16}$.
A limit of 5 on LR/SR therefore does not by itself justify a coarser
grid for SR-dominated mixtures.

For comparison outside this range, at $\rho=10$ the order-two rule
reached $5.44\times10^{-15}$ with 32 cells. At $\rho=10^{-6}$ and
$10^6$ a 64-cell order-ten fit even produced invalid rules. These are
stress tests. They do not determine the proposed grid size.

### Cost and deployment

For a $10\times14$ cell, 36 FP64 pairs and 104 FP32 pairs take 1,408
bytes per root. The order-one cell uses 1,632 bytes per root. Each 1D
cell takes 176 bytes per root. The following totals include both tables
for one ratio, excluding alignment, metadata and temporary storage.

| Orders generated | Proposed grid | 96 cells in $s$ for every order | CUDA sample generation on proposed grid |
|---|---:|---:|---:|
| 1–6 | 58.26 MiB | 110.00 MiB | 0.76 s |
| 1–10 | 215.26 MiB | 286.78 MiB | 2.48 s |

Timings are sums of per-order medians of three runs after warmup on a
GeForce RTX 5060 Ti at $\rho=0.5$. They cover 2D sample generation with
one thread per node, excluding fitting, transfers and tail generation.
For comparison, the current SR layout uses 36 coefficient pairs per root
and cell. The mixed fit uses 140 for orders 2–10. Halving the number of
roots reduces recurrence work, but the extra loads and arithmetic warrant
an end-to-end benchmark.
