# Mixed-Range Rys Quadrature via 2D Tabulation

## 1. Motivation

Consider a Coulomb operator with short-range (SR) coefficient $\alpha$
and long-range (LR) coefficient $\beta$,

$$
V(r)=\frac{\alpha\,\operatorname{erfc}(|\omega|r)
           +\beta\,\operatorname{erf}(|\omega|r)}{r}.
$$

Separate SR and LR quadratures use $2n$ roots in total. When the
coefficients have the same sign, the two contributions define a single
positive measure up to an overall sign. **One $n$-point Gaussian rule
then reproduces all $2n$ required moments.** The discontinuity in the
measure affects how the rule is constructed, but leaves its order
$n=\lfloor(\sum_i l_i+d)/2\rfloor+1$ unchanged for derivative order $d$.

## 2. Mathematical Reformulation

For reduced exponent $\theta$ and separation $R$ between Gaussian product
centers, define

$$
x=\theta R^2,\qquad a=\frac{|\omega|}{\sqrt{\omega^2+\theta}}.
$$

The split point $a$ corresponds to $\text{low}$ in the
[short-range quadrature](sr_rys_roots.md). The LR contribution lies
below $a$ and the SR contribution above it,

$$
M_k=\beta\int_0^a u^{2k}e^{-xu^2}\,du
    +\alpha\int_a^1 u^{2k}e^{-xu^2}\,du.
$$

For nonzero coefficients of the same sign, set

$$
c=\operatorname{sign}(\alpha)\max(|\alpha|,|\beta|),\qquad
A=\alpha/c,\qquad B=\beta/c,\qquad \rho=B/A=\beta/\alpha.
$$

With $z=u^2$, the normalized moments $\mu_k=M_k/c$ satisfy

$$
\mu_k=\int_0^1 z^k\,d\mu(z)=\sum_{i=1}^n w_i r_i^k,
\qquad 0\le k<2n,
$$

$$
d\mu(z)=\frac{e^{-xz}}{2\sqrt z}
\begin{cases}
B\,dz & 0<z<a^2,\\
A\,dz & a^2<z<1.
\end{cases}
$$

The roots $r_i$ are **squared abscissae**. The physical weights are
$c w_i$. At fixed $\rho$, only $x$ and $a$ vary, so two coordinates
suffice even when $\omega$ changes.

Equal coefficients give the full-range rule. A zero coefficient leaves
a pure SR or LR rule. At $a=0$ only the SR interval remains, and at
$a=1$ only the LR interval remains. Opposite signs can make the squared
norms in the orthogonalization vanish or become negative, so the
positive-measure construction no longer guarantees a real Gaussian rule.

## 3. Constructing the Gaussian Rule

### 3.1 Discrete measure for $0\le x\le100$

Splitting the integral at $u=a$ isolates the jump in the density.
Integration in $u$ also avoids the $1/\sqrt z$ singularity at the
origin. On each smooth interval, use the same 52-point Gauss–Legendre
rule $(v_j,q_j)$ on $[0,1]$.

| Interval | Abscissa $u_j$ | Mass $m_j$ |
|---|---|---|
| LR | $a v_j$ | $B a q_j e^{-xu_j^2}$ |
| SR | $a+(1-a)v_j$ | $A(1-a)q_j e^{-xu_j^2}$ |

Combine the two sets of masses at $z_j=u_j^2$ before orthogonalization.
The 104 samples approximate the inner product. Only the final $n$ roots
enter the Rys quadrature.

### 3.2 Stieltjes recurrence and Jacobi matrix

Start with $P_{-1}=0$, $P_0=1$ and $b_0=0$. For $k=0,\ldots,n-1$,
compute

$$
h_k=\sum_j m_j P_k(z_j)^2,\qquad
d_k=\frac{\sum_j m_j z_j P_k(z_j)^2}{h_k},\qquad
b_k=\frac{h_k}{h_{k-1}}\quad(k>0),
$$

$$
P_{k+1}(z)=(z-d_k)P_k(z)-b_kP_{k-1}(z).
$$

Here $d_k$ and $b_k$ remove the projections of $zP_k$ onto $P_k$ and
$P_{k-1}$. All lower projections vanish by orthogonality since
$\langle zP_k,P_j\rangle=\langle P_k,zP_j\rangle$.

The symmetric tridiagonal Jacobi matrix has diagonal $d_0,\ldots,d_{n-1}$
and off-diagonal $\sqrt{b_1},\ldots,\sqrt{b_{n-1}}$. Its eigenvalues
are the roots $r_i$. For orthonormal eigenvectors $Q_{\cdot i}$, the
weights are $w_i=h_0 Q_{0i}^2$.

Evaluating the polynomials at the sample points makes each norm a sum
of nonnegative terms. This avoids recovering small norms from differences
of power moments in an ill-conditioned Hankel matrix. The Gaussian rule
is exact through degree $2n-1$ for the discrete measure. Its accuracy for
the continuous measure still depends on the inner quadrature.

## 4. Choice of Tabulation Coordinates

The [SR transformation](sr_rys_roots.md) uses $T=(1-a^2)x$ and factors
out $e^{-a^2x}$. For a mixture, $a=1$ would map every $x$ to $T=0$,
although the LR moments still vary with $x$. Likewise, exponential
suppression of the SR interval says little about the LR contribution
near $u=0$.

Use $\tau=x/(x+36)$ to give finer resolution at small $x$. For the split
point, the sensitivity follows directly from the moving integration limit,

$$
\frac{\partial\mu_k}{\partial a}=(B-A)a^{2k}e^{-xa^2}.
$$

At large $x$, the zeroth moment changes mainly near $a=0$. At small
$x$, high moments are most sensitive near $a=1$. A uniform grid in $s$
resolves both ends by making $a$ quadratic near each endpoint and
linear in the middle,

$$
a(s)=\begin{cases}
8s^2/3 & 0\le s<1/4,\\
(4s-1/2)/3 & 1/4\le s\le3/4,\\
1-8(1-s)^2/3 & 3/4<s\le1.
\end{cases}
$$

Both the value and first derivative match at the joins. Placing the
joins on cell boundaries keeps each interpolant within one smooth piece.

### 4.1 How the LR/SR ratio affects interpolation

The coefficient contrast is

$$
C=\max(\rho,1/\rho)
 =\frac{\max(|\alpha|,|\beta|)}{\min(|\alpha|,|\beta|)}.
$$

After normalization the larger coefficient is one and the smaller is
$1/C$. Let $p_k$ be the fraction of the full-range moment $F_k(x)$
in the interval with the larger coefficient. Then

$$
\frac{\mu_k}{F_k(x)}=\frac{1+(C-1)p_k}{C},\qquad
\frac{\partial\log\mu_k}{\partial p_k}
=\frac{C-1}{1+(C-1)p_k}.
$$

At $C=1$ the split point has no effect. For large $C$, a change of
only $O(1/C)$ in $p_k$ can double the moment when the stronger interval
first appears. Different moments cross this transition at different
values of $a$. Their ratios, and hence the quadrature roots, can vary
rapidly even when the moments themselves are smooth.

The one-root rule at $x=0$ illustrates the effect exactly,

$$
r_1=\frac{\mu_1}{\mu_0}
=\frac{1+(\rho-1)a^3}{3[1+(\rho-1)a]}.
$$

For **LR-dominated mixtures** ($\rho=C>1$), the slope at $a=0$ is
$-(C-1)/3$. For **SR-dominated mixtures** ($\rho=1/C<1$), the slope
at $a=1$ is $-2(C-1)/3$. In both cases the root moves rapidly near
the endpoint where the stronger interval has zero width.

Reciprocal ratios have the same contrast, but the grid requirements
also depend on the moment order and $x$. At $x=0$ the stronger interval
accounts for half of $\mu_k$ when $p_k=1/(C+1)$, giving

$$
\begin{aligned}
\text{LR dominant:}\quad & a^{2k+1}=\frac{1}{C+1},\\
\text{SR dominant:}\quad & 1-a^{2k+1}=\frac{1}{C+1}.
\end{aligned}
$$

For example, at $C=5$ and $k=19$ the LR crossover is at $a\approx0.955$,
whereas the SR crossover lies within $0.0047$ of $a=1$. Increasing $x$
shifts the mass toward $u=0$ and makes the small-$a$ region more
important. This is why both ends of the split-point grid need refinement.

### 4.2 Polynomial degree and resolution

For $0.2\le\rho\le7$, the following grid covers
$\tau\in[0,100/136]$ and $s\in[0,1]$.

| Order $n$ | Cells in $\tau$ | Cells in $s$ |
|---|---:|---:|
| 1 | 100 | 256 |
| 2 | 84 | 208 |
| 3–5 | 80 | 208 |
| 6–10 | 80 | $224+24(n-6)$ |

Within each cell, interpolate each ordered root and its weight at
$8\times8$ Chebyshev nodes. In local coordinates $(\xi,\eta)$, retain
the products $T_i(\xi)T_j(\eta)$ with

$$
0\le i,j\le7,\qquad i+j\le9.
$$

This gives 49 terms per quantity. Compared with the 36 terms of the
total-degree-seven SR fit, the extra 13 terms resolve coupled variation
in $x$ and $a$. The degree in either coordinate alone remains seven.

The interval $0.2\le\rho\le7$ limits the contrast to five on the
SR-dominated side and seven on the LR-dominated side. Extending the
lower limit to $0.1$ would raise the maximum contrast to ten even with
the upper limit unchanged. These limits reflect interpolation accuracy
on a fixed grid. The positive measure exists for every $\rho>0$.

## 5. Large-$x$ Asymptotics

For $x>100$, the Gaussian concentrates within $u=O(x^{-1/2})$. Set
$h=10/\sqrt{x}$ and substitute $u=hv$. The exponential becomes
$e^{-100v^2}$, and the split point on the retained interval $0\le v\le1$
is $a'=\min(a/h,1)$. If $a'=1$, the retained interval is entirely LR.

Each normalized moment acquires a factor $h^{2k+1}$. Consequently the
rule $(r_i',w_i')$ at $(100,a')$ gives

$$
r_i=h^2r_i',\qquad w_i=h w_i'.
$$

For $k\le19$ (orders through ten), the omitted normalized moment is
bounded by

$$
\int_h^\infty u^{2k}e^{-xu^2}\,du
=\frac{h^{2k+1}e^{-100}}{2}
 \int_0^\infty (1+y)^{k-1/2}e^{-100y}\,dy
\le h^{2k+1}\frac{e^{-100}}{2(100-k)}.
$$

The bound follows from $y=v^2-1$ and $(1+y)^{k-1/2}\le e^{ky}$.
It is below $2.3\times10^{-46}$, so truncation contributes negligibly
to the absolute error. Resolving the narrow peak is the important step.

## 6. Numerical Accuracy

An independent reference follows from the Boys function
$F_k(x)=\int_0^1 t^{2k}e^{-xt^2}\,dt$,

$$
\mu_k=A F_k(x)+(B-A)a^{2k+1}F_k(a^2x).
$$

When $B\ll A$ and $a\approx1$, the two terms nearly cancel. In this
regime the positive two-interval integral provides a useful independent
check. For all positive ratios the normalized moments obey

$$
\min(A,B)F_k(x)\le\mu_k\le F_k(x).
$$

The error relevant to polynomial exactness is

$$
E_n=\max_{0\le k<2n}\left|\sum_{i=1}^n w_i r_i^k-\mu_k\right|.
$$

This absolute error measures the combined effect of root and weight
errors. It does not bound relative errors in tiny weights or errors in
contracted integrals. Ordered roots in $(0,1)$ and positive normalized
weights provide additional checks.

Two numerical experiments illustrate distinct sources of error.

- **Inner quadrature.** Before interpolation, the two-interval 52-point
  rule gave a maximum observed $E_n$ of $8.1\times10^{-17}$ over 71,390
  cases with $x\le100$ and orders 1–10. At $x=10^6$, applying the same
  rule on the original intervals missed the Gaussian peak by up to
  $1.37\times10^{-4}$ in $\mu_0$. Rescaling reduced the observed error
  to $1.3\times10^{-19}$ for the tested orders 1, 5 and 10.
- **Interpolation.** An earlier tensor-product fit at $n=10$ and
  $\rho=0.1$ showed strong sensitivity near $a=1$. Reducing the number
  of cells in $s$ from 96 to 64 increased the maximum error from
  $8.75\times10^{-16}$ to $1.63\times10^{-13}$. At $\rho=4$, the same
  64-cell fit gave $7.64\times10^{-16}$. These measurements illustrate
  the dependence on the coefficient ratio. At $C=10^6$, the earlier
  64-cell fit produced invalid order-ten rules for both $\rho=10^{-6}$
  and $\rho=10^6$. These stress tests do not establish an error bound
  for the 49-term fit.
