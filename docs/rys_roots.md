# Regular Rys quadrature

`gpu4pyscf.lib.rys._get_rys_table()` initializes orders 1 through 10 once on
the current GPU. The descriptor's `regular` device pointer is shared by
`libgvhf_rys`, `libpbc` and `libgint`. Passing a positive `nroots` also
initializes the [short-range table](pbc/sr_rys_roots.md) through that order.
The short-range table has its own limit of eight roots.

For order $n$, the roots and weights reproduce the Boys moments

$$F_m(x) = \int_0^1 u^{2m}\exp(-xu^2)\,du
         = \sum_{i=1}^n w_i r_i^m,\qquad 0\le m<2n.$$

Two derivatives on four $g$ shells raise the polynomial order from 16 to
18, requiring ten roots. The regular evaluator returns $r_i$ in $(0,1)$.
The GINT adapter converts each root to $r_i/(1-r_i)$.

## Generation and evaluation

For $0\le x\le 35+5n$, the generator divides $t=x/(x+22)$ into 48 equal
intervals per order. At ten Chebyshev nodes per interval, it evaluates the
short-range Stieltjes and QL routines with the lower bound set to zero.
It fits the roots and weights directly, including the interval containing
$x=0$. The regular and short-range asymptotic tables share the degree-9
Horner evaluator. Each 128-byte patch contains the root and weight
coefficients of degrees 9 through 6 in FP32 and 5 through 0 in FP64.

Above the cutoff, substituting $y=xu^2$ and extending the integration
limit to infinity gives the generalized Laguerre weight
$y^{-1/2}\exp(-y)$. The generator diagonalizes its Jacobi matrix once per
order. The evaluator scales the resulting roots by $1/x$ and the stored
weights by $1/\sqrt{x}$.

The allocation contains $55\times48$ patches and 55 asymptotic pairs,
or 338,800 bytes per GPU. The CUDA integral environments carry the device
pointer, so rebuild the consuming libraries together when changing their
layout.
