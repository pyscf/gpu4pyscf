# Short-Range Rys Quadrature via 2D Tabulation

Implementation: `gpu4pyscf/lib/pbc/sr_rys_roots.cuh`, `gpu4pyscf/lib/pbc/sr_rys_roots.cu`, wired into `fill_int3c2e.cu`, `unrolled_int3c2e.cu`, `contract_int3c2e.cu`, `fill_int2c2e.cu`, `gpu4pyscf/pbc/df/int3c2e.py`, and `gpu4pyscf/pbc/df/int2c2e.py`.

## 1. Motivation

For the short-range Coulomb kernel $\operatorname{erfc}(\omega r_{12}) / r_{12}$ ($\omega < 0$ in PySCF convention), the standard Boys/Rys integral is
$$I_k(x, \text{low}) = \int_{\text{low}}^{1} e^{-x t^2}\, t^{2k}\, dt, \qquad \text{low} = \frac{|\omega|}{\sqrt{\theta + \omega^2}} \in (0, 1), \quad x = \theta R^2 \ge 0.$$

Upstream `rys_roots_rs` evaluates $I_k$ as a difference of full-range ($[0, 1]$) and long-range ($[0, \text{low}]$) quadratures, requiring **$2n$ roots** ($n = \lfloor L/2 \rfloor + 1$). This doubles VRR/HRR and contraction work and causes severe FR$-$LR cancellation as $\text{low} \to 1$ (degrading pre-exponential moment accuracy to $\sim 10^{-6}$). Directly constructing an $n$-point Gaussian quadrature on $[\text{low}, 1]$ uses **$1 \times n$ positive-weight roots** and achieves $\le 10^{-15}$ moment accuracy.

---

## 2. Mathematical Reformulation

Define $Y = \text{low}^2 x$ and $T = (1 - \text{low}^2) x$.

### 2.1 Regular Regime ($T < T_{\text{cut}}(n) = 35 + 5n$)

Substituting $t = \text{low} + (1 - \text{low}) u$ ($u \in [0, 1]$) yields
$$t^2 = \text{low}^2 + (1 - \text{low}^2)\,v(u), \qquad v(u) = \frac{u\left(2\,\text{low} + (1 - \text{low})u\right)}{1 + \text{low}} \in [0, 1],$$
$$I_k(x, \text{low}) = (1 - \text{low})\,e^{-Y} \int_0^1 e^{-T v(u)} \left[\text{low}^2 + (1 - \text{low}^2)\,v(u)\right]^k du.$$

Factoring out $(1 - \text{low})\,e^{-Y}$ removes the steep exponential underflow (down to $e^{-44} \approx 10^{-19}$) from the tabulated weights. Letting $\{(\tilde{r}_j, \tilde{w}_j)\}_{j=0}^{n-1}$ be the $n$-point Gaussian quadrature of $e^{-T v(u)}\,du$ in $v \in [0, 1]$,
$$r_j = \text{low}^2 + (1 - \text{low}^2)\,\tilde{r}_j, \qquad w_j = (1 - \text{low})\,e^{-Y}\,\tilde{w}_j.$$

### 2.2 Asymptotic Regime ($T \ge T_{\text{cut}}(n)$)

Substituting $t = \text{low} + s / \sqrt{x}$ ($s \ge 0$) with $a = \sqrt{Y} = \text{low}\sqrt{x}$, the upper limit $\sqrt{x}(1 - \text{low}) \ge \sqrt{T} \ge \sqrt{40}$ is extended to $+\infty$ with error $O(e^{-T}) < 10^{-17}$:
$$t^2 = \text{low}^2 + \frac{u(s)}{x}, \qquad u(s) = s(2a + s), \qquad I_k(x, \text{low}) \approx \frac{e^{-Y}}{\sqrt{x}} \int_0^\infty e^{-s(2a+s)} \left[\text{low}^2 + \frac{s(2a+s)}{x}\right]^k ds.$$

This collapses the 2D $(T, \text{low})$ dependence to a **1D parameter $a = \sqrt{Y}$**. Letting $\{(Z_j(a), W_j(a))\}_{j=0}^{n-1}$ be the $n$-point quadrature of $e^{-s(2a+s)}\,ds$ in $u(s)$,
$$r_j = \text{low}^2 + \frac{Z_j(a)}{x}, \qquad w_j = \frac{e^{-Y}}{\sqrt{x}}\,W_j(a).$$

### 2.3 Early Cutoff

Integrals with $Y > 44.0$ (`SR_RYS_Y_CUTOFF`, $e^{-44} \approx 7.8 \times 10^{-20}$), $K_{ab} + Y > 50.0$ (`SR_RYS_KAB_CUTOFF`), or $1 - \text{low}^2 \le 10^{-15}$ are skipped immediately.

---

## 3. Choice of Tabulation Coordinates: $(\tau(T), \sqrt{\text{low}})$

The 2D regular table is parameterized by
$$\tau = \frac{T}{T + c_T} \in \left[0, \frac{T_{\text{cut}}(n)}{T_{\text{cut}}(n) + c_T}\right] \quad (c_T = 22.0), \qquad \sigma = \sqrt{\text{low}} \in [0,1].$$

- **Why $T = (1-\text{low}^2)x$ instead of $x$ or $Y$?**
  - The weight $e^{-T v(u)}$ on $v \in [0, 1]$ decays strictly with $T$. Parameterizing by $x = T/(1-\text{low}^2)$ stretches arbitrarily as $\text{low} \to 1$, while $Y = \text{low}^2 x$ collapses as $\text{low} \to 0$.
  - Using $T$ makes the asymptotic transition $T_{\text{cut}}(n) = 35 + 5n$ independent of $\text{low}$.
  - The Möbius warp $\tau = T / (T + 22)$ allocates denser bins at small/moderate $T$ (where roots transition rapidly from Legendre to Laguerre-like spacing) and coarser bins in the smooth large-$T$ tail.
- **Why $\sigma = \sqrt{\text{low}}$ instead of linear $\text{low}$ or $\log(\text{low})$?**
  - In $v(u) = \frac{u(2\,\text{low} + (1-\text{low})u)}{1+\text{low}}$, the transition from quadratic $v(u) \approx u^2$ ($\text{low} \to 0$, full-range Rys) to linear $v(u) \approx u$ ($\text{low} > 0$) induces a **square-root boundary layer** in $\tilde{r}_j, \tilde{w}_j$ near $\text{low} = 0$.
  - A uniform grid in $\text{low}$ fails near small $\text{low}$ (tight core primitives) unless hundreds of bins are spent near $0$.
  - A $\log(\text{low})$ grid over-allocates bins to tiny core $\text{low}$ and under-resolves the valence region $\text{low} \in [0.1, 0.9]$.
  - $\sigma = \sqrt{\text{low}}$ matches the boundary-layer scaling ($\Delta\text{low} \approx 2\sigma\,\Delta\sigma$). The maximum spacing is $0.025$ for orders 1–4 and $0.022$ for orders 5–8 to resolve the last patches below $T_{\text{cut}}$.

---

## 4. Quadrature Nodes, Polynomial Degree & Accuracy

### 4.1 Inner Quadrature Nodes (Stieltjes Orthogonalization)

At every interpolation node, orthogonal polynomial recurrence coefficients are computed in **106-bit double-double (`sr_dd`)** arithmetic via Stieltjes 3-term recurrence and symmetric tridiagonal QR (`sr_tql2_first_row_dd`) using fixed **96-point composite Gauss-Legendre rules** (3 panels of 32 nodes, precomputed in 106-bit `hi + lo`):

- **2D regular nodes** ($u \in [0, 1]$): $[0, 0.08] \cup [0.08, 0.35] \cup [0.35, 1.0]$ — panel clustering near $u = 0$ resolves steep $e^{-T v(u)}$ decay up to $T = 75$ ($n = 8$).
- **1D asymptotic nodes** ($s \in [0, 18]$): $[0, 1.2] \cup [1.2, 4.5] \cup [4.5, 18.0]$ — $e^{-18^2} = e^{-324} \approx 10^{-141}$ makes upper truncation negligible.

### 4.2 Interpolation Nodes, Polynomial Degree & Accuracy

| Table | Interpolation nodes | Polynomial degree | Terms / root | Grid spacing | Pre-exp moment error |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **2D regular** | $8 \times 8$ Chebyshev (`T_8` zeros) | Total degree $a + b \le 7$ (`D = 7`) | 36 `(r, w)` pairs | $\Delta\tau \le 0.0110$ ($n_t = 59\dots 71$), $\Delta\sigma \le 0.025$ ($n_s \ge 2$) | $\sim 5\text{–}8 \times 10^{-16}$ |
| **1D asymptotic** | 10 Chebyshev (`T_10` zeros) | Degree $\le 9$ | 10 `(Z, W)` pairs | `SR_RYS_NA = 58` bins on $a \in [0, 7.25]$, $\Delta a = 0.125$ | $\le 8 \times 10^{-16}$ |

Total degree $D = 7$ is the sweet spot for $\le 10^{-15}$ accuracy: lower degrees ($D \le 6$) require substantially finer grids (increasing table footprint and cache pressure) to stay below $10^{-15}$, whereas higher degrees increase per-patch storage and evaluation cost. (See inline comments in `sr_rys_roots.{cu,cuh}` for monomial reverse-Horner projection and mixed-precision patch packing.)

---

## 5. Lazy initialization and reuse

Both Python paths use `_get_sr_rys_table(device_id)`, which caches the descriptor with `lru_cache` per GPU. The 2c2e helper requests a descriptor only for pure SR integrals. The 3c2e helper requests one when creating the evaluator and reuses it for every batch. The direct 3c2e contractions `contract_dm` and `contract_auxvec` pass the same cached descriptor to their CUDA kernels and use the same $n$ roots and screening as the 3c2e fill kernel.

The first call to `PBC_get_sr_rys_desc` on each GPU builds the 2D and asymptotic tables for all orders $n=1,\ldots,8$ over $0\le\text{low}\le1$. The orbital and auxiliary angular momentum limits of 4 and 6 require at most 8 roots for 3c2e and 7 for 2c2e. The fill and contraction kernels share the same allocation across basis sets, geometries and values of $\omega$.

The host holds a mutex during initialization and synchronizes the requesting stream before publishing the descriptor. Subsequent calls retrieve the cached descriptor without synchronizing the stream. The allocation remains on the device for the lifetime of the process.

## 6. Table size and construction

The regular grid has $n_t=\lceil T_{\text{cut}}/(T_{\text{cut}}+22)/0.011\rceil$ bins in $\tau$ and $n_s=40$ bins in $\sigma$ for orders 1–4 or $46$ for orders 5–8. Each of the $n_t n_s$ GPU tasks per order evaluates 64 Chebyshev nodes and generates coefficients for all $n$ roots.

The regular table uses 416 bytes per root per patch. The asymptotic table uses 58 bins of 128 bytes per root. The combined allocation per GPU is

$$\sum_{n=1}^{8} n\left(416\,n_s(n)\,n_t(n) + 128\times58\right) = 45{,}297{,}664\ \text{bytes} \approx 43.2\ \text{MiB}.$$
