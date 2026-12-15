# Short-Range Rys Quadrature via Basis-Bounded 2D Tabulation

Implementation: `gpu4pyscf/lib/pbc/sr_rys_roots.cuh`, `gpu4pyscf/lib/pbc/sr_rys_roots.cu`, wired into `fill_int3c2e.cu`, `unrolled_int3c2e.cu`, `fill_int2c2e.cu`, `gpu4pyscf/pbc/df/int3c2e.py`, and `gpu4pyscf/pbc/df/int2c2e.py`.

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
$$\tau = \frac{T}{T + c_T} \in \left[0, \frac{T_{\text{cut}}(n)}{T_{\text{cut}}(n) + c_T}\right] \quad (c_T = 22.0), \qquad \sigma = \sqrt{\text{low}} \in [\sqrt{\text{low}_{\text{lo}}}, \sqrt{\text{low}_{\text{hi}}}].$$

- **Why $T = (1-\text{low}^2)x$ instead of $x$ or $Y$?**
  - The weight $e^{-T v(u)}$ on $v \in [0, 1]$ decays strictly with $T$. Parameterizing by $x = T/(1-\text{low}^2)$ stretches arbitrarily as $\text{low} \to 1$, while $Y = \text{low}^2 x$ collapses as $\text{low} \to 0$.
  - Using $T$ makes the asymptotic transition $T_{\text{cut}}(n) = 35 + 5n$ independent of $\text{low}$.
  - The Möbius warp $\tau = T / (T + 22)$ allocates denser bins at small/moderate $T$ (where roots transition rapidly from Legendre to Laguerre-like spacing) and coarser bins in the smooth large-$T$ tail.
- **Why $\sigma = \sqrt{\text{low}}$ instead of linear $\text{low}$ or $\log(\text{low})$?**
  - In $v(u) = \frac{u(2\,\text{low} + (1-\text{low})u)}{1+\text{low}}$, the transition from quadratic $v(u) \approx u^2$ ($\text{low} \to 0$, full-range Rys) to linear $v(u) \approx u$ ($\text{low} > 0$) induces a **square-root boundary layer** in $\tilde{r}_j, \tilde{w}_j$ near $\text{low} = 0$.
  - A uniform grid in $\text{low}$ fails near small $\text{low}$ (tight core primitives) unless hundreds of bins are spent near $0$.
  - A $\log(\text{low})$ grid over-allocates bins to tiny core $\text{low}$ and under-resolves the valence region $\text{low} \in [0.1, 0.9]$.
  - $\sigma = \sqrt{\text{low}}$ matches the boundary-layer scaling ($\Delta\text{low} \approx 2\sigma\,\Delta\sigma$), giving nearly uniform polynomial approximation error from $\text{low} = 0.0035$ up to $0.995$ with a single step size $\Delta\sigma \le 0.025$.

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

## 5. `low` Caps, Basis / $\omega$ Coverage & Fallback

From $\text{low} = |\omega| / \sqrt{\theta + \omega^2}$, the covered reduced exponent $\theta = \frac{\alpha_{ij}\alpha_k}{\alpha_{ij}+\alpha_k}$ (3c2e) or $\frac{\alpha_i\alpha_j}{\alpha_i+\alpha_j}$ (2c2e) is $\theta = \omega^2 (1/\text{low}^2 - 1)$:

| Cap | Value | Equivalent $\theta$ bound | $\omega = 0.1$ | $\omega = 0.2$ | $\omega = 0.3$ |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Lower cap** (`SR_RYS_LOW_CORE`) | `0.0035` | $\theta_{\max} \approx 8.16 \times 10^4\,\omega^2$ | $\theta \le 8.2 \times 10^2$ | $\theta \le 3.3 \times 10^3$ | $\theta \le 7.3 \times 10^3$ |
| **Upper cap** | `0.995` | $\theta_{\min} \approx 1.01 \times 10^{-2}\,\omega^2$ | $\theta \ge 1.0 \times 10^{-4}$ | $\theta \ge 4.0 \times 10^{-4}$ | $\theta \ge 9.1 \times 10^{-4}$ |

- **Basis-bounded configuration (`_configure_sr_rys_bounds`)**: Scans exact min/max primitive exponents per angular momentum shell ($l_i, l_j \le 4$, $l_k \le 6$) for both 3c2e and 2c2e pairs to compute tight per-order $[\text{low}_{\min}(n), \text{low}_{\max}(n)]$ ($n \le 8$). `PBC_configure_sr_rys_table` pads each range by $[0.97\,\text{low}_{\min},\, 1.03\,\text{low}_{\max}]$ clamped to $[0.0035, 0.995]$, and caches one table per GPU device (reusing it across compatible calls and rebuilding if a compact valence system follows a bloated core table).
- **Coverage & fallback**: Standard pseudopotential/valence bases ($\alpha \sim 0.05\text{–}100$) and light/medium all-electron bases ($\alpha$ up to several thousand) fit entirely inside `[0.0035, 0.995]`. Heavy all-electron core shells with $\theta > \theta_{\max}$ ($\text{low} < 0.0035$) or orders $n > 8$ automatically set `allow_fallback = 1` and fall back to `rys_roots_rs` only for out-of-band inputs.

---

## 6. Estimated Table Size & Construction Cost

### 6.1 Memory Formula & Rough Estimates

Per order $n \in \{1, \dots, n_{\max}\}$ ($T_{\text{cut}}(n) = 35 + 5n$):
$$n_t(n) = \max\!\left(48,\; \left\lceil \frac{T_{\text{cut}}(n)/(T_{\text{cut}}(n)+22)}{0.0110} \right\rceil\right) \in [59, 71], \qquad n_s(n) = \max\!\left(2,\; \left\lceil \frac{\sqrt{\text{low}_{\text{hi}}(n)} - \sqrt{\text{low}_{\text{lo}}(n)}}{0.025} \right\rceil\right).$$

$$\text{Bytes} = \underbrace{\sum_{n=1}^{n_{\max}} n \cdot n_s(n) \cdot n_t(n) \times 416\text{ B}}_{\text{2D regular table}} \;+\; \underbrace{\frac{n_{\max}(n_{\max}+1)}{2} \times 58 \times 128\text{ B}}_{\text{1D asymptotic table}}.$$

Rough upper-bound estimates assuming AO and auxiliary exponents span $[\alpha_{\min}, \alpha_{\max}]$ ($\theta \in [\frac{2}{3}\alpha_{\min}, \frac{2}{3}\alpha_{\max}]$ for 3c2e) uniformly across all orders $n = 1 \dots n_{\max}$ (in practice, high-$L$ shells have narrower exponent ranges so actual tables are slightly smaller):

| Basis regime ($[\alpha_{\min}, \alpha_{\max}]$) | $\omega$ | Active orders | Padded `low` band | $n_s$ | 2D patch tasks | 1D table | Est. GPU memory |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| Valence / PP (`[0.05, 50]`) | `0.2` | $n = 1\dots 5$ | `[0.034, 0.76]` | 28 | ~8,900 | 109 KB | **~11 MB** |
| Valence / PP (`[0.05, 50]`) | `0.3` | $n = 1\dots 5$ | `[0.050, 0.88]` | 29 | ~9,200 | 109 KB | **~11 MB** |
| All-electron (`[0.05, 5000]`) | `0.2` | $n = 1\dots 5$ | `[0.0035, 0.76]` | 33 | ~10,500 | 109 KB | **~13 MB** |
| All-electron (`[0.05, 5000]`) | `0.2` | $n = 1\dots 8$ | `[0.0035, 0.76]` | 33 | ~17,400 | 261 KB | **~32 MB** |

### 6.2 On-the-Fly GPU Construction Cost

- **Parallelization**: `init_sr_rys_2d_kernel` launches 1 GPU thread per `(n, is_, it)` patch (`128` threads/block, ~9k–17k threads); `init_sr_rys_1d_asymp_kernel` launches 1 GPU thread per `(n, ia)` bin (`64` threads/block, `58 * n_max` threads).
- **Per-patch work**: 64 Chebyshev nodes × 96-point Stieltjes orthogonalization in 106-bit `sr_dd` ($O(64 \cdot 96 \cdot n)$ double-double ops) + $8\times 8$ Chebyshev projection, outputting all $n$ roots simultaneously per `(is_, it)` thread.
- **Amortized overhead**: Table initialization runs on the GPU in a few milliseconds (negligible compared to integral evaluation) and is cached per GPU device (`PerDeviceSRTable`), so subsequent `sr_int3c2e` / `sr_int2c2e` calls with compatible bounds incur **0 ms** rebuild cost.
