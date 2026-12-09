# Direct solve: does Y ~ 0.3 spoil Q_dial? (2026-12-09)

## Model
Exact in V per Dirac momentum. Two flat levels at ±Δ carry the flat-band self-energy Σ_f. Σ_f comes from a fixed independent conformal bath: ρ_Σ = (λ/2)[|ε| θ(ω_c−|ε|) + T(φ(ε/T) − |ε|/T)], with φ = x coth(x/2). The Φ functional is linear in G_f, so Ω = −T Tr ln(−G⁻¹) exactly. The Dirac cone has DOS N0(1 + ξ/E_F) on [−E_F, Λ].
Parameters (meV): Δ = 19, E_F = 20, Λ = 200, ω_c = 100, λ_f = 1. Not included: the change of Σ_f by the Dirac carriers (the feedback parameter, 0.02-0.03).

## Exact statements
- Transport is exactly linear in ⟨|V|²⟩, because Σ_d = ⟨|V|²⟩ G_f holds exactly for fixed Σ_f (periodic Anderson). Checked numerically: rate/(Y λ) is the same at Y = 0.003 and 0.3. It is 7.387 at T = 0.05 meV, against C_b = 7.370 at T/Δ → 0.
- Free energy: ΔΩ = −T Σ_n ∫dξ N(ξ) ln[1 − u/(z−ξ)], with u = V² g_f(z). The k-th order in u is ∝ u^k ∂^{k−1}N. Symmetric weight gives u(ω→0) → 0, so there is no level shift. At T → 0 every term with k ≥ 2 adds to C/T only pieces that vanish as T → 0. Only k = 1 carries the ln(1/T).

## Numbers (k = 2 term, the leading correction), local log coefficient relative to the O(V²) value B
| T (meV / K) | Y = 0.1 | Y = 0.3 |
|---|---|---|
| 0.05 / 0.6 | −0.07% | −0.2% |
| 0.1 / 1.2 | −0.3% | −0.9% |
| 0.2 / 2.3 | −1.4% | −4.1% |
| 0.4 / 4.6 | −1.5% | −4.6% |
| 0.8 / 9.3 | +8.9% | +27% |
The correction is proportional to Y and vanishes as T → 0, as the scaling argument says. Separately, a static (non-log) shift of C/T of 1-4% × (Y/0.1) does not affect B.

## For the paper
At the largest field (Y ≈ 0.3, an upper estimate), measure ∂B/∂D² below about 5 K, where the correction is under 5%, or take ∂B/∂D² from the low-field steps. A finite-difference method for the O(V²) term itself was too noisy (Matsubara truncation) and is not used. Its value is the paper's analytic result, checked there to 0.1% via Eq. (Omega).

Scripts: solve.py (model), nonlin.py (k = 2 term), nl3.py (table). Output: nl3.json.
