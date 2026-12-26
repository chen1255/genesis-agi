# E020 Experiment Plan — 8 KB 4-Domain Honeypot Spot-Check & Confidence-Gated De-Biased Self-Auditing for 3-Tier Human Teams (`v0.21.0`)

> **Status**: FROZEN PROTOCOL — committed standalone strictly BEFORE any E020 implementation, experiment, or test code exists.  
> **Isolation Guarantee**: All architectural exploration (Probes #1–#5) ran strictly on the 4 isolated SANDBOX prefixes (`covtype [0:6000)`, `rialto [0:5000)`, `insects [0:6000)`, `gasdrift [0:1910)`). Zero DEV or TEST rows were touched prior to this freeze commit.

---

## 1. Scientific Motivation: Resolving E019's Selection-Bias Conviction Paradox

E019 (`v0.20.0`, DAY 020) uncovered a fundamental paradox in self-verified multi-tier human-AI routing (`M = 3`: rotating cheap Tier-1 specialists `H0/H1` with `c = 0.15, B = 10%` each + expensive scarce Tier-2 Senior Chief generalist `H2` with `c = 0.55, B = 5%, eta = 2%`):

- On unconditioned random queries (`periodic_25_rr`), the BMA monitor worked cleanly (`h2η = 0.09`, `gGap = +0.46`, `g_gen(H2) = 0.95` on `rialto`).
- Under active KKT escalation (`gated_tier3_l2d_pi`), **Decision Utility** (hard, uncertain, miscalibrated tail samples escalated to `3.67×`-cost Chief `H2`) was directly coupled to **Audit Information** (where AI must be confident to audit a human!). Overconfident AI mistakes on the hardest `1%–3%` tail samples falsely convicted the `98%`-accurate Senior Chief (`h2η = 0.33` Macro-4, `0.55` on `rialto`), locked `H2` out (`h2% = 0.4%` on `rialto`), and triggered an EM self-blinding feedback loop.

E020 keeps the **EXACT same 3-tier environment, deterministic `0xE19` noisy human channel, 81,600 held-out TEST steps, and symmetric 12-config DEV grids** as E019 — enabling a 100% controlled head-to-head test against `e016_naive_tier3`, `e017_scalar_tier3`, `e018_flat_tier3`, AND `e019_bma_tier3`!

---

## 2. Three First-Principles De-Biasing Mechanisms (`+3 B` Total → `8,090 B <= 8,192 B`)

1. **Causal Post-Delay Auditor `p_cur` (`+0 B`, `+0` extra forward passes)**:
   When delayed ticket `(x_old, y_tilde_old)` arrives at step `t` (`D = 10` steps later), evaluate `p_aud = _softmax_scaled(z_cur, min(0.90, beta_cal))` from the already-computed `eval_mix(x_old)` strictly BEFORE updating on `y_tilde_old` or observing `y_true(t)`. Ten steps of fresh causal adaptation repair post-drift stale logits that otherwise falsely convict humans right after shift shocks.
2. **Smooth Excess-Confidence Audit Weighting (`+0 B`)**:
   $$w_{\text{aud}}(p_{\text{aud}}) = \left[\text{clip}\!\left(\frac{\max_k p_{\text{aud}, k} - 1/C}{0.80 - 1/C},\; 0,\; 1\right)\right]^{1.5}$$
   Applies symmetrically to agreements, disagreements, Fisher curvature, local forgetting, and BMA log-likelihood tempering ($L_{\text{gen}}^{w_{\text{aud}}}$ vs $L_{\text{spec}}^{w_{\text{aud}}}$) — silencing clueless tail escalations without starving `H0/H1` on noisy streams (`insects`).
3. **Symmetric Self-Resetting Audit-Watchdog Honeypot (`uint8 hp_cd[0..2]`, `+3 B` total)**:
   - Zero desk-index hardcoding and zero clean human labels.
   - Any organic review to desk $m$ with `p_cal[a_star] >= 0.60` resets `hp_cd[m] = 200` (so busy specialists receiving confident reviews pay near-zero honeypot tax!).
   - Whenever KKT chooses autonomous routine action (`cw[a_star] <= 1.5`) with high AI confidence (`p_cal[a_star] >= 0.78`), if any desk $m$ has `hp_cd[m] == 0` AND surplus tokens (`tokens[m] >= max(1.0, 0.50 * TOKEN_TARGET[m])`), fire **ONE unbiased routine Honeypot Spot-Check** to desk $m$ (checked in priority order `2, 1, 0` if multiple desks expire simultaneously), paid honestly out of desk $m$'s hard token bucket `B_m` and full review fee $c_m$.
   - Guarantees no desk (especially expensive scarce Senior Chief `H2`) can ever remain falsely convicted or locked out across 20,000–28,000 step non-stationary streams!

---

## 3. Binary State Budget (`b"GK"` v1, Hard Cap `8,192 B`)

- Adds ONLY `3 × uint8` (`hp_cd[0..2]`) over E019's `8,087 B` worst-case `rialto (C=10, d=27)` layout → **`8,090 B <= 8,192 B`** (`102 B` free headroom).
- Exact lazy zero-ULP key-presence EntitySketch gating preserved (`+0.00000` on `insects` and `gasdrift`).
- Frozen monitor constants (from isolated SANDBOX Probes #1–#5): `MON_LCB_C = 0.10`, `MON_KAPPA_0 = 2.00`, `MON_ALPHA_GEN = 0.005`, `MON_AUD_WPOW = 1.50`, `MON_AUD_PFULL = 0.80`, `MON_IDLE_BAR_DECAY = 0.999`, `HP_PERIOD = 200`, `HP_INIT_CD = 50`, `HP_TAU_FIRE = 0.78`, `HP_TAU_RESET = 0.60`, `HP_TOK_FRAC = 0.50`.

---

## 4. Pre-Registered 21-Model Suite & C0–C4 Pass/Fail Criteria

21 models (`20` causal + `1` non-causal oracle upper bound):
`never_abstain_argmax`, `periodic_25_rr`, `lin_tier3_hp_pi`, `gated_lin_tier3_hp`, `nl_tier3_hp_shared`, `nl_tier3_hp_per_stream`, `gated_off`, `e016_naive_tier3`, `e017_scalar_tier3`, `e018_flat_tier3`, `e019_bma_tier3`, `gated_no_honeypot`, `gated_static_comp`, `gated_no_chief`, `gated_defer_only`, `gated_denoise_only`, `gated_fixed_chow`, `gated_nocont`, `gated_noent`, `gated_tier3_hp_pi`, `oracle_tier3_router`.

All 5 criteria must pass for overall `PASS` (paired block 95% CI, negative favors `gated_tier3_hp_pi`):
- **C0 (System & Operational Sanity)**: `max_causal_B <= 8,192 B`; hard per-desk budgets `B=(10%, 10%, 5%)` strictly obeyed (including honeypots!) across all 21 models & 4 streams; Macro-4 beats `never_abstain_argmax`, `periodic_25_rr`, and `lin_tier3_hp_pi` (95% CI `< 0`).
- **C1 (Unified Architecture Dominance)**: Macro-4 beats `gated_lin_tier3_hp` (95% CI `< 0`, max stream regression `<= +0.015`) AND `nl_tier3_hp_shared` (95% CI `< 0`, max stream regression `<= +0.010`).
- **C2 (Conquering E019's Paradox — Beats E016, E017, E018, E019 + Chief Tier + Dual Mechanisms)**: Macro-4 95% CI `< 0` against ALL SEVEN of `e016_naive_tier3`, `e017_scalar_tier3`, `e018_flat_tier3`, `e019_bma_tier3`, `gated_no_chief`, `gated_defer_only` (EM), AND `gated_denoise_only` (routing) — 7 independent paired CIs `< 0`! (Diagnostic ablation `gated_no_honeypot` keeps `p_cur` + smooth `w_aud` + BMA monitor with `use_honeypot=False` to isolate the `+3 B` watchdog honeypot's marginal gain.)
- **C3 (Dynamic Adaptation, De-Biased Chief Calibration, BMA Discovery & Tight-Budget PI Control)**:
  - Macro-4 beats `gated_static_comp` (95% CI `< 0`);
  - Macro-4 beats `gated_fixed_chow` (95% CI `< 0`);
  - Macro-4 late-shift Chief estimate `eta_hat(H2) <= 0.15` AND Chief utilization `h2% >= 2.5%`;
  - Macro-4 late-shift specialist separation `eta_hat(weak) - eta_hat(spec) >= 0.15`;
  - Macro-4 automatic Generalist-vs-Specialist BMA separation `g_gen(H2) - mean(g_gen(H0/H1)) >= 0.15`;
  - Macro-4 Tier-1 specialist routing accuracy (`H0/H1` deferrals) exceeds `e017_scalar_tier3` by `>= +5.0 pp`.
- **C4 (Modular Representation Necessity & Zero-ULP Continuous Preservation)**:
  - Macro-4 beats `gated_nocont` (95% CI `< 0`) AND `covtype < 0`;
  - Macro-4 beats `gated_noent` (95% CI `< 0`) AND `rialto < 0`;
  - Continuous streams (`insects`, `gasdrift`) suffer zero regression vs `gated_noent` (`dCost <= +0.00001`).

---

## 5. Three-Part Independent Audit Protocol

1. **Audit 1**: Independent `CSV -> summary` recomputation (`4,284` rows = `204 × 21`, `.8f` exact 0-diff match) + `<= 8,192 B` cap + SHA-256 hashes.
2. **Audit 2**: Full `81,600 / 81,600` held-out TEST steps bit-exact `gated_off == SingleTier3HPL2D` (`0` mismatches, `0.00000000` diff).
3. **Audit 3**: Read-only `python3 -m genesis.e020 --check` byte-for-byte verification + solo single-process `--bench`.
