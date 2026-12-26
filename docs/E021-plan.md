# E021 Experiment Plan — 8 KB 4-Domain Surplus-Only Conviction-Triggered Conditional Honeypot & De-Biased Tier-3 L2D (`v0.22.0`)

> **Status**: FROZEN PROTOCOL — committed standalone strictly BEFORE any E021 implementation, experiment, or test code exists.  
> **Isolation Guarantee**: All architectural exploration (Probes #1–#4) ran strictly on the 4 isolated SANDBOX prefixes (`covtype [0:6000)`, `rialto [0:5000)`, `insects [0:6000)`, `gasdrift [0:1910)`). Zero DEV or TEST rows were touched prior to this freeze commit.

---

## 1. Scientific Motivation: Solving E020's Unconditional Honeypot Tax While Keeping Epistemic Perfection

E020 (`v0.21.0`, DAY 021) produced two decisive empirical findings on the 81,600-step 4-domain 3-tier heterogeneous human team benchmark (`M = 3`: cheap rotating specialists `H0/H1` `c = 0.15, B = 10%×2, 2%/50%` swap/`1,600` steps + expensive scarce Senior Chief generalist `H2` `c = 0.55 [3.67×], B = 5%, eta = 2%`; total `B = 25%`, `D = 10`, `5×` critical risk, `<= 8,192 B` binary state cap):

1. **De-Biased Confidence-Gated Self-Auditing Alone (`gated_no_honeypot`, `+0 B`) Conquered Decision Cost**: Using causal post-delay logits `p_cur` + smooth excess-confidence audit weighting `w_aud` alone achieved Macro-4 **`0.33736`** (#1 causal across all 20 models, beating ALL 9 C2/C3 baselines with 95% CIs strictly `< 0`, and coming within `+0.00164` of the non-causal Oracle on `rialto`!), missing ONLY `h2_eta <= 0.15` (`0.18` Macro-4, `0.28` on `gasdrift`).
2. **Unconditional Periodic Honeypot (`HP_PERIOD = 200`, `gated_tier3_hp_pi`) Perfected Epistemic Calibration at a `+0.00723` Quota Crowding-Out Tax**: Firing unconditionally every `200` steps even when a desk was already healthy (`h2_eta = 0.04` on `covtype`) consumed `6.6%` of Chief `H2`'s scarce `5%` budget (`hp2 = 0.33%`), pushed up PI shadow price `lam_dual[2]`, and crowded out `5×`-critical escalations across all 4/4 streams.

E021 keeps the **EXACT same 4-domain 81,600-step environment, deterministic `0xE19` noisy human channel, symmetric 12-config DEV grids, and exact `8,090 B` (`+0 B` extra!) binary state budget** to test two control-theoretic upgrades head-to-head against E016, E017, E018, E019, E020 (`e020_uncond_hp_tier3`), AND `gated_no_honeypot`.

---

## 2. Two Control-Theoretic Upgrades (`+0 B` Extra → Still `8,090 B <= 8,192 B`)

1. **Surplus-Only Token Guard (Zero Upward PI Dual-Price Shock)**:
   A routine honeypot spot-check on desk $m$ is permitted ONLY when desk $m$ holds an **idle surplus buffer strictly above its PI target**:
   $$\text{tokens}_t[m] \ge \text{TOKEN\_TARGET}[m] + 1.0 \quad (\text{i.e., } H0/H1 \ge 5.0,\; H2 \ge 3.0).$$
   - Because subtracting `1.0` leaves $\text{tokens}_{\text{after}}[m] \ge \text{TOKEN\_TARGET}[m]$, the PI queue error $(\text{target}_m - \text{tokens}_{\text{after}}[m])/\text{target}_m \le 0$ creates **mathematically ZERO upward pressure on $\lambda_{\text{dual}}[m]$** and preserves the full target reserve (`4.0 / 4.0 / 2.0` tokens) for immediate `5×`-critical bursts!
   - Any falsely convicted / locked-out desk naturally stops receiving organic escalations and fills to `TOKEN_CAP[m] = 2 * TOKEN_TARGET[m]` (`8.0 / 8.0 / 4.0`), automatically unlocking zero-opportunity-cost surplus rescue.
2. **Symmetric Conviction-Triggered / Low-Evidence Conditional Gate (`+0 B`, Zero Desk-Index Hardcoding)**:
   When KKT picks an autonomous routine action (`cw[a_star] <= 1.5`, `p_cal[a_star] >= HP_TAU_FIRE = 0.78`), desk $m$'s expired watchdog (`hp_cd[m] == 0`) fires ONLY IF desk $m$ exhibits **suspected false conviction across all classes OR insufficient generalist evidence**:
   $$\text{needs\_hp}(m) \iff \Big(\hat{\bar{\eta}}_m > 0.14 \;\wedge\; \min_{k} \hat{\eta}^{\text{EB}}_{m,k} > 0.14\Big) \;\lor\; \big(\bar{h}_m < 1.5\big).$$
   - A healthy rotating specialist (`min_k ≈ 0.04`) and a healthy Chief (`eta_bar ≈ 0.06`) pay **0.00% honeypot tax**!
   - Any desk falsely convicted across all classes (Chief `H2` under tail bias, or `H0/H1` right after a shift swap) triggers fast rescue (`HP_PERIOD = 120` steps) using strictly idle surplus tokens, then immediately goes silent once calibrated (`hp2` drops `~20×–39×` vs E020 in isolated SANDBOX!).

---

## 3. Binary State Budget (`b"GL"` v1, Hard Cap `8,192 B`)

- Identical worst-case `rialto (C=10, d=27)` size to E020: **`8,090 B <= 8,192 B`** (`+0 B` extra, `102 B` free headroom).
- Exact lazy zero-ULP key-presence EntitySketch gating preserved (`+0.00000` on `insects` and `gasdrift`).
- Frozen E021 constants (from isolated SANDBOX Probes #1–#4):
  - Monitor: `MON_LCB_C = 0.10`, `MON_KAPPA_0 = 2.00`, `MON_ALPHA_GEN = 0.005`, `MON_AUD_WPOW = 1.50`, `MON_AUD_PFULL = 0.80`, `MON_IDLE_BAR_DECAY = 0.999`.
  - Conditional Honeypot: `HP_PERIOD = 120`, `HP_INIT_CD = 50`, `HP_TAU_FIRE = 0.78`, `HP_TAU_RESET = 0.60`, `HP_TOK_RESERVE = 1.0` (above `TOKEN_TARGET[m]`), `HP_TAU_SUSP = 0.14`, `HP_H_UNC_MIN = 1.50`.
  - Legacy E020 benchmark constants preserved verbatim: `HP_PERIOD_E020 = 200`, `HP_TOK_FRAC_E020 = 0.50`.

---

## 4. Pre-Registered 22-Model Suite & C0–C4 Pass/Fail Criteria

22 models (`21` causal + `1` non-causal oracle upper bound):
`never_abstain_argmax`, `periodic_25_rr`, `lin_tier3_chp_pi`, `gated_lin_tier3_chp`, `nl_tier3_chp_shared`, `nl_tier3_chp_per_stream`, `gated_off`, `e016_naive_tier3`, `e017_scalar_tier3`, `e018_flat_tier3`, `e019_bma_tier3`, `e020_uncond_hp_tier3`, `gated_no_honeypot`, `gated_static_comp`, `gated_no_chief`, `gated_defer_only`, `gated_denoise_only`, `gated_fixed_chow`, `gated_nocont`, `gated_noent`, `gated_tier3_chp_pi`, `oracle_tier3_router`.

All 5 criteria must pass for overall `PASS` (paired block 95% CI, negative favors `gated_tier3_chp_pi`):
- **C0 (System & Operational Sanity)**: `max_causal_B <= 8,192 B`; hard per-desk budgets `B=(10%, 10%, 5%)` strictly obeyed (including honeypots!) across all 22 models & 4 streams; Macro-4 beats `never_abstain_argmax`, `periodic_25_rr`, and `lin_tier3_chp_pi` (95% CI `< 0`).
- **C1 (Unified Architecture Dominance)**: Macro-4 beats `gated_lin_tier3_chp` (95% CI `< 0`, max stream regression `<= +0.015`) AND `nl_tier3_chp_shared` (95% CI `< 0`, max stream regression `<= +0.010`).
- **C2 (Full 5-Generation Dominance + Chief Tier + Dual Mechanisms)**: Macro-4 95% CI `< 0` against ALL SEVEN of `e016_naive_tier3`, `e017_scalar_tier3`, `e018_flat_tier3`, `e019_bma_tier3`, `gated_no_chief`, `gated_defer_only` (EM), AND `gated_denoise_only` (routing) — 7 independent paired CIs `< 0`! (Diagnostic comparisons against `e020_uncond_hp_tier3` and `gated_no_honeypot` are also reported verbatim.)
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

1. **Audit 1**: Independent `CSV -> summary` recomputation (`4,488` rows = `204 × 22`, `.8f` exact 0-diff match) + `<= 8,192 B` cap + SHA-256 hashes.
2. **Audit 2**: Full `81,600 / 81,600` held-out TEST steps bit-exact `gated_off == SingleTier3CHPL2D` (`0` mismatches, `0.00000000` diff).
3. **Audit 3**: Read-only `python3 -m genesis.e021 --check` byte-for-byte verification + solo single-process `--bench`.
