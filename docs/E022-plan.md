# E022 Experiment Plan — 8 KB 4-Domain Exact Outlier-Robust Mixture Self-Auditing for 3-Tier Human Teams (`v0.23.0`)

> **Status**: FROZEN PROTOCOL — committed standalone strictly BEFORE any E022 implementation, experiment, or test code exists.  
> **Isolation Guarantee**: All architectural exploration and root-cause diagnostics (Probes #1–#11) ran strictly on the 4 isolated SANDBOX prefixes (`covtype [0:6000)`, `rialto [0:5000)`, `insects [0:6000)`, `gasdrift [0:1910)`). Zero DEV or TEST rows were touched prior to this freeze commit.

---

## 1. Scientific Discovery: The `MON_EPS_AUDIT` Phantom-Class False-Conviction Bug (E018–E021)

Isolated SANDBOX diagnostics across E019–E021 uncovered a subtle, silent mathematical bug that had persisted across four generations (`E018`, `E019`, `E020`, `E021`) inside the self-audited human competence monitor:

1. **The Flawed Smoothed-Prior Formulation (`E018–E021`)**:
   To guard against overconfident AI errors when auditing delayed human labels $\tilde{y}$, E018–E021 smoothed the audit class distribution uniformly *before* computing per-class likelihood gradients:
   $$p_a[k] = (1 - \epsilon_a)\, p_{\text{audit}}[k] + \frac{\epsilon_a}{C}, \qquad \epsilon_a = \text{MON\_EPS\_AUDIT} = 0.12.$$
   Although intended only as a denominator safeguard, injecting $\frac{\epsilon_a}{C} \in [0.012, 0.020]$ directly into $p_a[k]$ assigned **non-zero phantom probability to every unseen or zero-probability class $k$** ($p_{\text{audit}}[k] = 0$).
2. **Algebraic Proof of Phantom-Class False Conviction**:
   Whenever a desk errs on a frequent class ($L_{\text{spec}}$ small, $1/L_{\text{spec}} \gg 1$), the gradient on every *unrelated* class $k \neq \tilde{y}$ receives a strictly positive phantom error push:
   $$g_k = +w_{\text{aud}}\,\frac{p_a[k] / (C - 1)}{L_{\text{spec}}} \ge +w_{\text{aud}}\,\frac{\epsilon_a / (C(C-1))}{L_{\text{spec}}} > 0.$$
   Controlled algebraic verification confirmed that feeding 40 disagreements exclusively on Class 1 ($p_{\text{audit}} = [0.05, 0.95, 0, 0, 0, 0, 0]$) drives **all five completely unseen classes $\{2,3,4,5,6\}$** from $\eta = 0.12$ to **$\eta = 0.57$** with fake precision $h = 1.59$! On imbalanced streams (`covtype` Shift 0 has zero samples of classes $\{2,3,5,6\}$), this falsely convicted both `H0` and `H1` to `0.44–0.53` on unseen strong classes, while simultaneously inflating Chief `H2`'s cross-class noise estimates and weakening true-agreement exoneration (shrinking $p_a[\tilde{y}]$ from $1.0$ to $0.88$).

---

## 2. Exact First-Principles Remedy: Outlier-Robust Mixture Likelihood (`-3 B` vs E020/E021, Zero Honeypots, Zero New Hyperparameters)

E022 keeps the **exact same 4-domain 81,600-step 3-tier human team benchmark** (`M = 3`: rotating cheap specialists `H0/H1` `c = 0.15, B = 10%×2, 2%/50%` swap/`1,600` steps + scarce expensive Senior Chief generalist `H2` `c = 0.55 [3.67×], B = 5%, eta = 2%`; total `B = 25%`, `D = 10`, `5×` critical risk), **identical deterministic `0xE19` noisy human channel**, **identical symmetric 12-config DEV grids**, and **zero new hyperparameters** ($\epsilon_a = 0.12$, $w_{\text{pow}} = 1.50$, $p_{\text{full}} = 0.80$, $c_{\text{LCB}} = 0.10$, $\kappa_0 = 2.00$ all unchanged from E020), replacing the flawed smoothed-prior likelihood with the **Exact Outlier-Robust Mixture Likelihood**:

$$L_{\text{gen}}^{\text{rob}}(\tilde{y} \mid p_{\text{audit}}, \bar{\eta}_m) = (1 - \epsilon_a)\!\left[(1 - \bar{\eta}_m)\,p_{\text{audit}}[\tilde{y}] + \frac{\bar{\eta}_m}{C - 1}\,(1 - p_{\text{audit}}[\tilde{y}])\right] + \frac{\epsilon_a}{C},$$

$$L_{\text{spec}}^{\text{rob}}(\tilde{y} \mid p_{\text{audit}}, \boldsymbol{\eta}_m) = (1 - \epsilon_a) \sum_{k=0}^{C-1} p_{\text{audit}}[k]\,P(\tilde{y} \mid Y=k, \eta_{m,k}) + \frac{\epsilon_a}{C}.$$

Because the uniform outlier component $\frac{\epsilon_a}{C}$ is **independent of $\bar{\eta}_m$ and $\boldsymbol{\eta}_m$**, its exact analytical partial derivative is identically zero:

$$\frac{\partial \log L_{\text{gen}}^{\text{rob}}}{\partial \bar{\eta}_m} = \frac{(1 - \epsilon_a)\!\left(\frac{1 - p_{\text{audit}}[\tilde{y}]}{C - 1} - p_{\text{audit}}[\tilde{y}]\right)}{L_{\text{gen}}^{\text{rob}}},$$

$$\frac{\partial \log L_{\text{spec}}^{\text{rob}}}{\partial \eta_{m,k}} = \frac{(1 - \epsilon_a)\,p_{\text{audit}}[k]}{L_{\text{spec}}^{\text{rob}}} \cdot \begin{cases} -1 & k = \tilde{y}, \\ +\frac{1}{C - 1} & k \neq \tilde{y}, \end{cases}$$

with per-class local forgetting $\gamma_{\text{loc},k} = 1 - (1 - \gamma)(1 - \epsilon_a)p_{\text{audit}}[k]\,w_{\text{aud}}$ and bounded Fisher curvature $g^2_k = w_{\text{aud}}(1 - \epsilon_a)p_{\text{audit}}[k]\min(h_{\text{cap}}, 1/\max(0.05, \eta_{m,k}(1-\eta_{m,k})))$ (skipped identically when $p_{\text{audit}}[k] \le 10^{-7}$).

### Three Simultaneous Consequences Verified in Isolated SANDBOX (Probes #9–#11)
1. **Exact Zero Phantom Drift**: Unseen/zero-probability classes ($p_{\text{audit}}[k] = 0$) incur `0.00000000` gradient, `0.00000000` fake precision, and `0.00000000` phantom forgetting.
2. **Honeypot-Free Chief Calibration (`0.00%` Crowding-Out Tax, `-3 B` State)**: The exact outlier floor $\frac{\epsilon_a}{C}$ in the denominator $L^{\text{rob}}$ absorbs AI tail overconfidence without attenuating true-agreement exoneration or polluting cross-class estimates — bringing Chief `H2` calibration to `h2_eta <= 0.14` on all 4 SANDBOX domains (`0.112` Macro-4) and `gGap = +0.267` with **zero honeypots** (`0.00%` quota tax, zero PI disturbances)!
3. **Gain-Invariant Decision Optimality**: Across all 4 tested `(lr_nl, lam0_nl, eta_i)` SANDBOX configurations, `gated_tier3_rob_pi` achieved the lowest Macro-4 cost (`0.36481`), highest specialist routing accuracy (`60.8%`), and largest margin over every prior generation (`E016–E020`) and every surgical ablation.

---

## 3. Binary State Budget (`b"GM"` v1, Hard Cap `8,192 B`)

- Primary candidate **`gated_tier3_rob_pi`** (`hp_mode = "none"`, no `hp_cd` array needed): exact worst-case `rialto (C=10, d=27)` size **`8,087 B <= 8,192 B`** (`-3 B` smaller than E020/E021's `8,090 B`, `105 B` free headroom!).
- Honeypot comparison baselines (`e020_uncond_hp_tier3`, `e021_cond_hp_tier3`, `gated_rob_uncond_hp`): exact worst-case `rialto` size **`8,090 B <= 8,192 B`**.
- Lazy zero-ULP key-presence EntitySketch gating preserved verbatim (`+0.00000` on `insects` and `gasdrift`).
- All E020 monitor hyperparameters preserved verbatim (`MON_EPS_AUDIT = 0.12`, `MON_LCB_C = 0.10`, `MON_KAPPA_0 = 2.00`, `MON_ALPHA_GEN = 0.005`, `MON_AUD_WPOW = 1.50`, `MON_AUD_PFULL = 0.80`, `MON_IDLE_BAR_DECAY = 0.999`).

---

## 4. Pre-Registered 24-Model Suite & C0–C4 Pass/Fail Criteria

24 models (`23` causal + `1` non-causal oracle upper bound):
`never_abstain_argmax`, `periodic_25_rr`, `lin_tier3_rob_pi`, `gated_lin_tier3_rob`, `nl_tier3_rob_shared`, `nl_tier3_rob_per_stream`, `gated_off`, `e016_naive_tier3`, `e017_scalar_tier3`, `e018_flat_tier3`, `e019_bma_tier3`, `e020_uncond_hp_tier3`, `e021_cond_hp_tier3`, `gated_legacy_pa_nohp`, `gated_rob_uncond_hp`, `gated_static_comp`, `gated_no_chief`, `gated_defer_only`, `gated_denoise_only`, `gated_fixed_chow`, `gated_nocont`, `gated_noent`, `gated_tier3_rob_pi`, `oracle_tier3_router`.

Note the two dedicated E022 surgical diagnostics:
- `gated_legacy_pa_nohp`: identical to `gated_tier3_rob_pi` (zero honeypots, same DEV hyperparams) **except** reverting ONLY the 1-line Exact Outlier-Robust Mixture Derivative back to E018–E021's flawed `pa[k]` formula — cleanly isolating the causal impact of fixing the phantom-class bug.
- `gated_rob_uncond_hp`: identical to `gated_tier3_rob_pi` **except** re-enabling E020's unconditional watchdog honeypot (`HP_PERIOD = 200`) — cleanly testing whether any honeypot remains helpful or harmful once phantom-class drift is eliminated.

All 5 criteria must pass for overall `PASS` (paired block 95% CI, negative favors `gated_tier3_rob_pi`; 100% identical thresholds to E020/E021, zero weakening):
- **C0 (System & Operational Sanity)**: `max_causal_B <= 8,192 B`; hard per-desk budgets `B=(10%, 10%, 5%)` strictly obeyed across all 24 models & 4 streams; Macro-4 beats `never_abstain_argmax`, `periodic_25_rr`, and `lin_tier3_rob_pi` (95% CI `< 0`, with all 4 streams independently `< 0` vs `lin_tier3_rob_pi`).
- **C1 (Unified Architecture Dominance)**: Macro-4 beats `gated_lin_tier3_rob` (95% CI `< 0`, max stream regression `<= +0.015`) AND `nl_tier3_rob_shared` (95% CI `< 0`, max stream regression `<= +0.010`).
- **C2 (Full Multi-Generation Dominance + Chief Tier + Dual Mechanisms)**: Macro-4 95% CI `< 0` against ALL SEVEN of `e016_naive_tier3`, `e017_scalar_tier3`, `e018_flat_tier3`, `e019_bma_tier3`, `gated_no_chief`, `gated_defer_only` (EM), AND `gated_denoise_only` (routing) — 7 independent paired CIs `< 0`! (Diagnostic comparisons against `e020_uncond_hp_tier3`, `e021_cond_hp_tier3`, `gated_legacy_pa_nohp`, and `gated_rob_uncond_hp` are also reported verbatim.)
- **C3 (Dynamic Adaptation, Honeypot-Free Chief Calibration, BMA Discovery & Tight-Budget PI Control)**:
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

1. **Audit 1**: Independent `CSV -> summary` recomputation (`4,896` rows = `204 × 24`, `.8f` exact 0-diff match) + `<= 8,192 B` cap + SHA-256 hashes.
2. **Audit 2**: Full `81,600 / 81,600` held-out TEST steps bit-exact `gated_off == SingleTier3RobL2D` (`0` mismatches, `0.00000000` diff).
3. **Audit 3**: Read-only `python3 -m genesis.e022 --check` byte-for-byte verification + solo single-process `--bench`.
