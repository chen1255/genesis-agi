# E019 Experiment Plan — 8 KB 4-Domain 3-Tier Heterogeneous Human Team Learning-to-Defer & Automatic Generalist-vs-Specialist Discovery (`v0.20.0`)

> **Status**: FROZEN PROTOCOL — committed standalone strictly BEFORE any E019 implementation, experiment, or test code exists.  
> **Isolation Guarantee**: All architectural design and hyperparameter exploration (Probes #1–#7) ran strictly on the 4 isolated SANDBOX prefixes (`covtype [0:6000)`, `rialto [0:5000)`, `insects [0:6000)`, `gasdrift [0:1910)`). Zero DEV or TEST rows were touched prior to this freeze commit.

---

## 1. Scientific Motivation & Direct Lineage from E018

E018 (`v0.19.0`, DAY 019) proved that a self-verified bounded-Fisher `M × C` specialist monitor under an 8 KB state cap crushes E016 naive deferral (`-0.07065`), crushes E017 scalar monitoring (`-0.03515`, routing accuracy `+11.0 pp`), and delivers zero-ULP (`+0.00000`) continuous-domain entity gating across 81,600 held-out steps. However, E018 honestly archived `FAIL` (`4/5 PASS · #1 Causal`) because two deeper real-world multi-human challenges emerged:

1. **Homogeneous teams vs. real-world multi-tier expert hierarchies**: Real operations centers do not have symmetric `c = 0.15, B = 15%` desks. They combine **cheap rotating Tier-1 specialists** (`H0`, `H1`: low cost `c = 0.15`, `B = 10%` each, `2%` error on specialty / `50%` on non-specialty, swapping shifts every `1,600` steps) with an **expensive, scarce Tier-2 Senior Chief Generalist** (`H2`: `c = 0.55`, `3.67×` specialist cost, `B = 5%`, universal `2%` accuracy across all `C` classes).
2. **Sample-efficiency vs. specialization dilemma**:
   - **E017 scalar monitors** (`1` error rate per desk) learn `H2` fast, but completely destroy `H0/H1` per-class specialization.
   - **E018 flat `M × C` tables** preserve `H0/H1` per-class specialization, but fragment scarce `B_2 = 5%` Chief feedback across `C` independent cells — starving Senior Chief escalation on rare and unseen classes.
3. **Genuine budget scarcity for dual queue-price control**: In E018, combined capacity `30%` exceeded organic deferral demand on calm periods, allowing `fixed_chow` to tie `PI` on the Macro-4 CI (`-0.00528 [-0.01499, +0.00443]`). Under E019's tighter **25% combined capacity (`10% + 10% + 5%`)**, unpriced `fixed_chow` suffers ~28% starvation and severe budget misallocation across tiers, making KKT multi-tier PI dual pricing structurally decisive.

---

## 2. Frozen Environment & Cost Structure

Reuses the exact 4 pinned, dual-SHA-256 verified physical streams (`covtype`, `rialto`, `insects`, `gasdrift`, **81,600 held-out TEST steps**, `204` non-overlapping 400-step blocks) and asymmetric risk weights (`c_rout = 1.0`, `c_crit = 5.0` on `critical_classes(C)`):

| Desk | Role | Review Cost $c_m$ | Budget $B_m$ | Token `(init, cap, target)` | True Error $\eta_{m,k}(t)$ |
|---|---|---:|---:|---|---|
| `H0` (`-1`) | Tier-1 Rotating Specialist A | `0.15` | `10%` | `(4.0, 8.0, 4.0)` | `0.02` on active parity, `0.50` on other (swaps every `1,600` steps) |
| `H1` (`-2`) | Tier-1 Rotating Specialist B | `0.15` | `10%` | `(4.0, 8.0, 4.0)` | Complementary parity to `H0` (swaps every `1,600` steps) |
| `H2` (`-3`) | Tier-2 Senior Chief Generalist | `0.55` | `5%` | `(2.0, 4.0, 2.0)` | Universal `0.02` across all $C$ classes at all steps |

- **Review delay**: `HUMAN_DELAY = 10` steps.
- **Deterministic model-independent noisy label channel**: `_splitmix64((ds_id << 48) ^ (sp_id << 40) ^ (t << 8) ^ (m << 4) ^ 0xE19)`.
- **Passive round-robin baseline (`periodic_25_rr`)**: Defers on `t % 20 in (0, 4, 8, 12, 16)` cycling `(H0, H1, H0, H1, H2)` — exact `10% + 10% + 5% = 25%` capacity match.

---

## 3. Core Candidate Mechanism (`Tier3HierarchicalBMAMonitor` + Exact KKT Multi-Tier PI Router)

### 3.1 BMA-Gated Hierarchical Empirical-Bayes Competence Monitor
For each human desk $m \in \{0, 1, 2\}$, the monitor maintains:
- Per-class specialist layer: $(\eta_{m,k}, h_{m,k})_{k=0}^{C-1}$ (jointly-concave bounded-Fisher updates with local forgetting $\gamma = 0.78$, $h_{\max} = 4.5$, step clip $\pm 0.22$, idle decay `0.996` per autonomous step).
- Desk-level generalist layer: $(\bar\eta_m, \bar h_m)$ (bounded-Fisher scalar updates with $\gamma_{\text{bar}} = 0.88$, $\bar h_{\max} = 8.0$, step clip $\pm 0.14$).
- **Fixed-Share Generalist-vs-Specialist Bayes factor** $g_m \in [0, 1]$ (`+12 B` total across 3 desks, initialized at `0.50`, sharing rate $\alpha_{\text{gen}} = 0.005$):

When delayed human feedback $\tilde y$ from desk $m$ arrives (with tempered audit distribution $p_a = (1 - \varepsilon_a) p_{\text{aud}} + \varepsilon_a / C$, $\varepsilon_a = 0.12$), **strictly BEFORE updating** $(\bar\eta_m, \eta_{m,k})$:

$$L_{\text{gen}}(m) = (1 - \bar\eta_m) p_{a, \tilde y} + \frac{\bar\eta_m}{C - 1}(1 - p_{a, \tilde y})$$
$$L_{\text{spec}}(m) = \sum_{k=0}^{C-1} p_{a,k}\left[(1 - \eta_{m,k})\mathbb{1}_{k = \tilde y} + \frac{\eta_{m,k}}{C - 1}\mathbb{1}_{k \neq \tilde y}\right]$$
$$g_m^{\text{post}} = \frac{g_m L_{\text{gen}}(m)}{g_m L_{\text{gen}}(m) + (1 - g_m) L_{\text{spec}}(m)}, \qquad g_m \leftarrow (1 - \alpha_{\text{gen}}) g_m^{\text{post}} + \frac{\alpha_{\text{gen}}}{2}$$

Then the **BMA-gated hierarchical Empirical-Bayes prior precision** and shrunk competence are:

$$\kappa_{\text{prior}}(m) = \kappa_0 \cdot g_m \cdot \frac{\bar h_m}{\bar h_m + 1.0} \quad (\kappa_0 = 1.50)$$
$$\hat\eta^{\text{EB}}_{m,k} = \frac{h_{m,k}\,\eta_{m,k} + \kappa_{\text{prior}}(m)\,\bar\eta_m}{h_{m,k} + \kappa_{\text{prior}}(m)}, \qquad h^{\text{eff}}_{m,k} = h_{m,k} + \kappa_{\text{prior}}(m)$$

- **Automatic Senior Chief discovery**: On `H2`, universal `2%` accuracy makes $L_{\text{gen}}(2) > L_{\text{spec}}(2)$ across classes, lifting $g_2$ and transferring $\bar\eta_2 \approx 0.02$ to unseen/rare classes (`h_{2,k} = 0`) in ~10 queries.
- **Zero specialist blurring**: On `H0/H1`, per-class mismatches drive $g_0, g_1$ down, and even when $g_m > 0$, precision weighting ensures direct per-class evidence $h_{m,k}$ dominates the prior.
- **Routing LCB & EM anti-poisoning**:
  $$\eta^{\text{route}}_{m,k} = \max\left(0.01,\; \hat\eta^{\text{EB}}_{m,k} - \frac{0.16}{\sqrt{h^{\text{eff}}_{m,k} + 0.5}}\right), \qquad \eta^{\text{EM}}_{m,k} = \hat\eta^{\text{EB}}_{m,k} \cdot \frac{h^{\text{eff}}_{m,k}}{h^{\text{eff}}_{m,k} + 0.80}$$

### 3.2 Exact KKT Multi-Tier PI Routing & 8 KB Binary Codec (`b"GJ"` v1)
- Expected review cost for desk $m$: $R_m(x_t) = c_m + \sum_k w_k p_k \eta^{\text{route}}_{m,k}$.
- Per-desk budget-blind PI shadow price: $\lambda^{\text{eff}}_m = \max\big(0, \lambda_m + 15\,\eta_i\,(\text{target}_m - \text{tokens}_m)/\text{target}_m\big)$.
- Exact KKT decision: defer to $m^* = \arg\max_{m: \text{tokens}_m \ge 1} \big(R_{\text{auto}}(x_t) - R_m(x_t) - \lambda^{\text{eff}}_m\big)$ iff positive; else act autonomously with $a^* = \arg\max_k w_k p_k$.
- Lazy zero-ULP key-presence EntitySketch gating (exact `+0.00000` on continuous `insects` and `gasdrift`).
- Binary state cap: `STATE_CAP_BYTES = 8192` (`STATE_MAGIC = b"GJ"`, `STATE_VERSION = 1`). Worst-case `rialto (C=10, d=27)` exact packed size = **`8,076 B <= 8,192 B`** (`116 B` headroom).

---

## 4. Symmetric 12-Config DEV Selection & 20-Model Suite

All 4 tuned model families share identical 12-config DEV grids (minimizing Macro-4 DEV mean cost, zero TEST peeking):
- `lin_tier3_l2d_pi` (3 × 2 × 2 = 12), `gated_lin_tier3_l2d` (2 × 2 × 3 = 12), `nl_tier3_l2d_shared` & `nl_tier3_l2d_per_stream` (2 × 2 × 3 = 12), `gated_tier3_l2d_pi` (2 × 2 × 3 = 12).

Full 20-model suite (`19` causal + `1` non-causal oracle):
`never_abstain_argmax`, `periodic_25_rr`, `lin_tier3_l2d_pi`, `gated_lin_tier3_l2d`, `nl_tier3_l2d_shared`, `nl_tier3_l2d_per_stream`, `gated_off`, `e016_naive_tier3`, `e017_scalar_tier3`, `e018_flat_tier3`, `gated_static_comp`, `gated_no_lcb`, `gated_no_chief`, `gated_defer_only`, `gated_denoise_only`, `gated_fixed_chow`, `gated_nocont`, `gated_noent`, `gated_tier3_l2d_pi`, `oracle_tier3_router`.

---

## 5. Pre-Registered Pass/Fail Criteria (All 5 Must Pass; Paired Block 95% CI, Negative Favors Candidate)

- **C0 (System & Operational Sanity)**:
  - `peak_B <= 8,192 B` across all 4 streams;
  - Realized deferral rate `<= max_allowed_per_human_rate(m, n_steps)` for every desk $m \in \{0, 1, 2\}$;
  - Macro-4 beats `never_abstain_argmax`, `periodic_25_rr`, and `lin_tier3_l2d_pi` (95% CI `< 0`).
- **C1 (Unified Architecture Dominance — Zero Structural Regression)**:
  - Macro-4 beats `gated_lin_tier3_l2d` (95% CI `< 0`) with max per-stream regression `<= +0.015`;
  - Macro-4 beats `nl_tier3_l2d_shared` (95% CI `< 0`) with max per-stream regression `<= +0.010`.
- **C2 (Multi-Tier Breakthrough — Beats E016, E017, E018 & Proves Chief Tier + Dual Mechanism)**:
  - Macro-4 beats `e016_naive_tier3` (95% CI `< 0`);
  - Macro-4 beats `e017_scalar_tier3` (95% CI `< 0`);
  - Macro-4 beats `e018_flat_tier3` (95% CI `< 0`, proving hierarchical BMA beats E018 flat `M × C`!);
  - Macro-4 beats `gated_no_chief` (95% CI `< 0`, proving expensive `3.67×` scarce Senior Chief `H2` yields net cost savings!);
  - Macro-4 beats BOTH `gated_defer_only` (95% CI `< 0`, EM anti-poisoning) AND `gated_denoise_only` (95% CI `< 0`, Bayes routing).
- **C3 (Dynamic Shift Adaptation, Automatic BMA Discovery & Tight-Budget PI Control)**:
  - Macro-4 beats `gated_static_comp` (95% CI `< 0`);
  - Macro-4 beats `gated_fixed_chow` (95% CI `< 0`, proving PI dual pricing under tight 25% 3-tier capacity!);
  - Macro-4 late-shift specialist separation $\hat\eta_{\text{weak}} - \hat\eta_{\text{spec}} \ge 0.15$;
  - Macro-4 automatic Generalist-vs-Specialist BMA separation $g_{\text{gen}}(H_2) - \frac{1}{2}(g_{\text{gen}}(H_0) + g_{\text{gen}}(H_1)) \ge 0.15$;
  - Macro-4 Tier-1 specialist routing accuracy (`H0/H1` deferrals only) exceeds `e017_scalar_tier3` by `>= +5.0 pp`.
- **C4 (Modular Representation Necessity & Zero-ULP Continuous Preservation)**:
  - Macro-4 beats `gated_nocont` (95% CI `< 0`) AND `covtype` improves (`< 0`);
  - Macro-4 beats `gated_noent` (95% CI `< 0`) AND `rialto` improves (`< 0`);
  - Continuous domains (`insects`, `gasdrift`) suffer zero regression vs `gated_noent` (`dCost <= +0.00001`).

---

## 6. Three-Part Independent Audit Protocol

1. **Audit 1**: Independent recomputation of every metric, paired block 95% CI, C0–C4 decision, and `<= 8,192 B` cap directly from `results/e019/runs.csv` (`.8f` cost precision -> **0-diff exact** match to `summary.txt`) + SHA-256 verification.
2. **Audit 2**: Full `81,600 / 81,600` held-out TEST steps bit-exact `gated_off == SingleTier3L2D` equivalence across all 4 streams (`0` decision mismatches, `0.00000000` cost diff).
3. **Audit 3**: Read-only `python3 -m genesis.e019 --check` byte-for-byte verification + solo single-process `--bench` per-step latency.
