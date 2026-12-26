"""Frozen E019 protocol: 8 KB 4-Domain 3-Tier Heterogeneous Human Team Learning-to-Defer
& Automatic Generalist-vs-Specialist Discovery.

Committed strictly BEFORE any E019 model, experiment, or test code exists.
Advances beyond E018's homogeneous-cost, homogeneous-budget M = 2 specialist team (`c=0.15, B=15%` each)
to a realistic, genuinely budget-scarce 3-tier heterogeneous human team (`M = 3`, total `B = 25%`)
across all 4 real physical domains (81,600 held-out TEST steps) under a hard 8,192 B recoverable
binary state cap (`b"GJ"` v1), 5x asymmetric critical risk (`c_crit=5.0, c_rout=1.0`), and `D = 10`
review delay:

  1. 3-Tier Heterogeneous-Cost, Heterogeneous-Budget Human Team (`M = 3`, `B = 25%` combined):
     - `H0` & `H1` (Tier-1 Cheap Rotating Specialists): `c_rev = 0.15`, `B_m = 10%` each,
       complementary per-class expertise (`eta_spec = 0.02` vs `eta_weak = 0.50`) with unannounced
       desk role swaps every `SHIFT_PERIOD = 1,600` steps.
     - `H2` (Tier-2 Expensive Scarce Senior Chief Generalist): `c_rev = 0.55` (`3.67x` specialist
       cost), `B_2 = 5%`, universal `eta_chief = 0.02` across ALL `C` classes at all steps.
     Under exact KKT Lagrangian economics (`R_m(x) = c_m + sum_k w_k p_k eta_{m,k}`), `H2`
     dominates wrong specialists on every class (`0.57 vs 0.65` routine; `0.65 vs 2.65` critical)
     and wins ambiguous cross-parity critical cases, while right cheap specialists `H0/H1` win
     primary routine and specialist-matched critical reviews (`0.17 / 0.25`).
  2. BMA-Gated Hierarchical Empirical-Bayes Competence Monitor (`Tier3HierarchicalBMAMonitor`):
     Flat `M x C` tables (E018) fragment scarce `B_2 = 5%` Chief feedback across `C` independent
     cells, while naive scalar monitors (E017) destroy `H0/H1` specialty. E019 equips each desk `m`
     with a desk-level generalist model `(eta_bar[m], h_bar[m])`, a per-class specialist matrix
     `(eta[m][k], h[m][k])`, and a single 4-byte Fixed-Share Bayes factor `g_gen[m] in [0, 1]`
     updated by exact prequential predictive likelihood ratio `L_gen(m) vs L_spec(m)` BEFORE
     parameter updates. The resulting hierarchical Empirical-Bayes prior precision
     `kappa_prior(m) = kappa_0 * g_gen[m] * h_bar[m] / (h_bar[m] + 1.0)` instantly transfers Chief
     `H2`'s universal `2%` competence to rare/unseen classes while yielding to direct per-class
     evidence `h[m][k]` on rotating specialists `H0/H1` — fitting in `8,076 B <= 8,192 B` on
     worst-case `rialto (C=10, d=27)` with 116 B free headroom.
  3. Exact KKT Multi-Tier Dual-Price Router + Class-Conditional EM Anti-Poisoning + Zero-ULP Gating:
     Routes to `argmax_m (R_auto(x) - R_m(x) - lam_eff[m])` iff positive and `tokens[m] >= 1.0`,
     with per-desk budget-blind PI queue-length controllers, per-expert class-conditional EM
     posteriors, 8 B OnlineTempScalerEM, and lazy zero-ULP key-presence EntitySketch gating.
"""

from __future__ import annotations

from genesis import protocol18 as p18
from genesis.protocol10 import MultiClassDatasetSpec

# --- Reuse the 4 pinned, dual-SHA-256 verified real-world streams (81,600 held-out TEST steps) ---
DATASETS: tuple[MultiClassDatasetSpec, ...] = p18.DATASETS
DATASET_MAP: dict[str, MultiClassDatasetSpec] = p18.DATASET_MAP
DATASET_NAMES: tuple[str, ...] = p18.DATASET_NAMES
DATASET_IDS: dict[str, int] = p18.DATASET_IDS
SPLIT_IDS: dict[str, int] = p18.SPLIT_IDS

# --- 3-Tier Multi-Human Action Space & Asymmetric Critical-Risk Cost Matrix ---
# Decision >= 0: autonomous class prediction a_t in {0..C-1}.
# Decision < 0: defer to human desk m = -(decision + 1) in {0, 1, 2}.
M_HUMANS: int = 3
DEFER_H0: int = -1
DEFER_H1: int = -2
DEFER_H2: int = -3


def defer_action(m: int) -> int:
    if not (0 <= m < M_HUMANS):
        raise ValueError(f"invalid desk index: {m}")
    return -(m + 1)


def defer_expert_index(decision: int) -> int:
    m = -(decision + 1)
    if not (0 <= m < M_HUMANS):
        raise ValueError(f"not a Tier-3 deferral action: {decision}")
    return m


# Per-desk review overhead (H0/H1 cheap rotating specialists; H2 expensive scarce Senior Chief)
COST_REVIEW_BY_HUMAN: tuple[float, float, float] = (0.15, 0.15, 0.55)
COST_ROUTINE: float = 1.00
COST_CRITICAL: float = 5.00

critical_classes = p18.critical_classes
class_miss_weights = p18.class_miss_weights

# --- Non-Stationary 3-Tier Heterogeneous Team Channel ---
SHIFT_PERIOD: int = 1600        # 4 blocks per shift (unannounced role swap between H0 and H1)
ETA_SPEC: float = 0.02          # Specialist error rate on specialty classes (98% accurate)
ETA_WEAK: float = 0.50          # Weak error rate on non-specialty classes (50% wrong)
ETA_CHIEF: float = 0.02         # Senior Chief H2 universal error rate across all classes (98% accurate)

_splitmix64 = p18._splitmix64


def true_tier3_eta_matrix(
    step_idx: int,
    n_classes: int,
) -> tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...]]:
    """True exogenous per-(desk, class) error matrix at step t (unobserved by causal models)."""
    swapped = ((step_idx // SHIFT_PERIOD) % 2) == 1
    e0: list[float] = []
    e1: list[float] = []
    for k in range(n_classes):
        is_even = (k % 2) == 0
        h0_is_spec = (not is_even) if swapped else is_even
        e0.append(ETA_SPEC if h0_is_spec else ETA_WEAK)
        e1.append(ETA_WEAK if h0_is_spec else ETA_SPEC)
    e2 = [ETA_CHIEF] * n_classes
    return tuple(e0), tuple(e1), tuple(e2)


def sample_tier3_label(
    ds_name: str,
    split_name: str,
    step_idx: int,
    desk_m: int,
    y_true: int,
    n_classes: int,
) -> tuple[int, bool]:
    """Deterministic, model-independent noisy label channel for desk m in {0, 1, 2}."""
    if not (0 <= desk_m < M_HUMANS):
        raise ValueError(f"invalid desk_m: {desk_m}")
    eta = true_tier3_eta_matrix(step_idx, n_classes)[desk_m][y_true]
    ds_id = DATASET_IDS[ds_name]
    sp_id = SPLIT_IDS[split_name]
    seed = (ds_id << 48) ^ (sp_id << 40) ^ (step_idx << 8) ^ (desk_m << 4) ^ 0xE19
    h1 = _splitmix64(seed)
    u = (h1 & 0xFFFFFFFFFFFF) / float(1 << 48)
    if u >= eta:
        return y_true, False
    h2 = _splitmix64(h1 ^ 0x5A5A5A5A5A5A5A5A)
    offset = 1 + (h2 % (n_classes - 1))
    return (y_true + offset) % n_classes, True


# --- Hard Per-Desk Token-Bucket Budgets (25% Combined: 10% H0 + 10% H1 + 5% H2) & Delay ---
BUDGET_PER_HUMAN: tuple[float, float, float] = (0.10, 0.10, 0.05)
TOKEN_INIT: tuple[float, float, float] = (4.0, 4.0, 2.0)
TOKEN_CAP: tuple[float, float, float] = (8.0, 8.0, 4.0)
TOKEN_TARGET: tuple[float, float, float] = (4.0, 4.0, 2.0)
HUMAN_DELAY: int = 10

# Passive 25% round-robin matching exact per-desk budget shares: 5-in-20 steps cycling (H0, H1, H0, H1, H2)
PERIODIC_MOD: int = 20
PERIODIC_SLOTS: tuple[int, ...] = (0, 4, 8, 12, 16)
PERIODIC_RR_CYCLE: tuple[int, ...] = (0, 1, 0, 1, 2)


def max_allowed_per_human_rate(desk_m: int, n_steps: int) -> float:
    """Exact hard upper bound on realized deferral rate for desk m enforced by its token bucket."""
    if not (0 <= desk_m < M_HUMANS):
        raise ValueError(f"invalid desk_m: {desk_m}")
    return (int(TOKEN_INIT[desk_m] + BUDGET_PER_HUMAN[desk_m] * n_steps) / n_steps) + 1e-9


# --- Self-Verified BMA-Gated Hierarchical Empirical-Bayes Competence Monitor Constants ---
MON_ETA_INIT: float = 0.12
MON_ETA_MIN: float = 0.01
MON_ETA_MAX: float = 0.65

# Per-class specialist layer (jointly-concave bounded-Fisher)
MON_GAMMA: float = 0.78
MON_H_PRIOR: float = 1.0
MON_H_STEP_CAP: float = 2.5
MON_H_MAX: float = 4.5
MON_STEP_CLIP: float = 0.22
MON_IDLE_H_DECAY: float = 0.996

# Desk-level generalist layer + Fixed-Share BMA hierarchical prior
MON_H_BAR_GAMMA: float = 0.88
MON_H_BAR_MAX: float = 8.0
MON_H_BAR_PRIOR: float = 1.5
MON_STEP_CLIP_BAR: float = 0.14
MON_G_GEN_INIT: float = 0.50
MON_ALPHA_GEN: float = 0.005
MON_KAPPA_0: float = 1.50
MON_H_BAR_SHRINK: float = 1.0

# Routing LCB optimism & EM anti-poisoning shrinkage
MON_LCB_C: float = 0.16
MON_LCB_C_FLAT_E018: float = p18.MON_LCB_C  # 0.18 preserved verbatim for fair e018_flat_tier3 baseline
MON_EM_SHRINK: float = 0.80
MON_EPS_AUDIT: float = 0.12
MON_BETA_AUD_CAP: float = 0.90
MON_MIN_AUT: int = 30
MON_MIN_ACC: float = 0.45
MON_ACC_EMA_FLOOR: float = 0.03
SKETCH_CLEAN_POST_MIN: float = 0.35

# E017 scalar-monitor baseline constants (preserved verbatim for fair e017_scalar_tier3 benchmark)
SCALAR_GAMMA: float = p18.SCALAR_GAMMA
SCALAR_H_PRIOR: float = p18.SCALAR_H_PRIOR
SCALAR_STEP_CLIP: float = p18.SCALAR_STEP_CLIP
SCALAR_EPS_AUDIT: float = p18.SCALAR_EPS_AUDIT

# --- Triple 4-Byte Budget-Blind PI Queue-Length Controllers & 8-B OnlineTempScalerEM Constants ---
DUAL_MIN: float = 0.0
DUAL_MAX_RISK: float = COST_CRITICAL - min(COST_REVIEW_BY_HUMAN)  # 4.85
PI_KP_RATIO: float = p18.PI_KP_RATIO

TEMP_GAMMA: float = p18.TEMP_GAMMA
TEMP_LR: float = p18.TEMP_LR
TEMP_LAM: float = p18.TEMP_LAM
TEMP_L2_RATE: float = p18.TEMP_L2_RATE
TEMP_THETA_CLIP: float = p18.TEMP_THETA_CLIP
TEMP_INV_1MP_CLIP: float = p18.TEMP_INV_1MP_CLIP

# --- Scale-Invariant Key-Presence Gating & 8 KB Binary State Codec (`b"GJ"` v1) ---
ENT_KEY_MIN_FLOOR: int = p18.ENT_KEY_MIN_FLOOR
ent_key_min = p18.ent_key_min

STATE_CAP_BYTES: int = 8192
STATE_MAGIC: bytes = b"GJ"
STATE_VERSION: int = 1

WEIGHT_CLIP: float = p18.WEIGHT_CLIP
WEIGHT_QUANT_SCALE: float = p18.WEIGHT_QUANT_SCALE
LOGIT_QUANT_SCALE: float = p18.LOGIT_QUANT_SCALE
NEWTON_L2_RATE: float = p18.NEWTON_L2_RATE
QUAD_CLIP: float = p18.QUAD_CLIP
PROB_EPS: float = p18.PROB_EPS
DIM_REF: float = p18.DIM_REF

RFF_NUM_PAIRS: int = p18.RFF_NUM_PAIRS
RFF_SCALE: float = p18.RFF_SCALE
ENTITY_BUCKETS: int = p18.ENTITY_BUCKETS
ENTITY_GAMMA: float = p18.ENTITY_GAMMA
ENTITY_PRIOR_M: float = p18.ENTITY_PRIOR_M

MB_LR_LIN_FAST: float = p18.MB_LR_LIN_FAST
MB_GAMMA_LIN_FAST: float = p18.MB_GAMMA_LIN_FAST
MB_LAM0_LIN_FAST: float = p18.MB_LAM0_LIN_FAST
MB_LR_LIN_SLOW: float = p18.MB_LR_LIN_SLOW
MB_GAMMA_LIN_SLOW: float = p18.MB_GAMMA_LIN_SLOW
MB_LAM0_LIN_SLOW: float = p18.MB_LAM0_LIN_SLOW
MB_GAMMA_CF: float = p18.MB_GAMMA_CF
MB_GAMMA_CS: float = p18.MB_GAMMA_CS
MB_LR_CS_RATIO: float = p18.MB_LR_CS_RATIO
MB_LR_ENT: float = p18.MB_LR_ENT
MB_GAMMA_ENT: float = p18.MB_GAMMA_ENT
MB_LAM0_ENT: float = p18.MB_LAM0_ENT
MB_ALPHA_SHARE: float = p18.MB_ALPHA_SHARE
NL_L2D_GAMMA: float = p18.NL_L2D_GAMMA

# --- Symmetric 12-Config DEV Selection Grids (all 4 tuned families = 12 configs each) ---
LIN_LR_GRID: tuple[float, ...] = (0.6, 1.0, 1.4)
LIN_GAMMA_GRID: tuple[float, ...] = (0.985, 0.995)
LIN_ETA_GRID: tuple[float, ...] = (0.010, 0.018)
# 3 x 2 x 2 = 12 configs

GATED_LIN_LR_GRID: tuple[float, ...] = (0.8, 1.2)
GATED_LIN_GAMMA_FAST_GRID: tuple[float, ...] = (0.92, 0.96)
GATED_LIN_ETA_GRID: tuple[float, ...] = (0.008, 0.014, 0.020)
# 2 x 2 x 3 = 12 configs

NL_LR_GRID: tuple[float, ...] = (1.0, 1.3)
NL_LAM0_GRID: tuple[float, ...] = (1.5, 2.5)
NL_ETA_GRID: tuple[float, ...] = (0.008, 0.014, 0.020)
# 2 x 2 x 3 = 12 configs

MODREP_LR_NL_GRID: tuple[float, ...] = (1.0, 1.3)
MODREP_LAM0_NL_GRID: tuple[float, ...] = (1.5, 2.0)
MODREP_ETA_GRID: tuple[float, ...] = (0.008, 0.014, 0.020)
# 2 x 2 x 3 = 12 configs

# --- Pre-Registered 20-Model Evaluation Suite (19 causal + 1 non-causal oracle upper bound) ---
MODEL_NAMES: tuple[str, ...] = (
    "never_abstain_argmax",
    "periodic_25_rr",
    "lin_tier3_l2d_pi",
    "gated_lin_tier3_l2d",
    "nl_tier3_l2d_shared",
    "nl_tier3_l2d_per_stream",
    "gated_off",
    "e016_naive_tier3",
    "e017_scalar_tier3",
    "e018_flat_tier3",
    "gated_static_comp",
    "gated_no_lcb",
    "gated_no_chief",
    "gated_defer_only",
    "gated_denoise_only",
    "gated_fixed_chow",
    "gated_nocont",
    "gated_noent",
    "gated_tier3_l2d_pi",
    "oracle_tier3_router",
)

# --- Pre-Registered Statistical Thresholds (Paired Block dCost = cand - ref; NEGATIVE favors candidate) ---
CI_Z: float = 1.96
C1_LIN_MAX_STREAM_REGRESSION: float = 0.015
C1_NL_MAX_STREAM_REGRESSION: float = 0.010
C3_MIN_COMP_SEPARATION: float = 0.15       # Macro-4 late-shift eta_hat(weak) - eta_hat(spec) >= 0.15
C3_MIN_GEN_SPEC_GAP: float = 0.15          # Macro-4 BMA generalist posterior g_gen(H2) - mean(g_gen(H0/H1)) >= 0.15
C3_MIN_SPEC_ROUTING_GAIN_PP: float = 5.0   # Macro-4 Tier-1 H0/H1 right-specialist accuracy gain vs E017 scalar >= +5.0 pp
