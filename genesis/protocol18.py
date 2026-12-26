"""Frozen E018 protocol: 8 KB 4-domain Heterogeneous Multi-Human Specialist Learning-to-Defer
& Online Competence Discovery.

Committed strictly BEFORE any E018 model, experiment, or test code exists.
Advances beyond E017's single fallible human reviewer to a heterogeneous team of M = 2 fallible
human specialists (`H0`, `H1`) with unknown, complementary per-class expertise and unannounced
shift rotations (desk swaps every 1,600 steps), under strict 8,192 B recoverable binary state
(`b"GI"` v1), 5x asymmetric critical risk (`c_crit=5.0, c_rout=1.0, c_rev=0.15`), hard per-desk
token-bucket budgets (`B_m = 15%` each, `30%` combined), and `D = 10` review delay across all 4
real physical domains (81,600 held-out TEST steps):

  1. Complementary Non-Stationary Specialist Channel (unannounced role swap every 1,600 steps):
     Each specialist has expert error rate `eta_spec = 0.02` on half of the classes (parity
     partition `k % 2 == 0` vs `k % 2 == 1`) and weak error rate `eta_weak = 0.50` on the other
     half. Both desks therefore share nearly identical global scalar error (~26%), rendering
     E017's single-scalar human monitor blind to WHO is competent for each class.
  2. Self-Verified Jointly-Concave Bounded-Fisher Specialist Monitor (`SpecialistCompetenceMonitor`):
     Maintains an exact float32 `M x C` competence matrix `(eta[m][k], h[m][k])` updated via
     responsibility-weighted local forgetting, bounded expected Fisher curvature (`h_max = 4.5`),
     gentle precision-only idle relaxation (`idle_h_decay = 0.996`), and lower-confidence-bound
     routing optimism (`lcb_c = 0.18`) — discovering who specializes in what AND re-adapting after
     unannounced desk swaps with ZERO clean human labels.
  3. Bayes Joint Multi-Human Specialist Router + Per-Expert Class-Conditional EM Anti-Poisoning:
     Computes each specialist's class-risk-weighted expected cost `R_m(x) = c_rev + sum_k w_k p_k eta_route[m][k]`
     and routes to `argmax_m (R_auto(x) - R_m(x) - lam_eff[m])` iff positive; delayed noisy labels
     `y_tilde` drive exact class-conditional EM posteriors across all 5 experts, Fixed-Share gate,
     lazy-activated zero-ULP key-presence `EntitySketch` (`q_clean >= 0.35`), and 8-B `OnlineTempScalerEM`.
"""

from __future__ import annotations

from genesis import protocol17 as p17
from genesis.protocol10 import MultiClassDatasetSpec

# --- Reuse the 4 pinned, dual-SHA-256 verified real-world streams (81,600 held-out TEST steps) ---
DATASETS: tuple[MultiClassDatasetSpec, ...] = p17.DATASETS
DATASET_MAP: dict[str, MultiClassDatasetSpec] = p17.DATASET_MAP
DATASET_NAMES: tuple[str, ...] = p17.DATASET_NAMES
DATASET_IDS: dict[str, int] = p17.DATASET_IDS
SPLIT_IDS: dict[str, int] = p17.SPLIT_IDS

# --- Multi-Human Action Space & Asymmetric Critical-Risk Cost Matrix ---
# Decision >= 0: autonomous class prediction a_t in {0..C-1}.
# Decision < 0: defer to specialist m = -(decision + 1) in {0..M_HUMANS-1}.
M_HUMANS: int = 2
DEFER_H0: int = -1
DEFER_H1: int = -2


def defer_action(m: int) -> int:
    if not (0 <= m < M_HUMANS):
        raise ValueError(f"invalid specialist index: {m}")
    return -(m + 1)


def defer_expert_index(decision: int) -> int:
    m = -(decision + 1)
    if not (0 <= m < M_HUMANS):
        raise ValueError(f"not a specialist deferral action: {decision}")
    return m


COST_REVIEW: float = 0.15       # Fixed human review overhead; human errors additionally incur w_{y_t}
COST_ROUTINE: float = 1.00
COST_CRITICAL: float = 5.00

critical_classes = p17.critical_classes
class_miss_weights = p17.class_miss_weights

# --- Non-Stationary Heterogeneous Specialist Channel (Unannounced Desk Role Swaps) ---
SHIFT_PERIOD: int = 1600        # 4 blocks per shift (unannounced role swap between H0 and H1)
ETA_SPEC: float = 0.02          # Specialist error rate on specialty classes (98% accurate)
ETA_WEAK: float = 0.50          # Weak error rate on non-specialty classes (50% wrong)

_splitmix64 = p17._splitmix64


def true_specialist_eta_matrix(step_idx: int, n_classes: int) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """True exogenous per-(specialist, class) error matrix at step t (unobserved by causal models)."""
    swapped = ((step_idx // SHIFT_PERIOD) % 2) == 1
    e0: list[float] = []
    e1: list[float] = []
    for k in range(n_classes):
        is_even = (k % 2) == 0
        h0_is_spec = (not is_even) if swapped else is_even
        e0.append(ETA_SPEC if h0_is_spec else ETA_WEAK)
        e1.append(ETA_WEAK if h0_is_spec else ETA_SPEC)
    return tuple(e0), tuple(e1)


def sample_specialist_label(
    ds_name: str,
    split_name: str,
    step_idx: int,
    specialist_m: int,
    y_true: int,
    n_classes: int,
) -> tuple[int, bool]:
    """Deterministic, model-independent noisy label channel for specialist m in {0, 1}."""
    if not (0 <= specialist_m < M_HUMANS):
        raise ValueError(f"invalid specialist_m: {specialist_m}")
    eta = true_specialist_eta_matrix(step_idx, n_classes)[specialist_m][y_true]
    ds_id = DATASET_IDS[ds_name]
    sp_id = SPLIT_IDS[split_name]
    seed = (ds_id << 48) ^ (sp_id << 40) ^ (step_idx << 8) ^ (specialist_m << 4) ^ 0xE18
    h1 = _splitmix64(seed)
    u = (h1 & 0xFFFFFFFFFFFF) / float(1 << 48)
    if u >= eta:
        return y_true, False
    h2 = _splitmix64(h1 ^ 0x5A5A5A5A5A5A5A5A)
    offset = 1 + (h2 % (n_classes - 1))
    return (y_true + offset) % n_classes, True


# --- Hard Per-Specialist Token-Bucket Budgets & Delayed Human Review Protocol ---
BUDGET_PER_HUMAN: float = 0.15  # 15% capacity per specialist (30% combined across H0 + H1)
TOKEN_INIT: float = 6.0
TOKEN_CAP: float = 12.0
TOKEN_TARGET: float = 6.0       # Reserve target for each specialist's budget-blind PI controller
HUMAN_DELAY: int = 10           # Delayed noisy label arrives 10 steps after deferral
PERIODIC_SLOTS: tuple[int, ...] = (0, 3, 6)  # 3-in-10 = 30% passive round-robin (15% per desk)
PERIODIC_MOD: int = 10


def max_allowed_per_human_rate(n_steps: int) -> float:
    """Exact hard upper bound on realized deferral rate per specialist enforced by B_m=15%."""
    return (int(TOKEN_INIT + BUDGET_PER_HUMAN * n_steps) / n_steps) + 1e-9


# --- Self-Verified Bounded-Fisher Multi-Human Competence Monitor Constants ---
MON_ETA_INIT: float = 0.12
MON_ETA_MIN: float = 0.01
MON_ETA_MAX: float = 0.65
MON_GAMMA: float = 0.78
MON_H_PRIOR: float = 1.0
MON_H_STEP_CAP: float = 2.5
MON_H_MAX: float = 4.5
MON_STEP_CLIP: float = 0.22
MON_LCB_C: float = 0.18
MON_IDLE_H_DECAY: float = 0.996
MON_EM_SHRINK: float = 0.80
MON_EPS_AUDIT: float = 0.12
MON_BETA_AUD_CAP: float = 0.90
MON_MIN_AUT: int = 30
MON_MIN_ACC: float = 0.45
MON_ACC_EMA_FLOOR: float = 0.03
SKETCH_CLEAN_POST_MIN: float = 0.35

# E017 scalar-monitor baseline constants (preserved verbatim for fair e017_scalar_humans benchmark)
SCALAR_GAMMA: float = p17.MON_GAMMA
SCALAR_H_PRIOR: float = p17.MON_H_PRIOR
SCALAR_STEP_CLIP: float = p17.MON_STEP_CLIP
SCALAR_EPS_AUDIT: float = p17.MON_EPS_AUDIT

# --- Dual 4-Byte Budget-Blind PI Queue-Length Controllers & 8-B OnlineTempScalerEM Constants ---
DUAL_MIN: float = 0.0
DUAL_MAX_RISK: float = COST_CRITICAL - COST_REVIEW  # 4.85
PI_KP_RATIO: float = p17.PI_KP_RATIO

TEMP_GAMMA: float = p17.TEMP_GAMMA
TEMP_LR: float = p17.TEMP_LR
TEMP_LAM: float = p17.TEMP_LAM
TEMP_L2_RATE: float = p17.TEMP_L2_RATE
TEMP_THETA_CLIP: float = p17.TEMP_THETA_CLIP
TEMP_INV_1MP_CLIP: float = p17.TEMP_INV_1MP_CLIP

# --- Scale-Invariant Key-Presence Gating & 8 KB Binary State Codec (`b"GI"` v1) ---
ENT_KEY_MIN_FLOOR: int = p17.ENT_KEY_MIN_FLOOR
ent_key_min = p17.ent_key_min

STATE_CAP_BYTES: int = 8192
STATE_MAGIC: bytes = b"GI"
STATE_VERSION: int = 1

WEIGHT_CLIP: float = p17.WEIGHT_CLIP
WEIGHT_QUANT_SCALE: float = p17.WEIGHT_QUANT_SCALE
LOGIT_QUANT_SCALE: float = p17.LOGIT_QUANT_SCALE
NEWTON_L2_RATE: float = p17.NEWTON_L2_RATE
QUAD_CLIP: float = p17.QUAD_CLIP
PROB_EPS: float = p17.PROB_EPS
DIM_REF: float = p17.DIM_REF

RFF_NUM_PAIRS: int = p17.RFF_NUM_PAIRS
RFF_SCALE: float = p17.RFF_SCALE
ENTITY_BUCKETS: int = p17.ENTITY_BUCKETS
ENTITY_GAMMA: float = p17.ENTITY_GAMMA
ENTITY_PRIOR_M: float = p17.ENTITY_PRIOR_M

MB_LR_LIN_FAST: float = p17.MB_LR_LIN_FAST
MB_GAMMA_LIN_FAST: float = p17.MB_GAMMA_LIN_FAST
MB_LAM0_LIN_FAST: float = p17.MB_LAM0_LIN_FAST
MB_LR_LIN_SLOW: float = p17.MB_LR_LIN_SLOW
MB_GAMMA_LIN_SLOW: float = p17.MB_GAMMA_LIN_SLOW
MB_LAM0_LIN_SLOW: float = p17.MB_LAM0_LIN_SLOW
MB_GAMMA_CF: float = p17.MB_GAMMA_CF
MB_GAMMA_CS: float = p17.MB_GAMMA_CS
MB_LR_CS_RATIO: float = p17.MB_LR_CS_RATIO
MB_LR_ENT: float = p17.MB_LR_ENT
MB_GAMMA_ENT: float = p17.MB_GAMMA_ENT
MB_LAM0_ENT: float = p17.MB_LAM0_ENT
MB_ALPHA_SHARE: float = p17.MB_ALPHA_SHARE
NL_L2D_GAMMA: float = p17.NL_L2D_GAMMA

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

# --- Pre-Registered 18-Model Evaluation Suite ---
MODEL_NAMES: tuple[str, ...] = (
    "never_abstain_argmax",
    "periodic_30_rr",
    "lin_multi_l2d_pi",
    "gated_lin_multi_l2d",
    "nl_multi_l2d_shared",
    "nl_multi_l2d_per_stream",
    "gated_off",
    "e016_naive_humans",
    "e017_scalar_humans",
    "gated_static_comp",
    "gated_no_lcb",
    "gated_defer_only",
    "gated_denoise_only",
    "gated_fixed_chow",
    "gated_nocont",
    "gated_noent",
    "gated_multi_l2d_pi",
    "oracle_specialist_router",
)

# --- Pre-Registered Statistical Thresholds (Paired Block dCost = cand - ref; NEGATIVE favors candidate) ---
CI_Z: float = 1.96
C1_LIN_MAX_STREAM_REGRESSION: float = 0.015
C1_NL_MAX_STREAM_REGRESSION: float = 0.010
C3_MIN_COMP_SEPARATION: float = 0.15       # Macro-4 late-shift eta_hat(weak) - eta_hat(spec) >= 0.15
C3_MIN_ROUTING_GAIN_PP: float = 5.0        # Macro-4 right-specialist routing accuracy gain vs E017 scalar >= +5.0 pp
