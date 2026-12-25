"""Frozen E016 protocol: 8 KB 4-domain asymmetric critical-risk (5x) & unknown dynamic SLA (30% <-> 10%) HITL.

Committed strictly BEFORE any E016 model, experiment, or test code exists.
Advances beyond E015 along two fundamental real-world axes under strict 8,192 B recoverable state (`b"GG"` v1):
  1. Class-Asymmetric Critical-Risk Cost Matrix (`c_crit = 5.0` for critical classes `y in {0, C-1}`,
     `c_routine = 1.0` for routine classes, `c_rej = 0.25` for human escalation):
     replaces risk-blind `argmax p` with Bayes minimum expected-risk action
     `a_risk* = argmax_a (w_a * p_a)` and risk-priority escalation `R(a_risk*) > c_rej + lam_eff`,
     backed by an 8-Byte Exact 1-Bit/Full-Feedback Online Multiclass Temperature Scaler
     (`theta, h_theta`) trained unbiasedly on 100% of steps.
  2. Non-Stationary UNKNOWN Human Review Capacity Shifts (`B_t` alternates 3x every 1,600 steps
     between Daytime `B_high = 0.30` and Nighttime Crunch `B_low = 0.10`, mean `0.20`, unannounced):
     replaces E015's fixed-B dual update with a 4-Byte Budget-Blind Proportional-Integral (PI)
     Queue-Length Dual Controller observing only physical token fill `tokens_t` around reserve
     `TOKEN_TGT = 8.0` (zero knowledge of `B_t`, zero starvation windup).
"""

from __future__ import annotations

from genesis import protocol15 as p15
from genesis.protocol10 import MultiClassDatasetSpec

# --- Reuse the 4 pinned, dual-SHA-256 verified real-world streams (81,600 held-out TEST steps) ---
DATASETS: tuple[MultiClassDatasetSpec, ...] = p15.DATASETS
DATASET_MAP: dict[str, MultiClassDatasetSpec] = p15.DATASET_MAP
DATASET_NAMES: tuple[str, ...] = p15.DATASET_NAMES

# --- Asymmetric Critical-Risk Cost Matrix ---
ABSTAIN_ACTION: int = -1
COST_ABSTAIN: float = 0.25
COST_ROUTINE: float = 1.00
COST_CRITICAL: float = 5.00


def critical_classes(n_classes: int) -> tuple[int, int]:
    """Domain-agnostic critical class pair: first and last class {0, C - 1}."""
    return (0, n_classes - 1)


def class_miss_weights(n_classes: int) -> tuple[float, ...]:
    """Per-true-class misclassification penalty w_y (5.0 for critical classes, 1.0 otherwise)."""
    c0, c1 = critical_classes(n_classes)
    return tuple(COST_CRITICAL if (k == c0 or k == c1) else COST_ROUTINE for k in range(n_classes))


# --- Non-Stationary Unknown Dynamic SLA Token-Bucket & Delayed Human Review Protocol ---
SLA_PERIOD: int = 1600      # 4 blocks per shift (Daytime 30% <-> Nighttime 10%)
BUDGET_HIGH: float = 0.30   # Daytime high-capacity shift
BUDGET_LOW: float = 0.10    # Nighttime capacity crunch (3x sudden drop, unannounced to model)
BUDGET_MEAN: float = 0.20   # Long-run mean rate (used ONLY by E015-style fixed_b ablation)
TOKEN_INIT: float = 8.0
TOKEN_CAP: float = 16.0
TOKEN_TARGET: float = 8.0   # Reserve target for budget-blind PI queue-length controller
HUMAN_DELAY: int = 10       # Exact human label y_t arrives 10 steps after ABSTAIN
PERIODIC_STEP: int = 5      # 1-in-5 = 20% passive escalation anchor


def sla_rate(step_idx: int) -> float:
    """True exogenous human capacity refill rate B_t at step t (unobserved by budget-blind models)."""
    return BUDGET_HIGH if ((step_idx // SLA_PERIOD) % 2 == 0) else BUDGET_LOW


def max_allowed_abstain_rate(n_steps: int) -> float:
    """Exact hard upper bound on realized abstention rate enforced by dynamic SLA token bucket."""
    total_refill = sum(sla_rate(t) for t in range(n_steps))
    return (int(TOKEN_INIT + total_refill) / n_steps) + 1e-9


# --- 4-Byte Budget-Blind PI Queue-Length Dual Controller Constants ---
DUAL_MIN: float = 0.0
DUAL_MAX_RISK: float = COST_CRITICAL - COST_ABSTAIN  # 4.75
DUAL_MAX_BLIND: float = COST_ROUTINE - COST_ABSTAIN  # 0.75
PI_KP_RATIO: float = 15.0        # Critically-damped proportional gain k_p = 15 * eta_i
FIXED_B_ETA_RATIO: float = 3.0   # Matched step-size scaling for E015 fixed_b ablation

# --- 8-Byte Exact 1-Bit/Full-Feedback Online Multiclass Temperature Scaler Constants ---
TEMP_GAMMA: float = 0.992
TEMP_LR: float = 0.35
TEMP_LAM: float = 2.0
TEMP_L2_RATE: float = 0.02
TEMP_THETA_CLIP: float = 1.4     # beta = exp(theta) in [0.247, 4.055]
TEMP_INV_1MP_CLIP: float = 10.0  # Bound 1/(1-p_a) on surprising 1-bit errors

# --- Scale-Invariant Key-Presence Gating (inherited from E015) ---
ENT_KEY_MIN_FLOOR: int = 4


def ent_key_min(d_raw: int) -> int:
    return max(ENT_KEY_MIN_FLOOR, d_raw // 2)


# --- Dimension-Aware Backbone & 8 KB Binary State Codec (`b"GG"` v1) ---
STATE_CAP_BYTES: int = 8192
STATE_MAGIC: bytes = b"GG"
STATE_VERSION: int = 1

WEIGHT_CLIP: float = 8.0
WEIGHT_QUANT_SCALE: float = 2048.0
LOGIT_QUANT_SCALE: float = 2048.0  # int16 quantization for in-flight delayed log-probs z_k in [-12, 0]
NEWTON_L2_RATE: float = 0.10
QUAD_CLIP: float = 3.0
PROB_EPS: float = 1e-5
DIM_REF: float = 16.0

RFF_NUM_PAIRS: int = 6
RFF_SCALE: float = 0.65
ENTITY_BUCKETS: int = 64
ENTITY_GAMMA: float = 0.9992
ENTITY_PRIOR_M: float = 4.0

MB_LR_LIN_FAST: float = 1.0
MB_GAMMA_LIN_FAST: float = 0.95
MB_LAM0_LIN_FAST: float = 1.0
MB_LR_LIN_SLOW: float = 0.60
MB_GAMMA_LIN_SLOW: float = 0.996
MB_LAM0_LIN_SLOW: float = 1.0
MB_GAMMA_CF: float = 0.96
MB_GAMMA_CS: float = 0.995
MB_LR_CS_RATIO: float = 0.65
MB_LR_ENT: float = 0.9
MB_GAMMA_ENT: float = 0.992
MB_LAM0_ENT: float = 1.0
MB_ALPHA_SHARE: float = 0.015

NL_RISK_GAMMA: float = 0.992

# --- Symmetric 12-Config DEV Selection Grids (all 4 tuned families = 12 configs each) ---
LIN_RISK_LR_GRID: tuple[float, ...] = (0.6, 1.0, 1.4)
LIN_RISK_GAMMA_GRID: tuple[float, ...] = (0.985, 0.995)
LIN_RISK_ETA_GRID: tuple[float, ...] = (0.010, 0.018)
# 3 x 2 x 2 = 12 configs

GATED_LIN_LR_GRID: tuple[float, ...] = (0.8, 1.2)
GATED_LIN_GAMMA_FAST_GRID: tuple[float, ...] = (0.92, 0.96)
GATED_LIN_ETA_GRID: tuple[float, ...] = (0.008, 0.014, 0.020)
# 2 x 2 x 3 = 12 configs

NL_RISK_LR_GRID: tuple[float, ...] = (1.0, 1.3)
NL_RISK_LAM0_GRID: tuple[float, ...] = (1.5, 2.5)
NL_RISK_ETA_GRID: tuple[float, ...] = (0.008, 0.014, 0.020)
# 2 x 2 x 3 = 12 configs

MODREP_LR_NL_GRID: tuple[float, ...] = (1.0, 1.3)
MODREP_LAM0_NL_GRID: tuple[float, ...] = (1.5, 2.0)
MODREP_ETA_GRID: tuple[float, ...] = (0.008, 0.014, 0.020)
# 2 x 2 x 3 = 12 configs

# --- Pre-Registered 15-Model Evaluation Suite ---
MODEL_NAMES: tuple[str, ...] = (
    "never_abstain_argmax",
    "periodic_20_argmax",
    "lin_risk_pi",
    "gated_lin_risk_pi",
    "nl_risk_pi_shared",
    "nl_risk_pi_per_stream",
    "gated_off",
    "gated_risk_blind_pi",
    "gated_fixed_chow",
    "gated_fixed_b_dual",
    "gated_uncal_risk_pi",
    "gated_nocont",
    "gated_noent",
    "gated_risk_pi",
    "oracle_full_risk_pi",
)

# --- Pre-Registered Statistical Thresholds (Paired Block dCost = cand - ref; NEGATIVE favors candidate) ---
CI_Z: float = 1.96
C1_LIN_MAX_STREAM_REGRESSION: float = 0.015
C1_NL_MAX_STREAM_REGRESSION: float = 0.010
