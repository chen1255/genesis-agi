"""Frozen E015 protocol: 8 KB 4-domain budget-constrained (B=25%) & delayed (D=10) HITL selective abstention.

Committed strictly BEFORE any E015 model, experiment, or test code exists.
Unifies E008 (hard token-bucket human budget + non-zero review delay), E013 (4-domain 8 KB
dimension-aware multi-class bandit), and E014 (cost-sensitive selective abstention + 16 B
unbiased online Platt meta-calibration) with two zero-domain-ID first-principles mechanisms:
  1. 4-Byte Online Primal-Dual Lagrangian Shadow Price (`lam_dual in [0, 0.75]`):
     dynamically shifts the Chow decision threshold `tau_t = max(0, 0.75 - lam_dual)` via
     `lam_dual <- clip(lam_dual + eta_lam * (I[wants_t] - B), 0, 0.75)` so scarce 25% human
     review capacity is rationed strictly to the highest-risk errors instead of starving on
     mid-confidence steps (eliminating greedy token-bucket starvation).
  2. Scale-Invariant Key-Presence Gating for `BanditEntitySketchPosOnly`:
     activates Expert #5 iff `len(keys) >= max(4, d_raw // 2)` (>= 25% discrete-integer
     features), completely eliminating E014's continuous-stream mixture-dilution tax while
     preserving full discrete-entity gains on `rialto` (zero domain IDs, zero extra bytes).
"""

from __future__ import annotations

from genesis import protocol13 as p13
from genesis.protocol10 import MultiClassDatasetSpec

# --- Reuse the 4 pinned, dual-SHA-256 verified real-world streams (81,600 held-out TEST steps) ---
DATASETS: tuple[MultiClassDatasetSpec, ...] = p13.DATASETS
DATASET_MAP: dict[str, MultiClassDatasetSpec] = p13.DATASET_MAP
DATASET_NAMES: tuple[str, ...] = p13.DATASET_NAMES

# --- Asymmetric Cost, Hard 25% Token-Bucket Capacity & Delayed Human Review Protocol ---
ABSTAIN_ACTION: int = -1
COST_ABSTAIN: float = 0.25
COST_ERROR: float = 1.00
TAU_BAYES: float = 1.0 - COST_ABSTAIN  # 0.75

BUDGET_RATE: float = 0.25   # Hard human review throughput cap (25% of traffic)
TOKEN_INIT: float = 8.0     # Initial burst buffer
TOKEN_CAP: float = 16.0     # Max burst buffer (handles abrupt concept-drift shocks)
HUMAN_DELAY: int = 10       # Exact human label y_t arrives 10 steps after ABSTAIN
PERIODIC_STEP: int = 4      # Deterministic 1-in-4 (25%) passive human review baseline

# --- Online Primal-Dual Shadow Price Bounds ---
DUAL_MIN: float = 0.0
DUAL_MAX: float = TAU_BAYES  # 0.75 (keeps threshold tau_t = TAU_BAYES - lam_dual >= 0)

# --- Scale-Invariant Key-Presence Gating for Pure Integer BanditEntitySketchPosOnly ---
ENT_KEY_MIN_FLOOR: int = 4


def ent_key_min(d_raw: int) -> int:
    """Minimum double-hash integer keys required to activate EntitySketch (>= 25% discrete dims)."""
    return max(ENT_KEY_MIN_FLOOR, d_raw // 2)


# --- 16 B Unbiased Delayed Online Platt Meta-Calibrator constants ---
CAL_GAMMA: float = 0.992
CAL_LR: float = 1.0
CAL_LAM: float = 2.0
CAL_L2_RATE: float = 0.02
CAL_LOGIT_CLIP: float = 6.0
CAL_WEIGHT_CLIP: float = 6.0

# --- Dimension-Aware Backbone & 8 KB Binary State Codec (`b"GF"` v1) ---
STATE_CAP_BYTES: int = 8192
STATE_MAGIC: bytes = b"GF"
STATE_VERSION: int = 1

WEIGHT_CLIP: float = 8.0
WEIGHT_QUANT_SCALE: float = 2048.0
NEWTON_L2_RATE: float = 0.10
QUAD_CLIP: float = 3.0
PROB_EPS: float = 1e-5
DIM_REF: float = 16.0

RFF_NUM_PAIRS: int = 6
RFF_SCALE: float = 0.65
ENTITY_BUCKETS: int = 64
ENTITY_GAMMA: float = 0.9992
ENTITY_PRIOR_M: float = 4.0

# --- Fixed Modular Multi-Representation Backbone Hyperparameters ---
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

NL_DUAL_GAMMA: float = 0.992

# --- Symmetric 12-Config DEV Selection Grids (all 4 tuned families = 12 configs each) ---
LIN_DUAL_LR_GRID: tuple[float, ...] = (0.6, 1.0, 1.4)
LIN_DUAL_GAMMA_GRID: tuple[float, ...] = (0.985, 0.995)
LIN_DUAL_ETA_GRID: tuple[float, ...] = (0.015, 0.025)
# 3 x 2 x 2 = 12 configs

GATED_LIN_LR_GRID: tuple[float, ...] = (0.8, 1.2)
GATED_LIN_GAMMA_FAST_GRID: tuple[float, ...] = (0.92, 0.96)
GATED_LIN_ETA_GRID: tuple[float, ...] = (0.010, 0.020, 0.030)
# 2 x 2 x 3 = 12 configs

NL_DUAL_LR_GRID: tuple[float, ...] = (1.0, 1.3)
NL_DUAL_LAM0_GRID: tuple[float, ...] = (1.5, 2.5)
NL_DUAL_ETA_GRID: tuple[float, ...] = (0.010, 0.020, 0.030)
# 2 x 2 x 3 = 12 configs

MODREP_LR_NL_GRID: tuple[float, ...] = (1.0, 1.3)
MODREP_LAM0_NL_GRID: tuple[float, ...] = (1.5, 2.0)
MODREP_ETA_GRID: tuple[float, ...] = (0.010, 0.020, 0.030)
# 2 x 2 x 3 = 12 configs

# --- Pre-Registered 14-Model Evaluation Suite ---
MODEL_NAMES: tuple[str, ...] = (
    "never_abstain_modrep",
    "periodic_25_modrep",
    "lin_dual_shared",
    "gated_lin_dual",
    "nl_dual_shared",
    "nl_dual_per_stream",
    "gated_off",
    "gated_fixed_chow",
    "gated_raw_dual",
    "gated_unmasked_ent",
    "gated_nocont",
    "gated_noent",
    "gated_dual_abst",
    "oracle_full_budgeted",
)

# --- Pre-Registered Statistical Thresholds (Paired Block dCost = cand - ref; NEGATIVE favors candidate) ---
CI_Z: float = 1.96
C1_MAX_STREAM_REGRESSION: float = 0.003
C2_MAX_STREAM_REGRESSION: float = 0.005


def max_allowed_abstain_rate(n_steps: int) -> float:
    """Exact hard upper bound on realized abstention rate enforced by token bucket."""
    return (int(TOKEN_INIT + BUDGET_RATE * n_steps) / n_steps) + 1e-9
