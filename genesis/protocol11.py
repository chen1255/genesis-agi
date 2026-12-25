"""Frozen protocol constants for E011 (6 KB Real-World Multi-Class Contextual Bandit).

FROZEN PRIOR TO ANY E011 IMPLEMENTATION OR EVALUATION.
Reuses the dual-SHA-256 verified chronological real-world multi-class streams from data/e010/
under STRICT 1-bit partial bandit feedback:
  - Agent chooses a single arm a_t in {0..C-1}
  - Environment reveals ONLY binary reward r_t = I[a_t == y_t] in {0, 1}
  - When r_t == 0, true class y_t is NEVER revealed to the agent.
"""

from __future__ import annotations

from genesis import protocol10 as p10

DATASETS = p10.DATASETS
DATASET_MAP = p10.DATASET_MAP
DATASET_NAMES = p10.DATASET_NAMES

# Tighter 6 KB recoverable binary state budget for every bandit online model on every step
STATE_CAP_BYTES = 6144
STATE_MAGIC = b"GB"
STATE_VERSION = 1

# Quantization & numerical constants (reusing exact int16 weight + uint8 log2 curvature scales)
WEIGHT_QUANT_SCALE = p10.WEIGHT_QUANT_SCALE      # 1024.0
LOG2_U8_SCALE = p10.LOG2_U8_SCALE                # 16.0
PROB_EPS = p10.PROB_EPS                          # 1e-6
LOGIT_CLIP = p10.LOGIT_CLIP                      # 35.0
WEIGHT_CLIP = p10.WEIGHT_CLIP                    # 8.0
NEWTON_LAM_LIN = 1.0
NEWTON_LAM_ENT = 2.0
NEWTON_L2_RATE = 0.05
MARGINAL_RATIO_CLIP = 20.0

# Fixed domain-agnostic nonlinear representation parameters (frozen from isolated SANDBOX exploration)
RFF_NUM_PAIRS = p10.RFF_NUM_PAIRS                # 6 pairs -> 12 cos/sin features
RFF_SCALE = p10.RFF_SCALE                        # 0.65

ENTITY_BUCKETS = 64                              # M = 64 buckets x (C + 1) uint8 log-counts -> <= 704 B
ENTITY_GAMMA = 0.998
ENTITY_PRIOR_M = 4.0
ENTITY_EM_WEIGHT = 0.5
ENTITY_INT_TOL = p10.ENTITY_INT_TOL
ENTITY_INT_MAX = p10.ENTITY_INT_MAX
ENTITY_SCORE_CLIP = p10.ENTITY_SCORE_CLIP

# Fixed modular bandit backbone timescales (frozen from isolated SANDBOX v7-v8)
MB_LR_LIN_FAST = 1.0
MB_GAMMA_LIN_FAST = 0.95
MB_LR_LIN_SLOW = 0.9
MB_GAMMA_LIN_SLOW = 0.995
MB_GAMMA_CF = 0.96
MB_GAMMA_CS = 0.994
MB_ALPHA_SHARE = 0.015

# Non-contextual lower bound & deterministic PRNG seed for epsilon-greedy anchor
NONCTX_GAMMA = 0.985
NONCTX_C_UCB = 0.6
EPS_GREEDY_SEED = 11011

# Symmetric 12-config DEV selection grids across all 5 tuned contextual bandit families
LIN_EPS_LR_GRID: tuple[float, ...] = (0.6, 1.0, 1.4)
LIN_EPS_GAMMA_GRID: tuple[float, ...] = (0.985, 0.995)
LIN_EPS_EPS_GRID: tuple[float, ...] = (0.03, 0.08)                         # 3 x 2 x 2 = 12

LIN_UCB_LR_GRID: tuple[float, ...] = (0.8, 1.2)
LIN_UCB_GAMMA_GRID: tuple[float, ...] = (0.985, 0.995)
LIN_UCB_C_GRID: tuple[float, ...] = (0.2, 0.5, 0.9)                        # 2 x 2 x 3 = 12

GATED_LIN_LR_GRID: tuple[float, ...] = (0.8, 1.2)
GATED_LIN_GAMMA_FAST_GRID: tuple[float, ...] = (0.92, 0.96)
GATED_LIN_C_GRID: tuple[float, ...] = (0.2, 0.5, 0.9)                      # 2 x 2 x 3 = 12

NL_UCB_LR_GRID: tuple[float, ...] = (1.0, 1.4)
NL_UCB_LAM_GRID: tuple[float, ...] = (3.0, 5.0)
NL_UCB_C_GRID: tuple[float, ...] = (0.2, 0.5, 0.9)                         # 2 x 2 x 3 = 12
NL_UCB_GAMMA = 0.994

MODREP_LR_NL_GRID: tuple[float, ...] = (1.0, 1.4)
MODREP_LAM_NL_GRID: tuple[float, ...] = (3.0, 5.0)
MODREP_C_GRID: tuple[float, ...] = (0.2, 0.5, 0.9)                         # 2 x 2 x 3 = 12

# 11 strictly 1-bit partial-feedback bandit models + 1 full-feedback reference ceiling
BANDIT_MODELS: tuple[str, ...] = (
    "noncontextual_ucb",
    "lin_eps_shared",
    "lin_ucb_shared",
    "gated_lin_bandit",
    "nl_ucb_shared",
    "nl_ucb_per_stream",
    "gated_off",
    "gated_greedy",
    "gated_nocont",
    "gated_noent",
    "gated_modrep_bandit",
)
MODEL_NAMES: tuple[str, ...] = BANDIT_MODELS + ("full_feedback_modrep",)

# Pre-registered statistical thresholds
CI_Z = 1.96
C2_MAX_STREAM_REGRESSION = 0.010  # max 1.0 pp reward regression on either stream vs nl_ucb_shared


def validate_protocol() -> None:
    p10.validate_protocol()
    assert STATE_CAP_BYTES == 6144
    assert STATE_MAGIC == b"GB"
    assert len(LIN_EPS_LR_GRID) * len(LIN_EPS_GAMMA_GRID) * len(LIN_EPS_EPS_GRID) == 12
    assert len(LIN_UCB_LR_GRID) * len(LIN_UCB_GAMMA_GRID) * len(LIN_UCB_C_GRID) == 12
    assert len(GATED_LIN_LR_GRID) * len(GATED_LIN_GAMMA_FAST_GRID) * len(GATED_LIN_C_GRID) == 12
    assert len(NL_UCB_LR_GRID) * len(NL_UCB_LAM_GRID) * len(NL_UCB_C_GRID) == 12
    assert len(MODREP_LR_NL_GRID) * len(MODREP_LAM_NL_GRID) * len(MODREP_C_GRID) == 12
    assert ENTITY_BUCKETS == 64 and (ENTITY_BUCKETS & (ENTITY_BUCKETS - 1)) == 0
    assert len(BANDIT_MODELS) == 11
    assert len(MODEL_NAMES) == 12


validate_protocol()
