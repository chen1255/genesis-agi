"""Frozen protocol constants for E014 (8 KB 4-Domain Cost-Sensitive Selective Abstention & Human Escalation).

FROZEN PRIOR TO ANY E014 IMPLEMENTATION OR EVALUATION.
Evaluates cost-sensitive selective abstention (c_rej = 0.25, c_err = 1.00, Bayes threshold = 0.75)
with asymmetric mixed feedback (autonomous act -> 1-bit r_t only; ABSTAIN -> cost 0.25 + exact human y_t)
across all 4 pinned real-world physical concept-drift domains (`covtype`, `rialto`, `insects`, `gasdrift`,
81,600 held-out steps = 204 blocks) under a hard 8,192 B recoverable binary state cap (`b"GE"` v1).
"""

from __future__ import annotations

from genesis import protocol13 as p13

DATASETS = p13.DATASETS
DATASET_MAP = p13.DATASET_MAP
DATASET_NAMES = p13.DATASET_NAMES

# Cost-sensitive abstention parameters
COST_ABSTAIN = 0.25                              # human escalation cost (1/4 of error cost)
COST_ERROR = 1.00                                # autonomous wrong-action cost
TAU_BAYES = 1.0 - (COST_ABSTAIN / COST_ERROR)    # 0.75 Chow Bayes-optimal calibrated confidence threshold

# Hard recoverable binary state cap (`b"GE"` v1)
STATE_CAP_BYTES = 8192
STATE_MAGIC = b"GE"
STATE_VERSION = 1

# Numerical & quantization constants (inherited from frozen E013 backbone)
WEIGHT_QUANT_SCALE = p13.WEIGHT_QUANT_SCALE
LOG2_U8_SCALE = p13.LOG2_U8_SCALE
PROB_EPS = p13.PROB_EPS
LOGIT_CLIP = p13.LOGIT_CLIP
WEIGHT_CLIP = p13.WEIGHT_CLIP
QUAD_CLIP = p13.QUAD_CLIP
DIM_REF = p13.DIM_REF
NEWTON_L2_RATE = p13.NEWTON_L2_RATE

RFF_NUM_PAIRS = p13.RFF_NUM_PAIRS
RFF_SCALE = p13.RFF_SCALE
ENTITY_BUCKETS = p13.ENTITY_BUCKETS
ENTITY_GAMMA = p13.ENTITY_GAMMA
ENTITY_PRIOR_M = p13.ENTITY_PRIOR_M
ENTITY_INT_TOL = p13.ENTITY_INT_TOL
ENTITY_INT_MAX = p13.ENTITY_INT_MAX
ENTITY_SCORE_CLIP = p13.ENTITY_SCORE_CLIP

# Symmetric dimension-aware Fast/Slow modular backbone (frozen from E013 & E014 isolated SANDBOX)
MB_LR_LIN_FAST = p13.MB_LR_LIN_FAST
MB_GAMMA_LIN_FAST = p13.MB_GAMMA_LIN_FAST
MB_LAM0_LIN_FAST = p13.MB_LAM0_LIN_FAST

MB_LR_LIN_SLOW = p13.MB_LR_LIN_SLOW
MB_GAMMA_LIN_SLOW = p13.MB_GAMMA_LIN_SLOW
MB_LAM0_LIN_SLOW = p13.MB_LAM0_LIN_SLOW

MB_GAMMA_CF = p13.MB_GAMMA_CF
MB_GAMMA_CS = p13.MB_GAMMA_CS
MB_CS_LR_RATIO = p13.MB_CS_LR_RATIO
MB_ES_LR_RATIO = p13.MB_ES_LR_RATIO
MB_LAM0_ENT = p13.MB_LAM0_ENT
MB_ALPHA_SHARE = p13.MB_ALPHA_SHARE

# Unbiased Online Platt Meta-Calibrator constants (16 B for 2-param Platt; 24 B for 3-param JS ablation)
CAL_LR = 0.8
CAL_LAM = 2.0
CAL_L2_RATE = 0.02
CAL_LOGIT_CLIP = 6.0
CAL_WEIGHT_CLIP = 6.0

# Symmetric 12-config DEV selection grids across all 4 tuned model families (minimizing Macro-4 Cost)
LIN_ABST_LR_GRID: tuple[float, ...] = (0.6, 1.0, 1.4)
LIN_ABST_GAMMA_GRID: tuple[float, ...] = (0.985, 0.995)
LIN_ABST_CAL_GAMMA_GRID: tuple[float, ...] = (0.985, 0.995)                       # 3 x 2 x 2 = 12

GATED_LIN_LR_GRID: tuple[float, ...] = (0.8, 1.2)
GATED_LIN_GAMMA_FAST_GRID: tuple[float, ...] = (0.92, 0.96)
GATED_LIN_CAL_GAMMA_GRID: tuple[float, ...] = (0.985, 0.992, 0.996)               # 2 x 2 x 3 = 12

NL_ABST_LR_GRID: tuple[float, ...] = (1.0, 1.3)
NL_ABST_LAM0_GRID: tuple[float, ...] = (1.5, 2.5)
NL_ABST_CAL_GAMMA_GRID: tuple[float, ...] = (0.985, 0.992, 0.996)                 # 2 x 2 x 3 = 12
NL_ABST_GAMMA = 0.994

MODREP_LR_NL_GRID: tuple[float, ...] = (1.0, 1.3)
MODREP_LAM0_NL_GRID: tuple[float, ...] = (1.5, 2.0)
MODREP_CAL_GAMMA_GRID: tuple[float, ...] = (0.985, 0.992, 0.996)                  # 2 x 2 x 3 = 12

# 12 strictly causal selective-abstention models + 1 full-label oracle ceiling = 13 models
CAUSAL_MODELS: tuple[str, ...] = (
    "always_abstain",
    "never_abstain_modrep",
    "lin_abst_shared",
    "gated_lin_abst",
    "nl_abst_shared",
    "nl_abst_per_stream",
    "gated_off",
    "gated_chow_raw",
    "gated_epi_js",
    "gated_nocont",
    "gated_noent",
    "gated_modrep_abst",
)
MODEL_NAMES: tuple[str, ...] = CAUSAL_MODELS + ("oracle_full_abst",)

# Pre-registered statistical thresholds
CI_Z = 1.96
C1_MAX_STREAM_REGRESSION = 0.003
C2_MAX_STREAM_REGRESSION = 0.005


def validate_protocol() -> None:
    p13.validate_protocol()
    assert STATE_CAP_BYTES == 8192
    assert STATE_MAGIC == b"GE"
    assert abs(COST_ABSTAIN - 0.25) < 1e-12
    assert abs(COST_ERROR - 1.00) < 1e-12
    assert abs(TAU_BAYES - 0.75) < 1e-12
    assert len(DATASETS) == 4
    assert len(LIN_ABST_LR_GRID) * len(LIN_ABST_GAMMA_GRID) * len(LIN_ABST_CAL_GAMMA_GRID) == 12
    assert len(GATED_LIN_LR_GRID) * len(GATED_LIN_GAMMA_FAST_GRID) * len(GATED_LIN_CAL_GAMMA_GRID) == 12
    assert len(NL_ABST_LR_GRID) * len(NL_ABST_LAM0_GRID) * len(NL_ABST_CAL_GAMMA_GRID) == 12
    assert len(MODREP_LR_NL_GRID) * len(MODREP_LAM0_NL_GRID) * len(MODREP_CAL_GAMMA_GRID) == 12
    assert len(CAUSAL_MODELS) == 12
    assert len(MODEL_NAMES) == 13


validate_protocol()
