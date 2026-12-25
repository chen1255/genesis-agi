"""Frozen protocol constants for E013 (8 KB 4-Domain Real-World Multi-Class Contextual Bandit).

FROZEN PRIOR TO ANY E013 IMPLEMENTATION OR EVALUATION.
Adds a brand-new UNSEEN fourth real-world physical concept-drift domain (`gasdrift_13910.csv.gz`,
UCI #224 Gas Sensor Array Drift Dataset, Vergara et al. 2012, 36-month metal-oxide chemical sensor
poisoning drift across 10 chronological batches, C=6 gases, d=32 steady-state sensor features,
9,600 held-out TEST steps = 24x400 blocks) alongside `covtype` (C=7, d=12, 24,000 TEST steps),
`rialto` (C=10, d=27, 20,000 TEST steps), and `insects` (C=6, d=33, 28,000 TEST steps),
totaling 81,600 held-out 1-bit partial-feedback steps (204 blocks) across 4 physical domains.
"""

from __future__ import annotations

from genesis import protocol10 as p10
from genesis import protocol11 as p11
from genesis import protocol12 as p12

GASDRIFT_SPEC = p10.MultiClassDatasetSpec(
    name="gasdrift",
    rel_path="data/e013/gasdrift_13910.csv.gz",
    n_classes=6,
    d_raw=32,
    total_rows=13910,
    sandbox_start=0,
    sandbox_end=1910,
    dev_start=1910,
    dev_end=4310,
    test_start=4310,
    test_end=13910,
    block_size=400,
    test_blocks=24,
    gz_bytes=2198008,
    gz_sha256="76d6a7677639e9ca506079aab6a3ae5a87d8c68bef994d20d2dfd8fa5c0d6bb6",
    raw_bytes=4835509,
    raw_sha256="4c1331d565c482fe088095a7e02d7e5a9ebe13f7a3a164118f748311a0c792b7",
)

DATASETS: tuple[p10.MultiClassDatasetSpec, ...] = (
    p10.COVTYPE_SPEC,
    p10.RIALTO_SPEC,
    p12.INSECTS_SPEC,
    GASDRIFT_SPEC,
)
DATASET_MAP: dict[str, p10.MultiClassDatasetSpec] = {s.name: s for s in DATASETS}
DATASET_NAMES: tuple[str, ...] = tuple(s.name for s in DATASETS)

# 8 KB hard binary state cap (`b"GD"` v1)
STATE_CAP_BYTES = 8192
STATE_MAGIC = b"GD"
STATE_VERSION = 1

# Numerical & quantization constants
WEIGHT_QUANT_SCALE = p11.WEIGHT_QUANT_SCALE      # 1024.0
LOG2_U8_SCALE = p11.LOG2_U8_SCALE                # 16.0
PROB_EPS = p11.PROB_EPS                          # 1e-6
LOGIT_CLIP = p11.LOGIT_CLIP                      # 35.0
WEIGHT_CLIP = p11.WEIGHT_CLIP                    # 8.0
QUAD_CLIP = p12.QUAD_CLIP                        # 4.0
DIM_REF = 16.0                                   # canonical reference dimension for ridge scaling
NEWTON_L2_RATE = p12.NEWTON_L2_RATE              # 0.05
MARGINAL_RATIO_CLIP = p12.MARGINAL_RATIO_CLIP    # 20.0

# Fixed nonlinear & universal zero-bias sketch constants (frozen from isolated 4-domain SANDBOX)
RFF_NUM_PAIRS = p11.RFF_NUM_PAIRS                # 6 pairs -> 12 cos/sin features + d centered quadratic features
RFF_SCALE = p11.RFF_SCALE                        # 0.65

ENTITY_BUCKETS = 64                              # M = 64 buckets, Verified-Hit-Only (r_t == 1 ONLY!)
ENTITY_GAMMA = 0.998
ENTITY_PRIOR_M = 4.0
ENTITY_INT_TOL = p11.ENTITY_INT_TOL
ENTITY_INT_MAX = p11.ENTITY_INT_MAX
ENTITY_SCORE_CLIP = p11.ENTITY_SCORE_CLIP
CONT_ZBIN_SCALE = 1.5                            # causal 9-bin z-score fallback: round(1.5*z) in [-4, 4]
CONT_ZBIN_CLIP = 4

# Fixed symmetric Fast/Slow backbone & Page-Hinkley drift eps-pulse constants
MB_LR_LIN_FAST = 1.0
MB_GAMMA_LIN_FAST = 0.95
MB_LAM0_LIN_FAST = 1.0                           # lam_lf = 1.0 * sqrt(dim_l / 16)

MB_LR_LIN_SLOW = 0.60                            # conservative low-variance slow linear anchor
MB_GAMMA_LIN_SLOW = 0.996
MB_LAM0_LIN_SLOW = 1.25                          # lam_ls = 1.25 * (dim_l / 16)

MB_GAMMA_CF = 0.96
MB_GAMMA_CS = 0.995
MB_CS_LR_RATIO = 0.65                            # conservative slow nonlinear anchor
MB_ES_LR_RATIO = 0.80
MB_LAM0_ENT = 1.5                                # lam_ent = 1.5 * sqrt(dim_e / 16)
MB_ALPHA_SHARE = 0.015

PH_EWMA_ALPHA = 0.008
PH_LOSS_CLIP = 4.0
PH_DELTA = 0.12
PH_TAU_ON = 2.5                                  # drift eps-pulse onset (UCB stays continuously active!)
PH_TAU_FULL = 6.0
PH_MAX = 10.0

# Lower-bound & deterministic PRNG seeds
NONCTX_GAMMA = p11.NONCTX_GAMMA
NONCTX_C_UCB = p11.NONCTX_C_UCB
LIN_EPS_SEED = 12012
MODREP_EPS_SEED = 13013

# Symmetric 12-config DEV selection grids across all 5 tuned contextual bandit families
LIN_EPS_LR_GRID: tuple[float, ...] = (0.6, 1.0, 1.4)
LIN_EPS_GAMMA_GRID: tuple[float, ...] = (0.985, 0.995)
LIN_EPS_EPS_GRID: tuple[float, ...] = (0.02, 0.05)                                # 3 x 2 x 2 = 12

LIN_UCB_LR_GRID: tuple[float, ...] = (0.8, 1.2)
LIN_UCB_GAMMA_GRID: tuple[float, ...] = (0.985, 0.995)
LIN_UCB_C_GRID: tuple[float, ...] = (0.0, 0.4, 0.8)                               # 2 x 2 x 3 = 12

GATED_LIN_LR_GRID: tuple[float, ...] = (0.8, 1.2)
GATED_LIN_GAMMA_FAST_GRID: tuple[float, ...] = (0.92, 0.96)
GATED_LIN_EXPLORE_GRID: tuple[tuple[float, float], ...] = (
    (1.2, 0.0),
    (1.2, 0.03),
    (0.8, 0.03),
)                                                                                 # 2 x 2 x 3 = 12

NL_UCB_LR_GRID: tuple[float, ...] = (1.0, 1.3)
NL_UCB_LAM0_GRID: tuple[float, ...] = (1.5, 2.5)
NL_UCB_C_GRID: tuple[float, ...] = (0.0, 0.5, 1.0)                                # 2 x 2 x 3 = 12
NL_UCB_GAMMA = 0.994

MODREP_LR_NL_GRID: tuple[float, ...] = (1.0, 1.3)
MODREP_LAM0_NL_GRID: tuple[float, ...] = (1.5, 2.0)
MODREP_EXPLORE_GRID: tuple[tuple[float, float], ...] = (
    (1.2, 0.0),
    (1.2, 0.03),
    (0.8, 0.03),
)                                                                                 # 2 x 2 x 3 = 12

# 13 strictly 1-bit partial-feedback bandit models + 1 full-feedback reference ceiling = 14 models
BANDIT_MODELS: tuple[str, ...] = (
    "noncontextual_ucb",
    "lin_eps_shared",
    "lin_ucb_shared",
    "gated_lin_bandit",
    "nl_ucb_shared",
    "nl_ucb_per_stream",
    "gated_off",
    "gated_greedy",
    "gated_no_eps",
    "gated_int_sketch",
    "gated_nocont",
    "gated_noent",
    "gated_modrep_dim",
)
MODEL_NAMES: tuple[str, ...] = BANDIT_MODELS + ("full_feedback_modrep",)

# Pre-registered statistical thresholds
CI_Z = 1.96
C1_MAX_STREAM_REGRESSION = 0.005
C2_MAX_STREAM_REGRESSION = 0.010


def validate_protocol() -> None:
    p12.validate_protocol()
    assert STATE_CAP_BYTES == 8192
    assert STATE_MAGIC == b"GD"
    assert len(DATASETS) == 4
    for s in DATASETS:
        assert s.sandbox_start == 0
        assert s.sandbox_end == s.dev_start
        assert s.dev_end == s.test_start
        assert s.test_end == s.total_rows
        assert (s.test_end - s.test_start) == s.test_blocks * s.block_size
        assert s.n_classes >= 6
    assert len(LIN_EPS_LR_GRID) * len(LIN_EPS_GAMMA_GRID) * len(LIN_EPS_EPS_GRID) == 12
    assert len(LIN_UCB_LR_GRID) * len(LIN_UCB_GAMMA_GRID) * len(LIN_UCB_C_GRID) == 12
    assert len(GATED_LIN_LR_GRID) * len(GATED_LIN_GAMMA_FAST_GRID) * len(GATED_LIN_EXPLORE_GRID) == 12
    assert len(NL_UCB_LR_GRID) * len(NL_UCB_LAM0_GRID) * len(NL_UCB_C_GRID) == 12
    assert len(MODREP_LR_NL_GRID) * len(MODREP_LAM0_NL_GRID) * len(MODREP_EXPLORE_GRID) == 12
    assert ENTITY_BUCKETS == 64 and (ENTITY_BUCKETS & (ENTITY_BUCKETS - 1)) == 0
    assert len(BANDIT_MODELS) == 13
    assert len(MODEL_NAMES) == 14


validate_protocol()
