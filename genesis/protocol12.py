"""Frozen protocol constants for E012 (8 KB 3-Domain Real-World Multi-Class Contextual Bandit Repair).

FROZEN PRIOR TO ANY E012 IMPLEMENTATION OR EVALUATION.
Adds a brand-new UNSEEN third real-world multi-class concept-drift stream (`insects_40k.csv.gz`,
Souza et al. 2020 INSECTS-abrupt_balanced, C=6 species, d=33 optical laser wing-beat features,
crossing all 5 real abrupt temperature drifts across 28,000 held-out TEST steps) alongside
`covtype` (C=7, d=12, 24,000 TEST steps) and `rialto` (C=10, d=27, 20,000 TEST steps),
totaling 72,000 held-out 1-bit partial-feedback steps (180 blocks).
"""

from __future__ import annotations

from genesis import protocol10 as p10
from genesis import protocol11 as p11

INSECTS_SPEC = p10.MultiClassDatasetSpec(
    name="insects",
    rel_path="data/e012/insects_40k.csv.gz",
    n_classes=6,
    d_raw=33,
    total_rows=40000,
    sandbox_start=0,
    sandbox_end=6000,
    dev_start=6000,
    dev_end=12000,
    test_start=12000,
    test_end=40000,
    block_size=400,
    test_blocks=70,
    gz_bytes=4239005,
    gz_sha256="9a538fbec6cee0557ebc6754125d61ae8299581a321a9b84aa54da722228ca6b",
    raw_bytes=10697702,
    raw_sha256="45b9c658b5714ae4337c1a447cc291df009771b1bbad0cccb946c937da753fcb",
)

DATASETS: tuple[p10.MultiClassDatasetSpec, ...] = (p10.COVTYPE_SPEC, p10.RIALTO_SPEC, INSECTS_SPEC)
DATASET_MAP: dict[str, p10.MultiClassDatasetSpec] = {s.name: s for s in DATASETS}
DATASET_NAMES: tuple[str, ...] = tuple(s.name for s in DATASETS)

# 8 KB hard binary state cap covering Quad+RFF12 + Zero-Bias PosOnly EntitySketch + Page-Hinkley UCB
STATE_CAP_BYTES = 8192
STATE_MAGIC = b"GC"
STATE_VERSION = 1

# Quantization & numerical constants
WEIGHT_QUANT_SCALE = p11.WEIGHT_QUANT_SCALE      # 1024.0
LOG2_U8_SCALE = p11.LOG2_U8_SCALE                # 16.0
PROB_EPS = p11.PROB_EPS                          # 1e-6
LOGIT_CLIP = p11.LOGIT_CLIP                      # 35.0
WEIGHT_CLIP = p11.WEIGHT_CLIP                    # 8.0
QUAD_CLIP = 4.0
NEWTON_LAM_LIN = 1.0
NEWTON_LAM_ENT = 2.0
NEWTON_L2_RATE = 0.05
MARGINAL_RATIO_CLIP = 20.0

# Fixed domain-agnostic nonlinear representation parameters (frozen from isolated 3-stream SANDBOX)
RFF_NUM_PAIRS = p11.RFF_NUM_PAIRS                # 6 pairs -> 12 cos/sin features + d centered quadratic features
RFF_SCALE = p11.RFF_SCALE                        # 0.65

ENTITY_BUCKETS = 64                              # M = 64 buckets, Zero-Bias Verified-Hit-Only (r_t == 1 ONLY!)
ENTITY_GAMMA = 0.998
ENTITY_PRIOR_M = 4.0
ENTITY_INT_TOL = p11.ENTITY_INT_TOL
ENTITY_INT_MAX = p11.ENTITY_INT_MAX
ENTITY_SCORE_CLIP = p11.ENTITY_SCORE_CLIP

# Fixed modular bandit backbone timescales & self-centering Page-Hinkley drift-gated UCB parameters
MB_LR_LIN_FAST = 1.0
MB_GAMMA_LIN_FAST = 0.95
MB_LR_LIN_SLOW = 0.9
MB_GAMMA_LIN_SLOW = 0.995
MB_GAMMA_CF = 0.96
MB_GAMMA_CS = 0.994
MB_ALPHA_SHARE = 0.015

PH_EWMA_ALPHA = 0.008                            # running baseline ell_bar = 0.992*ell_bar + 0.008*ll_m
PH_LOSS_CLIP = 4.0
PH_DELTA = 0.12                                  # self-centered drift margin
PH_TAU_ON = 3.5                                  # silent (c_eff = 0) during calm stretches
PH_TAU_FULL = 7.0                                # full c_ucb during genuine drift bursts
PH_MAX = 10.0

# Lower-bound anchor constants
NONCTX_GAMMA = p11.NONCTX_GAMMA
NONCTX_C_UCB = p11.NONCTX_C_UCB
EPS_GREEDY_SEED = 12012

# Symmetric 12-config DEV selection grids across all 5 tuned contextual bandit families
LIN_EPS_LR_GRID: tuple[float, ...] = (0.6, 1.0, 1.4)
LIN_EPS_GAMMA_GRID: tuple[float, ...] = (0.985, 0.995)
LIN_EPS_EPS_GRID: tuple[float, ...] = (0.03, 0.08)                         # 3 x 2 x 2 = 12

LIN_UCB_LR_GRID: tuple[float, ...] = (0.8, 1.2)
LIN_UCB_GAMMA_GRID: tuple[float, ...] = (0.985, 0.995)
LIN_UCB_C_GRID: tuple[float, ...] = (0.0, 0.3, 0.7)                        # 2 x 2 x 3 = 12

GATED_LIN_LR_GRID: tuple[float, ...] = (0.8, 1.2)
GATED_LIN_GAMMA_FAST_GRID: tuple[float, ...] = (0.92, 0.96)
GATED_LIN_C_GRID: tuple[float, ...] = (0.4, 0.8, 1.2)                      # 2 x 2 x 3 = 12 (with PH gating!)

NL_UCB_LR_GRID: tuple[float, ...] = (1.0, 1.4)
NL_UCB_LAM_GRID: tuple[float, ...] = (3.0, 5.0)
NL_UCB_C_GRID: tuple[float, ...] = (0.0, 0.3, 0.7)                         # 2 x 2 x 3 = 12 (with Quad+RFF12 + PosOnly!)
NL_UCB_GAMMA = 0.994

MODREP_LR_NL_GRID: tuple[float, ...] = (1.0, 1.4)
MODREP_LAM_NL_GRID: tuple[float, ...] = (3.0, 5.0)
MODREP_C_GRID: tuple[float, ...] = (0.4, 0.8, 1.2)                         # 2 x 2 x 3 = 12 (with PH gating!)

# 12 strictly 1-bit partial-feedback bandit models + 1 full-feedback reference ceiling = 13 models
BANDIT_MODELS: tuple[str, ...] = (
    "noncontextual_ucb",
    "lin_eps_shared",
    "lin_ucb_shared",
    "gated_lin_bandit",
    "nl_ucb_shared",
    "nl_ucb_per_stream",
    "gated_off",
    "gated_greedy",
    "gated_const_ucb",
    "gated_nocont",
    "gated_noent",
    "gated_modrep_ph",
)
MODEL_NAMES: tuple[str, ...] = BANDIT_MODELS + ("full_feedback_modrep",)

# Pre-registered statistical thresholds
CI_Z = 1.96
C2_MAX_STREAM_REGRESSION = 0.010


def validate_protocol() -> None:
    p10.validate_protocol()
    assert STATE_CAP_BYTES == 8192
    assert STATE_MAGIC == b"GC"
    for s in DATASETS:
        assert s.sandbox_start == 0
        assert s.sandbox_end == s.dev_start
        assert s.dev_end == s.test_start
        assert s.test_end == s.total_rows
        assert (s.test_end - s.test_start) == s.test_blocks * s.block_size
        assert s.n_classes >= 6
    assert len(LIN_EPS_LR_GRID) * len(LIN_EPS_GAMMA_GRID) * len(LIN_EPS_EPS_GRID) == 12
    assert len(LIN_UCB_LR_GRID) * len(LIN_UCB_GAMMA_GRID) * len(LIN_UCB_C_GRID) == 12
    assert len(GATED_LIN_LR_GRID) * len(GATED_LIN_GAMMA_FAST_GRID) * len(GATED_LIN_C_GRID) == 12
    assert len(NL_UCB_LR_GRID) * len(NL_UCB_LAM_GRID) * len(NL_UCB_C_GRID) == 12
    assert len(MODREP_LR_NL_GRID) * len(MODREP_LAM_NL_GRID) * len(MODREP_C_GRID) == 12
    assert ENTITY_BUCKETS == 64 and (ENTITY_BUCKETS & (ENTITY_BUCKETS - 1)) == 0
    assert len(BANDIT_MODELS) == 12
    assert len(MODEL_NAMES) == 13


validate_protocol()
