"""Frozen protocol constants for E010 (8 KB Real-World Multi-Class Modular Gated Streaming).

FROZEN PRIOR TO ANY E010 IMPLEMENTATION OR EVALUATION.
Pins two canonical unseen real-world multi-class concept-drift datasets:
  - covtype_36k.csv.gz: USFS Covertype (C=7 classes, d=12, 36,000 rows, TEST 60x400 = 24,000 steps)
  - rialto_30k.csv.gz:  Venetian Rialto Bridge Timelapse (C=10 classes, d=27, 30,000 rows, TEST 50x400 = 20,000 steps)
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class MultiClassDatasetSpec:
    name: str
    rel_path: str
    n_classes: int
    d_raw: int
    total_rows: int
    sandbox_start: int
    sandbox_end: int
    dev_start: int
    dev_end: int
    test_start: int
    test_end: int
    block_size: int
    test_blocks: int
    gz_bytes: int
    gz_sha256: str
    raw_bytes: int
    raw_sha256: str


COVTYPE_SPEC = MultiClassDatasetSpec(
    name="covtype",
    rel_path="data/e010/covtype_36k.csv.gz",
    n_classes=7,
    d_raw=12,
    total_rows=36000,
    sandbox_start=0,
    sandbox_end=6000,
    dev_start=6000,
    dev_end=12000,
    test_start=12000,
    test_end=36000,
    block_size=400,
    test_blocks=60,
    gz_bytes=583025,
    gz_sha256="be90e6a5f210abfc6a5c73d8079e53f02f285e9bc1d2eaf48dccacdb24cc939a",
    raw_bytes=1657196,
    raw_sha256="815912e2f98e52a09f4313425717143c237c81f3a0c0fd4567916c850b079bae",
)

RIALTO_SPEC = MultiClassDatasetSpec(
    name="rialto",
    rel_path="data/e010/rialto_30k.csv.gz",
    n_classes=10,
    d_raw=27,
    total_rows=30000,
    sandbox_start=0,
    sandbox_end=5000,
    dev_start=5000,
    dev_end=10000,
    test_start=10000,
    test_end=30000,
    block_size=400,
    test_blocks=50,
    gz_bytes=989706,
    gz_sha256="aa5c1f045a93d6bd36ff57d1b608f583dac57a4496dffcc5440a35c8a55680fb",
    raw_bytes=3911162,
    raw_sha256="d10af675501f981088beac130f141b73d588b9722ce965b72ac068d2ae2fc02d",
)

DATASETS: tuple[MultiClassDatasetSpec, ...] = (COVTYPE_SPEC, RIALTO_SPEC)
DATASET_MAP: dict[str, MultiClassDatasetSpec] = {s.name: s for s in DATASETS}
DATASET_NAMES: tuple[str, ...] = tuple(s.name for s in DATASETS)

# Strict 8 KB binary recoverable state budget for every multi-class online model on every step
STATE_CAP_BYTES = 8192
STATE_MAGIC = b"GA"
STATE_VERSION = 1

# Quantization scales for compact multi-class recoverable binary state
WEIGHT_QUANT_SCALE = 1024.0      # int16 weights in [-31.999, +31.999], res 9.77e-4
LOG2_U8_SCALE = 16.0             # uint8 log2(1 + v) * 16, covers v in [0, 62348]

# Numerical & optimizer constants
PROB_EPS = 1e-6
LOGIT_CLIP = 35.0
WEIGHT_CLIP = 8.0
NEWTON_LAM_LIN = 1.0
NEWTON_L2_RATE = 0.05

# Fixed domain-agnostic representation hyperparameters (frozen from isolated SANDBOX exploration)
RFF_NUM_PAIRS = 6                # 12 deterministic cos/sin RFF features (dim_c = d + 13)
RFF_SCALE = 0.65

ENTITY_BUCKETS = 64              # M = 64 buckets x (C + 1) uint8 log-counts -> <= 704 B
ENTITY_GAMMA = 0.998
ENTITY_PRIOR_M = 6.0
ENTITY_INT_TOL = 1e-9
ENTITY_INT_MAX = 1_000_000
ENTITY_SCORE_CLIP = 4.0

# Fixed multi-class linear backbone inside MultiClassGatedModRep
MC_LR_LIN_FAST = 1.0
MC_GAMMA_LIN_FAST = 0.85
MC_GAMMA_LIN_SLOW = 0.992
MC_LR_LIN_SLOW = 0.5
MC_GAMMA_CF = 0.90
MC_ALPHA_SHARE = 0.015
MC_MAX_SKILLS = 2
MC_CUSUM_DELTA = 0.15
MC_CUSUM_THRESH = 4.0
MC_SHADOW_MIN_N = 16
MC_SHADOW_MAX_N = 60
MC_SHADOW_MARGIN = 0.02
MC_SHADOW_THETA = 2.0
MC_MIN_DWELL = 60
MC_ARCHIVE_PERIOD = 180
MC_SKILL_SEP_PER_CLASS = 2.0
MC_SKILL_RECENCY_W = 0.10

# Hindsight per-block multi-class linear oracle settings
ORACLE_BLOCK_L2 = 2.0
ORACLE_BLOCK_ITERS = 25

# Symmetric 12-config DEV selection grids across all 4 tuned model families
LINEAR_LR_GRID: tuple[float, ...] = (0.5, 1.0, 1.5)
LINEAR_GAMMA_GRID: tuple[float, ...] = (0.88, 0.96, 0.99, 0.998)                  # 3 x 4 = 12

GATED_LIN_LR_GRID: tuple[float, ...] = (0.8, 1.2)
GATED_LIN_GAMMA_FAST_GRID: tuple[float, ...] = (0.80, 0.88)
GATED_LIN_GAMMA_SLOW_GRID: tuple[float, ...] = (0.985, 0.994, 0.999)              # 2 x 2 x 3 = 12

ONLINE_NL_LR_GRID: tuple[float, ...] = (0.6, 1.2)
ONLINE_NL_GAMMA_GRID: tuple[float, ...] = (0.90, 0.97, 0.995)
ONLINE_NL_LAM_GRID: tuple[float, ...] = (2.0, 5.0)                                # 2 x 3 x 2 = 12

MODREP_LR_NL_GRID: tuple[float, ...] = (0.8, 1.2)
MODREP_GAMMA_CS_GRID: tuple[float, ...] = (0.990, 0.996, 0.999)
MODREP_LAM_NL_GRID: tuple[float, ...] = (2.0, 4.0)                                # 2 x 3 x 2 = 12

# 11 strictly causal multi-class online models + 1 hindsight linear block ceiling
ONLINE_MODELS: tuple[str, ...] = (
    "majority",
    "persistence",
    "online_linear_shared",
    "gated_linear",
    "online_nl_shared",
    "online_nl_per_stream",
    "gated_off",
    "gated_nocont",
    "gated_noent",
    "gated_nosk",
    "gated_modrep",
)
MODEL_NAMES: tuple[str, ...] = ONLINE_MODELS + ("oracle_linear_block",)

# Pre-registered statistical thresholds
CI_Z = 1.96
C2_MAX_STREAM_REGRESSION = 0.005


def validate_protocol() -> None:
    assert STATE_CAP_BYTES == 8192
    for s in DATASETS:
        assert s.sandbox_start == 0
        assert s.sandbox_end == s.dev_start
        assert s.dev_end == s.test_start
        assert s.test_end == s.total_rows
        assert (s.test_end - s.test_start) == s.test_blocks * s.block_size
        assert s.n_classes >= 3
    assert len(LINEAR_LR_GRID) * len(LINEAR_GAMMA_GRID) == 12
    assert len(GATED_LIN_LR_GRID) * len(GATED_LIN_GAMMA_FAST_GRID) * len(GATED_LIN_GAMMA_SLOW_GRID) == 12
    assert len(ONLINE_NL_LR_GRID) * len(ONLINE_NL_GAMMA_GRID) * len(ONLINE_NL_LAM_GRID) == 12
    assert len(MODREP_LR_NL_GRID) * len(MODREP_GAMMA_CS_GRID) * len(MODREP_LAM_NL_GRID) == 12
    assert ENTITY_BUCKETS == 64 and (ENTITY_BUCKETS & (ENTITY_BUCKETS - 1)) == 0
    assert len(MODEL_NAMES) == 12


validate_protocol()
