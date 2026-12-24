"""Frozen protocol constants for E009 (Modular Multi-Representation Gated Streaming under 2 KB Cap).

FROZEN PRIOR TO ANY E009 IMPLEMENTATION OR EVALUATION.
Uses the 3 SHA-256-pinned public real-world streams (elec, weather, airlines) from protocol8
with strict chronological SANDBOX / DEV / HELD-OUT TEST splits and full immediate feedback.
"""

from __future__ import annotations

from genesis import protocol6 as p6
from genesis import protocol8 as p8

# Re-export the 3 pinned real-world datasets (81,792 total held-out TEST steps across 238 blocks)
DATASETS = p8.DATASETS
DATASET_MAP = p8.DATASET_MAP
DATASET_NAMES = p8.DATASET_NAMES

# Strict 2 KB binary recoverable state budget for every online model on every step
STATE_CAP_BYTES = 2048
STATE_MAGIC = b"G9"
STATE_VERSION = 1

# Quantization scales for compact recoverable binary state
SKILL_QUANT_SCALE = 2048.0       # int16 weights in [-15.999, +15.999], res 4.88e-4
CURV_LOG2_SCALE = 4096.0         # uint16 log2(1 + h) * 4096, covers h in [0, 65535]
SKETCH_QUANT_SCALE = 32.0        # uint16 fixed-point counts in [0, 2047.97], res 0.03125

# Fixed domain-agnostic representation hyperparameters (frozen from isolated SANDBOX exploration)
RFF_NUM_PAIRS = 8                # 16 deterministic cos/sin Random Fourier Features
RFF_SCALE = 0.65                 # frequency scale divided by sqrt(d_raw)
QUAD_SAT_COEF = 0.25             # saturating quadratic z^2 / (1 + 0.25 z^2) - 0.6
QUAD_CENTER = 0.6

ENTITY_BUCKETS = 256             # M = 256 discounted (bn, bs) buckets -> 1,024 B in uint16
ENTITY_GAMMA = 0.999             # gentle on-hit forgetting for discrete entity counts
ENTITY_PRIOR_M = 6.0             # empirical-Bayes shrinkage pseudo-count
ENTITY_INT_TOL = 1e-9
ENTITY_INT_MAX = 1_000_000

# Fixed linear multi-timescale backbone inside GatedModRep (inherited from E006)
MODREP_LR_LIN_FAST = 1.0
MODREP_GAMMA_LIN_FAST = 0.78
MODREP_GAMMA_LIN_SLOW = 0.985
MODREP_LR_LIN_SLOW = p6.GATED_LR_SLOW
MODREP_ALPHA_SHARE = 0.015
MODREP_MAX_SKILLS = 4
MODREP_ETA_MIX = p6.GATED_ETA_MIX
MODREP_CUSUM_DELTA = p6.GATED_CUSUM_DELTA
MODREP_CUSUM_THRESH = p6.GATED_CUSUM_THRESH
MODREP_SHADOW_MIN_N = p6.GATED_SHADOW_MIN_N
MODREP_SHADOW_MAX_N = p6.GATED_SHADOW_MAX_N
MODREP_SHADOW_MARGIN = p6.GATED_SHADOW_MARGIN
MODREP_SHADOW_THETA = p6.GATED_SHADOW_THETA
MODREP_MIN_DWELL = p6.GATED_MIN_DWELL
MODREP_ARCHIVE_PERIOD = p6.GATED_ARCHIVE_PERIOD
MODREP_SKILL_SEP = p6.GATED_SKILL_SEP
MODREP_SKILL_RECENCY_W = p6.GATED_SKILL_RECENCY_W

# Symmetric 24-config DEV selection grids (exact parity across all tuned model families)
LINEAR_LR_GRID: tuple[float, ...] = (0.5, 1.0, 1.5)
LINEAR_GAMMA_GRID: tuple[float, ...] = (0.72, 0.80, 0.88, 0.94, 0.97, 0.985, 0.992, 0.998)  # 3 x 8 = 24

GATED_LIN_LR_FAST_GRID: tuple[float, ...] = (0.8, 1.2)
GATED_LIN_GAMMA_FAST_GRID: tuple[float, ...] = (0.72, 0.78, 0.84)
GATED_LIN_GAMMA_SLOW_GRID: tuple[float, ...] = (0.98, 0.992)
GATED_LIN_ALPHA_GRID: tuple[float, ...] = (0.01, 0.02)  # 2 x 3 x 2 x 2 = 24

ONLINE_NL_LR_GRID: tuple[float, ...] = (0.5, 1.0)
ONLINE_NL_GAMMA_GRID: tuple[float, ...] = (0.86, 0.94, 0.985, 0.996)
ONLINE_NL_LAM_GRID: tuple[float, ...] = (4.0, 8.0, 16.0)  # 2 x 4 x 3 = 24

MODREP_LR_NL_GRID: tuple[float, ...] = (0.6, 1.0)
MODREP_GAMMA_CF_GRID: tuple[float, ...] = (0.80, 0.88)
MODREP_GAMMA_CS_GRID: tuple[float, ...] = (0.988, 0.996)
MODREP_LAM_NL_GRID: tuple[float, ...] = (3.0, 5.0, 8.0)  # 2 x 2 x 2 x 3 = 24

# Model evaluation order (11 strictly causal online models + 1 hindsight linear block ceiling)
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
C1_MAX_STREAM_REGRESSION = 0.002   # vs gated_linear on any individual stream
C2_MAX_STREAM_REGRESSION = 0.003   # vs online_nl_shared on any individual stream


def validate_protocol() -> None:
    p8.validate_protocol()
    assert STATE_CAP_BYTES == 2048
    assert len(LINEAR_LR_GRID) * len(LINEAR_GAMMA_GRID) == 24
    assert (
        len(GATED_LIN_LR_FAST_GRID)
        * len(GATED_LIN_GAMMA_FAST_GRID)
        * len(GATED_LIN_GAMMA_SLOW_GRID)
        * len(GATED_LIN_ALPHA_GRID)
        == 24
    )
    assert len(ONLINE_NL_LR_GRID) * len(ONLINE_NL_GAMMA_GRID) * len(ONLINE_NL_LAM_GRID) == 24
    assert (
        len(MODREP_LR_NL_GRID)
        * len(MODREP_GAMMA_CF_GRID)
        * len(MODREP_GAMMA_CS_GRID)
        * len(MODREP_LAM_NL_GRID)
        == 24
    )
    assert ENTITY_BUCKETS == 256 and (ENTITY_BUCKETS & (ENTITY_BUCKETS - 1)) == 0
    assert len(MODEL_NAMES) == 12


validate_protocol()
