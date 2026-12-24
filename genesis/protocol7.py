"""Frozen E007 protocol parameters: delayed partial feedback & budgeted active querying on real streams.

Committed strictly BEFORE any E007 implementation or test code exists:
  - Reuses E006 pinned SHA-256-verified real streams (elec, weather) and exact SANDBOX/DEV/TEST splits;
  - Enforces a harness-controlled causal token bucket (20% budget, max burst 8.0) and non-zero label delays
    (elec: 12 steps = 6 hours; weather: 7 steps = 7 days);
  - Keeps recoverable binary model state strictly <= 512 bytes at every step (magic b"G7", version 1);
  - Uses symmetric 24-config DEV selection grids for both online baselines and unified gated_active;
  - Pre-registers C0 + C1..C4 Pareto criteria on block-paired 95% CIs.
"""

from __future__ import annotations

from genesis import protocol6 as p6

# Reuse pinned real-world datasets and exact non-overlapping splits from E006
DATASETS = p6.DATASETS
DATASET_MAP = p6.DATASET_MAP
DATASET_NAMES = p6.DATASET_NAMES

# --- Delayed partial-feedback & hard token-bucket harness parameters ---
LABEL_BUDGET: float = 0.20  # At most 20% of steps may query a true label
TOKEN_INIT: float = 1.0
TOKEN_BURST: float = 8.0
PERIODIC_STEP: int = 5  # Deterministic 1-in-5 passive baseline (= 20%)
PROBE_PERIOD: int = 25  # Deterministic 1-in-25 (= 4%) anti-blindness probe (Zliobaite 2014)

DELAYS: dict[str, int] = {
    "elec": 12,  # 12 half-hours = 6-hour market verification delay
    "weather": 7,  # 7 days = 1-week meteorological verification delay
}

# --- Adaptive deterministic token-aware query threshold controller ---
TAU_STEP: float = 0.04
TAU_INIT: float = 0.70
TAU_MIN: float = 0.0
TAU_MAX: float = 3.0
TAU_TOKEN_PRESSURE: float = 0.04
TAU_TOKEN_TARGET: float = 3.0
SHADOW_BURST_MIN_TOKENS: float = 1.5

# --- Fixed GatedActive mechanism constants (frozen before seeing DEV/TEST) ---
GATED_MAX_SKILLS: int = 4
GATED_LR_SLOW: float = 0.5
GATED_ALPHA_SHARE: float = 0.005
GATED_ETA_MIX: float = 1.0
GATED_CUSUM_DELTA: float = 0.35
GATED_CUSUM_THRESH: float = 4.5
GATED_SHADOW_GAMMA: float = 0.80
GATED_SHADOW_THETA: float = 3.0
GATED_SHADOW_MIN_N: int = 8
GATED_SHADOW_MAX_N: int = 32
GATED_SHADOW_MARGIN: float = 0.02
GATED_MIN_DWELL: int = 16
GATED_SKILL_SEP: float = 1.0
GATED_ARCHIVE_PERIOD: int = 48  # In labeled updates (~240 real steps at 20% budget)
GATED_SKILL_RECENCY_W: float = 0.25

# --- Recoverable binary state hard budget (bytes) ---
STATE_CAP_BYTES: int = 512
STATE_MAGIC: bytes = b"G7"
STATE_VERSION: int = 1

# --- Symmetric 24-config DEV grids (identical tuning budget for baseline & candidate) ---
ONLINE_LR_GRID: tuple[float, ...] = (0.5, 1.0, 1.5)
ONLINE_GAMMA_GRID: tuple[float, ...] = (0.70, 0.78, 0.85, 0.92, 0.96, 0.98, 0.992, 0.998)
# 3 x 8 = 24 configs

GATED_LR_FAST_GRID: tuple[float, ...] = (1.0, 1.5)
GATED_GAMMA_FAST_GRID: tuple[float, ...] = (0.76, 0.82)
GATED_GAMMA_SLOW_GRID: tuple[float, ...] = (0.990, 0.995)
GATED_W_BALD_GRID: tuple[float, ...] = (1.5, 3.0, 4.5)
# 2 x 2 x 2 x 3 = 24 configs

# --- Reference E006 100%-label immediate ceiling config (fixed from E006 DEV selection) ---
ORACLE_FULL_100_CFG: dict[str, float] = {
    "lr_fast": 1.5,
    "gamma_fast": 0.78,
    "gamma_slow": 0.985,
    "alpha_share": 0.01,
}

# --- Pre-registered evaluation thresholds ---
CI_Z: float = 1.96
MAX_STREAM_REGRESSION: float = 0.002

# --- Full 11-model lineup ---
MODEL_NAMES: tuple[str, ...] = (
    "majority_20",
    "persistence_20",
    "online_periodic_shared",
    "online_uncert_shared",
    "online_uncert_per_stream",
    "gated_off",
    "gated_passive",
    "gated_uncert",
    "gated_nosk",
    "gated_active",
    "oracle_full_100",
)

BUDGETED_MODELS: tuple[str, ...] = (
    "majority_20",
    "persistence_20",
    "online_periodic_shared",
    "online_uncert_shared",
    "online_uncert_per_stream",
    "gated_off",
    "gated_passive",
    "gated_uncert",
    "gated_nosk",
    "gated_active",
)


def validate_protocol() -> None:
    """Assert split invariants, symmetric grids, budget/delay validity, and <= 512B peak state."""
    p6.validate_protocol()
    assert 0.0 < LABEL_BUDGET < 1.0
    assert TOKEN_INIT >= 1.0 and TOKEN_BURST >= TOKEN_INIT
    assert PERIODIC_STEP == int(round(1.0 / LABEL_BUDGET))
    assert PROBE_PERIOD > PERIODIC_STEP
    assert len(ONLINE_LR_GRID) * len(ONLINE_GAMMA_GRID) == 24
    assert (
        len(GATED_LR_FAST_GRID)
        * len(GATED_GAMMA_FAST_GRID)
        * len(GATED_GAMMA_SLOW_GRID)
        * len(GATED_W_BALD_GRID)
        == 24
    )
    for spec in DATASETS:
        assert spec.name in DELAYS and DELAYS[spec.name] > 0
        dim = spec.d_raw + 1
        # Peak binary size for DetActiveGatedStream (header 19B + tau 4B + total_steps 4B + floats)
        # = 27 + 8*d_raw + (6 + K)*4*dim + 4*K + 4*(2 + K) + 8
        peak = (
            27
            + 8 * spec.d_raw
            + (6 + GATED_MAX_SKILLS) * 4 * dim
            + 4 * GATED_MAX_SKILLS
            + 4 * (2 + GATED_MAX_SKILLS)
            + 8
        )
        assert peak <= STATE_CAP_BYTES, f"{spec.name} peak state {peak}B > {STATE_CAP_BYTES}B"


validate_protocol()
