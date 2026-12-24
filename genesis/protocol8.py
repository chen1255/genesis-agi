"""Frozen E008 protocol parameters: decoupled unbiased-probe routing & Platt calibration across 3 real streams.

Committed strictly BEFORE any E008 model, experiment, or test code exists.
Addresses E007's two diagnosed failure causes:
  1. Delay-adaptive mid/slow timescale spectrum (gamma_fast in {0.88, 0.94}, gamma_slow in {0.992, 0.997});
  2. Two-channel decoupled active learning:
     - Channel A (10% deterministic unbiased periodic probe, t % 10 == 0): updates Fixed-Share gate,
       CUSUM surprise monitor, and a 2-parameter online Platt recalibrator (a_cal, b_cal) UNBIASEDLY;
     - Channel B (remaining 10% active BALD + uncertainty queries): updates expert weights ONLY.
Evaluated across 3 independent real-world domains (81,792 held-out steps, 238 blocks), including
brand-new unseen US commercial flight delays (`airlines_48k`), all under <= 512B recoverable state.
"""

from __future__ import annotations

from genesis import protocol6 as p6
from genesis.protocol6 import DatasetSpec

AIRLINES_SPEC = DatasetSpec(
    name="airlines",
    rel_path="data/e008/airlines_48k.csv.gz",
    total_rows=48000,
    d_raw=7,
    block_size=400,
    sandbox_start=0,
    sandbox_end=6000,  # 15 blocks
    dev_start=6000,
    dev_end=12000,  # 15 blocks
    test_start=12000,
    test_end=48000,  # 90 blocks (36,000 held-out flights)
    gz_bytes=402788,
    gz_sha256="e930e7c83ff11763eba07603291ca3349e390c9adb6a2db2222526a799e3db2d",
    raw_bytes=1260358,
    raw_sha256="60a5515acb5b0b511cfaa8cfcfc730421501764e21ad9969a3aef4b9cfb47f1d",
)

DATASETS: tuple[DatasetSpec, ...] = p6.DATASETS + (AIRLINES_SPEC,)
DATASET_MAP: dict[str, DatasetSpec] = {spec.name: spec for spec in DATASETS}
DATASET_NAMES: tuple[str, ...] = tuple(spec.name for spec in DATASETS)

# --- Delayed partial-feedback & hard token-bucket harness parameters ---
LABEL_BUDGET: float = 0.20
TOKEN_INIT: float = 1.0
TOKEN_BURST: float = 8.0
PERIODIC_STEP: int = 5  # Passive 1-in-5 (= 20%)
PROBE_PERIOD: int = 10  # Channel A: 10% deterministic unbiased probe + Channel B: 10% active

DELAYS: dict[str, int] = {
    "elec": 12,  # 6 hours
    "weather": 7,  # 7 days
    "airlines": 30,  # 30 flights (~1-2h departure-to-arrival realization delay)
}

# --- Adaptive deterministic token-aware query threshold controller ---
TAU_STEP: float = 0.04
TAU_INIT: float = 0.70
TAU_MIN: float = 0.0
TAU_MAX: float = 3.0
TAU_TOKEN_PRESSURE: float = 0.04
TAU_TOKEN_TARGET: float = 3.0
SHADOW_BURST_MIN_TOKENS: float = 1.5

# --- 2-Parameter Unbiased-Probe Online Platt Recalibrator constants ---
CAL_A_INIT: float = 1.0
CAL_B_INIT: float = 0.0
CAL_HA_INIT: float = 4.0
CAL_HB_INIT: float = 2.0
CAL_GAMMA: float = 0.985
CAL_LR: float = 0.5
CAL_PULL: float = 0.005  # gentle anchor toward identity (a=1, b=0)
CAL_A_MIN: float = 0.25
CAL_A_MAX: float = 2.0
CAL_B_MIN: float = -2.0
CAL_B_MAX: float = 2.0

# --- Fixed DecoupledGated mechanism constants ---
GATED_MAX_SKILLS: int = 4
GATED_LR_SLOW: float = 0.5
GATED_ALPHA_SHARE: float = 0.005
GATED_ETA_MIX: float = 1.0
GATED_CUSUM_DELTA: float = 0.35
GATED_CUSUM_THRESH: float = 4.5
GATED_SHADOW_THETA: float = 3.0
GATED_SHADOW_MIN_N: int = 8
GATED_SHADOW_MAX_N: int = 32
GATED_SHADOW_MARGIN: float = 0.02
GATED_MIN_DWELL: int = 16
GATED_SKILL_SEP: float = 1.0
GATED_ARCHIVE_PERIOD: int = 48
GATED_SKILL_RECENCY_W: float = 0.25

# --- 512B recoverable binary state codec (int16 quantized skills, Q=2048 -> max 443B <= 512B) ---
STATE_CAP_BYTES: int = 512
STATE_MAGIC: bytes = b"G8"
STATE_VERSION: int = 1
SKILL_Q: float = 2048.0

# --- Symmetric 24-config DEV selection grids ---
ONLINE_LR_GRID: tuple[float, ...] = (0.5, 1.0, 1.5)
ONLINE_GAMMA_GRID: tuple[float, ...] = (0.78, 0.86, 0.92, 0.96, 0.98, 0.992, 0.996, 0.999)
# 3 x 8 = 24 configs

GATED_LR_FAST_GRID: tuple[float, ...] = (0.8, 1.2)
GATED_GAMMA_FAST_GRID: tuple[float, ...] = (0.88, 0.94)
GATED_GAMMA_SLOW_GRID: tuple[float, ...] = (0.992, 0.997)
GATED_W_BALD_GRID: tuple[float, ...] = (1.5, 3.0, 4.5)
# 2 x 2 x 2 x 3 = 24 configs

ORACLE_FULL_100_CFG: dict[str, float] = {
    "lr_fast": 1.5,
    "gamma_fast": 0.78,
    "gamma_slow": 0.985,
    "alpha_share": 0.01,
}

# --- Pre-registered evaluation thresholds ---
CI_Z: float = 1.96
C1_MAX_STREAM_REGRESSION: float = 0.005
C4_MAX_STREAM_REGRESSION: float = 0.002

MODEL_NAMES: tuple[str, ...] = (
    "majority_20",
    "persistence_20",
    "online_periodic_shared",
    "online_uncert_shared",
    "online_cal_uncert_shared",
    "online_periodic_per_stream",
    "gated_off",
    "gated_nocal",
    "gated_passive",
    "gated_uncert",
    "gated_nosk",
    "gated_decoupled",
    "oracle_full_100",
)

BUDGETED_MODELS: tuple[str, ...] = (
    "majority_20",
    "persistence_20",
    "online_periodic_shared",
    "online_uncert_shared",
    "online_cal_uncert_shared",
    "online_periodic_per_stream",
    "gated_off",
    "gated_nocal",
    "gated_passive",
    "gated_uncert",
    "gated_nosk",
    "gated_decoupled",
)


def validate_protocol() -> None:
    p6.validate_protocol()
    assert len(DATASETS) == 3
    assert len(ONLINE_LR_GRID) * len(ONLINE_GAMMA_GRID) == 24
    assert (
        len(GATED_LR_FAST_GRID)
        * len(GATED_GAMMA_FAST_GRID)
        * len(GATED_GAMMA_SLOW_GRID)
        * len(GATED_W_BALD_GRID)
        == 24
    )
    for spec in DATASETS:
        assert 0 == spec.sandbox_start < spec.sandbox_end == spec.dev_start
        assert spec.dev_start < spec.dev_end == spec.test_start
        assert spec.test_start < spec.test_end == spec.total_rows
        assert (spec.dev_end - spec.dev_start) % spec.block_size == 0
        assert (spec.test_end - spec.test_start) % spec.block_size == 0
        assert spec.name in DELAYS and DELAYS[spec.name] > 0
        dim = spec.d_raw + 1
        # Peak binary size with int16 skills:
        # 43B header (2sBBBBBIIIHHfffff) + 8*d_raw (mu,var f32) + 24*dim (fast/slow/shadow f32)
        # + 2*K*dim (skills int16) + 4*K (recency u32) + 4*(2+K) (weights f32) + 8 (cusum,shadow_llr f32)
        peak = (
            43
            + 8 * spec.d_raw
            + 24 * dim
            + 2 * GATED_MAX_SKILLS * dim
            + 4 * GATED_MAX_SKILLS
            + 4 * (2 + GATED_MAX_SKILLS)
            + 8
        )
        assert peak <= STATE_CAP_BYTES, f"{spec.name} peak state {peak}B > {STATE_CAP_BYTES}B"


validate_protocol()
