"""Frozen E006 protocol parameters: non-synthetic real-world streaming benchmark exit.

Committed BEFORE any E006 model or experiment code exists, enforcing:
  - Fixed pinned real-world datasets (elec, weather) with hard SHA-256 verification;
  - Strictly non-overlapping chronological splits (SANDBOX / DEV / TEST) with cold start;
  - Exact 512-byte per-step recoverable binary state budget;
  - Symmetric 24-config DEV selection grids for both online_linear and gated_stream;
  - Pre-registered Pareto criteria C0 + C1..C4 using block-paired 95% confidence intervals.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    rel_path: str
    total_rows: int
    d_raw: int
    block_size: int
    sandbox_start: int
    sandbox_end: int
    dev_start: int
    dev_end: int
    test_start: int
    test_end: int
    gz_bytes: int
    gz_sha256: str
    raw_bytes: int
    raw_sha256: str

    @property
    def dev_blocks(self) -> int:
        return (self.dev_end - self.dev_start) // self.block_size

    @property
    def test_blocks(self) -> int:
        return (self.test_end - self.test_start) // self.block_size


DATASETS: tuple[DatasetSpec, ...] = (
    DatasetSpec(
        name="elec",
        rel_path="data/e006/elec.csv.gz",
        total_rows=45312,
        d_raw=6,
        block_size=384,  # 8 days x 48 half-hours/day
        sandbox_start=0,
        sandbox_end=5760,  # 15 blocks
        dev_start=5760,
        dev_end=11520,  # 15 blocks
        test_start=11520,
        test_end=45312,  # 88 blocks (33,792 steps)
        gz_bytes=687545,
        gz_sha256="67a53c45ac6d607360377e81aa3d3fc9db8cd9ed6580d499ab49f10131e9fdcc",
        raw_bytes=3200586,
        raw_sha256="cdf901433885f29eca6911f70c0eeafb50d90596c879c30c5b99f5a2e8e734ff",
    ),
    DatasetSpec(
        name="weather",
        rel_path="data/e006/weather.csv.gz",
        total_rows=18159,
        d_raw=8,
        block_size=200,  # 200 daily observations/block
        sandbox_start=0,
        sandbox_end=3159,  # exploration only
        dev_start=3159,
        dev_end=6159,  # 15 blocks (3,000 steps)
        test_start=6159,
        test_end=18159,  # 60 blocks (12,000 steps)
        gz_bytes=231817,
        gz_sha256="fa2d28112f3e973b730f0b5f15a208d1d469001e0ae3b2fc2ef968040805d943",
        raw_bytes=772138,
        raw_sha256="3c38f05bdc5c4cb115f122414c66976e3662c875d96d7199d9e47fc46aff150e",
    ),
)

DATASET_MAP: dict[str, DatasetSpec] = {spec.name: spec for spec in DATASETS}
DATASET_NAMES: tuple[str, ...] = tuple(spec.name for spec in DATASETS)

# --- Strictly causal online feature normalizer & numeric safety ---
ALPHA_NORM: float = 0.005
CLIP_Z: float = 4.0
NORM_VAR_INIT: float = 1e-4
NORM_VAR_EPS: float = 1e-6
NORM_DIFF_EPS: float = 1e-12
PROB_EPS: float = 1e-6
SIGMOID_CLIP: float = 35.0

# --- Diagonal discounted-curvature Online Newton constants ---
NEWTON_LAM: float = 1.0
NEWTON_W_CLIP: float = 10.0
NEWTON_L2_RATE: float = 0.002

# --- Fixed baseline & oracle constants ---
NOCONTEXT_GAMMA: float = 0.92
STATIC_LINEAR_LR: float = 1.0
STATIC_LINEAR_GAMMA: float = 1.0
ORACLE_STATIC_L2: float = 2.0
ORACLE_BLOCK_L2: float = 1.0
ORACLE_IRLS_ITERS: int = 30
ORACLE_W_CLIP: float = 12.0

# --- Recoverable binary state hard budget (bytes) ---
STATE_CAP_BYTES: int = 512
STATE_MAGIC: bytes = b"G6"
STATE_VERSION: int = 1

# --- Fixed GatedStream mechanism constants (frozen before seeing DEV/TEST) ---
GATED_MAX_SKILLS: int = 4
GATED_LR_SLOW: float = 0.5
GATED_ETA_MIX: float = 1.0  # Exact exp-concave Bayes / Fixed-Share log-loss mixing
GATED_CUSUM_DELTA: float = 0.35
GATED_CUSUM_THRESH: float = 5.0
GATED_SHADOW_GAMMA: float = 0.78
GATED_SHADOW_THETA: float = 3.5
GATED_SHADOW_MIN_N: int = 16
GATED_SHADOW_MAX_N: int = 64
GATED_SHADOW_MARGIN: float = 0.02
GATED_MIN_DWELL: int = 64
GATED_SKILL_SEP: float = 1.0
GATED_ARCHIVE_PERIOD: int = 192
GATED_SKILL_RECENCY_W: float = 0.25

# --- Symmetric 24-config DEV grids (identical tuning budget for baseline & candidate) ---
ONLINE_LINEAR_LR_GRID: tuple[float, ...] = (0.5, 1.0, 1.5)
ONLINE_LINEAR_GAMMA_GRID: tuple[float, ...] = (0.75, 0.80, 0.85, 0.90, 0.95, 0.98, 0.995, 1.0)
# 3 x 8 = 24 configs

GATED_LR_FAST_GRID: tuple[float, ...] = (1.0, 1.5)
GATED_GAMMA_FAST_GRID: tuple[float, ...] = (0.78, 0.84)
GATED_GAMMA_SLOW_GRID: tuple[float, ...] = (0.985, 0.995)
GATED_ALPHA_SHARE_GRID: tuple[float, ...] = (0.002, 0.005, 0.01)
# 2 x 2 x 2 x 3 = 24 configs

# --- Pre-registered evaluation thresholds & statistics ---
CI_Z: float = 1.96
C3_PER_STREAM_MAX_REGRESSION: float = 0.005  # Max allowed NLL regression vs per-stream baseline
C4_PER_STREAM_MAX_REGRESSION: float = 0.002  # Max allowed NLL regression vs gated_nosk

# --- Full 11-model Three-Anchor + Ablation lineup ---
MODEL_NAMES: tuple[str, ...] = (
    "majority",
    "persistence",
    "nocontext",
    "static_linear",
    "online_linear_shared",
    "online_linear_per_stream",
    "gated_off",
    "gated_nosk",
    "gated_stream",
    "oracle_static",
    "oracle_block",
)

STATEFUL_ONLINE_MODELS: tuple[str, ...] = (
    "majority",
    "persistence",
    "nocontext",
    "static_linear",
    "online_linear_shared",
    "online_linear_per_stream",
    "gated_off",
    "gated_nosk",
    "gated_stream",
)


def validate_protocol() -> None:
    """Assert split non-overlap, exact block alignment, and grid budget symmetry."""
    assert len(ONLINE_LINEAR_LR_GRID) * len(ONLINE_LINEAR_GAMMA_GRID) == 24
    assert (
        len(GATED_LR_FAST_GRID)
        * len(GATED_GAMMA_FAST_GRID)
        * len(GATED_GAMMA_SLOW_GRID)
        * len(GATED_ALPHA_SHARE_GRID)
        == 24
    )
    for spec in DATASETS:
        assert 0 == spec.sandbox_start < spec.sandbox_end == spec.dev_start
        assert spec.dev_start < spec.dev_end == spec.test_start
        assert spec.test_start < spec.test_end == spec.total_rows
        assert (spec.dev_end - spec.dev_start) % spec.block_size == 0
        assert (spec.test_end - spec.test_start) % spec.block_size == 0
        assert spec.dev_blocks >= 10
        assert spec.test_blocks >= 50
        # Worst-case binary state check:
        # 14 header + 4 n_seen + 2*4*d_raw + 6*4*(d_raw+1) + 4*4*(d_raw+1) + 4*4 + 6*4 + 8
        dim = spec.d_raw + 1
        max_bytes = 14 + 4 + 8 * spec.d_raw + (6 + GATED_MAX_SKILLS) * 4 * dim + 4 * GATED_MAX_SKILLS + 4 * (2 + GATED_MAX_SKILLS) + 8
        assert max_bytes <= STATE_CAP_BYTES, f"{spec.name} peak state {max_bytes} > {STATE_CAP_BYTES}"


validate_protocol()
