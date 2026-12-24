"""E006 real-world streaming data loader, causal normalizer, online/oracle models, and 512B binary codec.

Strictly Python 3.12 standard library only.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import math
import struct
from pathlib import Path

from genesis import protocol6 as p6

_REPO_ROOT = Path(__file__).resolve().parent.parent

# Model type tags in binary state header (after magic b"G6" and version=1)
TYPE_MAJORITY = 1
TYPE_PERSISTENCE = 2
TYPE_NOCONTEXT = 3
TYPE_DIAG_NEWTON = 4
TYPE_GATED_STREAM = 5

_HDR_SIMPLE = struct.Struct("<2sBB")
_HDR_GATED = struct.Struct("<2sBBBBBIIHH")


def sigmoid(z: float) -> float:
    if z >= 0.0:
        if z > p6.SIGMOID_CLIP:
            return 1.0
        return 1.0 / (1.0 + math.exp(-z))
    if z < -p6.SIGMOID_CLIP:
        return 0.0
    ez = math.exp(z)
    return ez / (1.0 + ez)


def clip_prob(p: float) -> float:
    eps = p6.PROB_EPS
    if p < eps:
        return eps
    if p > 1.0 - eps:
        return 1.0 - eps
    return p


def logloss(p: float, y: int) -> float:
    pc = clip_prob(p)
    return -math.log(pc) if y == 1 else -math.log(1.0 - pc)


def binary_entropy_and_var(p: float) -> tuple[float, float]:
    pc = clip_prob(p)
    q = 1.0 - pc
    lp = -math.log(pc)
    lq = -math.log(q)
    h = pc * lp + q * lq
    diff = lq - lp
    return h, pc * q * diff * diff


def load_dataset(
    name: str,
    root: Path | None = None,
) -> tuple[tuple[tuple[float, ...], int], ...]:
    """Load a pinned E006 gzipped CSV dataset after verifying both .gz and raw SHA-256."""
    if name not in p6.DATASET_MAP:
        raise ValueError(f"unknown E006 dataset: {name!r}")
    spec = p6.DATASET_MAP[name]
    base = _REPO_ROOT if root is None else Path(root)
    path = base / spec.rel_path
    gz_bytes = path.read_bytes()
    if len(gz_bytes) != spec.gz_bytes:
        raise ValueError(
            f"{name} gz size mismatch: got {len(gz_bytes)}, expected {spec.gz_bytes}"
        )
    gz_sha = hashlib.sha256(gz_bytes).hexdigest()
    if gz_sha != spec.gz_sha256:
        raise ValueError(
            f"{name} gz sha256 mismatch: got {gz_sha}, expected {spec.gz_sha256}"
        )
    raw = gzip.decompress(gz_bytes)
    if len(raw) != spec.raw_bytes:
        raise ValueError(
            f"{name} raw size mismatch: got {len(raw)}, expected {spec.raw_bytes}"
        )
    raw_sha = hashlib.sha256(raw).hexdigest()
    if raw_sha != spec.raw_sha256:
        raise ValueError(
            f"{name} raw sha256 mismatch: got {raw_sha}, expected {spec.raw_sha256}"
        )

    text = raw.decode("utf-8")
    reader = csv.reader(io.StringIO(text))
    _header = next(reader)
    rows: list[tuple[tuple[float, ...], int]] = []
    ncols = spec.d_raw + 1
    for idx, row in enumerate(reader):
        if len(row) != ncols:
            raise ValueError(f"{name} row {idx} has {len(row)} cols != {ncols}")
        xs = tuple(float(v) for v in row[:-1])
        for v in xs:
            if not math.isfinite(v):
                raise ValueError(f"{name} row {idx} non-finite feature {v!r}")
        y_raw = row[-1]
        if y_raw in ("0", "0.0"):
            y = 0
        elif y_raw in ("1", "1.0"):
            y = 1
        else:
            raise ValueError(f"{name} row {idx} invalid label {y_raw!r}")
        rows.append((xs, y))
    if len(rows) != spec.total_rows:
        raise ValueError(
            f"{name} row count mismatch: got {len(rows)}, expected {spec.total_rows}"
        )
    return tuple(rows)


def get_split(
    rows: tuple[tuple[tuple[float, ...], int], ...],
    name: str,
    split: str,
) -> tuple[tuple[tuple[float, ...], int], ...]:
    """Slice a loaded dataset cleanly into its frozen non-overlapping chronological split."""
    spec = p6.DATASET_MAP[name]
    if split == "sandbox":
        return rows[spec.sandbox_start : spec.sandbox_end]
    if split == "dev":
        return rows[spec.dev_start : spec.dev_end]
    if split == "test":
        return rows[spec.test_start : spec.test_end]
    raise ValueError(f"unknown split: {split!r}")


class CausalNormalizer:
    """Strictly causal EWMA online feature normalizer.

    `features(x)` is 100% read-only; `update(x)` mutates statistics strictly after observing `y`.
    """

    __slots__ = ("d_raw", "alpha_norm", "clip_z", "n_seen", "mu", "var")

    def __init__(
        self,
        d_raw: int,
        alpha_norm: float = p6.ALPHA_NORM,
        clip_z: float = p6.CLIP_Z,
    ) -> None:
        if d_raw <= 0:
            raise ValueError("d_raw must be positive")
        self.d_raw = d_raw
        self.alpha_norm = alpha_norm
        self.clip_z = clip_z
        self.n_seen = 0
        self.mu = [0.0] * d_raw
        self.var = [1.0] * d_raw

    @property
    def dim(self) -> int:
        return 1 + self.d_raw

    def reset(self) -> None:
        self.n_seen = 0
        self.mu = [0.0] * self.d_raw
        self.var = [1.0] * self.d_raw

    def features(self, x: tuple[float, ...]) -> list[float]:
        d_raw = self.d_raw
        if len(x) != d_raw:
            raise ValueError(f"expected {d_raw} features, got {len(x)}")
        if self.n_seen == 0:
            return [1.0] + [0.0] * d_raw
        cz = self.clip_z
        mu = self.mu
        var = self.var
        eps_diff = p6.NORM_DIFF_EPS
        eps_var = p6.NORM_VAR_EPS
        phi = [1.0]
        for j in range(d_raw):
            diff = x[j] - mu[j]
            if -eps_diff <= diff <= eps_diff:
                z = 0.0
            else:
                z = diff / math.sqrt(var[j] + eps_var)
                if z > cz:
                    z = cz
                elif z < -cz:
                    z = -cz
            phi.append(z)
        return phi

    def update(self, x: tuple[float, ...]) -> None:
        d_raw = self.d_raw
        if len(x) != d_raw:
            raise ValueError(f"expected {d_raw} features, got {len(x)}")
        mu = self.mu
        var = self.var
        n = self.n_seen
        if n == 0:
            v_init = p6.NORM_VAR_INIT
            for j in range(d_raw):
                mu[j] = x[j]
                var[j] = v_init
        else:
            a = 1.0 / (n + 1)
            if a < self.alpha_norm:
                a = self.alpha_norm
            one_m_a = 1.0 - a
            for j in range(d_raw):
                diff = x[j] - mu[j]
                mu[j] += a * diff
                var[j] = one_m_a * (var[j] + a * diff * diff)
        self.n_seen = n + 1


def _validate_header(blob: bytes, expected_type: int) -> None:
    if not isinstance(blob, (bytes, bytearray)):
        raise ValueError("state blob must be bytes")
    if len(blob) > p6.STATE_CAP_BYTES:
        raise ValueError(f"state blob {len(blob)}B exceeds {p6.STATE_CAP_BYTES}B cap")
    if len(blob) < _HDR_SIMPLE.size:
        raise ValueError("state blob truncated before header")
    magic, ver, mtype = _HDR_SIMPLE.unpack_from(blob, 0)
    if magic != p6.STATE_MAGIC:
        raise ValueError(f"invalid state magic: {magic!r}")
    if ver != p6.STATE_VERSION:
        raise ValueError(f"unsupported state version: {ver}")
    if mtype != expected_type:
        raise ValueError(f"model type mismatch: got {mtype}, expected {expected_type}")


class MajorityModel:
    """Cumulative Laplace-smoothed majority-class lower-bound anchor."""

    _STRUCT = struct.Struct("<2sBBII")

    def __init__(self, d_raw: int = 1) -> None:
        self.d_raw = d_raw
        self.n = 0
        self.ones = 0

    def reset(self) -> None:
        self.n = 0
        self.ones = 0

    def predict_proba(self, x: tuple[float, ...]) -> float:
        return clip_prob((self.ones + 1.0) / (self.n + 2.0))

    def predict(self, x: tuple[float, ...]) -> int:
        return 1 if self.predict_proba(x) >= 0.5 else 0

    def observe(self, x: tuple[float, ...], y: int) -> None:
        if y not in (0, 1):
            raise ValueError(f"y must be 0 or 1, got {y!r}")
        self.n += 1
        self.ones += y

    def dump_state(self) -> bytes:
        return self._STRUCT.pack(p6.STATE_MAGIC, p6.STATE_VERSION, TYPE_MAJORITY, self.n, self.ones)

    def restore_state(self, blob: bytes) -> None:
        _validate_header(blob, TYPE_MAJORITY)
        if len(blob) != self._STRUCT.size:
            raise ValueError(f"expected {self._STRUCT.size}B for MajorityModel, got {len(blob)}B")
        _, _, _, n, ones = self._STRUCT.unpack(blob)
        if ones > n:
            raise ValueError(f"invalid MajorityModel counts: ones={ones} > n={n}")
        self.n = n
        self.ones = ones


class PersistenceMarkov1Model:
    """Strictly causal Laplace-smoothed lag-1 Markov persistence lower-bound anchor."""

    _STRUCT = struct.Struct("<2sBBbIIII")

    def __init__(self, d_raw: int = 1) -> None:
        self.d_raw = d_raw
        self.last_y = -1
        self.c0_n = 0
        self.c0_1 = 0
        self.c1_n = 0
        self.c1_1 = 0

    def reset(self) -> None:
        self.last_y = -1
        self.c0_n = 0
        self.c0_1 = 0
        self.c1_n = 0
        self.c1_1 = 0

    def predict_proba(self, x: tuple[float, ...]) -> float:
        if self.last_y < 0:
            return 0.5
        if self.last_y == 1:
            return clip_prob((self.c1_1 + 1.0) / (self.c1_n + 2.0))
        return clip_prob((self.c0_1 + 1.0) / (self.c0_n + 2.0))

    def predict(self, x: tuple[float, ...]) -> int:
        return 1 if self.predict_proba(x) >= 0.5 else 0

    def observe(self, x: tuple[float, ...], y: int) -> None:
        if y not in (0, 1):
            raise ValueError(f"y must be 0 or 1, got {y!r}")
        if self.last_y == 1:
            self.c1_n += 1
            self.c1_1 += y
        elif self.last_y == 0:
            self.c0_n += 1
            self.c0_1 += y
        self.last_y = y

    def dump_state(self) -> bytes:
        return self._STRUCT.pack(
            p6.STATE_MAGIC,
            p6.STATE_VERSION,
            TYPE_PERSISTENCE,
            self.last_y,
            self.c0_n,
            self.c0_1,
            self.c1_n,
            self.c1_1,
        )

    def restore_state(self, blob: bytes) -> None:
        _validate_header(blob, TYPE_PERSISTENCE)
        if len(blob) != self._STRUCT.size:
            raise ValueError(
                f"expected {self._STRUCT.size}B for PersistenceMarkov1Model, got {len(blob)}B"
            )
        _, _, _, last_y, c0_n, c0_1, c1_n, c1_1 = self._STRUCT.unpack(blob)
        if last_y not in (-1, 0, 1):
            raise ValueError(f"invalid last_y: {last_y}")
        if c0_1 > c0_n or c1_1 > c1_n:
            raise ValueError(
                f"invalid Markov1 counts: c0={c0_1}/{c0_n}, c1={c1_1}/{c1_n}"
            )
        if last_y == -1 and (c0_n != 0 or c1_n != 0):
            raise ValueError("inconsistent Markov1 state: last_y=-1 with non-zero counts")
        self.last_y = last_y
        self.c0_n = c0_n
        self.c0_1 = c0_1
        self.c1_n = c1_n
        self.c1_1 = c1_1


class NoContextDiscountModel:
    """Non-contextual discounted Beta-Bernoulli rate tracker (no input features)."""

    _STRUCT = struct.Struct("<2sBBff")

    def __init__(self, d_raw: int = 1, gamma: float = p6.NOCONTEXT_GAMMA) -> None:
        self.d_raw = d_raw
        self.gamma = gamma
        self.eff_n = 0.0
        self.eff_ones = 0.0

    def reset(self) -> None:
        self.eff_n = 0.0
        self.eff_ones = 0.0

    def predict_proba(self, x: tuple[float, ...]) -> float:
        return clip_prob((self.eff_ones + 1.0) / (self.eff_n + 2.0))

    def predict(self, x: tuple[float, ...]) -> int:
        return 1 if self.predict_proba(x) >= 0.5 else 0

    def observe(self, x: tuple[float, ...], y: int) -> None:
        if y not in (0, 1):
            raise ValueError(f"y must be 0 or 1, got {y!r}")
        self.eff_n = self.gamma * self.eff_n + 1.0
        self.eff_ones = self.gamma * self.eff_ones + float(y)

    def dump_state(self) -> bytes:
        return self._STRUCT.pack(
            p6.STATE_MAGIC,
            p6.STATE_VERSION,
            TYPE_NOCONTEXT,
            self.eff_n,
            self.eff_ones,
        )

    def restore_state(self, blob: bytes) -> None:
        _validate_header(blob, TYPE_NOCONTEXT)
        if len(blob) != self._STRUCT.size:
            raise ValueError(
                f"expected {self._STRUCT.size}B for NoContextDiscountModel, got {len(blob)}B"
            )
        _, _, _, eff_n, eff_ones = self._STRUCT.unpack(blob)
        if not (math.isfinite(eff_n) and math.isfinite(eff_ones)):
            raise ValueError("non-finite NoContextDiscountModel state")
        if eff_n < 0.0 or eff_ones < 0.0 or eff_ones > eff_n + 1e-4:
            raise ValueError(
                f"invalid NoContextDiscountModel counts: eff_ones={eff_ones}, eff_n={eff_n}"
            )
        self.eff_n = eff_n
        self.eff_ones = min(eff_ones, eff_n)


class DiagNewtonOnline:
    """Discounted-curvature diagonal Online Newton logistic regression.

    Strong single-timescale baseline: decays per-coordinate Fisher curvature `h_i`
    instead of shrinking weights toward 0.
    """

    def __init__(
        self,
        d_raw: int,
        lr: float = 1.0,
        gamma: float = 0.99,
        lam: float = p6.NEWTON_LAM,
        alpha_norm: float = p6.ALPHA_NORM,
        w_clip: float = p6.NEWTON_W_CLIP,
    ) -> None:
        self.norm = CausalNormalizer(d_raw, alpha_norm=alpha_norm)
        self.d_raw = d_raw
        self.dim = self.norm.dim
        self.lr = lr
        self.gamma = gamma
        self.lam = lam
        self.w_clip = w_clip
        self.l2_pull = 1.0 - p6.NEWTON_L2_RATE * (1.0 - gamma)
        self.w = [0.0] * self.dim
        self.h = [0.0] * self.dim
        self._pack_struct = struct.Struct(f"<2sBBBI{2 * d_raw + 2 * self.dim}f")

    def reset(self) -> None:
        self.norm.reset()
        self.w = [0.0] * self.dim
        self.h = [0.0] * self.dim

    def predict_proba(self, x: tuple[float, ...]) -> float:
        phi = self.norm.features(x)
        w = self.w
        dot = 0.0
        for i in range(self.dim):
            dot += w[i] * phi[i]
        return clip_prob(sigmoid(dot))

    def predict(self, x: tuple[float, ...]) -> int:
        return 1 if self.predict_proba(x) >= 0.5 else 0

    def observe(self, x: tuple[float, ...], y: int) -> None:
        if y not in (0, 1):
            raise ValueError(f"y must be 0 or 1, got {y!r}")
        phi = self.norm.features(x)
        w = self.w
        h = self.h
        dim = self.dim
        dot = 0.0
        for i in range(dim):
            dot += w[i] * phi[i]
        p = sigmoid(dot)
        err = float(y) - p
        wt = p * (1.0 - p)
        g = self.gamma
        lam = self.lam
        lr = self.lr
        wc = self.w_clip
        l2_pull = self.l2_pull
        for i in range(dim):
            pi = phi[i]
            hi = g * h[i] + wt * pi * pi
            h[i] = hi
            wi = l2_pull * w[i] + lr * err * pi / (hi + lam)
            if wi > wc:
                wi = wc
            elif wi < -wc:
                wi = -wc
            w[i] = wi
        self.norm.update(x)

    def dump_state(self) -> bytes:
        return self._pack_struct.pack(
            p6.STATE_MAGIC,
            p6.STATE_VERSION,
            TYPE_DIAG_NEWTON,
            self.d_raw,
            self.norm.n_seen,
            *self.norm.mu,
            *self.norm.var,
            *self.w,
            *self.h,
        )

    def restore_state(self, blob: bytes) -> None:
        _validate_header(blob, TYPE_DIAG_NEWTON)
        if len(blob) != self._pack_struct.size:
            raise ValueError(
                f"expected {self._pack_struct.size}B for DiagNewtonOnline(d={self.d_raw}), got {len(blob)}B"
            )
        vals = self._pack_struct.unpack(blob)
        d_raw = vals[3]
        if d_raw != self.d_raw:
            raise ValueError(f"d_raw mismatch: got {d_raw}, expected {self.d_raw}")
        n_seen = vals[4]
        floats = vals[5:]
        for v in floats:
            if not math.isfinite(v):
                raise ValueError("non-finite float in DiagNewtonOnline state")
        dim = self.dim
        mu = list(floats[0:d_raw])
        var = list(floats[d_raw : 2 * d_raw])
        w = list(floats[2 * d_raw : 2 * d_raw + dim])
        h = list(floats[2 * d_raw + dim : 2 * d_raw + 2 * dim])
        if any(v < 0.0 for v in var):
            raise ValueError("negative normalizer variance in state")
        if any(v < 0.0 for v in h):
            raise ValueError("negative Fisher curvature in state")
        wc = self.w_clip + 1e-4
        if any(abs(v) > wc for v in w):
            raise ValueError("weight exceeds w_clip bound in state")
        self.norm.n_seen = n_seen
        self.norm.mu = mu
        self.norm.var = var
        self.w = w
        self.h = h


class GatedStream:
    """Slow/Fast + K-Skill Episodic Bank + Ensemble-Surprise CUSUM Shadow + Fixed-Share Gate.

    When `gate_enabled=False`, skips all slow/skill/shadow/gating logic and reduces
    BIT-FOR-BIT identically to `DiagNewtonOnline(lr_fast, gamma_fast)`.
    """

    def __init__(
        self,
        d_raw: int,
        lr_fast: float = 1.5,
        gamma_fast: float = 0.78,
        gamma_slow: float = 0.985,
        alpha_share: float = 0.005,
        gate_enabled: bool = True,
        max_skills: int = p6.GATED_MAX_SKILLS,
        lr_slow: float = p6.GATED_LR_SLOW,
        eta_mix: float = p6.GATED_ETA_MIX,
        lam: float = p6.NEWTON_LAM,
        alpha_norm: float = p6.ALPHA_NORM,
        w_clip: float = p6.NEWTON_W_CLIP,
        cusum_delta: float = p6.GATED_CUSUM_DELTA,
        cusum_thresh: float = p6.GATED_CUSUM_THRESH,
        shadow_gamma: float = p6.GATED_SHADOW_GAMMA,
        shadow_theta: float = p6.GATED_SHADOW_THETA,
        shadow_min_n: int = p6.GATED_SHADOW_MIN_N,
        shadow_max_n: int = p6.GATED_SHADOW_MAX_N,
        shadow_margin: float = p6.GATED_SHADOW_MARGIN,
        min_dwell: int = p6.GATED_MIN_DWELL,
        skill_sep: float = p6.GATED_SKILL_SEP,
        archive_period: int = p6.GATED_ARCHIVE_PERIOD,
    ) -> None:
        self.norm = CausalNormalizer(d_raw, alpha_norm=alpha_norm)
        self.d_raw = d_raw
        self.dim = self.norm.dim
        self.lr_fast = lr_fast
        self.gamma_fast = gamma_fast
        self.gamma_slow = gamma_slow
        self.alpha_share = alpha_share
        self.gate_enabled = gate_enabled
        self.max_skills = max_skills
        self.lr_slow = lr_slow
        self.eta_mix = eta_mix
        self.lam = lam
        self.w_clip = w_clip
        self.cusum_delta = cusum_delta
        self.cusum_thresh = cusum_thresh
        self.shadow_gamma = shadow_gamma
        self.shadow_theta = shadow_theta
        self.shadow_min_n = shadow_min_n
        self.shadow_max_n = shadow_max_n
        self.shadow_margin = shadow_margin
        self.min_dwell = min_dwell
        self.skill_sep = skill_sep
        self.archive_period = archive_period

        self._l2_fast = 1.0 - p6.NEWTON_L2_RATE * (1.0 - gamma_fast)
        self._l2_slow = 1.0 - p6.NEWTON_L2_RATE * (1.0 - gamma_slow)
        self._l2_shadow = 1.0 - p6.NEWTON_L2_RATE * (1.0 - shadow_gamma)

        # Precompiled struct packers keyed by n_skills for fast per-step binary state check
        self._pack_off = struct.Struct(f"<2sBBBBBIIHH{2 * d_raw + 2 * self.dim}f")
        self._pack_on: dict[int, struct.Struct] = {}
        for n_sk in range(max_skills + 1):
            n_floats_pre = 2 * d_raw + (6 + n_sk) * self.dim
            n_floats_post = (2 + n_sk) + 2
            fmt = (
                f"<2sBBBBBIIHH{n_floats_pre}f"
                + (f"{n_sk}I" if n_sk > 0 else "")
                + f"{n_floats_post}f"
            )
            self._pack_on[n_sk] = struct.Struct(fmt)

        self.reset()

    def reset(self) -> None:
        self.norm.reset()
        dim = self.dim
        self.w_fast = [0.0] * dim
        self.h_fast = [0.0] * dim
        self.w_slow = [0.0] * dim
        self.h_slow = [0.0] * dim
        self.w_shadow = [0.0] * dim
        self.h_shadow = [0.0] * dim
        self.skills: list[list[float]] = []
        self.skill_recency: list[int] = []
        self.weights = [0.5, 0.5]
        self.step_count = 0
        self.steps_since_archive = 0
        self.cusum = 0.0
        self.shadow_active = False
        self.shadow_n = 0
        self.shadow_llr = 0.0

        # Telemetry counters (not part of prediction logic)
        self.n_shadow_promos = 0
        self.n_archives = 0
        self.last_w_fast = 1.0 if not self.gate_enabled else 0.5
        self.last_w_slow = 0.0 if not self.gate_enabled else 0.5
        self.last_w_skills = 0.0

    def _pred_w(self, w: list[float], phi: list[float]) -> float:
        dot = 0.0
        for i in range(self.dim):
            dot += w[i] * phi[i]
        return clip_prob(sigmoid(dot))

    def _update_newton(
        self,
        w: list[float],
        h: list[float],
        phi: list[float],
        y: int,
        lr: float,
        gamma: float,
        l2_pull: float,
    ) -> None:
        dim = self.dim
        dot = 0.0
        for i in range(dim):
            dot += w[i] * phi[i]
        p = sigmoid(dot)
        err = float(y) - p
        wt = p * (1.0 - p)
        lam = self.lam
        wc = self.w_clip
        for i in range(dim):
            pi = phi[i]
            hi = gamma * h[i] + wt * pi * pi
            h[i] = hi
            wi = l2_pull * w[i] + lr * err * pi / (hi + lam)
            if wi > wc:
                wi = wc
            elif wi < -wc:
                wi = -wc
            w[i] = wi

    def predict_proba(self, x: tuple[float, ...]) -> float:
        phi = self.norm.features(x)
        pf = self._pred_w(self.w_fast, phi)
        if not self.gate_enabled:
            return pf
        weights = self.weights
        p_mix = weights[0] * pf + weights[1] * self._pred_w(self.w_slow, phi)
        skills = self.skills
        for k in range(len(skills)):
            p_mix += weights[2 + k] * self._pred_w(skills[k], phi)
        return clip_prob(p_mix)

    def predict(self, x: tuple[float, ...]) -> int:
        return 1 if self.predict_proba(x) >= 0.5 else 0

    def _archive_snapshot(self, w_snap: list[float]) -> None:
        if self.max_skills <= 0:
            return
        dim = self.dim
        skills = self.skills
        best_idx = -1
        best_dist_sq = 1e18
        sep_sq = self.skill_sep * self.skill_sep
        for idx, sk in enumerate(skills):
            d2 = 0.0
            for i in range(dim):
                diff = w_snap[i] - sk[i]
                d2 += diff * diff
            if d2 < best_dist_sq:
                best_dist_sq = d2
                best_idx = idx
        if best_idx >= 0 and best_dist_sq < sep_sq:
            sk = skills[best_idx]
            for i in range(dim):
                sk[i] = 0.5 * sk[i] + 0.5 * w_snap[i]
            self.skill_recency[best_idx] = self.step_count
            self.n_archives += 1
            return
        if len(skills) < self.max_skills:
            skills.append(w_snap[:])
            self.skill_recency.append(self.step_count)
            init_w = self.alpha_share / (2 + len(skills))
            scale = 1.0 - init_w
            self.weights = [w * scale for w in self.weights] + [init_w]
            self.n_archives += 1
        else:
            weights = self.weights
            n_sk = len(skills)
            top_skill = 0
            top_w = weights[2]
            for i in range(1, n_sk):
                if weights[2 + i] > top_w:
                    top_w = weights[2 + i]
                    top_skill = i
            evict = -1
            evict_key = (2.0, 1 << 60)
            for i in range(n_sk):
                if i == top_skill:
                    continue
                key = (weights[2 + i], self.skill_recency[i])
                if key < evict_key:
                    evict_key = key
                    evict = i
            skills[evict] = w_snap[:]
            self.skill_recency[evict] = self.step_count
            self.n_archives += 1

    def observe(self, x: tuple[float, ...], y: int) -> None:
        if y not in (0, 1):
            raise ValueError(f"y must be 0 or 1, got {y!r}")
        phi = self.norm.features(x)
        if not self.gate_enabled:
            self._update_newton(
                self.w_fast,
                self.h_fast,
                phi,
                y,
                self.lr_fast,
                self.gamma_fast,
                self._l2_fast,
            )
            self.norm.update(x)
            return

        # 1. Strictly pre-update candidate probabilities & log-losses
        pf = self._pred_w(self.w_fast, phi)
        ps = self._pred_w(self.w_slow, phi)
        probs = [pf, ps]
        skills = self.skills
        for sk in skills:
            probs.append(self._pred_w(sk, phi))
        lls = [logloss(p, y) for p in probs]

        weights = self.weights
        p_mix_raw = 0.0
        for w_c, p_c in zip(weights, probs):
            p_mix_raw += w_c * p_c
        p_mix = clip_prob(p_mix_raw)
        ll_mix = logloss(p_mix, y)

        self.last_w_fast = weights[0]
        self.last_w_slow = weights[1]
        self.last_w_skills = sum(weights[2:])

        # 2. Exact Bayesian Fixed-Share weight update (eta_mix = 1.0)
        eta = self.eta_mix
        min_ll = min(lls)
        m = len(weights)
        unnorm = [weights[c] * math.exp(-eta * (lls[c] - min_ll)) for c in range(m)]
        total = sum(unnorm)
        if total > 0.0:
            inv_tot = 1.0 / total
            post = [u * inv_tot for u in unnorm]
        else:
            post = [1.0 / m] * m
        a_sw = self.alpha_share
        one_m_a = 1.0 - a_sw
        share_add = a_sw / m
        new_weights = [one_m_a * p + share_add for p in post]
        self.weights = new_weights

        rec_thresh = p6.GATED_SKILL_RECENCY_W
        for k in range(len(skills)):
            if new_weights[2 + k] > rec_thresh:
                self.skill_recency[k] = self.step_count

        # 3. Scale-invariant calibrated-surprise CUSUM on ensemble prediction p_mix
        ent_m, var_m = binary_entropy_and_var(p_mix)
        z_surp = (ll_mix - ent_m) / math.sqrt(var_m + 0.25)
        c_new = self.cusum + z_surp - self.cusum_delta
        self.cusum = c_new if c_new > 0.0 else 0.0

        if not self.shadow_active and self.cusum >= self.cusum_thresh:
            self.shadow_active = True
            self.w_shadow = self.w_slow[:]
            self.h_shadow = [0.0] * self.dim
            self.shadow_n = 0
            self.shadow_llr = 0.0

        if self.shadow_active:
            psh = self._pred_w(self.w_shadow, phi)
            ll_sh = logloss(psh, y)
            s_llr = self.shadow_llr + (lls[0] - ll_sh - self.shadow_margin)
            self.shadow_llr = s_llr if s_llr > 0.0 else 0.0
            self._update_newton(
                self.w_shadow,
                self.h_shadow,
                phi,
                y,
                self.lr_fast,
                self.shadow_gamma,
                self._l2_shadow,
            )
            self.shadow_n += 1
            if self.shadow_n >= self.shadow_min_n and self.shadow_llr >= self.shadow_theta:
                if self.steps_since_archive >= self.min_dwell and self.weights[0] >= 0.30:
                    self._archive_snapshot(self.w_fast)
                    self.steps_since_archive = 0
                self.w_fast = self.w_shadow[:]
                self.h_fast = self.h_shadow[:]
                self.shadow_active = False
                self.cusum = 0.0
                self.shadow_n = 0
                self.shadow_llr = 0.0
                self.n_shadow_promos += 1
            elif self.shadow_n > self.shadow_max_n:
                self.shadow_active = False
                self.cusum = 0.0
                self.shadow_n = 0
                self.shadow_llr = 0.0

        # 4. Update fast & slow online Newton experts
        self._update_newton(
            self.w_fast,
            self.h_fast,
            phi,
            y,
            self.lr_fast,
            self.gamma_fast,
            self._l2_fast,
        )
        self._update_newton(
            self.w_slow,
            self.h_slow,
            phi,
            y,
            self.lr_slow,
            self.gamma_slow,
            self._l2_slow,
        )

        self.step_count += 1
        self.steps_since_archive += 1

        # 5. Periodic consensus archiving into episodic skill bank
        if self.archive_period > 0 and self.steps_since_archive >= self.archive_period:
            dim = self.dim
            w_bar = [0.0] * dim
            cur_w = self.weights
            all_vecs = [self.w_fast, self.w_slow] + self.skills
            for wt_c, vec in zip(cur_w, all_vecs):
                for i in range(dim):
                    w_bar[i] += wt_c * vec[i]
            self._archive_snapshot(w_bar)
            self.steps_since_archive = 0

        self.norm.update(x)

    def dump_state(self) -> bytes:
        flags = (1 if self.gate_enabled else 0) | (2 if self.shadow_active else 0)
        if not self.gate_enabled:
            return self._pack_off.pack(
                p6.STATE_MAGIC,
                p6.STATE_VERSION,
                TYPE_GATED_STREAM,
                flags,
                self.d_raw,
                0,
                self.norm.n_seen,
                self.step_count,
                min(65535, self.steps_since_archive),
                min(65535, self.shadow_n),
                *self.norm.mu,
                *self.norm.var,
                *self.w_fast,
                *self.h_fast,
            )
        n_sk = len(self.skills)
        args: list[object] = [
            p6.STATE_MAGIC,
            p6.STATE_VERSION,
            TYPE_GATED_STREAM,
            flags,
            self.d_raw,
            n_sk,
            self.norm.n_seen,
            self.step_count,
            min(65535, self.steps_since_archive),
            min(65535, self.shadow_n),
        ]
        args.extend(self.norm.mu)
        args.extend(self.norm.var)
        args.extend(self.w_fast)
        args.extend(self.h_fast)
        args.extend(self.w_slow)
        args.extend(self.h_slow)
        args.extend(self.w_shadow)
        args.extend(self.h_shadow)
        for sk in self.skills:
            args.extend(sk)
        if n_sk > 0:
            args.extend(self.skill_recency)
        args.extend(self.weights)
        args.append(self.cusum)
        args.append(self.shadow_llr)
        return self._pack_on[n_sk].pack(*args)

    def restore_state(self, blob: bytes) -> None:
        _validate_header(blob, TYPE_GATED_STREAM)
        if len(blob) < _HDR_GATED.size:
            raise ValueError("GatedStream state truncated before extended header")
        _, _, _, flags, d_raw, n_sk, n_seen, step_count, since_arch, shadow_n = (
            _HDR_GATED.unpack_from(blob, 0)
        )
        if flags & ~3:
            raise ValueError(f"unknown flags bits in GatedStream state: {flags}")
        gate_on = bool(flags & 1)
        shadow_on = bool(flags & 2)
        if gate_on != self.gate_enabled:
            raise ValueError(
                f"gate_enabled mismatch: blob={gate_on}, model={self.gate_enabled}"
            )
        if d_raw != self.d_raw:
            raise ValueError(f"d_raw mismatch: got {d_raw}, expected {self.d_raw}")
        if not gate_on:
            if n_sk != 0 or shadow_on:
                raise ValueError("invalid gate_off state with non-zero skills or active shadow")
            if len(blob) != self._pack_off.size:
                raise ValueError(
                    f"expected {self._pack_off.size}B for gate_off state, got {len(blob)}B"
                )
            vals = self._pack_off.unpack(blob)
            floats = vals[10:]
            for v in floats:
                if not math.isfinite(v):
                    raise ValueError("non-finite float in gate_off state")
            dim = self.dim
            mu = list(floats[0:d_raw])
            var = list(floats[d_raw : 2 * d_raw])
            wf = list(floats[2 * d_raw : 2 * d_raw + dim])
            hf = list(floats[2 * d_raw + dim : 2 * d_raw + 2 * dim])
            if any(v < 0.0 for v in var) or any(v < 0.0 for v in hf):
                raise ValueError("negative variance or curvature in gate_off state")
            wc = self.w_clip + 1e-4
            if any(abs(v) > wc for v in wf):
                raise ValueError("weight out of bounds in gate_off state")
            self.reset()
            self.norm.n_seen = n_seen
            self.norm.mu = mu
            self.norm.var = var
            self.w_fast = wf
            self.h_fast = hf
            self.step_count = step_count
            self.steps_since_archive = since_arch
            self.shadow_n = shadow_n
            return

        if n_sk > self.max_skills:
            raise ValueError(f"n_skills {n_sk} exceeds max_skills {self.max_skills}")
        packer = self._pack_on[n_sk]
        if len(blob) != packer.size:
            raise ValueError(
                f"expected {packer.size}B for GatedStream(d={d_raw}, k={n_sk}), got {len(blob)}B"
            )
        vals = packer.unpack(blob)
        pos = 10
        dim = self.dim

        def take_floats(k: int) -> list[float]:
            nonlocal pos
            out = list(vals[pos : pos + k])
            pos += k
            for v in out:
                if not math.isfinite(v):
                    raise ValueError("non-finite float in GatedStream state")
            return out

        mu = take_floats(d_raw)
        var = take_floats(d_raw)
        wf = take_floats(dim)
        hf = take_floats(dim)
        ws = take_floats(dim)
        hs = take_floats(dim)
        wsh = take_floats(dim)
        hsh = take_floats(dim)
        skills = [take_floats(dim) for _ in range(n_sk)]
        recency = list(vals[pos : pos + n_sk]) if n_sk > 0 else []
        pos += n_sk
        weights = take_floats(2 + n_sk)
        cusum, shadow_llr = take_floats(2)

        if any(v < 0.0 for v in var):
            raise ValueError("negative normalizer variance in GatedStream state")
        if any(v < 0.0 for v in hf) or any(v < 0.0 for v in hs) or any(v < 0.0 for v in hsh):
            raise ValueError("negative curvature in GatedStream state")
        wc = self.w_clip + 1e-4
        for vec in (wf, ws, wsh, *skills):
            if any(abs(v) > wc for v in vec):
                raise ValueError("weight out of bounds in GatedStream state")
        if any(v < 0.0 for v in weights) or abs(sum(weights) - 1.0) > 1e-4:
            raise ValueError(f"invalid Fixed-Share simplex weights: {weights}")
        if cusum < 0.0 or shadow_llr < 0.0:
            raise ValueError(f"negative CUSUM/shadow_llr: {cusum}, {shadow_llr}")
        if any(r > step_count for r in recency):
            raise ValueError("skill recency exceeds step_count")

        self.reset()
        self.norm.n_seen = n_seen
        self.norm.mu = mu
        self.norm.var = var
        self.w_fast = wf
        self.h_fast = hf
        self.w_slow = ws
        self.h_slow = hs
        self.w_shadow = wsh
        self.h_shadow = hsh
        self.skills = skills
        self.skill_recency = recency
        self.weights = weights
        self.step_count = step_count
        self.steps_since_archive = since_arch
        self.shadow_active = shadow_on
        self.shadow_n = shadow_n
        self.cusum = cusum
        self.shadow_llr = shadow_llr


def fit_batch_logistic(
    phis: list[list[float]],
    ys: list[int],
    l2: float = 1.0,
    iters: int = p6.ORACLE_IRLS_ITERS,
) -> list[float]:
    """Deterministic damped-IRLS L2-regularized logistic regression for hindsight oracle ceilings."""
    d = len(phis[0])
    w = [0.0] * d
    if not ys:
        return w
    w_clip = p6.ORACLE_W_CLIP
    for _ in range(iters):
        g = [0.0] * d
        h_mat = [[0.0] * d for _ in range(d)]
        for i in range(d):
            reg = l2 if i > 0 else 1e-3
            h_mat[i][i] = reg
            g[i] = -reg * w[i]
        for phi, y in zip(phis, ys):
            dot = 0.0
            for i in range(d):
                dot += w[i] * phi[i]
            p = sigmoid(dot)
            r = float(y) - p
            wt = p * (1.0 - p) + 1e-6
            for i in range(d):
                pi = phi[i]
                g[i] += r * pi
                hi = h_mat[i]
                wpi = wt * pi
                for j in range(i, d):
                    hi[j] += wpi * phi[j]
        for i in range(d):
            for j in range(i):
                h_mat[i][j] = h_mat[j][i]
        aug = [h_mat[i][:] + [g[i]] for i in range(d)]
        for col in range(d):
            piv = max(range(col, d), key=lambda r: abs(aug[r][col]))
            aug[col], aug[piv] = aug[piv], aug[col]
            pv = aug[col][col]
            if abs(pv) < 1e-12:
                continue
            inv = 1.0 / pv
            row_c = aug[col]
            for j in range(col, d + 1):
                row_c[j] *= inv
            for r in range(d):
                if r == col:
                    continue
                fac = aug[r][col]
                if fac != 0.0:
                    row_r = aug[r]
                    for j in range(col, d + 1):
                        row_r[j] -= fac * row_c[j]
        max_delta = 0.0
        for i in range(d):
            delta = aug[i][d]
            if abs(delta) > max_delta:
                max_delta = abs(delta)
            wi = w[i] + delta
            if wi > w_clip:
                wi = w_clip
            elif wi < -w_clip:
                wi = -w_clip
            w[i] = wi
        if max_delta < 1e-6:
            break
    return w


def estimate_step_ops(model_name: str, d_raw: int, n_skills: int = 0, shadow_active: bool = False) -> int:
    """Deterministic scalar arithmetic operation count per online step."""
    dim = d_raw + 1
    if model_name == "majority":
        return 4
    if model_name == "persistence":
        return 6
    if model_name == "nocontext":
        return 8
    norm_ops = 9 * d_raw
    newton_ops = 10 * dim + 6
    if model_name in ("static_linear", "online_linear_shared", "online_linear_per_stream", "gated_off"):
        return norm_ops + 2 * dim + newton_ops
    if model_name in ("gated_nosk", "gated_stream"):
        m = 2 + n_skills
        pred_ops = m * (2 * dim + 3) + 2 * m
        mix_ops = 6 * m + 12
        upd_ops = 2 * newton_ops + (newton_ops + 2 * dim + 8 if shadow_active else 0)
        return norm_ops + pred_ops + mix_ops + upd_ops
    if model_name in ("oracle_static", "oracle_block"):
        return norm_ops + 2 * dim + 3
    raise ValueError(f"unknown model_name for ops estimate: {model_name!r}")
