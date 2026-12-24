"""E008 two-channel decoupled unbiased-probe routing, online Platt calibration, and 512B binary codec.

Strictly Python 3.12 standard library only.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import math
import struct
from collections import deque
from pathlib import Path

from genesis import protocol6 as p6
from genesis import protocol8 as p8
from genesis.active_stream import LN2, TokenAwareThreshold
from genesis.realstream import (
    CausalNormalizer,
    binary_entropy_and_var,
    clip_prob,
    logloss,
    sigmoid,
)

_REPO_ROOT = Path(__file__).resolve().parent.parent

# Model type tags in E008 binary state header (magic b"G8", version 1)
TYPE_MAJ = 1
TYPE_PER = 2
TYPE_CAL_NEWTON = 3
TYPE_DECOUPLED_GATED = 4

_HDR_SIMPLE = struct.Struct("<2sBB")
_HDR_DECOUPLED = struct.Struct("<2sBBBBBIIIHHfffff")


def logit(p: float) -> float:
    pc = clip_prob(p)
    return math.log(pc / (1.0 - pc))


def load_e008_dataset(
    name: str,
    root: Path | None = None,
) -> tuple[tuple[tuple[float, ...], int], ...]:
    """Load any of the 3 pinned E008 real-world datasets after verifying both .gz and raw SHA-256."""
    if name not in p8.DATASET_MAP:
        raise ValueError(f"unknown E008 dataset: {name!r}")
    spec = p8.DATASET_MAP[name]
    base = _REPO_ROOT if root is None else Path(root)
    gz_bytes = (base / spec.rel_path).read_bytes()
    if len(gz_bytes) != spec.gz_bytes:
        raise ValueError(f"{name} gz size mismatch: {len(gz_bytes)} != {spec.gz_bytes}")
    gz_sha = hashlib.sha256(gz_bytes).hexdigest()
    if gz_sha != spec.gz_sha256:
        raise ValueError(f"{name} gz sha256 mismatch: {gz_sha} != {spec.gz_sha256}")
    raw = gzip.decompress(gz_bytes)
    if len(raw) != spec.raw_bytes:
        raise ValueError(f"{name} raw size mismatch: {len(raw)} != {spec.raw_bytes}")
    raw_sha = hashlib.sha256(raw).hexdigest()
    if raw_sha != spec.raw_sha256:
        raise ValueError(f"{name} raw sha256 mismatch: {raw_sha} != {spec.raw_sha256}")

    reader = csv.reader(io.StringIO(raw.decode("utf-8")))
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
        yr = row[-1]
        if yr in ("0", "0.0"):
            y = 0
        elif yr in ("1", "1.0"):
            y = 1
        else:
            raise ValueError(f"{name} row {idx} invalid label {yr!r}")
        rows.append((xs, y))
    if len(rows) != spec.total_rows:
        raise ValueError(f"{name} row count {len(rows)} != {spec.total_rows}")
    return tuple(rows)


def get_e008_split(
    rows: tuple[tuple[tuple[float, ...], int], ...],
    name: str,
    split: str,
) -> tuple[tuple[tuple[float, ...], int], ...]:
    spec = p8.DATASET_MAP[name]
    if split == "sandbox":
        return rows[spec.sandbox_start : spec.sandbox_end]
    if split == "dev":
        return rows[spec.dev_start : spec.dev_end]
    if split == "test":
        return rows[spec.test_start : spec.test_end]
    raise ValueError(f"unknown split: {split!r}")


def _validate_header(blob: bytes, expected_type: int) -> None:
    if not isinstance(blob, (bytes, bytearray)):
        raise ValueError("state blob must be bytes")
    if len(blob) > p8.STATE_CAP_BYTES:
        raise ValueError(f"state blob {len(blob)}B exceeds {p8.STATE_CAP_BYTES}B cap")
    if len(blob) < _HDR_SIMPLE.size:
        raise ValueError("state blob truncated before header")
    magic, ver, mtype = _HDR_SIMPLE.unpack_from(blob, 0)
    if magic != p8.STATE_MAGIC:
        raise ValueError(f"invalid E008 state magic: {magic!r}")
    if ver != p8.STATE_VERSION:
        raise ValueError(f"unsupported E008 state version: {ver}")
    if mtype != expected_type:
        raise ValueError(f"E008 model type mismatch: got {mtype}, expected {expected_type}")


def _update_platt(
    a_cal: float,
    b_cal: float,
    ha_cal: float,
    hb_cal: float,
    p_raw: float,
    y_old: int,
) -> tuple[float, float, float, float]:
    """Single 2-parameter online Newton Platt calibration update on an unbiased probe."""
    z = logit(p_raw)
    pc = sigmoid(a_cal * z + b_cal)
    err = float(y_old) - pc
    wt = pc * (1.0 - pc)
    cg = p8.CAL_GAMMA
    ha = cg * ha_cal + wt * z * z
    hb = cg * hb_cal + wt
    pull = p8.CAL_PULL
    a_new = (1.0 - pull) * a_cal + pull * 1.0 + p8.CAL_LR * err * z / (ha + p8.CAL_HA_INIT)
    b_new = (1.0 - pull) * b_cal + p8.CAL_LR * err / (hb + p8.CAL_HB_INIT)
    if a_new < p8.CAL_A_MIN:
        a_new = p8.CAL_A_MIN
    elif a_new > p8.CAL_A_MAX:
        a_new = p8.CAL_A_MAX
    if b_new < p8.CAL_B_MIN:
        b_new = p8.CAL_B_MIN
    elif b_new > p8.CAL_B_MAX:
        b_new = p8.CAL_B_MAX
    return a_new, b_new, ha, hb


class E008MajorityModel:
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

    def propose_query(self, t: int, x: tuple[float, ...], tokens: float) -> tuple[bool, bool, float]:
        return (t % p8.PERIODIC_STEP) == 0, True, 0.0

    def after_query(self, is_probe: bool, granted: bool) -> None:
        pass

    def observe_unlabeled(self, x: tuple[float, ...]) -> None:
        pass

    def observe_labeled(self, x_old: tuple[float, ...], y_old: int, is_probe: bool) -> None:
        if y_old not in (0, 1):
            raise ValueError(f"y must be 0 or 1, got {y_old!r}")
        self.n += 1
        self.ones += y_old

    def dump_state(self) -> bytes:
        return self._STRUCT.pack(p8.STATE_MAGIC, p8.STATE_VERSION, TYPE_MAJ, self.n, self.ones)

    def restore_state(self, blob: bytes) -> None:
        _validate_header(blob, TYPE_MAJ)
        if len(blob) != self._STRUCT.size:
            raise ValueError(f"expected {self._STRUCT.size}B, got {len(blob)}B")
        _, _, _, n, ones = self._STRUCT.unpack(blob)
        if ones > n:
            raise ValueError(f"invalid counts: {ones} > {n}")
        self.n = n
        self.ones = ones


class E008PersistenceModel:
    _STRUCT = struct.Struct("<2sBBbIIII")

    def __init__(self, d_raw: int = 1) -> None:
        self.d_raw = d_raw
        self.reset()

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

    def propose_query(self, t: int, x: tuple[float, ...], tokens: float) -> tuple[bool, bool, float]:
        return (t % p8.PERIODIC_STEP) == 0, True, 0.0

    def after_query(self, is_probe: bool, granted: bool) -> None:
        pass

    def observe_unlabeled(self, x: tuple[float, ...]) -> None:
        pass

    def observe_labeled(self, x_old: tuple[float, ...], y_old: int, is_probe: bool) -> None:
        if y_old not in (0, 1):
            raise ValueError(f"y must be 0 or 1, got {y_old!r}")
        if self.last_y == 1:
            self.c1_n += 1
            self.c1_1 += y_old
        elif self.last_y == 0:
            self.c0_n += 1
            self.c0_1 += y_old
        self.last_y = y_old

    def dump_state(self) -> bytes:
        return self._STRUCT.pack(
            p8.STATE_MAGIC,
            p8.STATE_VERSION,
            TYPE_PER,
            self.last_y,
            self.c0_n,
            self.c0_1,
            self.c1_n,
            self.c1_1,
        )

    def restore_state(self, blob: bytes) -> None:
        _validate_header(blob, TYPE_PER)
        if len(blob) != self._STRUCT.size:
            raise ValueError(f"expected {self._STRUCT.size}B, got {len(blob)}B")
        _, _, _, last_y, c0_n, c0_1, c1_n, c1_1 = self._STRUCT.unpack(blob)
        if last_y not in (-1, 0, 1) or c0_1 > c0_n or c1_1 > c1_n:
            raise ValueError("invalid E008PersistenceModel state")
        if last_y == -1 and (c0_n != 0 or c1_n != 0):
            raise ValueError("inconsistent last_y=-1 state")
        self.last_y, self.c0_n, self.c0_1, self.c1_n, self.c1_1 = last_y, c0_n, c0_1, c1_n, c1_1


class CalibratedActiveDiagNewton:
    """Single-timescale discounted Online Newton with optional unbiased-probe 2-param Platt calibrator."""

    def __init__(
        self,
        d_raw: int,
        lr: float = 1.0,
        gamma: float = 0.98,
        policy: str = "uncert",  # "periodic" or "uncert"
        use_cal: bool = False,
        budget: float = p8.LABEL_BUDGET,
        probe_period: int = p8.PROBE_PERIOD,
    ) -> None:
        if policy not in ("periodic", "uncert"):
            raise ValueError(f"unknown policy: {policy!r}")
        self.norm = CausalNormalizer(d_raw)
        self.d_raw = d_raw
        self.dim = self.norm.dim
        self.lr = lr
        self.gamma = gamma
        self.policy = policy
        self.use_cal = use_cal
        self.lam = p6.NEWTON_LAM
        self.w_clip = p6.NEWTON_W_CLIP
        self.l2_pull = 1.0 - p6.NEWTON_L2_RATE * (1.0 - gamma)
        self.ctrl = TokenAwareThreshold(budget=budget, probe_period=probe_period)
        self._pack_struct = struct.Struct(f"<2sBBBBIIfffff{2 * d_raw + 2 * self.dim}f")
        self.reset()

    def reset(self) -> None:
        self.norm.reset()
        self.w = [0.0] * self.dim
        self.h = [0.0] * self.dim
        self.total_steps = 0
        self.ctrl.reset()
        self.a_cal = p8.CAL_A_INIT
        self.b_cal = p8.CAL_B_INIT
        self.ha_cal = p8.CAL_HA_INIT
        self.hb_cal = p8.CAL_HB_INIT

    def _raw_prob(self, phi: list[float]) -> float:
        dot = 0.0
        w = self.w
        for i in range(self.dim):
            dot += w[i] * phi[i]
        return clip_prob(sigmoid(dot))

    def _calibrate(self, p_raw: float) -> float:
        if not self.use_cal:
            return p_raw
        return clip_prob(sigmoid(self.a_cal * logit(p_raw) + self.b_cal))

    def predict_proba(self, x: tuple[float, ...]) -> float:
        phi = self.norm.features(x)
        return self._calibrate(self._raw_prob(phi))

    def predict(self, x: tuple[float, ...]) -> int:
        return 1 if self.predict_proba(x) >= 0.5 else 0

    def propose_query(self, t: int, x: tuple[float, ...], tokens: float) -> tuple[bool, bool, float]:
        if self.policy == "periodic":
            return (t % p8.PERIODIC_STEP) == 0, True, 0.0
        p = self.predict_proba(x)
        ent, _ = binary_entropy_and_var(p)
        want, isp = self.ctrl.want(t, ent / LN2, tokens, False)
        return want, isp, 0.0

    def after_query(self, is_probe: bool, granted: bool) -> None:
        if self.policy != "periodic":
            self.ctrl.update(is_probe, granted)

    def observe_unlabeled(self, x: tuple[float, ...]) -> None:
        self.norm.update(x)
        self.total_steps += 1

    def observe_labeled(self, x_old: tuple[float, ...], y_old: int, is_probe: bool) -> None:
        if y_old not in (0, 1):
            raise ValueError(f"y must be 0 or 1, got {y_old!r}")
        phi = self.norm.features(x_old)
        if self.use_cal and is_probe:
            p_raw = self._raw_prob(phi)
            self.a_cal, self.b_cal, self.ha_cal, self.hb_cal = _update_platt(
                self.a_cal, self.b_cal, self.ha_cal, self.hb_cal, p_raw, y_old
            )
        w = self.w
        h = self.h
        dim = self.dim
        dot = 0.0
        for i in range(dim):
            dot += w[i] * phi[i]
        p = sigmoid(dot)
        err = float(y_old) - p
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

    def dump_state(self) -> bytes:
        flags = 1 if self.use_cal else 0
        return self._pack_struct.pack(
            p8.STATE_MAGIC,
            p8.STATE_VERSION,
            TYPE_CAL_NEWTON,
            flags,
            self.d_raw,
            self.norm.n_seen,
            self.total_steps,
            self.ctrl.tau,
            self.a_cal,
            self.b_cal,
            self.ha_cal,
            self.hb_cal,
            *self.norm.mu,
            *self.norm.var,
            *self.w,
            *self.h,
        )

    def restore_state(self, blob: bytes) -> None:
        _validate_header(blob, TYPE_CAL_NEWTON)
        if len(blob) != self._pack_struct.size:
            raise ValueError(f"expected {self._pack_struct.size}B, got {len(blob)}B")
        vals = self._pack_struct.unpack(blob)
        flags, d_raw, n_seen, total_steps = vals[3], vals[4], vals[5], vals[6]
        if flags & ~1:
            raise ValueError(f"unknown flags {flags}")
        if bool(flags & 1) != self.use_cal:
            raise ValueError("use_cal flag mismatch")
        if d_raw != self.d_raw:
            raise ValueError(f"d_raw mismatch: {d_raw} != {self.d_raw}")
        tau, a_cal, b_cal, ha_cal, hb_cal = vals[7:12]
        for v in (tau, a_cal, b_cal, ha_cal, hb_cal):
            if not math.isfinite(v):
                raise ValueError("non-finite scalar in state")
        if not (p8.TAU_MIN <= tau <= p8.TAU_MAX + 1e-4):
            raise ValueError(f"invalid tau: {tau}")
        if not (p8.CAL_A_MIN - 1e-4 <= a_cal <= p8.CAL_A_MAX + 1e-4):
            raise ValueError(f"invalid a_cal: {a_cal}")
        if not (p8.CAL_B_MIN - 1e-4 <= b_cal <= p8.CAL_B_MAX + 1e-4):
            raise ValueError(f"invalid b_cal: {b_cal}")
        if ha_cal < 0.0 or hb_cal < 0.0:
            raise ValueError("negative calibrator curvature")
        floats = vals[12:]
        for v in floats:
            if not math.isfinite(v):
                raise ValueError("non-finite vector entry in state")
        dim = self.dim
        mu = list(floats[0:d_raw])
        var = list(floats[d_raw : 2 * d_raw])
        w = list(floats[2 * d_raw : 2 * d_raw + dim])
        h = list(floats[2 * d_raw + dim : 2 * d_raw + 2 * dim])
        if any(v < 0.0 for v in var) or any(v < 0.0 for v in h):
            raise ValueError("negative var or h")
        wc = self.w_clip + 1e-4
        if any(abs(v) > wc for v in w):
            raise ValueError("weight out of bounds")
        self.norm.n_seen = n_seen
        self.norm.mu = mu
        self.norm.var = var
        self.total_steps = total_steps
        self.ctrl.tau = min(p8.TAU_MAX, max(p8.TAU_MIN, tau))
        self.a_cal = min(p8.CAL_A_MAX, max(p8.CAL_A_MIN, a_cal))
        self.b_cal = min(p8.CAL_B_MAX, max(p8.CAL_B_MIN, b_cal))
        self.ha_cal = ha_cal
        self.hb_cal = hb_cal
        self.w = w
        self.h = h


class DecoupledCalibratedGated:
    """Two-channel decoupled unbiased-probe gate & Platt-calibrated multi-timescale GatedStream.

    Channel A (Unbiased Probe, t % 10 == 0): updates Platt calibrator (a_cal, b_cal),
      Fixed-Share Bayesian gate weights pi_t, CUSUM monitor, AND experts (w_fast, w_slow).
    Channel B (Active BALD + Uncertainty, remaining 10%): updates experts ONLY (zero gate/cal bias).

    When `gate_enabled=False`, reduces BIT-FOR-BIT to CalibratedActiveDiagNewton(use_cal=False, policy="uncert").
    Peak state with int16 quantized skills (Q=2048): 443B (weather) / 403B (airlines) / 363B (elec) <= 512B.
    """

    def __init__(
        self,
        d_raw: int,
        lr_fast: float = 0.8,
        gamma_fast: float = 0.94,
        gamma_slow: float = 0.992,
        w_bald: float = 3.0,
        policy: str = "decoupled",  # "periodic", "uncert", "decoupled"
        use_cal: bool = True,
        gate_enabled: bool = True,
        max_skills: int = p8.GATED_MAX_SKILLS,
        lr_slow: float = p8.GATED_LR_SLOW,
        alpha_share: float = p8.GATED_ALPHA_SHARE,
        budget: float = p8.LABEL_BUDGET,
        probe_period: int = p8.PROBE_PERIOD,
        archive_period: int = p8.GATED_ARCHIVE_PERIOD,
    ) -> None:
        if policy not in ("periodic", "uncert", "decoupled"):
            raise ValueError(f"unknown policy: {policy!r}")
        self.norm = CausalNormalizer(d_raw)
        self.d_raw = d_raw
        self.dim = self.norm.dim
        self.lr_fast = lr_fast
        self.gamma_fast = gamma_fast
        self.gamma_slow = gamma_slow
        self.w_bald = w_bald
        self.policy = policy
        self.use_cal = use_cal
        self.gate_enabled = gate_enabled
        self.max_skills = max_skills
        self.lr_slow = lr_slow
        self.alpha_share = alpha_share
        self.archive_period = archive_period

        self.lam = p6.NEWTON_LAM
        self.w_clip = p6.NEWTON_W_CLIP
        self._l2_fast = 1.0 - p6.NEWTON_L2_RATE * (1.0 - gamma_fast)
        self._l2_slow = 1.0 - p6.NEWTON_L2_RATE * (1.0 - gamma_slow)
        self._shadow_gamma = min(0.92, gamma_fast)
        self._l2_shadow = 1.0 - p6.NEWTON_L2_RATE * (1.0 - self._shadow_gamma)
        self.ctrl = TokenAwareThreshold(budget=budget, probe_period=probe_period)

        # Precompiled struct packers (header 43B; skills packed as exact int16 Q=2048!)
        self._pack_off = struct.Struct(f"<2sBBBBBIIIHHfffff{2 * d_raw + 2 * self.dim}f")
        self._pack_on: dict[int, struct.Struct] = {}
        for n_sk in range(max_skills + 1):
            n_f_pre = 2 * d_raw + 6 * self.dim
            n_h_sk = n_sk * self.dim
            n_f_post = (2 + n_sk) + 2
            fmt = (
                f"<2sBBBBBIIIHHfffff{n_f_pre}f"
                + (f"{n_h_sk}h" if n_sk > 0 else "")
                + (f"{n_sk}I" if n_sk > 0 else "")
                + f"{n_f_post}f"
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
        self.labeled_steps = 0
        self.total_steps = 0
        self.since_archive = 0
        self.cusum = 0.0
        self.shadow_active = False
        self.shadow_n = 0
        self.shadow_llr = 0.0
        self.a_cal = p8.CAL_A_INIT
        self.b_cal = p8.CAL_B_INIT
        self.ha_cal = p8.CAL_HA_INIT
        self.hb_cal = p8.CAL_HB_INIT
        self.ctrl.reset()

        self.n_shadow_promos = 0
        self.n_archives = 0

    def _pred_w(self, w: list[float], phi: list[float]) -> float:
        dot = 0.0
        for i in range(self.dim):
            dot += w[i] * phi[i]
        return clip_prob(sigmoid(dot))

    def _raw_mix(self, phi: list[float]) -> tuple[float, list[float]]:
        pf = self._pred_w(self.w_fast, phi)
        ps = self._pred_w(self.w_slow, phi)
        probs = [pf, ps]
        for sk in self.skills:
            probs.append(self._pred_w(sk, phi))
        p_mix_raw = 0.0
        for wt, pc in zip(self.weights, probs):
            p_mix_raw += wt * pc
        return clip_prob(p_mix_raw), probs

    def _calibrate(self, p_raw: float) -> float:
        if not self.use_cal:
            return p_raw
        return clip_prob(sigmoid(self.a_cal * logit(p_raw) + self.b_cal))

    def predict_proba(self, x: tuple[float, ...]) -> float:
        phi = self.norm.features(x)
        if not self.gate_enabled:
            return self._pred_w(self.w_fast, phi)
        p_mix, _ = self._raw_mix(phi)
        return self._calibrate(p_mix)

    def predict(self, x: tuple[float, ...]) -> int:
        return 1 if self.predict_proba(x) >= 0.5 else 0

    def compute_uncertainty_and_bald(self, x: tuple[float, ...]) -> tuple[float, float]:
        phi = self.norm.features(x)
        if not self.gate_enabled:
            pf = self._pred_w(self.w_fast, phi)
            ent, _ = binary_entropy_and_var(pf)
            return ent / LN2, 0.0
        p_mix, probs = self._raw_mix(phi)
        p_cal = self._calibrate(p_mix)
        h_cal, _ = binary_entropy_and_var(p_cal)
        unc = h_cal / LN2
        h_mix, _ = binary_entropy_and_var(p_mix)
        exp_h = 0.0
        for wt, pc in zip(self.weights, probs):
            hp, _ = binary_entropy_and_var(pc)
            exp_h += wt * hp
        bald = (h_mix - exp_h) / LN2
        if bald < 0.0:
            bald = 0.0
        return unc, bald

    def propose_query(self, t: int, x: tuple[float, ...], tokens: float) -> tuple[bool, bool, float]:
        if self.policy == "periodic":
            bald = self.compute_uncertainty_and_bald(x)[1] if self.gate_enabled else 0.0
            return (t % p8.PERIODIC_STEP) == 0, True, bald
        if not self.gate_enabled:
            p = self.predict_proba(x)
            ent, _ = binary_entropy_and_var(p)
            want, isp = self.ctrl.want(t, ent / LN2, tokens, False)
            return want, isp, 0.0
        unc, bald = self.compute_uncertainty_and_bald(x)
        if self.policy == "uncert":
            want, isp = self.ctrl.want(t, unc, tokens, False)
            return want, isp, bald
        score = unc + self.w_bald * bald
        want, isp = self.ctrl.want(t, score, tokens, self.shadow_active)
        return want, isp, bald

    def after_query(self, is_probe: bool, granted: bool) -> None:
        if self.policy != "periodic":
            self.ctrl.update(is_probe, granted)

    def observe_unlabeled(self, x: tuple[float, ...]) -> None:
        self.norm.update(x)
        self.total_steps += 1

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

    def _archive_snapshot(self, w_snap: list[float]) -> None:
        if self.max_skills <= 0:
            return
        dim = self.dim
        skills = self.skills
        best_idx = -1
        best_d2 = 1e18
        sep_sq = p8.GATED_SKILL_SEP * p8.GATED_SKILL_SEP
        for idx, sk in enumerate(skills):
            d2 = 0.0
            for i in range(dim):
                diff = w_snap[i] - sk[i]
                d2 += diff * diff
            if d2 < best_d2:
                best_d2 = d2
                best_idx = idx
        if best_idx >= 0 and best_d2 < sep_sq:
            sk = skills[best_idx]
            for i in range(dim):
                sk[i] = 0.5 * sk[i] + 0.5 * w_snap[i]
            self.skill_recency[best_idx] = self.labeled_steps
            self.n_archives += 1
            return
        if len(skills) < self.max_skills:
            skills.append(w_snap[:])
            self.skill_recency.append(self.labeled_steps)
            init_w = self.alpha_share / (2 + len(skills))
            scale = 1.0 - init_w
            self.weights = [w * scale for w in self.weights] + [init_w]
            self.n_archives += 1
        else:
            weights = self.weights
            n_sk = len(skills)
            top = 0
            top_w = weights[2]
            for i in range(1, n_sk):
                if weights[2 + i] > top_w:
                    top_w = weights[2 + i]
                    top = i
            evict = -1
            evict_key = (2.0, 1 << 60)
            for i in range(n_sk):
                if i == top:
                    continue
                key = (weights[2 + i], self.skill_recency[i])
                if key < evict_key:
                    evict_key = key
                    evict = i
            skills[evict] = w_snap[:]
            self.skill_recency[evict] = self.labeled_steps
            self.n_archives += 1

    def observe_labeled(self, x_old: tuple[float, ...], y_old: int, is_probe: bool) -> None:
        if y_old not in (0, 1):
            raise ValueError(f"y must be 0 or 1, got {y_old!r}")
        phi = self.norm.features(x_old)
        if not self.gate_enabled:
            self._update_newton(
                self.w_fast, self.h_fast, phi, y_old, self.lr_fast, self.gamma_fast, self._l2_fast
            )
            return

        p_mix, probs = self._raw_mix(phi)
        lls = [logloss(p, y_old) for p in probs]

        # CHANNEL A (UNBIASED PROBES ONLY): update Platt calibrator, Fixed-Share gate, and CUSUM!
        if is_probe:
            if self.use_cal:
                self.a_cal, self.b_cal, self.ha_cal, self.hb_cal = _update_platt(
                    self.a_cal, self.b_cal, self.ha_cal, self.hb_cal, p_mix, y_old
                )

            min_ll = min(lls)
            m = len(self.weights)
            unnorm = [self.weights[c] * math.exp(-p8.GATED_ETA_MIX * (lls[c] - min_ll)) for c in range(m)]
            tot = sum(unnorm)
            if tot > 0.0:
                inv = 1.0 / tot
                post = [u * inv for u in unnorm]
            else:
                post = [1.0 / m] * m
            a_sw = self.alpha_share
            one_m_a = 1.0 - a_sw
            share_add = a_sw / m
            new_weights = [one_m_a * p + share_add for p in post]
            self.weights = new_weights

            rec_w = p8.GATED_SKILL_RECENCY_W
            for k in range(len(self.skills)):
                if new_weights[2 + k] > rec_w:
                    self.skill_recency[k] = self.labeled_steps

            p_cal_cur = self._calibrate(p_mix)
            ll_cal = logloss(p_cal_cur, y_old)
            ent_m, var_m = binary_entropy_and_var(p_cal_cur)
            z_surp = (ll_cal - ent_m) / math.sqrt(var_m + 0.25)
            c_new = self.cusum + z_surp - p8.GATED_CUSUM_DELTA
            self.cusum = c_new if c_new > 0.0 else 0.0
            if not self.shadow_active and self.cusum >= p8.GATED_CUSUM_THRESH:
                self.shadow_active = True
                self.w_shadow = self.w_slow[:]
                self.h_shadow = [0.0] * self.dim
                self.shadow_n = 0
                self.shadow_llr = 0.0

        if self.shadow_active:
            psh = self._pred_w(self.w_shadow, phi)
            ll_sh = logloss(psh, y_old)
            if is_probe:
                s_llr = self.shadow_llr + (lls[0] - ll_sh - p8.GATED_SHADOW_MARGIN)
                self.shadow_llr = s_llr if s_llr > 0.0 else 0.0
            self._update_newton(
                self.w_shadow, self.h_shadow, phi, y_old, self.lr_fast, self._shadow_gamma, self._l2_shadow
            )
            self.shadow_n += 1
            if self.shadow_n >= p8.GATED_SHADOW_MIN_N and self.shadow_llr >= p8.GATED_SHADOW_THETA:
                if self.since_archive >= p8.GATED_MIN_DWELL and self.weights[0] >= 0.30:
                    self._archive_snapshot(self.w_fast)
                    self.since_archive = 0
                self.w_fast = self.w_shadow[:]
                self.h_fast = self.h_shadow[:]
                self.shadow_active = False
                self.cusum = 0.0
                self.shadow_n = 0
                self.shadow_llr = 0.0
                self.n_shadow_promos += 1
            elif self.shadow_n > p8.GATED_SHADOW_MAX_N:
                self.shadow_active = False
                self.cusum = 0.0
                self.shadow_n = 0
                self.shadow_llr = 0.0

        # BOTH Channels A & B train fast & slow experts!
        self._update_newton(
            self.w_fast, self.h_fast, phi, y_old, self.lr_fast, self.gamma_fast, self._l2_fast
        )
        self._update_newton(
            self.w_slow, self.h_slow, phi, y_old, self.lr_slow, self.gamma_slow, self._l2_slow
        )

        self.labeled_steps += 1
        self.since_archive += 1
        if self.archive_period > 0 and self.since_archive >= self.archive_period:
            dim = self.dim
            w_bar = [0.0] * dim
            all_vecs = [self.w_fast, self.w_slow] + self.skills
            for wt_c, vec in zip(self.weights, all_vecs):
                for i in range(dim):
                    w_bar[i] += wt_c * vec[i]
            self._archive_snapshot(w_bar)
            self.since_archive = 0

    def dump_state(self) -> bytes:
        flags = (
            (1 if self.gate_enabled else 0)
            | (2 if self.shadow_active else 0)
            | (4 if self.use_cal else 0)
        )
        if not self.gate_enabled:
            return self._pack_off.pack(
                p8.STATE_MAGIC,
                p8.STATE_VERSION,
                TYPE_DECOUPLED_GATED,
                flags,
                self.d_raw,
                0,
                self.norm.n_seen,
                self.labeled_steps,
                self.total_steps,
                min(65535, self.since_archive),
                min(65535, self.shadow_n),
                self.ctrl.tau,
                self.a_cal,
                self.b_cal,
                self.ha_cal,
                self.hb_cal,
                *self.norm.mu,
                *self.norm.var,
                *self.w_fast,
                *self.h_fast,
            )
        n_sk = len(self.skills)
        args: list[object] = [
            p8.STATE_MAGIC,
            p8.STATE_VERSION,
            TYPE_DECOUPLED_GATED,
            flags,
            self.d_raw,
            n_sk,
            self.norm.n_seen,
            self.labeled_steps,
            self.total_steps,
            min(65535, self.since_archive),
            min(65535, self.shadow_n),
            self.ctrl.tau,
            self.a_cal,
            self.b_cal,
            self.ha_cal,
            self.hb_cal,
        ]
        args.extend(self.norm.mu)
        args.extend(self.norm.var)
        args.extend(self.w_fast)
        args.extend(self.h_fast)
        args.extend(self.w_slow)
        args.extend(self.h_slow)
        args.extend(self.w_shadow)
        args.extend(self.h_shadow)
        q_scale = p8.SKILL_Q
        for sk in self.skills:
            for v in sk:
                iv = int(round(v * q_scale))
                if iv > 32767:
                    iv = 32767
                elif iv < -32767:
                    iv = -32767
                args.append(iv)
        if n_sk > 0:
            args.extend(self.skill_recency)
        args.extend(self.weights)
        args.append(self.cusum)
        args.append(self.shadow_llr)
        return self._pack_on[n_sk].pack(*args)

    def restore_state(self, blob: bytes) -> None:
        _validate_header(blob, TYPE_DECOUPLED_GATED)
        if len(blob) < _HDR_DECOUPLED.size:
            raise ValueError("DecoupledCalibratedGated state truncated before header")
        (
            _,
            _,
            _,
            flags,
            d_raw,
            n_sk,
            n_seen,
            labeled_steps,
            total_steps,
            since_arch,
            shadow_n,
            tau,
            a_cal,
            b_cal,
            ha_cal,
            hb_cal,
        ) = _HDR_DECOUPLED.unpack_from(blob, 0)
        if flags & ~7:
            raise ValueError(f"unknown flags: {flags}")
        gate_on = bool(flags & 1)
        shadow_on = bool(flags & 2)
        cal_on = bool(flags & 4)
        if gate_on != self.gate_enabled:
            raise ValueError("gate_enabled mismatch")
        if cal_on != self.use_cal:
            raise ValueError("use_cal mismatch")
        if d_raw != self.d_raw:
            raise ValueError(f"d_raw mismatch: {d_raw} != {self.d_raw}")
        for v in (tau, a_cal, b_cal, ha_cal, hb_cal):
            if not math.isfinite(v):
                raise ValueError("non-finite header float")
        if not (p8.TAU_MIN <= tau <= p8.TAU_MAX + 1e-4):
            raise ValueError(f"invalid tau: {tau}")
        if not (p8.CAL_A_MIN - 1e-4 <= a_cal <= p8.CAL_A_MAX + 1e-4):
            raise ValueError(f"invalid a_cal: {a_cal}")
        if not (p8.CAL_B_MIN - 1e-4 <= b_cal <= p8.CAL_B_MAX + 1e-4):
            raise ValueError(f"invalid b_cal: {b_cal}")
        if ha_cal < 0.0 or hb_cal < 0.0:
            raise ValueError("negative calibrator curvature")

        dim = self.dim
        if not gate_on:
            if n_sk != 0 or shadow_on:
                raise ValueError("invalid gate_off state")
            if len(blob) != self._pack_off.size:
                raise ValueError(f"expected {self._pack_off.size}B, got {len(blob)}B")
            vals = self._pack_off.unpack(blob)
            floats = vals[16:]
            for v in floats:
                if not math.isfinite(v):
                    raise ValueError("non-finite float in gate_off state")
            mu = list(floats[0:d_raw])
            var = list(floats[d_raw : 2 * d_raw])
            wf = list(floats[2 * d_raw : 2 * d_raw + dim])
            hf = list(floats[2 * d_raw + dim : 2 * d_raw + 2 * dim])
            if any(v < 0.0 for v in var) or any(v < 0.0 for v in hf):
                raise ValueError("negative var or h")
            if any(abs(v) > self.w_clip + 1e-4 for v in wf):
                raise ValueError("weight out of bounds")
            self.reset()
            self.norm.n_seen = n_seen
            self.norm.mu = mu
            self.norm.var = var
            self.w_fast = wf
            self.h_fast = hf
            self.labeled_steps = labeled_steps
            self.total_steps = total_steps
            self.since_archive = since_arch
            self.shadow_n = shadow_n
            self.ctrl.tau = min(p8.TAU_MAX, max(p8.TAU_MIN, tau))
            self.a_cal = min(p8.CAL_A_MAX, max(p8.CAL_A_MIN, a_cal))
            self.b_cal = min(p8.CAL_B_MAX, max(p8.CAL_B_MIN, b_cal))
            self.ha_cal = ha_cal
            self.hb_cal = hb_cal
            return

        if n_sk > self.max_skills:
            raise ValueError(f"n_skills {n_sk} exceeds max_skills {self.max_skills}")
        packer = self._pack_on[n_sk]
        if len(blob) != packer.size:
            raise ValueError(f"expected {packer.size}B, got {len(blob)}B")
        vals = packer.unpack(blob)
        pos = 16

        def take_floats(k: int) -> list[float]:
            nonlocal pos
            out = list(vals[pos : pos + k])
            pos += k
            for v in out:
                if not math.isfinite(v):
                    raise ValueError("non-finite float in DecoupledCalibratedGated state")
            return out

        mu = take_floats(d_raw)
        var = take_floats(d_raw)
        wf = take_floats(dim)
        hf = take_floats(dim)
        ws = take_floats(dim)
        hs = take_floats(dim)
        wsh = take_floats(dim)
        hsh = take_floats(dim)
        inv_q = 1.0 / p8.SKILL_Q
        skills: list[list[float]] = []
        for _ in range(n_sk):
            q_slice = vals[pos : pos + dim]
            pos += dim
            skills.append([iv * inv_q for iv in q_slice])
        recency = list(vals[pos : pos + n_sk]) if n_sk > 0 else []
        pos += n_sk
        weights = take_floats(2 + n_sk)
        cusum, shadow_llr = take_floats(2)

        if any(v < 0.0 for v in var):
            raise ValueError("negative normalizer variance")
        if any(v < 0.0 for v in hf) or any(v < 0.0 for v in hs) or any(v < 0.0 for v in hsh):
            raise ValueError("negative curvature")
        wc = self.w_clip + 1e-3
        for vec in (wf, ws, wsh, *skills):
            if any(abs(v) > wc for v in vec):
                raise ValueError("weight out of bounds")
        if any(v < 0.0 for v in weights) or abs(sum(weights) - 1.0) > 1e-4:
            raise ValueError(f"invalid simplex weights: {weights}")
        if cusum < 0.0 or shadow_llr < 0.0:
            raise ValueError("negative CUSUM/shadow_llr")
        if any(r > labeled_steps for r in recency):
            raise ValueError("skill recency exceeds labeled_steps")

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
        self.labeled_steps = labeled_steps
        self.total_steps = total_steps
        self.since_archive = since_arch
        self.shadow_active = shadow_on
        self.shadow_n = shadow_n
        self.ctrl.tau = min(p8.TAU_MAX, max(p8.TAU_MIN, tau))
        self.a_cal = min(p8.CAL_A_MAX, max(p8.CAL_A_MIN, a_cal))
        self.b_cal = min(p8.CAL_B_MAX, max(p8.CAL_B_MIN, b_cal))
        self.ha_cal = ha_cal
        self.hb_cal = hb_cal
        self.cusum = cusum
        self.shadow_llr = shadow_llr


def estimate_e008_ops(
    model_name: str,
    d_raw: int,
    n_skills: int = 0,
    labeled_arrived: bool = False,
    is_probe: bool = False,
    shadow_active: bool = False,
) -> int:
    dim = d_raw + 1
    if model_name == "majority_20":
        return 4 + (2 if labeled_arrived else 0)
    if model_name == "persistence_20":
        return 5 + (4 if labeled_arrived else 0)
    norm_ops = 9 * d_raw
    newton_ops = 10 * dim + 6
    if model_name in (
        "online_periodic_shared",
        "online_uncert_shared",
        "online_cal_uncert_shared",
        "online_periodic_per_stream",
        "gated_off",
    ):
        q_ops = 2 if "periodic" in model_name else 12
        cal_ops = 18 if (model_name == "online_cal_uncert_shared" and labeled_arrived and is_probe) else 0
        return norm_ops + 2 * dim + q_ops + cal_ops + (newton_ops if labeled_arrived else 0)
    m = 2 + n_skills
    pred_ops = m * (2 * dim + 3) + 2 * m + 6
    q_ops = 2 if model_name in ("gated_passive", "oracle_full_100") else (8 * m + 10)
    if not labeled_arrived:
        return norm_ops + pred_ops + q_ops
    gate_ops = (6 * m + 30) if (is_probe or model_name == "oracle_full_100") else 0
    upd_ops = 2 * newton_ops + (newton_ops + 2 * dim + 8 if shadow_active else 0)
    return norm_ops + pred_ops + q_ops + gate_ops + upd_ops


def run_e008_blocks(
    model,
    model_name: str,
    dataset_name: str,
    rows: tuple[tuple[tuple[float, ...], int], ...],
    start_row_offset: int,
    block_size: int,
    delay: int,
    budget: float = p8.LABEL_BUDGET,
    burst: float = p8.TOKEN_BURST,
    check_state_every_step: bool = True,
) -> list[dict[str, object]]:
    n = len(rows)
    assert n % block_size == 0
    n_blks = n // block_size
    spec = p8.DATASET_MAP[dataset_name]
    is_gated = isinstance(model, DecoupledCalibratedGated)

    tokens = p8.TOKEN_INIT
    queue: deque[tuple[int, tuple[float, ...], int, bool]] = deque()
    out: list[dict[str, object]] = []
    total_queries = 0
    prev_promos = 0
    prev_arch = 0

    for bi in range(n_blks):
        b_start = bi * block_size
        b_end = b_start + block_size
        correct = 0
        tot_ll = 0.0
        tot_brier = 0.0
        blk_queries = 0
        peak_b = 0
        sum_wf = 0.0
        sum_ws = 0.0
        sum_wk = 0.0
        ops_total = 0

        for t in range(b_start, b_end):
            arrived = False
            arrived_probe = False
            while queue and queue[0][0] <= t:
                _due, x_old, y_old, isp_old = queue.popleft()
                model.observe_labeled(x_old, y_old, isp_old)
                arrived = True
                arrived_probe = arrived_probe or isp_old

            x, y = rows[t]
            p = model.predict_proba(x)
            if (1 if p >= 0.5 else 0) == y:
                correct += 1
            tot_ll += logloss(p, y)
            d = p - float(y)
            tot_brier += d * d

            if t > 0:
                tokens = min(burst, tokens + budget)
            want, is_probe, _ = model.propose_query(t, x, tokens)
            granted = want and (tokens >= 1.0)
            if granted:
                tokens -= 1.0
                blk_queries += 1
                total_queries += 1
                if delay == 0:
                    model.observe_labeled(x, y, is_probe)
                    arrived = True
                    arrived_probe = arrived_probe or is_probe
                else:
                    queue.append((t + delay, x, y, is_probe))
            model.after_query(is_probe, granted)

            n_sk = len(model.skills) if (is_gated and model.gate_enabled) else 0
            sh_act = model.shadow_active if (is_gated and model.gate_enabled) else False
            ops_total += estimate_e008_ops(model_name, spec.d_raw, n_sk, arrived, arrived_probe, sh_act)
            model.observe_unlabeled(x)

            if is_gated and model.gate_enabled:
                sum_wf += model.weights[0]
                sum_ws += model.weights[1]
                sum_wk += sum(model.weights[2:])
            else:
                sum_wf += 1.0

            if check_state_every_step:
                sz = len(model.dump_state())
                if sz > p8.STATE_CAP_BYTES:
                    raise AssertionError(f"{model_name} on {dataset_name} step {t}: {sz}B > {p8.STATE_CAP_BYTES}B")
                if sz > peak_b:
                    peak_b = sz

        if not check_state_every_step:
            peak_b = len(model.dump_state())

        max_blk_q = int(math.floor(budget * block_size + 1e-9)) + int(math.ceil(burst))
        if blk_queries > max_blk_q:
            raise AssertionError(f"{model_name} block {bi} exceeded token bucket: {blk_queries} > {max_blk_q}")

        cur_p = model.n_shadow_promos if is_gated else 0
        cur_a = model.n_archives if is_gated else 0
        a_cal_v = model.a_cal if hasattr(model, "a_cal") else 1.0
        b_cal_v = model.b_cal if hasattr(model, "b_cal") else 0.0
        out.append(
            {
                "dataset": dataset_name,
                "block_id": bi,
                "start_row": start_row_offset + b_start,
                "end_row": start_row_offset + b_end,
                "model": model_name,
                "acc": correct / block_size,
                "logloss": tot_ll / block_size,
                "brier": tot_brier / block_size,
                "queries": blk_queries,
                "query_rate": blk_queries / block_size,
                "peak_B": peak_b,
                "shadow_promos": cur_p - prev_promos,
                "archives": cur_a - prev_arch,
                "w_fast": sum_wf / block_size,
                "w_slow": sum_ws / block_size,
                "w_skills": sum_wk / block_size,
                "a_cal": a_cal_v,
                "b_cal": b_cal_v,
                "ops_total": ops_total,
            }
        )
        prev_promos = cur_p
        prev_arch = cur_a

    max_tot = int(math.floor(budget * n + 1e-9)) + 1
    if total_queries > max_tot:
        raise AssertionError(f"{model_name} on {dataset_name} exceeded total budget: {total_queries} > {max_tot}")
    return out
