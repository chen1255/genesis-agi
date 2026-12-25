"""E012 8 KB 3-Domain Real-World Multi-Class Contextual Bandit models, zero-bias sketch, Quad+RFF12, and Page-Hinkley UCB.

Python 3.12 standard library ONLY (zero third-party dependencies).
Implements strictly causal 1-bit partial-feedback contextual bandit learners under a hard 8,192 B
recoverable binary state cap (`b"GC"` v1) across covtype (C=7, d=12), rialto (C=10, d=27),
and unseen INSECTS (C=6, d=33):
  - NonContextualBanditUCB12 (type 1): context-free discounted Beta-Bernoulli UCB lower bound
  - SingleBanditSoftmaxPH (types 2 & 3): single-timescale exact marginal-likelihood Fisher diagonal-Newton
    bandit (linear or joint Quad+RFF12 + BanditEntitySketchPosOnly; epsilon-greedy, const UCB, or PH UCB)
  - GatedModRepBanditPH (type 4): 8 KB 5-expert Fixed-Share Modular Multi-Representation Bandit
    (Linear fast/slow + Quad+RFF12 fast/slow + Zero-Bias Verified-Hit-Only EntitySketch) with
    Self-Centering Page-Hinkley Drift-Gated UCB (when gate_enabled=False, collapses BIT-FOR-BIT to
    SingleBanditSoftmaxPH(c, d_raw, use_nl=False, lr=1.0, gamma=0.95, lam=1.0, c_ucb=c_ucb, ph_gated=ph_gated)).
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import math
import struct
from operator import mul
from pathlib import Path
from typing import Any

from genesis import protocol12 as p12
from genesis.multiclass_bandit import (
    BanditEntitySketchEM,
    _bsm_eval,
    _bsm_upd_bandit,
    _bsm_upd_full_feedback,
    _splitmix64_u01,
    binary_event_brier,
    binary_event_logloss,
)
from genesis.multiclass_stream import (
    CausalNormalizer,
    _U8_LOG2_LUT,
    _q_i16_w,
    _q_log2_u8,
    make_rff_matrix,
)

TYPE_NONCTX_UCB12 = 1
TYPE_SINGLE_LIN_PH = 2
TYPE_SINGLE_NL_PH = 3
TYPE_GATED_MODREP_PH = 4

_MASK64 = (1 << 64) - 1
_INV_SQRT2 = 0.7071067811865475


def load_e012_dataset(
    name: str,
    root: Path | None = None,
) -> tuple[tuple[tuple[float, ...], int], ...]:
    """Load and dual-SHA-256 verify any pinned E012 dataset (covtype, rialto, or insects)."""
    if name not in p12.DATASET_MAP:
        raise ValueError(f"unknown E012 dataset: {name!r}")
    spec = p12.DATASET_MAP[name]
    base = Path(__file__).resolve().parent.parent if root is None else Path(root)
    path = base / spec.rel_path
    if not path.exists():
        raise FileNotFoundError(f"missing pinned E012 dataset: {path}")
    gz_bytes = path.read_bytes()
    if len(gz_bytes) != spec.gz_bytes or hashlib.sha256(gz_bytes).hexdigest() != spec.gz_sha256:
        raise ValueError(f"compressed checksum/size mismatch for {path}")
    raw_bytes = gzip.decompress(gz_bytes)
    if len(raw_bytes) != spec.raw_bytes or hashlib.sha256(raw_bytes).hexdigest() != spec.raw_sha256:
        raise ValueError(f"decompressed checksum/size mismatch for {path}")

    rows: list[tuple[tuple[float, ...], int]] = []
    reader = csv.reader(io.StringIO(raw_bytes.decode("utf-8")))
    header = next(reader, None)
    if header is None or len(header) != spec.d_raw + 1:
        raise ValueError(f"invalid CSV header in {path}")
    for line in reader:
        if len(line) != spec.d_raw + 1:
            raise ValueError(f"malformed row length in {path}")
        xs = tuple(float(v) for v in line[:-1])
        y = int(line[-1])
        if not (0 <= y < spec.n_classes):
            raise ValueError(f"invalid class {y} in {path}")
        rows.append((xs, y))
    if len(rows) != spec.total_rows:
        raise ValueError(f"row count {len(rows)} != {spec.total_rows} in {path}")
    return tuple(rows)


def get_e012_split(
    rows: tuple[tuple[tuple[float, ...], int], ...],
    name: str,
    split: str,
) -> tuple[tuple[tuple[float, ...], int], ...]:
    spec = p12.DATASET_MAP[name]
    if split == "sandbox":
        return rows[spec.sandbox_start : spec.sandbox_end]
    if split == "dev":
        return rows[spec.dev_start : spec.dev_end]
    if split == "test":
        return rows[spec.test_start : spec.test_end]
    raise ValueError(f"unknown split: {split!r}")


def _quad_rff_phi(phi_l: list[float], rff_mat: tuple[tuple[float, ...], ...]) -> list[float]:
    """Centered clipped diagonal quadratic features + deterministic RFF12 features."""
    z = phi_l[1:]
    out = list(phi_l)
    inv_s2 = _INV_SQRT2
    qclip = p12.QUAD_CLIP
    for v in z:
        q = (v * v - 1.0) * inv_s2
        out.append(qclip if q > qclip else (-qclip if q < -qclip else q))
    cos = math.cos
    sin = math.sin
    for row in rff_mat:
        dot = sum(map(mul, row, z))
        out.append(cos(dot))
        out.append(sin(dot))
    return out


def _ph_effective_c(c_ucb: float, ph_cusum: float, ph_gated: bool) -> float:
    if c_ucb <= 0.0:
        return 0.0
    if not ph_gated:
        return c_ucb
    if ph_cusum <= p12.PH_TAU_ON:
        return 0.0
    frac = (ph_cusum - p12.PH_TAU_ON) / (p12.PH_TAU_FULL - p12.PH_TAU_ON)
    return c_ucb * (1.0 if frac > 1.0 else frac)


def _ph_update(ell_bar: float, ph_cusum: float, q_arm: float, reward: int, step_count: int) -> tuple[float, float]:
    qa = max(p12.PROB_EPS, min(1.0 - p12.PROB_EPS, q_arm))
    ll_m = binary_event_logloss(qa, reward)
    if ll_m > p12.PH_LOSS_CLIP:
        ll_m = p12.PH_LOSS_CLIP
    if step_count == 0:
        new_bar = ll_m
    else:
        a = p12.PH_EWMA_ALPHA
        new_bar = (1.0 - a) * ell_bar + a * ll_m
    ph = ph_cusum + (ll_m - new_bar - p12.PH_DELTA)
    new_ph = 0.0 if ph < 0.0 else (p12.PH_MAX if ph > p12.PH_MAX else ph)
    return new_bar, new_ph


def _validate_gc_header(blob: bytes, expected_type: int) -> None:
    if not isinstance(blob, (bytes, bytearray)):
        raise ValueError("state blob must be bytes")
    if len(blob) < 4:
        raise ValueError("state blob truncated before header")
    if len(blob) > p12.STATE_CAP_BYTES:
        raise ValueError(f"state blob {len(blob)} B exceeds {p12.STATE_CAP_BYTES} B cap")
    if blob[:2] != p12.STATE_MAGIC:
        raise ValueError(f"bad state magic: {blob[:2]!r}")
    if blob[2] != p12.STATE_VERSION:
        raise ValueError(f"unsupported state version: {blob[2]}")
    if blob[3] != expected_type:
        raise ValueError(f"unexpected model type {blob[3]}, expected {expected_type}")


class BanditEntitySketchPosOnly(BanditEntitySketchEM):
    """Zero-bias Verified-Hit-Only multi-class EntitySketch (M=64 buckets).

    Updates hash-bucket class counts ONLY on verified positive hits (reward == 1, where y_t == arm).
    Eliminates E011's cold-start EM confirmation bias while canceling arm pull-frequency selection bias
    identically via Bayes' rule in the log-lift ratio log(P(k|b,r=1) / P(k|r=1)).
    """

    def __init__(
        self,
        n_classes: int,
        d_raw: int,
        m_buckets: int = p12.ENTITY_BUCKETS,
        gamma: float = p12.ENTITY_GAMMA,
        prior_m: float = p12.ENTITY_PRIOR_M,
    ) -> None:
        super().__init__(n_classes, d_raw, m_buckets=m_buckets, gamma=gamma, prior_m=prior_m, em_weight=0.0)

    def update_bandit(self, keys: list[int], arm: int, reward: int, q_causal: list[float] | None = None) -> None:
        del q_causal
        self._maybe_decay()
        if reward == 1:
            self.base_n += 1.0
            self.base[arm] += 1.0
            for b in keys:
                self.bn[b] += 1.0
                self.bc[b][arm] += 1.0


class NonContextualBanditUCB12:
    """Context-free discounted Beta-Bernoulli UCB lower-bound anchor (`b"GC"` v1)."""

    def __init__(
        self,
        n_classes: int,
        d_raw: int,
        gamma: float = p12.NONCTX_GAMMA,
        c_ucb: float = p12.NONCTX_C_UCB,
    ) -> None:
        if n_classes < 2 or not (0.0 < gamma <= 1.0) or c_ucb < 0.0:
            raise ValueError("invalid NonContextualBanditUCB12 parameters")
        self.c = n_classes
        self.d_raw = d_raw
        self.gamma = gamma
        self.c_ucb = c_ucb
        self._packer = struct.Struct(f"<2sBBBBHII{2 * n_classes}f")
        self.reset()

    def reset(self) -> None:
        self.n = [0.0] * self.c
        self.r = [0.0] * self.c
        self.step_count = 0
        self.last_c_eff = self.c_ucb

    def select_action(self, x: tuple[float, ...]) -> tuple[int, float]:
        del x
        best_a = 0
        best_sc = -1e18
        best_q = 1.0 / self.c
        cu = self.c_ucb
        c = self.c
        for k in range(c):
            nk = self.n[k]
            rk = self.r[k]
            mu = (rk + 1.0) / (nk + c)
            std = math.sqrt(mu * (1.0 - mu) / (nk + 2.0))
            sc = mu + cu * std
            if sc > best_sc:
                best_sc = sc
                best_a = k
                best_q = mu
        return best_a, max(p12.PROB_EPS, min(1.0 - p12.PROB_EPS, best_q))

    def observe_feedback(self, x: tuple[float, ...], arm: int, reward: int) -> None:
        del x
        if not (0 <= arm < self.c):
            raise ValueError(f"invalid arm {arm}")
        if reward not in (0, 1):
            raise ValueError(f"invalid binary reward {reward}")
        g = self.gamma
        for k in range(self.c):
            self.n[k] *= g
            self.r[k] *= g
        self.n[arm] += 1.0
        self.r[arm] += float(reward)
        self.step_count += 1

    def act_and_observe_bandit(self, x: tuple[float, ...], y_true: int) -> tuple[int, int, float]:
        if not (0 <= y_true < self.c):
            raise ValueError(f"invalid class {y_true}")
        arm, q_arm = self.select_action(x)
        rew = 1 if arm == y_true else 0
        self.observe_feedback(x, arm, rew)
        return arm, rew, q_arm

    def state_size_bytes(self) -> int:
        return self._packer.size

    def dump_state(self) -> bytes:
        return self._packer.pack(
            p12.STATE_MAGIC,
            p12.STATE_VERSION,
            TYPE_NONCTX_UCB12,
            0,
            self.c,
            self.d_raw,
            0,
            self.step_count,
            *self.n,
            *self.r,
        )

    def restore_state(self, blob: bytes) -> None:
        _validate_gc_header(blob, TYPE_NONCTX_UCB12)
        if len(blob) != self._packer.size:
            raise ValueError(f"expected {self._packer.size}B, got {len(blob)}B")
        vals = self._packer.unpack(blob)
        flags, c, d_raw, pad, step_count = vals[3], vals[4], vals[5], vals[6], vals[7]
        if flags != 0 or pad != 0 or c != self.c or d_raw != self.d_raw:
            raise ValueError("NonContextualBanditUCB12 header mismatch")
        ns = list(vals[8 : 8 + c])
        rs = list(vals[8 + c : 8 + 2 * c])
        if any((not math.isfinite(v)) or v < 0.0 for v in ns + rs):
            raise ValueError("invalid non-finite/negative counts")
        if any(rv > nv + 1e-4 for rv, nv in zip(rs, ns)):
            raise ValueError("reward count exceeds pull count")
        self.n = ns
        self.r = rs
        self.step_count = step_count


class SingleBanditSoftmaxPH:
    """Single-timescale exact marginal-likelihood Fisher Bandit-Softmax (linear or joint Quad+RFF12+PosOnly)."""

    def __init__(
        self,
        n_classes: int,
        d_raw: int,
        use_nl: bool = False,
        lr: float = 1.0,
        gamma: float = 0.99,
        lam: float = 1.0,
        c_ucb: float = 0.5,
        eps: float = 0.0,
        ph_gated: bool = False,
        eps_seed: int = p12.EPS_GREEDY_SEED,
        n_rff_pairs: int = p12.RFF_NUM_PAIRS,
        rff_scale: float = p12.RFF_SCALE,
        ent_buckets: int = p12.ENTITY_BUCKETS,
    ) -> None:
        if n_classes < 2 or lr <= 0.0 or not (0.0 < gamma <= 1.0) or lam <= 0.0 or c_ucb < 0.0 or not (0.0 <= eps <= 1.0):
            raise ValueError("invalid SingleBanditSoftmaxPH parameters")
        self.c = n_classes
        self.d_raw = d_raw
        self.use_nl = use_nl
        self.lr = lr
        self.gamma = gamma
        self.lam = lam
        self.c_ucb = c_ucb
        self.eps = eps
        self.ph_gated = ph_gated
        self.eps_seed = eps_seed & _MASK64
        self.l2_pull = 1.0 - p12.NEWTON_L2_RATE * (1.0 - gamma)

        self.norm = CausalNormalizer(d_raw)
        self.rff_mat = make_rff_matrix(d_raw, n_rff_pairs, rff_scale) if use_nl else ()
        self.sketch = BanditEntitySketchPosOnly(n_classes, d_raw, ent_buckets) if use_nl else None
        self.dim_f = (1 + 2 * d_raw + 2 * n_rff_pairs) if use_nl else (1 + d_raw)
        self.dim = self.dim_f + (1 if use_nl else 0)

        n_w = n_classes * self.dim
        if use_nl:
            n_sk = ent_buckets * (n_classes + 1)
            self._packer = struct.Struct(f"<2sBBBBBBIIfff{n_classes + 2 * d_raw}f{n_w}h{n_w + n_sk}B")
        else:
            self._packer = struct.Struct(f"<2sBBBBBBIIQff{2 * d_raw}f{n_w}h{n_w}B")
        self.reset()

    def reset(self) -> None:
        self.norm.reset()
        if self.sketch is not None:
            self.sketch.reset()
        self.W = [[0.0] * self.dim for _ in range(self.c)]
        self.H = [[0.0] * self.dim for _ in range(self.c)]
        self.ell_bar = 0.50
        self.ph_cusum = 0.0
        self.step_count = 0
        self.last_c_eff = 0.0

    def _eval(self, x: tuple[float, ...]):
        phi_l = self.norm.features(x)
        if self.use_nl:
            phi = _quad_rff_phi(phi_l, self.rff_mat)
            escores, keys = self.sketch.class_scores_and_keys(x)
        else:
            phi = phi_l
            escores, keys = None, None
        phi_sq = [v * v for v in phi]
        zs, qs, stds = _bsm_eval(self.W, self.H, phi, phi_sq, self.lam, escores)
        if self.eps > 0.0:
            c_eff = 0.0
            u = _splitmix64_u01(self.eps_seed, self.step_count * 2)
            if u < self.eps:
                u2 = _splitmix64_u01(self.eps_seed, self.step_count * 2 + 1)
                arm = min(self.c - 1, int(u2 * self.c))
            else:
                arm = max(range(self.c), key=lambda k: qs[k])
        else:
            c_eff = _ph_effective_c(self.c_ucb, self.ph_cusum, self.ph_gated)
            if c_eff > 0.0:
                arm = max(range(self.c), key=lambda k: zs[k] + c_eff * stds[k])
            else:
                arm = max(range(self.c), key=lambda k: zs[k])
        return arm, qs, phi, phi_sq, escores, keys, c_eff

    def select_action(self, x: tuple[float, ...]) -> tuple[int, float]:
        arm, qs, _, _, _, _, _ = self._eval(x)
        return arm, qs[arm]

    def _apply_update(
        self,
        x: tuple[float, ...],
        arm: int,
        reward: int,
        qs: list[float],
        phi: list[float],
        phi_sq: list[float],
        escores: list[float] | None,
        keys: list[int] | None,
        c_eff: float,
    ) -> None:
        self.last_c_eff = c_eff
        if self.ph_gated:
            self.ell_bar, self.ph_cusum = _ph_update(self.ell_bar, self.ph_cusum, qs[arm], reward, self.step_count)
        _bsm_upd_bandit(
            self.W, self.H, phi, phi_sq, qs, arm, reward,
            self.lr, self.gamma, self.lam, self.l2_pull, escores,
        )
        if self.sketch is not None:
            self.sketch.update_bandit(keys, arm, reward)
        self.norm.update(x)
        self.step_count += 1

    def observe_feedback(self, x: tuple[float, ...], arm: int, reward: int) -> None:
        if not (0 <= arm < self.c):
            raise ValueError(f"invalid arm {arm}")
        if reward not in (0, 1):
            raise ValueError(f"invalid binary reward {reward}")
        _, qs, phi, phi_sq, escores, keys, c_eff = self._eval(x)
        self._apply_update(x, arm, reward, qs, phi, phi_sq, escores, keys, c_eff)

    def act_and_observe_bandit(self, x: tuple[float, ...], y_true: int) -> tuple[int, int, float]:
        if not (0 <= y_true < self.c):
            raise ValueError(f"invalid class {y_true}")
        arm, qs, phi, phi_sq, escores, keys, c_eff = self._eval(x)
        rew = 1 if arm == y_true else 0
        self._apply_update(x, arm, rew, qs, phi, phi_sq, escores, keys, c_eff)
        return arm, rew, qs[arm]

    def state_size_bytes(self) -> int:
        return self._packer.size

    def dump_state(self) -> bytes:
        wq = [_q_i16_w(v) for row in self.W for v in row]
        hq = [_q_log2_u8(v) for row in self.H for v in row]
        flags = 1 if self.ph_gated else 0
        if self.use_nl:
            skq = self.sketch.pack_u8()
            return self._packer.pack(
                p12.STATE_MAGIC,
                p12.STATE_VERSION,
                TYPE_SINGLE_NL_PH,
                flags,
                self.c,
                self.d_raw,
                0,
                self.norm.n_seen,
                self.step_count,
                self.sketch.base_n,
                self.ell_bar,
                self.ph_cusum,
                *self.sketch.base,
                *self.norm.mu,
                *self.norm.var,
                *wq,
                *hq,
                *skq,
            )
        return self._packer.pack(
            p12.STATE_MAGIC,
            p12.STATE_VERSION,
            TYPE_SINGLE_LIN_PH,
            flags,
            self.c,
            self.d_raw,
            0,
            self.norm.n_seen,
            self.step_count,
            self.eps_seed,
            self.ell_bar,
            self.ph_cusum,
            *self.norm.mu,
            *self.norm.var,
            *wq,
            *hq,
        )

    def restore_state(self, blob: bytes) -> None:
        exp_type = TYPE_SINGLE_NL_PH if self.use_nl else TYPE_SINGLE_LIN_PH
        _validate_gc_header(blob, exp_type)
        if len(blob) != self._packer.size:
            raise ValueError(f"expected {self._packer.size}B, got {len(blob)}B")
        vals = self._packer.unpack(blob)
        flags, c, d_raw, pad, n_seen, step_count = vals[3], vals[4], vals[5], vals[6], vals[7], vals[8]
        exp_flags = 1 if self.ph_gated else 0
        if flags != exp_flags or pad != 0 or c != self.c or d_raw != self.d_raw:
            raise ValueError("SingleBanditSoftmaxPH header mismatch")
        inv_w = 1.0 / p12.WEIGHT_QUANT_SCALE
        wc = p12.WEIGHT_CLIP + 1e-3
        n_w = c * self.dim
        if self.use_nl:
            base_n, ell_bar, ph_cusum = float(vals[9]), float(vals[10]), float(vals[11])
            if (not math.isfinite(ell_bar)) or ell_bar < 0.0 or (not math.isfinite(ph_cusum)) or ph_cusum < 0.0:
                raise ValueError("invalid Page-Hinkley state in SingleBanditSoftmaxPH(NL)")
            pos = 12
            base_vec = list(vals[pos : pos + c])
            pos += c
            mu = list(vals[pos : pos + d_raw])
            pos += d_raw
            var = list(vals[pos : pos + d_raw])
            pos += d_raw
            if any((not math.isfinite(v)) for v in mu + var) or any(v < 0.0 for v in var):
                raise ValueError("invalid normalizer state")
            wq = vals[pos : pos + n_w]
            pos += n_w
            hq = vals[pos : pos + n_w]
            pos += n_w
            skq = vals[pos:]
            W, H = [], []
            for k in range(c):
                rw = [q * inv_w for q in wq[k * self.dim : (k + 1) * self.dim]]
                if any(abs(v) > wc for v in rw):
                    raise ValueError("weight out of bounds")
                W.append(rw)
                H.append([_U8_LOG2_LUT[q] for q in hq[k * self.dim : (k + 1) * self.dim]])
            tmp_sk = BanditEntitySketchPosOnly(c, d_raw, self.sketch.m, self.sketch.gamma, self.sketch.prior_m)
            tmp_sk.restore_u8(skq, base_n, base_vec, step_count)
            self.norm.n_seen = n_seen
            self.norm.mu = mu
            self.norm.var = var
            self.W = W
            self.H = H
            self.sketch = tmp_sk
            self.ell_bar = ell_bar
            self.ph_cusum = ph_cusum
            self.step_count = step_count
        else:
            eps_seed, ell_bar, ph_cusum = int(vals[9]) & _MASK64, float(vals[10]), float(vals[11])
            if (not math.isfinite(ell_bar)) or ell_bar < 0.0 or (not math.isfinite(ph_cusum)) or ph_cusum < 0.0:
                raise ValueError("invalid Page-Hinkley state in SingleBanditSoftmaxPH(Lin)")
            pos = 12
            mu = list(vals[pos : pos + d_raw])
            pos += d_raw
            var = list(vals[pos : pos + d_raw])
            pos += d_raw
            if any((not math.isfinite(v)) for v in mu + var) or any(v < 0.0 for v in var):
                raise ValueError("invalid normalizer state")
            wq = vals[pos : pos + n_w]
            pos += n_w
            hq = vals[pos : pos + n_w]
            W, H = [], []
            for k in range(c):
                rw = [q * inv_w for q in wq[k * self.dim : (k + 1) * self.dim]]
                if any(abs(v) > wc for v in rw):
                    raise ValueError("weight out of bounds")
                W.append(rw)
                H.append([_U8_LOG2_LUT[q] for q in hq[k * self.dim : (k + 1) * self.dim]])
            self.norm.n_seen = n_seen
            self.norm.mu = mu
            self.norm.var = var
            self.W = W
            self.H = H
            self.eps_seed = eps_seed
            self.ell_bar = ell_bar
            self.ph_cusum = ph_cusum
            self.step_count = step_count


class GatedModRepBanditPH:
    """8 KB 5-Expert Fixed-Share Modular Multi-Representation Bandit with Page-Hinkley Adaptive UCB.

    Upgrades over E011:
      1. Zero-Bias Verified-Hit-Only EntitySketch (BanditEntitySketchPosOnly, zero r=0 EM pseudo-counts)
      2. Centered Diagonal Quadratic + RFF12 continuous representation (Quad+RFF12)
      3. Self-Centering Page-Hinkley drift-gated UCB (silent during calm regimes, full UCB during drift)
    When `gate_enabled=False`, collapses BIT-FOR-BIT to
    `SingleBanditSoftmaxPH(c, d_raw, use_nl=False, lr=lr_lin, gamma=gamma_lf, lam=1.0, c_ucb=c_ucb, ph_gated=ph_gated)`.
    Worst-case peak binary state (rialto C=10, d=27): exact 7,578 B <= 8,192 B (8 KB).
    """

    def __init__(
        self,
        n_classes: int,
        d_raw: int,
        lr_nl: float = 1.4,
        lam_nl: float = 4.0,
        c_ucb: float = 0.8,
        use_cont: bool = True,
        use_ent: bool = True,
        ph_gated: bool = True,
        gate_enabled: bool = True,
        lr_lin: float = p12.MB_LR_LIN_FAST,
        gamma_lf: float = p12.MB_GAMMA_LIN_FAST,
        lr_lin_slow: float = p12.MB_LR_LIN_SLOW,
        gamma_ls: float = p12.MB_GAMMA_LIN_SLOW,
        gamma_cf: float = p12.MB_GAMMA_CF,
        gamma_cs: float = p12.MB_GAMMA_CS,
        alpha_share: float = p12.MB_ALPHA_SHARE,
        n_rff_pairs: int = p12.RFF_NUM_PAIRS,
        rff_scale: float = p12.RFF_SCALE,
        ent_buckets: int = p12.ENTITY_BUCKETS,
        full_feedback: bool = False,
    ) -> None:
        if n_classes < 2 or lr_nl <= 0.0 or lam_nl <= 0.0 or c_ucb < 0.0:
            raise ValueError("invalid GatedModRepBanditPH hyperparameters")
        if not (0.0 < gamma_lf <= 1.0 and 0.0 < gamma_ls <= 1.0 and 0.0 < gamma_cf <= 1.0 and 0.0 < gamma_cs <= 1.0):
            raise ValueError("invalid discount factors")

        self.c = n_classes
        self.d_raw = d_raw
        self.gate_enabled = gate_enabled
        self.use_cont = use_cont and gate_enabled
        self.use_ent = use_ent and gate_enabled
        self.ph_gated = ph_gated
        self.full_feedback = full_feedback

        self.lr_lin = lr_lin
        self.gamma_lf = gamma_lf
        self.lr_lin_slow = lr_lin_slow
        self.gamma_ls = gamma_ls
        self.lr_nl = lr_nl
        self.gamma_cf = gamma_cf
        self.gamma_cs = gamma_cs
        self.lam_lin = p12.NEWTON_LAM_LIN
        self.lam_nl = lam_nl
        self.lam_ent = p12.NEWTON_LAM_ENT
        self.c_ucb = c_ucb
        self.alpha_share = alpha_share

        self._l2_lf = 1.0 - p12.NEWTON_L2_RATE * (1.0 - gamma_lf)
        self._l2_ls = 1.0 - p12.NEWTON_L2_RATE * (1.0 - gamma_ls)
        self._l2_cf = 1.0 - p12.NEWTON_L2_RATE * (1.0 - gamma_cf)
        self._l2_cs = 1.0 - p12.NEWTON_L2_RATE * (1.0 - gamma_cs)

        self.norm = CausalNormalizer(d_raw)
        self.dim_l = 1 + d_raw
        self.rff_mat = make_rff_matrix(d_raw, n_rff_pairs, rff_scale) if self.use_cont else ()
        self.dim_c = (1 + 2 * d_raw + 2 * n_rff_pairs) if self.use_cont else 0
        self.sketch = BanditEntitySketchPosOnly(n_classes, d_raw, ent_buckets) if self.use_ent else None
        self.dim_e = (1 + d_raw + 1) if self.use_ent else 0
        self.n_exp = (2 + (2 if self.use_cont else 0) + (1 if self.use_ent else 0)) if gate_enabled else 1

        # Precompile struct packer (28 B header: <2sBBBBBBIIfff)
        n_wl = n_classes * self.dim_l
        if not gate_enabled:
            self._packer = struct.Struct(f"<2sBBBBBBIIfff{2 * d_raw}f{n_wl}h{n_wl}B")
        else:
            parts = ["<2sBBBBBBIIfff"]
            n_floats = 2 * d_raw + (n_classes if self.use_ent else 0)
            parts.append(f"{n_floats}f")
            parts.append(f"{2 * n_wl}h{2 * n_wl}B")
            if self.use_cont:
                n_wc = n_classes * self.dim_c
                parts.append(f"{2 * n_wc}h{2 * n_wc}B")
            if self.use_ent:
                n_we = n_classes * self.dim_e
                n_sk_u8 = ent_buckets * (n_classes + 1)
                parts.append(f"{n_we}h{n_we + n_sk_u8}B")
            parts.append(f"{self.n_exp}f")
            self._packer = struct.Struct("".join(parts))

        self.reset()

    def reset(self) -> None:
        self.norm.reset()
        if self.sketch is not None:
            self.sketch.reset()
        c = self.c
        self.W_lf = [[0.0] * self.dim_l for _ in range(c)]
        self.H_lf = [[0.0] * self.dim_l for _ in range(c)]
        self.W_ls = [[0.0] * self.dim_l for _ in range(c)]
        self.H_ls = [[0.0] * self.dim_l for _ in range(c)]
        self.W_cf = [[0.0] * self.dim_c for _ in range(c)]
        self.H_cf = [[0.0] * self.dim_c for _ in range(c)]
        self.W_cs = [[0.0] * self.dim_c for _ in range(c)]
        self.H_cs = [[0.0] * self.dim_c for _ in range(c)]
        self.W_es = [[0.0] * self.dim_e for _ in range(c)]
        self.H_es = [[0.0] * self.dim_e for _ in range(c)]
        self.weights = [1.0 / self.n_exp] * self.n_exp
        self.ell_bar = 0.50
        self.ph_cusum = 0.0
        self.step_count = 0
        self.last_w_lin = 1.0
        self.last_w_cont = 0.0
        self.last_w_ent = 0.0
        self.last_c_eff = 0.0

    def _eval_all(self, x: tuple[float, ...]):
        phi_l = self.norm.features(x)
        phi_lsq = [v * v for v in phi_l]
        z_lf, q_lf, s_lf = _bsm_eval(self.W_lf, self.H_lf, phi_l, phi_lsq, self.lam_lin)
        c_eff = 0.0 if self.full_feedback else _ph_effective_c(self.c_ucb, self.ph_cusum, self.ph_gated)
        if not self.gate_enabled:
            if c_eff > 0.0:
                arm = max(range(self.c), key=lambda k: z_lf[k] + c_eff * s_lf[k])
            else:
                arm = max(range(self.c), key=lambda k: z_lf[k])
            return arm, q_lf, [q_lf], phi_l, phi_lsq, None, None, None, None, c_eff

        _, q_ls, s_ls = _bsm_eval(self.W_ls, self.H_ls, phi_l, phi_lsq, self.lam_lin)
        qlist = [q_lf, q_ls]
        slist = [s_lf, s_ls]
        phi_c = phi_csq = None
        if self.use_cont:
            phi_c = _quad_rff_phi(phi_l, self.rff_mat)
            phi_csq = [v * v for v in phi_c]
            _, q_cf, s_cf = _bsm_eval(self.W_cf, self.H_cf, phi_c, phi_csq, self.lam_nl)
            _, q_cs, s_cs = _bsm_eval(self.W_cs, self.H_cs, phi_c, phi_csq, self.lam_nl)
            qlist.extend([q_cf, q_cs])
            slist.extend([s_cf, s_cs])
        escores = keys = None
        if self.use_ent:
            escores, keys = self.sketch.class_scores_and_keys(x)
            _, q_es, s_es = _bsm_eval(self.W_es, self.H_es, phi_l, phi_lsq, self.lam_ent, escores)
            qlist.append(q_es)
            slist.append(s_es)

        ws = self.weights
        qmix = [sum(w * qv[k] for w, qv in zip(ws, qlist)) for k in range(self.c)]
        best_a = 0
        best_sc = -1e18
        for k in range(self.c):
            qk = max(p12.PROB_EPS, min(1.0 - p12.PROB_EPS, qmix[k]))
            if c_eff > 0.0:
                sk = sum(w * sv[k] for w, sv in zip(ws, slist))
                sc = math.log(qk) + c_eff * sk
            else:
                sc = math.log(qk)
            if sc > best_sc:
                best_sc = sc
                best_a = k
        return best_a, qmix, qlist, phi_l, phi_lsq, phi_c, phi_csq, escores, keys, c_eff

    def select_action(self, x: tuple[float, ...]) -> tuple[int, float]:
        arm, qmix, _, _, _, _, _, _, _, _ = self._eval_all(x)
        return arm, max(p12.PROB_EPS, min(1.0 - p12.PROB_EPS, qmix[arm]))

    def _update_gate_weights(self, lls: list[float]) -> None:
        ws = self.weights
        m = len(lls)
        mll = min(lls)
        un = [ws[i] * math.exp(-(lls[i] - mll)) for i in range(m)]
        tot = sum(un)
        inv = 1.0 / tot if tot > 0.0 else (1.0 / m)
        a_sw = self.alpha_share
        one_m_a = 1.0 - a_sw
        sh_add = a_sw / m
        new_w = [one_m_a * (u * inv) + sh_add for u in un]
        self.weights = new_w
        self.last_w_lin = new_w[0] + new_w[1]
        pos = 2
        if self.use_cont:
            self.last_w_cont = new_w[pos] + new_w[pos + 1]
            pos += 2
        else:
            self.last_w_cont = 0.0
        self.last_w_ent = new_w[pos] if self.use_ent else 0.0

    def _apply_bandit_update(
        self,
        x: tuple[float, ...],
        arm: int,
        reward: int,
        qmix: list[float],
        qlist: list[list[float]],
        phi_l: list[float],
        phi_lsq: list[float],
        phi_c: list[float] | None,
        phi_csq: list[float] | None,
        escores: list[float] | None,
        keys: list[int] | None,
        c_eff: float,
    ) -> None:
        self.last_c_eff = c_eff
        if self.ph_gated:
            self.ell_bar, self.ph_cusum = _ph_update(self.ell_bar, self.ph_cusum, qmix[arm], reward, self.step_count)
        if not self.gate_enabled:
            _bsm_upd_bandit(
                self.W_lf, self.H_lf, phi_l, phi_lsq, qlist[0], arm, reward,
                self.lr_lin, self.gamma_lf, self.lam_lin, self._l2_lf,
            )
            self.norm.update(x)
            self.step_count += 1
            self.last_w_lin = 1.0
            self.last_w_cont = 0.0
            self.last_w_ent = 0.0
            return

        lls = [binary_event_logloss(qv[arm], reward) for qv in qlist]
        self._update_gate_weights(lls)

        _bsm_upd_bandit(
            self.W_lf, self.H_lf, phi_l, phi_lsq, qlist[0], arm, reward,
            self.lr_lin, self.gamma_lf, self.lam_lin, self._l2_lf,
        )
        _bsm_upd_bandit(
            self.W_ls, self.H_ls, phi_l, phi_lsq, qlist[1], arm, reward,
            self.lr_lin_slow, self.gamma_ls, self.lam_lin, self._l2_ls,
        )
        idx = 2
        if self.use_cont:
            _bsm_upd_bandit(
                self.W_cf, self.H_cf, phi_c, phi_csq, qlist[idx], arm, reward,
                self.lr_nl * 1.1, self.gamma_cf, self.lam_nl, self._l2_cf,
            )
            _bsm_upd_bandit(
                self.W_cs, self.H_cs, phi_c, phi_csq, qlist[idx + 1], arm, reward,
                self.lr_nl * 0.85, self.gamma_cs, self.lam_nl, self._l2_cs,
            )
            idx += 2
        if self.use_ent:
            _bsm_upd_bandit(
                self.W_es, self.H_es, phi_l, phi_lsq, qlist[idx], arm, reward,
                self.lr_nl * 0.9, self.gamma_cs, self.lam_ent, self._l2_cs, escores,
            )
            self.sketch.update_bandit(keys, arm, reward)
        self.norm.update(x)
        self.step_count += 1

    def observe_feedback(self, x: tuple[float, ...], arm: int, reward: int) -> None:
        if not (0 <= arm < self.c):
            raise ValueError(f"invalid arm {arm}")
        if reward not in (0, 1):
            raise ValueError(f"invalid binary reward {reward}")
        _, qmix, qlist, phi_l, phi_lsq, phi_c, phi_csq, escores, keys, c_eff = self._eval_all(x)
        self._apply_bandit_update(x, arm, reward, qmix, qlist, phi_l, phi_lsq, phi_c, phi_csq, escores, keys, c_eff)

    def act_and_observe_bandit(self, x: tuple[float, ...], y_true: int) -> tuple[int, int, float]:
        if not (0 <= y_true < self.c):
            raise ValueError(f"invalid class {y_true}")
        arm, qmix, qlist, phi_l, phi_lsq, phi_c, phi_csq, escores, keys, c_eff = self._eval_all(x)
        rew = 1 if arm == y_true else 0
        if self.full_feedback:
            self.last_c_eff = 0.0
            lls = [-math.log(max(p12.PROB_EPS, qv[y_true])) for qv in qlist]
            self._update_gate_weights(lls)
            _bsm_upd_full_feedback(
                self.W_lf, self.H_lf, phi_l, phi_lsq, qlist[0], y_true,
                self.lr_lin, self.gamma_lf, self.lam_lin, self._l2_lf,
            )
            _bsm_upd_full_feedback(
                self.W_ls, self.H_ls, phi_l, phi_lsq, qlist[1], y_true,
                self.lr_lin_slow, self.gamma_ls, self.lam_lin, self._l2_ls,
            )
            idx = 2
            if self.use_cont:
                _bsm_upd_full_feedback(
                    self.W_cf, self.H_cf, phi_c, phi_csq, qlist[idx], y_true,
                    self.lr_nl * 1.1, self.gamma_cf, self.lam_nl, self._l2_cf,
                )
                _bsm_upd_full_feedback(
                    self.W_cs, self.H_cs, phi_c, phi_csq, qlist[idx + 1], y_true,
                    self.lr_nl * 0.85, self.gamma_cs, self.lam_nl, self._l2_cs,
                )
                idx += 2
            if self.use_ent:
                _bsm_upd_full_feedback(
                    self.W_es, self.H_es, phi_l, phi_lsq, qlist[idx], y_true,
                    self.lr_nl * 0.9, self.gamma_cs, self.lam_ent, self._l2_cs, escores,
                )
                self.sketch.update_full_feedback(keys, y_true)
            self.norm.update(x)
            self.step_count += 1
            return arm, rew, max(p12.PROB_EPS, min(1.0 - p12.PROB_EPS, qmix[arm]))

        self._apply_bandit_update(x, arm, rew, qmix, qlist, phi_l, phi_lsq, phi_c, phi_csq, escores, keys, c_eff)
        return arm, rew, max(p12.PROB_EPS, min(1.0 - p12.PROB_EPS, qmix[arm]))

    def state_size_bytes(self) -> int:
        return self._packer.size

    def dump_state(self) -> bytes:
        flags = (
            (1 if self.gate_enabled else 0)
            | (2 if self.use_cont else 0)
            | (4 if self.use_ent else 0)
            | (8 if self.ph_gated else 0)
        )
        base_n = self.sketch.base_n if self.sketch is not None else 0.0
        if not self.gate_enabled:
            wq = [_q_i16_w(v) for row in self.W_lf for v in row]
            hq = [_q_log2_u8(v) for row in self.H_lf for v in row]
            return self._packer.pack(
                p12.STATE_MAGIC,
                p12.STATE_VERSION,
                TYPE_GATED_MODREP_PH,
                flags,
                self.c,
                self.d_raw,
                0,
                self.norm.n_seen,
                self.step_count,
                0.0,
                self.ell_bar,
                self.ph_cusum,
                *self.norm.mu,
                *self.norm.var,
                *wq,
                *hq,
            )

        args: list[Any] = [
            p12.STATE_MAGIC,
            p12.STATE_VERSION,
            TYPE_GATED_MODREP_PH,
            flags,
            self.c,
            self.d_raw,
            0,
            self.norm.n_seen,
            self.step_count,
            base_n,
            self.ell_bar,
            self.ph_cusum,
        ]
        args.extend(self.norm.mu)
        args.extend(self.norm.var)
        if self.use_ent:
            args.extend(self.sketch.base)
        for mat in (self.W_lf, self.W_ls):
            for row in mat:
                for v in row:
                    args.append(_q_i16_w(v))
        for mat in (self.H_lf, self.H_ls):
            for row in mat:
                for v in row:
                    args.append(_q_log2_u8(v))
        if self.use_cont:
            for mat in (self.W_cf, self.W_cs):
                for row in mat:
                    for v in row:
                        args.append(_q_i16_w(v))
            for mat in (self.H_cf, self.H_cs):
                for row in mat:
                    for v in row:
                        args.append(_q_log2_u8(v))
        if self.use_ent:
            for row in self.W_es:
                for v in row:
                    args.append(_q_i16_w(v))
            for row in self.H_es:
                for v in row:
                    args.append(_q_log2_u8(v))
            args.extend(self.sketch.pack_u8())
        args.extend(self.weights)
        return self._packer.pack(*args)

    def restore_state(self, blob: bytes) -> None:
        _validate_gc_header(blob, TYPE_GATED_MODREP_PH)
        if len(blob) != self._packer.size:
            raise ValueError(f"expected {self._packer.size}B, got {len(blob)}B")
        vals = self._packer.unpack(blob)
        flags, c, d_raw, pad, n_seen, step_count = vals[3], vals[4], vals[5], vals[6], vals[7], vals[8]
        base_n, ell_bar, ph_cusum = float(vals[9]), float(vals[10]), float(vals[11])
        if pad != 0 or (flags & ~0x0F) != 0:
            raise ValueError(f"invalid GatedModRepBanditPH flags={flags} pad={pad}")
        exp_flags = (
            (1 if self.gate_enabled else 0)
            | (2 if self.use_cont else 0)
            | (4 if self.use_ent else 0)
            | (8 if self.ph_gated else 0)
        )
        if flags != exp_flags or c != self.c or d_raw != self.d_raw:
            raise ValueError("GatedModRepBanditPH config/header mismatch")
        if (not math.isfinite(ell_bar)) or ell_bar < 0.0 or (not math.isfinite(ph_cusum)) or ph_cusum < 0.0:
            raise ValueError(f"invalid Page-Hinkley state ell_bar={ell_bar} ph_cusum={ph_cusum}")

        pos = 12
        mu = list(vals[pos : pos + d_raw])
        pos += d_raw
        var = list(vals[pos : pos + d_raw])
        pos += d_raw
        if any((not math.isfinite(v)) for v in mu + var) or any(v < 0.0 for v in var):
            raise ValueError("invalid normalizer state")

        inv_w = 1.0 / p12.WEIGHT_QUANT_SCALE
        wc = p12.WEIGHT_CLIP + 1e-3

        def unpack_mat_w(dim: int) -> list[list[float]]:
            nonlocal pos
            mat = []
            for _ in range(c):
                row = [q * inv_w for q in vals[pos : pos + dim]]
                pos += dim
                if any(abs(v) > wc for v in row):
                    raise ValueError("weight out of bounds")
                mat.append(row)
            return mat

        def unpack_mat_h(dim: int) -> list[list[float]]:
            nonlocal pos
            mat = []
            for _ in range(c):
                row = [_U8_LOG2_LUT[q] for q in vals[pos : pos + dim]]
                pos += dim
                mat.append(row)
            return mat

        if not self.gate_enabled:
            W_lf = unpack_mat_w(self.dim_l)
            H_lf = unpack_mat_h(self.dim_l)
            self.reset()
            self.norm.n_seen = n_seen
            self.norm.mu = mu
            self.norm.var = var
            self.W_lf = W_lf
            self.H_lf = H_lf
            self.ell_bar = ell_bar
            self.ph_cusum = ph_cusum
            self.step_count = step_count
            return

        base_vec: list[float] = []
        if self.use_ent:
            base_vec = list(vals[pos : pos + c])
            pos += c

        W_lf = unpack_mat_w(self.dim_l)
        W_ls = unpack_mat_w(self.dim_l)
        H_lf = unpack_mat_h(self.dim_l)
        H_ls = unpack_mat_h(self.dim_l)

        W_cf = W_cs = H_cf = H_cs = []
        if self.use_cont:
            W_cf = unpack_mat_w(self.dim_c)
            W_cs = unpack_mat_w(self.dim_c)
            H_cf = unpack_mat_h(self.dim_c)
            H_cs = unpack_mat_h(self.dim_c)

        W_es = H_es = []
        tmp_sk = None
        if self.use_ent:
            W_es = unpack_mat_w(self.dim_e)
            H_es = unpack_mat_h(self.dim_e)
            n_sk_u8 = self.sketch.m * (c + 1)
            sk_u8 = vals[pos : pos + n_sk_u8]
            pos += n_sk_u8
            tmp_sk = BanditEntitySketchPosOnly(c, d_raw, self.sketch.m, self.sketch.gamma, self.sketch.prior_m)
            tmp_sk.restore_u8(sk_u8, base_n, base_vec, step_count)

        weights = list(vals[pos : pos + self.n_exp])
        if any((not math.isfinite(w)) or w < 0.0 for w in weights) or abs(sum(weights) - 1.0) > 1e-4:
            raise ValueError(f"invalid Fixed-Share simplex weights: {weights}")

        self.reset()
        self.norm.n_seen = n_seen
        self.norm.mu = mu
        self.norm.var = var
        self.W_lf = W_lf
        self.H_lf = H_lf
        self.W_ls = W_ls
        self.H_ls = H_ls
        if self.use_cont:
            self.W_cf = W_cf
            self.W_cs = W_cs
            self.H_cf = H_cf
            self.H_cs = H_cs
        if self.use_ent:
            self.W_es = W_es
            self.H_es = H_es
            self.sketch = tmp_sk
        self.weights = weights
        self.ell_bar = ell_bar
        self.ph_cusum = ph_cusum
        self.step_count = step_count


def estimate_e012_ops(model_name: str, n_classes: int, d_raw: int) -> int:
    dim_l = d_raw + 1
    dim_c = 1 + 2 * d_raw + 2 * p12.RFF_NUM_PAIRS
    dim_e = d_raw + 2
    dim_j = dim_c + 1
    norm_ops = 8 * d_raw
    quad_rff_ops = 3 * d_raw + 2 * p12.RFF_NUM_PAIRS * (d_raw + 4)
    sk_ops = 8 * d_raw * n_classes
    if model_name == "noncontextual_ucb":
        return 6 * n_classes
    if model_name in ("lin_eps_shared", "lin_ucb_shared", "gated_off"):
        return norm_ops + 15 * n_classes * dim_l
    if model_name == "gated_lin_bandit":
        return norm_ops + 30 * n_classes * dim_l + 6 * n_classes
    if model_name in ("nl_ucb_shared", "nl_ucb_per_stream"):
        return norm_ops + quad_rff_ops + sk_ops + 15 * n_classes * dim_j
    if model_name == "gated_nocont":
        return norm_ops + sk_ops + 30 * n_classes * dim_l + 15 * n_classes * dim_e + 8 * n_classes
    if model_name == "gated_noent":
        return norm_ops + quad_rff_ops + 30 * n_classes * dim_l + 30 * n_classes * dim_c + 8 * n_classes
    if model_name in ("gated_greedy", "gated_const_ucb", "gated_modrep_ph", "full_feedback_modrep"):
        return (
            norm_ops
            + quad_rff_ops
            + sk_ops
            + 30 * n_classes * dim_l
            + 30 * n_classes * dim_c
            + 15 * n_classes * dim_e
            + 12 * n_classes
        )
    return 0


def run_e012_blocks(
    model: Any,
    model_name: str,
    dataset_name: str,
    rows: tuple[tuple[tuple[float, ...], int], ...],
    start_row_offset: int,
    block_size: int,
    check_state_every_step: bool = True,
) -> list[dict[str, object]]:
    spec = p12.DATASET_MAP[dataset_name]
    c = spec.n_classes
    d_raw = spec.d_raw
    n_blks = len(rows) // block_size
    out: list[dict[str, object]] = []
    is_modrep = isinstance(model, GatedModRepBanditPH)
    step_ops = estimate_e012_ops(model_name, c, d_raw)

    for bi in range(n_blks):
        b_start = bi * block_size
        b_end = b_start + block_size
        tot_rew = 0
        tot_mll = 0.0
        tot_brier = 0.0
        peak_b = 0
        sum_w_lin = sum_w_cont = sum_w_ent = 0.0
        sum_ceff = 0.0
        ph_act = 0

        for t in range(b_start, b_end):
            x, y = rows[t]
            _arm, rew, q_arm = model.act_and_observe_bandit(x, y)
            tot_rew += rew
            tot_mll += binary_event_logloss(q_arm, rew)
            tot_brier += binary_event_brier(q_arm, rew)
            ce = float(getattr(model, "last_c_eff", 0.0))
            sum_ceff += ce
            if ce > 0.0:
                ph_act += 1

            if is_modrep:
                sum_w_lin += model.last_w_lin
                sum_w_cont += model.last_w_cont
                sum_w_ent += model.last_w_ent
            else:
                sum_w_lin += 1.0

            if check_state_every_step:
                sz = model.state_size_bytes()
                if sz > p12.STATE_CAP_BYTES:
                    raise RuntimeError(f"{model_name} on {dataset_name} exceeded {p12.STATE_CAP_BYTES}B: {sz}B")
                if sz > peak_b:
                    peak_b = sz

        actual_b = len(model.dump_state())
        if actual_b != model.state_size_bytes():
            raise RuntimeError(
                f"{model_name} on {dataset_name} state_size_bytes()={model.state_size_bytes()} != dump_state()={actual_b}"
            )
        if actual_b > p12.STATE_CAP_BYTES:
            raise RuntimeError(f"{model_name} on {dataset_name} exceeded {p12.STATE_CAP_BYTES}B: {actual_b}B")
        if actual_b > peak_b:
            peak_b = actual_b

        reward_rate = tot_rew / block_size
        out.append(
            {
                "dataset": dataset_name,
                "block_id": bi,
                "start_row": start_row_offset + b_start,
                "end_row": start_row_offset + b_end,
                "model": model_name,
                "reward": reward_rate,
                "regret": 1.0 - reward_rate,
                "mll": tot_mll / block_size,
                "brier": tot_brier / block_size,
                "peak_B": peak_b,
                "w_lin": sum_w_lin / block_size,
                "w_cont": sum_w_cont / block_size,
                "w_ent": sum_w_ent / block_size,
                "c_eff": sum_ceff / block_size,
                "ph_act": ph_act / block_size,
                "ops_total": step_ops * block_size,
            }
        )
    return out
