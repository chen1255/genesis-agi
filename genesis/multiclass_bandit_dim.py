"""E013 8 KB 4-Domain Real-World Multi-Class Contextual Bandit models.

Python 3.12 standard library ONLY (zero third-party dependencies).
Implements strictly causal 1-bit partial-feedback contextual bandit learners under a hard 8,192 B
recoverable binary state cap (`b"GD"` v1) across 4 real physical domains:
  covtype (C=7, d=12), rialto (C=10, d=27), insects (C=6, d=33), and unseen gasdrift (C=6, d=32).

Key first-principles mechanisms:
  1. Dimension-Aware Symmetric Fast/Slow Ridge Precision:
       - Fast pair (LinFast, ContFast): sqrt(dim / 16) ridge precision for agile drift response
       - Conservative Slow pair (LinSlow, ContSlow): full (dim / 16) ridge precision + gentle lr
         for O(1) initial logit step & low variance on high-d noisy plateaus
  2. UniversalPosOnlySketch (M=64 buckets, r_t == 1 verified hits ONLY):
       - Exact dual-hash integer keys when discrete features exist (covtype, rialto)
       - Automatic causal 9-bin z-score density-ratio fallback on purely continuous sensors (insects, gasdrift)
  3. Constant Self-Annealing Hessian UCB + Page-Hinkley Drift-Triggered eps-Pulse:
       - Continuously keeps diagonal Fisher UCB active (never starving steady-state discovery)
       - Adds a small uniform probe eps_t ONLY during Page-Hinkley loss surges (0% when calm)
         to break post-drift dead-arm lock-out.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import math
import struct
from pathlib import Path
from typing import Any

from genesis import protocol13 as p13
from genesis.multiclass_bandit import (
    _bsm_eval,
    _bsm_upd_bandit,
    _bsm_upd_full_feedback,
    _splitmix64_u01,
    binary_event_brier,
    binary_event_logloss,
)
from genesis.multiclass_bandit_ph import (
    BanditEntitySketchPosOnly,
    _ph_update,
    _quad_rff_phi,
)
from genesis.multiclass_stream import (
    CausalNormalizer,
    _U8_LOG2_LUT,
    _q_i16_w,
    _q_log2_u8,
    make_rff_matrix,
)

TYPE_NONCTX_UCB13 = 1
TYPE_SINGLE_LIN_DIM = 2
TYPE_SINGLE_NL_DIM = 3
TYPE_GATED_MODREP_DIM = 4

_MASK64 = (1 << 64) - 1


def load_e013_dataset(
    name: str,
    root: Path | None = None,
) -> tuple[tuple[tuple[float, ...], int], ...]:
    """Load and dual-SHA-256 verify any pinned E013 dataset (covtype, rialto, insects, or gasdrift)."""
    if name not in p13.DATASET_MAP:
        raise ValueError(f"unknown E013 dataset: {name!r}")
    spec = p13.DATASET_MAP[name]
    base = Path(__file__).resolve().parent.parent if root is None else Path(root)
    path = base / spec.rel_path
    if not path.exists():
        raise FileNotFoundError(f"missing pinned E013 dataset: {path}")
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


def get_e013_split(
    rows: tuple[tuple[tuple[float, ...], int], ...],
    name: str,
    split: str,
) -> tuple[tuple[tuple[float, ...], int], ...]:
    spec = p13.DATASET_MAP[name]
    if split == "sandbox":
        return rows[spec.sandbox_start : spec.sandbox_end]
    if split == "dev":
        return rows[spec.dev_start : spec.dev_end]
    if split == "test":
        return rows[spec.test_start : spec.test_end]
    raise ValueError(f"unknown split: {split!r}")


def _ph_drift_eps(eps_drift: float, ph_cusum: float) -> float:
    if eps_drift <= 0.0 or ph_cusum <= p13.PH_TAU_ON:
        return 0.0
    frac = (ph_cusum - p13.PH_TAU_ON) / (p13.PH_TAU_FULL - p13.PH_TAU_ON)
    return eps_drift * (1.0 if frac > 1.0 else frac)


def _validate_gd_header(blob: bytes, expected_type: int) -> None:
    if not isinstance(blob, (bytes, bytearray)):
        raise ValueError("state blob must be bytes")
    if len(blob) < 4:
        raise ValueError("state blob truncated before header")
    if len(blob) > p13.STATE_CAP_BYTES:
        raise ValueError(f"state blob {len(blob)} B exceeds {p13.STATE_CAP_BYTES} B cap")
    if blob[:2] != p13.STATE_MAGIC:
        raise ValueError(f"bad state magic: {blob[:2]!r}")
    if blob[2] != p13.STATE_VERSION:
        raise ValueError(f"unsupported state version: {blob[2]}")
    if blob[3] != expected_type:
        raise ValueError(f"unexpected model type {blob[3]}, expected {expected_type}")


class UniversalPosOnlySketch(BanditEntitySketchPosOnly):
    """Zero-bias Verified-Hit-Only Universal Nonparametric Sketch (M=64 buckets, r_t == 1 ONLY).

    - When raw input `x` contains integer features (covtype, rialto): uses exact dual-hash integer keys.
    - When raw input `x` is purely continuous (insects, gasdrift) and `use_zbin_fallback=True`:
      automatically hashes causal 9-bin standardized coordinates round(1.5 * z_j) in [-4, 4]
      to compute a zero-extra-byte Naive-Bayes log-lift density ratio.
    """

    def __init__(
        self,
        n_classes: int,
        d_raw: int,
        m_buckets: int = p13.ENTITY_BUCKETS,
        gamma: float = p13.ENTITY_GAMMA,
        prior_m: float = p13.ENTITY_PRIOR_M,
        use_zbin_fallback: bool = True,
    ) -> None:
        super().__init__(n_classes, d_raw, m_buckets=m_buckets, gamma=gamma, prior_m=prior_m)
        self.use_zbin_fallback = use_zbin_fallback

    def class_scores_and_keys_z(
        self,
        x: tuple[float, ...],
        z_norm: list[float],
    ) -> tuple[list[float], list[int]]:
        keys = self._keys(x)
        if (not keys) and self.use_zbin_fallback:
            mask = self.mask
            scale = p13.CONT_ZBIN_SCALE
            clip_b = p13.CONT_ZBIN_CLIP
            for j, zv in enumerate(z_norm):
                b = int(round(zv * scale))
                if b > clip_b:
                    b = clip_b
                elif b < -clip_b:
                    b = -clip_b
                h1 = ((j + 1) * 2654435761 ^ ((b + 104729) * 2246822519)) & 0xFFFFFFFF
                keys.append(h1 & mask)
        if not keys:
            return [0.0] * self.c, keys
        c = self.c
        pm = self.prior_m
        denom0 = self.base_n + c
        p0s = [(self.base[k] + 1.0) / denom0 for k in range(c)]
        log_p0s = [math.log(p) for p in p0s]
        inv_k = 1.0 / len(keys)
        scores = [0.0] * c
        for b in keys:
            den = self.bn[b] + pm
            row = self.bc[b]
            for k in range(c):
                pk = (row[k] + pm * p0s[k]) / den
                scores[k] += math.log(pk) - log_p0s[k]
        clip = p13.ENTITY_SCORE_CLIP
        for k in range(c):
            sc = scores[k] * inv_k
            scores[k] = clip if sc > clip else (-clip if sc < -clip else sc)
        return scores, keys


class NonContextualBanditUCB13:
    """Context-free discounted Beta-Bernoulli UCB lower-bound anchor (`b"GD"` v1)."""

    def __init__(
        self,
        n_classes: int,
        d_raw: int,
        gamma: float = p13.NONCTX_GAMMA,
        c_ucb: float = p13.NONCTX_C_UCB,
    ) -> None:
        if n_classes < 2 or not (0.0 < gamma <= 1.0) or c_ucb < 0.0:
            raise ValueError("invalid NonContextualBanditUCB13 parameters")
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
        self.last_eps_eff = 0.0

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
        return best_a, max(p13.PROB_EPS, min(1.0 - p13.PROB_EPS, best_q))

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
            p13.STATE_MAGIC,
            p13.STATE_VERSION,
            TYPE_NONCTX_UCB13,
            0,
            self.c,
            self.d_raw,
            0,
            self.step_count,
            *self.n,
            *self.r,
        )

    def restore_state(self, blob: bytes) -> None:
        _validate_gd_header(blob, TYPE_NONCTX_UCB13)
        if len(blob) != self._packer.size:
            raise ValueError(f"expected {self._packer.size}B, got {len(blob)}B")
        vals = self._packer.unpack(blob)
        flags, c, d_raw, pad, step_count = vals[3], vals[4], vals[5], vals[6], vals[7]
        if flags != 0 or pad != 0 or c != self.c or d_raw != self.d_raw:
            raise ValueError("NonContextualBanditUCB13 header mismatch")
        ns = list(vals[8 : 8 + c])
        rs = list(vals[8 + c : 8 + 2 * c])
        if any((not math.isfinite(v)) or v < 0.0 for v in ns + rs):
            raise ValueError("invalid non-finite/negative counts")
        if any(rv > nv + 1e-4 for rv, nv in zip(rs, ns)):
            raise ValueError("reward count exceeds pull count")
        self.n = ns
        self.r = rs
        self.step_count = step_count


class SingleBanditSoftmaxDim:
    """Single-timescale exact marginal-likelihood Fisher Bandit-Softmax (linear or joint Quad+RFF12+UniversalSketch)."""

    def __init__(
        self,
        n_classes: int,
        d_raw: int,
        use_nl: bool = False,
        lr: float = 1.0,
        gamma: float = 0.995,
        lam0: float = 1.0,
        dim_scaled: bool = False,
        c_ucb: float = 0.5,
        eps: float = 0.0,
        eps_drift: float = 0.0,
        eps_seed: int = p13.LIN_EPS_SEED,
        n_rff_pairs: int = p13.RFF_NUM_PAIRS,
        rff_scale: float = p13.RFF_SCALE,
        ent_buckets: int = p13.ENTITY_BUCKETS,
    ) -> None:
        if (
            n_classes < 2
            or lr <= 0.0
            or not (0.0 < gamma <= 1.0)
            or lam0 <= 0.0
            or c_ucb < 0.0
            or not (0.0 <= eps <= 1.0)
            or not (0.0 <= eps_drift <= 1.0)
        ):
            raise ValueError("invalid SingleBanditSoftmaxDim parameters")
        self.c = n_classes
        self.d_raw = d_raw
        self.use_nl = use_nl
        self.lr = lr
        self.gamma = gamma
        self.lam0 = lam0
        self.dim_scaled = dim_scaled
        self.c_ucb = c_ucb
        self.eps = eps
        self.eps_drift = eps_drift
        self.eps_seed = eps_seed & _MASK64
        self.l2_pull = 1.0 - p13.NEWTON_L2_RATE * (1.0 - gamma)

        self.norm = CausalNormalizer(d_raw)
        self.rff_mat = make_rff_matrix(d_raw, n_rff_pairs, rff_scale) if use_nl else ()
        self.sketch = UniversalPosOnlySketch(n_classes, d_raw, ent_buckets, use_zbin_fallback=True) if use_nl else None
        self.dim_f = (1 + 2 * d_raw + 2 * n_rff_pairs) if use_nl else (1 + d_raw)
        self.dim = self.dim_f + (1 if use_nl else 0)
        self.lam = (lam0 * math.sqrt(self.dim / p13.DIM_REF)) if dim_scaled else lam0

        n_w = n_classes * self.dim
        if use_nl:
            n_sk = ent_buckets * (n_classes + 1)
            self._packer = struct.Struct(f"<2sBBBBBBIIQfff{n_classes + 2 * d_raw}f{n_w}h{n_w + n_sk}B")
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
        self.last_eps_eff = 0.0

    def _eval(self, x: tuple[float, ...]):
        phi_l = self.norm.features(x)
        if self.use_nl:
            phi = _quad_rff_phi(phi_l, self.rff_mat)
            escores, keys = self.sketch.class_scores_and_keys_z(x, phi_l[1:])
        else:
            phi = phi_l
            escores, keys = None, None
        phi_sq = [v * v for v in phi]
        zs, qs, stds = _bsm_eval(self.W, self.H, phi, phi_sq, self.lam, escores)

        eps_t = self.eps if self.eps > 0.0 else _ph_drift_eps(self.eps_drift, self.ph_cusum)
        if eps_t > 0.0 and _splitmix64_u01(self.eps_seed, self.step_count * 2) < eps_t:
            arm = min(self.c - 1, int(_splitmix64_u01(self.eps_seed, self.step_count * 2 + 1) * self.c))
        elif self.c_ucb > 0.0:
            cu = self.c_ucb
            arm = max(range(self.c), key=lambda k: zs[k] + cu * stds[k])
        else:
            arm = max(range(self.c), key=lambda k: zs[k])
        return arm, qs, phi, phi_sq, escores, keys, eps_t

    def select_action(self, x: tuple[float, ...]) -> tuple[int, float]:
        arm, qs, _, _, _, _, _ = self._eval(x)
        return arm, max(p13.PROB_EPS, min(1.0 - p13.PROB_EPS, qs[arm]))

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
        eps_t: float,
    ) -> None:
        self.last_eps_eff = eps_t
        if self.eps_drift > 0.0:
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
        _, qs, phi, phi_sq, escores, keys, eps_t = self._eval(x)
        self._apply_update(x, arm, reward, qs, phi, phi_sq, escores, keys, eps_t)

    def act_and_observe_bandit(self, x: tuple[float, ...], y_true: int) -> tuple[int, int, float]:
        if not (0 <= y_true < self.c):
            raise ValueError(f"invalid class {y_true}")
        arm, qs, phi, phi_sq, escores, keys, eps_t = self._eval(x)
        rew = 1 if arm == y_true else 0
        self._apply_update(x, arm, rew, qs, phi, phi_sq, escores, keys, eps_t)
        return arm, rew, max(p13.PROB_EPS, min(1.0 - p13.PROB_EPS, qs[arm]))

    def state_size_bytes(self) -> int:
        return self._packer.size

    def dump_state(self) -> bytes:
        wq = [_q_i16_w(v) for row in self.W for v in row]
        hq = [_q_log2_u8(v) for row in self.H for v in row]
        flags = (1 if self.dim_scaled else 0) | (2 if self.eps_drift > 0.0 else 0)
        if self.use_nl:
            skq = self.sketch.pack_u8()
            return self._packer.pack(
                p13.STATE_MAGIC,
                p13.STATE_VERSION,
                TYPE_SINGLE_NL_DIM,
                flags,
                self.c,
                self.d_raw,
                0,
                self.norm.n_seen,
                self.step_count,
                self.eps_seed,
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
            p13.STATE_MAGIC,
            p13.STATE_VERSION,
            TYPE_SINGLE_LIN_DIM,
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
        exp_type = TYPE_SINGLE_NL_DIM if self.use_nl else TYPE_SINGLE_LIN_DIM
        _validate_gd_header(blob, exp_type)
        if len(blob) != self._packer.size:
            raise ValueError(f"expected {self._packer.size}B, got {len(blob)}B")
        vals = self._packer.unpack(blob)
        flags, c, d_raw, pad, n_seen, step_count = vals[3], vals[4], vals[5], vals[6], vals[7], vals[8]
        exp_flags = (1 if self.dim_scaled else 0) | (2 if self.eps_drift > 0.0 else 0)
        if flags != exp_flags or pad != 0 or c != self.c or d_raw != self.d_raw:
            raise ValueError("SingleBanditSoftmaxDim header mismatch")
        eps_seed = int(vals[9]) & _MASK64
        inv_w = 1.0 / p13.WEIGHT_QUANT_SCALE
        wc = p13.WEIGHT_CLIP + 1e-3
        n_w = c * self.dim
        if self.use_nl:
            base_n, ell_bar, ph_cusum = float(vals[10]), float(vals[11]), float(vals[12])
            if (not math.isfinite(ell_bar)) or ell_bar < 0.0 or (not math.isfinite(ph_cusum)) or ph_cusum < 0.0:
                raise ValueError("invalid Page-Hinkley state in SingleBanditSoftmaxDim(NL)")
            pos = 13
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
            tmp_sk = UniversalPosOnlySketch(
                c, d_raw, self.sketch.m, self.sketch.gamma, self.sketch.prior_m, self.sketch.use_zbin_fallback
            )
            tmp_sk.restore_u8(skq, base_n, base_vec, step_count)
            self.norm.n_seen = n_seen
            self.norm.mu = mu
            self.norm.var = var
            self.W = W
            self.H = H
            self.sketch = tmp_sk
            self.eps_seed = eps_seed
            self.ell_bar = ell_bar
            self.ph_cusum = ph_cusum
            self.step_count = step_count
        else:
            ell_bar, ph_cusum = float(vals[10]), float(vals[11])
            if (not math.isfinite(ell_bar)) or ell_bar < 0.0 or (not math.isfinite(ph_cusum)) or ph_cusum < 0.0:
                raise ValueError("invalid Page-Hinkley state in SingleBanditSoftmaxDim(Lin)")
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


class GatedModRepBanditDim:
    """8 KB 5-Expert Dimension-Aware Modular Multi-Representation Bandit with UniversalPosOnlySketch + UCB/PH-eps.

    When `gate_enabled=False`, collapses BIT-FOR-BIT to
    `SingleBanditSoftmaxDim(c, d_raw, use_nl=False, lr=lr_lin, gamma=gamma_lf, lam0=1.0, dim_scaled=True,
                            c_ucb=c_ucb, eps_drift=eps_drift, eps_seed=eps_seed)`.
    Worst-case binary state (rialto C=10, d=27): exact 7,586 B <= 8,192 B (8 KB).
    """

    def __init__(
        self,
        n_classes: int,
        d_raw: int,
        lr_nl: float = 1.0,
        lam0_nl: float = 1.5,
        c_ucb: float = 1.2,
        eps_drift: float = 0.03,
        use_cont: bool = True,
        use_ent: bool = True,
        univ_sketch: bool = True,
        gate_enabled: bool = True,
        lr_lin: float = p13.MB_LR_LIN_FAST,
        gamma_lf: float = p13.MB_GAMMA_LIN_FAST,
        lr_lin_slow: float = p13.MB_LR_LIN_SLOW,
        gamma_ls: float = p13.MB_GAMMA_LIN_SLOW,
        gamma_cf: float = p13.MB_GAMMA_CF,
        gamma_cs: float = p13.MB_GAMMA_CS,
        alpha_share: float = p13.MB_ALPHA_SHARE,
        n_rff_pairs: int = p13.RFF_NUM_PAIRS,
        rff_scale: float = p13.RFF_SCALE,
        ent_buckets: int = p13.ENTITY_BUCKETS,
        eps_seed: int = p13.MODREP_EPS_SEED,
        full_feedback: bool = False,
    ) -> None:
        if n_classes < 2 or lr_nl <= 0.0 or lam0_nl <= 0.0 or c_ucb < 0.0 or not (0.0 <= eps_drift <= 1.0):
            raise ValueError("invalid GatedModRepBanditDim hyperparameters")
        if not (0.0 < gamma_lf <= 1.0 and 0.0 < gamma_ls <= 1.0 and 0.0 < gamma_cf <= 1.0 and 0.0 < gamma_cs <= 1.0):
            raise ValueError("invalid discount factors")

        self.c = n_classes
        self.d_raw = d_raw
        self.gate_enabled = gate_enabled
        self.use_cont = use_cont and gate_enabled
        self.use_ent = use_ent and gate_enabled
        self.univ_sketch = univ_sketch and self.use_ent
        self.full_feedback = full_feedback

        self.lr_lin = lr_lin
        self.gamma_lf = gamma_lf
        self.lr_lin_slow = lr_lin_slow
        self.gamma_ls = gamma_ls
        self.lr_nl = lr_nl
        self.lam0_nl = lam0_nl
        self.gamma_cf = gamma_cf
        self.gamma_cs = gamma_cs
        self.c_ucb = c_ucb
        self.eps_drift = eps_drift
        self.alpha_share = alpha_share
        self.eps_seed = eps_seed & _MASK64

        self._l2_lf = 1.0 - p13.NEWTON_L2_RATE * (1.0 - gamma_lf)
        self._l2_ls = 1.0 - p13.NEWTON_L2_RATE * (1.0 - gamma_ls)
        self._l2_cf = 1.0 - p13.NEWTON_L2_RATE * (1.0 - gamma_cf)
        self._l2_cs = 1.0 - p13.NEWTON_L2_RATE * (1.0 - gamma_cs)

        self.norm = CausalNormalizer(d_raw)
        self.dim_l = 1 + d_raw
        self.rff_mat = make_rff_matrix(d_raw, n_rff_pairs, rff_scale) if self.use_cont else ()
        self.dim_c = (1 + 2 * d_raw + 2 * n_rff_pairs) if self.use_cont else 0
        self.sketch = (
            UniversalPosOnlySketch(n_classes, d_raw, ent_buckets, use_zbin_fallback=self.univ_sketch)
            if self.use_ent
            else None
        )
        self.dim_e = (1 + d_raw + 1) if self.use_ent else 0
        self.n_exp = (2 + (2 if self.use_cont else 0) + (1 if self.use_ent else 0)) if gate_enabled else 1

        # Symmetric dimension-aware ridge precisions: Fast uses sqrt(D/16), Slow uses full (D/16)
        self.lam_lf = p13.MB_LAM0_LIN_FAST * math.sqrt(self.dim_l / p13.DIM_REF)
        self.lam_ls = p13.MB_LAM0_LIN_SLOW * (self.dim_l / p13.DIM_REF)
        self.lam_cf = (lam0_nl * math.sqrt(self.dim_c / p13.DIM_REF)) if self.use_cont else 1.0
        self.lam_cs = (lam0_nl * (self.dim_c / p13.DIM_REF)) if self.use_cont else 1.0
        self.lam_ent = (p13.MB_LAM0_ENT * math.sqrt(self.dim_e / p13.DIM_REF)) if self.use_ent else 1.0

        # Precompile struct packer (36 B header: <2sBBBBBBIIQfff)
        n_wl = n_classes * self.dim_l
        if not gate_enabled:
            self._packer = struct.Struct(f"<2sBBBBBBIIQfff{2 * d_raw}f{n_wl}h{n_wl}B")
        else:
            parts = ["<2sBBBBBBIIQfff"]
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
        self.last_eps_eff = 0.0

    def _eval_all(self, x: tuple[float, ...]):
        phi_l = self.norm.features(x)
        phi_lsq = [v * v for v in phi_l]
        z_lf, q_lf, s_lf = _bsm_eval(self.W_lf, self.H_lf, phi_l, phi_lsq, self.lam_lf)
        eps_t = 0.0 if self.full_feedback else _ph_drift_eps(self.eps_drift, self.ph_cusum)
        if not self.gate_enabled:
            if eps_t > 0.0 and _splitmix64_u01(self.eps_seed, self.step_count * 2) < eps_t:
                arm = min(self.c - 1, int(_splitmix64_u01(self.eps_seed, self.step_count * 2 + 1) * self.c))
            elif self.c_ucb > 0.0:
                cu = self.c_ucb
                arm = max(range(self.c), key=lambda k: z_lf[k] + cu * s_lf[k])
            else:
                arm = max(range(self.c), key=lambda k: z_lf[k])
            return arm, q_lf, [q_lf], phi_l, phi_lsq, None, None, None, None, eps_t

        _, q_ls, s_ls = _bsm_eval(self.W_ls, self.H_ls, phi_l, phi_lsq, self.lam_ls)
        qlist = [q_lf, q_ls]
        slist = [s_lf, s_ls]
        phi_c = phi_csq = None
        if self.use_cont:
            phi_c = _quad_rff_phi(phi_l, self.rff_mat)
            phi_csq = [v * v for v in phi_c]
            _, q_cf, s_cf = _bsm_eval(self.W_cf, self.H_cf, phi_c, phi_csq, self.lam_cf)
            _, q_cs, s_cs = _bsm_eval(self.W_cs, self.H_cs, phi_c, phi_csq, self.lam_cs)
            qlist.extend([q_cf, q_cs])
            slist.extend([s_cf, s_cs])
        escores = keys = None
        if self.use_ent:
            escores, keys = self.sketch.class_scores_and_keys_z(x, phi_l[1:])
            _, q_es, s_es = _bsm_eval(self.W_es, self.H_es, phi_l, phi_lsq, self.lam_ent, escores)
            qlist.append(q_es)
            slist.append(s_es)

        ws = self.weights
        qmix = [sum(w * qv[k] for w, qv in zip(ws, qlist)) for k in range(self.c)]

        if eps_t > 0.0 and _splitmix64_u01(self.eps_seed, self.step_count * 2) < eps_t:
            best_a = min(self.c - 1, int(_splitmix64_u01(self.eps_seed, self.step_count * 2 + 1) * self.c))
        else:
            best_a = 0
            best_sc = -1e18
            cu = 0.0 if self.full_feedback else self.c_ucb
            for k in range(self.c):
                qk = max(p13.PROB_EPS, min(1.0 - p13.PROB_EPS, qmix[k]))
                if cu > 0.0:
                    sk = sum(w * sv[k] for w, sv in zip(ws, slist))
                    sc = math.log(qk) + cu * sk
                else:
                    sc = math.log(qk)
                if sc > best_sc:
                    best_sc = sc
                    best_a = k
        return best_a, qmix, qlist, phi_l, phi_lsq, phi_c, phi_csq, escores, keys, eps_t

    def select_action(self, x: tuple[float, ...]) -> tuple[int, float]:
        arm, qmix, _, _, _, _, _, _, _, _ = self._eval_all(x)
        return arm, max(p13.PROB_EPS, min(1.0 - p13.PROB_EPS, qmix[arm]))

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
        eps_t: float,
    ) -> None:
        self.last_eps_eff = eps_t
        if self.eps_drift > 0.0:
            self.ell_bar, self.ph_cusum = _ph_update(self.ell_bar, self.ph_cusum, qmix[arm], reward, self.step_count)
        if not self.gate_enabled:
            _bsm_upd_bandit(
                self.W_lf, self.H_lf, phi_l, phi_lsq, qlist[0], arm, reward,
                self.lr_lin, self.gamma_lf, self.lam_lf, self._l2_lf,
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
            self.lr_lin, self.gamma_lf, self.lam_lf, self._l2_lf,
        )
        _bsm_upd_bandit(
            self.W_ls, self.H_ls, phi_l, phi_lsq, qlist[1], arm, reward,
            self.lr_lin_slow, self.gamma_ls, self.lam_ls, self._l2_ls,
        )
        idx = 2
        if self.use_cont:
            _bsm_upd_bandit(
                self.W_cf, self.H_cf, phi_c, phi_csq, qlist[idx], arm, reward,
                self.lr_nl, self.gamma_cf, self.lam_cf, self._l2_cf,
            )
            _bsm_upd_bandit(
                self.W_cs, self.H_cs, phi_c, phi_csq, qlist[idx + 1], arm, reward,
                self.lr_nl * p13.MB_CS_LR_RATIO, self.gamma_cs, self.lam_cs, self._l2_cs,
            )
            idx += 2
        if self.use_ent:
            _bsm_upd_bandit(
                self.W_es, self.H_es, phi_l, phi_lsq, qlist[idx], arm, reward,
                self.lr_nl * p13.MB_ES_LR_RATIO, self.gamma_cs, self.lam_ent, self._l2_cs, escores,
            )
            self.sketch.update_bandit(keys, arm, reward)
        self.norm.update(x)
        self.step_count += 1

    def observe_feedback(self, x: tuple[float, ...], arm: int, reward: int) -> None:
        if not (0 <= arm < self.c):
            raise ValueError(f"invalid arm {arm}")
        if reward not in (0, 1):
            raise ValueError(f"invalid binary reward {reward}")
        _, qmix, qlist, phi_l, phi_lsq, phi_c, phi_csq, escores, keys, eps_t = self._eval_all(x)
        self._apply_bandit_update(x, arm, reward, qmix, qlist, phi_l, phi_lsq, phi_c, phi_csq, escores, keys, eps_t)

    def act_and_observe_bandit(self, x: tuple[float, ...], y_true: int) -> tuple[int, int, float]:
        if not (0 <= y_true < self.c):
            raise ValueError(f"invalid class {y_true}")
        arm, qmix, qlist, phi_l, phi_lsq, phi_c, phi_csq, escores, keys, eps_t = self._eval_all(x)
        rew = 1 if arm == y_true else 0
        if self.full_feedback:
            self.last_eps_eff = 0.0
            lls = [-math.log(max(p13.PROB_EPS, qv[y_true])) for qv in qlist]
            self._update_gate_weights(lls)
            _bsm_upd_full_feedback(
                self.W_lf, self.H_lf, phi_l, phi_lsq, qlist[0], y_true,
                self.lr_lin, self.gamma_lf, self.lam_lf, self._l2_lf,
            )
            _bsm_upd_full_feedback(
                self.W_ls, self.H_ls, phi_l, phi_lsq, qlist[1], y_true,
                self.lr_lin_slow, self.gamma_ls, self.lam_ls, self._l2_ls,
            )
            idx = 2
            if self.use_cont:
                _bsm_upd_full_feedback(
                    self.W_cf, self.H_cf, phi_c, phi_csq, qlist[idx], y_true,
                    self.lr_nl, self.gamma_cf, self.lam_cf, self._l2_cf,
                )
                _bsm_upd_full_feedback(
                    self.W_cs, self.H_cs, phi_c, phi_csq, qlist[idx + 1], y_true,
                    self.lr_nl * p13.MB_CS_LR_RATIO, self.gamma_cs, self.lam_cs, self._l2_cs,
                )
                idx += 2
            if self.use_ent:
                _bsm_upd_full_feedback(
                    self.W_es, self.H_es, phi_l, phi_lsq, qlist[idx], y_true,
                    self.lr_nl * p13.MB_ES_LR_RATIO, self.gamma_cs, self.lam_ent, self._l2_cs, escores,
                )
                self.sketch.update_full_feedback(keys, y_true)
            self.norm.update(x)
            self.step_count += 1
            return arm, rew, max(p13.PROB_EPS, min(1.0 - p13.PROB_EPS, qmix[arm]))

        self._apply_bandit_update(x, arm, rew, qmix, qlist, phi_l, phi_lsq, phi_c, phi_csq, escores, keys, eps_t)
        return arm, rew, max(p13.PROB_EPS, min(1.0 - p13.PROB_EPS, qmix[arm]))

    def state_size_bytes(self) -> int:
        return self._packer.size

    def dump_state(self) -> bytes:
        flags = (
            (1 if self.gate_enabled else 0)
            | (2 if self.use_cont else 0)
            | (4 if self.use_ent else 0)
            | (8 if self.univ_sketch else 0)
            | (16 if self.eps_drift > 0.0 else 0)
        )
        base_n = self.sketch.base_n if self.sketch is not None else 0.0
        if not self.gate_enabled:
            wq = [_q_i16_w(v) for row in self.W_lf for v in row]
            hq = [_q_log2_u8(v) for row in self.H_lf for v in row]
            return self._packer.pack(
                p13.STATE_MAGIC,
                p13.STATE_VERSION,
                TYPE_GATED_MODREP_DIM,
                flags,
                self.c,
                self.d_raw,
                0,
                self.norm.n_seen,
                self.step_count,
                self.eps_seed,
                0.0,
                self.ell_bar,
                self.ph_cusum,
                *self.norm.mu,
                *self.norm.var,
                *wq,
                *hq,
            )

        args: list[Any] = [
            p13.STATE_MAGIC,
            p13.STATE_VERSION,
            TYPE_GATED_MODREP_DIM,
            flags,
            self.c,
            self.d_raw,
            0,
            self.norm.n_seen,
            self.step_count,
            self.eps_seed,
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
        _validate_gd_header(blob, TYPE_GATED_MODREP_DIM)
        if len(blob) != self._packer.size:
            raise ValueError(f"expected {self._packer.size}B, got {len(blob)}B")
        vals = self._packer.unpack(blob)
        flags, c, d_raw, pad, n_seen, step_count = vals[3], vals[4], vals[5], vals[6], vals[7], vals[8]
        eps_seed = int(vals[9]) & _MASK64
        base_n, ell_bar, ph_cusum = float(vals[10]), float(vals[11]), float(vals[12])
        if pad != 0 or (flags & ~0x1F) != 0:
            raise ValueError(f"invalid GatedModRepBanditDim flags={flags} pad={pad}")
        exp_flags = (
            (1 if self.gate_enabled else 0)
            | (2 if self.use_cont else 0)
            | (4 if self.use_ent else 0)
            | (8 if self.univ_sketch else 0)
            | (16 if self.eps_drift > 0.0 else 0)
        )
        if flags != exp_flags or c != self.c or d_raw != self.d_raw:
            raise ValueError("GatedModRepBanditDim config/header mismatch")
        if (not math.isfinite(ell_bar)) or ell_bar < 0.0 or (not math.isfinite(ph_cusum)) or ph_cusum < 0.0:
            raise ValueError(f"invalid Page-Hinkley state ell_bar={ell_bar} ph_cusum={ph_cusum}")

        pos = 13
        mu = list(vals[pos : pos + d_raw])
        pos += d_raw
        var = list(vals[pos : pos + d_raw])
        pos += d_raw
        if any((not math.isfinite(v)) for v in mu + var) or any(v < 0.0 for v in var):
            raise ValueError("invalid normalizer state")

        inv_w = 1.0 / p13.WEIGHT_QUANT_SCALE
        wc = p13.WEIGHT_CLIP + 1e-3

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
            self.eps_seed = eps_seed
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
            tmp_sk = UniversalPosOnlySketch(
                c, d_raw, self.sketch.m, self.sketch.gamma, self.sketch.prior_m, self.univ_sketch
            )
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
        self.eps_seed = eps_seed
        self.ell_bar = ell_bar
        self.ph_cusum = ph_cusum
        self.step_count = step_count


def estimate_e013_ops(model_name: str, n_classes: int, d_raw: int) -> int:
    dim_l = d_raw + 1
    dim_c = 1 + 2 * d_raw + 2 * p13.RFF_NUM_PAIRS
    dim_e = d_raw + 2
    dim_j = dim_c + 1
    norm_ops = 8 * d_raw
    quad_rff_ops = 3 * d_raw + 2 * p13.RFF_NUM_PAIRS * (d_raw + 4)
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
    if model_name in (
        "gated_greedy",
        "gated_no_eps",
        "gated_int_sketch",
        "gated_modrep_dim",
        "full_feedback_modrep",
    ):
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


def run_e013_blocks(
    model: Any,
    model_name: str,
    dataset_name: str,
    rows: tuple[tuple[tuple[float, ...], int], ...],
    start_row_offset: int,
    block_size: int,
    check_state_every_step: bool = True,
) -> list[dict[str, object]]:
    spec = p13.DATASET_MAP[dataset_name]
    c = spec.n_classes
    d_raw = spec.d_raw
    n_blks = len(rows) // block_size
    out: list[dict[str, object]] = []
    is_modrep = isinstance(model, GatedModRepBanditDim)
    step_ops = estimate_e013_ops(model_name, c, d_raw)

    for bi in range(n_blks):
        b_start = bi * block_size
        b_end = b_start + block_size
        tot_rew = 0
        tot_mll = 0.0
        tot_brier = 0.0
        peak_b = 0
        sum_w_lin = sum_w_cont = sum_w_ent = 0.0
        sum_eps = 0.0
        ph_act = 0

        for t in range(b_start, b_end):
            x, y = rows[t]
            _arm, rew, q_arm = model.act_and_observe_bandit(x, y)
            tot_rew += rew
            tot_mll += binary_event_logloss(q_arm, rew)
            tot_brier += binary_event_brier(q_arm, rew)
            ep = float(getattr(model, "last_eps_eff", 0.0))
            sum_eps += ep
            if ep > 0.0:
                ph_act += 1

            if is_modrep:
                sum_w_lin += model.last_w_lin
                sum_w_cont += model.last_w_cont
                sum_w_ent += model.last_w_ent
            else:
                sum_w_lin += 1.0

            if check_state_every_step:
                sz = model.state_size_bytes()
                if sz > p13.STATE_CAP_BYTES:
                    raise RuntimeError(f"{model_name} on {dataset_name} exceeded {p13.STATE_CAP_BYTES}B: {sz}B")
                if sz > peak_b:
                    peak_b = sz

        actual_b = len(model.dump_state())
        if actual_b != model.state_size_bytes():
            raise RuntimeError(
                f"{model_name} on {dataset_name} state_size_bytes()={model.state_size_bytes()} != dump_state()={actual_b}"
            )
        if actual_b > p13.STATE_CAP_BYTES:
            raise RuntimeError(f"{model_name} on {dataset_name} exceeded {p13.STATE_CAP_BYTES}B: {actual_b}B")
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
                "eps_eff": sum_eps / block_size,
                "ph_act": ph_act / block_size,
                "ops_total": step_ops * block_size,
            }
        )
    return out
