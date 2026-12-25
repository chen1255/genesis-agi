"""E014 8 KB 4-Domain Cost-Sensitive Selective Abstention & Human-in-the-Loop Escalation models.

Python 3.12 standard library ONLY (zero third-party dependencies).
Implements strictly causal selective-abstention learners under a hard 8,192 B recoverable
binary state cap (`b"GE"` v1) across covtype (C=7, d=12), rialto (C=10, d=27),
insects (C=6, d=33), and gasdrift (C=6, d=32):
  - AlwaysAbstainModel (type 1): constant human-escalation lower bound (cost = 0.25000)
  - OnlinePlattCalibrator: 16 B (2-param Platt) or 24 B (3-param Platt + normalized JS epistemic
    disagreement) unbiased online diagonal-Newton logistic recalibrator trained on 100% of steps
  - SingleAbstainSoftmax (types 2 & 3): single-timescale linear or joint Quad+RFF12 + integer
    BanditEntitySketchPosOnly with OnlinePlattCalibrator
  - GatedModRepAbstain (type 4): 8 KB 5-expert dimension-aware Fixed-Share Modular Multi-Representation
    learner with pure integer BanditEntitySketchPosOnly and OnlinePlattCalibrator.
    When `gate_enabled=False`, collapses BIT-FOR-BIT to
    `SingleAbstainSoftmax(c, d_raw, use_nl=False, lr=1.0, gamma=0.95, lam0=1.0, dim_scaled=True,
                          cal_gamma=cal_gamma, use_cal=use_cal)`.
"""

from __future__ import annotations

import math
import struct
from typing import Any

from genesis import protocol14 as p14
from genesis.multiclass_bandit import (
    _bsm_eval,
    _bsm_upd_bandit,
    _bsm_upd_full_feedback,
    binary_event_logloss,
)
from genesis.multiclass_bandit_ph import (
    BanditEntitySketchPosOnly,
    _quad_rff_phi,
)
from genesis.multiclass_stream import (
    CausalNormalizer,
    _U8_LOG2_LUT,
    _q_i16_w,
    _q_log2_u8,
    make_rff_matrix,
)

TYPE_ALWAYS_ABSTAIN = 1
TYPE_SINGLE_LIN_ABST = 2
TYPE_SINGLE_NL_ABST = 3
TYPE_GATED_MODREP_ABST = 4

ABSTAIN = -1


def _sigmoid(z: float) -> float:
    if z >= 0.0:
        ez = math.exp(-35.0 if z > 35.0 else -z)
        return 1.0 / (1.0 + ez)
    ez = math.exp(-35.0 if z < -35.0 else z)
    return ez / (1.0 + ez)


def _logit(p: float) -> float:
    pc = 1e-5 if p < 1e-5 else (1.0 - 1e-5 if p > 1.0 - 1e-5 else p)
    v = math.log(pc / (1.0 - pc))
    clip = p14.CAL_LOGIT_CLIP
    return clip if v > clip else (-clip if v < -clip else v)


def _entropy(qs: list[float]) -> float:
    tot = 0.0
    for q in qs:
        qc = 1e-9 if q < 1e-9 else q
        tot -= qc * math.log(qc)
    return tot


def _validate_ge_header(blob: bytes, expected_type: int) -> None:
    if not isinstance(blob, (bytes, bytearray)):
        raise ValueError("state blob must be bytes")
    if len(blob) < 4:
        raise ValueError("state blob truncated before header")
    if len(blob) > p14.STATE_CAP_BYTES:
        raise ValueError(f"state blob {len(blob)} B exceeds {p14.STATE_CAP_BYTES} B cap")
    if blob[:2] != p14.STATE_MAGIC:
        raise ValueError(f"bad state magic: {blob[:2]!r}")
    if blob[2] != p14.STATE_VERSION:
        raise ValueError(f"unsupported state version: {blob[2]}")
    if blob[3] != expected_type:
        raise ValueError(f"unexpected model type {blob[3]}, expected {expected_type}")


class OnlinePlattCalibrator:
    """Unbiased online diagonal-Newton logistic meta-calibrator (16 B for 2-param, 24 B for 3-param JS).

    Updated on 100% of steps (exact r_t on autonomous steps; exact I[a_star == y_t] from human label
    on abstained steps) -> zero selection bias.
    """

    def __init__(
        self,
        gamma: float = 0.992,
        use_epi_js: bool = False,
        lr: float = p14.CAL_LR,
        lam: float = p14.CAL_LAM,
    ) -> None:
        if not (0.0 < gamma <= 1.0) or lr <= 0.0 or lam <= 0.0:
            raise ValueError("invalid OnlinePlattCalibrator parameters")
        self.gamma = gamma
        self.use_epi_js = use_epi_js
        self.lr = lr
        self.lam = lam
        self.dim = 3 if use_epi_js else 2
        self._l2_decay = 1.0 - p14.CAL_L2_RATE * (1.0 - gamma)
        self.reset()

    def reset(self) -> None:
        self.w = [0.0, 1.0, 0.0] if self.use_epi_js else [0.0, 1.0]
        self.h = [0.0] * self.dim

    def predict(self, q_max: float, js_val: float = 0.0) -> float:
        lq = _logit(q_max)
        if self.use_epi_js:
            z = self.w[0] + self.w[1] * lq + self.w[2] * js_val
        else:
            z = self.w[0] + self.w[1] * lq
        return _sigmoid(z)

    def update(self, q_max: float, correct: int, js_val: float = 0.0) -> None:
        lq = _logit(q_max)
        if self.use_epi_js:
            feats = (1.0, lq, js_val)
            z = self.w[0] + self.w[1] * lq + self.w[2] * js_val
        else:
            feats = (1.0, lq)
            z = self.w[0] + self.w[1] * lq
        p = _sigmoid(z)
        err = float(correct) - p
        curv = p * (1.0 - p)
        if curv < 1e-4:
            curv = 1e-4
        g = self.gamma
        lr = self.lr
        lam = self.lam
        decay = self._l2_decay
        wc = p14.CAL_WEIGHT_CLIP
        w0 = (0.0, 1.0, 0.0)
        for j in range(self.dim):
            fj = feats[j]
            hj = g * self.h[j] + curv * fj * fj
            self.h[j] = hj
            wj = self.w[j] + lr * err * fj / (hj + lam)
            wj = w0[j] + (wj - w0[j]) * decay
            self.w[j] = wc if wj > wc else (-wc if wj < -wc else wj)

    def pack_floats(self) -> list[float]:
        return list(self.w) + list(self.h)

    def restore_floats(self, vals: tuple[float, ...] | list[float]) -> None:
        if len(vals) != 2 * self.dim:
            raise ValueError(f"expected {2 * self.dim} calibrator floats, got {len(vals)}")
        ws = [float(v) for v in vals[: self.dim]]
        hs = [float(v) for v in vals[self.dim :]]
        wc = p14.CAL_WEIGHT_CLIP + 1e-3
        if any((not math.isfinite(v)) or abs(v) > wc for v in ws):
            raise ValueError(f"invalid OnlinePlattCalibrator weights: {ws}")
        if any((not math.isfinite(v)) or v < 0.0 for v in hs):
            raise ValueError(f"invalid OnlinePlattCalibrator curvature: {hs}")
        self.w = ws
        self.h = hs


class AlwaysAbstainModel:
    """Trivial lower-bound anchor: escalates every step to the human oracle (constant cost = 0.25)."""

    def __init__(self, n_classes: int, d_raw: int) -> None:
        if n_classes < 2 or d_raw < 1:
            raise ValueError("invalid AlwaysAbstainModel parameters")
        self.c = n_classes
        self.d_raw = d_raw
        self._packer = struct.Struct("<2sBBBBHII")
        self.reset()

    def reset(self) -> None:
        self.step_count = 0

    def decide(self, x: tuple[float, ...]) -> tuple[int, int, float]:
        del x
        return ABSTAIN, 0, 1.0 / self.c

    def observe_outcome(self, x: tuple[float, ...], decision: int, a_star: int, feedback: int) -> None:
        del x, a_star
        if decision != ABSTAIN:
            raise ValueError("AlwaysAbstainModel only accepts ABSTAIN decisions")
        if not (0 <= feedback < self.c):
            raise ValueError(f"invalid ground truth class {feedback}")
        self.step_count += 1

    def act_and_observe(self, x: tuple[float, ...], y_true: int) -> tuple[int, int, float, float, int]:
        del x
        if not (0 <= y_true < self.c):
            raise ValueError(f"invalid class {y_true}")
        self.step_count += 1
        return ABSTAIN, 0, 1.0 / self.c, p14.COST_ABSTAIN, (1 if y_true == 0 else 0)

    def state_size_bytes(self) -> int:
        return self._packer.size

    def dump_state(self) -> bytes:
        return self._packer.pack(
            p14.STATE_MAGIC,
            p14.STATE_VERSION,
            TYPE_ALWAYS_ABSTAIN,
            0,
            self.c,
            self.d_raw,
            0,
            self.step_count,
        )

    def restore_state(self, blob: bytes) -> None:
        _validate_ge_header(blob, TYPE_ALWAYS_ABSTAIN)
        if len(blob) != self._packer.size:
            raise ValueError(f"expected {self._packer.size}B, got {len(blob)}B")
        vals = self._packer.unpack(blob)
        flags, c, d_raw, pad, step_count = vals[3], vals[4], vals[5], vals[6], vals[7]
        if flags != 0 or pad != 0 or c != self.c or d_raw != self.d_raw:
            raise ValueError("AlwaysAbstainModel header mismatch")
        self.step_count = step_count


class SingleAbstainSoftmax:
    """Single-timescale Fisher Softmax with OnlinePlattCalibrator (linear or joint Quad+RFF12 + integer PosOnly)."""

    def __init__(
        self,
        n_classes: int,
        d_raw: int,
        use_nl: bool = False,
        lr: float = 1.0,
        gamma: float = 0.995,
        lam0: float = 1.0,
        dim_scaled: bool = False,
        cal_gamma: float = 0.992,
        use_cal: bool = True,
        n_rff_pairs: int = p14.RFF_NUM_PAIRS,
        rff_scale: float = p14.RFF_SCALE,
        ent_buckets: int = p14.ENTITY_BUCKETS,
    ) -> None:
        if n_classes < 2 or lr <= 0.0 or not (0.0 < gamma <= 1.0) or lam0 <= 0.0:
            raise ValueError("invalid SingleAbstainSoftmax parameters")
        self.c = n_classes
        self.d_raw = d_raw
        self.use_nl = use_nl
        self.lr = lr
        self.gamma = gamma
        self.lam0 = lam0
        self.dim_scaled = dim_scaled
        self.use_cal = use_cal
        self.l2_pull = 1.0 - p14.NEWTON_L2_RATE * (1.0 - gamma)

        self.norm = CausalNormalizer(d_raw)
        self.rff_mat = make_rff_matrix(d_raw, n_rff_pairs, rff_scale) if use_nl else ()
        self.sketch = BanditEntitySketchPosOnly(n_classes, d_raw, ent_buckets) if use_nl else None
        self.cal = OnlinePlattCalibrator(gamma=cal_gamma, use_epi_js=False) if use_cal else None
        self.dim_f = (1 + 2 * d_raw + 2 * n_rff_pairs) if use_nl else (1 + d_raw)
        self.dim = self.dim_f + (1 if use_nl else 0)
        self.lam = (lam0 * math.sqrt(self.dim / p14.DIM_REF)) if dim_scaled else lam0

        n_w = n_classes * self.dim
        n_cal = 4 if use_cal else 0
        if use_nl:
            n_sk = ent_buckets * (n_classes + 1)
            self._packer = struct.Struct(f"<2sBBBBBBIIf{n_classes + 2 * d_raw + n_cal}f{n_w}h{n_w + n_sk}B")
        else:
            self._packer = struct.Struct(f"<2sBBBBBBII{2 * d_raw + n_cal}f{n_w}h{n_w}B")
        self.reset()

    def reset(self) -> None:
        self.norm.reset()
        if self.sketch is not None:
            self.sketch.reset()
        if self.cal is not None:
            self.cal.reset()
        self.W = [[0.0] * self.dim for _ in range(self.c)]
        self.H = [[0.0] * self.dim for _ in range(self.c)]
        self.step_count = 0

    def _eval(self, x: tuple[float, ...]):
        phi_l = self.norm.features(x)
        if self.use_nl:
            phi = _quad_rff_phi(phi_l, self.rff_mat)
            escores, keys = self.sketch.class_scores_and_keys(x)
        else:
            phi = phi_l
            escores, keys = None, None
        phi_sq = [v * v for v in phi]
        _, qs, _ = _bsm_eval(self.W, self.H, phi, phi_sq, self.lam, escores)
        a_star = max(range(self.c), key=lambda k: qs[k])
        q_max = max(p14.PROB_EPS, min(1.0 - p14.PROB_EPS, qs[a_star]))
        p_cal = self.cal.predict(q_max) if self.cal is not None else q_max
        decision = ABSTAIN if p_cal < p14.TAU_BAYES else a_star
        return decision, a_star, q_max, p_cal, qs, phi, phi_sq, escores, keys

    def decide(self, x: tuple[float, ...]) -> tuple[int, int, float]:
        decision, a_star, _, p_cal, _, _, _, _, _ = self._eval(x)
        return decision, a_star, p_cal

    def _apply_update(
        self,
        x: tuple[float, ...],
        decision: int,
        a_star: int,
        feedback: int,
        q_max: float,
        qs: list[float],
        phi: list[float],
        phi_sq: list[float],
        escores: list[float] | None,
        keys: list[int] | None,
    ) -> None:
        if decision == ABSTAIN:
            y_true = feedback
            correct = 1 if a_star == y_true else 0
            if self.cal is not None:
                self.cal.update(q_max, correct)
            _bsm_upd_full_feedback(
                self.W, self.H, phi, phi_sq, qs, y_true, self.lr, self.gamma, self.lam, self.l2_pull, escores
            )
            if self.sketch is not None:
                self.sketch.update_full_feedback(keys, y_true)
        else:
            rew = feedback
            if self.cal is not None:
                self.cal.update(q_max, rew)
            _bsm_upd_bandit(
                self.W, self.H, phi, phi_sq, qs, decision, rew, self.lr, self.gamma, self.lam, self.l2_pull, escores
            )
            if self.sketch is not None:
                self.sketch.update_bandit(keys, decision, rew)
        self.norm.update(x)
        self.step_count += 1

    def observe_outcome(self, x: tuple[float, ...], decision: int, a_star: int, feedback: int) -> None:
        if decision == ABSTAIN:
            if not (0 <= feedback < self.c):
                raise ValueError(f"invalid ground truth class {feedback}")
        else:
            if not (0 <= decision < self.c):
                raise ValueError(f"invalid action {decision}")
            if feedback not in (0, 1):
                raise ValueError(f"invalid binary reward {feedback}")
        _, _, q_max, _, qs, phi, phi_sq, escores, keys = self._eval(x)
        self._apply_update(x, decision, a_star, feedback, q_max, qs, phi, phi_sq, escores, keys)

    def act_and_observe(self, x: tuple[float, ...], y_true: int) -> tuple[int, int, float, float, int]:
        if not (0 <= y_true < self.c):
            raise ValueError(f"invalid class {y_true}")
        decision, a_star, q_max, p_cal, qs, phi, phi_sq, escores, keys = self._eval(x)
        correct = 1 if a_star == y_true else 0
        if decision == ABSTAIN:
            cost = p14.COST_ABSTAIN
            fb = y_true
        else:
            cost = 0.0 if correct == 1 else p14.COST_ERROR
            fb = correct
        self._apply_update(x, decision, a_star, fb, q_max, qs, phi, phi_sq, escores, keys)
        return decision, a_star, p_cal, cost, correct

    def state_size_bytes(self) -> int:
        return self._packer.size

    def dump_state(self) -> bytes:
        wq = [_q_i16_w(v) for row in self.W for v in row]
        hq = [_q_log2_u8(v) for row in self.H for v in row]
        flags = (1 if self.dim_scaled else 0) | (2 if self.use_cal else 0)
        cal_f = self.cal.pack_floats() if self.cal is not None else []
        if self.use_nl:
            skq = self.sketch.pack_u8()
            return self._packer.pack(
                p14.STATE_MAGIC,
                p14.STATE_VERSION,
                TYPE_SINGLE_NL_ABST,
                flags,
                self.c,
                self.d_raw,
                0,
                self.norm.n_seen,
                self.step_count,
                self.sketch.base_n,
                *self.sketch.base,
                *self.norm.mu,
                *self.norm.var,
                *cal_f,
                *wq,
                *hq,
                *skq,
            )
        return self._packer.pack(
            p14.STATE_MAGIC,
            p14.STATE_VERSION,
            TYPE_SINGLE_LIN_ABST,
            flags,
            self.c,
            self.d_raw,
            0,
            self.norm.n_seen,
            self.step_count,
            *self.norm.mu,
            *self.norm.var,
            *cal_f,
            *wq,
            *hq,
        )

    def restore_state(self, blob: bytes) -> None:
        exp_type = TYPE_SINGLE_NL_ABST if self.use_nl else TYPE_SINGLE_LIN_ABST
        _validate_ge_header(blob, exp_type)
        if len(blob) != self._packer.size:
            raise ValueError(f"expected {self._packer.size}B, got {len(blob)}B")
        vals = self._packer.unpack(blob)
        flags, c, d_raw, pad, n_seen, step_count = vals[3], vals[4], vals[5], vals[6], vals[7], vals[8]
        exp_flags = (1 if self.dim_scaled else 0) | (2 if self.use_cal else 0)
        if flags != exp_flags or pad != 0 or c != self.c or d_raw != self.d_raw:
            raise ValueError("SingleAbstainSoftmax header mismatch")
        inv_w = 1.0 / p14.WEIGHT_QUANT_SCALE
        wc = p14.WEIGHT_CLIP + 1e-3
        n_w = c * self.dim
        pos = 9
        base_n = 0.0
        base_vec: list[float] = []
        if self.use_nl:
            base_n = float(vals[pos])
            pos += 1
            base_vec = list(vals[pos : pos + c])
            pos += c
        mu = list(vals[pos : pos + d_raw])
        pos += d_raw
        var = list(vals[pos : pos + d_raw])
        pos += d_raw
        if any((not math.isfinite(v)) for v in mu + var) or any(v < 0.0 for v in var):
            raise ValueError("invalid normalizer state")
        tmp_cal = None
        if self.use_cal:
            cal_f = vals[pos : pos + 4]
            pos += 4
            tmp_cal = OnlinePlattCalibrator(gamma=self.cal.gamma, use_epi_js=False)
            tmp_cal.restore_floats(cal_f)
        wq = vals[pos : pos + n_w]
        pos += n_w
        hq = vals[pos : pos + n_w]
        pos += n_w
        W, H = [], []
        for k in range(c):
            rw = [q * inv_w for q in wq[k * self.dim : (k + 1) * self.dim]]
            if any(abs(v) > wc for v in rw):
                raise ValueError("weight out of bounds")
            W.append(rw)
            H.append([_U8_LOG2_LUT[q] for q in hq[k * self.dim : (k + 1) * self.dim]])
        tmp_sk = None
        if self.use_nl:
            skq = vals[pos:]
            tmp_sk = BanditEntitySketchPosOnly(c, d_raw, self.sketch.m, self.sketch.gamma, self.sketch.prior_m)
            tmp_sk.restore_u8(skq, base_n, base_vec, step_count)
        self.norm.n_seen = n_seen
        self.norm.mu = mu
        self.norm.var = var
        self.W = W
        self.H = H
        if self.use_nl:
            self.sketch = tmp_sk
        if self.use_cal:
            self.cal = tmp_cal
        self.step_count = step_count


class GatedModRepAbstain:
    """8 KB 5-Expert Dimension-Aware Modular Multi-Representation Selective Abstainer (`b"GE"` v1).

    Combines:
      - Fast/Slow dimension-aware linear & Quad+RFF12 experts + pure integer BanditEntitySketchPosOnly
      - 16 B Unbiased Online Platt Meta-Calibrator (or 24 B Platt+JS ablation) updated on 100% of steps
      - Mixed asymmetric feedback: autonomous -> 1-bit r_t only; ABSTAIN -> cost 0.25 + exact human y_t
    When `gate_enabled=False`, collapses BIT-FOR-BIT to
    `SingleAbstainSoftmax(c, d_raw, use_nl=False, lr=lr_lin, gamma=gamma_lf, lam0=1.0, dim_scaled=True,
                          cal_gamma=cal_gamma, use_cal=use_cal)`.
    Worst-case binary state (rialto C=10, d=27): exact 7,594 B (platt2) / 7,602 B (platt3_js) <= 8,192 B.
    """

    def __init__(
        self,
        n_classes: int,
        d_raw: int,
        lr_nl: float = 1.0,
        lam0_nl: float = 2.0,
        cal_gamma: float = 0.992,
        use_cal: bool = True,
        use_epi_js: bool = False,
        use_cont: bool = True,
        use_ent: bool = True,
        gate_enabled: bool = True,
        never_abstain: bool = False,
        full_oracle: bool = False,
        lr_lin: float = p14.MB_LR_LIN_FAST,
        gamma_lf: float = p14.MB_GAMMA_LIN_FAST,
        lr_lin_slow: float = p14.MB_LR_LIN_SLOW,
        gamma_ls: float = p14.MB_GAMMA_LIN_SLOW,
        gamma_cf: float = p14.MB_GAMMA_CF,
        gamma_cs: float = p14.MB_GAMMA_CS,
        alpha_share: float = p14.MB_ALPHA_SHARE,
        n_rff_pairs: int = p14.RFF_NUM_PAIRS,
        rff_scale: float = p14.RFF_SCALE,
        ent_buckets: int = p14.ENTITY_BUCKETS,
    ) -> None:
        if n_classes < 2 or lr_nl <= 0.0 or lam0_nl <= 0.0:
            raise ValueError("invalid GatedModRepAbstain hyperparameters")
        if not (0.0 < gamma_lf <= 1.0 and 0.0 < gamma_ls <= 1.0 and 0.0 < gamma_cf <= 1.0 and 0.0 < gamma_cs <= 1.0):
            raise ValueError("invalid discount factors")

        self.c = n_classes
        self.d_raw = d_raw
        self.gate_enabled = gate_enabled
        self.use_cont = use_cont and gate_enabled
        self.use_ent = use_ent and gate_enabled
        self.use_cal = use_cal and (not never_abstain)
        self.use_epi_js = use_epi_js and self.use_cal and gate_enabled
        self.never_abstain = never_abstain
        self.full_oracle = full_oracle

        self.lr_lin = lr_lin
        self.gamma_lf = gamma_lf
        self.lr_lin_slow = lr_lin_slow
        self.gamma_ls = gamma_ls
        self.lr_nl = lr_nl
        self.lam0_nl = lam0_nl
        self.gamma_cf = gamma_cf
        self.gamma_cs = gamma_cs
        self.alpha_share = alpha_share
        self._inv_log_c = 1.0 / math.log(n_classes)

        self._l2_lf = 1.0 - p14.NEWTON_L2_RATE * (1.0 - gamma_lf)
        self._l2_ls = 1.0 - p14.NEWTON_L2_RATE * (1.0 - gamma_ls)
        self._l2_cf = 1.0 - p14.NEWTON_L2_RATE * (1.0 - gamma_cf)
        self._l2_cs = 1.0 - p14.NEWTON_L2_RATE * (1.0 - gamma_cs)

        self.norm = CausalNormalizer(d_raw)
        self.dim_l = 1 + d_raw
        self.rff_mat = make_rff_matrix(d_raw, n_rff_pairs, rff_scale) if self.use_cont else ()
        self.dim_c = (1 + 2 * d_raw + 2 * n_rff_pairs) if self.use_cont else 0
        self.sketch = BanditEntitySketchPosOnly(n_classes, d_raw, ent_buckets) if self.use_ent else None
        self.dim_e = (1 + d_raw + 1) if self.use_ent else 0
        self.n_exp = (2 + (2 if self.use_cont else 0) + (1 if self.use_ent else 0)) if gate_enabled else 1
        self.cal = (
            OnlinePlattCalibrator(gamma=cal_gamma, use_epi_js=self.use_epi_js)
            if self.use_cal
            else None
        )

        # Symmetric dimension-aware ridge precisions
        self.lam_lf = p14.MB_LAM0_LIN_FAST * math.sqrt(self.dim_l / p14.DIM_REF)
        self.lam_ls = p14.MB_LAM0_LIN_SLOW * (self.dim_l / p14.DIM_REF)
        self.lam_cf = (lam0_nl * math.sqrt(self.dim_c / p14.DIM_REF)) if self.use_cont else 1.0
        self.lam_cs = (lam0_nl * (self.dim_c / p14.DIM_REF)) if self.use_cont else 1.0
        self.lam_ent = (p14.MB_LAM0_ENT * math.sqrt(self.dim_e / p14.DIM_REF)) if self.use_ent else 1.0

        n_wl = n_classes * self.dim_l
        n_cal_f = (2 * self.cal.dim) if self.cal is not None else 0
        if not gate_enabled:
            self._packer = struct.Struct(f"<2sBBBBBBII{2 * d_raw + n_cal_f}f{n_wl}h{n_wl}B")
        else:
            parts = ["<2sBBBBBBIIf"]
            n_floats = 2 * d_raw + (n_classes if self.use_ent else 0) + n_cal_f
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
        if self.cal is not None:
            self.cal.reset()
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
        self.step_count = 0
        self.last_w_lin = 1.0
        self.last_w_cont = 0.0
        self.last_w_ent = 0.0

    def _eval_all(self, x: tuple[float, ...]):
        phi_l = self.norm.features(x)
        phi_lsq = [v * v for v in phi_l]
        _, q_lf, _ = _bsm_eval(self.W_lf, self.H_lf, phi_l, phi_lsq, self.lam_lf)
        if not self.gate_enabled:
            a_star = max(range(self.c), key=lambda k: q_lf[k])
            q_max = max(p14.PROB_EPS, min(1.0 - p14.PROB_EPS, q_lf[a_star]))
            p_cal = self.cal.predict(q_max) if self.cal is not None else q_max
            decision = a_star if (self.never_abstain or p_cal >= p14.TAU_BAYES) else ABSTAIN
            return decision, a_star, q_max, p_cal, 0.0, [q_lf], phi_l, phi_lsq, None, None, None, None

        _, q_ls, _ = _bsm_eval(self.W_ls, self.H_ls, phi_l, phi_lsq, self.lam_ls)
        qlist = [q_lf, q_ls]
        phi_c = phi_csq = None
        if self.use_cont:
            phi_c = _quad_rff_phi(phi_l, self.rff_mat)
            phi_csq = [v * v for v in phi_c]
            _, q_cf, _ = _bsm_eval(self.W_cf, self.H_cf, phi_c, phi_csq, self.lam_cf)
            _, q_cs, _ = _bsm_eval(self.W_cs, self.H_cs, phi_c, phi_csq, self.lam_cs)
            qlist.extend([q_cf, q_cs])
        escores = keys = None
        if self.use_ent:
            escores, keys = self.sketch.class_scores_and_keys(x)
            _, q_es, _ = _bsm_eval(self.W_es, self.H_es, phi_l, phi_lsq, self.lam_ent, escores)
            qlist.append(q_es)

        ws = self.weights
        qmix = [sum(w * qv[k] for w, qv in zip(ws, qlist)) for k in range(self.c)]
        a_star = max(range(self.c), key=lambda k: qmix[k])
        q_max = max(p14.PROB_EPS, min(1.0 - p14.PROB_EPS, qmix[a_star]))
        js_val = 0.0
        if self.use_epi_js:
            h_mix = _entropy(qmix)
            h_exp = sum(w * _entropy(qv) for w, qv in zip(ws, qlist))
            js_val = max(0.0, (h_mix - h_exp) * self._inv_log_c)
        if self.never_abstain:
            p_cal = q_max
            decision = a_star
        elif self.cal is not None:
            p_cal = self.cal.predict(q_max, js_val)
            decision = ABSTAIN if p_cal < p14.TAU_BAYES else a_star
        else:
            p_cal = q_max
            decision = ABSTAIN if p_cal < p14.TAU_BAYES else a_star
        return decision, a_star, q_max, p_cal, js_val, qlist, phi_l, phi_lsq, phi_c, phi_csq, escores, keys

    def decide(self, x: tuple[float, ...]) -> tuple[int, int, float]:
        decision, a_star, _, p_cal, _, _, _, _, _, _, _, _ = self._eval_all(x)
        return decision, a_star, p_cal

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

    def _apply_update(
        self,
        x: tuple[float, ...],
        decision: int,
        a_star: int,
        feedback: int,
        q_max: float,
        js_val: float,
        qlist: list[list[float]],
        phi_l: list[float],
        phi_lsq: list[float],
        phi_c: list[float] | None,
        phi_csq: list[float] | None,
        escores: list[float] | None,
        keys: list[int] | None,
        force_full_y: int | None = None,
    ) -> None:
        use_full = (decision == ABSTAIN) or (force_full_y is not None)
        if decision == ABSTAIN:
            y_true = feedback
            correct = 1 if a_star == y_true else 0
        elif force_full_y is not None:
            y_true = force_full_y
            correct = 1 if a_star == y_true else 0
        else:
            y_true = -1
            correct = feedback

        if self.cal is not None:
            self.cal.update(q_max, correct, js_val)

        if not self.gate_enabled:
            if use_full:
                _bsm_upd_full_feedback(
                    self.W_lf, self.H_lf, phi_l, phi_lsq, qlist[0], y_true,
                    self.lr_lin, self.gamma_lf, self.lam_lf, self._l2_lf,
                )
            else:
                _bsm_upd_bandit(
                    self.W_lf, self.H_lf, phi_l, phi_lsq, qlist[0], decision, correct,
                    self.lr_lin, self.gamma_lf, self.lam_lf, self._l2_lf,
                )
            self.norm.update(x)
            self.step_count += 1
            self.last_w_lin = 1.0
            self.last_w_cont = 0.0
            self.last_w_ent = 0.0
            return

        if use_full:
            lls = [-math.log(max(p14.PROB_EPS, qv[y_true])) for qv in qlist]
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
                    self.lr_nl * p14.MB_CS_LR_RATIO, self.gamma_cs, self.lam_cs, self._l2_cs,
                )
                idx += 2
            if self.use_ent:
                _bsm_upd_full_feedback(
                    self.W_es, self.H_es, phi_l, phi_lsq, qlist[idx], y_true,
                    self.lr_nl * p14.MB_ES_LR_RATIO, self.gamma_cs, self.lam_ent, self._l2_cs, escores,
                )
                self.sketch.update_full_feedback(keys, y_true)
        else:
            lls = [binary_event_logloss(qv[decision], correct) for qv in qlist]
            self._update_gate_weights(lls)
            _bsm_upd_bandit(
                self.W_lf, self.H_lf, phi_l, phi_lsq, qlist[0], decision, correct,
                self.lr_lin, self.gamma_lf, self.lam_lf, self._l2_lf,
            )
            _bsm_upd_bandit(
                self.W_ls, self.H_ls, phi_l, phi_lsq, qlist[1], decision, correct,
                self.lr_lin_slow, self.gamma_ls, self.lam_ls, self._l2_ls,
            )
            idx = 2
            if self.use_cont:
                _bsm_upd_bandit(
                    self.W_cf, self.H_cf, phi_c, phi_csq, qlist[idx], decision, correct,
                    self.lr_nl, self.gamma_cf, self.lam_cf, self._l2_cf,
                )
                _bsm_upd_bandit(
                    self.W_cs, self.H_cs, phi_c, phi_csq, qlist[idx + 1], decision, correct,
                    self.lr_nl * p14.MB_CS_LR_RATIO, self.gamma_cs, self.lam_cs, self._l2_cs,
                )
                idx += 2
            if self.use_ent:
                _bsm_upd_bandit(
                    self.W_es, self.H_es, phi_l, phi_lsq, qlist[idx], decision, correct,
                    self.lr_nl * p14.MB_ES_LR_RATIO, self.gamma_cs, self.lam_ent, self._l2_cs, escores,
                )
                self.sketch.update_bandit(keys, decision, correct)
        self.norm.update(x)
        self.step_count += 1

    def observe_outcome(self, x: tuple[float, ...], decision: int, a_star: int, feedback: int) -> None:
        if decision == ABSTAIN:
            if not (0 <= feedback < self.c):
                raise ValueError(f"invalid ground truth class {feedback}")
        else:
            if not (0 <= decision < self.c):
                raise ValueError(f"invalid action {decision}")
            if feedback not in (0, 1):
                raise ValueError(f"invalid binary reward {feedback}")
        _, _, q_max, _, js_val, qlist, phi_l, phi_lsq, phi_c, phi_csq, escores, keys = self._eval_all(x)
        self._apply_update(x, decision, a_star, feedback, q_max, js_val, qlist, phi_l, phi_lsq, phi_c, phi_csq, escores, keys)

    def act_and_observe(self, x: tuple[float, ...], y_true: int) -> tuple[int, int, float, float, int]:
        if not (0 <= y_true < self.c):
            raise ValueError(f"invalid class {y_true}")
        decision, a_star, q_max, p_cal, js_val, qlist, phi_l, phi_lsq, phi_c, phi_csq, escores, keys = self._eval_all(x)
        correct = 1 if a_star == y_true else 0
        if decision == ABSTAIN:
            cost = p14.COST_ABSTAIN
            fb = y_true
            force_y = y_true
        else:
            cost = 0.0 if correct == 1 else p14.COST_ERROR
            fb = correct
            force_y = y_true if self.full_oracle else None
        self._apply_update(
            x, decision, a_star, fb, q_max, js_val, qlist, phi_l, phi_lsq, phi_c, phi_csq, escores, keys, force_full_y=force_y
        )
        return decision, a_star, p_cal, cost, correct

    def state_size_bytes(self) -> int:
        return self._packer.size

    def dump_state(self) -> bytes:
        flags = (
            (1 if self.gate_enabled else 0)
            | (2 if self.use_cont else 0)
            | (4 if self.use_ent else 0)
            | (8 if self.use_cal else 0)
            | (16 if self.use_epi_js else 0)
            | (32 if self.never_abstain else 0)
        )
        cal_f = self.cal.pack_floats() if self.cal is not None else []
        if not self.gate_enabled:
            wq = [_q_i16_w(v) for row in self.W_lf for v in row]
            hq = [_q_log2_u8(v) for row in self.H_lf for v in row]
            return self._packer.pack(
                p14.STATE_MAGIC,
                p14.STATE_VERSION,
                TYPE_GATED_MODREP_ABST,
                flags,
                self.c,
                self.d_raw,
                0,
                self.norm.n_seen,
                self.step_count,
                *self.norm.mu,
                *self.norm.var,
                *cal_f,
                *wq,
                *hq,
            )

        base_n = self.sketch.base_n if self.sketch is not None else 0.0
        args: list[Any] = [
            p14.STATE_MAGIC,
            p14.STATE_VERSION,
            TYPE_GATED_MODREP_ABST,
            flags,
            self.c,
            self.d_raw,
            0,
            self.norm.n_seen,
            self.step_count,
            base_n,
        ]
        args.extend(self.norm.mu)
        args.extend(self.norm.var)
        if self.use_ent:
            args.extend(self.sketch.base)
        args.extend(cal_f)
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
        _validate_ge_header(blob, TYPE_GATED_MODREP_ABST)
        if len(blob) != self._packer.size:
            raise ValueError(f"expected {self._packer.size}B, got {len(blob)}B")
        vals = self._packer.unpack(blob)
        flags, c, d_raw, pad, n_seen, step_count = vals[3], vals[4], vals[5], vals[6], vals[7], vals[8]
        if pad != 0 or (flags & ~0x3F) != 0:
            raise ValueError(f"invalid GatedModRepAbstain flags={flags} pad={pad}")
        exp_flags = (
            (1 if self.gate_enabled else 0)
            | (2 if self.use_cont else 0)
            | (4 if self.use_ent else 0)
            | (8 if self.use_cal else 0)
            | (16 if self.use_epi_js else 0)
            | (32 if self.never_abstain else 0)
        )
        if flags != exp_flags or c != self.c or d_raw != self.d_raw:
            raise ValueError("GatedModRepAbstain config/header mismatch")

        inv_w = 1.0 / p14.WEIGHT_QUANT_SCALE
        wc = p14.WEIGHT_CLIP + 1e-3

        def unpack_mat_w(dim: int, start: int) -> tuple[list[list[float]], int]:
            pos = start
            mat = []
            for _ in range(c):
                row = [q * inv_w for q in vals[pos : pos + dim]]
                pos += dim
                if any(abs(v) > wc for v in row):
                    raise ValueError("weight out of bounds")
                mat.append(row)
            return mat, pos

        def unpack_mat_h(dim: int, start: int) -> tuple[list[list[float]], int]:
            pos = start
            mat = []
            for _ in range(c):
                row = [_U8_LOG2_LUT[q] for q in vals[pos : pos + dim]]
                pos += dim
                mat.append(row)
            return mat, pos

        if not self.gate_enabled:
            pos = 9
            mu = list(vals[pos : pos + d_raw])
            pos += d_raw
            var = list(vals[pos : pos + d_raw])
            pos += d_raw
            if any((not math.isfinite(v)) for v in mu + var) or any(v < 0.0 for v in var):
                raise ValueError("invalid normalizer state")
            tmp_cal = None
            if self.use_cal:
                n_cf = 2 * self.cal.dim
                tmp_cal = OnlinePlattCalibrator(gamma=self.cal.gamma, use_epi_js=self.use_epi_js)
                tmp_cal.restore_floats(vals[pos : pos + n_cf])
                pos += n_cf
            W_lf, pos = unpack_mat_w(self.dim_l, pos)
            H_lf, pos = unpack_mat_h(self.dim_l, pos)
            self.reset()
            self.norm.n_seen = n_seen
            self.norm.mu = mu
            self.norm.var = var
            self.W_lf = W_lf
            self.H_lf = H_lf
            if self.use_cal:
                self.cal = tmp_cal
            self.step_count = step_count
            return

        base_n = float(vals[9])
        pos = 10
        mu = list(vals[pos : pos + d_raw])
        pos += d_raw
        var = list(vals[pos : pos + d_raw])
        pos += d_raw
        if any((not math.isfinite(v)) for v in mu + var) or any(v < 0.0 for v in var):
            raise ValueError("invalid normalizer state")
        base_vec: list[float] = []
        if self.use_ent:
            base_vec = list(vals[pos : pos + c])
            pos += c
        tmp_cal = None
        if self.use_cal:
            n_cf = 2 * self.cal.dim
            tmp_cal = OnlinePlattCalibrator(gamma=self.cal.gamma, use_epi_js=self.use_epi_js)
            tmp_cal.restore_floats(vals[pos : pos + n_cf])
            pos += n_cf

        W_lf, pos = unpack_mat_w(self.dim_l, pos)
        W_ls, pos = unpack_mat_w(self.dim_l, pos)
        H_lf, pos = unpack_mat_h(self.dim_l, pos)
        H_ls, pos = unpack_mat_h(self.dim_l, pos)

        W_cf = W_cs = H_cf = H_cs = []
        if self.use_cont:
            W_cf, pos = unpack_mat_w(self.dim_c, pos)
            W_cs, pos = unpack_mat_w(self.dim_c, pos)
            H_cf, pos = unpack_mat_h(self.dim_c, pos)
            H_cs, pos = unpack_mat_h(self.dim_c, pos)

        W_es = H_es = []
        tmp_sk = None
        if self.use_ent:
            W_es, pos = unpack_mat_w(self.dim_e, pos)
            H_es, pos = unpack_mat_h(self.dim_e, pos)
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
        if self.use_cal:
            self.cal = tmp_cal
        self.weights = weights
        self.step_count = step_count


def estimate_e014_ops(model_name: str, n_classes: int, d_raw: int) -> int:
    dim_l = d_raw + 1
    dim_c = 1 + 2 * d_raw + 2 * p14.RFF_NUM_PAIRS
    dim_e = d_raw + 2
    dim_j = dim_c + 1
    norm_ops = 8 * d_raw
    quad_rff_ops = 3 * d_raw + 2 * p14.RFF_NUM_PAIRS * (d_raw + 4)
    sk_ops = 8 * d_raw * n_classes
    cal_ops = 24
    if model_name == "always_abstain":
        return 2
    if model_name in ("lin_abst_shared", "gated_off"):
        return norm_ops + 15 * n_classes * dim_l + cal_ops
    if model_name == "gated_lin_abst":
        return norm_ops + 30 * n_classes * dim_l + 6 * n_classes + cal_ops
    if model_name in ("nl_abst_shared", "nl_abst_per_stream"):
        return norm_ops + quad_rff_ops + sk_ops + 15 * n_classes * dim_j + cal_ops
    if model_name == "gated_nocont":
        return norm_ops + sk_ops + 30 * n_classes * dim_l + 15 * n_classes * dim_e + 8 * n_classes + cal_ops
    if model_name == "gated_noent":
        return norm_ops + quad_rff_ops + 30 * n_classes * dim_l + 30 * n_classes * dim_c + 8 * n_classes + cal_ops
    return (
        norm_ops
        + quad_rff_ops
        + sk_ops
        + 30 * n_classes * dim_l
        + 30 * n_classes * dim_c
        + 15 * n_classes * dim_e
        + 12 * n_classes
        + cal_ops
    )


def run_e014_blocks(
    model: Any,
    model_name: str,
    dataset_name: str,
    rows: tuple[tuple[tuple[float, ...], int], ...],
    start_row_offset: int,
    block_size: int,
    check_state_every_step: bool = True,
) -> list[dict[str, object]]:
    spec = p14.DATASET_MAP[dataset_name]
    c = spec.n_classes
    d_raw = spec.d_raw
    n_blks = len(rows) // block_size
    out: list[dict[str, object]] = []
    is_modrep = isinstance(model, GatedModRepAbstain)
    step_ops = estimate_e014_ops(model_name, c, d_raw)

    for bi in range(n_blks):
        b_start = bi * block_size
        b_end = b_start + block_size
        tot_cost = 0.0
        tot_brier = 0.0
        n_act = 0
        n_act_ok = 0
        n_raw_ok = 0
        peak_b = 0
        sum_w_lin = sum_w_cont = sum_w_ent = 0.0

        for t in range(b_start, b_end):
            x, y = rows[t]
            decision, _a_star, p_cal, cost, correct = model.act_and_observe(x, y)
            tot_cost += cost
            tot_brier += (p_cal - float(correct)) ** 2
            n_raw_ok += correct
            if decision != ABSTAIN:
                n_act += 1
                n_act_ok += correct

            if is_modrep:
                sum_w_lin += model.last_w_lin
                sum_w_cont += model.last_w_cont
                sum_w_ent += model.last_w_ent
            else:
                sum_w_lin += 1.0

            if check_state_every_step:
                sz = model.state_size_bytes()
                if sz > p14.STATE_CAP_BYTES:
                    raise RuntimeError(f"{model_name} on {dataset_name} exceeded {p14.STATE_CAP_BYTES}B: {sz}B")
                if sz > peak_b:
                    peak_b = sz

        actual_b = len(model.dump_state())
        if actual_b != model.state_size_bytes():
            raise RuntimeError(
                f"{model_name} on {dataset_name} state_size_bytes()={model.state_size_bytes()} != dump_state()={actual_b}"
            )
        if actual_b > p14.STATE_CAP_BYTES:
            raise RuntimeError(f"{model_name} on {dataset_name} exceeded {p14.STATE_CAP_BYTES}B: {actual_b}B")
        if actual_b > peak_b:
            peak_b = actual_b

        coverage = n_act / block_size
        sel_acc = (n_act_ok / n_act) if n_act > 0 else 1.0
        out.append(
            {
                "dataset": dataset_name,
                "block_id": bi,
                "start_row": start_row_offset + b_start,
                "end_row": start_row_offset + b_end,
                "model": model_name,
                "cost": tot_cost / block_size,
                "coverage": coverage,
                "abstain_rate": 1.0 - coverage,
                "sel_acc": sel_acc,
                "raw_acc": n_raw_ok / block_size,
                "brier": tot_brier / block_size,
                "peak_B": peak_b,
                "w_lin": sum_w_lin / block_size,
                "w_cont": sum_w_cont / block_size,
                "w_ent": sum_w_ent / block_size,
                "ops_total": step_ops * block_size,
            }
        )
    return out
