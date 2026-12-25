"""E016 8 KB 4-Domain Asymmetric Critical-Risk (5x) & Unknown Dynamic SLA (30% <-> 10%) HITL models.

Python 3.12 standard library ONLY (zero third-party dependencies).
Implements strictly causal risk-sensitive, budget-blind, delayed HITL learners under a hard
8,192 B recoverable binary state cap (`b"GG"` v1) across covtype (C=7, d=12), rialto (C=10, d=27),
insects (C=6, d=33), and gasdrift (C=6, d=32):
  - OnlineTempScaler: 8 B exact 1-bit Bernoulli marginal-likelihood & full-feedback multiclass CE
    online diagonal-Newton temperature scaler (`theta, h_theta`) trained unbiasedly on 100% of steps.
  - SingleRiskPI (types 1 & 2): single-timescale linear or joint Quad+RFF12 + integer PosOnly with
    Bayes asymmetric expected-risk action `a_risk* = argmax_a (w_a * p_a)`, 8 B OnlineTempScaler,
    4 B budget-blind PI queue-length dual controller, and 10-slot int16 in-flight `pending_z` queue.
  - GatedRiskPI (type 3): 8 KB 5-expert dimension-aware Fixed-Share Modular Multi-Representation
    learner with Scale-Invariant Key-Presence Gating (`len(keys) >= max(4, d_raw // 2)`), Bayes
    asymmetric risk decision & escalation, 8 B OnlineTempScaler, 4 B budget-blind PI dual controller,
    and 10-slot int16 in-flight `pending_z` queue (worst-case rialto: 7,792 B <= 8,192 B).
    When `gate_enabled=False`, collapses BIT-FOR-BIT to
    `SingleRiskPI(c, d_raw, use_nl=False, lr=1.0, gamma=0.95, lam0=1.0, dim_scaled=True,
                  eta_i=eta_i, use_temp=use_temp, risk_aware=risk_aware, dual_mode=dual_mode)`.
"""

from __future__ import annotations

import math
import struct
from collections import deque
from typing import Any

from genesis import protocol16 as p16
from genesis.multiclass_bandit import (
    _bsm_eval,
    _bsm_upd_bandit,
    _bsm_upd_full_feedback,
)
from genesis.multiclass_bandit_ph import (
    BanditEntitySketchPosOnly,
    _quad_rff_phi,
)
from genesis.multiclass_stream import (
    CausalNormalizer,
    _U8_LOG2_LUT,
    _q_log2_u8,
    make_rff_matrix,
)
from genesis.selective_abstain import ABSTAIN

TYPE_SINGLE_LIN_RISK = 1
TYPE_SINGLE_NL_RISK = 2
TYPE_GATED_MODREP_RISK = 3

DUAL_MODE_PI = "pi"
DUAL_MODE_FIXED_B = "fixed_b"
DUAL_MODE_FIXED_CHOW = "fixed_chow"
DUAL_MODE_PERIODIC = "periodic"
DUAL_MODE_NEVER = "never"

_DUAL_MODE_CODE = {
    DUAL_MODE_PI: 0,
    DUAL_MODE_FIXED_B: 1,
    DUAL_MODE_FIXED_CHOW: 2,
    DUAL_MODE_PERIODIC: 3,
    DUAL_MODE_NEVER: 4,
}

_PENDING_SLOTS = p16.HUMAN_DELAY  # 10 fixed in-flight slots


def _q_i16(v: float, scale: float) -> int:
    q = int(round(v * scale))
    return 32767 if q > 32767 else (-32768 if q < -32768 else q)


def _validate_gg_header(blob: bytes, expected_type: int) -> None:
    if not isinstance(blob, (bytes, bytearray)):
        raise ValueError("state blob must be bytes")
    if len(blob) < 4:
        raise ValueError("state blob truncated before header")
    if len(blob) > p16.STATE_CAP_BYTES:
        raise ValueError(f"state blob {len(blob)} B exceeds {p16.STATE_CAP_BYTES} B cap")
    if blob[:2] != p16.STATE_MAGIC:
        raise ValueError(f"bad state magic: {blob[:2]!r}")
    if blob[2] != p16.STATE_VERSION:
        raise ValueError(f"unsupported state version: {blob[2]}")
    if blob[3] != expected_type:
        raise ValueError(f"unexpected model type {blob[3]}, expected {expected_type}")


def _pack_pending_z(
    pending: deque[tuple[int, list[float]]],
    step_count: int,
    n_classes: int,
) -> tuple[int, list[int], list[int]]:
    n_p = len(pending)
    if n_p > _PENDING_SLOTS:
        raise ValueError(f"pending_z overflow: {n_p} > {_PENDING_SLOTS}")
    deltas: list[int] = []
    zq_flat: list[int] = []
    scale = p16.LOGIT_QUANT_SCALE
    for t_due, z_vec in pending:
        delta = t_due - step_count
        if not (0 <= delta <= _PENDING_SLOTS):
            raise ValueError(f"invalid pending due_delta {delta}")
        deltas.append(delta)
        for v in z_vec:
            zq_flat.append(_q_i16(v, scale))
    for _ in range(_PENDING_SLOTS - n_p):
        deltas.append(0)
        zq_flat.extend([0] * n_classes)
    return n_p, deltas, zq_flat


def _restore_pending_z(
    n_p: int,
    deltas: tuple[int, ...] | list[int],
    zq_flat: tuple[int, ...] | list[int],
    step_count: int,
    n_classes: int,
) -> deque[tuple[int, list[float]]]:
    if not (0 <= n_p <= _PENDING_SLOTS):
        raise ValueError(f"invalid n_pending {n_p}")
    inv_s = 1.0 / p16.LOGIT_QUANT_SCALE
    out: deque[tuple[int, list[float]]] = deque()
    for i in range(n_p):
        delta = int(deltas[i])
        if not (0 <= delta <= _PENDING_SLOTS):
            raise ValueError(f"invalid restored due_delta {delta}")
        zv = [zq_flat[i * n_classes + k] * inv_s for k in range(n_classes)]
        if any((not math.isfinite(v)) or v > 1e-3 or v < -15.0 for v in zv):
            raise ValueError(f"invalid restored pending log-probs: {zv}")
        out.append((step_count + delta, zv))
    for i in range(n_p, _PENDING_SLOTS):
        if deltas[i] != 0 or any(zq_flat[i * n_classes + k] != 0 for k in range(n_classes)):
            raise ValueError("non-zero padding in unused pending_z slot")
    return out


class OnlineTempScaler:
    """8-Byte Exact 1-Bit/Full-Feedback Multiclass Online Temperature Scaler (`theta, h`)."""

    def __init__(
        self,
        gamma: float = p16.TEMP_GAMMA,
        lr: float = p16.TEMP_LR,
        lam: float = p16.TEMP_LAM,
    ) -> None:
        if not (0.0 < gamma <= 1.0) or lr <= 0.0 or lam <= 0.0:
            raise ValueError("invalid OnlineTempScaler parameters")
        self.gamma = gamma
        self.lr = lr
        self.lam = lam
        self._l2_decay = 1.0 - p16.TEMP_L2_RATE * (1.0 - gamma)
        self.reset()

    def reset(self) -> None:
        self.theta = 0.0
        self.h = 0.0

    @staticmethod
    def _log_probs(q: list[float]) -> list[float]:
        eps = p16.PROB_EPS
        one_m = 1.0 - eps
        return [math.log(eps if v < eps else (one_m if v > one_m else v)) for v in q]

    def calibrate(self, q: list[float]) -> tuple[list[float], list[float]]:
        z = self._log_probs(q)
        beta = math.exp(self.theta)
        bz = [beta * v for v in z]
        m = max(bz)
        exps = [math.exp(v - m) for v in bz]
        inv_s = 1.0 / sum(exps)
        return [v * inv_s for v in exps], z

    def update_full(self, z: list[float], y_true: int) -> None:
        beta = math.exp(self.theta)
        bz = [beta * v for v in z]
        m = max(bz)
        exps = [math.exp(v - m) for v in bz]
        inv_s = 1.0 / sum(exps)
        p = [v * inv_s for v in exps]
        zbar = sum(pk * zk for pk, zk in zip(p, z))
        var_z = sum(pk * (zk - zbar) * (zk - zbar) for pk, zk in zip(p, z))
        g_th = beta * (z[y_true] - zbar)
        curv = beta * beta * var_z
        if curv < 1e-4:
            curv = 1e-4
        self.h = self.gamma * self.h + curv
        th = (self.theta + self.lr * g_th / (self.h + self.lam)) * self._l2_decay
        tc = p16.TEMP_THETA_CLIP
        self.theta = tc if th > tc else (-tc if th < -tc else th)

    def update_bandit(self, z: list[float], a: int, rew: int) -> None:
        beta = math.exp(self.theta)
        bz = [beta * v for v in z]
        m = max(bz)
        exps = [math.exp(v - m) for v in bz]
        inv_s = 1.0 / sum(exps)
        p = [v * inv_s for v in exps]
        eps = p16.PROB_EPS
        pa = eps if p[a] < eps else (1.0 - eps if p[a] > 1.0 - eps else p[a])
        zbar = sum(pk * zk for pk, zk in zip(p, z))
        dz = z[a] - zbar
        inv_1mp = 1.0 / (1.0 - pa)
        if inv_1mp > p16.TEMP_INV_1MP_CLIP:
            inv_1mp = p16.TEMP_INV_1MP_CLIP
        g_th = (float(rew) - pa) * inv_1mp * beta * dz
        curv = pa * inv_1mp * (beta * dz) * (beta * dz)
        if curv < 1e-4:
            curv = 1e-4
        self.h = self.gamma * self.h + curv
        th = (self.theta + self.lr * g_th / (self.h + self.lam)) * self._l2_decay
        tc = p16.TEMP_THETA_CLIP
        self.theta = tc if th > tc else (-tc if th < -tc else th)

    def pack_floats(self) -> list[float]:
        return [self.theta, self.h]

    def restore_floats(self, vals: tuple[float, ...] | list[float]) -> None:
        if len(vals) != 2:
            raise ValueError(f"expected 2 temp floats, got {len(vals)}")
        th, h = float(vals[0]), float(vals[1])
        tc = p16.TEMP_THETA_CLIP + 1e-3
        if (not math.isfinite(th)) or abs(th) > tc or (not math.isfinite(h)) or h < 0.0:
            raise ValueError(f"invalid OnlineTempScaler state: theta={th}, h={h}")
        self.theta = max(-p16.TEMP_THETA_CLIP, min(p16.TEMP_THETA_CLIP, th))
        self.h = h


def _decide_from_probs(
    p_cal: list[float],
    cw: tuple[float, ...],
    risk_aware: bool,
    dual_mode: str,
    lam_dual: float,
    k_p: float,
    tokens: float,
    step_count: int,
) -> tuple[int, int, bool]:
    c = len(p_cal)
    if risk_aware:
        a_star = max(range(c), key=lambda k: cw[k] * p_cal[k])
        exp_risk = sum(cw[k] * p_cal[k] for k in range(c)) - cw[a_star] * p_cal[a_star]
    else:
        a_star = max(range(c), key=lambda k: p_cal[k])
        exp_risk = 1.0 - p_cal[a_star]

    if dual_mode == DUAL_MODE_NEVER:
        wants = False
    elif dual_mode == DUAL_MODE_PERIODIC:
        wants = (step_count % p16.PERIODIC_STEP == 0)
    elif dual_mode == DUAL_MODE_FIXED_CHOW:
        wants = exp_risk > p16.COST_ABSTAIN
    elif dual_mode == DUAL_MODE_FIXED_B:
        wants = exp_risk > (p16.COST_ABSTAIN + lam_dual)
    elif dual_mode == DUAL_MODE_PI:
        err_tok = (p16.TOKEN_TARGET - tokens) / p16.TOKEN_TARGET
        lam_eff = lam_dual + k_p * err_tok
        if lam_eff < 0.0:
            lam_eff = 0.0
        wants = exp_risk > (p16.COST_ABSTAIN + lam_eff)
    else:
        raise ValueError(f"unknown dual_mode: {dual_mode!r}")

    decision = ABSTAIN if (wants and tokens >= 1.0) else a_star
    return decision, a_star, wants


def _update_lam_dual(
    lam_dual: float,
    dual_mode: str,
    risk_aware: bool,
    eta_i: float,
    wants: bool,
    tokens_after: float,
) -> float:
    lam_max = p16.DUAL_MAX_RISK if risk_aware else p16.DUAL_MAX_BLIND
    if dual_mode == DUAL_MODE_PI:
        err_tok = (p16.TOKEN_TARGET - tokens_after) / p16.TOKEN_TARGET
        nl = lam_dual + eta_i * err_tok
        return 0.0 if nl < 0.0 else (lam_max if nl > lam_max else nl)
    if dual_mode == DUAL_MODE_FIXED_B:
        eta_fb = p16.FIXED_B_ETA_RATIO * eta_i
        nl = lam_dual + eta_fb * ((1.0 if wants else 0.0) - p16.BUDGET_MEAN)
        return 0.0 if nl < 0.0 else (lam_max if nl > lam_max else nl)
    return lam_dual


class SingleRiskPI:
    """Single-timescale Fisher Softmax with Bayes Risk Decision, 8 B Temp Scaler & 4 B Budget-Blind PI Dual."""

    def __init__(
        self,
        n_classes: int,
        d_raw: int,
        use_nl: bool = False,
        lr: float = 1.0,
        gamma: float = 0.995,
        lam0: float = 1.0,
        dim_scaled: bool = False,
        eta_i: float = 0.014,
        use_temp: bool = True,
        risk_aware: bool = True,
        dual_mode: str = DUAL_MODE_PI,
        n_rff_pairs: int = p16.RFF_NUM_PAIRS,
        rff_scale: float = p16.RFF_SCALE,
        ent_buckets: int = p16.ENTITY_BUCKETS,
        human_delay: int = p16.HUMAN_DELAY,
    ) -> None:
        if n_classes < 2 or d_raw < 1 or lr <= 0.0 or not (0.0 < gamma <= 1.0) or lam0 <= 0.0 or eta_i < 0.0:
            raise ValueError("invalid SingleRiskPI parameters")
        if dual_mode not in _DUAL_MODE_CODE or not (0 <= human_delay <= _PENDING_SLOTS):
            raise ValueError("invalid dual_mode or human_delay")
        self.c = n_classes
        self.d_raw = d_raw
        self.cw = p16.class_miss_weights(n_classes)
        self.use_nl = use_nl
        self.lr = lr
        self.gamma = gamma
        self.lam0 = lam0
        self.dim_scaled = dim_scaled
        self.eta_i = eta_i
        self.k_p = p16.PI_KP_RATIO * eta_i
        self.risk_aware = risk_aware
        self.dual_mode = dual_mode
        self.use_temp = use_temp and dual_mode not in (DUAL_MODE_NEVER, DUAL_MODE_PERIODIC)
        self.human_delay = human_delay
        self.l2_pull = 1.0 - p16.NEWTON_L2_RATE * (1.0 - gamma)

        self.norm = CausalNormalizer(d_raw)
        self.rff_mat = make_rff_matrix(d_raw, n_rff_pairs, rff_scale) if use_nl else ()
        self.sketch = BanditEntitySketchPosOnly(n_classes, d_raw, ent_buckets) if use_nl else None
        self.temp = OnlineTempScaler() if self.use_temp else None
        self.dim_f = (1 + 2 * d_raw + 2 * n_rff_pairs) if use_nl else (1 + d_raw)
        self.dim = self.dim_f + (1 if use_nl else 0)
        self.lam = (lam0 * math.sqrt(self.dim / p16.DIM_REF)) if dim_scaled else lam0

        n_w = n_classes * self.dim
        n_pz = _PENDING_SLOTS * n_classes
        n_t = 2 if self.use_temp else 0
        if use_nl:
            n_sk = ent_buckets * (n_classes + 1)
            n_f = 1 + 1 + n_classes + 2 * d_raw + n_t
            self._packer = struct.Struct(f"<2sBBBBBBII{n_f}f{n_w + n_pz}h{n_w + _PENDING_SLOTS + n_sk}B")
        else:
            n_f = 1 + 2 * d_raw + n_t
            self._packer = struct.Struct(f"<2sBBBBBBII{n_f}f{n_w + n_pz}h{n_w + _PENDING_SLOTS}B")
        if self._packer.size > p16.STATE_CAP_BYTES:
            raise ValueError(f"SingleRiskPI state {self._packer.size}B > {p16.STATE_CAP_BYTES}B")
        self.reset()

    def _flags_byte(self) -> int:
        return (
            (1 if self.dim_scaled else 0)
            | (2 if self.use_temp else 0)
            | (4 if self.risk_aware else 0)
            | (_DUAL_MODE_CODE[self.dual_mode] << 3)
        )

    def reset(self) -> None:
        self.norm.reset()
        if self.sketch is not None:
            self.sketch.reset()
        if self.temp is not None:
            self.temp.reset()
        self.W = [[0.0] * self.dim for _ in range(self.c)]
        self.H = [[0.0] * self.dim for _ in range(self.c)]
        self.lam_dual = 0.0
        self.pending_z: deque[tuple[int, list[float]]] = deque()
        self.step_count = 0

    def _eval(self, x: tuple[float, ...], tokens: float):
        phi_l = self.norm.features(x)
        if self.use_nl:
            phi = _quad_rff_phi(phi_l, self.rff_mat)
            escores, keys = self.sketch.class_scores_and_keys(x)
        else:
            phi = phi_l
            escores, keys = None, None
        phi_sq = [v * v for v in phi]
        _, qs, _ = _bsm_eval(self.W, self.H, phi, phi_sq, self.lam, escores)
        if self.temp is not None:
            p_cal, z_vec = self.temp.calibrate(qs)
        else:
            p_cal = qs
            z_vec = OnlineTempScaler._log_probs(qs)
        decision, a_star, wants = _decide_from_probs(
            p_cal, self.cw, self.risk_aware, self.dual_mode, self.lam_dual, self.k_p, tokens, self.step_count
        )
        return decision, a_star, p_cal, z_vec, wants, qs, phi, phi_sq, escores, keys

    def decide(self, x: tuple[float, ...], tokens: float) -> tuple[int, int, list[float], bool]:
        """Strictly read-only causal decision given x_t and physical token fill."""
        decision, a_star, p_cal, _, wants, _, _, _, _, _ = self._eval(x, tokens)
        return decision, a_star, p_cal, wants

    def observe_delayed_label(self, x_old: tuple[float, ...], y_old: int) -> None:
        if not (0 <= y_old < self.c):
            raise ValueError(f"invalid delayed class {y_old}")
        if not self.pending_z:
            raise ValueError("delayed label arrived with empty pending_z queue")
        t_due, z_old = self.pending_z.popleft()
        if t_due > self.step_count:
            raise ValueError(f"delayed label matured early: due {t_due} > step {self.step_count}")
        if self.temp is not None:
            self.temp.update_full(z_old, y_old)
        _, _, _, _, _, qs, phi, phi_sq, escores, keys = self._eval(x_old, tokens=0.0)
        _bsm_upd_full_feedback(
            self.W, self.H, phi, phi_sq, qs, y_old, self.lr, self.gamma, self.lam, self.l2_pull, escores
        )
        if self.sketch is not None:
            self.sketch.update_full_feedback(keys, y_old)

    def _apply_step(
        self,
        x: tuple[float, ...],
        decision: int,
        a_star: int,
        feedback: int | None,
        wants: bool,
        tokens_after: float,
        z_vec: list[float],
        qs: list[float],
        phi: list[float],
        phi_sq: list[float],
        escores: list[float] | None,
        keys: list[int] | None,
    ) -> None:
        if decision == ABSTAIN:
            if feedback is not None:
                raise ValueError("ABSTAIN step must NOT receive immediate y_t feedback under delay")
            self.pending_z.append((self.step_count + self.human_delay, z_vec))
        else:
            if feedback not in (0, 1):
                raise ValueError(f"invalid binary reward {feedback}")
            if self.temp is not None:
                self.temp.update_bandit(z_vec, decision, feedback)
            _bsm_upd_bandit(
                self.W, self.H, phi, phi_sq, qs, decision, feedback,
                self.lr, self.gamma, self.lam, self.l2_pull, escores,
            )
            if self.sketch is not None:
                self.sketch.update_bandit(keys, decision, feedback)

        self.norm.update(x)
        self.lam_dual = _update_lam_dual(
            self.lam_dual, self.dual_mode, self.risk_aware, self.eta_i, wants, tokens_after
        )
        self.step_count += 1

    def observe_step(
        self,
        x: tuple[float, ...],
        decision: int,
        a_star: int,
        feedback: int | None,
        wants: bool,
        tokens_after: float,
    ) -> None:
        if decision != ABSTAIN and not (0 <= decision < self.c):
            raise ValueError(f"invalid action {decision}")
        _, _, _, z_vec, _, qs, phi, phi_sq, escores, keys = self._eval(x, tokens=tokens_after)
        self._apply_step(x, decision, a_star, feedback, wants, tokens_after, z_vec, qs, phi, phi_sq, escores, keys)

    def step_fused(
        self,
        x: tuple[float, ...],
        y_true: int,
        tokens_before: float,
    ) -> tuple[int, int, list[float], bool, float, int, float]:
        if not (0 <= y_true < self.c):
            raise ValueError(f"invalid class {y_true}")
        decision, a_star, p_cal, z_vec, wants, qs, phi, phi_sq, escores, keys = self._eval(x, tokens_before)
        correct = 1 if a_star == y_true else 0
        if decision == ABSTAIN:
            tokens_after = tokens_before - 1.0
            cost = p16.COST_ABSTAIN
            fb: int | None = None
        else:
            tokens_after = tokens_before
            cost = 0.0 if correct == 1 else self.cw[y_true]
            fb = correct
        self._apply_step(x, decision, a_star, fb, wants, tokens_after, z_vec, qs, phi, phi_sq, escores, keys)
        return decision, a_star, p_cal, wants, cost, correct, tokens_after

    def state_size_bytes(self) -> int:
        return self._packer.size

    def dump_state(self) -> bytes:
        wq = [_q_i16(v, p16.WEIGHT_QUANT_SCALE) for row in self.W for v in row]
        hq = [_q_log2_u8(v) for row in self.H for v in row]
        n_p, deltas, zq_flat = _pack_pending_z(self.pending_z, self.step_count, self.c)
        temp_f = self.temp.pack_floats() if self.temp is not None else []
        if self.use_nl:
            skq = self.sketch.pack_u8()
            return self._packer.pack(
                p16.STATE_MAGIC,
                p16.STATE_VERSION,
                TYPE_SINGLE_NL_RISK,
                self._flags_byte(),
                self.c,
                self.d_raw,
                n_p,
                self.norm.n_seen,
                self.step_count,
                self.lam_dual,
                self.sketch.base_n,
                *self.sketch.base,
                *self.norm.mu,
                *self.norm.var,
                *temp_f,
                *wq,
                *zq_flat,
                *hq,
                *deltas,
                *skq,
            )
        return self._packer.pack(
            p16.STATE_MAGIC,
            p16.STATE_VERSION,
            TYPE_SINGLE_LIN_RISK,
            self._flags_byte(),
            self.c,
            self.d_raw,
            n_p,
            self.norm.n_seen,
            self.step_count,
            self.lam_dual,
            *self.norm.mu,
            *self.norm.var,
            *temp_f,
            *wq,
            *zq_flat,
            *hq,
            *deltas,
        )

    def restore_state(self, blob: bytes) -> None:
        exp_type = TYPE_SINGLE_NL_RISK if self.use_nl else TYPE_SINGLE_LIN_RISK
        _validate_gg_header(blob, exp_type)
        if len(blob) != self._packer.size:
            raise ValueError(f"expected {self._packer.size}B, got {len(blob)}B")
        vals = self._packer.unpack(blob)
        flags, c, d_raw, n_p, n_seen, step_count = vals[3], vals[4], vals[5], vals[6], vals[7], vals[8]
        if flags != self._flags_byte() or c != self.c or d_raw != self.d_raw:
            raise ValueError("SingleRiskPI header mismatch")
        pos = 9
        lam_dual = float(vals[pos])
        pos += 1
        lam_max = p16.DUAL_MAX_RISK if self.risk_aware else p16.DUAL_MAX_BLIND
        if (not math.isfinite(lam_dual)) or not (-1e-6 <= lam_dual <= lam_max + 1e-6):
            raise ValueError(f"invalid lam_dual {lam_dual}")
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
        tmp_temp = None
        if self.use_temp:
            tf = vals[pos : pos + 2]
            pos += 2
            tmp_temp = OnlineTempScaler()
            tmp_temp.restore_floats(tf)
        n_w = c * self.dim
        n_pz = _PENDING_SLOTS * c
        wq = vals[pos : pos + n_w]
        pos += n_w
        zq_flat = vals[pos : pos + n_pz]
        pos += n_pz
        hq = vals[pos : pos + n_w]
        pos += n_w
        deltas = vals[pos : pos + _PENDING_SLOTS]
        pos += _PENDING_SLOTS
        tmp_pend = _restore_pending_z(n_p, deltas, zq_flat, step_count, c)

        inv_w = 1.0 / p16.WEIGHT_QUANT_SCALE
        wc = p16.WEIGHT_CLIP + 1e-3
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
        if self.use_temp:
            self.temp = tmp_temp
        self.lam_dual = max(0.0, min(lam_max, lam_dual))
        self.pending_z = tmp_pend
        self.step_count = step_count


class GatedRiskPI:
    """8 KB 5-Expert Dimension-Aware Asymmetric-Risk & Budget-Blind PI Dual HITL Learner (`b"GG"` v1).

    Worst-case binary state (rialto C=10, d=27): exact 7,792 B <= 8,192 B (400 B headroom).
    When `gate_enabled=False`, collapses BIT-FOR-BIT to
    `SingleRiskPI(c, d_raw, use_nl=False, lr=lr_lin, gamma=gamma_lf, lam0=1.0, dim_scaled=True,
                  eta_i=eta_i, use_temp=use_temp, risk_aware=risk_aware, dual_mode=dual_mode)`.
    """

    def __init__(
        self,
        n_classes: int,
        d_raw: int,
        lr_nl: float = 1.0,
        lam0_nl: float = 2.0,
        eta_i: float = 0.014,
        use_temp: bool = True,
        risk_aware: bool = True,
        dual_mode: str = DUAL_MODE_PI,
        use_cont: bool = True,
        use_ent: bool = True,
        ent_key_min: int | None = None,
        gate_enabled: bool = True,
        full_oracle: bool = False,
        lr_lin: float = p16.MB_LR_LIN_FAST,
        gamma_lf: float = p16.MB_GAMMA_LIN_FAST,
        lr_lin_slow: float = p16.MB_LR_LIN_SLOW,
        gamma_ls: float = p16.MB_GAMMA_LIN_SLOW,
        gamma_cf: float = p16.MB_GAMMA_CF,
        gamma_cs: float = p16.MB_GAMMA_CS,
        alpha_share: float = p16.MB_ALPHA_SHARE,
        n_rff_pairs: int = p16.RFF_NUM_PAIRS,
        rff_scale: float = p16.RFF_SCALE,
        ent_buckets: int = p16.ENTITY_BUCKETS,
        human_delay: int = p16.HUMAN_DELAY,
    ) -> None:
        if n_classes < 2 or d_raw < 1 or lr_nl <= 0.0 or lam0_nl <= 0.0 or eta_i < 0.0:
            raise ValueError("invalid GatedRiskPI hyperparameters")
        if dual_mode not in _DUAL_MODE_CODE or not (0 <= human_delay <= _PENDING_SLOTS):
            raise ValueError("invalid dual_mode or human_delay")

        self.c = n_classes
        self.d_raw = d_raw
        self.cw = p16.class_miss_weights(n_classes)
        self.gate_enabled = gate_enabled
        self.use_cont = use_cont and gate_enabled
        self.use_ent = use_ent and gate_enabled
        self.ent_key_min = p16.ent_key_min(d_raw) if ent_key_min is None else int(ent_key_min)
        self.risk_aware = risk_aware
        self.dual_mode = dual_mode
        self.full_oracle = full_oracle
        self.use_temp = use_temp and dual_mode not in (DUAL_MODE_NEVER, DUAL_MODE_PERIODIC)
        self.eta_i = eta_i
        self.k_p = p16.PI_KP_RATIO * eta_i
        self.alpha_share = alpha_share
        self.human_delay = human_delay

        self.lr_lf = lr_lin
        self.gamma_lf = gamma_lf
        self.l2_lf = 1.0 - p16.NEWTON_L2_RATE * (1.0 - gamma_lf)
        self.lr_ls = lr_lin_slow
        self.gamma_ls = gamma_ls
        self.l2_ls = 1.0 - p16.NEWTON_L2_RATE * (1.0 - gamma_ls)
        self.lr_cf = lr_nl
        self.gamma_cf = gamma_cf
        self.l2_cf = 1.0 - p16.NEWTON_L2_RATE * (1.0 - gamma_cf)
        self.lr_cs = p16.MB_LR_CS_RATIO * lr_nl
        self.gamma_cs = gamma_cs
        self.l2_cs = 1.0 - p16.NEWTON_L2_RATE * (1.0 - gamma_cs)
        self.lr_ent = p16.MB_LR_ENT
        self.gamma_ent = p16.MB_GAMMA_ENT
        self.l2_ent = 1.0 - p16.NEWTON_L2_RATE * (1.0 - p16.MB_GAMMA_ENT)

        self.dim_l = 1 + d_raw
        self.dim_c = 1 + 2 * d_raw + 2 * n_rff_pairs
        self.dim_e = self.dim_l + 1

        self.lam_lf = p16.MB_LAM0_LIN_FAST * math.sqrt(self.dim_l / p16.DIM_REF)
        self.lam_ls = p16.MB_LAM0_LIN_SLOW * (self.dim_l / p16.DIM_REF)
        self.lam_cf = lam0_nl * math.sqrt(self.dim_c / p16.DIM_REF)
        self.lam_cs = lam0_nl * (self.dim_c / p16.DIM_REF)
        self.lam_ent = p16.MB_LAM0_ENT * math.sqrt(self.dim_e / p16.DIM_REF)

        self.norm = CausalNormalizer(d_raw)
        self.rff_mat = make_rff_matrix(d_raw, n_rff_pairs, rff_scale) if self.use_cont else ()
        self.sketch = BanditEntitySketchPosOnly(n_classes, d_raw, ent_buckets) if self.use_ent else None
        self.temp = OnlineTempScaler() if self.use_temp else None

        self.n_exp = 1 if not gate_enabled else (2 + (2 if self.use_cont else 0) + (1 if self.use_ent else 0))

        n_t = 2 if self.use_temp else 0
        n_pz = _PENDING_SLOTS * n_classes
        if not gate_enabled:
            n_w = n_classes * self.dim_l
            n_f = 1 + 2 * d_raw + n_t
            self._packer = struct.Struct(f"<2sBBBBBBII{n_f}f{n_w + n_pz}h{n_w + _PENDING_SLOTS}B")
        else:
            n_wl = n_classes * self.dim_l
            n_wc = n_classes * self.dim_c
            n_we = n_classes * self.dim_e
            n_f = 1 + 2 * d_raw + self.n_exp + n_t + ((1 + n_classes) if self.use_ent else 0)
            n_h_i16 = 2 * n_wl + (2 * n_wc if self.use_cont else 0) + (n_we if self.use_ent else 0) + n_pz
            n_b_u8 = (
                2 * n_wl
                + (2 * n_wc if self.use_cont else 0)
                + (n_we if self.use_ent else 0)
                + _PENDING_SLOTS
                + (ent_buckets * (n_classes + 1) if self.use_ent else 0)
            )
            self._packer = struct.Struct(f"<2sBBBBBBII{n_f}f{n_h_i16}h{n_b_u8}B")

        if self._packer.size > p16.STATE_CAP_BYTES:
            raise ValueError(f"GatedRiskPI state {self._packer.size}B > {p16.STATE_CAP_BYTES}B")
        self.reset()

    def _flags_byte(self) -> int:
        if not self.gate_enabled:
            return (
                1
                | (2 if self.use_temp else 0)
                | (4 if self.risk_aware else 0)
                | (_DUAL_MODE_CODE[self.dual_mode] << 3)
            )
        return (
            1
            | (2 if self.use_cont else 0)
            | (4 if self.use_ent else 0)
            | (8 if self.use_temp else 0)
            | (16 if self.risk_aware else 0)
            | (_DUAL_MODE_CODE[self.dual_mode] << 5)
        )

    def reset(self) -> None:
        self.norm.reset()
        if self.sketch is not None:
            self.sketch.reset()
        if self.temp is not None:
            self.temp.reset()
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
        self.lam_dual = 0.0
        self.pending_z: deque[tuple[int, list[float]]] = deque()
        self.step_count = 0
        self.last_w_lin = 1.0
        self.last_w_cont = 0.0
        self.last_w_ent = 0.0

    def _eval_all(self, x: tuple[float, ...], tokens: float):
        phi_l = self.norm.features(x)
        phi_lsq = [v * v for v in phi_l]
        _, q_lf, _ = _bsm_eval(self.W_lf, self.H_lf, phi_l, phi_lsq, self.lam_lf)
        if not self.gate_enabled:
            if self.temp is not None:
                p_cal, z_vec = self.temp.calibrate(q_lf)
            else:
                p_cal = q_lf
                z_vec = OnlineTempScaler._log_probs(q_lf)
            decision, a_star, wants = _decide_from_probs(
                p_cal, self.cw, self.risk_aware, self.dual_mode, self.lam_dual, self.k_p, tokens, self.step_count
            )
            return decision, a_star, p_cal, z_vec, wants, [q_lf], [1.0], [True], phi_l, phi_lsq, None, None, None, None

        _, q_ls, _ = _bsm_eval(self.W_ls, self.H_ls, phi_l, phi_lsq, self.lam_ls)
        qlist: list[list[float] | None] = [q_lf, q_ls]
        active_mask: list[bool] = [True, True]
        phi_c = phi_csq = None
        if self.use_cont:
            phi_c = _quad_rff_phi(phi_l, self.rff_mat)
            phi_csq = [v * v for v in phi_c]
            _, q_cf, _ = _bsm_eval(self.W_cf, self.H_cf, phi_c, phi_csq, self.lam_cf)
            _, q_cs, _ = _bsm_eval(self.W_cs, self.H_cs, phi_c, phi_csq, self.lam_cs)
            qlist.extend([q_cf, q_cs])
            active_mask.extend([True, True])

        escores = keys = None
        if self.use_ent:
            escores, keys = self.sketch.class_scores_and_keys(x)
            if len(keys) >= self.ent_key_min:
                _, q_es, _ = _bsm_eval(self.W_es, self.H_es, phi_l, phi_lsq, self.lam_ent, escores)
                qlist.append(q_es)
                active_mask.append(True)
            else:
                qlist.append(None)
                active_mask.append(False)

        ws = self.weights
        w_sum = sum(w for w, act in zip(ws, active_mask) if act)
        if w_sum <= 1e-12:
            n_act = sum(1 for a in active_mask if a)
            eff_w = [(1.0 / n_act if a else 0.0) for a in active_mask]
        else:
            inv_ws = 1.0 / w_sum
            eff_w = [(w * inv_ws if a else 0.0) for w, a in zip(ws, active_mask)]

        qmix = [0.0] * self.c
        for w, qv in zip(eff_w, qlist):
            if w > 0.0 and qv is not None:
                for k in range(self.c):
                    qmix[k] += w * qv[k]

        if self.temp is not None:
            p_cal, z_vec = self.temp.calibrate(qmix)
        else:
            p_cal = qmix
            z_vec = OnlineTempScaler._log_probs(qmix)

        decision, a_star, wants = _decide_from_probs(
            p_cal, self.cw, self.risk_aware, self.dual_mode, self.lam_dual, self.k_p, tokens, self.step_count
        )
        return decision, a_star, p_cal, z_vec, wants, qlist, eff_w, active_mask, phi_l, phi_lsq, phi_c, phi_csq, escores, keys

    def decide(self, x: tuple[float, ...], tokens: float) -> tuple[int, int, list[float], bool]:
        decision, a_star, p_cal, _, wants, _, _, _, _, _, _, _, _, _ = self._eval_all(x, tokens)
        return decision, a_star, p_cal, wants

    def _update_experts_and_gate(
        self,
        mode: str,
        fb: int,
        a_taken: int,
        qlist: list[list[float] | None],
        active_mask: list[bool],
        phi_l: list[float],
        phi_lsq: list[float],
        phi_c: list[float] | None,
        phi_csq: list[float] | None,
        escores: list[float] | None,
        keys: list[int] | None,
    ) -> None:
        if not self.gate_enabled:
            if mode == "full":
                _bsm_upd_full_feedback(
                    self.W_lf, self.H_lf, phi_l, phi_lsq, qlist[0], fb,
                    self.lr_lf, self.gamma_lf, self.lam_lf, self.l2_lf,
                )
            else:
                _bsm_upd_bandit(
                    self.W_lf, self.H_lf, phi_l, phi_lsq, qlist[0], a_taken, fb,
                    self.lr_lf, self.gamma_lf, self.lam_lf, self.l2_lf,
                )
            return

        active_idxs = [i for i, a in enumerate(active_mask) if a]
        inact_mass = sum(self.weights[i] for i in range(self.n_exp) if not active_mask[i])
        act_mass = max(1e-12, 1.0 - inact_mass)
        inv_act = 1.0 / act_mass
        log_posts: list[tuple[int, float]] = []
        max_lp = -1e18
        eps = p16.PROB_EPS
        one_m = 1.0 - eps
        for i in active_idxs:
            qv = qlist[i]
            if mode == "full":
                pv = qv[fb]
                p_ev = eps if pv < eps else (one_m if pv > one_m else pv)
            else:
                qa = qv[a_taken]
                qa = eps if qa < eps else (one_m if qa > one_m else qa)
                p_ev = qa if fb == 1 else (1.0 - qa)
            rel_w = self.weights[i] * inv_act
            lp = math.log(1e-12 if rel_w < 1e-12 else rel_w) + math.log(p_ev)
            log_posts.append((i, lp))
            if lp > max_lp:
                max_lp = lp
        exps = [(i, math.exp(lp - max_lp)) for i, lp in log_posts]
        inv_z = 1.0 / sum(v for _, v in exps)
        n_a = len(active_idxs)
        one_ma = 1.0 - self.alpha_share
        share = self.alpha_share / n_a
        for i, ev in exps:
            self.weights[i] = act_mass * (one_ma * (ev * inv_z) + share)
        wtot = sum(self.weights)
        if wtot > 0.0:
            inv_wt = 1.0 / wtot
            self.weights = [w * inv_wt for w in self.weights]

        if mode == "full":
            _bsm_upd_full_feedback(self.W_lf, self.H_lf, phi_l, phi_lsq, qlist[0], fb, self.lr_lf, self.gamma_lf, self.lam_lf, self.l2_lf)
            _bsm_upd_full_feedback(self.W_ls, self.H_ls, phi_l, phi_lsq, qlist[1], fb, self.lr_ls, self.gamma_ls, self.lam_ls, self.l2_ls)
            idx = 2
            if self.use_cont:
                _bsm_upd_full_feedback(self.W_cf, self.H_cf, phi_c, phi_csq, qlist[idx], fb, self.lr_cf, self.gamma_cf, self.lam_cf, self.l2_cf)
                _bsm_upd_full_feedback(self.W_cs, self.H_cs, phi_c, phi_csq, qlist[idx + 1], fb, self.lr_cs, self.gamma_cs, self.lam_cs, self.l2_cs)
                idx += 2
            if self.use_ent and active_mask[idx]:
                _bsm_upd_full_feedback(self.W_es, self.H_es, phi_l, phi_lsq, qlist[idx], fb, self.lr_ent, self.gamma_ent, self.lam_ent, self.l2_ent, escores)
                self.sketch.update_full_feedback(keys, fb)
        else:
            _bsm_upd_bandit(self.W_lf, self.H_lf, phi_l, phi_lsq, qlist[0], a_taken, fb, self.lr_lf, self.gamma_lf, self.lam_lf, self.l2_lf)
            _bsm_upd_bandit(self.W_ls, self.H_ls, phi_l, phi_lsq, qlist[1], a_taken, fb, self.lr_ls, self.gamma_ls, self.lam_ls, self.l2_ls)
            idx = 2
            if self.use_cont:
                _bsm_upd_bandit(self.W_cf, self.H_cf, phi_c, phi_csq, qlist[idx], a_taken, fb, self.lr_cf, self.gamma_cf, self.lam_cf, self.l2_cf)
                _bsm_upd_bandit(self.W_cs, self.H_cs, phi_c, phi_csq, qlist[idx + 1], a_taken, fb, self.lr_cs, self.gamma_cs, self.lam_cs, self.l2_cs)
                idx += 2
            if self.use_ent and active_mask[idx]:
                _bsm_upd_bandit(self.W_es, self.H_es, phi_l, phi_lsq, qlist[idx], a_taken, fb, self.lr_ent, self.gamma_ent, self.lam_ent, self.l2_ent, escores)
                self.sketch.update_bandit(keys, a_taken, fb)

    def observe_delayed_label(self, x_old: tuple[float, ...], y_old: int) -> None:
        if not (0 <= y_old < self.c):
            raise ValueError(f"invalid delayed class {y_old}")
        if not self.pending_z:
            raise ValueError("delayed label arrived with empty pending_z queue")
        t_due, z_old = self.pending_z.popleft()
        if t_due > self.step_count:
            raise ValueError(f"delayed label matured early: due {t_due} > step {self.step_count}")
        if self.temp is not None:
            self.temp.update_full(z_old, y_old)
        _, _, _, _, _, qlist, _, active_mask, phi_l, phi_lsq, phi_c, phi_csq, escores, keys = self._eval_all(
            x_old, tokens=0.0
        )
        self._update_experts_and_gate(
            "full", y_old, ABSTAIN, qlist, active_mask, phi_l, phi_lsq, phi_c, phi_csq, escores, keys
        )

    def _record_effective_weights(self, eff_w: list[float]) -> None:
        if not self.gate_enabled:
            self.last_w_lin = 1.0
            self.last_w_cont = 0.0
            self.last_w_ent = 0.0
            return
        self.last_w_lin = eff_w[0] + eff_w[1]
        idx = 2
        if self.use_cont:
            self.last_w_cont = eff_w[idx] + eff_w[idx + 1]
            idx += 2
        else:
            self.last_w_cont = 0.0
        self.last_w_ent = eff_w[idx] if self.use_ent else 0.0

    def _apply_step(
        self,
        x: tuple[float, ...],
        decision: int,
        a_star: int,
        feedback: int | None,
        wants: bool,
        tokens_after: float,
        z_vec: list[float],
        qlist: list[list[float] | None],
        eff_w: list[float],
        active_mask: list[bool],
        phi_l: list[float],
        phi_lsq: list[float],
        phi_c: list[float] | None,
        phi_csq: list[float] | None,
        escores: list[float] | None,
        keys: list[int] | None,
    ) -> None:
        self._record_effective_weights(eff_w)
        if decision == ABSTAIN:
            if feedback is not None:
                raise ValueError("ABSTAIN step must NOT receive immediate y_t feedback under delay")
            self.pending_z.append((self.step_count + self.human_delay, z_vec))
        else:
            if self.full_oracle:
                if feedback is None or not (0 <= feedback < self.c):
                    raise ValueError(f"invalid full_oracle class {feedback}")
                if self.temp is not None:
                    self.temp.update_full(z_vec, feedback)
                self._update_experts_and_gate(
                    "full", feedback, decision, qlist, active_mask, phi_l, phi_lsq, phi_c, phi_csq, escores, keys
                )
            else:
                if feedback not in (0, 1):
                    raise ValueError(f"invalid binary reward {feedback}")
                if self.temp is not None:
                    self.temp.update_bandit(z_vec, decision, feedback)
                self._update_experts_and_gate(
                    "bandit", feedback, decision, qlist, active_mask, phi_l, phi_lsq, phi_c, phi_csq, escores, keys
                )

        self.norm.update(x)
        self.lam_dual = _update_lam_dual(
            self.lam_dual, self.dual_mode, self.risk_aware, self.eta_i, wants, tokens_after
        )
        self.step_count += 1

    def observe_step(
        self,
        x: tuple[float, ...],
        decision: int,
        a_star: int,
        feedback: int | None,
        wants: bool,
        tokens_after: float,
    ) -> None:
        if decision != ABSTAIN and not (0 <= decision < self.c):
            raise ValueError(f"invalid action {decision}")
        _, _, _, z_vec, _, qlist, eff_w, active_mask, phi_l, phi_lsq, phi_c, phi_csq, escores, keys = self._eval_all(
            x, tokens=tokens_after
        )
        self._apply_step(
            x, decision, a_star, feedback, wants, tokens_after, z_vec,
            qlist, eff_w, active_mask, phi_l, phi_lsq, phi_c, phi_csq, escores, keys,
        )

    def step_fused(
        self,
        x: tuple[float, ...],
        y_true: int,
        tokens_before: float,
    ) -> tuple[int, int, list[float], bool, float, int, float]:
        if not (0 <= y_true < self.c):
            raise ValueError(f"invalid class {y_true}")
        decision, a_star, p_cal, z_vec, wants, qlist, eff_w, active_mask, phi_l, phi_lsq, phi_c, phi_csq, escores, keys = self._eval_all(
            x, tokens_before
        )
        correct = 1 if a_star == y_true else 0
        if decision == ABSTAIN:
            tokens_after = tokens_before - 1.0
            cost = p16.COST_ABSTAIN
            fb: int | None = None
        else:
            tokens_after = tokens_before
            cost = 0.0 if correct == 1 else self.cw[y_true]
            fb = y_true if self.full_oracle else correct
        self._apply_step(
            x, decision, a_star, fb, wants, tokens_after, z_vec,
            qlist, eff_w, active_mask, phi_l, phi_lsq, phi_c, phi_csq, escores, keys,
        )
        return decision, a_star, p_cal, wants, cost, correct, tokens_after

    def state_size_bytes(self) -> int:
        return self._packer.size

    def dump_state(self) -> bytes:
        n_p, deltas, zq_flat = _pack_pending_z(self.pending_z, self.step_count, self.c)
        temp_f = self.temp.pack_floats() if self.temp is not None else []
        if not self.gate_enabled:
            wq = [_q_i16(v, p16.WEIGHT_QUANT_SCALE) for row in self.W_lf for v in row]
            hq = [_q_log2_u8(v) for row in self.H_lf for v in row]
            return self._packer.pack(
                p16.STATE_MAGIC,
                p16.STATE_VERSION,
                TYPE_GATED_MODREP_RISK,
                self._flags_byte(),
                self.c,
                self.d_raw,
                n_p,
                self.norm.n_seen,
                self.step_count,
                self.lam_dual,
                *self.norm.mu,
                *self.norm.var,
                *temp_f,
                *wq,
                *zq_flat,
                *hq,
                *deltas,
            )

        floats: list[float] = [self.lam_dual] + list(self.norm.mu) + list(self.norm.var) + list(self.weights) + temp_f
        if self.use_ent:
            floats.append(self.sketch.base_n)
            floats.extend(self.sketch.base)

        i16s: list[int] = []
        u8s: list[int] = []
        ws = p16.WEIGHT_QUANT_SCALE
        for W, H in ((self.W_lf, self.H_lf), (self.W_ls, self.H_ls)):
            i16s.extend(_q_i16(v, ws) for row in W for v in row)
            u8s.extend(_q_log2_u8(v) for row in H for v in row)
        if self.use_cont:
            for W, H in ((self.W_cf, self.H_cf), (self.W_cs, self.H_cs)):
                i16s.extend(_q_i16(v, ws) for row in W for v in row)
                u8s.extend(_q_log2_u8(v) for row in H for v in row)
        if self.use_ent:
            i16s.extend(_q_i16(v, ws) for row in self.W_es for v in row)
            u8s.extend(_q_log2_u8(v) for row in self.H_es for v in row)
        i16s.extend(zq_flat)
        u8s.extend(deltas)
        if self.use_ent:
            u8s.extend(self.sketch.pack_u8())

        return self._packer.pack(
            p16.STATE_MAGIC,
            p16.STATE_VERSION,
            TYPE_GATED_MODREP_RISK,
            self._flags_byte(),
            self.c,
            self.d_raw,
            n_p,
            self.norm.n_seen,
            self.step_count,
            *floats,
            *i16s,
            *u8s,
        )

    def restore_state(self, blob: bytes) -> None:
        _validate_gg_header(blob, TYPE_GATED_MODREP_RISK)
        if len(blob) != self._packer.size:
            raise ValueError(f"expected {self._packer.size}B, got {len(blob)}B")
        vals = self._packer.unpack(blob)
        flags, c, d_raw, n_p, n_seen, step_count = vals[3], vals[4], vals[5], vals[6], vals[7], vals[8]
        if flags != self._flags_byte() or c != self.c or d_raw != self.d_raw:
            raise ValueError("GatedRiskPI header mismatch")

        pos = 9
        lam_dual = float(vals[pos])
        pos += 1
        lam_max = p16.DUAL_MAX_RISK if self.risk_aware else p16.DUAL_MAX_BLIND
        if (not math.isfinite(lam_dual)) or not (-1e-6 <= lam_dual <= lam_max + 1e-6):
            raise ValueError(f"invalid lam_dual {lam_dual}")
        mu = list(vals[pos : pos + d_raw])
        pos += d_raw
        var = list(vals[pos : pos + d_raw])
        pos += d_raw
        if any((not math.isfinite(v)) for v in mu + var) or any(v < 0.0 for v in var):
            raise ValueError("invalid normalizer state")

        inv_w = 1.0 / p16.WEIGHT_QUANT_SCALE
        wc = p16.WEIGHT_CLIP + 1e-3

        def _unq_w(seq, rows, dim):
            out = []
            for k in range(rows):
                rw = [q * inv_w for q in seq[k * dim : (k + 1) * dim]]
                if any(abs(v) > wc for v in rw):
                    raise ValueError("weight out of bounds")
                out.append(rw)
            return out

        def _unq_h(seq, rows, dim):
            return [[_U8_LOG2_LUT[q] for q in seq[k * dim : (k + 1) * dim]] for k in range(rows)]

        n_pz = _PENDING_SLOTS * c
        if not self.gate_enabled:
            tmp_temp = None
            if self.use_temp:
                tf = vals[pos : pos + 2]
                pos += 2
                tmp_temp = OnlineTempScaler()
                tmp_temp.restore_floats(tf)
            n_w = c * self.dim_l
            W_lf = _unq_w(vals[pos : pos + n_w], c, self.dim_l)
            pos += n_w
            zq_flat = vals[pos : pos + n_pz]
            pos += n_pz
            H_lf = _unq_h(vals[pos : pos + n_w], c, self.dim_l)
            pos += n_w
            deltas = vals[pos : pos + _PENDING_SLOTS]
            tmp_pend = _restore_pending_z(n_p, deltas, zq_flat, step_count, c)
            self.norm.n_seen = n_seen
            self.norm.mu = mu
            self.norm.var = var
            self.W_lf = W_lf
            self.H_lf = H_lf
            if self.use_temp:
                self.temp = tmp_temp
            self.lam_dual = max(0.0, min(lam_max, lam_dual))
            self.pending_z = tmp_pend
            self.step_count = step_count
            return

        ws = list(vals[pos : pos + self.n_exp])
        pos += self.n_exp
        if any((not math.isfinite(w)) or w < 0.0 for w in ws) or abs(sum(ws) - 1.0) > 1e-3:
            raise ValueError(f"invalid gate weights: {ws}")
        ws_sum = sum(ws)
        ws = [w / ws_sum for w in ws]

        tmp_temp = None
        if self.use_temp:
            tf = vals[pos : pos + 2]
            pos += 2
            tmp_temp = OnlineTempScaler()
            tmp_temp.restore_floats(tf)

        base_n = 0.0
        base_vec: list[float] = []
        if self.use_ent:
            base_n = float(vals[pos])
            pos += 1
            base_vec = list(vals[pos : pos + c])
            pos += c

        n_wl = c * self.dim_l
        n_wc = c * self.dim_c
        n_we = c * self.dim_e

        W_lf = _unq_w(vals[pos : pos + n_wl], c, self.dim_l)
        pos += n_wl
        W_ls = _unq_w(vals[pos : pos + n_wl], c, self.dim_l)
        pos += n_wl
        W_cf = self.W_cf
        W_cs = self.W_cs
        if self.use_cont:
            W_cf = _unq_w(vals[pos : pos + n_wc], c, self.dim_c)
            pos += n_wc
            W_cs = _unq_w(vals[pos : pos + n_wc], c, self.dim_c)
            pos += n_wc
        W_es = self.W_es
        if self.use_ent:
            W_es = _unq_w(vals[pos : pos + n_we], c, self.dim_e)
            pos += n_we

        zq_flat = vals[pos : pos + n_pz]
        pos += n_pz

        H_lf = _unq_h(vals[pos : pos + n_wl], c, self.dim_l)
        pos += n_wl
        H_ls = _unq_h(vals[pos : pos + n_wl], c, self.dim_l)
        pos += n_wl
        H_cf = self.H_cf
        H_cs = self.H_cs
        if self.use_cont:
            H_cf = _unq_h(vals[pos : pos + n_wc], c, self.dim_c)
            pos += n_wc
            H_cs = _unq_h(vals[pos : pos + n_wc], c, self.dim_c)
            pos += n_wc
        H_es = self.H_es
        if self.use_ent:
            H_es = _unq_h(vals[pos : pos + n_we], c, self.dim_e)
            pos += n_we

        deltas = vals[pos : pos + _PENDING_SLOTS]
        pos += _PENDING_SLOTS
        tmp_pend = _restore_pending_z(n_p, deltas, zq_flat, step_count, c)

        tmp_sk = None
        if self.use_ent:
            skq = vals[pos:]
            tmp_sk = BanditEntitySketchPosOnly(c, d_raw, self.sketch.m, self.sketch.gamma, self.sketch.prior_m)
            tmp_sk.restore_u8(skq, base_n, base_vec, step_count)

        self.norm.n_seen = n_seen
        self.norm.mu = mu
        self.norm.var = var
        self.weights = ws
        self.W_lf, self.H_lf = W_lf, H_lf
        self.W_ls, self.H_ls = W_ls, H_ls
        if self.use_cont:
            self.W_cf, self.H_cf = W_cf, H_cf
            self.W_cs, self.H_cs = W_cs, H_cs
        if self.use_ent:
            self.W_es, self.H_es = W_es, H_es
            self.sketch = tmp_sk
        if self.use_temp:
            self.temp = tmp_temp
        self.lam_dual = max(0.0, min(lam_max, lam_dual))
        self.pending_z = tmp_pend
        self.step_count = step_count


def approx_ops_per_step(model_name: str, c: int, d_raw: int) -> int:
    dim_l = 1 + d_raw
    dim_c = 1 + 2 * d_raw + 2 * p16.RFF_NUM_PAIRS
    dim_e = dim_l + 1
    if model_name in ("lin_risk_pi", "gated_off"):
        return 14 * c * dim_l + 60
    if model_name == "gated_lin_risk_pi":
        return 28 * c * dim_l + 100
    if model_name in ("nl_risk_pi_shared", "nl_risk_pi_per_stream"):
        return 14 * c * (dim_c + 1) + 24 * d_raw + 110
    if model_name == "gated_nocont":
        return 28 * c * dim_l + 14 * c * dim_e + 140
    if model_name == "gated_noent":
        return 28 * c * dim_l + 28 * c * dim_c + 24 * d_raw + 140
    return 28 * c * dim_l + 28 * c * dim_c + 14 * c * dim_e + 24 * d_raw + 180


def run_e016_stream_cost(
    model: SingleRiskPI | GatedRiskPI,
    rows: tuple[tuple[tuple[float, ...], int], ...],
    token_init: float = p16.TOKEN_INIT,
    token_cap: float = p16.TOKEN_CAP,
    human_delay: int = p16.HUMAN_DELAY,
) -> float:
    """Fast exact DEV evaluation returning mean asymmetric-risk cost under dynamic 30% <-> 10% SLA + D=10."""
    tokens = token_init
    env_queue: deque[tuple[int, tuple[float, ...], int]] = deque()
    tot_cost = 0.0
    for t, (x, y) in enumerate(rows):
        while env_queue and env_queue[0][0] <= t:
            _, x_old, y_old = env_queue.popleft()
            model.observe_delayed_label(x_old, y_old)
        tokens = min(token_cap, tokens + p16.sla_rate(t))
        decision, _a_star, _p_cal, _wants, cost, _ok, tokens = model.step_fused(x, y, tokens)
        if decision == ABSTAIN:
            env_queue.append((t + human_delay, x, y))
        tot_cost += cost
    return tot_cost / len(rows)


def run_e016_blocks(
    model: SingleRiskPI | GatedRiskPI,
    model_name: str,
    dataset_name: str,
    rows: tuple[tuple[tuple[float, ...], int], ...],
    start_row_offset: int,
    block_size: int = 400,
    check_state_every_step: bool = True,
    token_init: float = p16.TOKEN_INIT,
    token_cap: float = p16.TOKEN_CAP,
    human_delay: int = p16.HUMAN_DELAY,
) -> list[dict[str, Any]]:
    """Run one model sequentially under 5x asymmetric risk, unknown 30% <-> 10% SLA shifts, and D=10 delay."""
    n = len(rows)
    if n % block_size != 0:
        raise ValueError(f"rows {n} not divisible by block_size {block_size}")
    n_blocks = n // block_size
    spec = p16.DATASET_MAP[dataset_name]
    ops_per_step = approx_ops_per_step(model_name, spec.n_classes, spec.d_raw)
    c0, c1 = p16.critical_classes(spec.n_classes)

    tokens = token_init
    env_queue: deque[tuple[int, tuple[float, ...], int]] = deque()
    out: list[dict[str, Any]] = []
    t_global = 0

    for b in range(n_blocks):
        i0 = b * block_size
        i1 = i0 + block_size
        sla_shift = 1 if p16.sla_rate(t_global) > 0.20 else 0
        cost_sum = 0.0
        n_abst = 0
        n_act = 0
        n_act_ok = 0
        n_starved = 0
        n_crit_tot = 0
        n_crit_miss = 0
        mll_sum = 0.0
        lam_sum = 0.0
        w_lin_sum = 0.0
        w_cont_sum = 0.0
        w_ent_sum = 0.0
        peak_b = 0

        for x, y in rows[i0:i1]:
            while env_queue and env_queue[0][0] <= t_global:
                _, x_old, y_old = env_queue.popleft()
                model.observe_delayed_label(x_old, y_old)

            tokens = min(token_cap, tokens + p16.sla_rate(t_global))
            can_abst = tokens >= 1.0
            decision, _a_star, p_cal, wants, cost, correct, tokens = model.step_fused(x, y, tokens)
            is_crit = (y == c0 or y == c1)
            if is_crit:
                n_crit_tot += 1
            if decision == ABSTAIN:
                n_abst += 1
                env_queue.append((t_global + human_delay, x, y))
            else:
                if wants and not can_abst:
                    n_starved += 1
                n_act += 1
                n_act_ok += correct
                if correct == 0 and is_crit:
                    n_crit_miss += 1
            cost_sum += cost
            py = p_cal[y]
            mll_sum -= math.log(p16.PROB_EPS if py < p16.PROB_EPS else py)
            lam_sum += model.lam_dual
            if isinstance(model, GatedRiskPI):
                w_lin_sum += model.last_w_lin
                w_cont_sum += model.last_w_cont
                w_ent_sum += model.last_w_ent
            else:
                w_lin_sum += 1.0

            if check_state_every_step:
                sb = model.state_size_bytes()
                if sb > p16.STATE_CAP_BYTES:
                    raise RuntimeError(f"{model_name} exceeded 8KB cap: {sb}B")
                if sb > peak_b:
                    peak_b = sb
            t_global += 1

        if not check_state_every_step:
            peak_b = model.state_size_bytes()
        sel_acc = (n_act_ok / n_act) if n_act > 0 else 1.0
        out.append(
            {
                "dataset": dataset_name,
                "block_id": b,
                "start_row": start_row_offset + i0,
                "end_row": start_row_offset + i1,
                "sla_high": sla_shift,
                "model": model_name,
                "cost": cost_sum / block_size,
                "coverage": n_act / block_size,
                "abstain_rate": n_abst / block_size,
                "starved_rate": n_starved / block_size,
                "sel_acc": sel_acc,
                "n_crit_tot": n_crit_tot,
                "n_crit_miss": n_crit_miss,
                "mll": mll_sum / block_size,
                "mean_lam": lam_sum / block_size,
                "peak_B": peak_b,
                "w_lin": w_lin_sum / block_size,
                "w_cont": w_cont_sum / block_size,
                "w_ent": w_ent_sum / block_size,
                "ops_total": ops_per_step * block_size,
            }
        )
    return out
