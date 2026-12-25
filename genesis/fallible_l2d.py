"""E017 8 KB 4-Domain Online Learning-to-Defer to a Non-Stationary Fallible Human Reviewer.

Python 3.12 standard library ONLY (zero third-party dependencies).
Implements strictly causal fallible-human L2D & EM anti-poisoning learners under a hard
8,192 B recoverable binary state cap (`b"GH"` v1) across covtype (C=7, d=12), rialto (C=10, d=27),
insects (C=6, d=33), and gasdrift (C=6, d=32):
  - SelfVerifiedHumanMonitor (18 B): reality-verified discounted-Newton MLE of unknown time-varying
    human error rate `eta_t`, using temperate audit prior `beta_audit = min(1.0, beta)` with
    residual-surprise shrinkage (`eps_audit = 0.08`) and single dispatch-reset recovery probes.
  - OnlineTempScalerEM (8 B): exact 1-bit Bernoulli marginal-likelihood & forward-channel EM
    multiclass online temperature scaler (`theta, h`).
  - SingleL2D (types 1 & 2): single-timescale linear or joint Quad+RFF12 + PosOnly EntitySketch
    with full 18 B monitor, Bayes fallible deferral, forward-channel EM anti-poisoning, 8 B temp
    scaler, 4 B budget-blind PI dual controller, and 10-slot int16 `pending_z` queue.
  - GatedL2D (type 3): 8 KB 5-expert dimension-aware Fixed-Share Modular Multi-Representation
    learner with Scale-Invariant Key-Presence Gating (`len(keys) >= max(4, d_raw // 2)`), 18 B
    SelfVerifiedHumanMonitor, Bayes fallible deferral, forward-channel EM anti-poisoning, 8 B temp
    scaler, 4 B PI dual controller, and 10-slot int16 `pending_z` queue (worst-case rialto:
    7,810 B <= 8,192 B). When `gate_enabled=False`, collapses BIT-FOR-BIT to
    `SingleL2D(c, d_raw, use_nl=False, lr=lr_lin, gamma=gamma_lf, lam0=1.0, dim_scaled=True, ...)`.
"""

from __future__ import annotations

import math
import struct
from collections import deque
from typing import Any

from genesis import protocol17 as p17
from genesis.multiclass_bandit import _bsm_eval, _bsm_upd_bandit
from genesis.multiclass_bandit_ph import BanditEntitySketchPosOnly, _quad_rff_phi
from genesis.multiclass_stream import (
    CausalNormalizer,
    _U8_LOG2_LUT,
    _q_log2_u8,
    make_rff_matrix,
)
from genesis.selective_abstain import ABSTAIN

TYPE_SINGLE_LIN_L2D = 1
TYPE_SINGLE_NL_L2D = 2
TYPE_GATED_L2D = 3

DUAL_MODE_PI = "pi"
DUAL_MODE_FIXED_CHOW = "fixed_chow"
DUAL_MODE_PERIODIC = "periodic"
DUAL_MODE_NEVER = "never"

_DUAL_MODE_CODE = {
    DUAL_MODE_PI: 0,
    DUAL_MODE_FIXED_CHOW: 1,
    DUAL_MODE_PERIODIC: 2,
    DUAL_MODE_NEVER: 3,
}

_PENDING_SLOTS = p17.HUMAN_DELAY  # 10 in-flight tickets max


def _q_i16(v: float, scale: float) -> int:
    q = int(round(v * scale))
    return -32767 if q < -32767 else (32767 if q > 32767 else q)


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
    scale = p17.LOGIT_QUANT_SCALE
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
    inv_s = 1.0 / p17.LOGIT_QUANT_SCALE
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


def _softmax_scaled(z: list[float], beta: float) -> list[float]:
    bz = [beta * v for v in z]
    m = max(bz)
    exps = [math.exp(v - m) for v in bz]
    inv_s = 1.0 / sum(exps)
    return [v * inv_s for v in exps]


def _bsm_upd_soft_target(
    W: list[list[float]],
    H: list[list[float]],
    phi: list[float],
    phi_sq: list[float],
    probs: list[float],
    q_target: list[float],
    lr: float,
    gamma: float,
    lam: float,
    l2_pull: float,
    escores: list[float] | None = None,
) -> None:
    """Exact Forward-Channel EM soft-target diagonal-Newton update for multiclass softmax."""
    c = len(W)
    dim = len(phi)
    wclip = p17.WEIGHT_CLIP
    for k in range(c):
        pk = probs[k]
        g = q_target[k] - pk
        hs = pk * (1.0 - pk)
        if hs < 1e-4:
            hs = 1e-4
        wk = W[k]
        hk = H[k]
        for j in range(dim):
            hj = gamma * hk[j] + hs * phi_sq[j]
            hk[j] = hj
            nv = (wk[j] + lr * g * phi[j] / (lam + hj)) * l2_pull
            wk[j] = wclip if nv > wclip else (-wclip if nv < -wclip else nv)
        if escores is not None:
            ev = escores[k]
            hj = gamma * hk[dim] + hs * ev * ev
            hk[dim] = hj
            nv = (wk[dim] + lr * g * ev / (lam + hj)) * l2_pull
            wk[dim] = wclip if nv > wclip else (-wclip if nv < -wclip else nv)


def _em_posterior(p_prior: list[float], y_tilde: int, eta_em: float) -> list[float]:
    """Exact Bayes posterior P(y = k | y_tilde, p_prior, eta_em) under symmetric noise channel."""
    c = len(p_prior)
    if eta_em <= 1e-9:
        return [1.0 if k == y_tilde else 0.0 for k in range(c)]
    inv_cm1 = 1.0 / (c - 1)
    keep = 1.0 - eta_em
    flip = eta_em * inv_cm1
    unnorm = [p_prior[k] * (keep if k == y_tilde else flip) for k in range(c)]
    tot = sum(unnorm)
    if tot <= 1e-18:
        return [1.0 if k == y_tilde else 0.0 for k in range(c)]
    inv_t = 1.0 / tot
    return [v * inv_t for v in unnorm]


class SelfVerifiedHumanMonitor:
    """18-Byte Self-Verified Discounted-Newton MLE of unknown time-varying human error rate `eta_t`."""

    def __init__(
        self,
        eta_init: float = p17.MON_ETA_INIT,
        gamma: float = p17.MON_GAMMA,
        h_prior: float = p17.MON_H_PRIOR,
        eps_audit: float = p17.MON_EPS_AUDIT,
        probe_gap: int = p17.MON_PROBE_GAP,
    ) -> None:
        if (
            not (p17.MON_ETA_MIN <= eta_init <= p17.MON_ETA_MAX)
            or not (0.0 < gamma <= 1.0)
            or h_prior <= 0.0
            or not (0.0 <= eps_audit < 1.0)
            or probe_gap < 0
        ):
            raise ValueError("invalid SelfVerifiedHumanMonitor parameters")
        self.eta_init = eta_init
        self.gamma = gamma
        self.h_prior = h_prior
        self.eps_audit = eps_audit
        self.probe_gap = probe_gap
        self.reset()

    def reset(self) -> None:
        self.eta = self.eta_init
        self.h = self.h_prior
        self.acc_ema = 0.50
        self.n_aut = 0
        self.since_audit = 0

    def observe_reality(self, rew: int) -> None:
        self.n_aut += 1
        a = max(p17.MON_ACC_EMA_FLOOR, 1.0 / self.n_aut)
        self.acc_ema = (1.0 - a) * self.acc_ema + a * float(rew)

    def mark_dispatched(self) -> None:
        self.since_audit = 0

    def step_tick(self) -> None:
        if self.since_audit < 65535:
            self.since_audit += 1

    def should_probe(self, w_bar: float, p_best: float, tokens: float) -> bool:
        return (
            self.probe_gap > 0
            and self.since_audit >= self.probe_gap
            and self.eta > p17.MON_PROBE_ETA_MIN
            and w_bar < p17.MON_PROBE_WBAR_MAX
            and p_best >= p17.MON_PROBE_P_MIN
            and tokens >= p17.MON_PROBE_TOK_MIN
        )

    def update(self, p_audit: list[float], y_tilde: int) -> None:
        if self.n_aut < p17.MON_MIN_AUT or self.acc_ema < p17.MON_MIN_ACC:
            return
        c = len(p_audit)
        eps = self.eps_audit
        py = (1.0 - eps) * p_audit[y_tilde] + eps / c
        py = 1e-4 if py < 1e-4 else (1.0 - 1e-4 if py > 1.0 - 1e-4 else py)
        delta = (1.0 - py) / (c - 1) - py
        lik = py + self.eta * delta
        if lik < 1e-4:
            lik = 1e-4
        g = delta / lik
        curv = g * g
        self.h = self.gamma * self.h + (1.0 - self.gamma) * self.h_prior + curv
        denom = self.h if self.h > self.h_prior else self.h_prior
        step = g / denom
        sc = p17.MON_STEP_CLIP
        if step > sc:
            step = sc
        elif step < -sc:
            step = -sc
        ne = self.eta + step
        self.eta = p17.MON_ETA_MIN if ne < p17.MON_ETA_MIN else (p17.MON_ETA_MAX if ne > p17.MON_ETA_MAX else ne)

    def pack_fields(self) -> tuple[int, int, list[float]]:
        return self.n_aut, self.since_audit, [self.eta, self.h, self.acc_ema]

    def restore_fields(self, n_aut: int, since_audit: int, vals: tuple[float, ...] | list[float]) -> None:
        if len(vals) != 3:
            raise ValueError(f"expected 3 monitor floats, got {len(vals)}")
        eta, h, acc = float(vals[0]), float(vals[1]), float(vals[2])
        if n_aut < 0 or not (0 <= since_audit <= 65535):
            raise ValueError(f"invalid monitor ints: n_aut={n_aut}, since_audit={since_audit}")
        if (
            (not math.isfinite(eta))
            or not (p17.MON_ETA_MIN - 1e-4 <= eta <= p17.MON_ETA_MAX + 1e-4)
            or (not math.isfinite(h))
            or h < 0.0
            or (not math.isfinite(acc))
            or not (-1e-4 <= acc <= 1.0 + 1e-4)
        ):
            raise ValueError(f"invalid monitor floats: eta={eta}, h={h}, acc={acc}")
        self.n_aut = int(n_aut)
        self.since_audit = int(since_audit)
        self.eta = max(p17.MON_ETA_MIN, min(p17.MON_ETA_MAX, eta))
        self.h = h
        self.acc_ema = max(0.0, min(1.0, acc))


class OnlineTempScalerEM:
    """8-Byte Exact 1-Bit / Forward-Channel EM Multiclass Online Temperature Scaler (`theta, h`)."""

    def __init__(
        self,
        gamma: float = p17.TEMP_GAMMA,
        lr: float = p17.TEMP_LR,
        lam: float = p17.TEMP_LAM,
    ) -> None:
        if not (0.0 < gamma <= 1.0) or lr <= 0.0 or lam <= 0.0:
            raise ValueError("invalid OnlineTempScalerEM parameters")
        self.gamma = gamma
        self.lr = lr
        self.lam = lam
        self._l2_decay = 1.0 - p17.TEMP_L2_RATE * (1.0 - gamma)
        self.reset()

    def reset(self) -> None:
        self.theta = 0.0
        self.h = 0.0

    @staticmethod
    def _log_probs(q: list[float]) -> list[float]:
        eps = p17.PROB_EPS
        one_m = 1.0 - eps
        return [math.log(eps if v < eps else (one_m if v > one_m else v)) for v in q]

    def calibrate(self, q: list[float]) -> tuple[list[float], list[float]]:
        z = self._log_probs(q)
        return _softmax_scaled(z, math.exp(self.theta)), z

    def update_bandit(self, z: list[float], a: int, rew: int) -> None:
        beta = math.exp(self.theta)
        p = _softmax_scaled(z, beta)
        eps = p17.PROB_EPS
        pa = eps if p[a] < eps else (1.0 - eps if p[a] > 1.0 - eps else p[a])
        zbar = sum(pk * zk for pk, zk in zip(p, z))
        dz = z[a] - zbar
        inv_1mp = 1.0 / (1.0 - pa)
        if inv_1mp > p17.TEMP_INV_1MP_CLIP:
            inv_1mp = p17.TEMP_INV_1MP_CLIP
        g_th = (float(rew) - pa) * inv_1mp * beta * dz
        curv = pa * inv_1mp * (beta * dz) * (beta * dz)
        if curv < 1e-4:
            curv = 1e-4
        self.h = self.gamma * self.h + curv
        th = (self.theta + self.lr * g_th / (self.h + self.lam)) * self._l2_decay
        tc = p17.TEMP_THETA_CLIP
        self.theta = tc if th > tc else (-tc if th < -tc else th)

    def update_human_em(self, z_old: list[float], p_saved: list[float], q_saved: list[float]) -> None:
        beta = math.exp(self.theta)
        zbar = sum(pk * zk for pk, zk in zip(p_saved, z_old))
        z_tgt = sum(qk * zk for qk, zk in zip(q_saved, z_old))
        var_z = sum(pk * (zk - zbar) * (zk - zbar) for pk, zk in zip(p_saved, z_old))
        g_th = beta * (z_tgt - zbar)
        curv = beta * beta * var_z
        if curv < 1e-4:
            curv = 1e-4
        self.h = self.gamma * self.h + curv
        th = (self.theta + self.lr * g_th / (self.h + self.lam)) * self._l2_decay
        tc = p17.TEMP_THETA_CLIP
        self.theta = tc if th > tc else (-tc if th < -tc else th)

    def pack_floats(self) -> list[float]:
        return [self.theta, self.h]

    def restore_floats(self, vals: tuple[float, ...] | list[float]) -> None:
        if len(vals) != 2:
            raise ValueError(f"expected 2 temp floats, got {len(vals)}")
        th, h = float(vals[0]), float(vals[1])
        tc = p17.TEMP_THETA_CLIP + 1e-3
        if (not math.isfinite(th)) or abs(th) > tc or (not math.isfinite(h)) or h < 0.0:
            raise ValueError(f"invalid OnlineTempScalerEM state: theta={th}, h={h}")
        self.theta = max(-p17.TEMP_THETA_CLIP, min(p17.TEMP_THETA_CLIP, th))
        self.h = h


def _decide_l2d(
    p_cal: list[float],
    cw: tuple[float, ...],
    risk_aware: bool,
    use_defer_eta: bool,
    eta_use: float,
    dual_mode: str,
    lam_dual: float,
    k_p: float,
    tokens: float,
    step_count: int,
    monitor: SelfVerifiedHumanMonitor,
    allow_probe: bool,
) -> tuple[int, int, bool]:
    c = len(p_cal)
    if risk_aware:
        a_star = 0
        best_wp = -1.0
        w_bar = 0.0
        for k in range(c):
            wp = cw[k] * p_cal[k]
            w_bar += wp
            if wp > best_wp:
                best_wp = wp
                a_star = k
        r_auto = w_bar - best_wp
    else:
        a_star = max(range(c), key=lambda k: p_cal[k])
        w_bar = 1.0
        r_auto = 1.0 - p_cal[a_star]

    r_human = p17.COST_REVIEW + ((eta_use * w_bar) if use_defer_eta else 0.0)
    defer_gain = r_auto - r_human

    if dual_mode == DUAL_MODE_NEVER:
        wants = False
    elif dual_mode == DUAL_MODE_PERIODIC:
        wants = (step_count % p17.PERIODIC_STEP == 0)
    elif dual_mode == DUAL_MODE_FIXED_CHOW:
        wants = defer_gain > 0.0
    elif dual_mode == DUAL_MODE_PI:
        err_tok = (p17.TOKEN_TARGET - tokens) / p17.TOKEN_TARGET
        lam_eff = lam_dual + k_p * err_tok
        if lam_eff < 0.0:
            lam_eff = 0.0
        wants = defer_gain > lam_eff
        if (not wants) and allow_probe and monitor.should_probe(w_bar, p_cal[a_star], tokens):
            wants = True
    else:
        raise ValueError(f"unknown dual_mode: {dual_mode!r}")

    decision = ABSTAIN if (wants and tokens >= 1.0) else a_star
    return decision, a_star, wants


def _update_lam_pi(lam_dual: float, dual_mode: str, eta_i: float, tokens_after: float) -> float:
    if dual_mode != DUAL_MODE_PI:
        return lam_dual
    err_tok = (p17.TOKEN_TARGET - tokens_after) / p17.TOKEN_TARGET
    nl = lam_dual + eta_i * err_tok
    return 0.0 if nl < 0.0 else (p17.DUAL_MAX_RISK if nl > p17.DUAL_MAX_RISK else nl)


class SingleL2D:
    """Single-timescale Fisher Softmax with 18 B Self-Verified Human Monitor, Bayes Fallible L2D & EM."""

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
        use_defer_eta: bool = True,
        use_denoise_em: bool = True,
        fixed_eta: float | None = None,
        dual_mode: str = DUAL_MODE_PI,
        probe_gap: int = p17.MON_PROBE_GAP,
        n_rff_pairs: int = p17.RFF_NUM_PAIRS,
        rff_scale: float = p17.RFF_SCALE,
        ent_buckets: int = p17.ENTITY_BUCKETS,
        human_delay: int = p17.HUMAN_DELAY,
    ) -> None:
        if n_classes < 2 or d_raw < 1 or lr <= 0.0 or not (0.0 < gamma <= 1.0) or lam0 <= 0.0 or eta_i < 0.0:
            raise ValueError("invalid SingleL2D parameters")
        if dual_mode not in _DUAL_MODE_CODE or not (0 <= human_delay <= _PENDING_SLOTS):
            raise ValueError("invalid dual_mode or human_delay")
        if fixed_eta is not None and not (0.0 <= fixed_eta <= p17.MON_ETA_MAX):
            raise ValueError("invalid fixed_eta")

        self.c = n_classes
        self.d_raw = d_raw
        self.cw = p17.class_miss_weights(n_classes)
        self.use_nl = use_nl
        self.lr = lr
        self.gamma = gamma
        self.lam0 = lam0
        self.dim_scaled = dim_scaled
        self.eta_i = eta_i
        self.k_p = p17.PI_KP_RATIO * eta_i
        self.risk_aware = risk_aware
        self.use_defer_eta = use_defer_eta
        self.use_denoise_em = use_denoise_em
        self.fixed_eta = fixed_eta
        self.dual_mode = dual_mode
        self.use_temp = use_temp and dual_mode not in (DUAL_MODE_NEVER, DUAL_MODE_PERIODIC)
        self.human_delay = human_delay
        self.l2_pull = 1.0 - p17.NEWTON_L2_RATE * (1.0 - gamma)
        self.ent_key_min = p17.ent_key_min(d_raw)

        self.norm = CausalNormalizer(d_raw)
        self.rff_mat = make_rff_matrix(d_raw, n_rff_pairs, rff_scale) if use_nl else ()
        self.sketch = BanditEntitySketchPosOnly(n_classes, d_raw, ent_buckets) if use_nl else None
        self.temp = OnlineTempScalerEM() if self.use_temp else None
        self.monitor = SelfVerifiedHumanMonitor(probe_gap=probe_gap)

        self.dim_f = (1 + 2 * d_raw + 2 * n_rff_pairs) if use_nl else (1 + d_raw)
        self.dim = self.dim_f + (1 if use_nl else 0)
        self.lam = (lam0 * math.sqrt(self.dim / p17.DIM_REF)) if dim_scaled else lam0

        n_w = n_classes * self.dim
        n_pz = _PENDING_SLOTS * n_classes
        n_t = 2 if self.use_temp else 0
        # 1 (lam_dual) + 3 (monitor floats) + 2*d_raw (norm) + n_t (+ sketch base if use_nl)
        if use_nl:
            n_sk = ent_buckets * (n_classes + 1)
            n_f = 1 + 3 + 1 + n_classes + 2 * d_raw + n_t
            self._packer = struct.Struct(f"<2sBBBBBBIIIH{n_f}f{n_w + n_pz}h{n_w + _PENDING_SLOTS + n_sk}B")
        else:
            n_f = 1 + 3 + 2 * d_raw + n_t
            self._packer = struct.Struct(f"<2sBBBBBBIIIH{n_f}f{n_w + n_pz}h{n_w + _PENDING_SLOTS}B")
        if self._packer.size > p17.STATE_CAP_BYTES:
            raise ValueError(f"SingleL2D state {self._packer.size}B > {p17.STATE_CAP_BYTES}B")
        self.reset()

    def _flags_byte(self) -> int:
        return (
            (1 if self.dim_scaled else 0)
            | (2 if self.use_temp else 0)
            | (4 if self.use_defer_eta else 0)
            | (8 if self.use_denoise_em else 0)
            | (16 if self.fixed_eta is not None else 0)
            | (32 if self.risk_aware else 0)
            | (_DUAL_MODE_CODE[self.dual_mode] << 6)
        )

    def current_eta(self) -> float:
        return self.monitor.eta if self.fixed_eta is None else self.fixed_eta

    def reset(self) -> None:
        self.norm.reset()
        if self.sketch is not None:
            self.sketch.reset()
        if self.temp is not None:
            self.temp.reset()
        self.monitor.reset()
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
            use_ent_now = len(keys) >= self.ent_key_min
            es_use = escores if use_ent_now else [0.0] * self.c
        else:
            phi = phi_l
            es_use, keys, use_ent_now = None, None, False
        phi_sq = [v * v for v in phi]
        _, qs, _ = _bsm_eval(self.W, self.H, phi, phi_sq, self.lam, es_use)
        if self.temp is not None:
            p_cal, z_vec = self.temp.calibrate(qs)
        else:
            p_cal = qs
            z_vec = OnlineTempScalerEM._log_probs(qs)
        allow_probe = (self.fixed_eta is None) and self.use_defer_eta
        decision, a_star, wants = _decide_l2d(
            p_cal,
            self.cw,
            self.risk_aware,
            self.use_defer_eta,
            self.current_eta(),
            self.dual_mode,
            self.lam_dual,
            self.k_p,
            tokens,
            self.step_count,
            self.monitor,
            allow_probe,
        )
        return decision, a_star, p_cal, z_vec, wants, qs, phi, phi_sq, es_use, keys, use_ent_now

    def decide(self, x: tuple[float, ...], tokens: float) -> tuple[int, int, list[float], bool]:
        decision, a_star, p_cal, _, wants, _, _, _, _, _, _ = self._eval(x, tokens)
        return decision, a_star, p_cal, wants

    def observe_delayed_human(self, x_old: tuple[float, ...], y_tilde: int, is_clean_oracle: bool = False) -> None:
        if not (0 <= y_tilde < self.c):
            raise ValueError(f"invalid delayed human class {y_tilde}")
        if not self.pending_z:
            raise ValueError("delayed human label arrived with empty pending_z queue")
        t_due, z_old = self.pending_z.popleft()
        if t_due > self.step_count:
            raise ValueError(f"delayed label matured early: due {t_due} > step {self.step_count}")

        beta_cal = math.exp(self.temp.theta) if self.temp is not None else 1.0
        beta_aud = 1.0 if beta_cal > 1.0 else beta_cal
        p_audit = _softmax_scaled(z_old, beta_aud)
        p_saved = _softmax_scaled(z_old, beta_cal)

        if self.fixed_eta is None and not is_clean_oracle:
            self.monitor.update(p_audit, y_tilde)

        eta_em = 0.0 if (is_clean_oracle or not self.use_denoise_em) else self.current_eta()
        _, _, p_cur, _, _, qs, phi, phi_sq, es_use, keys, use_ent_now = self._eval(x_old, tokens=0.0)
        q_target = _em_posterior(p_cur, y_tilde, eta_em)
        q_saved = _em_posterior(p_saved, y_tilde, eta_em)

        if self.temp is not None:
            self.temp.update_human_em(z_old, p_saved, q_saved)

        _bsm_upd_soft_target(
            self.W, self.H, phi, phi_sq, qs, q_target, self.lr, self.gamma, self.lam, self.l2_pull, es_use
        )
        if self.sketch is not None and use_ent_now and q_target[y_tilde] >= p17.SKETCH_CLEAN_POST_MIN:
            self.sketch.update_full_feedback(keys, y_tilde)

    def _apply_step(
        self,
        x: tuple[float, ...],
        decision: int,
        feedback: int | None,
        tokens_after: float,
        z_vec: list[float],
        qs: list[float],
        phi: list[float],
        phi_sq: list[float],
        es_use: list[float] | None,
        keys: list[int] | None,
        use_ent_now: bool,
    ) -> None:
        self.lam_dual = _update_lam_pi(self.lam_dual, self.dual_mode, self.eta_i, tokens_after)
        self.norm.update(x)
        if decision == ABSTAIN:
            self.monitor.mark_dispatched()
            if self.human_delay == 0:
                if feedback is None:
                    raise ValueError("human_delay=0 requires immediate human label")
                self.pending_z.append((self.step_count, z_vec))
                self.observe_delayed_human(x, feedback)
            else:
                self.pending_z.append((self.step_count + self.human_delay, z_vec))
        else:
            if feedback not in (0, 1):
                raise ValueError(f"acted step requires 1-bit feedback in (0, 1), got {feedback}")
            self.monitor.step_tick()
            self.monitor.observe_reality(feedback)
            if self.temp is not None:
                self.temp.update_bandit(z_vec, decision, feedback)
            _bsm_upd_bandit(
                self.W, self.H, phi, phi_sq, qs, decision, feedback, self.lr, self.gamma, self.lam, self.l2_pull, es_use
            )
            if self.sketch is not None and use_ent_now:
                self.sketch.update_bandit(keys, decision, feedback)
        self.step_count += 1

    def update(
        self,
        x: tuple[float, ...],
        decision: int,
        feedback: int | None,
        tokens_before: float,
        tokens_after: float,
    ) -> None:
        _, _, _, z_vec, _, qs, phi, phi_sq, es_use, keys, use_ent_now = self._eval(x, tokens_before)
        self._apply_step(x, decision, feedback, tokens_after, z_vec, qs, phi, phi_sq, es_use, keys, use_ent_now)

    def decide_and_update(
        self,
        x: tuple[float, ...],
        tokens_before: float,
        y_true: int,
        y_human: int,
    ) -> tuple[int, int, list[float], bool, float]:
        decision, a_star, p_cal, z_vec, wants, qs, phi, phi_sq, es_use, keys, use_ent_now = self._eval(x, tokens_before)
        if decision == ABSTAIN:
            tokens_after = tokens_before - 1.0
            fb = y_human if self.human_delay == 0 else None
        else:
            tokens_after = tokens_before
            fb = 1 if decision == y_true else 0
        self._apply_step(x, decision, fb, tokens_after, z_vec, qs, phi, phi_sq, es_use, keys, use_ent_now)
        return decision, a_star, p_cal, wants, tokens_after

    def state_size_bytes(self) -> int:
        return self._packer.size

    def serialize_state(self) -> bytes:
        n_p, deltas, zq_flat = _pack_pending_z(self.pending_z, self.step_count, self.c)
        n_aut, since_aud, m_floats = self.monitor.pack_fields()
        wq: list[int] = []
        hq: list[int] = []
        wscale = p17.WEIGHT_QUANT_SCALE
        for k in range(self.c):
            for j in range(self.dim):
                wq.append(_q_i16(self.W[k][j], wscale))
                hq.append(_q_log2_u8(self.H[k][j]))
        floats: list[float] = [self.lam_dual] + m_floats
        if self.use_nl:
            sk_u8 = self.sketch.pack_u8()
            floats.append(self.sketch.base_n)
            floats.extend(self.sketch.base)
        else:
            sk_u8 = []
        floats.extend(self.norm.mu)
        floats.extend(self.norm.var)
        if self.temp is not None:
            floats.extend(self.temp.pack_floats())
        mtype = TYPE_SINGLE_NL_L2D if self.use_nl else TYPE_SINGLE_LIN_L2D
        return self._packer.pack(
            p17.STATE_MAGIC,
            p17.STATE_VERSION,
            mtype,
            self._flags_byte(),
            self.c,
            self.d_raw,
            n_p,
            self.norm.n_seen,
            self.step_count,
            n_aut,
            since_aud,
            *floats,
            *wq,
            *zq_flat,
            *hq,
            *deltas,
            *sk_u8,
        )

    def restore_state(self, blob: bytes) -> None:
        if len(blob) != self._packer.size or len(blob) > p17.STATE_CAP_BYTES:
            raise ValueError(f"invalid SingleL2D state size: {len(blob)} != {self._packer.size}")
        expected_type = TYPE_SINGLE_NL_L2D if self.use_nl else TYPE_SINGLE_LIN_L2D
        if blob[:2] != p17.STATE_MAGIC or blob[2] != p17.STATE_VERSION or blob[3] != expected_type:
            raise ValueError("invalid SingleL2D state header")
        vals = self._packer.unpack(blob)
        flags, c, d_raw, n_p, n_seen, step_count, n_aut, since_aud = (
            vals[3], vals[4], vals[5], vals[6], vals[7], vals[8], vals[9], vals[10]
        )
        if flags != self._flags_byte() or c != self.c or d_raw != self.d_raw:
            raise ValueError("SingleL2D header mismatch")
        pos = 11
        lam_dual = float(vals[pos])
        pos += 1
        if (not math.isfinite(lam_dual)) or not (-1e-6 <= lam_dual <= p17.DUAL_MAX_RISK + 1e-6):
            raise ValueError(f"invalid lam_dual {lam_dual}")
        tmp_mon = SelfVerifiedHumanMonitor(probe_gap=self.monitor.probe_gap)
        tmp_mon.restore_fields(n_aut, since_aud, vals[pos : pos + 3])
        pos += 3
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
            tmp_temp = OnlineTempScalerEM()
            tmp_temp.restore_floats(vals[pos : pos + 2])
            pos += 2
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

        inv_w = 1.0 / p17.WEIGHT_QUANT_SCALE
        wc = p17.WEIGHT_CLIP + 1e-3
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
        self.monitor = tmp_mon
        self.lam_dual = max(0.0, min(p17.DUAL_MAX_RISK, lam_dual))
        self.pending_z = tmp_pend
        self.step_count = step_count


class GatedL2D:
    """8 KB 5-Expert Dimension-Aware Fallible-Human Learning-to-Defer & EM Anti-Poisoning Learner (`b"GH"` v1).

    Worst-case binary state (rialto C=10, d=27): exact 7,810 B <= 8,192 B (382 B headroom).
    When `gate_enabled=False`, collapses BIT-FOR-BIT to
    `SingleL2D(c, d_raw, use_nl=False, lr=lr_lin, gamma=gamma_lf, lam0=1.0, dim_scaled=True,
               eta_i=eta_i, use_temp=use_temp, risk_aware=risk_aware, use_defer_eta=use_defer_eta,
               use_denoise_em=use_denoise_em, fixed_eta=fixed_eta, dual_mode=dual_mode, probe_gap=probe_gap)`.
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
        use_defer_eta: bool = True,
        use_denoise_em: bool = True,
        fixed_eta: float | None = None,
        dual_mode: str = DUAL_MODE_PI,
        probe_gap: int = p17.MON_PROBE_GAP,
        use_cont: bool = True,
        use_ent: bool = True,
        ent_key_min: int | None = None,
        gate_enabled: bool = True,
        clean_oracle: bool = False,
        lr_lin: float = p17.MB_LR_LIN_FAST,
        gamma_lf: float = p17.MB_GAMMA_LIN_FAST,
        lr_lin_slow: float = p17.MB_LR_LIN_SLOW,
        gamma_ls: float = p17.MB_GAMMA_LIN_SLOW,
        gamma_cf: float = p17.MB_GAMMA_CF,
        gamma_cs: float = p17.MB_GAMMA_CS,
        alpha_share: float = p17.MB_ALPHA_SHARE,
        n_rff_pairs: int = p17.RFF_NUM_PAIRS,
        rff_scale: float = p17.RFF_SCALE,
        ent_buckets: int = p17.ENTITY_BUCKETS,
        human_delay: int = p17.HUMAN_DELAY,
    ) -> None:
        if n_classes < 2 or d_raw < 1 or lr_nl <= 0.0 or lam0_nl <= 0.0 or eta_i < 0.0:
            raise ValueError("invalid GatedL2D hyperparameters")
        if dual_mode not in _DUAL_MODE_CODE or not (0 <= human_delay <= _PENDING_SLOTS):
            raise ValueError("invalid dual_mode or human_delay")
        if fixed_eta is not None and not (0.0 <= fixed_eta <= p17.MON_ETA_MAX):
            raise ValueError("invalid fixed_eta")

        self.c = n_classes
        self.d_raw = d_raw
        self.cw = p17.class_miss_weights(n_classes)
        self.gate_enabled = gate_enabled
        self.use_cont = use_cont and gate_enabled
        self.use_ent = use_ent and gate_enabled
        self.ent_key_min = p17.ent_key_min(d_raw) if ent_key_min is None else int(ent_key_min)
        self.risk_aware = risk_aware
        self.use_defer_eta = use_defer_eta
        self.use_denoise_em = use_denoise_em
        self.fixed_eta = fixed_eta
        self.dual_mode = dual_mode
        self.clean_oracle = clean_oracle
        self.use_temp = use_temp and dual_mode not in (DUAL_MODE_NEVER, DUAL_MODE_PERIODIC)
        self.eta_i = eta_i
        self.k_p = p17.PI_KP_RATIO * eta_i
        self.alpha_share = alpha_share
        self.human_delay = human_delay

        self.lr_lf = lr_lin
        self.gamma_lf = gamma_lf
        self.l2_lf = 1.0 - p17.NEWTON_L2_RATE * (1.0 - gamma_lf)
        self.lr_ls = lr_lin_slow
        self.gamma_ls = gamma_ls
        self.l2_ls = 1.0 - p17.NEWTON_L2_RATE * (1.0 - gamma_ls)
        self.lr_cf = lr_nl
        self.gamma_cf = gamma_cf
        self.l2_cf = 1.0 - p17.NEWTON_L2_RATE * (1.0 - gamma_cf)
        self.lr_cs = p17.MB_LR_CS_RATIO * lr_nl
        self.gamma_cs = gamma_cs
        self.l2_cs = 1.0 - p17.NEWTON_L2_RATE * (1.0 - gamma_cs)
        self.lr_ent = p17.MB_LR_ENT
        self.gamma_ent = p17.MB_GAMMA_ENT
        self.l2_ent = 1.0 - p17.NEWTON_L2_RATE * (1.0 - p17.MB_GAMMA_ENT)

        self.dim_l = 1 + d_raw
        self.dim_c = 1 + 2 * d_raw + 2 * n_rff_pairs
        self.dim_e = self.dim_l + 1

        self.lam_lf = p17.MB_LAM0_LIN_FAST * math.sqrt(self.dim_l / p17.DIM_REF)
        self.lam_ls = p17.MB_LAM0_LIN_SLOW * (self.dim_l / p17.DIM_REF)
        self.lam_cf = lam0_nl * math.sqrt(self.dim_c / p17.DIM_REF)
        self.lam_cs = lam0_nl * (self.dim_c / p17.DIM_REF)
        self.lam_ent = p17.MB_LAM0_ENT * math.sqrt(self.dim_e / p17.DIM_REF)

        self.norm = CausalNormalizer(d_raw)
        self.rff_mat = make_rff_matrix(d_raw, n_rff_pairs, rff_scale) if self.use_cont else ()
        self.sketch = BanditEntitySketchPosOnly(n_classes, d_raw, ent_buckets) if self.use_ent else None
        self.temp = OnlineTempScalerEM() if self.use_temp else None
        self.monitor = SelfVerifiedHumanMonitor(probe_gap=probe_gap)

        self.n_exp = 1 if not gate_enabled else (2 + (2 if self.use_cont else 0) + (1 if self.use_ent else 0))

        n_t = 2 if self.use_temp else 0
        n_pz = _PENDING_SLOTS * n_classes
        if not gate_enabled:
            n_w = n_classes * self.dim_l
            n_f = 1 + 3 + 2 * d_raw + n_t
            self._packer = struct.Struct(f"<2sBBBBBBIIIH{n_f}f{n_w + n_pz}h{n_w + _PENDING_SLOTS}B")
        else:
            n_wl = n_classes * self.dim_l
            n_wc = n_classes * self.dim_c
            n_we = n_classes * self.dim_e
            n_f = 1 + 3 + 2 * d_raw + self.n_exp + n_t + ((1 + n_classes) if self.use_ent else 0)
            n_h_i16 = 2 * n_wl + (2 * n_wc if self.use_cont else 0) + (n_we if self.use_ent else 0) + n_pz
            n_b_u8 = (
                2 * n_wl
                + (2 * n_wc if self.use_cont else 0)
                + (n_we if self.use_ent else 0)
                + _PENDING_SLOTS
                + (ent_buckets * (n_classes + 1) if self.use_ent else 0)
            )
            self._packer = struct.Struct(f"<2sBBBBBBIIIH{n_f}f{n_h_i16}h{n_b_u8}B")
        if self._packer.size > p17.STATE_CAP_BYTES:
            raise ValueError(f"GatedL2D state {self._packer.size}B > {p17.STATE_CAP_BYTES}B")
        self.reset()

    def _flags_byte(self) -> int:
        if not self.gate_enabled:
            # Matches SingleL2D(dim_scaled=True) bit-for-bit!
            return (
                1
                | (2 if self.use_temp else 0)
                | (4 if self.use_defer_eta else 0)
                | (8 if self.use_denoise_em else 0)
                | (16 if self.fixed_eta is not None else 0)
                | (32 if self.risk_aware else 0)
                | (_DUAL_MODE_CODE[self.dual_mode] << 6)
            )
        return (
            (1 if self.use_cont else 0)
            | (2 if self.use_ent else 0)
            | (4 if self.use_temp else 0)
            | (8 if self.use_defer_eta else 0)
            | (16 if self.use_denoise_em else 0)
            | (32 if self.fixed_eta is not None else 0)
            | (_DUAL_MODE_CODE[self.dual_mode] << 6)
        )

    def current_eta(self) -> float:
        return self.monitor.eta if self.fixed_eta is None else self.fixed_eta

    def reset(self) -> None:
        self.norm.reset()
        if self.sketch is not None:
            self.sketch.reset()
        if self.temp is not None:
            self.temp.reset()
        self.monitor.reset()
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
        allow_probe = (self.fixed_eta is None) and self.use_defer_eta and (not self.clean_oracle)
        if not self.gate_enabled:
            if self.temp is not None:
                p_cal, z_vec = self.temp.calibrate(q_lf)
            else:
                p_cal = q_lf
                z_vec = OnlineTempScalerEM._log_probs(q_lf)
            decision, a_star, wants = _decide_l2d(
                p_cal,
                self.cw,
                self.risk_aware,
                self.use_defer_eta,
                self.current_eta(),
                self.dual_mode,
                self.lam_dual,
                self.k_p,
                tokens,
                self.step_count,
                self.monitor,
                allow_probe,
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
            eff_w = [(w * inv_ws if act else 0.0) for w, act in zip(ws, active_mask)]

        c = self.c
        q_mix = [0.0] * c
        for w, ql, act in zip(eff_w, qlist, active_mask):
            if act and ql is not None:
                for k in range(c):
                    q_mix[k] += w * ql[k]

        if self.temp is not None:
            p_cal, z_vec = self.temp.calibrate(q_mix)
        else:
            p_cal = q_mix
            z_vec = OnlineTempScalerEM._log_probs(q_mix)

        decision, a_star, wants = _decide_l2d(
            p_cal,
            self.cw,
            self.risk_aware,
            self.use_defer_eta,
            self.current_eta(),
            self.dual_mode,
            self.lam_dual,
            self.k_p,
            tokens,
            self.step_count,
            self.monitor,
            allow_probe,
        )
        return (
            decision, a_star, p_cal, z_vec, wants, qlist, eff_w, active_mask,
            phi_l, phi_lsq, phi_c, phi_csq, escores, keys,
        )

    def decide(self, x: tuple[float, ...], tokens: float) -> tuple[int, int, list[float], bool]:
        decision, a_star, p_cal, _, wants, _, _, _, _, _, _, _, _, _ = self._eval_all(x, tokens)
        return decision, a_star, p_cal, wants

    def _update_experts_and_gate(
        self,
        mode: str,  # "bandit" | "human"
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
        q_target: list[float] | None = None,
        eta_em: float = 0.0,
    ) -> None:
        if not self.gate_enabled:
            if mode == "human":
                _bsm_upd_soft_target(
                    self.W_lf, self.H_lf, phi_l, phi_lsq, qlist[0], q_target,
                    self.lr_lf, self.gamma_lf, self.lam_lf, self.l2_lf,
                )
            else:
                _bsm_upd_bandit(
                    self.W_lf, self.H_lf, phi_l, phi_lsq, qlist[0], a_taken, fb,
                    self.lr_lf, self.gamma_lf, self.lam_lf, self.l2_lf,
                )
            return

        # Fixed-Share gate update using exact marginal noise-channel likelihood for human labels
        eps = p17.PROB_EPS
        one_m = 1.0 - eps
        inv_cm1 = 1.0 / (self.c - 1)
        active_idxs = [i for i, act in enumerate(active_mask) if act]
        act_mass = sum(self.weights[i] for i in active_idxs)
        if act_mass <= 1e-12:
            act_mass = 1.0
        log_posts: list[tuple[int, float]] = []
        max_lp = -1e30
        for i in active_idxs:
            ql = qlist[i]
            assert ql is not None
            if mode == "human":
                py = ql[fb]
                py = eps if py < eps else (one_m if py > one_m else py)
                p_ev = (1.0 - eta_em) * py + eta_em * inv_cm1 * (1.0 - py)
            else:
                pa = ql[a_taken]
                pa = eps if pa < eps else (one_m if pa > one_m else pa)
                p_ev = pa if fb == 1 else (1.0 - pa)
            if p_ev < eps:
                p_ev = eps
            rel_w = self.weights[i] / act_mass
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

        if mode == "human":
            assert q_target is not None
            _bsm_upd_soft_target(self.W_lf, self.H_lf, phi_l, phi_lsq, qlist[0], q_target, self.lr_lf, self.gamma_lf, self.lam_lf, self.l2_lf)
            _bsm_upd_soft_target(self.W_ls, self.H_ls, phi_l, phi_lsq, qlist[1], q_target, self.lr_ls, self.gamma_ls, self.lam_ls, self.l2_ls)
            idx = 2
            if self.use_cont:
                _bsm_upd_soft_target(self.W_cf, self.H_cf, phi_c, phi_csq, qlist[idx], q_target, self.lr_cf, self.gamma_cf, self.lam_cf, self.l2_cf)
                _bsm_upd_soft_target(self.W_cs, self.H_cs, phi_c, phi_csq, qlist[idx + 1], q_target, self.lr_cs, self.gamma_cs, self.lam_cs, self.l2_cs)
                idx += 2
            if self.use_ent and active_mask[idx]:
                _bsm_upd_soft_target(self.W_es, self.H_es, phi_l, phi_lsq, qlist[idx], q_target, self.lr_ent, self.gamma_ent, self.lam_ent, self.l2_ent, escores)
                if q_target[fb] >= p17.SKETCH_CLEAN_POST_MIN:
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

    def observe_delayed_human(self, x_old: tuple[float, ...], y_tilde: int, is_clean_oracle: bool = False) -> None:
        if not (0 <= y_tilde < self.c):
            raise ValueError(f"invalid delayed human class {y_tilde}")
        if not self.pending_z:
            raise ValueError("delayed human label arrived with empty pending_z queue")
        t_due, z_old = self.pending_z.popleft()
        if t_due > self.step_count:
            raise ValueError(f"delayed label matured early: due {t_due} > step {self.step_count}")

        clean_now = is_clean_oracle or self.clean_oracle
        beta_cal = math.exp(self.temp.theta) if self.temp is not None else 1.0
        beta_aud = 1.0 if beta_cal > 1.0 else beta_cal
        p_audit = _softmax_scaled(z_old, beta_aud)
        p_saved = _softmax_scaled(z_old, beta_cal)

        if self.fixed_eta is None and not clean_now:
            self.monitor.update(p_audit, y_tilde)

        eta_em = 0.0 if (clean_now or not self.use_denoise_em) else self.current_eta()
        _, _, p_cur, _, _, qlist, _, active_mask, phi_l, phi_lsq, phi_c, phi_csq, escores, keys = self._eval_all(
            x_old, tokens=0.0
        )
        q_target = _em_posterior(p_cur, y_tilde, eta_em)
        q_saved = _em_posterior(p_saved, y_tilde, eta_em)

        if self.temp is not None:
            self.temp.update_human_em(z_old, p_saved, q_saved)

        self._update_experts_and_gate(
            "human", y_tilde, ABSTAIN, qlist, active_mask, phi_l, phi_lsq, phi_c, phi_csq, escores, keys,
            q_target=q_target, eta_em=eta_em,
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
        feedback: int | None,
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
        self.lam_dual = _update_lam_pi(self.lam_dual, self.dual_mode, self.eta_i, tokens_after)
        self.norm.update(x)
        if decision == ABSTAIN:
            self.monitor.mark_dispatched()
            if self.human_delay == 0:
                if feedback is None:
                    raise ValueError("human_delay=0 requires immediate human label")
                self.pending_z.append((self.step_count, z_vec))
                self.observe_delayed_human(x, feedback)
            else:
                self.pending_z.append((self.step_count + self.human_delay, z_vec))
        else:
            if feedback not in (0, 1):
                raise ValueError(f"acted step requires 1-bit feedback in (0, 1), got {feedback}")
            self.monitor.step_tick()
            self.monitor.observe_reality(feedback)
            if self.temp is not None:
                self.temp.update_bandit(z_vec, decision, feedback)
            self._update_experts_and_gate(
                "bandit", feedback, decision, qlist, active_mask, phi_l, phi_lsq, phi_c, phi_csq, escores, keys
            )
        self.step_count += 1

    def update(
        self,
        x: tuple[float, ...],
        decision: int,
        feedback: int | None,
        tokens_before: float,
        tokens_after: float,
    ) -> None:
        _, _, _, z_vec, _, qlist, eff_w, active_mask, phi_l, phi_lsq, phi_c, phi_csq, escores, keys = self._eval_all(
            x, tokens_before
        )
        self._apply_step(
            x, decision, feedback, tokens_after, z_vec, qlist, eff_w, active_mask,
            phi_l, phi_lsq, phi_c, phi_csq, escores, keys,
        )

    def decide_and_update(
        self,
        x: tuple[float, ...],
        tokens_before: float,
        y_true: int,
        y_human: int,
    ) -> tuple[int, int, list[float], bool, float]:
        (
            decision, a_star, p_cal, z_vec, wants, qlist, eff_w, active_mask,
            phi_l, phi_lsq, phi_c, phi_csq, escores, keys,
        ) = self._eval_all(x, tokens_before)
        if decision == ABSTAIN:
            tokens_after = tokens_before - 1.0
            fb = y_human if self.human_delay == 0 else None
        else:
            tokens_after = tokens_before
            fb = 1 if decision == y_true else 0
        self._apply_step(
            x, decision, fb, tokens_after, z_vec, qlist, eff_w, active_mask,
            phi_l, phi_lsq, phi_c, phi_csq, escores, keys,
        )
        return decision, a_star, p_cal, wants, tokens_after

    def state_size_bytes(self) -> int:
        return self._packer.size

    def serialize_state(self) -> bytes:
        n_p, deltas, zq_flat = _pack_pending_z(self.pending_z, self.step_count, self.c)
        n_aut, since_aud, m_floats = self.monitor.pack_fields()
        wscale = p17.WEIGHT_QUANT_SCALE
        if not self.gate_enabled:
            wq, hq = [], []
            for k in range(self.c):
                for j in range(self.dim_l):
                    wq.append(_q_i16(self.W_lf[k][j], wscale))
                    hq.append(_q_log2_u8(self.H_lf[k][j]))
            floats: list[float] = [self.lam_dual] + m_floats + list(self.norm.mu) + list(self.norm.var)
            if self.temp is not None:
                floats.extend(self.temp.pack_floats())
            return self._packer.pack(
                p17.STATE_MAGIC,
                p17.STATE_VERSION,
                TYPE_GATED_L2D,
                self._flags_byte(),
                self.c,
                self.d_raw,
                n_p,
                self.norm.n_seen,
                self.step_count,
                n_aut,
                since_aud,
                *floats,
                *wq,
                *zq_flat,
                *hq,
                *deltas,
            )

        wq_all: list[int] = []
        hq_all: list[int] = []

        def _append_wh(W: list[list[float]], H: list[list[float]], dim: int) -> None:
            for k in range(self.c):
                for j in range(dim):
                    wq_all.append(_q_i16(W[k][j], wscale))
                    hq_all.append(_q_log2_u8(H[k][j]))

        _append_wh(self.W_lf, self.H_lf, self.dim_l)
        _append_wh(self.W_ls, self.H_ls, self.dim_l)
        if self.use_cont:
            _append_wh(self.W_cf, self.H_cf, self.dim_c)
            _append_wh(self.W_cs, self.H_cs, self.dim_c)
        if self.use_ent:
            _append_wh(self.W_es, self.H_es, self.dim_e)

        floats = [self.lam_dual] + m_floats + list(self.norm.mu) + list(self.norm.var) + list(self.weights)
        if self.temp is not None:
            floats.extend(self.temp.pack_floats())
        if self.use_ent:
            sk_u8 = self.sketch.pack_u8()
            floats.append(self.sketch.base_n)
            floats.extend(self.sketch.base)
        else:
            sk_u8 = []

        return self._packer.pack(
            p17.STATE_MAGIC,
            p17.STATE_VERSION,
            TYPE_GATED_L2D,
            self._flags_byte(),
            self.c,
            self.d_raw,
            n_p,
            self.norm.n_seen,
            self.step_count,
            n_aut,
            since_aud,
            *floats,
            *wq_all,
            *zq_flat,
            *hq_all,
            *deltas,
            *sk_u8,
        )

    def restore_state(self, blob: bytes) -> None:
        if len(blob) != self._packer.size or len(blob) > p17.STATE_CAP_BYTES:
            raise ValueError(f"invalid GatedL2D state size: {len(blob)} != {self._packer.size}")
        if blob[:2] != p17.STATE_MAGIC or blob[2] != p17.STATE_VERSION or blob[3] != TYPE_GATED_L2D:
            raise ValueError("invalid GatedL2D state header")
        vals = self._packer.unpack(blob)
        flags, c, d_raw, n_p, n_seen, step_count, n_aut, since_aud = (
            vals[3], vals[4], vals[5], vals[6], vals[7], vals[8], vals[9], vals[10]
        )
        if flags != self._flags_byte() or c != self.c or d_raw != self.d_raw:
            raise ValueError("GatedL2D header mismatch")
        pos = 11
        lam_dual = float(vals[pos])
        pos += 1
        if (not math.isfinite(lam_dual)) or not (-1e-6 <= lam_dual <= p17.DUAL_MAX_RISK + 1e-6):
            raise ValueError(f"invalid lam_dual {lam_dual}")
        tmp_mon = SelfVerifiedHumanMonitor(probe_gap=self.monitor.probe_gap)
        tmp_mon.restore_fields(n_aut, since_aud, vals[pos : pos + 3])
        pos += 3
        mu = list(vals[pos : pos + d_raw])
        pos += d_raw
        var = list(vals[pos : pos + d_raw])
        pos += d_raw
        if any((not math.isfinite(v)) for v in mu + var) or any(v < 0.0 for v in var):
            raise ValueError("invalid normalizer state")

        inv_w = 1.0 / p17.WEIGHT_QUANT_SCALE
        wc = p17.WEIGHT_CLIP + 1e-3

        if not self.gate_enabled:
            tmp_temp = None
            if self.use_temp:
                tmp_temp = OnlineTempScalerEM()
                tmp_temp.restore_floats(vals[pos : pos + 2])
                pos += 2
            n_w = c * self.dim_l
            n_pz = _PENDING_SLOTS * c
            wq = vals[pos : pos + n_w]
            pos += n_w
            zq_flat = vals[pos : pos + n_pz]
            pos += n_pz
            hq = vals[pos : pos + n_w]
            pos += n_w
            deltas = vals[pos : pos + _PENDING_SLOTS]
            tmp_pend = _restore_pending_z(n_p, deltas, zq_flat, step_count, c)
            W_lf, H_lf = [], []
            for k in range(c):
                rw = [q * inv_w for q in wq[k * self.dim_l : (k + 1) * self.dim_l]]
                if any(abs(v) > wc for v in rw):
                    raise ValueError("weight out of bounds")
                W_lf.append(rw)
                H_lf.append([_U8_LOG2_LUT[q] for q in hq[k * self.dim_l : (k + 1) * self.dim_l]])
            self.norm.n_seen = n_seen
            self.norm.mu = mu
            self.norm.var = var
            self.W_lf = W_lf
            self.H_lf = H_lf
            if self.use_temp:
                self.temp = tmp_temp
            self.monitor = tmp_mon
            self.lam_dual = max(0.0, min(p17.DUAL_MAX_RISK, lam_dual))
            self.pending_z = tmp_pend
            self.step_count = step_count
            return

        ws = list(vals[pos : pos + self.n_exp])
        pos += self.n_exp
        if any((not math.isfinite(w)) or w < -1e-6 for w in ws) or not (0.99 <= sum(ws) <= 1.01):
            raise ValueError(f"invalid gate weights: {ws}")
        tmp_temp = None
        if self.use_temp:
            tmp_temp = OnlineTempScalerEM()
            tmp_temp.restore_floats(vals[pos : pos + 2])
            pos += 2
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
        n_h_i16 = 2 * n_wl + (2 * n_wc if self.use_cont else 0) + (n_we if self.use_ent else 0)
        n_pz = _PENDING_SLOTS * c
        wq_all = vals[pos : pos + n_h_i16]
        pos += n_h_i16
        zq_flat = vals[pos : pos + n_pz]
        pos += n_pz
        hq_all = vals[pos : pos + n_h_i16]
        pos += n_h_i16
        deltas = vals[pos : pos + _PENDING_SLOTS]
        pos += _PENDING_SLOTS
        tmp_pend = _restore_pending_z(n_p, deltas, zq_flat, step_count, c)

        off = 0

        def _read_wh(dim: int) -> tuple[list[list[float]], list[list[float]]]:
            nonlocal off
            W_o, H_o = [], []
            for _ in range(c):
                rw = [q * inv_w for q in wq_all[off : off + dim]]
                if any(abs(v) > wc for v in rw):
                    raise ValueError("weight out of bounds")
                W_o.append(rw)
                H_o.append([_U8_LOG2_LUT[q] for q in hq_all[off : off + dim]])
                off += dim
            return W_o, H_o

        W_lf, H_lf = _read_wh(self.dim_l)
        W_ls, H_ls = _read_wh(self.dim_l)
        W_cf, H_cf = _read_wh(self.dim_c) if self.use_cont else (self.W_cf, self.H_cf)
        W_cs, H_cs = _read_wh(self.dim_c) if self.use_cont else (self.W_cs, self.H_cs)
        W_es, H_es = _read_wh(self.dim_e) if self.use_ent else (self.W_es, self.H_es)

        tmp_sk = None
        if self.use_ent:
            skq = vals[pos:]
            tmp_sk = BanditEntitySketchPosOnly(c, d_raw, self.sketch.m, self.sketch.gamma, self.sketch.prior_m)
            tmp_sk.restore_u8(skq, base_n, base_vec, step_count)

        self.norm.n_seen = n_seen
        self.norm.mu = mu
        self.norm.var = var
        self.weights = [0.0 if w < 0.0 else w for w in ws]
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
        self.monitor = tmp_mon
        self.lam_dual = max(0.0, min(p17.DUAL_MAX_RISK, lam_dual))
        self.pending_z = tmp_pend
        self.step_count = step_count


def _step_ops(model: SingleL2D | GatedL2D) -> int:
    c = model.c
    if isinstance(model, SingleL2D):
        return c * model.dim * 6 + (model.d_raw * 6 if model.use_nl else 0)
    if not model.gate_enabled:
        return c * model.dim_l * 6
    ops = 2 * c * model.dim_l * 6
    if model.use_cont:
        ops += 2 * c * model.dim_c * 6 + model.d_raw * 6
    if model.use_ent:
        ops += c * model.dim_e * 6 + model.d_raw * 2
    return ops


def run_e017_stream_cost(
    model: SingleL2D | GatedL2D,
    ds_name: str,
    split_name: str,
    rows: list[tuple[tuple[float, ...], int]],
    clean_oracle: bool = False,
) -> float:
    """Fast fallible-human L2D stream runner returning mean per-step true cost (used on DEV)."""
    model.reset()
    n = len(rows)
    if n == 0:
        raise ValueError("empty stream")
    cw = p17.class_miss_weights(model.c)
    delay = model.human_delay
    tokens = p17.TOKEN_INIT
    pending_env: deque[tuple[int, tuple[float, ...], int]] = deque()
    cost_sum = 0.0

    for t, (x, y_true) in enumerate(rows):
        while pending_env and pending_env[0][0] <= t:
            _, x_old, y_hum_old = pending_env.popleft()
            model.observe_delayed_human(x_old, y_hum_old, is_clean_oracle=clean_oracle)

        tokens = min(p17.TOKEN_CAP, tokens + p17.BUDGET_B)
        if clean_oracle:
            y_hum, hum_wrong = y_true, False
        else:
            y_hum, hum_wrong = p17.sample_noisy_human_label(ds_name, split_name, t, y_true, model.c)

        decision, _, _, _, tokens = model.decide_and_update(x, tokens, y_true, y_hum)
        if decision == ABSTAIN:
            cost_sum += p17.COST_REVIEW + (cw[y_true] if hum_wrong else 0.0)
            if delay > 0:
                pending_env.append((t + delay, x, y_hum))
        elif decision != y_true:
            cost_sum += cw[y_true]
    return cost_sum / n


def run_e017_blocks(
    model: SingleL2D | GatedL2D,
    ds_name: str,
    split_name: str,
    rows: list[tuple[tuple[float, ...], int]],
    block_size: int,
    *,
    check_state_every_step: bool = True,
    clean_oracle: bool = False,
) -> list[dict[str, Any]]:
    """Full 400-step block fallible-human L2D evaluation with shift & diagnostic tracking."""
    model.reset()
    n = len(rows)
    if n == 0 or n % block_size != 0:
        raise ValueError(f"stream length {n} must be a positive multiple of block_size {block_size}")
    cw = p17.class_miss_weights(model.c)
    c0, c1 = p17.critical_classes(model.c)
    delay = model.human_delay
    ops_per_step = _step_ops(model)
    tokens = p17.TOKEN_INIT
    pending_env: deque[tuple[int, tuple[float, ...], int]] = deque()

    blocks: list[dict[str, Any]] = []
    n_blocks = n // block_size
    for bi in range(n_blocks):
        base = bi * block_size
        cost_sum = 0.0
        n_abst = 0
        n_starved = 0
        n_hum_wrong = 0
        n_crit_tot = 0
        n_crit_miss = 0
        mll_sum = 0.0
        lam_sum = 0.0
        eta_sum = 0.0
        w_lin_s = 0.0
        w_cont_s = 0.0
        w_ent_s = 0.0
        peak_b = 0
        shift_type = 0 if ((base // p17.SHIFT_PERIOD) % 2 == 0) else 1  # 0=Expert(2%), 1=Fatigued(50%)

        for off in range(block_size):
            t = base + off
            x, y_true = rows[t]
            while pending_env and pending_env[0][0] <= t:
                _, x_old, y_hum_old = pending_env.popleft()
                model.observe_delayed_human(x_old, y_hum_old, is_clean_oracle=clean_oracle)

            tokens = min(p17.TOKEN_CAP, tokens + p17.BUDGET_B)
            if clean_oracle:
                y_hum, hum_wrong = y_true, False
            else:
                y_hum, hum_wrong = p17.sample_noisy_human_label(ds_name, split_name, t, y_true, model.c)

            eta_sum += model.current_eta()
            decision, _, p_cal, wants, tokens = model.decide_and_update(x, tokens, y_true, y_hum)
            py = p_cal[y_true]
            mll_sum += -math.log(p17.PROB_EPS if py < p17.PROB_EPS else py)
            lam_sum += model.lam_dual

            is_crit = (y_true == c0) or (y_true == c1)
            if is_crit:
                n_crit_tot += 1

            if decision == ABSTAIN:
                n_abst += 1
                if hum_wrong:
                    n_hum_wrong += 1
                    if is_crit:
                        n_crit_miss += 1
                cost_sum += p17.COST_REVIEW + (cw[y_true] if hum_wrong else 0.0)
                if delay > 0:
                    pending_env.append((t + delay, x, y_hum))
            else:
                if wants:
                    n_starved += 1
                if decision != y_true:
                    cost_sum += cw[y_true]
                    if is_crit:
                        n_crit_miss += 1

            if isinstance(model, GatedL2D):
                w_lin_s += model.last_w_lin
                w_cont_s += model.last_w_cont
                w_ent_s += model.last_w_ent
            else:
                w_lin_s += 1.0

            if check_state_every_step or off == block_size - 1:
                sb = model.state_size_bytes()
                if sb > p17.STATE_CAP_BYTES:
                    raise AssertionError(f"state cap exceeded at step {t}: {sb} > {p17.STATE_CAP_BYTES}")
                if sb > peak_b:
                    peak_b = sb

        blocks.append(
            {
                "block_id": bi,
                "shift_type": shift_type,
                "cost": cost_sum / block_size,
                "abstain_rate": n_abst / block_size,
                "starved_rate": n_starved / block_size,
                "hum_err_rate": (n_hum_wrong / n_abst) if n_abst > 0 else 0.0,
                "n_crit_tot": n_crit_tot,
                "n_crit_miss": n_crit_miss,
                "mll": mll_sum / block_size,
                "mean_eta": eta_sum / block_size,
                "mean_lam": lam_sum / block_size,
                "peak_B": peak_b,
                "w_lin": w_lin_s / block_size,
                "w_cont": w_cont_s / block_size,
                "w_ent": w_ent_s / block_size,
                "ops_total": ops_per_step * block_size,
            }
        )
    return blocks
