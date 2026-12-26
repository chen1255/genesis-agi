"""E018 8 KB 4-Domain Heterogeneous Multi-Human Specialist Learning-to-Defer & Online Competence Discovery.

Python 3.12 standard library ONLY (zero third-party dependencies).
Implements strictly causal multi-human specialist routing & class-conditional EM anti-poisoning
under a hard 8,192 B recoverable binary state cap (`b"GI"` v1) across covtype (C=7, d=12),
rialto (C=10, d=27), insects (C=6, d=33), and gasdrift (C=6, d=32):
  - SpecialistCompetenceMonitor: self-verified jointly-concave bounded-Fisher M x C competence
    matrix `(eta[m][k], h[m][k])` with responsibility-weighted local forgetting, precision-only
    idle relaxation (`idle_h_decay = 0.996`), and lower-confidence-bound routing optimism
    (`lcb_c = 0.18`). Also supports scalar (E017), static (non-forgetting), and naive (E016)
    ablation modes cleanly.
  - SingleMultiL2D (types 1 & 2): single-timescale linear or joint Quad+RFF12 + PosOnly
    EntitySketch upgraded with the full SpecialistCompetenceMonitor, Bayes multi-human router,
    per-expert class-conditional EM anti-poisoning, 8 B OnlineTempScalerEM, dual 4 B budget-blind
    PI queue controllers, and 10-slot int16 `pending_z` queue.
  - GatedMultiL2D (type 3): 8 KB 5-expert dimension-aware Fixed-Share Modular Multi-Representation
    learner with lazy zero-ULP key-presence EntitySketch gating (bit-exact `+0.00000` dilution tax
    on continuous domains `insects` and `gasdrift`), SpecialistCompetenceMonitor, Bayes specialist
    router, per-expert class-conditional EM, 8 B temp scaler, dual 4 B PI controllers, and 10-slot
    queue (worst-case rialto: 7,956 B <= 8,192 B). When `gate_enabled=False`, collapses BIT-FOR-BIT
    to `SingleMultiL2D(c, d_raw, use_nl=False, lr=lr_lin, gamma=gamma_lf, lam0=1.0, dim_scaled=True, ...)`.
"""

from __future__ import annotations

import math
import struct
from collections import deque
from typing import Any

from genesis import protocol18 as p18
from genesis.fallible_l2d import (
    OnlineTempScalerEM,
    _bsm_upd_soft_target,
    _q_i16,
    _softmax_scaled,
)
from genesis.multiclass_bandit import _bsm_eval, _bsm_upd_bandit
from genesis.multiclass_bandit_ph import BanditEntitySketchPosOnly, _quad_rff_phi
from genesis.multiclass_stream import (
    CausalNormalizer,
    _U8_LOG2_LUT,
    _q_log2_u8,
    make_rff_matrix,
)

TYPE_SINGLE_LIN_MULTI = 1
TYPE_SINGLE_NL_MULTI = 2
TYPE_GATED_MULTI = 3

DUAL_MODE_PI = "pi"
DUAL_MODE_FIXED_CHOW = "fixed_chow"
DUAL_MODE_PERIODIC_RR = "periodic_rr"
DUAL_MODE_NEVER = "never"

_DUAL_MODE_CODE = {
    DUAL_MODE_PI: 0,
    DUAL_MODE_FIXED_CHOW: 1,
    DUAL_MODE_PERIODIC_RR: 2,
    DUAL_MODE_NEVER: 3,
}

MON_MODE_MATRIX = "matrix"
MON_MODE_SCALAR = "scalar"
MON_MODE_STATIC = "static"
MON_MODE_NAIVE = "naive"

_MON_MODE_CODE = {
    MON_MODE_MATRIX: 0,
    MON_MODE_SCALAR: 1,
    MON_MODE_STATIC: 2,
    MON_MODE_NAIVE: 3,
}

_PENDING_SLOTS = p18.HUMAN_DELAY  # 10 in-flight tickets max


def _pack_pending_multi(
    pending: deque[tuple[int, int, list[float]]],
    step_count: int,
    n_classes: int,
    n_humans: int,
) -> tuple[int, list[int], list[int]]:
    n_p = len(pending)
    if n_p > _PENDING_SLOTS:
        raise ValueError(f"pending_z overflow: {n_p} > {_PENDING_SLOTS}")
    metas: list[int] = []
    zq_flat: list[int] = []
    scale = p18.LOGIT_QUANT_SCALE
    for t_due, m, z_vec in pending:
        delta = t_due - step_count
        if not (0 <= delta <= _PENDING_SLOTS):
            raise ValueError(f"invalid pending due_delta {delta}")
        if not (0 <= m < n_humans):
            raise ValueError(f"invalid pending specialist_m {m}")
        metas.append(delta | (m << 4))
        for v in z_vec:
            zq_flat.append(_q_i16(v, scale))
    for _ in range(_PENDING_SLOTS - n_p):
        metas.append(0)
        zq_flat.extend([0] * n_classes)
    return n_p, metas, zq_flat


def _restore_pending_multi(
    n_p: int,
    metas: tuple[int, ...] | list[int],
    zq_flat: tuple[int, ...] | list[int],
    step_count: int,
    n_classes: int,
    n_humans: int,
) -> deque[tuple[int, int, list[float]]]:
    if not (0 <= n_p <= _PENDING_SLOTS):
        raise ValueError(f"invalid n_pending {n_p}")
    inv_s = 1.0 / p18.LOGIT_QUANT_SCALE
    out: deque[tuple[int, int, list[float]]] = deque()
    for i in range(n_p):
        meta = int(metas[i])
        delta = meta & 0x0F
        m = meta >> 4
        if not (0 <= delta <= _PENDING_SLOTS) or not (0 <= m < n_humans):
            raise ValueError(f"invalid restored pending meta delta={delta}, m={m}")
        zv = [zq_flat[i * n_classes + k] * inv_s for k in range(n_classes)]
        if any((not math.isfinite(v)) or v > 1e-3 or v < -15.0 for v in zv):
            raise ValueError(f"invalid restored pending log-probs: {zv}")
        out.append((step_count + delta, m, zv))
    for i in range(n_p, _PENDING_SLOTS):
        if metas[i] != 0 or any(zq_flat[i * n_classes + k] != 0 for k in range(n_classes)):
            raise ValueError("non-zero padding in unused pending_z slot")
    return out


def _em_posterior_vec(p: list[float], y_tilde: int, eta_vec: list[float] | tuple[float, ...]) -> list[float]:
    """Exact per-class forward-channel Bayes posterior q(k | y_tilde, p, eta_vec)."""
    c = len(p)
    inv_cm1 = 1.0 / (c - 1)
    q = [0.0] * c
    s = 0.0
    for k in range(c):
        ek = eta_vec[k]
        lk = (1.0 - ek) if k == y_tilde else (ek * inv_cm1)
        v = p[k] * lk
        q[k] = v
        s += v
    if s <= 1e-18:
        out = [0.0] * c
        out[y_tilde] = 1.0
        return out
    inv_s = 1.0 / s
    return [v * inv_s for v in q]


class SpecialistCompetenceMonitor:
    """Self-verified jointly-concave bounded-Fisher M x C specialist competence tracker."""

    def __init__(
        self,
        n_humans: int,
        n_classes: int,
        mode: str = MON_MODE_MATRIX,
        use_lcb: bool = True,
        use_defer_eta: bool = True,
        use_denoise_em: bool = True,
    ) -> None:
        if n_humans < 1 or n_classes < 2 or mode not in _MON_MODE_CODE:
            raise ValueError("invalid SpecialistCompetenceMonitor parameters")
        self.m = n_humans
        self.c = n_classes
        self.mode = mode
        self.use_lcb = use_lcb and (mode == MON_MODE_MATRIX)
        self.use_defer_eta = use_defer_eta and (mode != MON_MODE_NAIVE)
        self.use_denoise_em = use_denoise_em and (mode != MON_MODE_NAIVE)
        self.gamma = 1.0 if mode == MON_MODE_STATIC else p18.MON_GAMMA
        self.h_max = 1e9 if mode == MON_MODE_STATIC else p18.MON_H_MAX
        self.idle_h_decay = 1.0 if mode != MON_MODE_MATRIX else p18.MON_IDLE_H_DECAY
        self.lcb_c = p18.MON_LCB_C if self.use_lcb else 0.0
        self.reset()

    def reset(self) -> None:
        init_v = 0.0 if self.mode == MON_MODE_NAIVE else p18.MON_ETA_INIT
        self.eta: list[list[float]] = [[init_v] * self.c for _ in range(self.m)]
        self.h: list[list[float]] = [[0.0] * self.c for _ in range(self.m)]
        self.n_aut: int = 0
        self.acc_ema: float = 0.5

    def qualified(self) -> bool:
        return self.n_aut >= p18.MON_MIN_AUT and self.acc_ema >= p18.MON_MIN_ACC

    def observe_reality(self, r_t: int) -> None:
        self.n_aut += 1
        alpha = max(p18.MON_ACC_EMA_FLOOR, 1.0 / self.n_aut)
        self.acc_ema += alpha * (float(r_t) - self.acc_ema)

    def step_tick(self) -> None:
        if self.idle_h_decay < 1.0:
            d = self.idle_h_decay
            for m in range(self.m):
                hm = self.h[m]
                for k in range(self.c):
                    hm[k] *= d

    def routing_eta(self, m: int) -> list[float]:
        if not self.use_defer_eta:
            return [0.0] * self.c
        if self.lcb_c > 0.0:
            em = self.eta[m]
            hm = self.h[m]
            c_opt = self.lcb_c
            emin = p18.MON_ETA_MIN
            return [max(emin, em[k] - c_opt / math.sqrt(hm[k] + 0.5)) for k in range(self.c)]
        return list(self.eta[m])

    def em_eta(self, m: int) -> list[float]:
        if not self.use_denoise_em:
            return [0.0] * self.c
        if self.mode in (MON_MODE_MATRIX, MON_MODE_STATIC):
            em = self.eta[m]
            hm = self.h[m]
            s = p18.MON_EM_SHRINK
            return [em[k] * (hm[k] / (hm[k] + s)) for k in range(self.c)]
        return list(self.eta[m])

    def update(self, m: int, p_audit: list[float], y_tilde: int) -> None:
        if self.mode == MON_MODE_NAIVE or not self.qualified():
            return
        c = self.c
        inv_cm1 = 1.0 / (c - 1)
        if self.mode == MON_MODE_SCALAR:
            eps_a = p18.SCALAR_EPS_AUDIT
            u_a = eps_a / c
            py = (1.0 - eps_a) * p_audit[y_tilde] + u_a
            eta_s = self.eta[m][0]
            lik = (1.0 - eta_s) * py + eta_s * inv_cm1 * (1.0 - py)
            if lik < 1e-6:
                lik = 1e-6
            g = (inv_cm1 * (1.0 - py) - py) / lik
            h_new = p18.SCALAR_GAMMA * self.h[m][0] + g * g
            step = g / (h_new + p18.SCALAR_H_PRIOR)
            sc = p18.SCALAR_STEP_CLIP
            if step > sc:
                step = sc
            elif step < -sc:
                step = -sc
            nv = eta_s + step
            nv = p18.MON_ETA_MIN if nv < p18.MON_ETA_MIN else (p18.MON_ETA_MAX if nv > p18.MON_ETA_MAX else nv)
            self.eta[m] = [nv] * c
            self.h[m][0] = h_new
            return

        eps_a = p18.MON_EPS_AUDIT
        u_a = eps_a / c
        one_me = 1.0 - eps_a
        pa = [one_me * pk + u_a for pk in p_audit]
        em = self.eta[m]
        hm = self.h[m]
        lik = 0.0
        for k in range(c):
            lik += pa[k] * ((1.0 - em[k]) if k == y_tilde else (em[k] * inv_cm1))
        if lik < 1e-6:
            lik = 1e-6
        inv_l = 1.0 / lik
        one_mg = 1.0 - self.gamma
        h_cap = p18.MON_H_STEP_CAP
        h_max = self.h_max
        h_prior = p18.MON_H_PRIOR
        s_clip = p18.MON_STEP_CLIP
        emin = p18.MON_ETA_MIN
        emax = p18.MON_ETA_MAX
        for k in range(c):
            pk = pa[k]
            g = (-pk * inv_l) if k == y_tilde else ((pk * inv_cm1) * inv_l)
            loc_g = 1.0 - one_mg * pk
            denom_f = em[k] * (1.0 - em[k])
            if denom_f < 0.05:
                denom_f = 0.05
            inv_df = 1.0 / denom_f
            g2 = pk * (h_cap if inv_df > h_cap else inv_df)
            hk = loc_g * hm[k] + g2
            if hk > h_max:
                hk = h_max
            hm[k] = hk
            step = g / (hk + h_prior)
            if step > s_clip:
                step = s_clip
            elif step < -s_clip:
                step = -s_clip
            nv = em[k] + step
            em[k] = emin if nv < emin else (emax if nv > emax else nv)

    def pack_fields(self) -> tuple[int, list[float]]:
        floats: list[float] = [self.acc_ema]
        for m in range(self.m):
            floats.extend(self.eta[m])
        for m in range(self.m):
            floats.extend(self.h[m])
        return self.n_aut, floats

    def unpack_fields(self, n_aut: int, floats: tuple[float, ...] | list[float]) -> None:
        exp_len = 1 + 2 * self.m * self.c
        if len(floats) != exp_len:
            raise ValueError(f"SpecialistCompetenceMonitor expected {exp_len} floats, got {len(floats)}")
        if n_aut < 0:
            raise ValueError(f"invalid n_aut={n_aut}")
        acc = float(floats[0])
        if (not math.isfinite(acc)) or acc < -1e-4 or acc > 1.0 + 1e-4:
            raise ValueError(f"invalid acc_ema={acc}")
        eta_flat = floats[1 : 1 + self.m * self.c]
        h_flat = floats[1 + self.m * self.c :]
        emax = p18.MON_ETA_MAX + 1e-3
        for v in eta_flat:
            vf = float(v)
            if (not math.isfinite(vf)) or vf < -1e-4 or vf > emax:
                raise ValueError(f"invalid restored monitor eta={vf}")
        for v in h_flat:
            vf = float(v)
            if (not math.isfinite(vf)) or vf < -1e-6:
                raise ValueError(f"invalid restored monitor h={vf}")
        self.n_aut = int(n_aut)
        self.acc_ema = max(0.0, min(1.0, acc))
        self.eta = [
            [max(0.0, min(p18.MON_ETA_MAX, float(eta_flat[m * self.c + k]))) for k in range(self.c)]
            for m in range(self.m)
        ]
        self.h = [
            [max(0.0, float(h_flat[m * self.c + k])) for k in range(self.c)]
            for m in range(self.m)
        ]


def _decide_multi_l2d(
    p_cal: list[float],
    cw: tuple[float, ...],
    risk_aware: bool,
    dual_mode: str,
    lam_dual: list[float],
    k_p: float,
    tokens: list[float] | tuple[float, ...],
    step_count: int,
    rr_next: int,
    monitor: SpecialistCompetenceMonitor,
    oracle_etas: tuple[tuple[float, ...], ...] | None = None,
) -> tuple[int, int, bool]:
    """Return (decision, a_star, wanted_defer).
    decision >= 0 -> autonomous class a_star; decision < 0 -> defer to specialist m = -(decision + 1).
    """
    c = len(p_cal)
    n_h = len(tokens)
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
        r_auto = 1.0 - p_cal[a_star]

    if dual_mode == DUAL_MODE_NEVER:
        return a_star, a_star, False

    if dual_mode == DUAL_MODE_PERIODIC_RR:
        if (step_count % p18.PERIODIC_MOD) in p18.PERIODIC_SLOTS:
            m = rr_next % n_h
            if tokens[m] >= 1.0:
                return p18.defer_action(m), a_star, True
            return a_star, a_star, True
        return a_star, a_star, False

    best_m = -1
    best_surplus = 0.0
    wanted_any = False
    for m in range(n_h):
        ev = oracle_etas[m] if oracle_etas is not None else monitor.routing_eta(m)
        r_hm = p18.COST_REVIEW + sum(cw[k] * p_cal[k] * ev[k] for k in range(c))
        if dual_mode == DUAL_MODE_FIXED_CHOW:
            lam_eff = 0.0
        elif dual_mode == DUAL_MODE_PI:
            err_t = (p18.TOKEN_TARGET - tokens[m]) / p18.TOKEN_TARGET
            lam_eff = lam_dual[m] + k_p * err_t
            if lam_eff < 0.0:
                lam_eff = 0.0
        else:
            raise ValueError(f"unknown dual_mode: {dual_mode!r}")
        surp = r_auto - r_hm - lam_eff
        if surp > 0.0:
            wanted_any = True
            if tokens[m] >= 1.0 and surp > best_surplus:
                best_surplus = surp
                best_m = m

    if best_m >= 0:
        return p18.defer_action(best_m), a_star, True
    return a_star, a_star, wanted_any


def _update_lam_pi_vec(
    lam_dual: list[float],
    dual_mode: str,
    eta_i: float,
    tokens_after: list[float] | tuple[float, ...],
) -> list[float]:
    if dual_mode != DUAL_MODE_PI:
        return lam_dual
    out: list[float] = []
    for m, tok in enumerate(tokens_after):
        err_tok = (p18.TOKEN_TARGET - tok) / p18.TOKEN_TARGET
        nl = lam_dual[m] + eta_i * err_tok
        out.append(0.0 if nl < 0.0 else (p18.DUAL_MAX_RISK if nl > p18.DUAL_MAX_RISK else nl))
    return out


class SingleMultiL2D:
    """Single-timescale Fisher Softmax with M-specialist competence matrix, Bayes routing & EM."""

    def __init__(
        self,
        n_classes: int,
        d_raw: int,
        n_humans: int = p18.M_HUMANS,
        use_nl: bool = False,
        lr: float = 1.0,
        gamma: float = 0.995,
        lam0: float = 1.0,
        dim_scaled: bool = False,
        eta_i: float = 0.014,
        use_temp: bool = True,
        risk_aware: bool = True,
        mon_mode: str = MON_MODE_MATRIX,
        use_lcb: bool = True,
        use_defer_eta: bool = True,
        use_denoise_em: bool = True,
        dual_mode: str = DUAL_MODE_PI,
        n_rff_pairs: int = p18.RFF_NUM_PAIRS,
        rff_scale: float = p18.RFF_SCALE,
        ent_buckets: int = p18.ENTITY_BUCKETS,
        human_delay: int = p18.HUMAN_DELAY,
    ) -> None:
        if n_classes < 2 or d_raw < 1 or n_humans < 1 or lr <= 0.0 or not (0.0 < gamma <= 1.0) or lam0 <= 0.0 or eta_i < 0.0:
            raise ValueError("invalid SingleMultiL2D parameters")
        if dual_mode not in _DUAL_MODE_CODE or mon_mode not in _MON_MODE_CODE or not (0 <= human_delay <= _PENDING_SLOTS):
            raise ValueError("invalid dual_mode, mon_mode, or human_delay")

        self.c = n_classes
        self.d_raw = d_raw
        self.n_humans = n_humans
        self.cw = p18.class_miss_weights(n_classes)
        self.use_nl = use_nl
        self.lr = lr
        self.gamma = gamma
        self.lam0 = lam0
        self.dim_scaled = dim_scaled
        self.eta_i = eta_i
        self.k_p = p18.PI_KP_RATIO * eta_i
        self.risk_aware = risk_aware
        self.mon_mode = mon_mode
        self.use_lcb = use_lcb
        self.use_defer_eta = use_defer_eta
        self.use_denoise_em = use_denoise_em
        self.dual_mode = dual_mode
        self.use_temp = use_temp and dual_mode not in (DUAL_MODE_NEVER, DUAL_MODE_PERIODIC_RR)
        self.human_delay = human_delay
        self.l2_pull = 1.0 - p18.NEWTON_L2_RATE * (1.0 - gamma)
        self.ent_key_min = p18.ent_key_min(d_raw)

        self.norm = CausalNormalizer(d_raw)
        self.rff_mat = make_rff_matrix(d_raw, n_rff_pairs, rff_scale) if use_nl else ()
        self.sketch = BanditEntitySketchPosOnly(n_classes, d_raw, ent_buckets) if use_nl else None
        self.temp = OnlineTempScalerEM() if self.use_temp else None
        self.monitor = SpecialistCompetenceMonitor(
            n_humans, n_classes, mode=mon_mode, use_lcb=use_lcb,
            use_defer_eta=use_defer_eta, use_denoise_em=use_denoise_em,
        )

        self.dim_f = (1 + 2 * d_raw + 2 * n_rff_pairs) if use_nl else (1 + d_raw)
        self.dim = self.dim_f + (1 if use_nl else 0)
        self.lam = (lam0 * math.sqrt(self.dim / p18.DIM_REF)) if dim_scaled else lam0

        n_w = n_classes * self.dim
        n_pz = _PENDING_SLOTS * n_classes
        n_t = 2 if self.use_temp else 0
        n_mon_f = 1 + 2 * n_humans * n_classes
        if use_nl:
            n_sk = ent_buckets * (n_classes + 1)
            n_f = n_humans + n_mon_f + 1 + n_classes + 2 * d_raw + n_t
            self._packer = struct.Struct(f"<2sBBBBBBBBIII{n_f}f{n_w + n_pz}h{n_w + _PENDING_SLOTS + n_sk}B")
        else:
            n_f = n_humans + n_mon_f + 2 * d_raw + n_t
            self._packer = struct.Struct(f"<2sBBBBBBBBIII{n_f}f{n_w + n_pz}h{n_w + _PENDING_SLOTS}B")
        if self._packer.size > p18.STATE_CAP_BYTES:
            raise ValueError(f"SingleMultiL2D state {self._packer.size}B > {p18.STATE_CAP_BYTES}B")
        self.reset()

    def _flags_byte(self) -> int:
        return (
            (1 if self.dim_scaled else 0)
            | (2 if self.use_temp else 0)
            | (4 if self.risk_aware else 0)
            | (_MON_MODE_CODE[self.mon_mode] << 3)
            | (_DUAL_MODE_CODE[self.dual_mode] << 5)
            | (128 if self.use_lcb else 0)
        )

    def reset(self) -> None:
        self.norm.reset()
        if self.sketch is not None:
            self.sketch.reset()
        if self.temp is not None:
            self.temp.reset()
        self.monitor.reset()
        self.W = [[0.0] * self.dim for _ in range(self.c)]
        self.H = [[0.0] * self.dim for _ in range(self.c)]
        self.lam_dual = [0.0] * self.n_humans
        self.pending_z: deque[tuple[int, int, list[float]]] = deque()
        self.step_count = 0
        self.rr_next = 0
        self.last_w_lin = 1.0
        self.last_w_cont = 0.0
        self.last_w_ent = 0.0

    def _eval(self, x: tuple[float, ...], tokens: list[float] | tuple[float, ...], oracle_etas=None):
        phi_l = self.norm.features(x)
        if self.use_nl:
            phi_f = _quad_rff_phi(phi_l, self.rff_mat)
            escores, keys = self.sketch.class_scores_and_keys(x)
            es_use = escores if len(keys) >= self.ent_key_min else [0.0] * self.c
        else:
            phi_f = phi_l
            es_use = None
            keys = None
        phi_sq = [v * v for v in phi_f]
        _, q_raw, _ = _bsm_eval(self.W, self.H, phi_f, phi_sq, self.lam, es_use)
        if self.temp is not None:
            p_cal, z_vec = self.temp.calibrate(q_raw)
        else:
            p_cal = q_raw
            z_vec = OnlineTempScalerEM._log_probs(q_raw)
        decision, a_star, wants = _decide_multi_l2d(
            p_cal, self.cw, self.risk_aware, self.dual_mode, self.lam_dual,
            self.k_p, tokens, self.step_count, self.rr_next, self.monitor, oracle_etas,
        )
        return decision, a_star, p_cal, z_vec, wants, q_raw, phi_f, phi_sq, es_use, keys

    def decide(
        self,
        x: tuple[float, ...],
        tokens: list[float] | tuple[float, ...],
        oracle_etas=None,
    ) -> tuple[int, int, list[float], bool]:
        decision, a_star, p_cal, _, wants, _, _, _, _, _ = self._eval(x, tokens, oracle_etas)
        return decision, a_star, p_cal, wants

    def observe_delayed_human(
        self,
        x_old: tuple[float, ...],
        y_tilde: int,
        oracle_eta_vec: tuple[float, ...] | list[float] | None = None,
    ) -> None:
        if not (0 <= y_tilde < self.c):
            raise ValueError(f"invalid delayed human class {y_tilde}")
        if not self.pending_z:
            raise ValueError("delayed human label arrived with empty pending_z queue")
        t_due, m_old, z_old = self.pending_z.popleft()
        if t_due > self.step_count:
            raise ValueError(f"delayed label matured early: due {t_due} > step {self.step_count}")

        beta_cal = math.exp(self.temp.theta) if self.temp is not None else 1.0
        beta_aud = p18.MON_BETA_AUD_CAP if beta_cal > p18.MON_BETA_AUD_CAP else beta_cal
        p_audit = _softmax_scaled(z_old, beta_aud)
        p_saved = _softmax_scaled(z_old, beta_cal)

        if oracle_eta_vec is None:
            self.monitor.update(m_old, p_audit, y_tilde)
            eta_em = self.monitor.em_eta(m_old)
        else:
            eta_em = list(oracle_eta_vec)

        _, _, p_cur, _, _, q_raw, phi_f, phi_sq, es_use, keys = self._eval(x_old, (0.0,) * self.n_humans)
        q_target = _em_posterior_vec(p_cur, y_tilde, eta_em)
        q_saved = _em_posterior_vec(p_saved, y_tilde, eta_em)

        if self.temp is not None:
            self.temp.update_human_em(z_old, p_saved, q_saved)

        _bsm_upd_soft_target(
            self.W, self.H, phi_f, phi_sq, q_raw, q_target,
            self.lr, self.gamma, self.lam, self.l2_pull, es_use,
        )
        if self.use_nl and keys is not None and len(keys) >= self.ent_key_min:
            if q_target[y_tilde] >= p18.SKETCH_CLEAN_POST_MIN:
                self.sketch.update_full_feedback(keys, y_tilde)

    def _apply_step(
        self,
        x: tuple[float, ...],
        decision: int,
        feedback: int | None,
        tokens_after: list[float] | tuple[float, ...],
        z_vec: list[float],
        q_raw: list[float],
        phi_f: list[float],
        phi_sq: list[float],
        es_use: list[float] | None,
        keys: list[int] | None,
        oracle_eta_vec=None,
    ) -> None:
        self.lam_dual = _update_lam_pi_vec(self.lam_dual, self.dual_mode, self.eta_i, tokens_after)
        self.norm.update(x)
        if decision < 0:
            m = p18.defer_expert_index(decision)
            if self.dual_mode == DUAL_MODE_PERIODIC_RR:
                self.rr_next = (self.rr_next + 1) % self.n_humans
            if self.human_delay == 0:
                if feedback is None:
                    raise ValueError("human_delay=0 requires immediate human label")
                self.pending_z.append((self.step_count, m, z_vec))
                self.observe_delayed_human(x, feedback, oracle_eta_vec)
            else:
                self.pending_z.append((self.step_count + self.human_delay, m, z_vec))
        else:
            if feedback not in (0, 1):
                raise ValueError(f"acted step requires 1-bit feedback in (0, 1), got {feedback}")
            self.monitor.step_tick()
            self.monitor.observe_reality(feedback)
            if self.temp is not None:
                self.temp.update_bandit(z_vec, decision, feedback)
            _bsm_upd_bandit(
                self.W, self.H, phi_f, phi_sq, q_raw, decision, feedback,
                self.lr, self.gamma, self.lam, self.l2_pull, es_use,
            )
            if self.use_nl and keys is not None and len(keys) >= self.ent_key_min:
                self.sketch.update_bandit(keys, decision, feedback)
        self.step_count += 1

    def update(
        self,
        x: tuple[float, ...],
        decision: int,
        feedback: int | None,
        tokens_before: list[float] | tuple[float, ...],
        tokens_after: list[float] | tuple[float, ...],
        oracle_etas=None,
    ) -> None:
        _, _, _, z_vec, _, q_raw, phi_f, phi_sq, es_use, keys = self._eval(x, tokens_before, oracle_etas)
        o_vec = oracle_etas[p18.defer_expert_index(decision)] if (oracle_etas is not None and decision < 0) else None
        self._apply_step(x, decision, feedback, tokens_after, z_vec, q_raw, phi_f, phi_sq, es_use, keys, o_vec)

    def decide_and_update(
        self,
        x: tuple[float, ...],
        tokens_before: list[float],
        y_true: int,
        y_humans: tuple[int, ...] | list[int],
        oracle_etas=None,
    ) -> tuple[int, int, list[float], bool, list[float]]:
        decision, a_star, p_cal, z_vec, wants, q_raw, phi_f, phi_sq, es_use, keys = self._eval(
            x, tokens_before, oracle_etas
        )
        tokens_after = list(tokens_before)
        if decision < 0:
            m = p18.defer_expert_index(decision)
            tokens_after[m] -= 1.0
            fb = y_humans[m] if self.human_delay == 0 else None
            o_vec = oracle_etas[m] if oracle_etas is not None else None
        else:
            fb = 1 if decision == y_true else 0
            o_vec = None
        self._apply_step(x, decision, fb, tokens_after, z_vec, q_raw, phi_f, phi_sq, es_use, keys, o_vec)
        return decision, a_star, p_cal, wants, tokens_after

    def state_size_bytes(self) -> int:
        return self._packer.size

    def serialize_state(self) -> bytes:
        n_p, metas, zq_flat = _pack_pending_multi(self.pending_z, self.step_count, self.c, self.n_humans)
        n_aut, mon_floats = self.monitor.pack_fields()
        wq: list[int] = []
        hq: list[int] = []
        wscale = p18.WEIGHT_QUANT_SCALE
        for k in range(self.c):
            wk, hk = self.W[k], self.H[k]
            for j in range(self.dim):
                wq.append(_q_i16(wk[j], wscale))
                hq.append(_q_log2_u8(hk[j]))
        m_type = TYPE_SINGLE_NL_MULTI if self.use_nl else TYPE_SINGLE_LIN_MULTI
        floats: list[float] = list(self.lam_dual) + mon_floats
        u8s: list[int] = hq + metas
        if self.use_nl:
            floats.append(self.sketch.base_n)
            floats.extend(self.sketch.base)
            u8s.extend(self.sketch.pack_u8())
        floats.extend(self.norm.mu)
        floats.extend(self.norm.var)
        if self.temp is not None:
            floats.extend(self.temp.pack_floats())
        return self._packer.pack(
            p18.STATE_MAGIC,
            p18.STATE_VERSION,
            m_type,
            self.c,
            self.d_raw,
            self._flags_byte(),
            n_p,
            self.n_humans,
            self.rr_next,
            self.step_count,
            self.norm.n_seen,
            n_aut,
            *floats,
            *wq,
            *zq_flat,
            *u8s,
        )

    def restore_state(self, data: bytes) -> None:
        if len(data) != self._packer.size:
            raise ValueError(f"SingleMultiL2D state size {len(data)} != {self._packer.size}")
        vals = self._packer.unpack(data)
        magic, ver, m_type, c, d_raw, flags, n_p, n_h, rr_next, step_count, norm_n, n_aut = vals[:12]
        exp_type = TYPE_SINGLE_NL_MULTI if self.use_nl else TYPE_SINGLE_LIN_MULTI
        if magic != p18.STATE_MAGIC or ver != p18.STATE_VERSION or m_type != exp_type:
            raise ValueError(f"invalid header: magic={magic!r} ver={ver} type={m_type}")
        if c != self.c or d_raw != self.d_raw or flags != self._flags_byte() or n_h != self.n_humans:
            raise ValueError("incompatible SingleMultiL2D dimensions/flags")
        if rr_next >= self.n_humans:
            raise ValueError(f"invalid rr_next={rr_next}")

        pos = 12
        lam_ds = [float(v) for v in vals[pos : pos + self.n_humans]]
        pos += self.n_humans
        for ld in lam_ds:
            if (not math.isfinite(ld)) or ld < -1e-6 or ld > p18.DUAL_MAX_RISK + 1e-3:
                raise ValueError(f"invalid lam_dual={ld}")

        n_mon_f = 1 + 2 * self.n_humans * self.c
        mon_floats = vals[pos : pos + n_mon_f]
        pos += n_mon_f

        sk_base_n = 0.0
        sk_base: tuple[float, ...] = ()
        if self.use_nl:
            sk_base_n = float(vals[pos])
            pos += 1
            sk_base = vals[pos : pos + c]
            pos += c

        n_mean = vals[pos : pos + d_raw]
        pos += d_raw
        n_var = vals[pos : pos + d_raw]
        pos += d_raw
        if any(not math.isfinite(v) for v in n_mean) or any((not math.isfinite(v)) or v < 0.0 for v in n_var):
            raise ValueError("invalid normalizer state")

        t_floats: tuple[float, ...] = ()
        if self.temp is not None:
            t_floats = vals[pos : pos + 2]
            pos += 2

        n_w = c * self.dim
        wq = vals[pos : pos + n_w]
        pos += n_w
        n_pz = _PENDING_SLOTS * c
        zq_flat = vals[pos : pos + n_pz]
        pos += n_pz
        hq = vals[pos : pos + n_w]
        pos += n_w
        metas = vals[pos : pos + _PENDING_SLOTS]
        pos += _PENDING_SLOTS
        sk_u8 = vals[pos:] if self.use_nl else ()

        pending_restored = _restore_pending_multi(n_p, metas, zq_flat, step_count, c, self.n_humans)
        self.monitor.unpack_fields(n_aut, mon_floats)
        if self.temp is not None:
            self.temp.restore_floats(t_floats)
        if self.use_nl:
            if (not math.isfinite(sk_base_n)) or sk_base_n < 0.0:
                raise ValueError("invalid sketch base_n")
            if any((not math.isfinite(v)) or v < 0.0 for v in sk_base):
                raise ValueError("invalid sketch base counts")
            self.sketch.restore_u8(sk_u8, sk_base_n, list(sk_base), step_count)

        inv_w = 1.0 / p18.WEIGHT_QUANT_SCALE
        for k in range(c):
            base = k * self.dim
            self.W[k] = [wq[base + j] * inv_w for j in range(self.dim)]
            self.H[k] = [_U8_LOG2_LUT[hq[base + j]] for j in range(self.dim)]
        self.norm.n_seen = norm_n
        self.norm.mu = list(n_mean)
        self.norm.var = list(n_var)
        self.lam_dual = [max(0.0, min(p18.DUAL_MAX_RISK, ld)) for ld in lam_ds]
        self.pending_z = pending_restored
        self.step_count = step_count
        self.rr_next = rr_next


class GatedMultiL2D:
    """8 KB 5-Expert Dimension-Aware Multi-Human Specialist Learning-to-Defer & EM Anti-Poisoning Learner."""

    def __init__(
        self,
        n_classes: int,
        d_raw: int,
        n_humans: int = p18.M_HUMANS,
        gate_enabled: bool = True,
        use_cont: bool = True,
        use_ent: bool = True,
        use_temp: bool = True,
        risk_aware: bool = True,
        mon_mode: str = MON_MODE_MATRIX,
        use_lcb: bool = True,
        use_defer_eta: bool = True,
        use_denoise_em: bool = True,
        oracle_router: bool = False,
        dual_mode: str = DUAL_MODE_PI,
        lr_lin: float = p18.MB_LR_LIN_FAST,
        gamma_lf: float = p18.MB_GAMMA_LIN_FAST,
        lr_lin_slow: float = p18.MB_LR_LIN_SLOW,
        gamma_ls: float = p18.MB_GAMMA_LIN_SLOW,
        lr_nl: float = 1.3,
        lam0_nl: float = 1.5,
        gamma_cf: float = p18.MB_GAMMA_CF,
        gamma_cs: float = p18.MB_GAMMA_CS,
        eta_i: float = 0.014,
        alpha_share: float = p18.MB_ALPHA_SHARE,
        n_rff_pairs: int = p18.RFF_NUM_PAIRS,
        rff_scale: float = p18.RFF_SCALE,
        ent_buckets: int = p18.ENTITY_BUCKETS,
        human_delay: int = p18.HUMAN_DELAY,
    ) -> None:
        if n_classes < 2 or d_raw < 1 or n_humans < 1 or lr_lin <= 0.0 or lr_nl <= 0.0 or lam0_nl <= 0.0 or eta_i < 0.0:
            raise ValueError("invalid GatedMultiL2D parameters")
        if dual_mode not in _DUAL_MODE_CODE or mon_mode not in _MON_MODE_CODE or not (0 <= human_delay <= _PENDING_SLOTS):
            raise ValueError("invalid dual_mode, mon_mode, or human_delay")

        self.c = n_classes
        self.d_raw = d_raw
        self.n_humans = n_humans
        self.cw = p18.class_miss_weights(n_classes)
        self.gate_enabled = gate_enabled
        self.use_cont = use_cont and gate_enabled
        self.use_ent = use_ent and gate_enabled
        self.risk_aware = risk_aware
        self.mon_mode = mon_mode
        self.use_lcb = use_lcb
        self.use_defer_eta = use_defer_eta
        self.use_denoise_em = use_denoise_em
        self.oracle_router = oracle_router
        self.dual_mode = dual_mode
        self.use_temp = use_temp and dual_mode not in (DUAL_MODE_NEVER, DUAL_MODE_PERIODIC_RR)
        self.eta_i = eta_i
        self.k_p = p18.PI_KP_RATIO * eta_i
        self.alpha_share = alpha_share
        self.human_delay = human_delay
        self.ent_key_min = p18.ent_key_min(d_raw)

        self.lr_lf = lr_lin
        self.gamma_lf = gamma_lf
        self.l2_lf = 1.0 - p18.NEWTON_L2_RATE * (1.0 - gamma_lf)
        self.lr_ls = lr_lin_slow
        self.gamma_ls = gamma_ls
        self.l2_ls = 1.0 - p18.NEWTON_L2_RATE * (1.0 - gamma_ls)
        self.lr_cf = lr_nl
        self.gamma_cf = gamma_cf
        self.l2_cf = 1.0 - p18.NEWTON_L2_RATE * (1.0 - gamma_cf)
        self.lr_cs = p18.MB_LR_CS_RATIO * lr_nl
        self.gamma_cs = gamma_cs
        self.l2_cs = 1.0 - p18.NEWTON_L2_RATE * (1.0 - gamma_cs)
        self.lr_ent = p18.MB_LR_ENT
        self.gamma_ent = p18.MB_GAMMA_ENT
        self.l2_ent = 1.0 - p18.NEWTON_L2_RATE * (1.0 - p18.MB_GAMMA_ENT)

        self.dim_l = 1 + d_raw
        self.dim_c = 1 + 2 * d_raw + 2 * n_rff_pairs
        self.dim_e = self.dim_l + 1

        self.lam_lf = p18.MB_LAM0_LIN_FAST * math.sqrt(self.dim_l / p18.DIM_REF)
        self.lam_ls = p18.MB_LAM0_LIN_SLOW * (self.dim_l / p18.DIM_REF)
        self.lam_cf = lam0_nl * math.sqrt(self.dim_c / p18.DIM_REF)
        self.lam_cs = lam0_nl * (self.dim_c / p18.DIM_REF)
        self.lam_ent = p18.MB_LAM0_ENT * math.sqrt(self.dim_e / p18.DIM_REF)

        self.norm = CausalNormalizer(d_raw)
        self.rff_mat = make_rff_matrix(d_raw, n_rff_pairs, rff_scale) if self.use_cont else ()
        self.sketch = BanditEntitySketchPosOnly(n_classes, d_raw, ent_buckets) if self.use_ent else None
        self.temp = OnlineTempScalerEM() if self.use_temp else None
        self.monitor = SpecialistCompetenceMonitor(
            n_humans, n_classes, mode=mon_mode, use_lcb=use_lcb,
            use_defer_eta=use_defer_eta, use_denoise_em=use_denoise_em,
        )

        self.n_base_exp = 1 if not gate_enabled else (2 + (2 if self.use_cont else 0))
        self.n_exp = self.n_base_exp + (1 if self.use_ent else 0)

        n_t = 2 if self.use_temp else 0
        n_pz = _PENDING_SLOTS * n_classes
        n_mon_f = 1 + 2 * n_humans * n_classes
        if not gate_enabled:
            n_w = n_classes * self.dim_l
            n_f = n_humans + n_mon_f + 2 * d_raw + n_t
            self._packer = struct.Struct(f"<2sBBBBBBBBIII{n_f}f{n_w + n_pz}h{n_w + _PENDING_SLOTS}B")
        else:
            n_wl = n_classes * self.dim_l
            n_wc = n_classes * self.dim_c
            n_we = n_classes * self.dim_e
            n_f = n_humans + n_mon_f + 2 * d_raw + self.n_exp + n_t + ((1 + n_classes) if self.use_ent else 0)
            n_h_i16 = 2 * n_wl + (2 * n_wc if self.use_cont else 0) + (n_we if self.use_ent else 0) + n_pz
            n_b_u8 = (
                2 * n_wl
                + (2 * n_wc if self.use_cont else 0)
                + (n_we if self.use_ent else 0)
                + _PENDING_SLOTS
                + (ent_buckets * (n_classes + 1) if self.use_ent else 0)
            )
            self._packer = struct.Struct(f"<2sBBBBBBBBIII{n_f}f{n_h_i16}h{n_b_u8}B")
        if self._packer.size > p18.STATE_CAP_BYTES:
            raise ValueError(f"GatedMultiL2D state {self._packer.size}B > {p18.STATE_CAP_BYTES}B")
        self.reset()

    def _flags_byte(self) -> int:
        if not self.gate_enabled:
            # Matches SingleMultiL2D(dim_scaled=True) BIT-FOR-BIT!
            return (
                1
                | (2 if self.use_temp else 0)
                | (4 if self.risk_aware else 0)
                | (_MON_MODE_CODE[self.mon_mode] << 3)
                | (_DUAL_MODE_CODE[self.dual_mode] << 5)
                | (128 if self.use_lcb else 0)
            )
        return (
            (1 if self.use_cont else 0)
            | (2 if self.use_ent else 0)
            | (4 if self.use_temp else 0)
            | (_MON_MODE_CODE[self.mon_mode] << 3)
            | (_DUAL_MODE_CODE[self.dual_mode] << 5)
            | (128 if self.use_lcb else 0)
        )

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
        # Lazy zero-ULP entity activation: entity weight starts at 0.0 so purely continuous
        # streams execute BIT-FOR-BIT identical IEEE-754 arithmetic to gated_noent!
        if self.use_ent:
            base_w = 1.0 / self.n_base_exp
            self.weights = [base_w] * self.n_base_exp + [0.0]
        else:
            self.weights = [1.0 / self.n_exp] * self.n_exp
        self.lam_dual = [0.0] * self.n_humans
        self.pending_z: deque[tuple[int, int, list[float]]] = deque()
        self.step_count = 0
        self.rr_next = 0
        self.last_w_lin = 1.0
        self.last_w_cont = 0.0
        self.last_w_ent = 0.0

    def _effective_weights(self, active_mask: list[bool]) -> list[float]:
        ws = self.weights
        ent_idx = self.n_exp - 1
        # Lazy activation of entity weight without mutating self.weights during read-only decide()
        if self.use_ent and active_mask[ent_idx] and ws[ent_idx] == 0.0:
            w_ent_init = 1.0 / self.n_exp
            scale = 1.0 - w_ent_init
            return [w * scale for w in ws[:ent_idx]] + [w_ent_init]
        if all(active_mask) and (not self.use_ent or ws[ent_idx] > 0.0):
            return list(ws)
        inact = sum(ws[i] for i, act in enumerate(active_mask) if not act)
        if inact == 0.0:
            # Pure continuous stream with lazy ws[ent_idx] == 0.0 -> exact 1.0 factor, zero ULP drift!
            return [(ws[i] if active_mask[i] else 0.0) for i in range(self.n_exp)]
        act_mass = 1.0 - inact
        if act_mass <= 1e-12:
            n_act = sum(1 for a in active_mask if a)
            return [(1.0 / n_act if a else 0.0) for a in active_mask]
        inv_a = 1.0 / act_mass
        return [(ws[i] * inv_a if active_mask[i] else 0.0) for i in range(self.n_exp)]

    def _eval_all(self, x: tuple[float, ...], tokens: list[float] | tuple[float, ...], oracle_etas=None):
        phi_l = self.norm.features(x)
        phi_lsq = [v * v for v in phi_l]
        _, q_lf, _ = _bsm_eval(self.W_lf, self.H_lf, phi_l, phi_lsq, self.lam_lf)
        if not self.gate_enabled:
            if self.temp is not None:
                p_cal, z_vec = self.temp.calibrate(q_lf)
            else:
                p_cal = q_lf
                z_vec = OnlineTempScalerEM._log_probs(q_lf)
            decision, a_star, wants = _decide_multi_l2d(
                p_cal, self.cw, self.risk_aware, self.dual_mode, self.lam_dual,
                self.k_p, tokens, self.step_count, self.rr_next, self.monitor, oracle_etas,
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

        eff_w = self._effective_weights(active_mask)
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

        decision, a_star, wants = _decide_multi_l2d(
            p_cal, self.cw, self.risk_aware, self.dual_mode, self.lam_dual,
            self.k_p, tokens, self.step_count, self.rr_next, self.monitor, oracle_etas,
        )
        return (
            decision, a_star, p_cal, z_vec, wants, qlist, eff_w, active_mask,
            phi_l, phi_lsq, phi_c, phi_csq, escores, keys,
        )

    def decide(
        self,
        x: tuple[float, ...],
        tokens: list[float] | tuple[float, ...],
        oracle_etas=None,
    ) -> tuple[int, int, list[float], bool]:
        decision, a_star, p_cal, _, wants, _, _, _, _, _, _, _, _, _ = self._eval_all(x, tokens, oracle_etas)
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
        eta_em: list[float] | tuple[float, ...] | None = None,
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

        ent_idx = self.n_exp - 1
        if self.use_ent and active_mask[ent_idx] and self.weights[ent_idx] == 0.0:
            w_ent_init = 1.0 / self.n_exp
            scale = 1.0 - w_ent_init
            self.weights = [w * scale for w in self.weights[:ent_idx]] + [w_ent_init]

        eps = p18.PROB_EPS
        one_m = 1.0 - eps
        inv_cm1 = 1.0 / (self.c - 1)
        active_idxs = [i for i, act in enumerate(active_mask) if act]
        inact_mass = sum(self.weights[i] for i in range(self.n_exp) if not active_mask[i])
        act_mass = 1.0 if inact_mass == 0.0 else max(1e-12, 1.0 - inact_mass)
        inv_act = 1.0 if inact_mass == 0.0 else (1.0 / act_mass)

        log_posts: list[tuple[int, float]] = []
        max_lp = -1e30
        for i in active_idxs:
            ql = qlist[i]
            assert ql is not None
            if mode == "human":
                assert eta_em is not None
                p_ev = 0.0
                for k in range(self.c):
                    ek = eta_em[k]
                    p_ev += ql[k] * ((1.0 - ek) if k == fb else (ek * inv_cm1))
            else:
                pa = ql[a_taken]
                pa = eps if pa < eps else (one_m if pa > one_m else pa)
                p_ev = pa if fb == 1 else (1.0 - pa)
            if p_ev < eps:
                p_ev = eps
            rel_w = self.weights[i] if inact_mass == 0.0 else (self.weights[i] * inv_act)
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
            w_upd = one_ma * (ev * inv_z) + share
            self.weights[i] = w_upd if inact_mass == 0.0 else (act_mass * w_upd)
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
                if q_target[fb] >= p18.SKETCH_CLEAN_POST_MIN:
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

    def observe_delayed_human(
        self,
        x_old: tuple[float, ...],
        y_tilde: int,
        oracle_eta_vec: tuple[float, ...] | list[float] | None = None,
    ) -> None:
        if not (0 <= y_tilde < self.c):
            raise ValueError(f"invalid delayed human class {y_tilde}")
        if not self.pending_z:
            raise ValueError("delayed human label arrived with empty pending_z queue")
        t_due, m_old, z_old = self.pending_z.popleft()
        if t_due > self.step_count:
            raise ValueError(f"delayed label matured early: due {t_due} > step {self.step_count}")

        beta_cal = math.exp(self.temp.theta) if self.temp is not None else 1.0
        beta_aud = p18.MON_BETA_AUD_CAP if beta_cal > p18.MON_BETA_AUD_CAP else beta_cal
        p_audit = _softmax_scaled(z_old, beta_aud)
        p_saved = _softmax_scaled(z_old, beta_cal)

        if oracle_eta_vec is None and not self.oracle_router:
            self.monitor.update(m_old, p_audit, y_tilde)
            eta_em = self.monitor.em_eta(m_old)
        else:
            assert oracle_eta_vec is not None
            eta_em = list(oracle_eta_vec)

        _, _, p_cur, _, _, qlist, _, active_mask, phi_l, phi_lsq, phi_c, phi_csq, escores, keys = self._eval_all(
            x_old, (0.0,) * self.n_humans
        )
        q_target = _em_posterior_vec(p_cur, y_tilde, eta_em)
        q_saved = _em_posterior_vec(p_saved, y_tilde, eta_em)

        if self.temp is not None:
            self.temp.update_human_em(z_old, p_saved, q_saved)

        self._update_experts_and_gate(
            "human", y_tilde, -1, qlist, active_mask, phi_l, phi_lsq, phi_c, phi_csq, escores, keys,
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
        tokens_after: list[float] | tuple[float, ...],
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
        oracle_eta_vec=None,
    ) -> None:
        self._record_effective_weights(eff_w)
        self.lam_dual = _update_lam_pi_vec(self.lam_dual, self.dual_mode, self.eta_i, tokens_after)
        self.norm.update(x)
        if decision < 0:
            m = p18.defer_expert_index(decision)
            if self.dual_mode == DUAL_MODE_PERIODIC_RR:
                self.rr_next = (self.rr_next + 1) % self.n_humans
            if self.human_delay == 0:
                if feedback is None:
                    raise ValueError("human_delay=0 requires immediate human label")
                self.pending_z.append((self.step_count, m, z_vec))
                self.observe_delayed_human(x, feedback, oracle_eta_vec)
            else:
                self.pending_z.append((self.step_count + self.human_delay, m, z_vec))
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
        tokens_before: list[float] | tuple[float, ...],
        tokens_after: list[float] | tuple[float, ...],
        oracle_etas=None,
    ) -> None:
        _, _, _, z_vec, _, qlist, eff_w, active_mask, phi_l, phi_lsq, phi_c, phi_csq, escores, keys = self._eval_all(
            x, tokens_before, oracle_etas
        )
        o_vec = oracle_etas[p18.defer_expert_index(decision)] if (oracle_etas is not None and decision < 0) else None
        self._apply_step(
            x, decision, feedback, tokens_after, z_vec, qlist, eff_w, active_mask,
            phi_l, phi_lsq, phi_c, phi_csq, escores, keys, o_vec,
        )

    def decide_and_update(
        self,
        x: tuple[float, ...],
        tokens_before: list[float],
        y_true: int,
        y_humans: tuple[int, ...] | list[int],
        oracle_etas=None,
    ) -> tuple[int, int, list[float], bool, list[float]]:
        (
            decision, a_star, p_cal, z_vec, wants, qlist, eff_w, active_mask,
            phi_l, phi_lsq, phi_c, phi_csq, escores, keys,
        ) = self._eval_all(x, tokens_before, oracle_etas)
        tokens_after = list(tokens_before)
        if decision < 0:
            m = p18.defer_expert_index(decision)
            tokens_after[m] -= 1.0
            fb = y_humans[m] if self.human_delay == 0 else None
            o_vec = oracle_etas[m] if oracle_etas is not None else None
        else:
            fb = 1 if decision == y_true else 0
            o_vec = None
        self._apply_step(
            x, decision, fb, tokens_after, z_vec, qlist, eff_w, active_mask,
            phi_l, phi_lsq, phi_c, phi_csq, escores, keys, o_vec,
        )
        return decision, a_star, p_cal, wants, tokens_after

    def state_size_bytes(self) -> int:
        return self._packer.size

    def serialize_state(self) -> bytes:
        n_p, metas, zq_flat = _pack_pending_multi(self.pending_z, self.step_count, self.c, self.n_humans)
        n_aut, mon_floats = self.monitor.pack_fields()
        wscale = p18.WEIGHT_QUANT_SCALE
        if not self.gate_enabled:
            wq: list[int] = []
            hq: list[int] = []
            for k in range(self.c):
                for j in range(self.dim_l):
                    wq.append(_q_i16(self.W_lf[k][j], wscale))
                    hq.append(_q_log2_u8(self.H_lf[k][j]))
            floats: list[float] = list(self.lam_dual) + mon_floats + list(self.norm.mu) + list(self.norm.var)
            if self.temp is not None:
                floats.extend(self.temp.pack_floats())
            return self._packer.pack(
                p18.STATE_MAGIC,
                p18.STATE_VERSION,
                TYPE_GATED_MULTI,
                self.c,
                self.d_raw,
                self._flags_byte(),
                n_p,
                self.n_humans,
                self.rr_next,
                self.step_count,
                self.norm.n_seen,
                n_aut,
                *floats,
                *wq,
                *zq_flat,
                *hq,
                *metas,
            )

        wq = []
        hq = []
        for W_mat, H_mat, dim in ((self.W_lf, self.H_lf, self.dim_l), (self.W_ls, self.H_ls, self.dim_l)):
            for k in range(self.c):
                for j in range(dim):
                    wq.append(_q_i16(W_mat[k][j], wscale))
                    hq.append(_q_log2_u8(H_mat[k][j]))
        if self.use_cont:
            for W_mat, H_mat in ((self.W_cf, self.H_cf), (self.W_cs, self.H_cs)):
                for k in range(self.c):
                    for j in range(self.dim_c):
                        wq.append(_q_i16(W_mat[k][j], wscale))
                        hq.append(_q_log2_u8(H_mat[k][j]))
        if self.use_ent:
            for k in range(self.c):
                for j in range(self.dim_e):
                    wq.append(_q_i16(self.W_es[k][j], wscale))
                    hq.append(_q_log2_u8(self.H_es[k][j]))

        floats = list(self.lam_dual) + mon_floats + list(self.weights)
        u8s = hq + metas
        if self.use_ent:
            floats.append(self.sketch.base_n)
            floats.extend(self.sketch.base)
            u8s.extend(self.sketch.pack_u8())
        floats.extend(self.norm.mu)
        floats.extend(self.norm.var)
        if self.temp is not None:
            floats.extend(self.temp.pack_floats())

        return self._packer.pack(
            p18.STATE_MAGIC,
            p18.STATE_VERSION,
            TYPE_GATED_MULTI,
            self.c,
            self.d_raw,
            self._flags_byte(),
            n_p,
            self.n_humans,
            self.rr_next,
            self.step_count,
            self.norm.n_seen,
            n_aut,
            *floats,
            *wq,
            *zq_flat,
            *u8s,
        )

    def restore_state(self, data: bytes) -> None:
        if len(data) != self._packer.size:
            raise ValueError(f"GatedMultiL2D state size {len(data)} != {self._packer.size}")
        vals = self._packer.unpack(data)
        magic, ver, m_type, c, d_raw, flags, n_p, n_h, rr_next, step_count, norm_n, n_aut = vals[:12]
        if magic != p18.STATE_MAGIC or ver != p18.STATE_VERSION or m_type != TYPE_GATED_MULTI:
            raise ValueError(f"invalid header: magic={magic!r} ver={ver} type={m_type}")
        if c != self.c or d_raw != self.d_raw or flags != self._flags_byte() or n_h != self.n_humans:
            raise ValueError("incompatible GatedMultiL2D dimensions/flags")
        if rr_next >= self.n_humans:
            raise ValueError(f"invalid rr_next={rr_next}")

        pos = 12
        lam_ds = [float(v) for v in vals[pos : pos + self.n_humans]]
        pos += self.n_humans
        for ld in lam_ds:
            if (not math.isfinite(ld)) or ld < -1e-6 or ld > p18.DUAL_MAX_RISK + 1e-3:
                raise ValueError(f"invalid lam_dual={ld}")

        n_mon_f = 1 + 2 * self.n_humans * self.c
        mon_floats = vals[pos : pos + n_mon_f]
        pos += n_mon_f

        ws: list[float] = [1.0]
        if self.gate_enabled:
            ws = [float(v) for v in vals[pos : pos + self.n_exp]]
            pos += self.n_exp
            if any((not math.isfinite(w)) or w < -1e-6 or w > 1.0 + 1e-4 for w in ws):
                raise ValueError(f"invalid gate weights: {ws}")
            if abs(sum(ws) - 1.0) > 1e-3:
                raise ValueError(f"gate weights do not sum to 1: {ws}")

        sk_base_n = 0.0
        sk_base: tuple[float, ...] = ()
        if self.use_ent:
            sk_base_n = float(vals[pos])
            pos += 1
            sk_base = vals[pos : pos + c]
            pos += c

        n_mean = vals[pos : pos + d_raw]
        pos += d_raw
        n_var = vals[pos : pos + d_raw]
        pos += d_raw
        if any(not math.isfinite(v) for v in n_mean) or any((not math.isfinite(v)) or v < 0.0 for v in n_var):
            raise ValueError("invalid normalizer state")

        t_floats: tuple[float, ...] = ()
        if self.temp is not None:
            t_floats = vals[pos : pos + 2]
            pos += 2

        inv_w = 1.0 / p18.WEIGHT_QUANT_SCALE
        n_wl = c * self.dim_l
        n_wc = c * self.dim_c
        n_we = c * self.dim_e
        n_pz = _PENDING_SLOTS * c

        if not self.gate_enabled:
            wq = vals[pos : pos + n_wl]
            pos += n_wl
            zq_flat = vals[pos : pos + n_pz]
            pos += n_pz
            hq = vals[pos : pos + n_wl]
            pos += n_wl
            metas = vals[pos : pos + _PENDING_SLOTS]
            pending_restored = _restore_pending_multi(n_p, metas, zq_flat, step_count, c, self.n_humans)
            self.monitor.unpack_fields(n_aut, mon_floats)
            if self.temp is not None:
                self.temp.restore_floats(t_floats)
            for k in range(c):
                b = k * self.dim_l
                self.W_lf[k] = [wq[b + j] * inv_w for j in range(self.dim_l)]
                self.H_lf[k] = [_U8_LOG2_LUT[hq[b + j]] for j in range(self.dim_l)]
            self.norm.n_seen = norm_n
            self.norm.mu = list(n_mean)
            self.norm.var = list(n_var)
            self.lam_dual = [max(0.0, min(p18.DUAL_MAX_RISK, ld)) for ld in lam_ds]
            self.pending_z = pending_restored
            self.step_count = step_count
            self.rr_next = rr_next
            return

        n_w_all = 2 * n_wl + (2 * n_wc if self.use_cont else 0) + (n_we if self.use_ent else 0)
        wq_all = vals[pos : pos + n_w_all]
        pos += n_w_all
        zq_flat = vals[pos : pos + n_pz]
        pos += n_pz
        hq_all = vals[pos : pos + n_w_all]
        pos += n_w_all
        metas = vals[pos : pos + _PENDING_SLOTS]
        pos += _PENDING_SLOTS
        sk_u8 = vals[pos:] if self.use_ent else ()

        pending_restored = _restore_pending_multi(n_p, metas, zq_flat, step_count, c, self.n_humans)
        self.monitor.unpack_fields(n_aut, mon_floats)
        if self.temp is not None:
            self.temp.restore_floats(t_floats)
        if self.use_ent:
            if (not math.isfinite(sk_base_n)) or sk_base_n < 0.0:
                raise ValueError("invalid sketch base_n")
            if any((not math.isfinite(v)) or v < 0.0 for v in sk_base):
                raise ValueError("invalid sketch base counts")
            self.sketch.restore_u8(sk_u8, sk_base_n, list(sk_base), step_count)

        off = 0
        for W_mat, H_mat, dim in ((self.W_lf, self.H_lf, self.dim_l), (self.W_ls, self.H_ls, self.dim_l)):
            for k in range(c):
                b = off + k * dim
                W_mat[k] = [wq_all[b + j] * inv_w for j in range(dim)]
                H_mat[k] = [_U8_LOG2_LUT[hq_all[b + j]] for j in range(dim)]
            off += c * dim
        if self.use_cont:
            for W_mat, H_mat in ((self.W_cf, self.H_cf), (self.W_cs, self.H_cs)):
                for k in range(c):
                    b = off + k * self.dim_c
                    W_mat[k] = [wq_all[b + j] * inv_w for j in range(self.dim_c)]
                    H_mat[k] = [_U8_LOG2_LUT[hq_all[b + j]] for j in range(self.dim_c)]
                off += c * self.dim_c
        if self.use_ent:
            for k in range(c):
                b = off + k * self.dim_e
                self.W_es[k] = [wq_all[b + j] * inv_w for j in range(self.dim_e)]
                self.H_es[k] = [_U8_LOG2_LUT[hq_all[b + j]] for j in range(self.dim_e)]

        self.weights = [0.0 if w < 0.0 else w for w in ws]
        self.norm.n_seen = norm_n
        self.norm.mu = list(n_mean)
        self.norm.var = list(n_var)
        self.lam_dual = [max(0.0, min(p18.DUAL_MAX_RISK, ld)) for ld in lam_ds]
        self.pending_z = pending_restored
        self.step_count = step_count
        self.rr_next = rr_next


def run_e018_stream_cost(
    model: SingleMultiL2D | GatedMultiL2D,
    rows: tuple[tuple[tuple[float, ...], int], ...],
    ds_name: str,
    split_name: str,
    n_classes: int,
) -> float:
    """Fast strictly causal multi-human specialist evaluation returning mean total cost (for DEV selection)."""
    model.reset()
    cw = p18.class_miss_weights(n_classes)
    n_h = p18.M_HUMANS
    tokens = [p18.TOKEN_INIT] * n_h
    pending: deque[tuple[int, tuple[float, ...], int, tuple[float, ...] | None]] = deque()
    is_oracle = getattr(model, "oracle_router", False)
    tot_cost = 0.0

    for t, (x, y_true) in enumerate(rows):
        while pending and pending[0][0] <= t:
            _, x_old, y_tilde_old, o_vec_old = pending.popleft()
            model.observe_delayed_human(x_old, y_tilde_old, o_vec_old)

        for m in range(n_h):
            nt = tokens[m] + p18.BUDGET_PER_HUMAN
            tokens[m] = p18.TOKEN_CAP if nt > p18.TOKEN_CAP else nt

        true_etas = p18.true_specialist_eta_matrix(t, n_classes)
        oracle_arg = true_etas if is_oracle else None
        y_humans = [0] * n_h
        h_errs = [False] * n_h
        for m in range(n_h):
            yh, he = p18.sample_specialist_label(ds_name, split_name, t, m, y_true, n_classes)
            y_humans[m] = yh
            h_errs[m] = he

        decision, _, _, _, tokens = model.decide_and_update(x, tokens, y_true, y_humans, oracle_arg)
        if decision < 0:
            m = p18.defer_expert_index(decision)
            tot_cost += p18.COST_REVIEW + (cw[y_true] if h_errs[m] else 0.0)
            if p18.HUMAN_DELAY > 0:
                pending.append((t + p18.HUMAN_DELAY, x, y_humans[m], true_etas[m] if is_oracle else None))
        else:
            if decision != y_true:
                tot_cost += cw[y_true]

    return tot_cost / len(rows)


def run_e018_blocks(
    model: SingleMultiL2D | GatedMultiL2D,
    rows: tuple[tuple[tuple[float, ...], int], ...],
    ds_name: str,
    split_name: str,
    n_classes: int,
    block_size: int,
    start_row_offset: int,
    model_name: str,
) -> list[dict[str, Any]]:
    """Run strictly causal multi-human specialist stream and return per-block metric rows."""
    model.reset()
    cw = p18.class_miss_weights(n_classes)
    n_h = p18.M_HUMANS
    tokens = [p18.TOKEN_INIT] * n_h
    pending: deque[tuple[int, tuple[float, ...], int, tuple[float, ...] | None]] = deque()
    is_oracle = getattr(model, "oracle_router", False)
    peak_b = model.state_size_bytes()
    if peak_b > p18.STATE_CAP_BYTES:
        raise ValueError(f"{model_name} state {peak_b}B > {p18.STATE_CAP_BYTES}B")

    n_blocks = len(rows) // block_size
    out_rows: list[dict[str, Any]] = []
    tot_def_per_h = [0] * n_h

    for b in range(n_blocks):
        s0 = b * block_size
        s1 = s0 + block_size
        swapped_flag = 1 if ((s0 // p18.SHIFT_PERIOD) % 2 == 1) else 0
        late_half_flag = 1 if ((s0 % p18.SHIFT_PERIOD) >= (p18.SHIFT_PERIOD // 2)) else 0

        b_cost = 0.0
        b_def_h = [0] * n_h
        b_right_spec = 0
        b_stv = 0
        b_crit_tot = 0
        b_crit_miss = 0
        b_eta_spec = 0.0
        b_eta_weak = 0.0
        b_wl = 0.0
        b_wc = 0.0
        b_we = 0.0

        for idx in range(s0, s1):
            x, y_true = rows[idx]
            while pending and pending[0][0] <= idx:
                _, x_old, y_tilde_old, o_vec_old = pending.popleft()
                model.observe_delayed_human(x_old, y_tilde_old, o_vec_old)

            for m in range(n_h):
                nt = tokens[m] + p18.BUDGET_PER_HUMAN
                tokens[m] = p18.TOKEN_CAP if nt > p18.TOKEN_CAP else nt

            true_etas = p18.true_specialist_eta_matrix(idx, n_classes)
            oracle_arg = true_etas if is_oracle else None

            # Record sample-weighted true specialist vs weak competence estimate BEFORE step
            m_spec = 0 if true_etas[0][y_true] <= 0.05 else 1
            m_weak = 1 - m_spec
            if is_oracle:
                b_eta_spec += true_etas[m_spec][y_true]
                b_eta_weak += true_etas[m_weak][y_true]
            else:
                b_eta_spec += model.monitor.eta[m_spec][y_true]
                b_eta_weak += model.monitor.eta[m_weak][y_true]

            y_humans = [0] * n_h
            h_errs = [False] * n_h
            for m in range(n_h):
                yh, he = p18.sample_specialist_label(ds_name, split_name, idx, m, y_true, n_classes)
                y_humans[m] = yh
                h_errs[m] = he

            decision, _, _, wants, tokens = model.decide_and_update(x, tokens, y_true, y_humans, oracle_arg)
            is_crit = cw[y_true] > 1.5
            if is_crit:
                b_crit_tot += 1

            if decision < 0:
                m = p18.defer_expert_index(decision)
                b_def_h[m] += 1
                tot_def_per_h[m] += 1
                if true_etas[m][y_true] <= 0.05:
                    b_right_spec += 1
                b_cost += p18.COST_REVIEW + (cw[y_true] if h_errs[m] else 0.0)
                if is_crit and h_errs[m]:
                    b_crit_miss += 1
                if p18.HUMAN_DELAY > 0:
                    pending.append((idx + p18.HUMAN_DELAY, x, y_humans[m], true_etas[m] if is_oracle else None))
            else:
                if wants:
                    b_stv += 1
                if decision != y_true:
                    b_cost += cw[y_true]
                    if is_crit:
                        b_crit_miss += 1

            b_wl += model.last_w_lin
            b_wc += model.last_w_cont
            b_we += model.last_w_ent

        b_def_tot = b_def_h[0] + b_def_h[1]
        out_rows.append(
            {
                "dataset": ds_name,
                "block_id": b,
                "start_row": start_row_offset + s0,
                "end_row": start_row_offset + s1,
                "swapped": swapped_flag,
                "late_half": late_half_flag,
                "model": model_name,
                "cost": b_cost / block_size,
                "def_h0_rate": b_def_h[0] / block_size,
                "def_h1_rate": b_def_h[1] / block_size,
                "n_def": b_def_tot,
                "n_right_spec": b_right_spec,
                "starved_rate": b_stv / block_size,
                "eta_spec_hat": b_eta_spec / block_size,
                "eta_weak_hat": b_eta_weak / block_size,
                "n_crit_tot": b_crit_tot,
                "n_crit_miss": b_crit_miss,
                "peak_B": peak_b,
                "w_lin": b_wl / block_size,
                "w_cont": b_wc / block_size,
                "w_ent": b_we / block_size,
            }
        )

    n_total = n_blocks * block_size
    cap_rate = p18.max_allowed_per_human_rate(n_total)
    for m in range(n_h):
        if (tot_def_per_h[m] / n_total) > cap_rate:
            raise AssertionError(
                f"per-specialist budget violation on {ds_name}/{model_name} desk H{m}: "
                f"{tot_def_per_h[m]/n_total:.6f} > {cap_rate:.6f}"
            )
    return out_rows
