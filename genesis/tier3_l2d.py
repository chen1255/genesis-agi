"""E019 8 KB 4-Domain 3-Tier Heterogeneous Human Team Learning-to-Defer
& Automatic Generalist-vs-Specialist Discovery.

Python 3.12 standard library ONLY (zero third-party dependencies).
Implements strictly causal 3-tier multi-human routing & class-conditional EM anti-poisoning
under a hard 8,192 B recoverable binary state cap (`b"GJ"` v1) across covtype (C=7, d=12),
rialto (C=10, d=27), insects (C=6, d=33), and gasdrift (C=6, d=32):
  - Tier3HierarchicalBMAMonitor: self-verified BMA-gated Hierarchical Empirical-Bayes monitor
    maintaining per-class specialist cells `(eta[m][k], h[m][k])`, desk-level generalist
    parameters `(eta_bar[m], h_bar[m])`, and a single 4 B Fixed-Share Bayes factor `g_gen[m]`
    per desk (`+12 B` total) updated by exact prequential likelihood ratio `L_gen(m) vs L_spec(m)`.
    Automatically discovers Senior Chief `H2` as a universal generalist (instant `C`-class transfer)
    while keeping sharp per-class rotating specialty on `H0/H1`. Also cleanly supports E018 flat
    `M x C`, E017 scalar, static non-forgetting, and E016 naive ablation modes.
  - SingleTier3L2D (types 1 & 2): single-timescale linear or joint Quad+RFF12 + PosOnly
    EntitySketch upgraded with Tier3HierarchicalBMAMonitor, exact KKT multi-tier PI router,
    per-expert class-conditional EM anti-poisoning, 8 B OnlineTempScalerEM, triple 4 B budget-blind
    PI queue controllers, and 10-slot int16 `pending_z` queue.
  - GatedTier3L2D (type 3): 8 KB 5-expert dimension-aware Fixed-Share Modular Multi-Representation
    learner with lazy zero-ULP key-presence EntitySketch gating (exact `+0.00000` dilution tax on
    continuous domains `insects` and `gasdrift`), Tier3HierarchicalBMAMonitor, exact KKT multi-tier
    PI router, per-expert class-conditional EM, 8 B temp scaler, triple 4 B PI controllers, and
    10-slot queue (worst-case rialto: <= 8,192 B). When `gate_enabled=False`, collapses BIT-FOR-BIT
    to `SingleTier3L2D(c, d_raw, use_nl=False, lr=lr_lin, gamma=gamma_lf, lam0=1.0, dim_scaled=True, ...)`.
"""

from __future__ import annotations

import math
import struct
from collections import deque
from typing import Any

from genesis import protocol19 as p19
from genesis.fallible_l2d import (
    OnlineTempScalerEM,
    _bsm_upd_soft_target,
    _q_i16,
    _softmax_scaled,
)
from genesis.multi_human_l2d import _em_posterior_vec
from genesis.multiclass_bandit import _bsm_eval, _bsm_upd_bandit
from genesis.multiclass_bandit_ph import BanditEntitySketchPosOnly, _quad_rff_phi
from genesis.multiclass_stream import (
    CausalNormalizer,
    _U8_LOG2_LUT,
    _q_log2_u8,
    make_rff_matrix,
)

TYPE_SINGLE_LIN_TIER3 = 1
TYPE_SINGLE_NL_TIER3 = 2
TYPE_GATED_TIER3 = 3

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

MON_MODE_HIER_BMA = "hier_bma"
MON_MODE_FLAT = "flat_matrix"
MON_MODE_SCALAR = "scalar"
MON_MODE_STATIC = "static"
MON_MODE_NAIVE = "naive"

_MON_MODE_CODE = {
    MON_MODE_HIER_BMA: 0,
    MON_MODE_FLAT: 1,
    MON_MODE_SCALAR: 2,
    MON_MODE_STATIC: 3,
    MON_MODE_NAIVE: 4,
}

_PENDING_SLOTS = p19.HUMAN_DELAY  # 10 in-flight tickets max


def _pack_pending_tier3(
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
    scale = p19.LOGIT_QUANT_SCALE
    for t_due, m, z_vec in pending:
        delta = t_due - step_count
        if not (0 <= delta <= _PENDING_SLOTS):
            raise ValueError(f"invalid pending due_delta {delta}")
        if not (0 <= m < n_humans):
            raise ValueError(f"invalid pending desk_m {m}")
        metas.append(delta | (m << 4))
        for v in z_vec:
            zq_flat.append(_q_i16(v, scale))
    for _ in range(_PENDING_SLOTS - n_p):
        metas.append(0)
        zq_flat.extend([0] * n_classes)
    return n_p, metas, zq_flat


def _restore_pending_tier3(
    n_p: int,
    metas: tuple[int, ...] | list[int],
    zq_flat: tuple[int, ...] | list[int],
    step_count: int,
    n_classes: int,
    n_humans: int,
) -> deque[tuple[int, int, list[float]]]:
    if not (0 <= n_p <= _PENDING_SLOTS):
        raise ValueError(f"invalid n_pending {n_p}")
    inv_s = 1.0 / p19.LOGIT_QUANT_SCALE
    out: deque[tuple[int, int, list[float]]] = deque()
    for i in range(n_p):
        meta = int(metas[i])
        delta = meta & 0x0F
        m = meta >> 4
        if not (0 <= delta <= _PENDING_SLOTS):
            raise ValueError(f"invalid pending delta {delta}")
        if not (0 <= m < n_humans):
            raise ValueError(f"invalid pending desk_m {m}")
        base = i * n_classes
        z_vec = [zq_flat[base + k] * inv_s for k in range(n_classes)]
        out.append((step_count + delta, m, z_vec))
    return out


class Tier3HierarchicalBMAMonitor:
    """Self-verified BMA-Gated Hierarchical Empirical-Bayes Competence Monitor.

    Maintains for each human desk m in {0..M-1}:
      - Per-class specialist layer: (eta[m][k], h[m][k]) for k in {0..C-1}
      - Desk-level generalist layer: (eta_bar[m], h_bar[m])
      - Fixed-Share generalist posterior: g_gen[m] in [0, 1] (+12 B for M=3)
    """

    def __init__(
        self,
        n_humans: int,
        n_classes: int,
        mode: str = MON_MODE_HIER_BMA,
        use_lcb: bool = True,
        use_defer_eta: bool = True,
        use_denoise_em: bool = True,
        lcb_c: float | None = None,
    ) -> None:
        if n_humans < 1:
            raise ValueError(f"n_humans must be >= 1, got {n_humans}")
        if n_classes < 2:
            raise ValueError(f"n_classes must be >= 2, got {n_classes}")
        if mode not in _MON_MODE_CODE:
            raise ValueError(f"unknown mon_mode: {mode}")
        self.m = n_humans
        self.c = n_classes
        self.mode = mode
        if lcb_c is not None:
            default_lcb = lcb_c
        elif mode == MON_MODE_FLAT:
            default_lcb = p19.MON_LCB_C_FLAT_E018
        else:
            default_lcb = p19.MON_LCB_C
        self.lcb_c = default_lcb if (use_lcb and mode in (MON_MODE_HIER_BMA, MON_MODE_FLAT)) else 0.0
        self.kappa_0 = p19.MON_KAPPA_0 if mode == MON_MODE_HIER_BMA else 0.0
        self.alpha_gen = p19.MON_ALPHA_GEN if mode == MON_MODE_HIER_BMA else 0.0
        self.use_defer_eta = use_defer_eta and (mode != MON_MODE_NAIVE)
        self.use_denoise_em = use_denoise_em and (mode != MON_MODE_NAIVE)
        self.gamma = 1.0 if mode == MON_MODE_STATIC else p19.MON_GAMMA
        self.h_max = 1e9 if mode == MON_MODE_STATIC else p19.MON_H_MAX
        self.h_bar_gamma = 1.0 if mode == MON_MODE_STATIC else p19.MON_H_BAR_GAMMA
        self.h_bar_max = 1e9 if mode == MON_MODE_STATIC else p19.MON_H_BAR_MAX
        self.idle_decay = (
            p19.MON_IDLE_H_DECAY if mode in (MON_MODE_HIER_BMA, MON_MODE_FLAT) else 1.0
        )
        self.reset()

    def reset(self) -> None:
        init_v = 0.0 if self.mode == MON_MODE_NAIVE else p19.MON_ETA_INIT
        self.eta: list[list[float]] = [[init_v] * self.c for _ in range(self.m)]
        self.h: list[list[float]] = [[0.0] * self.c for _ in range(self.m)]
        self.eta_bar: list[float] = [init_v] * self.m
        self.h_bar: list[float] = [0.0] * self.m
        if self.mode == MON_MODE_SCALAR:
            init_g = 1.0
        elif self.mode == MON_MODE_HIER_BMA:
            init_g = p19.MON_G_GEN_INIT
        else:
            init_g = 0.0
        self.g_gen: list[float] = [init_g] * self.m
        self.n_aut: int = 0
        self.acc_ema: float = 0.5

    def is_qualified(self) -> bool:
        return self.n_aut >= p19.MON_MIN_AUT and self.acc_ema >= p19.MON_MIN_ACC

    def observe_reality(self, reward_bit: int) -> None:
        self.n_aut += 1
        alpha = max(p19.MON_ACC_EMA_FLOOR, 1.0 / self.n_aut)
        self.acc_ema += alpha * (float(reward_bit) - self.acc_ema)

    def step_tick(self) -> None:
        if self.idle_decay < 1.0:
            d = self.idle_decay
            for m in range(self.m):
                hm = self.h[m]
                for k in range(self.c):
                    hm[k] *= d

    def kappa_prior(self, desk_m: int) -> float:
        if self.mode != MON_MODE_HIER_BMA or self.kappa_0 <= 0.0:
            return 0.0
        hb = self.h_bar[desk_m]
        if hb <= 1e-12:
            return 0.0
        return self.kappa_0 * self.g_gen[desk_m] * (hb / (hb + p19.MON_H_BAR_SHRINK))

    def eb_eta_and_h(self, desk_m: int) -> tuple[list[float], list[float]]:
        if self.mode == MON_MODE_NAIVE:
            return [0.0] * self.c, [0.0] * self.c
        if self.mode == MON_MODE_SCALAR:
            return [self.eta_bar[desk_m]] * self.c, [self.h_bar[desk_m]] * self.c
        em = self.eta[desk_m]
        hm = self.h[desk_m]
        kp = self.kappa_prior(desk_m)
        if kp <= 1e-12:
            return list(em), list(hm)
        eb = self.eta_bar[desk_m]
        eta_out: list[float] = []
        h_out: list[float] = []
        for k in range(self.c):
            hk = hm[k]
            denom = hk + kp
            eta_out.append((hk * em[k] + kp * eb) / denom)
            h_out.append(denom)
        return eta_out, h_out

    def routing_eta_vec(self, desk_m: int) -> list[float]:
        if not self.use_defer_eta:
            return [0.0] * self.c
        base, h_eff = self.eb_eta_and_h(desk_m)
        if self.lcb_c > 0.0:
            c_opt = self.lcb_c
            return [max(p19.MON_ETA_MIN, base[k] - c_opt / math.sqrt(h_eff[k] + 0.5)) for k in range(self.c)]
        return base

    def em_eta_vec(self, desk_m: int) -> list[float]:
        if not self.use_denoise_em:
            return [0.0] * self.c
        base, h_eff = self.eb_eta_and_h(desk_m)
        if self.mode in (MON_MODE_HIER_BMA, MON_MODE_FLAT, MON_MODE_STATIC):
            sh = p19.MON_EM_SHRINK
            return [base[k] * (h_eff[k] / (h_eff[k] + sh)) for k in range(self.c)]
        return base

    def update(self, desk_m: int, p_audit: list[float], y_tilde: int) -> None:
        if self.mode == MON_MODE_NAIVE or not self.is_qualified():
            return
        c = self.c
        inv_cm1 = 1.0 / (c - 1)

        if self.mode == MON_MODE_SCALAR:
            eps_s = p19.SCALAR_EPS_AUDIT
            py_s = (1.0 - eps_s) * p_audit[y_tilde] + eps_s / c
            eb = self.eta_bar[desk_m]
            Ls = max(1e-6, (1.0 - eb) * py_s + eb * inv_cm1 * (1.0 - py_s))
            gs = (inv_cm1 * (1.0 - py_s) - py_s) / Ls
            hb_new = p19.SCALAR_GAMMA * self.h_bar[desk_m] + gs * gs
            step_s = max(-p19.SCALAR_STEP_CLIP, min(p19.SCALAR_STEP_CLIP, gs / (hb_new + p19.SCALAR_H_PRIOR)))
            nv = max(p19.MON_ETA_MIN, min(p19.MON_ETA_MAX, eb + step_s))
            self.eta_bar[desk_m] = nv
            self.h_bar[desk_m] = hb_new
            self.eta[desk_m] = [nv] * c
            self.h[desk_m] = [hb_new] * c
            return

        eps_a = p19.MON_EPS_AUDIT
        u_a = eps_a / c
        pa = [(1.0 - eps_a) * pk + u_a for pk in p_audit]
        py_a = pa[y_tilde]

        eb = self.eta_bar[desk_m]
        em = self.eta[desk_m]
        hm = self.h[desk_m]

        # 1. Exact prequential predictive likelihoods BEFORE updating desk parameters
        L_gen = max(1e-6, (1.0 - eb) * py_a + eb * inv_cm1 * (1.0 - py_a))
        L_spec = max(
            1e-6,
            sum(pa[k] * ((1.0 - em[k]) if k == y_tilde else (em[k] * inv_cm1)) for k in range(c)),
        )

        if self.mode == MON_MODE_HIER_BMA:
            g = self.g_gen[desk_m]
            num = g * L_gen
            den = num + (1.0 - g) * L_spec
            g_post = (num / den) if den > 1e-18 else g
            self.g_gen[desk_m] = (1.0 - self.alpha_gen) * g_post + 0.5 * self.alpha_gen

        # 2. Desk-level generalist bounded-Fisher update
        gs = (inv_cm1 * (1.0 - py_a) - py_a) / L_gen
        g2_s = min(p19.MON_H_STEP_CAP, 1.0 / max(0.05, eb * (1.0 - eb)))
        hb_new = min(self.h_bar_max, self.h_bar_gamma * self.h_bar[desk_m] + g2_s)
        step_s = max(
            -p19.MON_STEP_CLIP_BAR,
            min(p19.MON_STEP_CLIP_BAR, gs / (hb_new + p19.MON_H_BAR_PRIOR)),
        )
        self.eta_bar[desk_m] = max(p19.MON_ETA_MIN, min(p19.MON_ETA_MAX, eb + step_s))
        self.h_bar[desk_m] = hb_new

        # 3. Per-class specialist jointly-concave bounded-Fisher update
        inv_l = 1.0 / L_spec
        one_mg = 1.0 - self.gamma
        h_cap = p19.MON_H_STEP_CAP
        h_pri = p19.MON_H_PRIOR
        s_clip = p19.MON_STEP_CLIP
        for k in range(c):
            pk = pa[k]
            g_k = (-pk * inv_l) if k == y_tilde else ((pk * inv_cm1) * inv_l)
            loc_g = 1.0 - one_mg * pk
            g2 = pk * min(h_cap, 1.0 / max(0.05, em[k] * (1.0 - em[k])))
            hk = min(self.h_max, loc_g * hm[k] + g2)
            hm[k] = hk
            step = max(-s_clip, min(s_clip, g_k / (hk + h_pri)))
            em[k] = max(p19.MON_ETA_MIN, min(p19.MON_ETA_MAX, em[k] + step))

    def num_floats(self) -> int:
        return 1 + 2 * self.m * self.c + 3 * self.m

    def pack_fields(self) -> tuple[int, list[float]]:
        out: list[float] = [self.acc_ema]
        for m in range(self.m):
            out.extend(self.eta[m])
        for m in range(self.m):
            out.extend(self.h[m])
        out.extend(self.eta_bar)
        out.extend(self.h_bar)
        out.extend(self.g_gen)
        return self.n_aut, out

    def unpack_fields(self, n_aut: int, floats: tuple[float, ...] | list[float]) -> None:
        exp_n = self.num_floats()
        if len(floats) != exp_n:
            raise ValueError(f"monitor float count {len(floats)} != {exp_n}")
        if n_aut < 0:
            raise ValueError(f"invalid monitor n_aut={n_aut}")
        acc_ema = float(floats[0])
        if (not math.isfinite(acc_ema)) or acc_ema < -1e-4 or acc_ema > 1.0 + 1e-4:
            raise ValueError(f"invalid monitor acc_ema={acc_ema}")
        pos = 1
        etas: list[list[float]] = []
        for _ in range(self.m):
            row = [float(v) for v in floats[pos : pos + self.c]]
            pos += self.c
            for v in row:
                if (not math.isfinite(v)) or v < -1e-6 or v > p19.MON_ETA_MAX + 1e-3:
                    raise ValueError(f"invalid monitor eta={v}")
            etas.append([max(0.0, min(p19.MON_ETA_MAX, v)) for v in row])
        hs: list[list[float]] = []
        for _ in range(self.m):
            row = [float(v) for v in floats[pos : pos + self.c]]
            pos += self.c
            for v in row:
                if (not math.isfinite(v)) or v < -1e-6:
                    raise ValueError(f"invalid monitor h={v}")
            hs.append([max(0.0, v) for v in row])
        eb = [float(v) for v in floats[pos : pos + self.m]]
        pos += self.m
        for v in eb:
            if (not math.isfinite(v)) or v < -1e-6 or v > p19.MON_ETA_MAX + 1e-3:
                raise ValueError(f"invalid monitor eta_bar={v}")
        hb = [float(v) for v in floats[pos : pos + self.m]]
        pos += self.m
        for v in hb:
            if (not math.isfinite(v)) or v < -1e-6:
                raise ValueError(f"invalid monitor h_bar={v}")
        gg = [float(v) for v in floats[pos : pos + self.m]]
        for v in gg:
            if (not math.isfinite(v)) or v < -1e-4 or v > 1.0 + 1e-4:
                raise ValueError(f"invalid monitor g_gen={v}")
        self.n_aut = n_aut
        self.acc_ema = max(0.0, min(1.0, acc_ema))
        self.eta = etas
        self.h = hs
        self.eta_bar = [max(0.0, min(p19.MON_ETA_MAX, v)) for v in eb]
        self.h_bar = [max(0.0, v) for v in hb]
        self.g_gen = [max(0.0, min(1.0, v)) for v in gg]


def _choose_tier3_action(
    p_cal: list[float],
    cw: tuple[float, ...],
    tokens_before: list[float] | tuple[float, ...],
    dual_mode: str,
    risk_aware: bool,
    allow_chief: bool,
    lam_dual: list[float],
    k_p: float,
    step_count: int,
    rr_next: int,
    eta_routes: list[list[float]],
) -> tuple[int, int, bool]:
    """Select autonomous class a_star or best desk m in {0, 1, 2} via exact KKT multi-tier rule."""
    n_c = len(p_cal)
    n_h = len(lam_dual)
    avail_m = (0, 1, 2) if allow_chief else (0, 1)

    if risk_aware:
        w_bar = 0.0
        best_wp = -1.0
        a_star = 0
        for k in range(n_c):
            wp = cw[k] * p_cal[k]
            w_bar += wp
            if wp > best_wp:
                best_wp = wp
                a_star = k
        r_auto = w_bar - best_wp
    else:
        best_p = -1.0
        a_star = 0
        for k in range(n_c):
            pk = p_cal[k]
            if pk > best_p:
                best_p = pk
                a_star = k
        r_auto = 1.0 - best_p

    if dual_mode == DUAL_MODE_NEVER:
        return a_star, a_star, False

    if dual_mode == DUAL_MODE_PERIODIC_RR:
        if (step_count % p19.PERIODIC_MOD) in p19.PERIODIC_SLOTS:
            m_cand = p19.PERIODIC_RR_CYCLE[rr_next]
            if m_cand in avail_m and tokens_before[m_cand] >= 1.0:
                return p19.defer_action(m_cand), a_star, True
            return a_star, a_star, True
        return a_star, a_star, False

    best_m = -1
    best_surp = 0.0
    wanted_any = False
    for m in avail_m:
        ev = eta_routes[m]
        if risk_aware:
            e_m = 0.0
            for k in range(n_c):
                e_m += cw[k] * p_cal[k] * ev[k]
        else:
            e_m = 0.0
            for k in range(n_c):
                e_m += p_cal[k] * ev[k]
        r_m = p19.COST_REVIEW_BY_HUMAN[m] + e_m
        if dual_mode == DUAL_MODE_FIXED_CHOW:
            lam_eff = 0.0
        else:
            tgt_m = p19.TOKEN_TARGET[m]
            err_t = (tgt_m - tokens_before[m]) / tgt_m
            lam_eff = lam_dual[m] + k_p * err_t
            if lam_eff < 0.0:
                lam_eff = 0.0
        surp = r_auto - r_m - lam_eff
        if surp > 0.0:
            wanted_any = True
            if tokens_before[m] >= 1.0 and surp > best_surp:
                best_surp = surp
                best_m = m

    if best_m >= 0:
        return p19.defer_action(best_m), a_star, True
    return a_star, a_star, wanted_any


def _update_lam_pi_vec(
    lam_dual: list[float],
    dual_mode: str,
    eta_i: float,
    tokens_after: list[float] | tuple[float, ...],
) -> list[float]:
    if dual_mode != DUAL_MODE_PI:
        return list(lam_dual)
    out: list[float] = []
    for m, ld in enumerate(lam_dual):
        tgt_m = p19.TOKEN_TARGET[m]
        err = (tgt_m - tokens_after[m]) / tgt_m
        nl = ld + eta_i * err
        if nl < p19.DUAL_MIN:
            nl = p19.DUAL_MIN
        elif nl > p19.DUAL_MAX_RISK:
            nl = p19.DUAL_MAX_RISK
        out.append(nl)
    return out


class SingleTier3L2D:
    """Single-timescale linear (type 1) or monolithic NL (type 2) Tier-3 multi-human L2D learner."""

    def __init__(
        self,
        n_classes: int,
        d_raw: int,
        use_nl: bool = False,
        lr: float = 1.0,
        gamma: float = 0.99,
        lam0: float = 1.0,
        dim_scaled: bool = False,
        dual_mode: str = DUAL_MODE_PI,
        eta_i: float = 0.014,
        risk_aware: bool = True,
        use_temp: bool = True,
        mon_mode: str = MON_MODE_HIER_BMA,
        use_lcb: bool = True,
        use_defer_eta: bool = True,
        use_denoise_em: bool = True,
        allow_chief: bool = True,
        oracle_router: bool = False,
        human_delay: int = p19.HUMAN_DELAY,
    ) -> None:
        if dual_mode not in _DUAL_MODE_CODE:
            raise ValueError(f"unknown dual_mode: {dual_mode}")
        if not (0 <= human_delay <= _PENDING_SLOTS):
            raise ValueError(f"human_delay must be in 0..{_PENDING_SLOTS}, got {human_delay}")
        self.c = n_classes
        self.d_raw = d_raw
        self.n_humans = p19.M_HUMANS
        self.use_nl = use_nl
        self.lr = lr
        self.gamma = gamma
        self.lam0 = lam0
        self.dim_scaled = dim_scaled
        self.dual_mode = dual_mode
        self.eta_i = eta_i
        self.k_p = p19.PI_KP_RATIO * eta_i
        self.risk_aware = risk_aware
        self.use_temp = use_temp
        self.mon_mode = mon_mode
        self.use_lcb = use_lcb
        self.use_defer_eta = use_defer_eta
        self.use_denoise_em = use_denoise_em
        self.allow_chief = allow_chief
        self.oracle_router = oracle_router
        self.human_delay = human_delay
        self.cw = p19.class_miss_weights(n_classes)
        self.ent_key_min = p19.ent_key_min(d_raw)

        self.dim_l = 1 + d_raw
        self.dim_c = 1 + 2 * d_raw + 2 * p19.RFF_NUM_PAIRS
        self.dim = (self.dim_c + 1) if use_nl else self.dim_l
        self.lam = (lam0 * math.sqrt(self.dim / p19.DIM_REF)) if dim_scaled else lam0
        self.l2_pull = 1.0 - p19.NEWTON_L2_RATE * (1.0 - gamma)

        self.norm = CausalNormalizer(d_raw)
        self.rff_mat = make_rff_matrix(d_raw, p19.RFF_NUM_PAIRS, p19.RFF_SCALE) if use_nl else ()
        self.sketch = BanditEntitySketchPosOnly(n_classes, d_raw, p19.ENTITY_BUCKETS) if use_nl else None
        self.temp = OnlineTempScalerEM() if use_temp else None
        self.monitor = Tier3HierarchicalBMAMonitor(
            self.n_humans,
            n_classes,
            mode=mon_mode,
            use_lcb=use_lcb,
            use_defer_eta=use_defer_eta,
            use_denoise_em=use_denoise_em,
        )
        self._packer = self._make_packer()
        self.reset()

    def _flags_bytes(self) -> tuple[int, int]:
        f1 = (
            (_DUAL_MODE_CODE[self.dual_mode] & 0x03)
            | ((_MON_MODE_CODE[self.mon_mode] & 0x07) << 2)
            | ((1 if self.risk_aware else 0) << 5)
            | ((1 if self.use_temp else 0) << 6)
            | ((1 if self.allow_chief else 0) << 7)
        )
        f2 = (
            (1 if self.use_lcb else 0)
            | ((1 if self.use_defer_eta else 0) << 1)
            | ((1 if self.use_denoise_em else 0) << 2)
            | ((1 if self.oracle_router else 0) << 3)
        )
        return f1, f2

    def _make_packer(self) -> struct.Struct:
        n_w = self.c * self.dim
        n_pz = _PENDING_SLOTS * self.c
        n_mon_f = self.monitor.num_floats()
        n_f = self.n_humans + n_mon_f + 2 * self.d_raw + (2 if self.use_temp else 0)
        n_u8 = n_w + _PENDING_SLOTS
        if self.use_nl:
            n_f += 1 + self.c
            n_u8 += len(self.sketch.pack_u8())
        return struct.Struct(f"<2sBBBBBBBBBIII{n_f}f{n_w}h{n_pz}h{n_u8}B")

    def reset(self) -> None:
        self.norm.reset()
        if self.sketch is not None:
            self.sketch.reset()
        if self.temp is not None:
            self.temp.reset()
        self.monitor.reset()
        self.W = [[0.0] * self.dim for _ in range(self.c)]
        self.H = [[0.0] * self.dim for _ in range(self.c)]
        self.lam_dual: list[float] = [0.0] * self.n_humans
        self.pending_z: deque[tuple[int, int, list[float]]] = deque()
        self.step_count: int = 0
        self.rr_next: int = 0
        self.last_w_lin: float = 0.0 if self.use_nl else 1.0
        self.last_w_cont: float = 1.0 if self.use_nl else 0.0
        self.last_w_ent: float = 0.0

    def _features(self, x: tuple[float, ...]) -> tuple[list[float], list[float], list[float] | None, list[int] | None]:
        phi_l = self.norm.features(x)
        if not self.use_nl:
            return phi_l, [v * v for v in phi_l], None, None
        phi_c = _quad_rff_phi(phi_l, self.rff_mat)
        escores, keys = self.sketch.class_scores_and_keys(x)
        es_use = escores if len(keys) >= self.ent_key_min else [0.0] * self.c
        return phi_c, [v * v for v in phi_c], es_use, keys

    def _eval(
        self,
        x: tuple[float, ...],
        tokens_before: list[float] | tuple[float, ...],
        oracle_etas: tuple[tuple[float, ...], ...] | None = None,
    ) -> tuple[int, int, list[float], list[float], bool, list[float], list[float], list[float], list[float] | None, list[int] | None]:
        phi_f, phi_sq, es_use, keys = self._features(x)
        _, q_raw, _ = _bsm_eval(self.W, self.H, phi_f, phi_sq, self.lam, es_use)
        if self.temp is not None:
            p_cal, z_vec = self.temp.calibrate(q_raw)
        else:
            p_cal = list(q_raw)
            z_vec = [math.log(max(p19.PROB_EPS, v)) for v in q_raw]
        if self.oracle_router and oracle_etas is not None:
            eta_routes = [list(oracle_etas[m]) for m in range(self.n_humans)]
        else:
            eta_routes = [self.monitor.routing_eta_vec(m) for m in range(self.n_humans)]
        decision, a_star, wants = _choose_tier3_action(
            p_cal, self.cw, tokens_before, self.dual_mode, self.risk_aware,
            self.allow_chief, self.lam_dual, self.k_p, self.step_count, self.rr_next, eta_routes,
        )
        return decision, a_star, p_cal, z_vec, wants, q_raw, phi_f, phi_sq, es_use, keys

    def decide(
        self,
        x: tuple[float, ...],
        tokens_before: list[float] | tuple[float, ...],
        oracle_etas: tuple[tuple[float, ...], ...] | None = None,
    ) -> tuple[int, int, list[float], bool]:
        decision, a_star, p_cal, _, wants, _, _, _, _, _ = self._eval(x, tokens_before, oracle_etas)
        return decision, a_star, p_cal, wants

    def observe_delayed_human(
        self,
        x_old: tuple[float, ...],
        y_tilde: int,
        oracle_eta_vec: tuple[float, ...] | list[float] | None = None,
    ) -> None:
        if not self.pending_z:
            raise ValueError("observe_delayed_human called with empty pending_z queue")
        t_due, m_old, z_old = self.pending_z.popleft()
        if t_due > self.step_count:
            raise ValueError(f"delayed ticket due at {t_due} popped early at step {self.step_count}")

        beta_cal = math.exp(self.temp.theta) if self.temp is not None else 1.0
        p_audit = _softmax_scaled(z_old, min(p19.MON_BETA_AUD_CAP, beta_cal))
        p_saved = _softmax_scaled(z_old, beta_cal)

        if not self.oracle_router:
            self.monitor.update(m_old, p_audit, y_tilde)
            eta_em = self.monitor.em_eta_vec(m_old)
        else:
            if oracle_eta_vec is None:
                raise ValueError("oracle_router requires oracle_eta_vec on delayed observation")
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
            if q_target[y_tilde] >= p19.SKETCH_CLEAN_POST_MIN:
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
        oracle_eta_vec: tuple[float, ...] | list[float] | None = None,
    ) -> None:
        self.lam_dual = _update_lam_pi_vec(self.lam_dual, self.dual_mode, self.eta_i, tokens_after)
        self.norm.update(x)
        if decision < 0:
            m = p19.defer_expert_index(decision)
            if self.dual_mode == DUAL_MODE_PERIODIC_RR:
                self.rr_next = (self.rr_next + 1) % len(p19.PERIODIC_RR_CYCLE)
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
        oracle_etas: tuple[tuple[float, ...], ...] | None = None,
    ) -> None:
        _, _, _, z_vec, _, q_raw, phi_f, phi_sq, es_use, keys = self._eval(x, tokens_before, oracle_etas)
        o_vec = oracle_etas[p19.defer_expert_index(decision)] if (oracle_etas is not None and decision < 0) else None
        self._apply_step(x, decision, feedback, tokens_after, z_vec, q_raw, phi_f, phi_sq, es_use, keys, o_vec)

    def decide_and_update(
        self,
        x: tuple[float, ...],
        tokens_before: list[float],
        y_true: int,
        y_humans: tuple[int, ...] | list[int],
        oracle_etas: tuple[tuple[float, ...], ...] | None = None,
    ) -> tuple[int, int, list[float], bool, list[float]]:
        decision, a_star, p_cal, z_vec, wants, q_raw, phi_f, phi_sq, es_use, keys = self._eval(
            x, tokens_before, oracle_etas
        )
        tokens_after = list(tokens_before)
        if decision < 0:
            m = p19.defer_expert_index(decision)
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
        n_p, metas, zq_flat = _pack_pending_tier3(self.pending_z, self.step_count, self.c, self.n_humans)
        n_aut, mon_floats = self.monitor.pack_fields()
        wq: list[int] = []
        hq: list[int] = []
        wscale = p19.WEIGHT_QUANT_SCALE
        for k in range(self.c):
            wk, hk = self.W[k], self.H[k]
            for j in range(self.dim):
                wq.append(_q_i16(wk[j], wscale))
                hq.append(_q_log2_u8(hk[j]))
        m_type = TYPE_SINGLE_NL_TIER3 if self.use_nl else TYPE_SINGLE_LIN_TIER3
        f1, f2 = self._flags_bytes()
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
            p19.STATE_MAGIC,
            p19.STATE_VERSION,
            m_type,
            self.c,
            self.d_raw,
            f1,
            f2,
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
            raise ValueError(f"SingleTier3L2D state size {len(data)} != {self._packer.size}")
        vals = self._packer.unpack(data)
        magic, ver, m_type, c, d_raw, f1, f2, n_p, n_h, rr_next, step_count, norm_n, n_aut = vals[:13]
        exp_type = TYPE_SINGLE_NL_TIER3 if self.use_nl else TYPE_SINGLE_LIN_TIER3
        exp_f1, exp_f2 = self._flags_bytes()
        if magic != p19.STATE_MAGIC or ver != p19.STATE_VERSION or m_type != exp_type:
            raise ValueError(f"invalid header: magic={magic!r} ver={ver} type={m_type}")
        if c != self.c or d_raw != self.d_raw or f1 != exp_f1 or f2 != exp_f2 or n_h != self.n_humans:
            raise ValueError("incompatible SingleTier3L2D dimensions/flags")
        if rr_next >= len(p19.PERIODIC_RR_CYCLE):
            raise ValueError(f"invalid rr_next={rr_next}")

        pos = 13
        lam_ds = [float(v) for v in vals[pos : pos + self.n_humans]]
        pos += self.n_humans
        for ld in lam_ds:
            if (not math.isfinite(ld)) or ld < -1e-6 or ld > p19.DUAL_MAX_RISK + 1e-3:
                raise ValueError(f"invalid lam_dual={ld}")

        n_mon_f = self.monitor.num_floats()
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
        n_pz = _PENDING_SLOTS * c
        wq = vals[pos : pos + n_w]
        pos += n_w
        zq_flat = vals[pos : pos + n_pz]
        pos += n_pz
        hq = vals[pos : pos + n_w]
        pos += n_w
        metas = vals[pos : pos + _PENDING_SLOTS]
        pos += _PENDING_SLOTS
        sk_u8 = vals[pos:] if self.use_nl else ()

        pending_restored = _restore_pending_tier3(n_p, metas, zq_flat, step_count, c, self.n_humans)
        self.monitor.unpack_fields(n_aut, mon_floats)
        if self.temp is not None:
            self.temp.restore_floats(t_floats)
        if self.use_nl:
            if (not math.isfinite(sk_base_n)) or sk_base_n < 0.0:
                raise ValueError("invalid sketch base_n")
            if any((not math.isfinite(v)) or v < 0.0 for v in sk_base):
                raise ValueError("invalid sketch base counts")
            self.sketch.restore_u8(sk_u8, sk_base_n, list(sk_base), step_count)

        inv_w = 1.0 / p19.WEIGHT_QUANT_SCALE
        for k in range(c):
            b = k * self.dim
            self.W[k] = [wq[b + j] * inv_w for j in range(self.dim)]
            self.H[k] = [_U8_LOG2_LUT[hq[b + j]] for j in range(self.dim)]
        self.norm.n_seen = norm_n
        self.norm.mu = list(n_mean)
        self.norm.var = list(n_var)
        self.lam_dual = [max(0.0, min(p19.DUAL_MAX_RISK, ld)) for ld in lam_ds]
        self.pending_z = pending_restored
        self.step_count = step_count
        self.rr_next = rr_next


class GatedTier3L2D:
    """8 KB 5-expert Fixed-Share Modular Multi-Representation Tier-3 Multi-Human L2D Learner (type 3).

    Features:
      - Lazy zero-ULP key-presence EntitySketch gating (exact `+0.00000` tax on continuous streams).
      - Tier3HierarchicalBMAMonitor (automatic Generalist-vs-Specialist BMA discovery).
      - Exact KKT Multi-Tier PI queue-length routing across (H0, H1, H2).
      - When `gate_enabled=False`, collapses BIT-FOR-BIT to `SingleTier3L2D(use_nl=False, dim_scaled=True)`.
    """

    def __init__(
        self,
        n_classes: int,
        d_raw: int,
        gate_enabled: bool = True,
        use_cont: bool = True,
        use_ent: bool = True,
        lr_lin: float = p19.MB_LR_LIN_FAST,
        gamma_lf: float = p19.MB_GAMMA_LIN_FAST,
        lr_nl: float = 1.0,
        lam0_nl: float = 2.0,
        dual_mode: str = DUAL_MODE_PI,
        eta_i: float = 0.014,
        risk_aware: bool = True,
        use_temp: bool = True,
        mon_mode: str = MON_MODE_HIER_BMA,
        use_lcb: bool = True,
        use_defer_eta: bool = True,
        use_denoise_em: bool = True,
        allow_chief: bool = True,
        oracle_router: bool = False,
        human_delay: int = p19.HUMAN_DELAY,
    ) -> None:
        if dual_mode not in _DUAL_MODE_CODE:
            raise ValueError(f"unknown dual_mode: {dual_mode}")
        if not (0 <= human_delay <= _PENDING_SLOTS):
            raise ValueError(f"human_delay must be in 0..{_PENDING_SLOTS}, got {human_delay}")
        self.c = n_classes
        self.d_raw = d_raw
        self.n_humans = p19.M_HUMANS
        self.gate_enabled = gate_enabled
        self.use_cont = use_cont and gate_enabled
        self.use_ent = use_ent and gate_enabled
        self.lr_lin = lr_lin
        self.gamma_lf = gamma_lf
        self.lr_nl = lr_nl
        self.lam0_nl = lam0_nl
        self.dual_mode = dual_mode
        self.eta_i = eta_i
        self.k_p = p19.PI_KP_RATIO * eta_i
        self.risk_aware = risk_aware
        self.use_temp = use_temp
        self.mon_mode = mon_mode
        self.use_lcb = use_lcb
        self.use_defer_eta = use_defer_eta
        self.use_denoise_em = use_denoise_em
        self.allow_chief = allow_chief
        self.oracle_router = oracle_router
        self.human_delay = human_delay
        self.cw = p19.class_miss_weights(n_classes)
        self.ent_key_min = p19.ent_key_min(d_raw)

        self.dim_l = 1 + d_raw
        self.dim_c = 1 + 2 * d_raw + 2 * p19.RFF_NUM_PAIRS
        self.dim_e = self.dim_l + 1

        self.lam_lf = p19.MB_LAM0_LIN_FAST * math.sqrt(self.dim_l / p19.DIM_REF)
        self.lam_ls = p19.MB_LAM0_LIN_SLOW * (self.dim_l / p19.DIM_REF)
        self.lam_cf = lam0_nl * math.sqrt(self.dim_c / p19.DIM_REF)
        self.lam_cs = lam0_nl * (self.dim_c / p19.DIM_REF)
        self.lam_ent = p19.MB_LAM0_ENT * math.sqrt(self.dim_e / p19.DIM_REF)

        self.l2_lf = 1.0 - p19.NEWTON_L2_RATE * (1.0 - gamma_lf)
        self.l2_ls = 1.0 - p19.NEWTON_L2_RATE * (1.0 - p19.MB_GAMMA_LIN_SLOW)
        self.l2_cf = 1.0 - p19.NEWTON_L2_RATE * (1.0 - p19.MB_GAMMA_CF)
        self.l2_cs = 1.0 - p19.NEWTON_L2_RATE * (1.0 - p19.MB_GAMMA_CS)
        self.l2_ent = 1.0 - p19.NEWTON_L2_RATE * (1.0 - p19.MB_GAMMA_ENT)

        self.norm = CausalNormalizer(d_raw)
        self.rff_mat = make_rff_matrix(d_raw, p19.RFF_NUM_PAIRS, p19.RFF_SCALE) if self.use_cont else ()
        self.sketch = BanditEntitySketchPosOnly(n_classes, d_raw, p19.ENTITY_BUCKETS) if self.use_ent else None
        self.temp = OnlineTempScalerEM() if use_temp else None
        self.monitor = Tier3HierarchicalBMAMonitor(
            self.n_humans,
            n_classes,
            mode=mon_mode,
            use_lcb=use_lcb,
            use_defer_eta=use_defer_eta,
            use_denoise_em=use_denoise_em,
        )

        # Expert slot ordering matches E018 exactly:
        #   0=lf, 1=ls, [2=cf, 3=cs if use_cont], [last=ent if use_ent]
        self.idx_cf = 2 if self.use_cont else -1
        self.idx_cs = 3 if self.use_cont else -1
        self.idx_ent = (4 if self.use_cont else 2) if self.use_ent else -1
        self.n_exp = 1 if not gate_enabled else (2 + (2 if self.use_cont else 0) + (1 if self.use_ent else 0))

        self._packer = self._make_packer()
        self.reset()

    def _flags_bytes(self) -> tuple[int, int]:
        f1 = (
            (_DUAL_MODE_CODE[self.dual_mode] & 0x03)
            | ((_MON_MODE_CODE[self.mon_mode] & 0x07) << 2)
            | ((1 if self.gate_enabled else 0) << 5)
            | ((1 if self.use_cont else 0) << 6)
            | ((1 if self.use_ent else 0) << 7)
        )
        f2 = (
            (1 if self.risk_aware else 0)
            | ((1 if self.use_temp else 0) << 1)
            | ((1 if self.allow_chief else 0) << 2)
            | ((1 if self.use_lcb else 0) << 3)
            | ((1 if self.use_defer_eta else 0) << 4)
            | ((1 if self.use_denoise_em else 0) << 5)
            | ((1 if self.oracle_router else 0) << 6)
        )
        return f1, f2

    def _make_packer(self) -> struct.Struct:
        n_wl = self.c * self.dim_l
        n_wc = self.c * self.dim_c
        n_we = self.c * self.dim_e
        n_pz = _PENDING_SLOTS * self.c
        n_mon_f = self.monitor.num_floats()
        if not self.gate_enabled:
            n_w = n_wl
            n_f = self.n_humans + n_mon_f + 2 * self.d_raw + (2 if self.use_temp else 0)
            n_u8 = n_w + _PENDING_SLOTS
            return struct.Struct(f"<2sBBBBBBBBBIII{n_f}f{n_w}h{n_pz}h{n_u8}B")
        n_w = 2 * n_wl + (2 * n_wc if self.use_cont else 0) + (n_we if self.use_ent else 0)
        n_f = self.n_humans + n_mon_f + self.n_exp + 2 * self.d_raw + (2 if self.use_temp else 0)
        n_u8 = n_w + _PENDING_SLOTS
        if self.use_ent:
            n_f += 1 + self.c
            n_u8 += len(self.sketch.pack_u8())
        return struct.Struct(f"<2sBBBBBBBBBIII{n_f}f{n_w}h{n_pz}h{n_u8}B")

    def reset(self) -> None:
        self.norm.reset()
        if self.sketch is not None:
            self.sketch.reset()
        if self.temp is not None:
            self.temp.reset()
        self.monitor.reset()
        self.W_lf = [[0.0] * self.dim_l for _ in range(self.c)]
        self.H_lf = [[0.0] * self.dim_l for _ in range(self.c)]
        self.W_ls = [[0.0] * self.dim_l for _ in range(self.c)] if self.gate_enabled else []
        self.H_ls = [[0.0] * self.dim_l for _ in range(self.c)] if self.gate_enabled else []
        self.W_cf = [[0.0] * self.dim_c for _ in range(self.c)] if self.use_cont else []
        self.H_cf = [[0.0] * self.dim_c for _ in range(self.c)] if self.use_cont else []
        self.W_cs = [[0.0] * self.dim_c for _ in range(self.c)] if self.use_cont else []
        self.H_cs = [[0.0] * self.dim_c for _ in range(self.c)] if self.use_cont else []
        self.W_es = [[0.0] * self.dim_e for _ in range(self.c)] if self.use_ent else []
        self.H_es = [[0.0] * self.dim_e for _ in range(self.c)] if self.use_ent else []

        if not self.gate_enabled:
            self.weights = [1.0]
        elif self.use_ent:
            # Lazy zero-ULP EntitySketch init: 0.0 weight until first step with len(keys) >= ent_key_min
            n_base = self.n_exp - 1
            self.weights = [1.0 / n_base] * n_base + [0.0]
        else:
            self.weights = [1.0 / self.n_exp] * self.n_exp

        self.lam_dual: list[float] = [0.0] * self.n_humans
        self.pending_z: deque[tuple[int, int, list[float]]] = deque()
        self.step_count: int = 0
        self.rr_next: int = 0
        self.last_w_lin: float = 1.0 if not self.gate_enabled else (self.weights[0] + self.weights[1])
        self.last_w_cont: float = 0.0 if not self.use_cont else (self.weights[self.idx_cf] + self.weights[self.idx_cs])
        self.last_w_ent: float = 0.0

    def _eval_mix(self, x: tuple[float, ...]) -> dict[str, Any]:
        phi_l = self.norm.features(x)
        phi_lsq = [v * v for v in phi_l]
        _, q_lf, _ = _bsm_eval(self.W_lf, self.H_lf, phi_l, phi_lsq, self.lam_lf)
        if not self.gate_enabled:
            if self.temp is not None:
                p_cal, z_vec = self.temp.calibrate(q_lf)
            else:
                p_cal = list(q_lf)
                z_vec = [math.log(max(p19.PROB_EPS, v)) for v in q_lf]
            return {
                "p_cal": p_cal,
                "z_vec": z_vec,
                "q_lf": q_lf,
                "phi_l": phi_l,
                "phi_lsq": phi_lsq,
            }

        _, q_ls, _ = _bsm_eval(self.W_ls, self.H_ls, phi_l, phi_lsq, self.lam_ls)
        q_list: list[list[float] | None] = [q_lf, q_ls]
        active: list[bool] = [True, True]

        phi_c: list[float] | None = None
        phi_csq: list[float] | None = None
        if self.use_cont:
            phi_c = _quad_rff_phi(phi_l, self.rff_mat)
            phi_csq = [v * v for v in phi_c]
            _, q_cf, _ = _bsm_eval(self.W_cf, self.H_cf, phi_c, phi_csq, self.lam_cf)
            _, q_cs, _ = _bsm_eval(self.W_cs, self.H_cs, phi_c, phi_csq, self.lam_cs)
            q_list.extend([q_cf, q_cs])
            active.extend([True, True])

        escores: list[float] | None = None
        keys: list[int] | None = None
        if self.use_ent:
            escores, keys = self.sketch.class_scores_and_keys(x)
            if len(keys) >= self.ent_key_min:
                _, q_es, _ = _bsm_eval(self.W_es, self.H_es, phi_l, phi_lsq, self.lam_ent, escores)
                q_list.append(q_es)
                active.append(True)
            else:
                q_list.append(None)
                active.append(False)

        if self.use_ent and active[self.idx_ent] and self.weights[self.idx_ent] == 0.0:
            n_prev = self.n_exp - 1
            sc = n_prev / float(self.n_exp)
            eff_w = [w * sc for w in self.weights[:-1]] + [1.0 / self.n_exp]
        else:
            inact = 0.0
            for i in range(self.n_exp):
                if not active[i]:
                    inact += self.weights[i]
            if inact == 0.0:
                eff_w = [self.weights[i] if active[i] else 0.0 for i in range(self.n_exp)]
            else:
                inv_a = 1.0 / max(1e-12, 1.0 - inact)
                eff_w = [(self.weights[i] * inv_a) if active[i] else 0.0 for i in range(self.n_exp)]

        q_mix = [0.0] * self.c
        for i in range(self.n_exp):
            if active[i]:
                wi = eff_w[i]
                qi = q_list[i]
                for k in range(self.c):
                    q_mix[k] += wi * qi[k]

        if self.temp is not None:
            p_cal, z_vec = self.temp.calibrate(q_mix)
        else:
            p_cal = q_mix
            z_vec = [math.log(max(p19.PROB_EPS, v)) for v in q_mix]

        return {
            "p_cal": p_cal,
            "z_vec": z_vec,
            "q_list": q_list,
            "active": active,
            "eff_w": eff_w,
            "phi_l": phi_l,
            "phi_lsq": phi_lsq,
            "phi_c": phi_c,
            "phi_csq": phi_csq,
            "escores": escores,
            "keys": keys,
        }

    def _update_gate_and_experts(
        self,
        info: dict[str, Any],
        mode: str,
        fb: int,
        a_taken: int,
        q_target: list[float] | None = None,
        eta_em: list[float] | None = None,
    ) -> None:
        if not self.gate_enabled:
            if mode == "human":
                _bsm_upd_soft_target(
                    self.W_lf, self.H_lf, info["phi_l"], info["phi_lsq"], info["q_lf"],
                    q_target, self.lr_lin, self.gamma_lf, self.lam_lf, self.l2_lf,
                )
            else:
                _bsm_upd_bandit(
                    self.W_lf, self.H_lf, info["phi_l"], info["phi_lsq"], info["q_lf"],
                    a_taken, fb, self.lr_lin, self.gamma_lf, self.lam_lf, self.l2_lf,
                )
            return

        q_list = info["q_list"]
        active = info["active"]
        if self.use_ent and active[self.idx_ent] and self.weights[self.idx_ent] == 0.0:
            n_prev = self.n_exp - 1
            sc = n_prev / float(self.n_exp)
            self.weights = [w * sc for w in self.weights[:-1]] + [1.0 / self.n_exp]

        inact = 0.0
        for i in range(self.n_exp):
            if not active[i]:
                inact += self.weights[i]
        act_m = 1.0 if inact == 0.0 else max(1e-12, 1.0 - inact)
        inv_a = 1.0 if inact == 0.0 else (1.0 / act_m)
        active_idxs = [i for i in range(self.n_exp) if active[i]]
        inv_cm1 = 1.0 / (self.c - 1)

        lps: list[tuple[int, float]] = []
        max_lp = -1e30
        for i in active_idxs:
            ql = q_list[i]
            if mode == "human":
                p_ev = 0.0
                for k in range(self.c):
                    p_ev += ql[k] * ((1.0 - eta_em[k]) if k == fb else (eta_em[k] * inv_cm1))
            else:
                pa = max(1e-6, min(1.0 - 1e-6, ql[a_taken]))
                p_ev = pa if fb == 1 else (1.0 - pa)
            if p_ev < 1e-6:
                p_ev = 1e-6
            rw = self.weights[i] if inact == 0.0 else (self.weights[i] * inv_a)
            lp = math.log(max(1e-12, rw)) + math.log(p_ev)
            lps.append((i, lp))
            if lp > max_lp:
                max_lp = lp

        exps = [(i, math.exp(lp - max_lp)) for i, lp in lps]
        inv_z = 1.0 / sum(v for _, v in exps)
        share = p19.MB_ALPHA_SHARE / len(active_idxs)
        one_ma = 1.0 - p19.MB_ALPHA_SHARE
        for i, ev in exps:
            wu = one_ma * (ev * inv_z) + share
            self.weights[i] = wu if inact == 0.0 else (act_m * wu)
        inv_wt = 1.0 / sum(self.weights)
        self.weights = [w * inv_wt for w in self.weights]

        phi_l = info["phi_l"]
        phi_lsq = info["phi_lsq"]
        if mode == "human":
            _bsm_upd_soft_target(
                self.W_lf, self.H_lf, phi_l, phi_lsq, q_list[0], q_target,
                self.lr_lin, self.gamma_lf, self.lam_lf, self.l2_lf,
            )
            _bsm_upd_soft_target(
                self.W_ls, self.H_ls, phi_l, phi_lsq, q_list[1], q_target,
                p19.MB_LR_LIN_SLOW, p19.MB_GAMMA_LIN_SLOW, self.lam_ls, self.l2_ls,
            )
            if self.use_cont:
                _bsm_upd_soft_target(
                    self.W_cf, self.H_cf, info["phi_c"], info["phi_csq"], q_list[self.idx_cf], q_target,
                    self.lr_nl, p19.MB_GAMMA_CF, self.lam_cf, self.l2_cf,
                )
                _bsm_upd_soft_target(
                    self.W_cs, self.H_cs, info["phi_c"], info["phi_csq"], q_list[self.idx_cs], q_target,
                    self.lr_nl * p19.MB_LR_CS_RATIO, p19.MB_GAMMA_CS, self.lam_cs, self.l2_cs,
                )
            if self.use_ent and active[self.idx_ent]:
                _bsm_upd_soft_target(
                    self.W_es, self.H_es, phi_l, phi_lsq, q_list[self.idx_ent], q_target,
                    p19.MB_LR_ENT, p19.MB_GAMMA_ENT, self.lam_ent, self.l2_ent, info["escores"],
                )
                if q_target[fb] >= p19.SKETCH_CLEAN_POST_MIN:
                    self.sketch.update_full_feedback(info["keys"], fb)
        else:
            _bsm_upd_bandit(
                self.W_lf, self.H_lf, phi_l, phi_lsq, q_list[0], a_taken, fb,
                self.lr_lin, self.gamma_lf, self.lam_lf, self.l2_lf,
            )
            _bsm_upd_bandit(
                self.W_ls, self.H_ls, phi_l, phi_lsq, q_list[1], a_taken, fb,
                p19.MB_LR_LIN_SLOW, p19.MB_GAMMA_LIN_SLOW, self.lam_ls, self.l2_ls,
            )
            if self.use_cont:
                _bsm_upd_bandit(
                    self.W_cf, self.H_cf, info["phi_c"], info["phi_csq"], q_list[self.idx_cf], a_taken, fb,
                    self.lr_nl, p19.MB_GAMMA_CF, self.lam_cf, self.l2_cf,
                )
                _bsm_upd_bandit(
                    self.W_cs, self.H_cs, info["phi_c"], info["phi_csq"], q_list[self.idx_cs], a_taken, fb,
                    self.lr_nl * p19.MB_LR_CS_RATIO, p19.MB_GAMMA_CS, self.lam_cs, self.l2_cs,
                )
            if self.use_ent and active[self.idx_ent]:
                _bsm_upd_bandit(
                    self.W_es, self.H_es, phi_l, phi_lsq, q_list[self.idx_ent], a_taken, fb,
                    p19.MB_LR_ENT, p19.MB_GAMMA_ENT, self.lam_ent, self.l2_ent, info["escores"],
                )
                self.sketch.update_bandit(info["keys"], a_taken, fb)

    def _eval(
        self,
        x: tuple[float, ...],
        tokens_before: list[float] | tuple[float, ...],
        oracle_etas: tuple[tuple[float, ...], ...] | None = None,
    ) -> tuple[int, int, list[float], bool, dict[str, Any]]:
        info = self._eval_mix(x)
        if self.oracle_router and oracle_etas is not None:
            eta_routes = [list(oracle_etas[m]) for m in range(self.n_humans)]
        else:
            eta_routes = [self.monitor.routing_eta_vec(m) for m in range(self.n_humans)]
        decision, a_star, wants = _choose_tier3_action(
            info["p_cal"], self.cw, tokens_before, self.dual_mode, self.risk_aware,
            self.allow_chief, self.lam_dual, self.k_p, self.step_count, self.rr_next, eta_routes,
        )
        return decision, a_star, info["p_cal"], wants, info

    def decide(
        self,
        x: tuple[float, ...],
        tokens_before: list[float] | tuple[float, ...],
        oracle_etas: tuple[tuple[float, ...], ...] | None = None,
    ) -> tuple[int, int, list[float], bool]:
        decision, a_star, p_cal, wants, _ = self._eval(x, tokens_before, oracle_etas)
        return decision, a_star, p_cal, wants

    def observe_delayed_human(
        self,
        x_old: tuple[float, ...],
        y_tilde: int,
        oracle_eta_vec: tuple[float, ...] | list[float] | None = None,
    ) -> None:
        if not self.pending_z:
            raise ValueError("observe_delayed_human called with empty pending_z queue")
        t_due, m_old, z_old = self.pending_z.popleft()
        if t_due > self.step_count:
            raise ValueError(f"delayed ticket due at {t_due} popped early at step {self.step_count}")

        beta_cal = math.exp(self.temp.theta) if self.temp is not None else 1.0
        p_audit = _softmax_scaled(z_old, min(p19.MON_BETA_AUD_CAP, beta_cal))
        p_saved = _softmax_scaled(z_old, beta_cal)

        if not self.oracle_router:
            self.monitor.update(m_old, p_audit, y_tilde)
            eta_em = self.monitor.em_eta_vec(m_old)
        else:
            if oracle_eta_vec is None:
                raise ValueError("oracle_router requires oracle_eta_vec on delayed observation")
            eta_em = list(oracle_eta_vec)

        info_o = self._eval_mix(x_old)
        q_target = _em_posterior_vec(info_o["p_cal"], y_tilde, eta_em)
        q_saved = _em_posterior_vec(p_saved, y_tilde, eta_em)

        if self.temp is not None:
            self.temp.update_human_em(z_old, p_saved, q_saved)

        self._update_gate_and_experts(info_o, "human", y_tilde, -1, q_target, eta_em)

    def _record_last_weights(self, info: dict[str, Any]) -> None:
        if not self.gate_enabled:
            self.last_w_lin = 1.0
            self.last_w_cont = 0.0
            self.last_w_ent = 0.0
            return
        ew = info["eff_w"]
        self.last_w_lin = ew[0] + ew[1]
        self.last_w_cont = (ew[self.idx_cf] + ew[self.idx_cs]) if self.use_cont else 0.0
        self.last_w_ent = ew[self.idx_ent] if self.use_ent else 0.0

    def _apply_step(
        self,
        x: tuple[float, ...],
        decision: int,
        feedback: int | None,
        tokens_after: list[float] | tuple[float, ...],
        info: dict[str, Any],
        oracle_eta_vec: tuple[float, ...] | list[float] | None = None,
    ) -> None:
        self._record_last_weights(info)
        self.lam_dual = _update_lam_pi_vec(self.lam_dual, self.dual_mode, self.eta_i, tokens_after)
        self.norm.update(x)
        z_vec = info["z_vec"]
        if decision < 0:
            m = p19.defer_expert_index(decision)
            if self.dual_mode == DUAL_MODE_PERIODIC_RR:
                self.rr_next = (self.rr_next + 1) % len(p19.PERIODIC_RR_CYCLE)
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
            self._update_gate_and_experts(info, "bandit", feedback, decision)
        self.step_count += 1

    def update(
        self,
        x: tuple[float, ...],
        decision: int,
        feedback: int | None,
        tokens_before: list[float] | tuple[float, ...],
        tokens_after: list[float] | tuple[float, ...],
        oracle_etas: tuple[tuple[float, ...], ...] | None = None,
    ) -> None:
        _, _, _, _, info = self._eval(x, tokens_before, oracle_etas)
        o_vec = oracle_etas[p19.defer_expert_index(decision)] if (oracle_etas is not None and decision < 0) else None
        self._apply_step(x, decision, feedback, tokens_after, info, o_vec)

    def decide_and_update(
        self,
        x: tuple[float, ...],
        tokens_before: list[float],
        y_true: int,
        y_humans: tuple[int, ...] | list[int],
        oracle_etas: tuple[tuple[float, ...], ...] | None = None,
    ) -> tuple[int, int, list[float], bool, list[float]]:
        decision, a_star, p_cal, wants, info = self._eval(x, tokens_before, oracle_etas)
        tokens_after = list(tokens_before)
        if decision < 0:
            m = p19.defer_expert_index(decision)
            tokens_after[m] -= 1.0
            fb = y_humans[m] if self.human_delay == 0 else None
            o_vec = oracle_etas[m] if oracle_etas is not None else None
        else:
            fb = 1 if decision == y_true else 0
            o_vec = None
        self._apply_step(x, decision, fb, tokens_after, info, o_vec)
        return decision, a_star, p_cal, wants, tokens_after

    def state_size_bytes(self) -> int:
        return self._packer.size

    def serialize_state(self) -> bytes:
        n_p, metas, zq_flat = _pack_pending_tier3(self.pending_z, self.step_count, self.c, self.n_humans)
        n_aut, mon_floats = self.monitor.pack_fields()
        wscale = p19.WEIGHT_QUANT_SCALE
        f1, f2 = self._flags_bytes()

        if not self.gate_enabled:
            wq: list[int] = []
            hq: list[int] = []
            for k in range(self.c):
                for j in range(self.dim_l):
                    wq.append(_q_i16(self.W_lf[k][j], wscale))
                    hq.append(_q_log2_u8(self.H_lf[k][j]))
            floats = list(self.lam_dual) + mon_floats + list(self.norm.mu) + list(self.norm.var)
            if self.temp is not None:
                floats.extend(self.temp.pack_floats())
            return self._packer.pack(
                p19.STATE_MAGIC,
                p19.STATE_VERSION,
                TYPE_GATED_TIER3,
                self.c,
                self.d_raw,
                f1,
                f2,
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
            p19.STATE_MAGIC,
            p19.STATE_VERSION,
            TYPE_GATED_TIER3,
            self.c,
            self.d_raw,
            f1,
            f2,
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
            raise ValueError(f"GatedTier3L2D state size {len(data)} != {self._packer.size}")
        vals = self._packer.unpack(data)
        magic, ver, m_type, c, d_raw, f1, f2, n_p, n_h, rr_next, step_count, norm_n, n_aut = vals[:13]
        exp_f1, exp_f2 = self._flags_bytes()
        if magic != p19.STATE_MAGIC or ver != p19.STATE_VERSION or m_type != TYPE_GATED_TIER3:
            raise ValueError(f"invalid header: magic={magic!r} ver={ver} type={m_type}")
        if c != self.c or d_raw != self.d_raw or f1 != exp_f1 or f2 != exp_f2 or n_h != self.n_humans:
            raise ValueError("incompatible GatedTier3L2D dimensions/flags")
        if rr_next >= len(p19.PERIODIC_RR_CYCLE):
            raise ValueError(f"invalid rr_next={rr_next}")

        pos = 13
        lam_ds = [float(v) for v in vals[pos : pos + self.n_humans]]
        pos += self.n_humans
        for ld in lam_ds:
            if (not math.isfinite(ld)) or ld < -1e-6 or ld > p19.DUAL_MAX_RISK + 1e-3:
                raise ValueError(f"invalid lam_dual={ld}")

        n_mon_f = self.monitor.num_floats()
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

        inv_w = 1.0 / p19.WEIGHT_QUANT_SCALE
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
            pending_restored = _restore_pending_tier3(n_p, metas, zq_flat, step_count, c, self.n_humans)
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
            self.lam_dual = [max(0.0, min(p19.DUAL_MAX_RISK, ld)) for ld in lam_ds]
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

        pending_restored = _restore_pending_tier3(n_p, metas, zq_flat, step_count, c, self.n_humans)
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
        self.lam_dual = [max(0.0, min(p19.DUAL_MAX_RISK, ld)) for ld in lam_ds]
        self.pending_z = pending_restored
        self.step_count = step_count
        self.rr_next = rr_next


def run_e019_stream_cost(
    model: SingleTier3L2D | GatedTier3L2D,
    rows: tuple[tuple[tuple[float, ...], int], ...],
    ds_name: str,
    split_name: str,
    n_classes: int,
) -> float:
    """Fast strictly causal 3-tier multi-human evaluation returning mean total cost (for DEV selection)."""
    model.reset()
    cw = p19.class_miss_weights(n_classes)
    n_h = p19.M_HUMANS
    tokens = list(p19.TOKEN_INIT)
    pending: deque[tuple[int, tuple[float, ...], int, tuple[float, ...] | None]] = deque()
    is_oracle = getattr(model, "oracle_router", False)
    tot_cost = 0.0

    for t, (x, y_true) in enumerate(rows):
        while pending and pending[0][0] <= t:
            _, x_old, y_tilde_old, o_vec_old = pending.popleft()
            model.observe_delayed_human(x_old, y_tilde_old, o_vec_old)

        for m in range(n_h):
            nt = tokens[m] + p19.BUDGET_PER_HUMAN[m]
            cap_m = p19.TOKEN_CAP[m]
            tokens[m] = cap_m if nt > cap_m else nt

        true_etas = p19.true_tier3_eta_matrix(t, n_classes)
        oracle_arg = true_etas if is_oracle else None
        y_humans = [0] * n_h
        h_errs = [False] * n_h
        for m in range(n_h):
            yh, he = p19.sample_tier3_label(ds_name, split_name, t, m, y_true, n_classes)
            y_humans[m] = yh
            h_errs[m] = he

        decision, _, _, _, tokens = model.decide_and_update(x, tokens, y_true, y_humans, oracle_arg)
        if decision < 0:
            m = p19.defer_expert_index(decision)
            tot_cost += p19.COST_REVIEW_BY_HUMAN[m] + (cw[y_true] if h_errs[m] else 0.0)
            if p19.HUMAN_DELAY > 0:
                pending.append((t + p19.HUMAN_DELAY, x, y_humans[m], true_etas[m] if is_oracle else None))
        else:
            if decision != y_true:
                tot_cost += cw[y_true]

    return tot_cost / len(rows)


def run_e019_blocks(
    model: SingleTier3L2D | GatedTier3L2D,
    rows: tuple[tuple[tuple[float, ...], int], ...],
    ds_name: str,
    split_name: str,
    n_classes: int,
    block_size: int,
    start_row_offset: int,
    model_name: str,
) -> list[dict[str, Any]]:
    """Run strictly causal 3-tier multi-human stream and return per-block metric rows."""
    model.reset()
    cw = p19.class_miss_weights(n_classes)
    n_h = p19.M_HUMANS
    tokens = list(p19.TOKEN_INIT)
    pending: deque[tuple[int, tuple[float, ...], int, tuple[float, ...] | None]] = deque()
    is_oracle = getattr(model, "oracle_router", False)
    peak_b = model.state_size_bytes()
    if peak_b > p19.STATE_CAP_BYTES:
        raise ValueError(f"{model_name} state {peak_b}B > {p19.STATE_CAP_BYTES}B")

    n_blocks = len(rows) // block_size
    out_rows: list[dict[str, Any]] = []
    tot_def_per_h = [0] * n_h

    for b in range(n_blocks):
        s0 = b * block_size
        s1 = s0 + block_size
        swapped_flag = 1 if ((s0 // p19.SHIFT_PERIOD) % 2 == 1) else 0
        late_half_flag = 1 if ((s0 % p19.SHIFT_PERIOD) >= (p19.SHIFT_PERIOD // 2)) else 0

        b_cost = 0.0
        b_def_h = [0] * n_h
        b_right_spec = 0
        b_stv = 0
        b_crit_tot = 0
        b_crit_miss = 0
        b_eta_spec = 0.0
        b_eta_weak = 0.0
        b_eta_chief = 0.0
        b_g_spec = 0.0
        b_g_chief = 0.0
        b_wl = 0.0
        b_wc = 0.0
        b_we = 0.0

        for idx in range(s0, s1):
            x, y_true = rows[idx]
            while pending and pending[0][0] <= idx:
                _, x_old, y_tilde_old, o_vec_old = pending.popleft()
                model.observe_delayed_human(x_old, y_tilde_old, o_vec_old)

            for m in range(n_h):
                nt = tokens[m] + p19.BUDGET_PER_HUMAN[m]
                cap_m = p19.TOKEN_CAP[m]
                tokens[m] = cap_m if nt > cap_m else nt

            true_etas = p19.true_tier3_eta_matrix(idx, n_classes)
            oracle_arg = true_etas if is_oracle else None

            # Record pre-step competence & generalist-vs-specialist BMA diagnostics
            m_spec = 0 if true_etas[0][y_true] <= 0.05 else 1
            m_weak = 1 - m_spec
            if is_oracle:
                b_eta_spec += true_etas[m_spec][y_true]
                b_eta_weak += true_etas[m_weak][y_true]
                b_eta_chief += true_etas[2][y_true]
            else:
                e_sp, _ = model.monitor.eb_eta_and_h(m_spec)
                e_wk, _ = model.monitor.eb_eta_and_h(m_weak)
                e_ch, _ = model.monitor.eb_eta_and_h(2)
                b_eta_spec += e_sp[y_true]
                b_eta_weak += e_wk[y_true]
                b_eta_chief += e_ch[y_true]
            b_g_spec += 0.5 * (model.monitor.g_gen[0] + model.monitor.g_gen[1])
            b_g_chief += model.monitor.g_gen[2]

            y_humans = [0] * n_h
            h_errs = [False] * n_h
            for m in range(n_h):
                yh, he = p19.sample_tier3_label(ds_name, split_name, idx, m, y_true, n_classes)
                y_humans[m] = yh
                h_errs[m] = he

            decision, _, _, wants, tokens = model.decide_and_update(x, tokens, y_true, y_humans, oracle_arg)
            is_crit = cw[y_true] > 1.5
            if is_crit:
                b_crit_tot += 1

            if decision < 0:
                m = p19.defer_expert_index(decision)
                b_def_h[m] += 1
                tot_def_per_h[m] += 1
                if m in (0, 1) and true_etas[m][y_true] <= 0.05:
                    b_right_spec += 1
                b_cost += p19.COST_REVIEW_BY_HUMAN[m] + (cw[y_true] if h_errs[m] else 0.0)
                if is_crit and h_errs[m]:
                    b_crit_miss += 1
                if p19.HUMAN_DELAY > 0:
                    pending.append((idx + p19.HUMAN_DELAY, x, y_humans[m], true_etas[m] if is_oracle else None))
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
                "def_h2_rate": b_def_h[2] / block_size,
                "n_def_spec": b_def_h[0] + b_def_h[1],
                "n_right_spec": b_right_spec,
                "n_def_h2": b_def_h[2],
                "starved_rate": b_stv / block_size,
                "eta_spec_hat": b_eta_spec / block_size,
                "eta_weak_hat": b_eta_weak / block_size,
                "eta_chief_hat": b_eta_chief / block_size,
                "g_spec": b_g_spec / block_size,
                "g_chief": b_g_chief / block_size,
                "n_crit_tot": b_crit_tot,
                "n_crit_miss": b_crit_miss,
                "peak_B": peak_b,
                "w_lin": b_wl / block_size,
                "w_cont": b_wc / block_size,
                "w_ent": b_we / block_size,
            }
        )

    n_total = n_blocks * block_size
    for m in range(n_h):
        cap_rate = p19.max_allowed_per_human_rate(m, n_total)
        if (tot_def_per_h[m] / n_total) > cap_rate:
            raise AssertionError(
                f"per-desk budget violation on {ds_name}/{model_name} desk H{m}: "
                f"{tot_def_per_h[m]/n_total:.6f} > {cap_rate:.6f}"
            )
    return out_rows
