"""E022 8 KB 4-Domain Exact Outlier-Robust Mixture Self-Auditing for 3-Tier Heterogeneous
Human Teams.

Python 3.12 standard library ONLY (zero third-party dependencies).
Cures the `MON_EPS_AUDIT` Phantom-Class False-Conviction Bug present across E018-E021
with ZERO new hyperparameters, ZERO honeypots (`0.00%` quota tax), and `-3 B` smaller
worst-case binary state (`b"GM"` v1: `8,087 B <= 8,192 B` on `rialto`, vs `8,090 B` in
E020/E021; `8,090 B` on legacy honeypot comparison models):

  - `Tier3ExactOutlierMonitor`: replaces E018-E021's smoothed-prior `pa[k]` formula with
    the exact Outlier-Robust Mixture Likelihood:
      L_gen_rob  = (1 - eps_a) * ((1 - eb) * py_raw + eb/(C-1) * (1 - py_raw)) + eps_a / C
      L_spec_rob = (1 - eps_a) * sum_k p_audit[k] * P(y_tilde | Y=k, eta[k])   + eps_a / C
    Because the uniform outlier floor `eps_a / C` is independent of `eta_bar` and `eta[k]`,
    its partial derivative is identically zero:
      - Unseen classes (`p_audit[k] == 0`) incur exact 0.0 gradient, 0.0 fake precision,
        and 0.0 phantom forgetting.
      - The outlier floor in `L_rob` absorbs AI tail overconfidence on Chief H2 without
        attenuating true-agreement exoneration, achieving honeypot-free Chief calibration.
  - Preserves exact legacy modes (`e020_hp`, `e019_bma`, `flat_matrix`, `scalar`, `static`,
    `naive`) and legacy E020/E021 honeypot modes (`uncond_e020`, `cond_e021`) for controlled
    head-to-head benchmarking.
  - When `gate_enabled=False`, `GatedTier3RobL2D` collapses BIT-FOR-BIT to
    `SingleTier3RobL2D(c, d_raw, use_nl=False, lr=lr_lin, gamma=gamma_lf, lam0=1.0, dim_scaled=True, ...)`.
"""

from __future__ import annotations

import math
import struct
from collections import deque
from typing import Any

from genesis import protocol22 as p22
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
from genesis.tier3_hp_l2d import (
    DUAL_MODE_FIXED_CHOW,
    DUAL_MODE_NEVER,
    DUAL_MODE_PERIODIC_RR,
    DUAL_MODE_PI,
    MON_MODE_E019_BMA,
    MON_MODE_E020_HP,
    MON_MODE_FLAT,
    MON_MODE_NAIVE,
    MON_MODE_SCALAR,
    MON_MODE_STATIC,
    Tier3DeBiasedBMAMonitor,
    _DUAL_MODE_CODE,
    _PENDING_SLOTS,
    _pack_pending_tier3,
    _restore_pending_tier3,
    _update_lam_pi_vec,
)

TYPE_SINGLE_LIN_TIER3_ROB = 1
TYPE_SINGLE_NL_TIER3_ROB = 2
TYPE_GATED_TIER3_ROB = 3

MON_MODE_E022_ROB = "e022_rob"

_MON_MODE_CODE_E22 = {
    MON_MODE_E020_HP: 0,
    MON_MODE_E019_BMA: 1,
    MON_MODE_FLAT: 2,
    MON_MODE_SCALAR: 3,
    MON_MODE_STATIC: 4,
    MON_MODE_NAIVE: 5,
    MON_MODE_E022_ROB: 6,
}

HP_MODE_NONE = "none"
HP_MODE_COND_E021 = "cond_e021"
HP_MODE_UNCOND_E020 = "uncond_e020"

_HP_MODE_CODE_E22 = {
    HP_MODE_NONE: 0,
    HP_MODE_COND_E021: 1,
    HP_MODE_UNCOND_E020: 2,
}


def _hp_period_for_mode(hp_mode: str) -> int:
    if hp_mode == HP_MODE_COND_E021:
        return p22.HP_PERIOD_E021
    if hp_mode == HP_MODE_UNCOND_E020:
        return p22.HP_PERIOD_E020
    return 0


def _validate_hp_cd_rob(hp_cd: tuple[int, ...] | list[int], n_humans: int, hp_mode: str) -> list[int]:
    max_p = _hp_period_for_mode(hp_mode)
    if max_p == 0:
        if len(hp_cd) != 0:
            raise ValueError(f"unexpected hp_cd bytes {len(hp_cd)} when hp_mode={hp_mode}")
        return [0] * n_humans
    if len(hp_cd) != n_humans:
        raise ValueError(f"invalid hp_cd length {len(hp_cd)} != {n_humans}")
    out: list[int] = []
    for v in hp_cd:
        iv = int(v)
        if not (0 <= iv <= max_p):
            raise ValueError(f"invalid hp_cd={iv} outside 0..{max_p} for hp_mode={hp_mode}")
        out.append(iv)
    return out


class Tier3ExactOutlierMonitor(Tier3DeBiasedBMAMonitor):
    """Exact Outlier-Robust Mixture Derivative Monitor (`e022_rob`) + all legacy E016-E021 modes."""

    def __init__(
        self,
        n_humans: int,
        n_classes: int,
        mode: str = MON_MODE_E022_ROB,
        use_lcb: bool = True,
        use_defer_eta: bool = True,
        use_denoise_em: bool = True,
        lcb_c: float | None = None,
    ) -> None:
        if mode not in _MON_MODE_CODE_E22:
            raise ValueError(f"unknown mon_mode: {mode}")
        self._is_exact_rob = (mode == MON_MODE_E022_ROB)
        base_mode = MON_MODE_E020_HP if self._is_exact_rob else mode
        super().__init__(
            n_humans,
            n_classes,
            mode=base_mode,
            use_lcb=use_lcb,
            use_defer_eta=use_defer_eta,
            use_denoise_em=use_denoise_em,
            lcb_c=lcb_c,
        )
        self.mode = mode

    def audit_weight(self, p_audit: list[float]) -> float:
        if self.mode not in (MON_MODE_E022_ROB, MON_MODE_E020_HP) or self.w_pow <= 0.0:
            return 1.0
        pmax = max(p_audit)
        u0 = 1.0 / self.c
        u = (pmax - u0) / max(1e-6, self.p_full - u0)
        if u <= 0.0:
            return 0.0
        if u >= 1.0:
            return 1.0
        if self.w_pow == 1.0:
            return u
        if self.w_pow == 2.0:
            return u * u
        return u ** self.w_pow

    def em_eta_vec(self, desk_m: int) -> list[float]:
        if not self.use_denoise_em:
            return [0.0] * self.c
        base, h_eff = self.eb_eta_and_h(desk_m)
        if self.mode in (MON_MODE_E022_ROB, MON_MODE_E020_HP, MON_MODE_E019_BMA, MON_MODE_FLAT, MON_MODE_STATIC):
            sh = p22.MON_EM_SHRINK
            return [base[k] * (h_eff[k] / (h_eff[k] + sh)) for k in range(self.c)]
        return base

    def update(self, desk_m: int, p_audit: list[float], y_tilde: int) -> None:
        if not self._is_exact_rob:
            super().update(desk_m, p_audit, y_tilde)
            return
        if not self.is_qualified():
            return
        w_aud = self.audit_weight(p_audit)
        if w_aud <= 1e-6:
            return

        c = self.c
        inv_cm1 = 1.0 / (c - 1)
        one_me = 1.0 - p22.MON_EPS_AUDIT
        u_floor = p22.MON_EPS_AUDIT / c

        eb = self.eta_bar[desk_m]
        em = self.eta[desk_m]
        hm = self.h[desk_m]
        py_raw = p_audit[y_tilde]

        # 1. Exact prequential predictive likelihoods under Outlier-Robust Mixture:
        #    L_rob = (1 - eps_a) * L_clean(p_audit, eta) + eps_a / C
        L_gen = max(1e-6, one_me * ((1.0 - eb) * py_raw + eb * inv_cm1 * (1.0 - py_raw)) + u_floor)
        L_spec = max(
            1e-6,
            one_me * sum(p_audit[k] * ((1.0 - em[k]) if k == y_tilde else (em[k] * inv_cm1)) for k in range(c))
            + u_floor,
        )

        # Generalist-vs-Specialist BMA posterior (tempered by w_aud)
        g = self.g_gen[desk_m]
        if w_aud >= 0.999:
            num = g * L_gen
            den = num + (1.0 - g) * L_spec
        else:
            num = g * (L_gen ** w_aud)
            den = num + (1.0 - g) * (L_spec ** w_aud)
        g_post = (num / den) if den > 1e-18 else g
        a_eff = self.alpha_gen * w_aud
        self.g_gen[desk_m] = (1.0 - a_eff) * g_post + 0.5 * a_eff

        # 2. Desk-level generalist bounded-Fisher update (exact derivative wrt eta_bar)
        gs = w_aud * one_me * (inv_cm1 * (1.0 - py_raw) - py_raw) / L_gen
        g2_s = w_aud * one_me * min(p22.MON_H_STEP_CAP, 1.0 / max(0.05, eb * (1.0 - eb)))
        hb_new = min(
            self.h_bar_max,
            (1.0 - (1.0 - self.h_bar_gamma) * w_aud) * self.h_bar[desk_m] + g2_s,
        )
        step_s = max(
            -p22.MON_STEP_CLIP_BAR,
            min(p22.MON_STEP_CLIP_BAR, gs / (hb_new + p22.MON_H_BAR_PRIOR)),
        )
        self.eta_bar[desk_m] = max(p22.MON_ETA_MIN, min(p22.MON_ETA_MAX, eb + step_s))
        self.h_bar[desk_m] = hb_new

        # 3. Per-class specialist bounded-Fisher update (exact derivative wrt eta[m][k]: ZERO phantom drift!)
        inv_l = 1.0 / L_spec
        one_mg = 1.0 - self.gamma
        h_cap = p22.MON_H_STEP_CAP
        h_pri = p22.MON_H_PRIOR
        s_clip = p22.MON_STEP_CLIP
        p_skip = p22.MON_P_RAW_SKIP
        for k in range(c):
            pk_raw = p_audit[k]
            if pk_raw <= p_skip:
                continue
            pk_eff = one_me * pk_raw
            g_k = w_aud * ((-pk_eff * inv_l) if k == y_tilde else ((pk_eff * inv_cm1) * inv_l))
            loc_g = 1.0 - one_mg * pk_eff * w_aud
            g2 = w_aud * pk_eff * min(h_cap, 1.0 / max(0.05, em[k] * (1.0 - em[k])))
            hk = min(self.h_max, loc_g * hm[k] + g2)
            hm[k] = hk
            step = max(-s_clip, min(s_clip, g_k / (hk + h_pri)))
            em[k] = max(p22.MON_ETA_MIN, min(p22.MON_ETA_MAX, em[k] + step))


def _needs_cond_hp_e21(monitor: Tier3ExactOutlierMonitor, desk_m: int) -> bool:
    if monitor.h_bar[desk_m] < p22.HP_H_UNC_MIN_E021:
        return True
    if monitor.eta_bar[desk_m] > p22.HP_TAU_SUSP_E021:
        eb_v, _ = monitor.eb_eta_and_h(desk_m)
        if min(eb_v) > p22.HP_TAU_SUSP_E021:
            return True
    return False


def _choose_tier3_rob_action(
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
    hp_mode: str,
    oracle_router: bool,
    monitor: Tier3ExactOutlierMonitor,
    hp_cd: list[int],
) -> tuple[int, int, bool, bool]:
    """Select autonomous class a_star, KKT escalation desk m, or optional legacy watchdog honeypot."""
    n_c = len(p_cal)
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
        return a_star, a_star, False, False

    if dual_mode == DUAL_MODE_PERIODIC_RR:
        if (step_count % p22.PERIODIC_MOD) in p22.PERIODIC_SLOTS:
            m_cand = p22.PERIODIC_RR_CYCLE[rr_next]
            if m_cand in avail_m and tokens_before[m_cand] >= 1.0:
                return p22.defer_action(m_cand), a_star, True, False
            return a_star, a_star, True, False
        return a_star, a_star, False, False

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
        r_m = p22.COST_REVIEW_BY_HUMAN[m] + e_m
        if dual_mode == DUAL_MODE_FIXED_CHOW:
            lam_eff = 0.0
        else:
            tgt_m = p22.TOKEN_TARGET[m]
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

    is_hp = False
    if (
        best_m < 0
        and hp_mode != HP_MODE_NONE
        and (not oracle_router)
        and monitor.is_qualified()
        and p_cal[a_star] >= p22.HP_TAU_FIRE
        and cw[a_star] <= 1.5
    ):
        for m in reversed(avail_m):
            if hp_cd[m] != 0:
                continue
            tgt_m = p22.TOKEN_TARGET[m]
            if hp_mode == HP_MODE_COND_E021:
                if tokens_before[m] >= (tgt_m + p22.HP_TOK_RESERVE_E021) and _needs_cond_hp_e21(monitor, m):
                    best_m = m
                    is_hp = True
                    break
            elif hp_mode == HP_MODE_UNCOND_E020:
                if tokens_before[m] >= max(1.0, p22.HP_TOK_FRAC_E020 * tgt_m):
                    best_m = m
                    is_hp = True
                    break

    if best_m >= 0:
        return p22.defer_action(best_m), a_star, True, is_hp
    return a_star, a_star, wanted_any, False


class SingleTier3RobL2D:
    """Single-timescale linear (type 1) or monolithic NL (type 2) E022 Tier-3 Rob-L2D learner."""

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
        mon_mode: str = MON_MODE_E022_ROB,
        use_lcb: bool = True,
        use_defer_eta: bool = True,
        use_denoise_em: bool = True,
        allow_chief: bool = True,
        oracle_router: bool = False,
        use_pcur_auditor: bool = True,
        hp_mode: str = HP_MODE_NONE,
        human_delay: int = p22.HUMAN_DELAY,
    ) -> None:
        if dual_mode not in _DUAL_MODE_CODE:
            raise ValueError(f"unknown dual_mode: {dual_mode}")
        if hp_mode not in _HP_MODE_CODE_E22:
            raise ValueError(f"unknown hp_mode: {hp_mode}")
        if not (0 <= human_delay <= _PENDING_SLOTS):
            raise ValueError(f"human_delay must be in 0..{_PENDING_SLOTS}, got {human_delay}")
        self.c = n_classes
        self.d_raw = d_raw
        self.n_humans = p22.M_HUMANS
        self.use_nl = use_nl
        self.lr = lr
        self.gamma = gamma
        self.lam0 = lam0
        self.dim_scaled = dim_scaled
        self.dual_mode = dual_mode
        self.eta_i = eta_i
        self.k_p = p22.PI_KP_RATIO * eta_i
        self.risk_aware = risk_aware
        self.use_temp = use_temp
        self.mon_mode = mon_mode
        self.use_lcb = use_lcb
        self.use_defer_eta = use_defer_eta
        self.use_denoise_em = use_denoise_em
        self.allow_chief = allow_chief
        self.oracle_router = oracle_router
        self.use_pcur_auditor = use_pcur_auditor
        self.hp_mode = (
            HP_MODE_NONE
            if (oracle_router or dual_mode in (DUAL_MODE_NEVER, DUAL_MODE_PERIODIC_RR))
            else hp_mode
        )
        self.hp_period = _hp_period_for_mode(self.hp_mode)
        self.human_delay = human_delay
        self.cw = p22.class_miss_weights(n_classes)
        self.ent_key_min = p22.ent_key_min(d_raw)

        self.dim_l = 1 + d_raw
        self.dim_c = 1 + 2 * d_raw + 2 * p22.RFF_NUM_PAIRS
        self.dim = (self.dim_c + 1) if use_nl else self.dim_l
        self.lam = (lam0 * math.sqrt(self.dim / p22.DIM_REF)) if dim_scaled else lam0
        self.l2_pull = 1.0 - p22.NEWTON_L2_RATE * (1.0 - gamma)

        self.norm = CausalNormalizer(d_raw)
        self.rff_mat = make_rff_matrix(d_raw, p22.RFF_NUM_PAIRS, p22.RFF_SCALE) if use_nl else ()
        self.sketch = BanditEntitySketchPosOnly(n_classes, d_raw, p22.ENTITY_BUCKETS) if use_nl else None
        self.temp = OnlineTempScalerEM() if use_temp else None
        self.monitor = Tier3ExactOutlierMonitor(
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
            | ((_MON_MODE_CODE_E22[self.mon_mode] & 0x07) << 2)
            | ((1 if self.risk_aware else 0) << 5)
            | ((1 if self.use_temp else 0) << 6)
            | ((1 if self.allow_chief else 0) << 7)
        )
        f2 = (
            (1 if self.use_lcb else 0)
            | ((1 if self.use_defer_eta else 0) << 1)
            | ((1 if self.use_denoise_em else 0) << 2)
            | ((1 if self.oracle_router else 0) << 3)
            | ((1 if self.hp_period > 0 else 0) << 7)
        )
        return f1, f2

    def _rr_meta_byte(self) -> int:
        return (
            (self.rr_next & 0x0F)
            | ((_HP_MODE_CODE_E22[self.hp_mode] & 0x03) << 4)
            | ((1 if self.use_pcur_auditor else 0) << 7)
        )

    def _make_packer(self) -> struct.Struct:
        n_w = self.c * self.dim
        n_pz = _PENDING_SLOTS * self.c
        n_mon_f = self.monitor.num_floats()
        n_f = self.n_humans + n_mon_f + 2 * self.d_raw + (2 if self.use_temp else 0)
        n_hp_b = self.n_humans if self.hp_period > 0 else 0
        n_u8 = n_w + _PENDING_SLOTS + n_hp_b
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
        self.hp_cd: list[int] = (
            [min(p22.HP_INIT_CD, self.hp_period)] * self.n_humans
            if self.hp_period > 0
            else [0] * self.n_humans
        )
        self.pending_z: deque[tuple[int, int, list[float]]] = deque()
        self.step_count: int = 0
        self.rr_next: int = 0
        self.last_was_honeypot: bool = False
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

    def _eval_mix(
        self,
        x: tuple[float, ...],
    ) -> tuple[list[float], list[float], list[float], list[float], list[float], list[float] | None, list[int] | None]:
        phi_f, phi_sq, es_use, keys = self._features(x)
        _, q_raw, _ = _bsm_eval(self.W, self.H, phi_f, phi_sq, self.lam, es_use)
        if self.temp is not None:
            p_cal, z_vec = self.temp.calibrate(q_raw)
        else:
            p_cal = list(q_raw)
            z_vec = [math.log(max(p22.PROB_EPS, v)) for v in q_raw]
        return p_cal, z_vec, q_raw, phi_f, phi_sq, es_use, keys

    def _eval(
        self,
        x: tuple[float, ...],
        tokens_before: list[float] | tuple[float, ...],
        oracle_etas: tuple[tuple[float, ...], ...] | None = None,
    ) -> tuple[int, int, list[float], list[float], bool, bool, list[float], list[float], list[float], list[float] | None, list[int] | None]:
        p_cal, z_vec, q_raw, phi_f, phi_sq, es_use, keys = self._eval_mix(x)
        if self.oracle_router and oracle_etas is not None:
            eta_routes = [list(oracle_etas[m]) for m in range(self.n_humans)]
        else:
            eta_routes = [self.monitor.routing_eta_vec(m) for m in range(self.n_humans)]
        decision, a_star, wants, is_hp = _choose_tier3_rob_action(
            p_cal, self.cw, tokens_before, self.dual_mode, self.risk_aware,
            self.allow_chief, self.lam_dual, self.k_p, self.step_count, self.rr_next, eta_routes,
            self.hp_mode, self.oracle_router, self.monitor, self.hp_cd,
        )
        return decision, a_star, p_cal, z_vec, wants, is_hp, q_raw, phi_f, phi_sq, es_use, keys

    def decide(
        self,
        x: tuple[float, ...],
        tokens_before: list[float] | tuple[float, ...],
        oracle_etas: tuple[tuple[float, ...], ...] | None = None,
    ) -> tuple[int, int, list[float], bool]:
        decision, a_star, p_cal, _, wants, _, _, _, _, _, _ = self._eval(x, tokens_before, oracle_etas)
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
        p_saved = _softmax_scaled(z_old, beta_cal)
        p_cur, z_cur, q_raw, phi_f, phi_sq, es_use, keys = self._eval_mix(x_old)
        z_aud = z_cur if self.use_pcur_auditor else z_old
        p_audit = _softmax_scaled(z_aud, min(p22.MON_BETA_AUD_CAP, beta_cal))

        if not self.oracle_router:
            self.monitor.update(m_old, p_audit, y_tilde)
            eta_em = self.monitor.em_eta_vec(m_old)
        else:
            if oracle_eta_vec is None:
                raise ValueError("oracle_router requires oracle_eta_vec on delayed observation")
            eta_em = list(oracle_eta_vec)

        q_target = _em_posterior_vec(p_cur, y_tilde, eta_em)
        q_saved = _em_posterior_vec(p_saved, y_tilde, eta_em)

        if self.temp is not None:
            self.temp.update_human_em(z_old, p_saved, q_saved)

        _bsm_upd_soft_target(
            self.W, self.H, phi_f, phi_sq, q_raw, q_target,
            self.lr, self.gamma, self.lam, self.l2_pull, es_use,
        )
        if self.use_nl and keys is not None and len(keys) >= self.ent_key_min:
            if q_target[y_tilde] >= p22.SKETCH_CLEAN_POST_MIN:
                self.sketch.update_full_feedback(keys, y_tilde)

    def _apply_step(
        self,
        x: tuple[float, ...],
        decision: int,
        a_star: int,
        p_cal: list[float],
        is_hp: bool,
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
        self.last_was_honeypot = (decision < 0) and is_hp
        self.lam_dual = _update_lam_pi_vec(self.lam_dual, self.dual_mode, self.eta_i, tokens_after)
        self.norm.update(x)
        if decision < 0:
            m = p22.defer_expert_index(decision)
            if self.hp_period > 0 and (is_hp or p_cal[a_star] >= p22.HP_TAU_RESET):
                self.hp_cd[m] = self.hp_period
            if self.dual_mode == DUAL_MODE_PERIODIC_RR:
                self.rr_next = (self.rr_next + 1) % len(p22.PERIODIC_RR_CYCLE)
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
        if self.hp_period > 0:
            for hm in range(self.n_humans):
                if self.hp_cd[hm] > 0:
                    self.hp_cd[hm] -= 1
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
        ev_dec, a_star, p_cal, z_vec, _, ev_hp, q_raw, phi_f, phi_sq, es_use, keys = self._eval(
            x, tokens_before, oracle_etas
        )
        o_vec = oracle_etas[p22.defer_expert_index(decision)] if (oracle_etas is not None and decision < 0) else None
        is_hp = ev_hp if decision == ev_dec else False
        self._apply_step(
            x, decision, a_star, p_cal, is_hp, feedback, tokens_after,
            z_vec, q_raw, phi_f, phi_sq, es_use, keys, o_vec,
        )

    def decide_and_update(
        self,
        x: tuple[float, ...],
        tokens_before: list[float],
        y_true: int,
        y_humans: tuple[int, ...] | list[int],
        oracle_etas: tuple[tuple[float, ...], ...] | None = None,
    ) -> tuple[int, int, list[float], bool, list[float]]:
        decision, a_star, p_cal, z_vec, wants, is_hp, q_raw, phi_f, phi_sq, es_use, keys = self._eval(
            x, tokens_before, oracle_etas
        )
        tokens_after = list(tokens_before)
        if decision < 0:
            m = p22.defer_expert_index(decision)
            tokens_after[m] -= 1.0
            fb = y_humans[m] if self.human_delay == 0 else None
            o_vec = oracle_etas[m] if oracle_etas is not None else None
        else:
            fb = 1 if decision == y_true else 0
            o_vec = None
        self._apply_step(
            x, decision, a_star, p_cal, is_hp, fb, tokens_after,
            z_vec, q_raw, phi_f, phi_sq, es_use, keys, o_vec,
        )
        return decision, a_star, p_cal, wants, tokens_after

    def state_size_bytes(self) -> int:
        return self._packer.size

    def serialize_state(self) -> bytes:
        n_p, metas, zq_flat = _pack_pending_tier3(self.pending_z, self.step_count, self.c, self.n_humans)
        n_aut, mon_floats = self.monitor.pack_fields()
        wq: list[int] = []
        hq: list[int] = []
        wscale = p22.WEIGHT_QUANT_SCALE
        for k in range(self.c):
            wk, hk = self.W[k], self.H[k]
            for j in range(self.dim):
                wq.append(_q_i16(wk[j], wscale))
                hq.append(_q_log2_u8(hk[j]))
        m_type = TYPE_SINGLE_NL_TIER3_ROB if self.use_nl else TYPE_SINGLE_LIN_TIER3_ROB
        f1, f2 = self._flags_bytes()
        floats: list[float] = list(self.lam_dual) + mon_floats
        u8s: list[int] = hq + metas + (list(self.hp_cd) if self.hp_period > 0 else [])
        if self.use_nl:
            floats.append(self.sketch.base_n)
            floats.extend(self.sketch.base)
            u8s.extend(self.sketch.pack_u8())
        floats.extend(self.norm.mu)
        floats.extend(self.norm.var)
        if self.temp is not None:
            floats.extend(self.temp.pack_floats())
        return self._packer.pack(
            p22.STATE_MAGIC,
            p22.STATE_VERSION,
            m_type,
            self.c,
            self.d_raw,
            f1,
            f2,
            n_p,
            self.n_humans,
            self._rr_meta_byte(),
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
            raise ValueError(f"SingleTier3RobL2D state size {len(data)} != {self._packer.size}")
        vals = self._packer.unpack(data)
        magic, ver, m_type, c, d_raw, f1, f2, n_p, n_h, rr_byte, step_count, norm_n, n_aut = vals[:13]
        exp_type = TYPE_SINGLE_NL_TIER3_ROB if self.use_nl else TYPE_SINGLE_LIN_TIER3_ROB
        exp_f1, exp_f2 = self._flags_bytes()
        if magic != p22.STATE_MAGIC or ver != p22.STATE_VERSION or m_type != exp_type:
            raise ValueError(f"invalid header: magic={magic!r} ver={ver} type={m_type}")
        if c != self.c or d_raw != self.d_raw or f1 != exp_f1 or f2 != exp_f2 or n_h != self.n_humans:
            raise ValueError("incompatible SingleTier3RobL2D dimensions/flags")
        if (rr_byte & 0x40) != 0:
            raise ValueError(f"invalid reserved rr_byte bit: {rr_byte:#x}")
        rr_next = rr_byte & 0x0F
        hp_code = (rr_byte >> 4) & 0x03
        pcur_bit = (rr_byte >> 7) & 0x01
        if hp_code != _HP_MODE_CODE_E22[self.hp_mode]:
            raise ValueError(f"incompatible hp_mode code {hp_code}")
        if pcur_bit != (1 if self.use_pcur_auditor else 0):
            raise ValueError("incompatible use_pcur_auditor flag")
        if rr_next >= len(p22.PERIODIC_RR_CYCLE):
            raise ValueError(f"invalid rr_next={rr_next}")

        pos = 13
        lam_ds = [float(v) for v in vals[pos : pos + self.n_humans]]
        pos += self.n_humans
        for ld in lam_ds:
            if (not math.isfinite(ld)) or ld < -1e-6 or ld > p22.DUAL_MAX_RISK + 1e-3:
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
        n_hp_b = self.n_humans if self.hp_period > 0 else 0
        wq = vals[pos : pos + n_w]
        pos += n_w
        zq_flat = vals[pos : pos + n_pz]
        pos += n_pz
        hq = vals[pos : pos + n_w]
        pos += n_w
        metas = vals[pos : pos + _PENDING_SLOTS]
        pos += _PENDING_SLOTS
        hp_cd_raw = vals[pos : pos + n_hp_b]
        pos += n_hp_b
        sk_u8 = vals[pos:] if self.use_nl else ()

        hp_cd_restored = _validate_hp_cd_rob(hp_cd_raw, self.n_humans, self.hp_mode)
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

        inv_w = 1.0 / p22.WEIGHT_QUANT_SCALE
        for k in range(c):
            b = k * self.dim
            self.W[k] = [wq[b + j] * inv_w for j in range(self.dim)]
            self.H[k] = [_U8_LOG2_LUT[hq[b + j]] for j in range(self.dim)]
        self.norm.n_seen = norm_n
        self.norm.mu = list(n_mean)
        self.norm.var = list(n_var)
        self.lam_dual = [max(0.0, min(p22.DUAL_MAX_RISK, ld)) for ld in lam_ds]
        self.hp_cd = hp_cd_restored
        self.pending_z = pending_restored
        self.step_count = step_count
        self.rr_next = rr_next


class GatedTier3RobL2D:
    """8 KB 5-expert Fixed-Share Modular Multi-Representation E022 Tier-3 Rob-L2D Learner (type 3)."""

    def __init__(
        self,
        n_classes: int,
        d_raw: int,
        gate_enabled: bool = True,
        use_cont: bool = True,
        use_ent: bool = True,
        lr_lin: float = p22.MB_LR_LIN_FAST,
        gamma_lf: float = p22.MB_GAMMA_LIN_FAST,
        lr_nl: float = 1.0,
        lam0_nl: float = 2.0,
        dual_mode: str = DUAL_MODE_PI,
        eta_i: float = 0.014,
        risk_aware: bool = True,
        use_temp: bool = True,
        mon_mode: str = MON_MODE_E022_ROB,
        use_lcb: bool = True,
        use_defer_eta: bool = True,
        use_denoise_em: bool = True,
        allow_chief: bool = True,
        oracle_router: bool = False,
        use_pcur_auditor: bool = True,
        hp_mode: str = HP_MODE_NONE,
        human_delay: int = p22.HUMAN_DELAY,
    ) -> None:
        if dual_mode not in _DUAL_MODE_CODE:
            raise ValueError(f"unknown dual_mode: {dual_mode}")
        if hp_mode not in _HP_MODE_CODE_E22:
            raise ValueError(f"unknown hp_mode: {hp_mode}")
        if not (0 <= human_delay <= _PENDING_SLOTS):
            raise ValueError(f"human_delay must be in 0..{_PENDING_SLOTS}, got {human_delay}")
        self.c = n_classes
        self.d_raw = d_raw
        self.n_humans = p22.M_HUMANS
        self.gate_enabled = gate_enabled
        self.use_cont = use_cont and gate_enabled
        self.use_ent = use_ent and gate_enabled
        self.lr_lin = lr_lin
        self.gamma_lf = gamma_lf
        self.lr_nl = lr_nl
        self.lam0_nl = lam0_nl
        self.dual_mode = dual_mode
        self.eta_i = eta_i
        self.k_p = p22.PI_KP_RATIO * eta_i
        self.risk_aware = risk_aware
        self.use_temp = use_temp
        self.mon_mode = mon_mode
        self.use_lcb = use_lcb
        self.use_defer_eta = use_defer_eta
        self.use_denoise_em = use_denoise_em
        self.allow_chief = allow_chief
        self.oracle_router = oracle_router
        self.use_pcur_auditor = use_pcur_auditor
        self.hp_mode = (
            HP_MODE_NONE
            if (oracle_router or dual_mode in (DUAL_MODE_NEVER, DUAL_MODE_PERIODIC_RR))
            else hp_mode
        )
        self.hp_period = _hp_period_for_mode(self.hp_mode)
        self.human_delay = human_delay
        self.cw = p22.class_miss_weights(n_classes)
        self.ent_key_min = p22.ent_key_min(d_raw)

        self.dim_l = 1 + d_raw
        self.dim_c = 1 + 2 * d_raw + 2 * p22.RFF_NUM_PAIRS
        self.dim_e = self.dim_l + 1

        self.lam_lf = p22.MB_LAM0_LIN_FAST * math.sqrt(self.dim_l / p22.DIM_REF)
        self.lam_ls = p22.MB_LAM0_LIN_SLOW * (self.dim_l / p22.DIM_REF)
        self.lam_cf = lam0_nl * math.sqrt(self.dim_c / p22.DIM_REF)
        self.lam_cs = lam0_nl * (self.dim_c / p22.DIM_REF)
        self.lam_ent = p22.MB_LAM0_ENT * math.sqrt(self.dim_e / p22.DIM_REF)

        self.l2_lf = 1.0 - p22.NEWTON_L2_RATE * (1.0 - gamma_lf)
        self.l2_ls = 1.0 - p22.NEWTON_L2_RATE * (1.0 - p22.MB_GAMMA_LIN_SLOW)
        self.l2_cf = 1.0 - p22.NEWTON_L2_RATE * (1.0 - p22.MB_GAMMA_CF)
        self.l2_cs = 1.0 - p22.NEWTON_L2_RATE * (1.0 - p22.MB_GAMMA_CS)
        self.l2_ent = 1.0 - p22.NEWTON_L2_RATE * (1.0 - p22.MB_GAMMA_ENT)

        self.norm = CausalNormalizer(d_raw)
        self.rff_mat = make_rff_matrix(d_raw, p22.RFF_NUM_PAIRS, p22.RFF_SCALE) if self.use_cont else ()
        self.sketch = BanditEntitySketchPosOnly(n_classes, d_raw, p22.ENTITY_BUCKETS) if self.use_ent else None
        self.temp = OnlineTempScalerEM() if use_temp else None
        self.monitor = Tier3ExactOutlierMonitor(
            self.n_humans,
            n_classes,
            mode=mon_mode,
            use_lcb=use_lcb,
            use_defer_eta=use_defer_eta,
            use_denoise_em=use_denoise_em,
        )

        self.idx_cf = 2 if self.use_cont else -1
        self.idx_cs = 3 if self.use_cont else -1
        self.idx_ent = (4 if self.use_cont else 2) if self.use_ent else -1
        self.n_exp = 1 if not gate_enabled else (2 + (2 if self.use_cont else 0) + (1 if self.use_ent else 0))

        self._packer = self._make_packer()
        self.reset()

    def _flags_bytes(self) -> tuple[int, int]:
        f1 = (
            (_DUAL_MODE_CODE[self.dual_mode] & 0x03)
            | ((_MON_MODE_CODE_E22[self.mon_mode] & 0x07) << 2)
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
            | ((1 if self.hp_period > 0 else 0) << 7)
        )
        return f1, f2

    def _rr_meta_byte(self) -> int:
        return (
            (self.rr_next & 0x0F)
            | ((_HP_MODE_CODE_E22[self.hp_mode] & 0x03) << 4)
            | ((1 if self.use_pcur_auditor else 0) << 7)
        )

    def _make_packer(self) -> struct.Struct:
        n_wl = self.c * self.dim_l
        n_wc = self.c * self.dim_c
        n_we = self.c * self.dim_e
        n_pz = _PENDING_SLOTS * self.c
        n_mon_f = self.monitor.num_floats()
        n_hp_b = self.n_humans if self.hp_period > 0 else 0
        if not self.gate_enabled:
            n_w = n_wl
            n_f = self.n_humans + n_mon_f + 2 * self.d_raw + (2 if self.use_temp else 0)
            n_u8 = n_w + _PENDING_SLOTS + n_hp_b
            return struct.Struct(f"<2sBBBBBBBBBIII{n_f}f{n_w}h{n_pz}h{n_u8}B")
        n_w = 2 * n_wl + (2 * n_wc if self.use_cont else 0) + (n_we if self.use_ent else 0)
        n_f = self.n_humans + n_mon_f + self.n_exp + 2 * self.d_raw + (2 if self.use_temp else 0)
        n_u8 = n_w + _PENDING_SLOTS + n_hp_b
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
            n_base = self.n_exp - 1
            self.weights = [1.0 / n_base] * n_base + [0.0]
        else:
            self.weights = [1.0 / self.n_exp] * self.n_exp

        self.lam_dual: list[float] = [0.0] * self.n_humans
        self.hp_cd: list[int] = (
            [min(p22.HP_INIT_CD, self.hp_period)] * self.n_humans
            if self.hp_period > 0
            else [0] * self.n_humans
        )
        self.pending_z: deque[tuple[int, int, list[float]]] = deque()
        self.step_count: int = 0
        self.rr_next: int = 0
        self.last_was_honeypot: bool = False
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
                z_vec = [math.log(max(p22.PROB_EPS, v)) for v in q_lf]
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
            z_vec = [math.log(max(p22.PROB_EPS, v)) for v in q_mix]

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
        share = p22.MB_ALPHA_SHARE / len(active_idxs)
        one_ma = 1.0 - p22.MB_ALPHA_SHARE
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
                p22.MB_LR_LIN_SLOW, p22.MB_GAMMA_LIN_SLOW, self.lam_ls, self.l2_ls,
            )
            if self.use_cont:
                _bsm_upd_soft_target(
                    self.W_cf, self.H_cf, info["phi_c"], info["phi_csq"], q_list[self.idx_cf], q_target,
                    self.lr_nl, p22.MB_GAMMA_CF, self.lam_cf, self.l2_cf,
                )
                _bsm_upd_soft_target(
                    self.W_cs, self.H_cs, info["phi_c"], info["phi_csq"], q_list[self.idx_cs], q_target,
                    self.lr_nl * p22.MB_LR_CS_RATIO, p22.MB_GAMMA_CS, self.lam_cs, self.l2_cs,
                )
            if self.use_ent and active[self.idx_ent]:
                _bsm_upd_soft_target(
                    self.W_es, self.H_es, phi_l, phi_lsq, q_list[self.idx_ent], q_target,
                    p22.MB_LR_ENT, p22.MB_GAMMA_ENT, self.lam_ent, self.l2_ent, info["escores"],
                )
                if q_target[fb] >= p22.SKETCH_CLEAN_POST_MIN:
                    self.sketch.update_full_feedback(info["keys"], fb)
        else:
            _bsm_upd_bandit(
                self.W_lf, self.H_lf, phi_l, phi_lsq, q_list[0], a_taken, fb,
                self.lr_lin, self.gamma_lf, self.lam_lf, self.l2_lf,
            )
            _bsm_upd_bandit(
                self.W_ls, self.H_ls, phi_l, phi_lsq, q_list[1], a_taken, fb,
                p22.MB_LR_LIN_SLOW, p22.MB_GAMMA_LIN_SLOW, self.lam_ls, self.l2_ls,
            )
            if self.use_cont:
                _bsm_upd_bandit(
                    self.W_cf, self.H_cf, info["phi_c"], info["phi_csq"], q_list[self.idx_cf], a_taken, fb,
                    self.lr_nl, p22.MB_GAMMA_CF, self.lam_cf, self.l2_cf,
                )
                _bsm_upd_bandit(
                    self.W_cs, self.H_cs, info["phi_c"], info["phi_csq"], q_list[self.idx_cs], a_taken, fb,
                    self.lr_nl * p22.MB_LR_CS_RATIO, p22.MB_GAMMA_CS, self.lam_cs, self.l2_cs,
                )
            if self.use_ent and active[self.idx_ent]:
                _bsm_upd_bandit(
                    self.W_es, self.H_es, phi_l, phi_lsq, q_list[self.idx_ent], a_taken, fb,
                    p22.MB_LR_ENT, p22.MB_GAMMA_ENT, self.lam_ent, self.l2_ent, info["escores"],
                )
                self.sketch.update_bandit(info["keys"], a_taken, fb)

    def _eval(
        self,
        x: tuple[float, ...],
        tokens_before: list[float] | tuple[float, ...],
        oracle_etas: tuple[tuple[float, ...], ...] | None = None,
    ) -> tuple[int, int, list[float], bool, bool, dict[str, Any]]:
        info = self._eval_mix(x)
        if self.oracle_router and oracle_etas is not None:
            eta_routes = [list(oracle_etas[m]) for m in range(self.n_humans)]
        else:
            eta_routes = [self.monitor.routing_eta_vec(m) for m in range(self.n_humans)]
        decision, a_star, wants, is_hp = _choose_tier3_rob_action(
            info["p_cal"], self.cw, tokens_before, self.dual_mode, self.risk_aware,
            self.allow_chief, self.lam_dual, self.k_p, self.step_count, self.rr_next, eta_routes,
            self.hp_mode, self.oracle_router, self.monitor, self.hp_cd,
        )
        return decision, a_star, info["p_cal"], wants, is_hp, info

    def decide(
        self,
        x: tuple[float, ...],
        tokens_before: list[float] | tuple[float, ...],
        oracle_etas: tuple[tuple[float, ...], ...] | None = None,
    ) -> tuple[int, int, list[float], bool]:
        decision, a_star, p_cal, wants, _, _ = self._eval(x, tokens_before, oracle_etas)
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
        p_saved = _softmax_scaled(z_old, beta_cal)
        info_o = self._eval_mix(x_old)
        z_aud = info_o["z_vec"] if self.use_pcur_auditor else z_old
        p_audit = _softmax_scaled(z_aud, min(p22.MON_BETA_AUD_CAP, beta_cal))

        if not self.oracle_router:
            self.monitor.update(m_old, p_audit, y_tilde)
            eta_em = self.monitor.em_eta_vec(m_old)
        else:
            if oracle_eta_vec is None:
                raise ValueError("oracle_router requires oracle_eta_vec on delayed observation")
            eta_em = list(oracle_eta_vec)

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
        a_star: int,
        is_hp: bool,
        feedback: int | None,
        tokens_after: list[float] | tuple[float, ...],
        info: dict[str, Any],
        oracle_eta_vec: tuple[float, ...] | list[float] | None = None,
    ) -> None:
        self._record_last_weights(info)
        self.last_was_honeypot = (decision < 0) and is_hp
        self.lam_dual = _update_lam_pi_vec(self.lam_dual, self.dual_mode, self.eta_i, tokens_after)
        self.norm.update(x)
        z_vec = info["z_vec"]
        p_cal = info["p_cal"]
        if decision < 0:
            m = p22.defer_expert_index(decision)
            if self.hp_period > 0 and (is_hp or p_cal[a_star] >= p22.HP_TAU_RESET):
                self.hp_cd[m] = self.hp_period
            if self.dual_mode == DUAL_MODE_PERIODIC_RR:
                self.rr_next = (self.rr_next + 1) % len(p22.PERIODIC_RR_CYCLE)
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
        if self.hp_period > 0:
            for hm in range(self.n_humans):
                if self.hp_cd[hm] > 0:
                    self.hp_cd[hm] -= 1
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
        ev_dec, a_star, _, _, ev_hp, info = self._eval(x, tokens_before, oracle_etas)
        o_vec = oracle_etas[p22.defer_expert_index(decision)] if (oracle_etas is not None and decision < 0) else None
        is_hp = ev_hp if decision == ev_dec else False
        self._apply_step(x, decision, a_star, is_hp, feedback, tokens_after, info, o_vec)

    def decide_and_update(
        self,
        x: tuple[float, ...],
        tokens_before: list[float],
        y_true: int,
        y_humans: tuple[int, ...] | list[int],
        oracle_etas: tuple[tuple[float, ...], ...] | None = None,
    ) -> tuple[int, int, list[float], bool, list[float]]:
        decision, a_star, p_cal, wants, is_hp, info = self._eval(x, tokens_before, oracle_etas)
        tokens_after = list(tokens_before)
        if decision < 0:
            m = p22.defer_expert_index(decision)
            tokens_after[m] -= 1.0
            fb = y_humans[m] if self.human_delay == 0 else None
            o_vec = oracle_etas[m] if oracle_etas is not None else None
        else:
            fb = 1 if decision == y_true else 0
            o_vec = None
        self._apply_step(x, decision, a_star, is_hp, fb, tokens_after, info, o_vec)
        return decision, a_star, p_cal, wants, tokens_after

    def state_size_bytes(self) -> int:
        return self._packer.size

    def serialize_state(self) -> bytes:
        n_p, metas, zq_flat = _pack_pending_tier3(self.pending_z, self.step_count, self.c, self.n_humans)
        n_aut, mon_floats = self.monitor.pack_fields()
        wscale = p22.WEIGHT_QUANT_SCALE
        f1, f2 = self._flags_bytes()
        hp_part = list(self.hp_cd) if self.hp_period > 0 else []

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
                p22.STATE_MAGIC,
                p22.STATE_VERSION,
                TYPE_GATED_TIER3_ROB,
                self.c,
                self.d_raw,
                f1,
                f2,
                n_p,
                self.n_humans,
                self._rr_meta_byte(),
                self.step_count,
                self.norm.n_seen,
                n_aut,
                *floats,
                *wq,
                *zq_flat,
                *hq,
                *metas,
                *hp_part,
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
        u8s = hq + metas + hp_part
        if self.use_ent:
            floats.append(self.sketch.base_n)
            floats.extend(self.sketch.base)
            u8s.extend(self.sketch.pack_u8())
        floats.extend(self.norm.mu)
        floats.extend(self.norm.var)
        if self.temp is not None:
            floats.extend(self.temp.pack_floats())

        return self._packer.pack(
            p22.STATE_MAGIC,
            p22.STATE_VERSION,
            TYPE_GATED_TIER3_ROB,
            self.c,
            self.d_raw,
            f1,
            f2,
            n_p,
            self.n_humans,
            self._rr_meta_byte(),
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
            raise ValueError(f"GatedTier3RobL2D state size {len(data)} != {self._packer.size}")
        vals = self._packer.unpack(data)
        magic, ver, m_type, c, d_raw, f1, f2, n_p, n_h, rr_byte, step_count, norm_n, n_aut = vals[:13]
        exp_f1, exp_f2 = self._flags_bytes()
        if magic != p22.STATE_MAGIC or ver != p22.STATE_VERSION or m_type != TYPE_GATED_TIER3_ROB:
            raise ValueError(f"invalid header: magic={magic!r} ver={ver} type={m_type}")
        if c != self.c or d_raw != self.d_raw or f1 != exp_f1 or f2 != exp_f2 or n_h != self.n_humans:
            raise ValueError("incompatible GatedTier3RobL2D dimensions/flags")
        if (rr_byte & 0x40) != 0:
            raise ValueError(f"invalid reserved rr_byte bit: {rr_byte:#x}")
        rr_next = rr_byte & 0x0F
        hp_code = (rr_byte >> 4) & 0x03
        pcur_bit = (rr_byte >> 7) & 0x01
        if hp_code != _HP_MODE_CODE_E22[self.hp_mode]:
            raise ValueError(f"incompatible hp_mode code {hp_code}")
        if pcur_bit != (1 if self.use_pcur_auditor else 0):
            raise ValueError("incompatible use_pcur_auditor flag")
        if rr_next >= len(p22.PERIODIC_RR_CYCLE):
            raise ValueError(f"invalid rr_next={rr_next}")

        pos = 13
        lam_ds = [float(v) for v in vals[pos : pos + self.n_humans]]
        pos += self.n_humans
        for ld in lam_ds:
            if (not math.isfinite(ld)) or ld < -1e-6 or ld > p22.DUAL_MAX_RISK + 1e-3:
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

        inv_w = 1.0 / p22.WEIGHT_QUANT_SCALE
        n_wl = c * self.dim_l
        n_wc = c * self.dim_c
        n_we = c * self.dim_e
        n_pz = _PENDING_SLOTS * c
        n_hp_b = self.n_humans if self.hp_period > 0 else 0

        if not self.gate_enabled:
            wq = vals[pos : pos + n_wl]
            pos += n_wl
            zq_flat = vals[pos : pos + n_pz]
            pos += n_pz
            hq = vals[pos : pos + n_wl]
            pos += n_wl
            metas = vals[pos : pos + _PENDING_SLOTS]
            pos += _PENDING_SLOTS
            hp_cd_raw = vals[pos : pos + n_hp_b]
            hp_cd_restored = _validate_hp_cd_rob(hp_cd_raw, self.n_humans, self.hp_mode)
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
            self.lam_dual = [max(0.0, min(p22.DUAL_MAX_RISK, ld)) for ld in lam_ds]
            self.hp_cd = hp_cd_restored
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
        hp_cd_raw = vals[pos : pos + n_hp_b]
        pos += n_hp_b
        sk_u8 = vals[pos:] if self.use_ent else ()

        hp_cd_restored = _validate_hp_cd_rob(hp_cd_raw, self.n_humans, self.hp_mode)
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
        self.lam_dual = [max(0.0, min(p22.DUAL_MAX_RISK, ld)) for ld in lam_ds]
        self.hp_cd = hp_cd_restored
        self.pending_z = pending_restored
        self.step_count = step_count
        self.rr_next = rr_next


def run_e022_stream_cost(
    model: SingleTier3RobL2D | GatedTier3RobL2D,
    rows: tuple[tuple[tuple[float, ...], int], ...],
    ds_name: str,
    split_name: str,
    n_classes: int,
) -> float:
    """Fast strictly causal E022 evaluation returning mean total cost (for DEV selection)."""
    model.reset()
    cw = p22.class_miss_weights(n_classes)
    n_h = p22.M_HUMANS
    tokens = list(p22.TOKEN_INIT)
    pending: deque[tuple[int, tuple[float, ...], int, tuple[float, ...] | None]] = deque()
    is_oracle = getattr(model, "oracle_router", False)
    tot_cost = 0.0

    for t, (x, y_true) in enumerate(rows):
        while pending and pending[0][0] <= t:
            _, x_old, y_tilde_old, o_vec_old = pending.popleft()
            model.observe_delayed_human(x_old, y_tilde_old, o_vec_old)

        for m in range(n_h):
            nt = tokens[m] + p22.BUDGET_PER_HUMAN[m]
            cap_m = p22.TOKEN_CAP[m]
            tokens[m] = cap_m if nt > cap_m else nt

        true_etas = p22.true_tier3_eta_matrix(t, n_classes)
        oracle_arg = true_etas if is_oracle else None
        y_humans = [0] * n_h
        h_errs = [False] * n_h
        for m in range(n_h):
            yh, he = p22.sample_tier3_label(ds_name, split_name, t, m, y_true, n_classes)
            y_humans[m] = yh
            h_errs[m] = he

        decision, _, _, _, tokens = model.decide_and_update(x, tokens, y_true, y_humans, oracle_arg)
        if decision < 0:
            m = p22.defer_expert_index(decision)
            tot_cost += p22.COST_REVIEW_BY_HUMAN[m] + (cw[y_true] if h_errs[m] else 0.0)
            if p22.HUMAN_DELAY > 0:
                pending.append((t + p22.HUMAN_DELAY, x, y_humans[m], true_etas[m] if is_oracle else None))
        else:
            if decision != y_true:
                tot_cost += cw[y_true]

    return tot_cost / len(rows)


def run_e022_blocks(
    model: SingleTier3RobL2D | GatedTier3RobL2D,
    rows: tuple[tuple[tuple[float, ...], int], ...],
    ds_name: str,
    split_name: str,
    n_classes: int,
    block_size: int,
    start_row_offset: int,
    model_name: str,
) -> list[dict[str, Any]]:
    """Run strictly causal E022 3-tier stream and return per-block metric rows."""
    model.reset()
    cw = p22.class_miss_weights(n_classes)
    n_h = p22.M_HUMANS
    tokens = list(p22.TOKEN_INIT)
    pending: deque[tuple[int, tuple[float, ...], int, tuple[float, ...] | None]] = deque()
    is_oracle = getattr(model, "oracle_router", False)
    peak_b = model.state_size_bytes()
    if peak_b > p22.STATE_CAP_BYTES:
        raise ValueError(f"{model_name} state {peak_b}B > {p22.STATE_CAP_BYTES}B")

    n_blocks = len(rows) // block_size
    out_rows: list[dict[str, Any]] = []
    tot_def_per_h = [0] * n_h

    for b in range(n_blocks):
        s0 = b * block_size
        s1 = s0 + block_size
        swapped_flag = 1 if ((s0 // p22.SHIFT_PERIOD) % 2 == 1) else 0
        late_half_flag = 1 if ((s0 % p22.SHIFT_PERIOD) >= (p22.SHIFT_PERIOD // 2)) else 0

        b_cost = 0.0
        b_def_h = [0] * n_h
        b_hp_h = [0] * n_h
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
                nt = tokens[m] + p22.BUDGET_PER_HUMAN[m]
                cap_m = p22.TOKEN_CAP[m]
                tokens[m] = cap_m if nt > cap_m else nt

            true_etas = p22.true_tier3_eta_matrix(idx, n_classes)
            oracle_arg = true_etas if is_oracle else None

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
                yh, he = p22.sample_tier3_label(ds_name, split_name, idx, m, y_true, n_classes)
                y_humans[m] = yh
                h_errs[m] = he

            decision, _, _, wants, tokens = model.decide_and_update(x, tokens, y_true, y_humans, oracle_arg)
            is_crit = cw[y_true] > 1.5
            if is_crit:
                b_crit_tot += 1

            if decision < 0:
                m = p22.defer_expert_index(decision)
                b_def_h[m] += 1
                tot_def_per_h[m] += 1
                if model.last_was_honeypot:
                    b_hp_h[m] += 1
                if m in (0, 1) and true_etas[m][y_true] <= 0.05:
                    b_right_spec += 1
                b_cost += p22.COST_REVIEW_BY_HUMAN[m] + (cw[y_true] if h_errs[m] else 0.0)
                if is_crit and h_errs[m]:
                    b_crit_miss += 1
                if p22.HUMAN_DELAY > 0:
                    pending.append((idx + p22.HUMAN_DELAY, x, y_humans[m], true_etas[m] if is_oracle else None))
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
                "n_hp_h01": b_hp_h[0] + b_hp_h[1],
                "n_hp_h2": b_hp_h[2],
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
        cap_rate = p22.max_allowed_per_human_rate(m, n_total)
        if (tot_def_per_h[m] / n_total) > cap_rate:
            raise AssertionError(
                f"per-desk budget violation on {ds_name}/{model_name} desk H{m}: "
                f"{tot_def_per_h[m]/n_total:.6f} > {cap_rate:.6f}"
            )
    return out_rows
