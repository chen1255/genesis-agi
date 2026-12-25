"""E015 8 KB 4-Domain Budget-Constrained (B=25%) & Delayed (D=10) HITL Selective Abstention models.

Python 3.12 standard library ONLY (zero third-party dependencies).
Implements strictly causal budgeted & delayed selective-abstention learners under a hard
8,192 B recoverable binary state cap (`b"GF"` v1) across covtype (C=7, d=12), rialto (C=10, d=27),
insects (C=6, d=33), and gasdrift (C=6, d=32):
  - SingleDualAbstain (types 1 & 2): single-timescale linear or joint Quad+RFF12 + integer
    BanditEntitySketchPosOnly with 16 B Unbiased Delayed Platt Calibrator, 4 B online primal-dual
    shadow price (`lam_dual`), and serialized in-flight `pending_cal` FIFO queue (<= 10 entries).
  - GatedDualAbstain (type 3): 8 KB 5-expert dimension-aware Fixed-Share Modular Multi-Representation
    learner with Scale-Invariant Key-Presence Gated `BanditEntitySketchPosOnly`
    (`len(keys) >= max(4, d_raw // 2)`), 16 B Unbiased Delayed Platt Calibrator, 4 B online
    primal-dual Lagrangian shadow price, and serialized in-flight `pending_cal` FIFO queue.
    When `gate_enabled=False`, collapses BIT-FOR-BIT to
    `SingleDualAbstain(c, d_raw, use_nl=False, lr=1.0, gamma=0.95, lam0=1.0, dim_scaled=True,
                       eta_lam=eta_lam, cal_gamma=cal_gamma, use_cal=use_cal, use_dual=use_dual)`.
"""

from __future__ import annotations

import math
import struct
from collections import deque
from typing import Any

from genesis import protocol15 as p15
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
from genesis.selective_abstain import ABSTAIN, OnlinePlattCalibrator

TYPE_SINGLE_LIN_DUAL = 1
TYPE_SINGLE_NL_DUAL = 2
TYPE_GATED_MODREP_DUAL = 3

_PENDING_SLOTS = p15.HUMAN_DELAY  # 10 fixed slots in binary codec (60 B + 1 B count)


def _q_i16_w(v: float) -> int:
    q = int(round(v * p15.WEIGHT_QUANT_SCALE))
    return 32767 if q > 32767 else (-32768 if q < -32768 else q)


def _validate_gf_header(blob: bytes, expected_type: int) -> None:
    if not isinstance(blob, (bytes, bytearray)):
        raise ValueError("state blob must be bytes")
    if len(blob) < 4:
        raise ValueError("state blob truncated before header")
    if len(blob) > p15.STATE_CAP_BYTES:
        raise ValueError(f"state blob {len(blob)} B exceeds {p15.STATE_CAP_BYTES} B cap")
    if blob[:2] != p15.STATE_MAGIC:
        raise ValueError(f"bad state magic: {blob[:2]!r}")
    if blob[2] != p15.STATE_VERSION:
        raise ValueError(f"unsupported state version: {blob[2]}")
    if blob[3] != expected_type:
        raise ValueError(f"unexpected model type {blob[3]}, expected {expected_type}")


def _pack_pending_cal(
    pending: deque[tuple[int, int, float]],
    step_count: int,
) -> tuple[int, list[int], list[float]]:
    n_p = len(pending)
    if n_p > _PENDING_SLOTS:
        raise ValueError(f"pending_cal overflow: {n_p} > {_PENDING_SLOTS}")
    u8_vals: list[int] = []
    f32_vals: list[float] = []
    for t_due, a_star, q_max in pending:
        delta = t_due - step_count
        if not (0 <= delta <= _PENDING_SLOTS):
            raise ValueError(f"invalid pending due_delta {delta}")
        u8_vals.append(delta)
        u8_vals.append(a_star)
        f32_vals.append(q_max)
    for _ in range(_PENDING_SLOTS - n_p):
        u8_vals.append(0)
        u8_vals.append(0)
        f32_vals.append(0.0)
    return n_p, u8_vals, f32_vals


def _restore_pending_cal(
    n_p: int,
    u8_vals: tuple[int, ...] | list[int],
    f32_vals: tuple[float, ...] | list[float],
    step_count: int,
    n_classes: int,
) -> deque[tuple[int, int, float]]:
    if not (0 <= n_p <= _PENDING_SLOTS):
        raise ValueError(f"invalid n_pending {n_p}")
    out: deque[tuple[int, int, float]] = deque()
    for i in range(n_p):
        delta = int(u8_vals[2 * i])
        a_star = int(u8_vals[2 * i + 1])
        q_max = float(f32_vals[i])
        if not (0 <= delta <= _PENDING_SLOTS):
            raise ValueError(f"invalid restored due_delta {delta}")
        if not (0 <= a_star < n_classes):
            raise ValueError(f"invalid restored pending a_star {a_star}")
        if (not math.isfinite(q_max)) or not (0.0 < q_max < 1.0):
            raise ValueError(f"invalid restored pending q_max {q_max}")
        out.append((step_count + delta, a_star, q_max))
    for i in range(n_p, _PENDING_SLOTS):
        if u8_vals[2 * i] != 0 or u8_vals[2 * i + 1] != 0 or f32_vals[i] != 0.0:
            raise ValueError("non-zero padding in unused pending_cal slot")
    return out


class SingleDualAbstain:
    """Single-timescale Fisher Softmax with Delayed Platt + Online Primal-Dual Shadow Price (`b"GF"` v1)."""

    def __init__(
        self,
        n_classes: int,
        d_raw: int,
        use_nl: bool = False,
        lr: float = 1.0,
        gamma: float = 0.995,
        lam0: float = 1.0,
        dim_scaled: bool = False,
        eta_lam: float = 0.020,
        cal_gamma: float = p15.CAL_GAMMA,
        use_cal: bool = True,
        use_dual: bool = True,
        n_rff_pairs: int = p15.RFF_NUM_PAIRS,
        rff_scale: float = p15.RFF_SCALE,
        ent_buckets: int = p15.ENTITY_BUCKETS,
        budget_rate: float = p15.BUDGET_RATE,
        human_delay: int = p15.HUMAN_DELAY,
    ) -> None:
        if n_classes < 2 or d_raw < 1 or lr <= 0.0 or not (0.0 < gamma <= 1.0) or lam0 <= 0.0:
            raise ValueError("invalid SingleDualAbstain parameters")
        if eta_lam < 0.0 or not (0.0 < budget_rate <= 1.0) or not (0 <= human_delay <= _PENDING_SLOTS):
            raise ValueError("invalid budget/delay parameters")
        self.c = n_classes
        self.d_raw = d_raw
        self.use_nl = use_nl
        self.lr = lr
        self.gamma = gamma
        self.lam0 = lam0
        self.dim_scaled = dim_scaled
        self.eta_lam = eta_lam
        self.use_cal = use_cal
        self.use_dual = use_dual
        self.budget_rate = budget_rate
        self.human_delay = human_delay
        self.l2_pull = 1.0 - p15.NEWTON_L2_RATE * (1.0 - gamma)

        self.norm = CausalNormalizer(d_raw)
        self.rff_mat = make_rff_matrix(d_raw, n_rff_pairs, rff_scale) if use_nl else ()
        self.sketch = BanditEntitySketchPosOnly(n_classes, d_raw, ent_buckets) if use_nl else None
        self.cal = OnlinePlattCalibrator(gamma=cal_gamma, use_epi_js=False) if use_cal else None
        self.dim_f = (1 + 2 * d_raw + 2 * n_rff_pairs) if use_nl else (1 + d_raw)
        self.dim = self.dim_f + (1 if use_nl else 0)
        self.lam = (lam0 * math.sqrt(self.dim / p15.DIM_REF)) if dim_scaled else lam0

        n_w = n_classes * self.dim
        n_cal = 4 if use_cal else 0
        # Header: magic(2s), ver(B), type(B), flags(B), c(B), d_raw(B), n_pending(B), n_seen(I), step_count(I)
        # Floats: lam_dual(1f), pending_q(_PENDING_SLOTS f), [base_n + base(c)], mu(d_raw), var(d_raw), cal(n_cal)
        # Weights: wq(n_w h), hq(n_w B), pending_u8(2*_PENDING_SLOTS B), [skq(n_sk B)]
        if use_nl:
            n_sk = ent_buckets * (n_classes + 1)
            n_f = 1 + _PENDING_SLOTS + 1 + n_classes + 2 * d_raw + n_cal
            self._packer = struct.Struct(f"<2sBBBBBBII{n_f}f{n_w}h{n_w + 2 * _PENDING_SLOTS + n_sk}B")
        else:
            n_f = 1 + _PENDING_SLOTS + 2 * d_raw + n_cal
            self._packer = struct.Struct(f"<2sBBBBBBII{n_f}f{n_w}h{n_w + 2 * _PENDING_SLOTS}B")
        if self._packer.size > p15.STATE_CAP_BYTES:
            raise ValueError(f"SingleDualAbstain state {self._packer.size}B > {p15.STATE_CAP_BYTES}B")
        self.reset()

    def reset(self) -> None:
        self.norm.reset()
        if self.sketch is not None:
            self.sketch.reset()
        if self.cal is not None:
            self.cal.reset()
        self.W = [[0.0] * self.dim for _ in range(self.c)]
        self.H = [[0.0] * self.dim for _ in range(self.c)]
        self.lam_dual = 0.0
        self.pending_cal: deque[tuple[int, int, float]] = deque()
        self.step_count = 0

    def _eval(self, x: tuple[float, ...], can_abstain: bool = True):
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
        q_max = max(p15.PROB_EPS, min(1.0 - p15.PROB_EPS, qs[a_star]))
        p_cal = self.cal.predict(q_max) if self.cal is not None else q_max
        tau = max(0.0, p15.TAU_BAYES - (self.lam_dual if self.use_dual else 0.0))
        wants = p_cal < tau
        decision = ABSTAIN if (wants and can_abstain) else a_star
        return decision, a_star, q_max, p_cal, wants, qs, phi, phi_sq, escores, keys

    def decide(self, x: tuple[float, ...], can_abstain: bool = True) -> tuple[int, int, float, bool]:
        """Strictly read-only causal decision given x_t and token availability."""
        decision, a_star, _, p_cal, wants, _, _, _, _, _ = self._eval(x, can_abstain=can_abstain)
        return decision, a_star, p_cal, wants

    def observe_delayed_label(self, x_old: tuple[float, ...], y_old: int) -> None:
        """Process a matured human-review ticket (x_{t-D}, y_{t-D}) strictly at step t >= t_due."""
        if not (0 <= y_old < self.c):
            raise ValueError(f"invalid delayed class {y_old}")
        if not self.pending_cal:
            raise ValueError("delayed label arrived with empty pending_cal queue")
        t_due, a_old, q_old = self.pending_cal.popleft()
        if t_due > self.step_count:
            raise ValueError(f"delayed label matured early: due {t_due} > step {self.step_count}")
        if self.cal is not None:
            self.cal.update(q_old, 1 if a_old == y_old else 0)
        _, _, _, _, _, qs, phi, phi_sq, escores, keys = self._eval(x_old, can_abstain=False)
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
        q_max: float,
        qs: list[float],
        phi: list[float],
        phi_sq: list[float],
        escores: list[float] | None,
        keys: list[int] | None,
    ) -> None:
        if decision == ABSTAIN:
            if feedback is not None:
                raise ValueError("ABSTAIN step must NOT receive immediate y_t feedback under delay")
            self.pending_cal.append((self.step_count + self.human_delay, a_star, q_max))
        else:
            if feedback not in (0, 1):
                raise ValueError(f"invalid binary reward {feedback}")
            if self.cal is not None:
                self.cal.update(q_max, feedback)
            _bsm_upd_bandit(
                self.W, self.H, phi, phi_sq, qs, decision, feedback,
                self.lr, self.gamma, self.lam, self.l2_pull, escores,
            )
            if self.sketch is not None:
                self.sketch.update_bandit(keys, decision, feedback)

        self.norm.update(x)
        if self.use_dual:
            grad = (1.0 if wants else 0.0) - self.budget_rate
            nl = self.lam_dual + self.eta_lam * grad
            self.lam_dual = p15.DUAL_MIN if nl < p15.DUAL_MIN else (p15.DUAL_MAX if nl > p15.DUAL_MAX else nl)
        self.step_count += 1

    def observe_step(
        self,
        x: tuple[float, ...],
        decision: int,
        a_star: int,
        feedback: int | None,
        wants: bool,
    ) -> None:
        if decision != ABSTAIN and not (0 <= decision < self.c):
            raise ValueError(f"invalid action {decision}")
        _, _, q_max, _, _, qs, phi, phi_sq, escores, keys = self._eval(x, can_abstain=(decision == ABSTAIN))
        self._apply_step(x, decision, a_star, feedback, wants, q_max, qs, phi, phi_sq, escores, keys)

    def step_fused(
        self,
        x: tuple[float, ...],
        y_true: int,
        can_abstain: bool,
    ) -> tuple[int, int, float, bool, float, int]:
        """Fused decision + immediate step update (bit-exact with decide + observe_step).
        Never leaks y_true into ABSTAIN branch; caller enqueues delayed (t + D, x, y_true).
        """
        if not (0 <= y_true < self.c):
            raise ValueError(f"invalid class {y_true}")
        decision, a_star, q_max, p_cal, wants, qs, phi, phi_sq, escores, keys = self._eval(x, can_abstain=can_abstain)
        correct = 1 if a_star == y_true else 0
        if decision == ABSTAIN:
            cost = p15.COST_ABSTAIN
            fb: int | None = None
        else:
            cost = 0.0 if correct == 1 else p15.COST_ERROR
            fb = correct
        self._apply_step(x, decision, a_star, fb, wants, q_max, qs, phi, phi_sq, escores, keys)
        return decision, a_star, p_cal, wants, cost, correct

    def state_size_bytes(self) -> int:
        return self._packer.size

    def dump_state(self) -> bytes:
        wq = [_q_i16_w(v) for row in self.W for v in row]
        hq = [_q_log2_u8(v) for row in self.H for v in row]
        flags = (1 if self.dim_scaled else 0) | (2 if self.use_cal else 0) | (4 if self.use_dual else 0)
        n_p, p_u8, p_f32 = _pack_pending_cal(self.pending_cal, self.step_count)
        cal_f = self.cal.pack_floats() if self.cal is not None else []
        if self.use_nl:
            skq = self.sketch.pack_u8()
            return self._packer.pack(
                p15.STATE_MAGIC,
                p15.STATE_VERSION,
                TYPE_SINGLE_NL_DUAL,
                flags,
                self.c,
                self.d_raw,
                n_p,
                self.norm.n_seen,
                self.step_count,
                self.lam_dual,
                *p_f32,
                self.sketch.base_n,
                *self.sketch.base,
                *self.norm.mu,
                *self.norm.var,
                *cal_f,
                *wq,
                *hq,
                *p_u8,
                *skq,
            )
        return self._packer.pack(
            p15.STATE_MAGIC,
            p15.STATE_VERSION,
            TYPE_SINGLE_LIN_DUAL,
            flags,
            self.c,
            self.d_raw,
            n_p,
            self.norm.n_seen,
            self.step_count,
            self.lam_dual,
            *p_f32,
            *self.norm.mu,
            *self.norm.var,
            *cal_f,
            *wq,
            *hq,
            *p_u8,
        )

    def restore_state(self, blob: bytes) -> None:
        exp_type = TYPE_SINGLE_NL_DUAL if self.use_nl else TYPE_SINGLE_LIN_DUAL
        _validate_gf_header(blob, exp_type)
        if len(blob) != self._packer.size:
            raise ValueError(f"expected {self._packer.size}B, got {len(blob)}B")
        vals = self._packer.unpack(blob)
        flags, c, d_raw, n_p, n_seen, step_count = vals[3], vals[4], vals[5], vals[6], vals[7], vals[8]
        exp_flags = (1 if self.dim_scaled else 0) | (2 if self.use_cal else 0) | (4 if self.use_dual else 0)
        if flags != exp_flags or c != self.c or d_raw != self.d_raw:
            raise ValueError("SingleDualAbstain header mismatch")
        pos = 9
        lam_dual = float(vals[pos])
        pos += 1
        if (not math.isfinite(lam_dual)) or not (p15.DUAL_MIN - 1e-6 <= lam_dual <= p15.DUAL_MAX + 1e-6):
            raise ValueError(f"invalid lam_dual {lam_dual}")
        p_f32 = vals[pos : pos + _PENDING_SLOTS]
        pos += _PENDING_SLOTS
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
        n_w = c * self.dim
        wq = vals[pos : pos + n_w]
        pos += n_w
        hq = vals[pos : pos + n_w]
        pos += n_w
        p_u8 = vals[pos : pos + 2 * _PENDING_SLOTS]
        pos += 2 * _PENDING_SLOTS
        tmp_pend = _restore_pending_cal(n_p, p_u8, p_f32, step_count, c)

        inv_w = 1.0 / p15.WEIGHT_QUANT_SCALE
        wc = p15.WEIGHT_CLIP + 1e-3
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
        self.lam_dual = max(p15.DUAL_MIN, min(p15.DUAL_MAX, lam_dual))
        self.pending_cal = tmp_pend
        self.step_count = step_count


class GatedDualAbstain:
    """8 KB 5-Expert Dimension-Aware Modular Selective Abstainer with Key-Presence Gating & Online Dual Control.

    Worst-case binary state (rialto C=10, d=27): exact 7,651 B <= 8,192 B (541 B headroom).
    When `gate_enabled=False`, collapses BIT-FOR-BIT to
    `SingleDualAbstain(c, d_raw, use_nl=False, lr=lr_lin, gamma=gamma_lf, lam0=1.0, dim_scaled=True,
                       eta_lam=eta_lam, cal_gamma=cal_gamma, use_cal=use_cal, use_dual=use_dual)`.
    """

    def __init__(
        self,
        n_classes: int,
        d_raw: int,
        lr_nl: float = 1.3,
        lam0_nl: float = 2.0,
        eta_lam: float = 0.020,
        cal_gamma: float = p15.CAL_GAMMA,
        use_cal: bool = True,
        use_dual: bool = True,
        use_cont: bool = True,
        use_ent: bool = True,
        ent_key_min: int | None = None,
        gate_enabled: bool = True,
        never_abstain: bool = False,
        periodic_only: bool = False,
        full_oracle: bool = False,
        lr_lin: float = p15.MB_LR_LIN_FAST,
        gamma_lf: float = p15.MB_GAMMA_LIN_FAST,
        lr_lin_slow: float = p15.MB_LR_LIN_SLOW,
        gamma_ls: float = p15.MB_GAMMA_LIN_SLOW,
        gamma_cf: float = p15.MB_GAMMA_CF,
        gamma_cs: float = p15.MB_GAMMA_CS,
        alpha_share: float = p15.MB_ALPHA_SHARE,
        n_rff_pairs: int = p15.RFF_NUM_PAIRS,
        rff_scale: float = p15.RFF_SCALE,
        ent_buckets: int = p15.ENTITY_BUCKETS,
        budget_rate: float = p15.BUDGET_RATE,
        human_delay: int = p15.HUMAN_DELAY,
    ) -> None:
        if n_classes < 2 or d_raw < 1 or lr_nl <= 0.0 or lam0_nl <= 0.0 or eta_lam < 0.0:
            raise ValueError("invalid GatedDualAbstain hyperparameters")
        if not (0.0 < gamma_lf <= 1.0 and 0.0 < gamma_ls <= 1.0 and 0.0 < gamma_cf <= 1.0 and 0.0 < gamma_cs <= 1.0):
            raise ValueError("invalid discount factors")
        if not (0.0 < budget_rate <= 1.0) or not (0 <= human_delay <= _PENDING_SLOTS):
            raise ValueError("invalid budget/delay parameters")
        if never_abstain and periodic_only:
            raise ValueError("cannot set both never_abstain and periodic_only")

        self.c = n_classes
        self.d_raw = d_raw
        self.gate_enabled = gate_enabled
        self.use_cont = use_cont and gate_enabled
        self.use_ent = use_ent and gate_enabled
        self.ent_key_min = p15.ent_key_min(d_raw) if ent_key_min is None else int(ent_key_min)
        self.never_abstain = never_abstain
        self.periodic_only = periodic_only
        self.full_oracle = full_oracle
        self.use_cal = use_cal and (not never_abstain) and (not periodic_only)
        self.use_dual = use_dual and (not never_abstain) and (not periodic_only)
        self.eta_lam = eta_lam
        self.alpha_share = alpha_share
        self.budget_rate = budget_rate
        self.human_delay = human_delay

        self.lr_lf = lr_lin
        self.gamma_lf = gamma_lf
        self.l2_lf = 1.0 - p15.NEWTON_L2_RATE * (1.0 - gamma_lf)
        self.lr_ls = lr_lin_slow
        self.gamma_ls = gamma_ls
        self.l2_ls = 1.0 - p15.NEWTON_L2_RATE * (1.0 - gamma_ls)
        self.lr_cf = lr_nl
        self.gamma_cf = gamma_cf
        self.l2_cf = 1.0 - p15.NEWTON_L2_RATE * (1.0 - gamma_cf)
        self.lr_cs = p15.MB_LR_CS_RATIO * lr_nl
        self.gamma_cs = gamma_cs
        self.l2_cs = 1.0 - p15.NEWTON_L2_RATE * (1.0 - gamma_cs)
        self.lr_ent = p15.MB_LR_ENT
        self.gamma_ent = p15.MB_GAMMA_ENT
        self.l2_ent = 1.0 - p15.NEWTON_L2_RATE * (1.0 - p15.MB_GAMMA_ENT)

        self.dim_l = 1 + d_raw
        self.dim_c = 1 + 2 * d_raw + 2 * n_rff_pairs
        self.dim_e = self.dim_l + 1

        self.lam_lf = p15.MB_LAM0_LIN_FAST * math.sqrt(self.dim_l / p15.DIM_REF)
        self.lam_ls = p15.MB_LAM0_LIN_SLOW * (self.dim_l / p15.DIM_REF)
        self.lam_cf = lam0_nl * math.sqrt(self.dim_c / p15.DIM_REF)
        self.lam_cs = lam0_nl * (self.dim_c / p15.DIM_REF)
        self.lam_ent = p15.MB_LAM0_ENT * math.sqrt(self.dim_e / p15.DIM_REF)

        self.norm = CausalNormalizer(d_raw)
        self.rff_mat = make_rff_matrix(d_raw, n_rff_pairs, rff_scale) if self.use_cont else ()
        self.sketch = BanditEntitySketchPosOnly(n_classes, d_raw, ent_buckets) if self.use_ent else None
        self.cal = OnlinePlattCalibrator(gamma=cal_gamma, use_epi_js=False) if self.use_cal else None

        self.n_exp = 1 if not gate_enabled else (2 + (2 if self.use_cont else 0) + (1 if self.use_ent else 0))

        # Build exact compact binary packer (`b"GF"` v1)
        n_cal = 4 if self.use_cal else 0
        if not gate_enabled:
            n_w = n_classes * self.dim_l
            n_f = 1 + _PENDING_SLOTS + 2 * d_raw + n_cal
            self._packer = struct.Struct(f"<2sBBBBBBII{n_f}f{n_w}h{n_w + 2 * _PENDING_SLOTS}B")
        else:
            n_wl = n_classes * self.dim_l
            n_wc = n_classes * self.dim_c
            n_we = n_classes * self.dim_e
            n_f = (
                1 + _PENDING_SLOTS + 2 * d_raw + self.n_exp + n_cal
                + ((1 + n_classes) if self.use_ent else 0)
            )
            n_h_i16 = 2 * n_wl + (2 * n_wc if self.use_cont else 0) + (n_we if self.use_ent else 0)
            n_b_u8 = (
                2 * n_wl
                + (2 * n_wc if self.use_cont else 0)
                + (n_we if self.use_ent else 0)
                + 2 * _PENDING_SLOTS
                + (ent_buckets * (n_classes + 1) if self.use_ent else 0)
            )
            self._packer = struct.Struct(f"<2sBBBBBBII{n_f}f{n_h_i16}h{n_b_u8}B")

        if self._packer.size > p15.STATE_CAP_BYTES:
            raise ValueError(f"GatedDualAbstain state {self._packer.size}B > {p15.STATE_CAP_BYTES}B")
        self.reset()

    def _flags_byte(self) -> int:
        if not self.gate_enabled:
            return 1 | (2 if self.use_cal else 0) | (4 if self.use_dual else 0)
        return (
            1
            | (2 if self.use_cont else 0)
            | (4 if self.use_ent else 0)
            | (8 if self.use_cal else 0)
            | (16 if self.use_dual else 0)
            | (32 if self.never_abstain else 0)
            | (64 if self.periodic_only else 0)
        )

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
        self.lam_dual = 0.0
        self.pending_cal: deque[tuple[int, int, float]] = deque()
        self.step_count = 0
        self.last_w_lin = 1.0
        self.last_w_cont = 0.0
        self.last_w_ent = 0.0

    def _eval_all(self, x: tuple[float, ...], can_abstain: bool = True):
        phi_l = self.norm.features(x)
        phi_lsq = [v * v for v in phi_l]
        _, q_lf, _ = _bsm_eval(self.W_lf, self.H_lf, phi_l, phi_lsq, self.lam_lf)
        if not self.gate_enabled:
            a_star = max(range(self.c), key=lambda k: q_lf[k])
            q_max = max(p15.PROB_EPS, min(1.0 - p15.PROB_EPS, q_lf[a_star]))
            p_cal = self.cal.predict(q_max) if self.cal is not None else q_max
            if self.never_abstain:
                wants = False
            elif self.periodic_only:
                wants = (self.step_count % p15.PERIODIC_STEP == 0)
            else:
                tau = max(0.0, p15.TAU_BAYES - (self.lam_dual if self.use_dual else 0.0))
                wants = p_cal < tau
            decision = ABSTAIN if (wants and can_abstain) else a_star
            return decision, a_star, q_max, p_cal, wants, [q_lf], [1.0], [True], phi_l, phi_lsq, None, None, None, None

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

        # Effective weights renormalized strictly over active experts (zero dilution from masked EntitySketch!)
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
        a_star = max(range(self.c), key=lambda k: qmix[k])
        q_max = max(p15.PROB_EPS, min(1.0 - p15.PROB_EPS, qmix[a_star]))

        if self.never_abstain:
            p_cal = q_max
            wants = False
        elif self.periodic_only:
            p_cal = q_max
            wants = (self.step_count % p15.PERIODIC_STEP == 0)
        else:
            p_cal = self.cal.predict(q_max) if self.cal is not None else q_max
            tau = max(0.0, p15.TAU_BAYES - (self.lam_dual if self.use_dual else 0.0))
            wants = p_cal < tau
        decision = ABSTAIN if (wants and can_abstain) else a_star
        return decision, a_star, q_max, p_cal, wants, qlist, eff_w, active_mask, phi_l, phi_lsq, phi_c, phi_csq, escores, keys

    def decide(self, x: tuple[float, ...], can_abstain: bool = True) -> tuple[int, int, float, bool]:
        """Strictly read-only causal decision given x_t and token availability."""
        decision, a_star, _, p_cal, wants, _, _, _, _, _, _, _, _, _ = self._eval_all(x, can_abstain=can_abstain)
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

        # Masked Fixed-Share Bayesian gate update (leaves inactive expert's mass untouched)
        active_idxs = [i for i, a in enumerate(active_mask) if a]
        inact_mass = sum(self.weights[i] for i in range(self.n_exp) if not active_mask[i])
        act_mass = max(1e-12, 1.0 - inact_mass)
        inv_act = 1.0 / act_mass
        log_posts: list[tuple[int, float]] = []
        max_lp = -1e18
        eps = p15.PROB_EPS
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
        z = sum(v for _, v in exps)
        inv_z = 1.0 / z
        n_a = len(active_idxs)
        alpha = self.alpha_share
        one_ma = 1.0 - alpha
        share = alpha / n_a
        for i, ev in exps:
            self.weights[i] = act_mass * (one_ma * (ev * inv_z) + share)
        wtot = sum(self.weights)
        if wtot > 0.0:
            inv_wt = 1.0 / wtot
            self.weights = [w * inv_wt for w in self.weights]

        # Expert parameter updates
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
        """Process a matured human-review ticket (x_{t-D}, y_{t-D}) strictly at step t >= t_due."""
        if not (0 <= y_old < self.c):
            raise ValueError(f"invalid delayed class {y_old}")
        if not self.pending_cal:
            raise ValueError("delayed label arrived with empty pending_cal queue")
        t_due, a_old, q_old = self.pending_cal.popleft()
        if t_due > self.step_count:
            raise ValueError(f"delayed label matured early: due {t_due} > step {self.step_count}")
        if self.cal is not None:
            self.cal.update(q_old, 1 if a_old == y_old else 0)
        _, _, _, _, _, qlist, _, active_mask, phi_l, phi_lsq, phi_c, phi_csq, escores, keys = self._eval_all(
            x_old, can_abstain=False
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
        q_max: float,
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
            self.pending_cal.append((self.step_count + self.human_delay, a_star, q_max))
        else:
            if self.full_oracle:
                if feedback is None or not (0 <= feedback < self.c):
                    raise ValueError(f"invalid full_oracle class {feedback}")
                rew = 1 if a_star == feedback else 0
                if self.cal is not None:
                    self.cal.update(q_max, rew)
                self._update_experts_and_gate(
                    "full", feedback, decision, qlist, active_mask, phi_l, phi_lsq, phi_c, phi_csq, escores, keys
                )
            else:
                if feedback not in (0, 1):
                    raise ValueError(f"invalid binary reward {feedback}")
                if self.cal is not None:
                    self.cal.update(q_max, feedback)
                self._update_experts_and_gate(
                    "bandit", feedback, decision, qlist, active_mask, phi_l, phi_lsq, phi_c, phi_csq, escores, keys
                )

        self.norm.update(x)
        if self.use_dual:
            grad = (1.0 if wants else 0.0) - self.budget_rate
            nl = self.lam_dual + self.eta_lam * grad
            self.lam_dual = p15.DUAL_MIN if nl < p15.DUAL_MIN else (p15.DUAL_MAX if nl > p15.DUAL_MAX else nl)
        self.step_count += 1

    def observe_step(
        self,
        x: tuple[float, ...],
        decision: int,
        a_star: int,
        feedback: int | None,
        wants: bool,
    ) -> None:
        if decision != ABSTAIN and not (0 <= decision < self.c):
            raise ValueError(f"invalid action {decision}")
        _, _, q_max, _, _, qlist, eff_w, active_mask, phi_l, phi_lsq, phi_c, phi_csq, escores, keys = self._eval_all(
            x, can_abstain=(decision == ABSTAIN)
        )
        self._apply_step(
            x, decision, a_star, feedback, wants, q_max,
            qlist, eff_w, active_mask, phi_l, phi_lsq, phi_c, phi_csq, escores, keys,
        )

    def step_fused(
        self,
        x: tuple[float, ...],
        y_true: int,
        can_abstain: bool,
    ) -> tuple[int, int, float, bool, float, int]:
        """Fused decision + immediate step update (bit-exact with decide + observe_step).
        Never passes y_true into ABSTAIN branch (strict delayed causality).
        """
        if not (0 <= y_true < self.c):
            raise ValueError(f"invalid class {y_true}")
        decision, a_star, q_max, p_cal, wants, qlist, eff_w, active_mask, phi_l, phi_lsq, phi_c, phi_csq, escores, keys = self._eval_all(
            x, can_abstain=can_abstain
        )
        correct = 1 if a_star == y_true else 0
        if decision == ABSTAIN:
            cost = p15.COST_ABSTAIN
            fb: int | None = None
        else:
            cost = 0.0 if correct == 1 else p15.COST_ERROR
            fb = y_true if self.full_oracle else correct
        self._apply_step(
            x, decision, a_star, fb, wants, q_max,
            qlist, eff_w, active_mask, phi_l, phi_lsq, phi_c, phi_csq, escores, keys,
        )
        return decision, a_star, p_cal, wants, cost, correct

    def state_size_bytes(self) -> int:
        return self._packer.size

    def dump_state(self) -> bytes:
        n_p, p_u8, p_f32 = _pack_pending_cal(self.pending_cal, self.step_count)
        cal_f = self.cal.pack_floats() if self.cal is not None else []
        if not self.gate_enabled:
            wq = [_q_i16_w(v) for row in self.W_lf for v in row]
            hq = [_q_log2_u8(v) for row in self.H_lf for v in row]
            return self._packer.pack(
                p15.STATE_MAGIC,
                p15.STATE_VERSION,
                TYPE_GATED_MODREP_DUAL,
                self._flags_byte(),
                self.c,
                self.d_raw,
                n_p,
                self.norm.n_seen,
                self.step_count,
                self.lam_dual,
                *p_f32,
                *self.norm.mu,
                *self.norm.var,
                *cal_f,
                *wq,
                *hq,
                *p_u8,
            )

        floats: list[float] = [self.lam_dual] + p_f32 + list(self.norm.mu) + list(self.norm.var) + list(self.weights) + cal_f
        if self.use_ent:
            floats.append(self.sketch.base_n)
            floats.extend(self.sketch.base)

        i16s: list[int] = []
        u8s: list[int] = []
        for W, H in ((self.W_lf, self.H_lf), (self.W_ls, self.H_ls)):
            i16s.extend(_q_i16_w(v) for row in W for v in row)
            u8s.extend(_q_log2_u8(v) for row in H for v in row)
        if self.use_cont:
            for W, H in ((self.W_cf, self.H_cf), (self.W_cs, self.H_cs)):
                i16s.extend(_q_i16_w(v) for row in W for v in row)
                u8s.extend(_q_log2_u8(v) for row in H for v in row)
        if self.use_ent:
            i16s.extend(_q_i16_w(v) for row in self.W_es for v in row)
            u8s.extend(_q_log2_u8(v) for row in self.H_es for v in row)
        u8s.extend(p_u8)
        if self.use_ent:
            u8s.extend(self.sketch.pack_u8())

        return self._packer.pack(
            p15.STATE_MAGIC,
            p15.STATE_VERSION,
            TYPE_GATED_MODREP_DUAL,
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
        _validate_gf_header(blob, TYPE_GATED_MODREP_DUAL)
        if len(blob) != self._packer.size:
            raise ValueError(f"expected {self._packer.size}B, got {len(blob)}B")
        vals = self._packer.unpack(blob)
        flags, c, d_raw, n_p, n_seen, step_count = vals[3], vals[4], vals[5], vals[6], vals[7], vals[8]
        if flags != self._flags_byte() or c != self.c or d_raw != self.d_raw:
            raise ValueError("GatedDualAbstain header mismatch")

        pos = 9
        lam_dual = float(vals[pos])
        pos += 1
        if (not math.isfinite(lam_dual)) or not (p15.DUAL_MIN - 1e-6 <= lam_dual <= p15.DUAL_MAX + 1e-6):
            raise ValueError(f"invalid lam_dual {lam_dual}")
        p_f32 = vals[pos : pos + _PENDING_SLOTS]
        pos += _PENDING_SLOTS
        mu = list(vals[pos : pos + d_raw])
        pos += d_raw
        var = list(vals[pos : pos + d_raw])
        pos += d_raw
        if any((not math.isfinite(v)) for v in mu + var) or any(v < 0.0 for v in var):
            raise ValueError("invalid normalizer state")

        inv_w = 1.0 / p15.WEIGHT_QUANT_SCALE
        wc = p15.WEIGHT_CLIP + 1e-3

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

        if not self.gate_enabled:
            tmp_cal = None
            if self.use_cal:
                cal_f = vals[pos : pos + 4]
                pos += 4
                tmp_cal = OnlinePlattCalibrator(gamma=self.cal.gamma, use_epi_js=False)
                tmp_cal.restore_floats(cal_f)
            n_w = c * self.dim_l
            W_lf = _unq_w(vals[pos : pos + n_w], c, self.dim_l)
            pos += n_w
            H_lf = _unq_h(vals[pos : pos + n_w], c, self.dim_l)
            pos += n_w
            p_u8 = vals[pos : pos + 2 * _PENDING_SLOTS]
            tmp_pend = _restore_pending_cal(n_p, p_u8, p_f32, step_count, c)
            self.norm.n_seen = n_seen
            self.norm.mu = mu
            self.norm.var = var
            self.W_lf = W_lf
            self.H_lf = H_lf
            if self.use_cal:
                self.cal = tmp_cal
            self.lam_dual = max(p15.DUAL_MIN, min(p15.DUAL_MAX, lam_dual))
            self.pending_cal = tmp_pend
            self.step_count = step_count
            return

        ws = list(vals[pos : pos + self.n_exp])
        pos += self.n_exp
        if any((not math.isfinite(w)) or w < 0.0 for w in ws) or abs(sum(ws) - 1.0) > 1e-3:
            raise ValueError(f"invalid gate weights: {ws}")
        ws_sum = sum(ws)
        ws = [w / ws_sum for w in ws]

        tmp_cal = None
        if self.use_cal:
            cal_f = vals[pos : pos + 4]
            pos += 4
            tmp_cal = OnlinePlattCalibrator(gamma=self.cal.gamma, use_epi_js=False)
            tmp_cal.restore_floats(cal_f)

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

        p_u8 = vals[pos : pos + 2 * _PENDING_SLOTS]
        pos += 2 * _PENDING_SLOTS
        tmp_pend = _restore_pending_cal(n_p, p_u8, p_f32, step_count, c)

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
        if self.use_cal:
            self.cal = tmp_cal
        self.lam_dual = max(p15.DUAL_MIN, min(p15.DUAL_MAX, lam_dual))
        self.pending_cal = tmp_pend
        self.step_count = step_count


def approx_ops_per_step(model_name: str, c: int, d_raw: int) -> int:
    """Analytical per-step arithmetic operation count for E015 models."""
    dim_l = 1 + d_raw
    dim_c = 1 + 2 * d_raw + 2 * p15.RFF_NUM_PAIRS
    dim_e = dim_l + 1
    if model_name in ("lin_dual_shared", "gated_off"):
        return 14 * c * dim_l + 40
    if model_name == "gated_lin_dual":
        return 28 * c * dim_l + 80
    if model_name in ("nl_dual_shared", "nl_dual_per_stream"):
        return 14 * c * (dim_c + 1) + 24 * d_raw + 90
    if model_name == "gated_nocont":
        return 28 * c * dim_l + 14 * c * dim_e + 120
    if model_name == "gated_noent":
        return 28 * c * dim_l + 28 * c * dim_c + 24 * d_raw + 120
    return 28 * c * dim_l + 28 * c * dim_c + 14 * c * dim_e + 24 * d_raw + 160


def run_e015_stream_cost(
    model: SingleDualAbstain | GatedDualAbstain,
    rows: tuple[tuple[tuple[float, ...], int], ...],
    budget_rate: float = p15.BUDGET_RATE,
    token_init: float = p15.TOKEN_INIT,
    token_cap: float = p15.TOKEN_CAP,
    human_delay: int = p15.HUMAN_DELAY,
) -> float:
    """Fast exact DEV evaluation returning mean per-step cost under hard token bucket + human delay."""
    tokens = token_init
    env_queue: deque[tuple[int, tuple[float, ...], int]] = deque()
    tot_cost = 0.0
    for t, (x, y) in enumerate(rows):
        while env_queue and env_queue[0][0] <= t:
            _, x_old, y_old = env_queue.popleft()
            model.observe_delayed_label(x_old, y_old)
        tokens = min(token_cap, tokens + budget_rate)
        decision, _a_star, _p_cal, _wants, cost, _ok = model.step_fused(x, y, can_abstain=(tokens >= 1.0))
        if decision == ABSTAIN:
            tokens -= 1.0
            env_queue.append((t + human_delay, x, y))
        tot_cost += cost
    return tot_cost / len(rows)


def run_e015_blocks(
    model: SingleDualAbstain | GatedDualAbstain,
    model_name: str,
    dataset_name: str,
    rows: tuple[tuple[tuple[float, ...], int], ...],
    start_row_offset: int,
    block_size: int = 400,
    check_state_every_step: bool = True,
    budget_rate: float = p15.BUDGET_RATE,
    token_init: float = p15.TOKEN_INIT,
    token_cap: float = p15.TOKEN_CAP,
    human_delay: int = p15.HUMAN_DELAY,
) -> list[dict[str, Any]]:
    """Run one model sequentially across a dataset under hard 25% token bucket & 10-step human delay."""
    n = len(rows)
    if n % block_size != 0:
        raise ValueError(f"rows {n} not divisible by block_size {block_size}")
    n_blocks = n // block_size
    spec = p15.DATASET_MAP[dataset_name]
    ops_per_step = approx_ops_per_step(model_name, spec.n_classes, spec.d_raw)

    tokens = token_init
    env_queue: deque[tuple[int, tuple[float, ...], int]] = deque()
    out: list[dict[str, Any]] = []
    t_global = 0

    for b in range(n_blocks):
        i0 = b * block_size
        i1 = i0 + block_size
        cost_sum = 0.0
        n_abst = 0
        n_act = 0
        n_act_ok = 0
        n_starved = 0
        raw_ok = 0
        brier_sum = 0.0
        lam_sum = 0.0
        w_lin_sum = 0.0
        w_cont_sum = 0.0
        w_ent_sum = 0.0
        peak_b = 0

        for x, y in rows[i0:i1]:
            while env_queue and env_queue[0][0] <= t_global:
                _, x_old, y_old = env_queue.popleft()
                model.observe_delayed_label(x_old, y_old)

            tokens = min(token_cap, tokens + budget_rate)
            can_abst = tokens >= 1.0
            decision, _a_star, p_cal, wants, cost, correct = model.step_fused(x, y, can_abstain=can_abst)
            if decision == ABSTAIN:
                tokens -= 1.0
                n_abst += 1
                env_queue.append((t_global + human_delay, x, y))
            else:
                if wants and not can_abst:
                    n_starved += 1
                n_act += 1
                n_act_ok += correct
            cost_sum += cost
            raw_ok += correct
            diff = p_cal - float(correct)
            brier_sum += diff * diff
            lam_sum += model.lam_dual
            if isinstance(model, GatedDualAbstain):
                w_lin_sum += model.last_w_lin
                w_cont_sum += model.last_w_cont
                w_ent_sum += model.last_w_ent
            else:
                w_lin_sum += 1.0

            if check_state_every_step:
                sb = model.state_size_bytes()
                if sb > p15.STATE_CAP_BYTES:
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
                "model": model_name,
                "cost": cost_sum / block_size,
                "coverage": n_act / block_size,
                "abstain_rate": n_abst / block_size,
                "starved_rate": n_starved / block_size,
                "sel_acc": sel_acc,
                "raw_acc": raw_ok / block_size,
                "brier": brier_sum / block_size,
                "mean_lam": lam_sum / block_size,
                "peak_B": peak_b,
                "w_lin": w_lin_sum / block_size,
                "w_cont": w_cont_sum / block_size,
                "w_ent": w_ent_sum / block_size,
                "ops_total": ops_per_step * block_size,
            }
        )
    return out
