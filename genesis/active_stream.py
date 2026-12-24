"""E007 delayed partial-feedback & budgeted active querying models, harness, and 512B binary codec.

Strictly Python 3.12 standard library only.
"""

from __future__ import annotations

import math
import struct
from collections import deque

from genesis import protocol6 as p6
from genesis import protocol7 as p7
from genesis.realstream import (
    CausalNormalizer,
    binary_entropy_and_var,
    clip_prob,
    logloss,
    sigmoid,
)

LN2 = math.log(2.0)

# Model type tags in E007 binary state header (magic b"G7", version 1)
TYPE_MAJ = 1
TYPE_PER = 2
TYPE_ACT_NEWTON = 3
TYPE_ACT_GATED = 4

_HDR_SIMPLE = struct.Struct("<2sBB")
_HDR_ACT_GATED = struct.Struct("<2sBBBBBIIIHHf")


def _validate_header(blob: bytes, expected_type: int) -> None:
    if not isinstance(blob, (bytes, bytearray)):
        raise ValueError("state blob must be bytes")
    if len(blob) > p7.STATE_CAP_BYTES:
        raise ValueError(f"state blob {len(blob)}B exceeds {p7.STATE_CAP_BYTES}B cap")
    if len(blob) < _HDR_SIMPLE.size:
        raise ValueError("state blob truncated before header")
    magic, ver, mtype = _HDR_SIMPLE.unpack_from(blob, 0)
    if magic != p7.STATE_MAGIC:
        raise ValueError(f"invalid E007 state magic: {magic!r}")
    if ver != p7.STATE_VERSION:
        raise ValueError(f"unsupported E007 state version: {ver}")
    if mtype != expected_type:
        raise ValueError(f"E007 model type mismatch: got {mtype}, expected {expected_type}")


class TokenAwareThreshold:
    """Deterministic adaptive threshold + deterministic periodic anti-blindness probe."""

    __slots__ = ("budget", "probe_period", "target_active", "step_tau", "tau")

    def __init__(
        self,
        budget: float = p7.LABEL_BUDGET,
        probe_period: int = p7.PROBE_PERIOD,
        step_tau: float = p7.TAU_STEP,
        init_tau: float = p7.TAU_INIT,
    ) -> None:
        self.budget = budget
        self.probe_period = probe_period
        probe_rate = 1.0 / probe_period
        self.target_active = max(0.0, (budget - probe_rate) / max(1e-6, 1.0 - probe_rate))
        self.step_tau = step_tau
        self.tau = init_tau

    def reset(self) -> None:
        self.tau = p7.TAU_INIT

    def want(self, t: int, score: float, tokens: float, boost: bool = False) -> tuple[bool, bool]:
        """Read-only query decision returning (want_query, is_probe)."""
        if (t % self.probe_period) == 0:
            return True, True
        if boost and tokens >= p7.SHADOW_BURST_MIN_TOKENS:
            return True, False
        excess_tok = tokens - p7.TAU_TOKEN_TARGET
        adj_tau = self.tau - (p7.TAU_TOKEN_PRESSURE * excess_tok if excess_tok > 0.0 else 0.0)
        return score >= adj_tau, False

    def update(self, is_probe: bool, granted: bool) -> None:
        if not is_probe:
            tau = self.tau + self.step_tau * ((1.0 if granted else 0.0) - self.target_active)
            if tau < p7.TAU_MIN:
                tau = p7.TAU_MIN
            elif tau > p7.TAU_MAX:
                tau = p7.TAU_MAX
            self.tau = tau


class DelayedMajorityModel:
    """Cumulative Laplace majority baseline updated only on 20% periodic delayed labels."""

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
        return (t % p7.PERIODIC_STEP) == 0, True, 0.0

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
        return self._STRUCT.pack(p7.STATE_MAGIC, p7.STATE_VERSION, TYPE_MAJ, self.n, self.ones)

    def restore_state(self, blob: bytes) -> None:
        _validate_header(blob, TYPE_MAJ)
        if len(blob) != self._STRUCT.size:
            raise ValueError(f"expected {self._STRUCT.size}B for DelayedMajorityModel, got {len(blob)}B")
        _, _, _, n, ones = self._STRUCT.unpack(blob)
        if ones > n:
            raise ValueError(f"invalid DelayedMajorityModel counts: {ones} > {n}")
        self.n = n
        self.ones = ones


class DelayedPersistenceModel:
    """Markov-1 persistence updated only on matured 20% periodic delayed labels."""

    _STRUCT = struct.Struct("<2sBBbIIII")

    def __init__(self, d_raw: int = 1) -> None:
        self.d_raw = d_raw
        self.last_y = -1
        self.c0_n = 0
        self.c0_1 = 0
        self.c1_n = 0
        self.c1_1 = 0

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
        return (t % p7.PERIODIC_STEP) == 0, True, 0.0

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
            p7.STATE_MAGIC,
            p7.STATE_VERSION,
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
            raise ValueError(f"expected {self._STRUCT.size}B for DelayedPersistenceModel, got {len(blob)}B")
        _, _, _, last_y, c0_n, c0_1, c1_n, c1_1 = self._STRUCT.unpack(blob)
        if last_y not in (-1, 0, 1):
            raise ValueError(f"invalid last_y: {last_y}")
        if c0_1 > c0_n or c1_1 > c1_n:
            raise ValueError(f"invalid counts: c0={c0_1}/{c0_n}, c1={c1_1}/{c1_n}")
        if last_y == -1 and (c0_n != 0 or c1_n != 0):
            raise ValueError("inconsistent state: last_y=-1 with non-zero counts")
        self.last_y = last_y
        self.c0_n = c0_n
        self.c0_1 = c0_1
        self.c1_n = c1_n
        self.c1_1 = c1_1


class DetActiveDiagNewton:
    """Discounted-curvature diagonal Online Newton with passive periodic or active uncertainty querying."""

    def __init__(
        self,
        d_raw: int,
        lr: float = 1.0,
        gamma: float = 0.96,
        policy: str = "uncert",  # "periodic" or "uncert"
        budget: float = p7.LABEL_BUDGET,
        probe_period: int = p7.PROBE_PERIOD,
    ) -> None:
        if policy not in ("periodic", "uncert"):
            raise ValueError(f"unknown policy: {policy!r}")
        self.norm = CausalNormalizer(d_raw)
        self.d_raw = d_raw
        self.dim = self.norm.dim
        self.lr = lr
        self.gamma = gamma
        self.policy = policy
        self.lam = p6.NEWTON_LAM
        self.w_clip = p6.NEWTON_W_CLIP
        self.l2_pull = 1.0 - p6.NEWTON_L2_RATE * (1.0 - gamma)
        self.ctrl = TokenAwareThreshold(budget=budget, probe_period=probe_period)
        self._pack_struct = struct.Struct(f"<2sBBBIIf{2 * d_raw + 2 * self.dim}f")
        self.reset()

    def reset(self) -> None:
        self.norm.reset()
        self.w = [0.0] * self.dim
        self.h = [0.0] * self.dim
        self.total_steps = 0
        self.ctrl.reset()

    def predict_proba(self, x: tuple[float, ...]) -> float:
        phi = self.norm.features(x)
        w = self.w
        dot = 0.0
        for i in range(self.dim):
            dot += w[i] * phi[i]
        return clip_prob(sigmoid(dot))

    def predict(self, x: tuple[float, ...]) -> int:
        return 1 if self.predict_proba(x) >= 0.5 else 0

    def propose_query(self, t: int, x: tuple[float, ...], tokens: float) -> tuple[bool, bool, float]:
        """Read-only query decision returning (want, is_probe, bald_score)."""
        if self.policy == "periodic":
            return (t % p7.PERIODIC_STEP) == 0, True, 0.0
        p = self.predict_proba(x)
        ent, _ = binary_entropy_and_var(p)
        score = ent / LN2
        want, is_probe = self.ctrl.want(t, score, tokens, False)
        return want, is_probe, 0.0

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
        return self._pack_struct.pack(
            p7.STATE_MAGIC,
            p7.STATE_VERSION,
            TYPE_ACT_NEWTON,
            self.d_raw,
            self.norm.n_seen,
            self.total_steps,
            self.ctrl.tau,
            *self.norm.mu,
            *self.norm.var,
            *self.w,
            *self.h,
        )

    def restore_state(self, blob: bytes) -> None:
        _validate_header(blob, TYPE_ACT_NEWTON)
        if len(blob) != self._pack_struct.size:
            raise ValueError(
                f"expected {self._pack_struct.size}B for DetActiveDiagNewton(d={self.d_raw}), got {len(blob)}B"
            )
        vals = self._pack_struct.unpack(blob)
        d_raw = vals[3]
        if d_raw != self.d_raw:
            raise ValueError(f"d_raw mismatch: got {d_raw}, expected {self.d_raw}")
        n_seen = vals[4]
        total_steps = vals[5]
        tau = vals[6]
        if not math.isfinite(tau) or not (p7.TAU_MIN <= tau <= p7.TAU_MAX + 1e-4):
            raise ValueError(f"invalid tau in state: {tau}")
        floats = vals[7:]
        for v in floats:
            if not math.isfinite(v):
                raise ValueError("non-finite float in DetActiveDiagNewton state")
        dim = self.dim
        mu = list(floats[0:d_raw])
        var = list(floats[d_raw : 2 * d_raw])
        w = list(floats[2 * d_raw : 2 * d_raw + dim])
        h = list(floats[2 * d_raw + dim : 2 * d_raw + 2 * dim])
        if any(v < 0.0 for v in var) or any(v < 0.0 for v in h):
            raise ValueError("negative variance or curvature in DetActiveDiagNewton state")
        wc = self.w_clip + 1e-4
        if any(abs(v) > wc for v in w):
            raise ValueError("weight out of bounds in DetActiveDiagNewton state")
        self.norm.n_seen = n_seen
        self.norm.mu = mu
        self.norm.var = var
        self.total_steps = total_steps
        self.ctrl.tau = min(p7.TAU_MAX, max(p7.TAU_MIN, tau))
        self.w = w
        self.h = h


class DetActiveGatedStream:
    """Slow/Fast + K=4 Episodic Skills + CUSUM Shadow + Closed-Form BALD Active Querying.

    When `gate_enabled=False`, skips slow/skill/shadow/BALD logic completely and reduces
    BIT-FOR-BIT identically to `DetActiveDiagNewton(lr_fast, gamma_fast, policy="uncert")`.
    """

    def __init__(
        self,
        d_raw: int,
        lr_fast: float = 1.0,
        gamma_fast: float = 0.76,
        gamma_slow: float = 0.990,
        w_bald: float = 3.0,
        policy: str = "bald",  # "periodic", "uncert", "bald"
        gate_enabled: bool = True,
        max_skills: int = p7.GATED_MAX_SKILLS,
        lr_slow: float = p7.GATED_LR_SLOW,
        alpha_share: float = p7.GATED_ALPHA_SHARE,
        budget: float = p7.LABEL_BUDGET,
        probe_period: int = p7.PROBE_PERIOD,
        archive_period: int = p7.GATED_ARCHIVE_PERIOD,
    ) -> None:
        if policy not in ("periodic", "uncert", "bald"):
            raise ValueError(f"unknown policy: {policy!r}")
        self.norm = CausalNormalizer(d_raw)
        self.d_raw = d_raw
        self.dim = self.norm.dim
        self.lr_fast = lr_fast
        self.gamma_fast = gamma_fast
        self.gamma_slow = gamma_slow
        self.w_bald = w_bald
        self.policy = policy
        self.gate_enabled = gate_enabled
        self.max_skills = max_skills
        self.lr_slow = lr_slow
        self.alpha_share = alpha_share
        self.archive_period = archive_period

        self.lam = p6.NEWTON_LAM
        self.w_clip = p6.NEWTON_W_CLIP
        self._l2_fast = 1.0 - p6.NEWTON_L2_RATE * (1.0 - gamma_fast)
        self._l2_slow = 1.0 - p6.NEWTON_L2_RATE * (1.0 - gamma_slow)
        self._shadow_gamma = p7.GATED_SHADOW_GAMMA
        self._l2_shadow = 1.0 - p6.NEWTON_L2_RATE * (1.0 - self._shadow_gamma)
        self.ctrl = TokenAwareThreshold(budget=budget, probe_period=probe_period)

        # Precompiled struct packers for fast per-step 512B verification
        self._pack_off = struct.Struct(f"<2sBBBBBIIIHHf{2 * d_raw + 2 * self.dim}f")
        self._pack_on: dict[int, struct.Struct] = {}
        for n_sk in range(max_skills + 1):
            n_floats_pre = 2 * d_raw + (6 + n_sk) * self.dim
            n_floats_post = (2 + n_sk) + 2
            fmt = (
                f"<2sBBBBBIIIHHf{n_floats_pre}f"
                + (f"{n_sk}I" if n_sk > 0 else "")
                + f"{n_floats_post}f"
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
        self.ctrl.reset()

        # Telemetry
        self.n_shadow_promos = 0
        self.n_archives = 0
        self.last_w_fast = 1.0 if not self.gate_enabled else 0.5
        self.last_w_slow = 0.0 if not self.gate_enabled else 0.5
        self.last_w_skills = 0.0

    def _pred_w(self, w: list[float], phi: list[float]) -> float:
        dot = 0.0
        for i in range(self.dim):
            dot += w[i] * phi[i]
        return clip_prob(sigmoid(dot))

    def predict_proba(self, x: tuple[float, ...]) -> float:
        phi = self.norm.features(x)
        pf = self._pred_w(self.w_fast, phi)
        if not self.gate_enabled:
            return pf
        weights = self.weights
        p_mix = weights[0] * pf + weights[1] * self._pred_w(self.w_slow, phi)
        skills = self.skills
        for k in range(len(skills)):
            p_mix += weights[2 + k] * self._pred_w(skills[k], phi)
        return clip_prob(p_mix)

    def predict(self, x: tuple[float, ...]) -> int:
        return 1 if self.predict_proba(x) >= 0.5 else 0

    def compute_uncertainty_and_bald(self, x: tuple[float, ...]) -> tuple[float, float]:
        """Read-only exact normalized predictive entropy U(x) and BALD mutual info I_BALD(x) in [0, 1]."""
        phi = self.norm.features(x)
        pf = self._pred_w(self.w_fast, phi)
        if not self.gate_enabled:
            ent, _ = binary_entropy_and_var(pf)
            return ent / LN2, 0.0
        ps = self._pred_w(self.w_slow, phi)
        probs = [pf, ps]
        for sk in self.skills:
            probs.append(self._pred_w(sk, phi))
        weights = self.weights
        p_mix_raw = 0.0
        exp_h = 0.0
        for wt, p in zip(weights, probs):
            p_mix_raw += wt * p
            h_p, _ = binary_entropy_and_var(p)
            exp_h += wt * h_p
        p_mix = clip_prob(p_mix_raw)
        h_mix, _ = binary_entropy_and_var(p_mix)
        unc = h_mix / LN2
        bald = (h_mix - exp_h) / LN2
        if bald < 0.0:
            bald = 0.0
        return unc, bald

    def propose_query(self, t: int, x: tuple[float, ...], tokens: float) -> tuple[bool, bool, float]:
        """Read-only query decision returning (want, is_probe, bald_score)."""
        if self.policy == "periodic":
            if self.gate_enabled:
                _, bald = self.compute_uncertainty_and_bald(x)
            else:
                bald = 0.0
            return (t % p7.PERIODIC_STEP) == 0, True, bald

        if not self.gate_enabled:
            p = self.predict_proba(x)
            ent, _ = binary_entropy_and_var(p)
            want, is_probe = self.ctrl.want(t, ent / LN2, tokens, False)
            return want, is_probe, 0.0

        unc, bald = self.compute_uncertainty_and_bald(x)
        if self.policy == "uncert":
            want, is_probe = self.ctrl.want(t, unc, tokens, False)
            return want, is_probe, bald
        score = unc + self.w_bald * bald
        want, is_probe = self.ctrl.want(t, score, tokens, self.shadow_active)
        return want, is_probe, bald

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
        sep_sq = p7.GATED_SKILL_SEP * p7.GATED_SKILL_SEP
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
                self.w_fast,
                self.h_fast,
                phi,
                y_old,
                self.lr_fast,
                self.gamma_fast,
                self._l2_fast,
            )
            return

        # 1. Pre-update candidate probabilities & log-losses
        pf = self._pred_w(self.w_fast, phi)
        ps = self._pred_w(self.w_slow, phi)
        probs = [pf, ps]
        skills = self.skills
        for sk in skills:
            probs.append(self._pred_w(sk, phi))
        lls = [logloss(p, y_old) for p in probs]

        weights = self.weights
        p_mix_raw = 0.0
        for wc, pc in zip(weights, probs):
            p_mix_raw += wc * pc
        p_mix = clip_prob(p_mix_raw)
        ll_mix = logloss(p_mix, y_old)

        self.last_w_fast = weights[0]
        self.last_w_slow = weights[1]
        self.last_w_skills = sum(weights[2:])

        # 2. Exact Bayesian Fixed-Share weight update (eta_mix = 1.0)
        min_ll = min(lls)
        m = len(weights)
        unnorm = [weights[c] * math.exp(-p7.GATED_ETA_MIX * (lls[c] - min_ll)) for c in range(m)]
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

        rec_w = p7.GATED_SKILL_RECENCY_W
        for k in range(len(skills)):
            if new_weights[2 + k] > rec_w:
                self.skill_recency[k] = self.labeled_steps

        # 3. Calibrated-surprise CUSUM on ensemble prediction p_mix
        ent_m, var_m = binary_entropy_and_var(p_mix)
        z_surp = (ll_mix - ent_m) / math.sqrt(var_m + 0.25)
        c_new = self.cusum + z_surp - p7.GATED_CUSUM_DELTA
        self.cusum = c_new if c_new > 0.0 else 0.0

        if not self.shadow_active and self.cusum >= p7.GATED_CUSUM_THRESH:
            self.shadow_active = True
            self.w_shadow = self.w_slow[:]
            self.h_shadow = [0.0] * self.dim
            self.shadow_n = 0
            self.shadow_llr = 0.0

        if self.shadow_active:
            psh = self._pred_w(self.w_shadow, phi)
            ll_sh = logloss(psh, y_old)
            s_llr = self.shadow_llr + (lls[0] - ll_sh - p7.GATED_SHADOW_MARGIN)
            self.shadow_llr = s_llr if s_llr > 0.0 else 0.0
            self._update_newton(
                self.w_shadow,
                self.h_shadow,
                phi,
                y_old,
                self.lr_fast,
                self._shadow_gamma,
                self._l2_shadow,
            )
            self.shadow_n += 1
            if self.shadow_n >= p7.GATED_SHADOW_MIN_N and self.shadow_llr >= p7.GATED_SHADOW_THETA:
                if self.since_archive >= p7.GATED_MIN_DWELL and self.weights[0] >= 0.30:
                    self._archive_snapshot(self.w_fast)
                    self.since_archive = 0
                self.w_fast = self.w_shadow[:]
                self.h_fast = self.h_shadow[:]
                self.shadow_active = False
                self.cusum = 0.0
                self.shadow_n = 0
                self.shadow_llr = 0.0
                self.n_shadow_promos += 1
            elif self.shadow_n > p7.GATED_SHADOW_MAX_N:
                self.shadow_active = False
                self.cusum = 0.0
                self.shadow_n = 0
                self.shadow_llr = 0.0

        # 4. Update fast & slow online Newton experts
        self._update_newton(
            self.w_fast,
            self.h_fast,
            phi,
            y_old,
            self.lr_fast,
            self.gamma_fast,
            self._l2_fast,
        )
        self._update_newton(
            self.w_slow,
            self.h_slow,
            phi,
            y_old,
            self.lr_slow,
            self.gamma_slow,
            self._l2_slow,
        )

        self.labeled_steps += 1
        self.since_archive += 1

        # 5. Periodic consensus archiving into episodic skill bank
        if self.archive_period > 0 and self.since_archive >= self.archive_period:
            dim = self.dim
            w_bar = [0.0] * dim
            cur_w = self.weights
            all_vecs = [self.w_fast, self.w_slow] + self.skills
            for wt_c, vec in zip(cur_w, all_vecs):
                for i in range(dim):
                    w_bar[i] += wt_c * vec[i]
            self._archive_snapshot(w_bar)
            self.since_archive = 0

    def dump_state(self) -> bytes:
        flags = (1 if self.gate_enabled else 0) | (2 if self.shadow_active else 0)
        if not self.gate_enabled:
            return self._pack_off.pack(
                p7.STATE_MAGIC,
                p7.STATE_VERSION,
                TYPE_ACT_GATED,
                flags,
                self.d_raw,
                0,
                self.norm.n_seen,
                self.labeled_steps,
                self.total_steps,
                min(65535, self.since_archive),
                min(65535, self.shadow_n),
                self.ctrl.tau,
                *self.norm.mu,
                *self.norm.var,
                *self.w_fast,
                *self.h_fast,
            )
        n_sk = len(self.skills)
        args: list[object] = [
            p7.STATE_MAGIC,
            p7.STATE_VERSION,
            TYPE_ACT_GATED,
            flags,
            self.d_raw,
            n_sk,
            self.norm.n_seen,
            self.labeled_steps,
            self.total_steps,
            min(65535, self.since_archive),
            min(65535, self.shadow_n),
            self.ctrl.tau,
        ]
        args.extend(self.norm.mu)
        args.extend(self.norm.var)
        args.extend(self.w_fast)
        args.extend(self.h_fast)
        args.extend(self.w_slow)
        args.extend(self.h_slow)
        args.extend(self.w_shadow)
        args.extend(self.h_shadow)
        for sk in self.skills:
            args.extend(sk)
        if n_sk > 0:
            args.extend(self.skill_recency)
        args.extend(self.weights)
        args.append(self.cusum)
        args.append(self.shadow_llr)
        return self._pack_on[n_sk].pack(*args)

    def restore_state(self, blob: bytes) -> None:
        _validate_header(blob, TYPE_ACT_GATED)
        if len(blob) < _HDR_ACT_GATED.size:
            raise ValueError("DetActiveGatedStream state truncated before extended header")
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
        ) = _HDR_ACT_GATED.unpack_from(blob, 0)
        if flags & ~3:
            raise ValueError(f"unknown flags bits in DetActiveGatedStream state: {flags}")
        gate_on = bool(flags & 1)
        shadow_on = bool(flags & 2)
        if gate_on != self.gate_enabled:
            raise ValueError(f"gate_enabled mismatch: blob={gate_on}, model={self.gate_enabled}")
        if d_raw != self.d_raw:
            raise ValueError(f"d_raw mismatch: got {d_raw}, expected {self.d_raw}")
        if not math.isfinite(tau) or not (p7.TAU_MIN <= tau <= p7.TAU_MAX + 1e-4):
            raise ValueError(f"invalid tau in DetActiveGatedStream state: {tau}")

        if not gate_on:
            if n_sk != 0 or shadow_on:
                raise ValueError("invalid gate_off state with skills or active shadow")
            if len(blob) != self._pack_off.size:
                raise ValueError(
                    f"expected {self._pack_off.size}B for gate_off state, got {len(blob)}B"
                )
            vals = self._pack_off.unpack(blob)
            floats = vals[12:]
            for v in floats:
                if not math.isfinite(v):
                    raise ValueError("non-finite float in gate_off state")
            dim = self.dim
            mu = list(floats[0:d_raw])
            var = list(floats[d_raw : 2 * d_raw])
            wf = list(floats[2 * d_raw : 2 * d_raw + dim])
            hf = list(floats[2 * d_raw + dim : 2 * d_raw + 2 * dim])
            if any(v < 0.0 for v in var) or any(v < 0.0 for v in hf):
                raise ValueError("negative variance or curvature in gate_off state")
            wc = self.w_clip + 1e-4
            if any(abs(v) > wc for v in wf):
                raise ValueError("weight out of bounds in gate_off state")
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
            self.ctrl.tau = min(p7.TAU_MAX, max(p7.TAU_MIN, tau))
            return

        if n_sk > self.max_skills:
            raise ValueError(f"n_skills {n_sk} exceeds max_skills {self.max_skills}")
        packer = self._pack_on[n_sk]
        if len(blob) != packer.size:
            raise ValueError(
                f"expected {packer.size}B for DetActiveGatedStream(d={d_raw}, k={n_sk}), got {len(blob)}B"
            )
        vals = packer.unpack(blob)
        pos = 12
        dim = self.dim

        def take_floats(k: int) -> list[float]:
            nonlocal pos
            out = list(vals[pos : pos + k])
            pos += k
            for v in out:
                if not math.isfinite(v):
                    raise ValueError("non-finite float in DetActiveGatedStream state")
            return out

        mu = take_floats(d_raw)
        var = take_floats(d_raw)
        wf = take_floats(dim)
        hf = take_floats(dim)
        ws = take_floats(dim)
        hs = take_floats(dim)
        wsh = take_floats(dim)
        hsh = take_floats(dim)
        skills = [take_floats(dim) for _ in range(n_sk)]
        recency = list(vals[pos : pos + n_sk]) if n_sk > 0 else []
        pos += n_sk
        weights = take_floats(2 + n_sk)
        cusum, shadow_llr = take_floats(2)

        if any(v < 0.0 for v in var):
            raise ValueError("negative normalizer variance")
        if any(v < 0.0 for v in hf) or any(v < 0.0 for v in hs) or any(v < 0.0 for v in hsh):
            raise ValueError("negative curvature")
        wc = self.w_clip + 1e-4
        for vec in (wf, ws, wsh, *skills):
            if any(abs(v) > wc for v in vec):
                raise ValueError("weight out of bounds")
        if any(v < 0.0 for v in weights) or abs(sum(weights) - 1.0) > 1e-4:
            raise ValueError(f"invalid simplex weights: {weights}")
        if cusum < 0.0 or shadow_llr < 0.0:
            raise ValueError(f"negative CUSUM/shadow_llr: {cusum}, {shadow_llr}")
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
        self.ctrl.tau = min(p7.TAU_MAX, max(p7.TAU_MIN, tau))
        self.cusum = cusum
        self.shadow_llr = shadow_llr


def estimate_active_ops(
    model_name: str,
    d_raw: int,
    n_skills: int = 0,
    labeled_arrived: bool = False,
    shadow_active: bool = False,
) -> int:
    """Deterministic scalar op count for a single streaming step (prediction + query + optional delayed update)."""
    dim = d_raw + 1
    if model_name == "majority_20":
        return 4 + (2 if labeled_arrived else 0)
    if model_name == "persistence_20":
        return 5 + (4 if labeled_arrived else 0)
    norm_ops = 9 * d_raw
    newton_ops = 10 * dim + 6
    if model_name in ("online_periodic_shared", "online_uncert_shared", "online_uncert_per_stream", "gated_off"):
        q_ops = 2 if model_name == "online_periodic_shared" else 12
        return norm_ops + 2 * dim + q_ops + (newton_ops if labeled_arrived else 0)
    if model_name in ("gated_passive", "gated_uncert", "gated_nosk", "gated_active", "oracle_full_100"):
        m = 2 + n_skills
        pred_ops = m * (2 * dim + 3) + 2 * m
        q_ops = 2 if model_name in ("gated_passive", "oracle_full_100") else (8 * m + 10)
        if not labeled_arrived:
            return norm_ops + pred_ops + q_ops
        mix_ops = 6 * m + 12
        upd_ops = 2 * newton_ops + (newton_ops + 2 * dim + 8 if shadow_active else 0)
        return norm_ops + pred_ops + q_ops + mix_ops + upd_ops
    raise ValueError(f"unknown model_name: {model_name!r}")


def run_delayed_stream_blocks(
    model,
    model_name: str,
    dataset_name: str,
    rows: tuple[tuple[tuple[float, ...], int], ...],
    start_row_offset: int,
    block_size: int,
    delay: int,
    budget: float = p7.LABEL_BUDGET,
    burst: float = p7.TOKEN_BURST,
    check_state_every_step: bool = True,
) -> list[dict[str, object]]:
    """Run strict causal delayed-feedback + token-bucket harness and return per-block metrics."""
    n = len(rows)
    assert n % block_size == 0
    n_blks = n // block_size
    spec = p7.DATASET_MAP[dataset_name]
    is_gated = isinstance(model, DetActiveGatedStream)

    tokens = p7.TOKEN_INIT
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
        sum_bald = 0.0
        ops_total = 0

        for t in range(b_start, b_end):
            # 1. Deliver matured delayed labels strictly BEFORE predicting step t
            arrived = False
            while queue and queue[0][0] <= t:
                _due, x_old, y_old, isp_old = queue.popleft()
                model.observe_labeled(x_old, y_old, isp_old)
                arrived = True

            # 2. Read-only prequential prediction
            x, y = rows[t]
            p = model.predict_proba(x)
            if (1 if p >= 0.5 else 0) == y:
                correct += 1
            tot_ll += logloss(p, y)
            diff_y = p - float(y)
            tot_brier += diff_y * diff_y

            # 3. Token bucket refill & read-only query decision
            if t > 0:
                tokens = min(burst, tokens + budget)
            want, is_probe, bald = model.propose_query(t, x, tokens)
            granted = want and (tokens >= 1.0)
            if granted:
                tokens -= 1.0
                blk_queries += 1
                total_queries += 1
                if delay == 0:
                    model.observe_labeled(x, y, is_probe)
                    arrived = True
                else:
                    queue.append((t + delay, x, y, is_probe))
            model.after_query(is_probe, granted)

            # 4. Unlabeled arrival updates feature normalizer ONLY
            n_sk = len(model.skills) if (is_gated and model.gate_enabled) else 0
            sh_act = model.shadow_active if (is_gated and model.gate_enabled) else False
            ops_total += estimate_active_ops(model_name, spec.d_raw, n_sk, arrived, sh_act)
            model.observe_unlabeled(x)

            # Telemetry
            if is_gated and model.gate_enabled:
                sum_wf += model.weights[0]
                sum_ws += model.weights[1]
                sum_wk += sum(model.weights[2:])
            else:
                sum_wf += 1.0
            sum_bald += bald

            # 5. Per-step 512B binary state hard cap
            if check_state_every_step:
                sz = len(model.dump_state())
                if sz > p7.STATE_CAP_BYTES:
                    raise AssertionError(
                        f"{model_name} on {dataset_name} step {t} exceeded cap: {sz}B > {p7.STATE_CAP_BYTES}B"
                    )
                if sz > peak_b:
                    peak_b = sz

        if not check_state_every_step:
            peak_b = len(model.dump_state())

        # Hard per-block token-bucket invariant
        max_blk_q = int(math.floor(budget * block_size + 1e-9)) + int(math.ceil(burst))
        if blk_queries > max_blk_q:
            raise AssertionError(
                f"{model_name} block {bi} exceeded token-bucket bound: {blk_queries} > {max_blk_q}"
            )

        cur_promos = model.n_shadow_promos if is_gated else 0
        cur_arch = model.n_archives if is_gated else 0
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
                "shadow_promos": cur_promos - prev_promos,
                "archives": cur_arch - prev_arch,
                "w_fast": sum_wf / block_size,
                "w_slow": sum_ws / block_size,
                "w_skills": sum_wk / block_size,
                "mean_bald": sum_bald / block_size,
                "ops_total": ops_total,
            }
        )
        prev_promos = cur_promos
        prev_arch = cur_arch

    # Hard full-split budget invariant
    max_total_q = int(math.floor(budget * n + 1e-9)) + 1
    if total_queries > max_total_q:
        raise AssertionError(
            f"{model_name} on {dataset_name} exceeded total budget: {total_queries} > {max_total_q}"
        )
    return out
