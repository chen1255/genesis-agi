"""E011 6 KB Real-World Multi-Class Contextual Bandit models, exact marginal Fisher updates, and binary codec.

Python 3.12 standard library ONLY (zero third-party dependencies).
Implements strictly causal 1-bit partial-feedback contextual bandit learners under a hard 6,144 B
recoverable binary state cap (`b"GB"` v1) across covtype (C=7, d=12) and rialto (C=10, d=27):
  - NonContextualBanditUCB (type 1): context-free discounted Beta-Bernoulli UCB lower bound
  - SingleBanditSoftmax (types 2 & 3): single-timescale exact marginal-likelihood Fisher diagonal-Newton
    bandit (linear or joint RFF12 + BanditEntitySketchEM; epsilon-greedy or dim-normalized Fisher UCB)
  - GatedModRepBandit (type 4): 6 KB 5-expert Fixed-Share Modular Multi-Representation Bandit
    (Linear fast/slow + RFF12 fast/slow + BanditEntitySketchEM) with Mixture-Logit UCB
    (when gate_enabled=False, collapses BIT-FOR-BIT to SingleBanditSoftmax(lr=1.0, gamma=0.95)).
"""

from __future__ import annotations

import math
import struct
from operator import mul
from typing import Any

from genesis import protocol11 as p11
from genesis.multiclass_stream import (
    CausalNormalizer,
    _U8_LOG2_LUT,
    _q_i16_w,
    _q_log2_u8,
    _rff_phi,
    make_rff_matrix,
    softmax_clip,
)

TYPE_NONCTX_UCB = 1
TYPE_SINGLE_LIN_BANDIT = 2
TYPE_SINGLE_NL_BANDIT = 3
TYPE_GATED_MODREP_BANDIT = 4

_MASK64 = (1 << 64) - 1
_HDR_NONCTX = struct.Struct("<2sBBBBHII")           # 16 B
_HDR_SINGLE_LIN = struct.Struct("<2sBBBBBBIIQ")      # 24 B (includes 8B uint64 eps seed)
_HDR_SINGLE_NL = struct.Struct("<2sBBBBBBIIf")       # 20 B (base_n float32)
_HDR_MODREP = struct.Struct("<2sBBBBBBIIf")          # 20 B (base_n float32)


def _splitmix64_u01(seed: int, salt: int) -> float:
    """Stateless pure-functional SplitMix64 uniform draw in (0, 1) (keeps select_action read-only)."""
    z = ((seed & _MASK64) + ((salt + 1) * 0x9E3779B97F4A7C15)) & _MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
    z = (z ^ (z >> 31)) & _MASK64
    return ((z >> 11) + 0.5) * (1.0 / (1 << 53))


def binary_event_logloss(q_arm: float, reward: int) -> float:
    """Exact marginal negative log-likelihood of observed 1-bit event r_t = I[y_t == a_t]."""
    p = q_arm if reward == 1 else (1.0 - q_arm)
    if p < p11.PROB_EPS:
        p = p11.PROB_EPS
    return -math.log(p)


def binary_event_brier(q_arm: float, reward: int) -> float:
    diff = float(reward) - q_arm
    return diff * diff


def _validate_gb_header(blob: bytes, expected_type: int) -> None:
    if not isinstance(blob, (bytes, bytearray)):
        raise ValueError("state blob must be bytes")
    if len(blob) < 4:
        raise ValueError("state blob truncated before header")
    if len(blob) > p11.STATE_CAP_BYTES:
        raise ValueError(f"state blob {len(blob)} B exceeds {p11.STATE_CAP_BYTES} B cap")
    if blob[:2] != p11.STATE_MAGIC:
        raise ValueError(f"bad state magic: {blob[:2]!r}")
    if blob[2] != p11.STATE_VERSION:
        raise ValueError(f"unsupported state version: {blob[2]}")
    if blob[3] != expected_type:
        raise ValueError(f"unexpected model type {blob[3]}, expected {expected_type}")


class NonContextualBanditUCB:
    """Context-free discounted Beta-Bernoulli UCB lower-bound anchor."""

    def __init__(
        self,
        n_classes: int,
        d_raw: int,
        gamma: float = p11.NONCTX_GAMMA,
        c_ucb: float = p11.NONCTX_C_UCB,
    ) -> None:
        if n_classes < 2 or not (0.0 < gamma <= 1.0) or c_ucb < 0.0:
            raise ValueError("invalid NonContextualBanditUCB parameters")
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
        return best_a, max(p11.PROB_EPS, min(1.0 - p11.PROB_EPS, best_q))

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
            p11.STATE_MAGIC,
            p11.STATE_VERSION,
            TYPE_NONCTX_UCB,
            0,
            self.c,
            self.d_raw,
            0,
            self.step_count,
            *self.n,
            *self.r,
        )

    def restore_state(self, blob: bytes) -> None:
        _validate_gb_header(blob, TYPE_NONCTX_UCB)
        if len(blob) != self._packer.size:
            raise ValueError(f"expected {self._packer.size}B, got {len(blob)}B")
        vals = self._packer.unpack(blob)
        flags, c, d_raw, pad, step_count = vals[3], vals[4], vals[5], vals[6], vals[7]
        if flags != 0 or pad != 0 or c != self.c or d_raw != self.d_raw:
            raise ValueError("NonContextualBanditUCB header mismatch")
        ns = list(vals[8 : 8 + c])
        rs = list(vals[8 + c : 8 + 2 * c])
        if any((not math.isfinite(v)) or v < 0.0 for v in ns + rs):
            raise ValueError("invalid non-finite/negative counts in NonContextualBanditUCB")
        if any(rv > nv + 1e-4 for rv, nv in zip(rs, ns)):
            raise ValueError("reward count exceeds pull count in NonContextualBanditUCB")
        self.n = ns
        self.r = rs
        self.step_count = step_count


class BanditEntitySketchEM:
    """Strictly causal 1-bit partial-feedback EM-Marginal multi-class entity sketch (M=64 buckets).

    Receives ONLY (keys, arm, reward, q_causal) — NEVER ground-truth y_t when reward == 0:
      - When reward == 1: exact positive event y_t == arm -> bn[b] += 1, bc[b][arm] += 1.
      - When reward == 0: soft EM marginalization over k != arm using causal pre-update posterior q_causal
        with weight ENTITY_EM_WEIGHT = 0.5 -> maintains 0 <= bc[b][k] <= bn[b] identically.
    """

    def __init__(
        self,
        n_classes: int,
        d_raw: int,
        m_buckets: int = p11.ENTITY_BUCKETS,
        gamma: float = p11.ENTITY_GAMMA,
        prior_m: float = p11.ENTITY_PRIOR_M,
        em_weight: float = p11.ENTITY_EM_WEIGHT,
    ) -> None:
        if n_classes < 2 or m_buckets <= 0 or (m_buckets & (m_buckets - 1)) != 0:
            raise ValueError("invalid BanditEntitySketchEM configuration")
        self.c = n_classes
        self.d_raw = d_raw
        self.m = m_buckets
        self.mask = m_buckets - 1
        self.gamma = gamma
        self.g16 = gamma ** 16
        self.prior_m = prior_m
        self.em_weight = em_weight
        self.reset()

    def reset(self) -> None:
        self.base_n = 0.0
        self.base = [0.0] * self.c
        self.bn = [0.0] * self.m
        self.bc = [[0.0] * self.c for _ in range(self.m)]
        self.step_count = 0

    def _keys(self, x: tuple[float, ...]) -> list[int]:
        keys: list[int] = []
        mask = self.mask
        tol = p11.ENTITY_INT_TOL
        imax = p11.ENTITY_INT_MAX
        for j, v in enumerate(x):
            rv = round(v)
            if abs(v - rv) <= tol and abs(rv) <= imax:
                iv = int(rv)
                h1 = ((j + 1) * 2654435761 ^ ((iv + 104729) * 2246822519)) & 0xFFFFFFFF
                h2 = ((j + 17) * 3266489917 ^ ((iv + 1299709) * 668265263)) & 0xFFFFFFFF
                keys.append(h1 & mask)
                keys.append(h2 & mask)
        return keys

    def class_scores_and_keys(self, x: tuple[float, ...]) -> tuple[list[float], list[int]]:
        keys = self._keys(x)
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
        clip = p11.ENTITY_SCORE_CLIP
        for k in range(c):
            sc = scores[k] * inv_k
            scores[k] = clip if sc > clip else (-clip if sc < -clip else sc)
        return scores, keys

    def _maybe_decay(self) -> None:
        self.step_count += 1
        if (self.step_count & 15) == 0:
            g16 = self.g16
            self.base_n *= g16
            for k in range(self.c):
                self.base[k] *= g16
            for b in range(self.m):
                self.bn[b] *= g16
                row = self.bc[b]
                for k in range(self.c):
                    row[k] *= g16

    def update_bandit(self, keys: list[int], arm: int, reward: int, q_causal: list[float]) -> None:
        self._maybe_decay()
        if reward == 1:
            self.base_n += 1.0
            self.base[arm] += 1.0
            for b in keys:
                self.bn[b] += 1.0
                self.bc[b][arm] += 1.0
        else:
            rem = max(p11.PROB_EPS, 1.0 - q_causal[arm])
            inv_rem = 1.0 / rem
            w_em = self.em_weight
            post = [0.0 if k == arm else (w_em * q_causal[k] * inv_rem) for k in range(self.c)]
            tot = sum(post)
            self.base_n += tot
            for k in range(self.c):
                self.base[k] += post[k]
            for b in keys:
                self.bn[b] += tot
                row = self.bc[b]
                for k in range(self.c):
                    row[k] += post[k]

    def update_full_feedback(self, keys: list[int], y_true: int) -> None:
        self._maybe_decay()
        self.base_n += 1.0
        self.base[y_true] += 1.0
        for b in keys:
            self.bn[b] += 1.0
            self.bc[b][y_true] += 1.0

    def pack_u8(self) -> list[int]:
        out: list[int] = []
        for b in range(self.m):
            qn = _q_log2_u8(self.bn[b])
            out.append(qn)
            row = self.bc[b]
            for k in range(self.c):
                qk = _q_log2_u8(row[k])
                if qk > qn:
                    qk = qn
                out.append(qk)
        return out

    def restore_u8(self, vals: tuple[int, ...] | list[int], base_n: float, base_vec: list[float], step_count: int) -> None:
        expected = self.m * (self.c + 1)
        if len(vals) != expected:
            raise ValueError(f"entity sketch length {len(vals)} != {expected}")
        if (not math.isfinite(base_n)) or base_n < 0.0:
            raise ValueError(f"invalid entity sketch base_n={base_n}")
        if len(base_vec) != self.c or any((not math.isfinite(v)) or v < 0.0 for v in base_vec):
            raise ValueError("invalid entity sketch base_vec")
        if any(v > base_n + 1e-2 for v in base_vec):
            raise ValueError("entity sketch base class count exceeds base_n")
        lut = _U8_LOG2_LUT
        new_bn = [0.0] * self.m
        new_bc: list[list[float]] = []
        pos = 0
        for b in range(self.m):
            qn = vals[pos]
            pos += 1
            new_bn[b] = lut[qn]
            row = [0.0] * self.c
            for k in range(self.c):
                qk = vals[pos]
                pos += 1
                if qk > qn:
                    raise ValueError(f"entity sketch bucket {b} class {k} qk={qk} > qn={qn}")
                row[k] = lut[qk]
            new_bc.append(row)
        self.base_n = base_n
        self.base = base_vec[:]
        self.bn = new_bn
        self.bc = new_bc
        self.step_count = step_count


def _bsm_eval(
    W: list[list[float]],
    H: list[list[float]],
    phi: list[float],
    phi_sq: list[float],
    lam: float,
    extra: list[float] | None = None,
) -> tuple[list[float], list[float], list[float]]:
    c = len(W)
    n = len(phi)
    dim = n + (1 if extra is not None else 0)
    inv_d = 1.0 / dim
    if extra is None:
        zs = [sum(map(mul, wk, phi)) for wk in W]
    else:
        zs = [sum(map(mul, W[k], phi)) + W[k][n] * extra[k] for k in range(c)]
    qs = softmax_clip(zs)
    stds = [0.0] * c
    for k in range(c):
        hk = H[k]
        v = 0.0
        for i in range(n):
            v += phi_sq[i] / (hk[i] + lam)
        if extra is not None:
            pe = extra[k]
            v += (pe * pe) / (hk[n] + lam)
        stds[k] = math.sqrt(v * inv_d)
    return zs, qs, stds


def _bsm_upd_bandit(
    W: list[list[float]],
    H: list[list[float]],
    phi: list[float],
    phi_sq: list[float],
    qs: list[float],
    arm: int,
    reward: int,
    lr: float,
    gamma: float,
    lam: float,
    l2_pull: float,
    extra: list[float] | None = None,
) -> None:
    """Exact Marginal-Likelihood Bandit Softmax Fisher Diagonal-Newton update (1-bit feedback ONLY)."""
    c = len(W)
    n = len(phi)
    wc = p11.WEIGHT_CLIP
    qa = qs[arm]
    ratio = qa / max(p11.PROB_EPS, 1.0 - qa)
    if ratio > p11.MARGINAL_RATIO_CLIP:
        ratio = p11.MARGINAL_RATIO_CLIP
    for k in range(c):
        qk = qs[k]
        if reward == 1:
            grad = (1.0 if k == arm else 0.0) - qk
            fish = qk * (1.0 - qk)
        else:
            if k == arm:
                grad = -qa
                fish = qa * (1.0 - qa)
            else:
                grad = ratio * qk
                fish = ratio * qk * qk
        wk = W[k]
        hk = H[k]
        lr_g = lr * grad
        for i in range(n):
            hi = gamma * hk[i] + fish * phi_sq[i]
            hk[i] = hi
            wi = l2_pull * wk[i] + lr_g * phi[i] / (hi + lam)
            if wi > wc:
                wi = wc
            elif wi < -wc:
                wi = -wc
            wk[i] = wi
        if extra is not None:
            pe = extra[k]
            he = gamma * hk[n] + fish * pe * pe
            hk[n] = he
            we = l2_pull * wk[n] + lr_g * pe / (he + lam)
            wk[n] = wc if we > wc else (-wc if we < -wc else we)


def _bsm_upd_full_feedback(
    W: list[list[float]],
    H: list[list[float]],
    phi: list[float],
    phi_sq: list[float],
    qs: list[float],
    y_true: int,
    lr: float,
    gamma: float,
    lam: float,
    l2_pull: float,
    extra: list[float] | None = None,
) -> None:
    """Full-feedback Softmax diagonal-Newton update used ONLY by upper-bound reference `full_feedback_modrep`."""
    c = len(W)
    n = len(phi)
    wc = p11.WEIGHT_CLIP
    for k in range(c):
        qk = qs[k]
        grad = (1.0 if k == y_true else 0.0) - qk
        fish = qk * (1.0 - qk)
        wk = W[k]
        hk = H[k]
        lr_g = lr * grad
        for i in range(n):
            hi = gamma * hk[i] + fish * phi_sq[i]
            hk[i] = hi
            wi = l2_pull * wk[i] + lr_g * phi[i] / (hi + lam)
            if wi > wc:
                wi = wc
            elif wi < -wc:
                wi = -wc
            wk[i] = wi
        if extra is not None:
            pe = extra[k]
            he = gamma * hk[n] + fish * pe * pe
            hk[n] = he
            we = l2_pull * wk[n] + lr_g * pe / (he + lam)
            wk[n] = wc if we > wc else (-wc if we < -wc else we)


class SingleBanditSoftmax:
    """Single-timescale exact marginal-likelihood Fisher Bandit-Softmax (linear or joint nonlinear)."""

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
        eps_seed: int = p11.EPS_GREEDY_SEED,
        n_rff_pairs: int = p11.RFF_NUM_PAIRS,
        rff_scale: float = p11.RFF_SCALE,
        ent_buckets: int = p11.ENTITY_BUCKETS,
    ) -> None:
        if n_classes < 2 or lr <= 0.0 or not (0.0 < gamma <= 1.0) or lam <= 0.0 or c_ucb < 0.0 or not (0.0 <= eps <= 1.0):
            raise ValueError("invalid SingleBanditSoftmax parameters")
        self.c = n_classes
        self.d_raw = d_raw
        self.use_nl = use_nl
        self.lr = lr
        self.gamma = gamma
        self.lam = lam
        self.c_ucb = c_ucb
        self.eps = eps
        self.eps_seed = eps_seed & _MASK64
        self.l2_pull = 1.0 - p11.NEWTON_L2_RATE * (1.0 - gamma)

        self.norm = CausalNormalizer(d_raw)
        self.rff_mat = make_rff_matrix(d_raw, n_rff_pairs, rff_scale) if use_nl else ()
        self.sketch = BanditEntitySketchEM(n_classes, d_raw, ent_buckets) if use_nl else None
        self.dim_f = (1 + d_raw + 2 * n_rff_pairs) if use_nl else (1 + d_raw)
        self.dim = self.dim_f + (1 if use_nl else 0)

        n_w = n_classes * self.dim
        if use_nl:
            n_sk = ent_buckets * (n_classes + 1)
            self._packer = struct.Struct(f"<2sBBBBBBIIf{n_classes + 2 * d_raw}f{n_w}h{n_w + n_sk}B")
        else:
            self._packer = struct.Struct(f"<2sBBBBBBIIQ{2 * d_raw}f{n_w}h{n_w}B")
        self.reset()

    def reset(self) -> None:
        self.norm.reset()
        if self.sketch is not None:
            self.sketch.reset()
        self.W = [[0.0] * self.dim for _ in range(self.c)]
        self.H = [[0.0] * self.dim for _ in range(self.c)]
        self.step_count = 0

    def _eval(self, x: tuple[float, ...]):
        phi_l = self.norm.features(x)
        if self.use_nl:
            phi = _rff_phi(phi_l, self.rff_mat)
            escores, keys = self.sketch.class_scores_and_keys(x)
        else:
            phi = phi_l
            escores, keys = None, None
        phi_sq = [v * v for v in phi]
        zs, qs, stds = _bsm_eval(self.W, self.H, phi, phi_sq, self.lam, escores)
        if self.eps > 0.0:
            u = _splitmix64_u01(self.eps_seed, self.step_count * 2)
            if u < self.eps:
                u2 = _splitmix64_u01(self.eps_seed, self.step_count * 2 + 1)
                arm = min(self.c - 1, int(u2 * self.c))
            else:
                arm = max(range(self.c), key=lambda k: qs[k])
        else:
            cu = self.c_ucb
            arm = max(range(self.c), key=lambda k: zs[k] + cu * stds[k])
        return arm, qs, phi, phi_sq, escores, keys

    def select_action(self, x: tuple[float, ...]) -> tuple[int, float]:
        arm, qs, _, _, _, _ = self._eval(x)
        return arm, qs[arm]

    def observe_feedback(self, x: tuple[float, ...], arm: int, reward: int) -> None:
        if not (0 <= arm < self.c):
            raise ValueError(f"invalid arm {arm}")
        if reward not in (0, 1):
            raise ValueError(f"invalid binary reward {reward}")
        _, qs, phi, phi_sq, escores, keys = self._eval(x)
        self._apply_update(x, arm, reward, qs, phi, phi_sq, escores, keys)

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
    ) -> None:
        _bsm_upd_bandit(
            self.W, self.H, phi, phi_sq, qs, arm, reward,
            self.lr, self.gamma, self.lam, self.l2_pull, escores,
        )
        if self.sketch is not None:
            self.sketch.update_bandit(keys, arm, reward, qs)
        self.norm.update(x)
        self.step_count += 1

    def act_and_observe_bandit(self, x: tuple[float, ...], y_true: int) -> tuple[int, int, float]:
        if not (0 <= y_true < self.c):
            raise ValueError(f"invalid class {y_true}")
        arm, qs, phi, phi_sq, escores, keys = self._eval(x)
        rew = 1 if arm == y_true else 0
        self._apply_update(x, arm, rew, qs, phi, phi_sq, escores, keys)
        return arm, rew, qs[arm]

    def state_size_bytes(self) -> int:
        return self._packer.size

    def dump_state(self) -> bytes:
        wq = [_q_i16_w(v) for row in self.W for v in row]
        hq = [_q_log2_u8(v) for row in self.H for v in row]
        if self.use_nl:
            skq = self.sketch.pack_u8()
            return self._packer.pack(
                p11.STATE_MAGIC,
                p11.STATE_VERSION,
                TYPE_SINGLE_NL_BANDIT,
                0,
                self.c,
                self.d_raw,
                0,
                self.norm.n_seen,
                self.step_count,
                self.sketch.base_n,
                *self.sketch.base,
                *self.norm.mu,
                *self.norm.var,
                *wq,
                *hq,
                *skq,
            )
        return self._packer.pack(
            p11.STATE_MAGIC,
            p11.STATE_VERSION,
            TYPE_SINGLE_LIN_BANDIT,
            0,
            self.c,
            self.d_raw,
            0,
            self.norm.n_seen,
            self.step_count,
            self.eps_seed,
            *self.norm.mu,
            *self.norm.var,
            *wq,
            *hq,
        )

    def restore_state(self, blob: bytes) -> None:
        exp_type = TYPE_SINGLE_NL_BANDIT if self.use_nl else TYPE_SINGLE_LIN_BANDIT
        _validate_gb_header(blob, exp_type)
        if len(blob) != self._packer.size:
            raise ValueError(f"expected {self._packer.size}B, got {len(blob)}B")
        vals = self._packer.unpack(blob)
        flags, c, d_raw, pad, n_seen, step_count = vals[3], vals[4], vals[5], vals[6], vals[7], vals[8]
        if flags != 0 or pad != 0 or c != self.c or d_raw != self.d_raw:
            raise ValueError("SingleBanditSoftmax header mismatch")
        inv_w = 1.0 / p11.WEIGHT_QUANT_SCALE
        wc = p11.WEIGHT_CLIP + 1e-3
        n_w = c * self.dim
        if self.use_nl:
            base_n = float(vals[9])
            pos = 10
            base_vec = list(vals[pos : pos + c])
            pos += c
            mu = list(vals[pos : pos + d_raw])
            pos += d_raw
            var = list(vals[pos : pos + d_raw])
            pos += d_raw
            if any((not math.isfinite(v)) for v in mu + var) or any(v < 0.0 for v in var):
                raise ValueError("invalid normalizer state in SingleBanditSoftmax(NL)")
            wq = vals[pos : pos + n_w]
            pos += n_w
            hq = vals[pos : pos + n_w]
            pos += n_w
            skq = vals[pos:]
            W, H = [], []
            for k in range(c):
                rw = [q * inv_w for q in wq[k * self.dim : (k + 1) * self.dim]]
                if any(abs(v) > wc for v in rw):
                    raise ValueError("weight out of bounds in SingleBanditSoftmax(NL)")
                W.append(rw)
                H.append([_U8_LOG2_LUT[q] for q in hq[k * self.dim : (k + 1) * self.dim]])
            tmp_sk = BanditEntitySketchEM(c, d_raw, self.sketch.m, self.sketch.gamma, self.sketch.prior_m, self.sketch.em_weight)
            tmp_sk.restore_u8(skq, base_n, base_vec, step_count)
            self.norm.n_seen = n_seen
            self.norm.mu = mu
            self.norm.var = var
            self.W = W
            self.H = H
            self.sketch = tmp_sk
            self.step_count = step_count
        else:
            eps_seed = int(vals[9]) & _MASK64
            pos = 10
            mu = list(vals[pos : pos + d_raw])
            pos += d_raw
            var = list(vals[pos : pos + d_raw])
            pos += d_raw
            if any((not math.isfinite(v)) for v in mu + var) or any(v < 0.0 for v in var):
                raise ValueError("invalid normalizer state in SingleBanditSoftmax(Lin)")
            wq = vals[pos : pos + n_w]
            pos += n_w
            hq = vals[pos : pos + n_w]
            W, H = [], []
            for k in range(c):
                rw = [q * inv_w for q in wq[k * self.dim : (k + 1) * self.dim]]
                if any(abs(v) > wc for v in rw):
                    raise ValueError("weight out of bounds in SingleBanditSoftmax(Lin)")
                W.append(rw)
                H.append([_U8_LOG2_LUT[q] for q in hq[k * self.dim : (k + 1) * self.dim]])
            self.norm.n_seen = n_seen
            self.norm.mu = mu
            self.norm.var = var
            self.W = W
            self.H = H
            self.eps_seed = eps_seed
            self.step_count = step_count


class GatedModRepBandit:
    """6 KB 5-Expert Fixed-Share Modular Multi-Representation Contextual Bandit.

    Experts: Linear (fast/slow) + Continuous RFF12 (fast/slow) + BanditEntitySketchEM (M=64).
    Action rule: deterministic dim-normalized Mixture-Logit UCB argmax_k [ln q_mix[k] + c_ucb * s_mix[k]].
    When `gate_enabled=False`, collapses BIT-FOR-BIT to `SingleBanditSoftmax(c, d_raw, use_nl=False, lr=lr_lin, gamma=gamma_lf, lam=1.0, c_ucb=c_ucb)`.
    Worst-case peak binary state (rialto C=10, d=27): exact 5,950 B <= 6,144 B (6 KB).
    """

    def __init__(
        self,
        n_classes: int,
        d_raw: int,
        lr_nl: float = 1.2,
        lam_nl: float = 4.0,
        c_ucb: float = 0.5,
        use_cont: bool = True,
        use_ent: bool = True,
        gate_enabled: bool = True,
        lr_lin: float = p11.MB_LR_LIN_FAST,
        gamma_lf: float = p11.MB_GAMMA_LIN_FAST,
        lr_lin_slow: float = p11.MB_LR_LIN_SLOW,
        gamma_ls: float = p11.MB_GAMMA_LIN_SLOW,
        gamma_cf: float = p11.MB_GAMMA_CF,
        gamma_cs: float = p11.MB_GAMMA_CS,
        alpha_share: float = p11.MB_ALPHA_SHARE,
        n_rff_pairs: int = p11.RFF_NUM_PAIRS,
        rff_scale: float = p11.RFF_SCALE,
        ent_buckets: int = p11.ENTITY_BUCKETS,
        full_feedback: bool = False,
    ) -> None:
        if n_classes < 2 or lr_nl <= 0.0 or lam_nl <= 0.0 or c_ucb < 0.0:
            raise ValueError("invalid GatedModRepBandit hyperparameters")
        if not (0.0 < gamma_lf <= 1.0 and 0.0 < gamma_ls <= 1.0 and 0.0 < gamma_cf <= 1.0 and 0.0 < gamma_cs <= 1.0):
            raise ValueError("invalid discount factors")

        self.c = n_classes
        self.d_raw = d_raw
        self.gate_enabled = gate_enabled
        self.use_cont = use_cont and gate_enabled
        self.use_ent = use_ent and gate_enabled
        self.full_feedback = full_feedback

        self.lr_lin = lr_lin
        self.gamma_lf = gamma_lf
        self.lr_lin_slow = lr_lin_slow
        self.gamma_ls = gamma_ls
        self.lr_nl = lr_nl
        self.gamma_cf = gamma_cf
        self.gamma_cs = gamma_cs
        self.lam_lin = p11.NEWTON_LAM_LIN
        self.lam_nl = lam_nl
        self.lam_ent = p11.NEWTON_LAM_ENT
        self.c_ucb = c_ucb
        self.alpha_share = alpha_share

        self._l2_lf = 1.0 - p11.NEWTON_L2_RATE * (1.0 - gamma_lf)
        self._l2_ls = 1.0 - p11.NEWTON_L2_RATE * (1.0 - gamma_ls)
        self._l2_cf = 1.0 - p11.NEWTON_L2_RATE * (1.0 - gamma_cf)
        self._l2_cs = 1.0 - p11.NEWTON_L2_RATE * (1.0 - gamma_cs)

        self.norm = CausalNormalizer(d_raw)
        self.dim_l = 1 + d_raw
        self.rff_mat = make_rff_matrix(d_raw, n_rff_pairs, rff_scale) if self.use_cont else ()
        self.dim_c = (1 + d_raw + 2 * n_rff_pairs) if self.use_cont else 0
        self.sketch = BanditEntitySketchEM(n_classes, d_raw, ent_buckets) if self.use_ent else None
        self.dim_e = (1 + d_raw + 1) if self.use_ent else 0
        self.n_exp = (2 + (2 if self.use_cont else 0) + (1 if self.use_ent else 0)) if gate_enabled else 1

        # Precompile struct packer (20 B header)
        n_wl = n_classes * self.dim_l
        if not gate_enabled:
            self._packer = struct.Struct(f"<2sBBBBBBIIf{2 * d_raw}f{n_wl}h{n_wl}B")
        else:
            parts = ["<2sBBBBBBIIf"]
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
        self.step_count = 0
        self.last_w_lin = 1.0
        self.last_w_cont = 0.0
        self.last_w_ent = 0.0

    def _eval_all(self, x: tuple[float, ...]):
        phi_l = self.norm.features(x)
        phi_lsq = [v * v for v in phi_l]
        z_lf, q_lf, s_lf = _bsm_eval(self.W_lf, self.H_lf, phi_l, phi_lsq, self.lam_lin)
        if not self.gate_enabled:
            cu = self.c_ucb
            arm = max(range(self.c), key=lambda k: z_lf[k] + cu * s_lf[k])
            return arm, q_lf, [q_lf], phi_l, phi_lsq, None, None, None, None

        _, q_ls, s_ls = _bsm_eval(self.W_ls, self.H_ls, phi_l, phi_lsq, self.lam_lin)
        qlist = [q_lf, q_ls]
        slist = [s_lf, s_ls]
        phi_c = phi_csq = None
        if self.use_cont:
            phi_c = _rff_phi(phi_l, self.rff_mat)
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
        cu = 0.0 if self.full_feedback else self.c_ucb
        best_a = 0
        best_sc = -1e18
        for k in range(self.c):
            qk = max(p11.PROB_EPS, min(1.0 - p11.PROB_EPS, qmix[k]))
            if cu > 0.0:
                sk = sum(w * sv[k] for w, sv in zip(ws, slist))
                sc = math.log(qk) + cu * sk
            else:
                sc = math.log(qk)
            if sc > best_sc:
                best_sc = sc
                best_a = k
        return best_a, qmix, qlist, phi_l, phi_lsq, phi_c, phi_csq, escores, keys

    def select_action(self, x: tuple[float, ...]) -> tuple[int, float]:
        arm, qmix, _, _, _, _, _, _, _ = self._eval_all(x)
        return arm, max(p11.PROB_EPS, min(1.0 - p11.PROB_EPS, qmix[arm]))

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
    ) -> None:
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
            self.sketch.update_bandit(keys, arm, reward, qmix)
        self.norm.update(x)
        self.step_count += 1

    def observe_feedback(self, x: tuple[float, ...], arm: int, reward: int) -> None:
        if not (0 <= arm < self.c):
            raise ValueError(f"invalid arm {arm}")
        if reward not in (0, 1):
            raise ValueError(f"invalid binary reward {reward}")
        _, qmix, qlist, phi_l, phi_lsq, phi_c, phi_csq, escores, keys = self._eval_all(x)
        self._apply_bandit_update(x, arm, reward, qmix, qlist, phi_l, phi_lsq, phi_c, phi_csq, escores, keys)

    def act_and_observe_bandit(self, x: tuple[float, ...], y_true: int) -> tuple[int, int, float]:
        if not (0 <= y_true < self.c):
            raise ValueError(f"invalid class {y_true}")
        arm, qmix, qlist, phi_l, phi_lsq, phi_c, phi_csq, escores, keys = self._eval_all(x)
        rew = 1 if arm == y_true else 0
        if self.full_feedback:
            lls = [-math.log(max(p11.PROB_EPS, qv[y_true])) for qv in qlist]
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
            return arm, rew, max(p11.PROB_EPS, min(1.0 - p11.PROB_EPS, qmix[arm]))

        self._apply_bandit_update(x, arm, rew, qmix, qlist, phi_l, phi_lsq, phi_c, phi_csq, escores, keys)
        return arm, rew, max(p11.PROB_EPS, min(1.0 - p11.PROB_EPS, qmix[arm]))

    def state_size_bytes(self) -> int:
        return self._packer.size

    def dump_state(self) -> bytes:
        flags = (
            (1 if self.gate_enabled else 0)
            | (2 if self.use_cont else 0)
            | (4 if self.use_ent else 0)
        )
        base_n = self.sketch.base_n if self.sketch is not None else 0.0
        if not self.gate_enabled:
            wq = [_q_i16_w(v) for row in self.W_lf for v in row]
            hq = [_q_log2_u8(v) for row in self.H_lf for v in row]
            return self._packer.pack(
                p11.STATE_MAGIC,
                p11.STATE_VERSION,
                TYPE_GATED_MODREP_BANDIT,
                flags,
                self.c,
                self.d_raw,
                0,
                self.norm.n_seen,
                self.step_count,
                0.0,
                *self.norm.mu,
                *self.norm.var,
                *wq,
                *hq,
            )

        args: list[Any] = [
            p11.STATE_MAGIC,
            p11.STATE_VERSION,
            TYPE_GATED_MODREP_BANDIT,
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
        _validate_gb_header(blob, TYPE_GATED_MODREP_BANDIT)
        if len(blob) != self._packer.size:
            raise ValueError(f"expected {self._packer.size}B, got {len(blob)}B")
        vals = self._packer.unpack(blob)
        flags, c, d_raw, pad, n_seen, step_count, base_n = (
            vals[3], vals[4], vals[5], vals[6], vals[7], vals[8], float(vals[9])
        )
        if pad != 0 or (flags & ~0x07) != 0:
            raise ValueError(f"invalid GatedModRepBandit header flags={flags} pad={pad}")
        exp_flags = (1 if self.gate_enabled else 0) | (2 if self.use_cont else 0) | (4 if self.use_ent else 0)
        if flags != exp_flags or c != self.c or d_raw != self.d_raw:
            raise ValueError("GatedModRepBandit config/header mismatch")

        pos = 10
        mu = list(vals[pos : pos + d_raw])
        pos += d_raw
        var = list(vals[pos : pos + d_raw])
        pos += d_raw
        if any((not math.isfinite(v)) for v in mu + var) or any(v < 0.0 for v in var):
            raise ValueError("invalid normalizer state in GatedModRepBandit")

        inv_w = 1.0 / p11.WEIGHT_QUANT_SCALE
        wc = p11.WEIGHT_CLIP + 1e-3

        def unpack_mat_w(dim: int) -> list[list[float]]:
            nonlocal pos
            mat = []
            for _ in range(c):
                row = [q * inv_w for q in vals[pos : pos + dim]]
                pos += dim
                if any(abs(v) > wc for v in row):
                    raise ValueError("weight out of bounds in GatedModRepBandit")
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
            tmp_sk = BanditEntitySketchEM(c, d_raw, self.sketch.m, self.sketch.gamma, self.sketch.prior_m, self.sketch.em_weight)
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
        self.step_count = step_count


def estimate_e011_ops(model_name: str, n_classes: int, d_raw: int) -> int:
    dim_l = d_raw + 1
    dim_c = d_raw + 1 + 2 * p11.RFF_NUM_PAIRS
    dim_e = d_raw + 2
    dim_j = dim_c + 1
    norm_ops = 8 * d_raw
    rff_ops = 2 * p11.RFF_NUM_PAIRS * (d_raw + 4)
    sk_ops = 8 * d_raw * n_classes
    if model_name == "noncontextual_ucb":
        return 6 * n_classes
    if model_name in ("lin_eps_shared", "lin_ucb_shared", "gated_off"):
        return norm_ops + 15 * n_classes * dim_l
    if model_name == "gated_lin_bandit":
        return norm_ops + 30 * n_classes * dim_l + 6 * n_classes
    if model_name in ("nl_ucb_shared", "nl_ucb_per_stream"):
        return norm_ops + rff_ops + sk_ops + 15 * n_classes * dim_j
    if model_name == "gated_nocont":
        return norm_ops + sk_ops + 30 * n_classes * dim_l + 15 * n_classes * dim_e + 8 * n_classes
    if model_name == "gated_noent":
        return norm_ops + rff_ops + 30 * n_classes * dim_l + 30 * n_classes * dim_c + 8 * n_classes
    if model_name in ("gated_greedy", "gated_modrep_bandit", "full_feedback_modrep"):
        return (
            norm_ops
            + rff_ops
            + sk_ops
            + 30 * n_classes * dim_l
            + 30 * n_classes * dim_c
            + 15 * n_classes * dim_e
            + 10 * n_classes
        )
    return 0


def run_e011_blocks(
    model: Any,
    model_name: str,
    dataset_name: str,
    rows: tuple[tuple[tuple[float, ...], int], ...],
    start_row_offset: int,
    block_size: int,
    check_state_every_step: bool = True,
) -> list[dict[str, object]]:
    spec = p11.DATASET_MAP[dataset_name]
    c = spec.n_classes
    d_raw = spec.d_raw
    n_blks = len(rows) // block_size
    out: list[dict[str, object]] = []
    is_modrep = isinstance(model, GatedModRepBandit)
    step_ops = estimate_e011_ops(model_name, c, d_raw)

    for bi in range(n_blks):
        b_start = bi * block_size
        b_end = b_start + block_size
        tot_rew = 0
        tot_mll = 0.0
        tot_brier = 0.0
        peak_b = 0
        sum_w_lin = sum_w_cont = sum_w_ent = 0.0

        for t in range(b_start, b_end):
            x, y = rows[t]
            _arm, rew, q_arm = model.act_and_observe_bandit(x, y)
            tot_rew += rew
            tot_mll += binary_event_logloss(q_arm, rew)
            tot_brier += binary_event_brier(q_arm, rew)

            if is_modrep:
                sum_w_lin += model.last_w_lin
                sum_w_cont += model.last_w_cont
                sum_w_ent += model.last_w_ent
            else:
                sum_w_lin += 1.0

            if check_state_every_step:
                sz = model.state_size_bytes()
                if sz > p11.STATE_CAP_BYTES:
                    raise RuntimeError(f"{model_name} on {dataset_name} exceeded {p11.STATE_CAP_BYTES}B: {sz}B")
                if sz > peak_b:
                    peak_b = sz

        actual_b = len(model.dump_state())
        if actual_b != model.state_size_bytes():
            raise RuntimeError(
                f"{model_name} on {dataset_name} state_size_bytes()={model.state_size_bytes()} != dump_state()={actual_b}"
            )
        if actual_b > p11.STATE_CAP_BYTES:
            raise RuntimeError(f"{model_name} on {dataset_name} exceeded {p11.STATE_CAP_BYTES}B: {actual_b}B")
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
                "ops_total": step_ops * block_size,
            }
        )
    return out
