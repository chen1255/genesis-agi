"""E009 Modular Multi-Representation Fixed-Share Gated Streaming & 2 KB Recoverable Binary Codec.

Strictly Python 3.12 standard library only.
Implements:
  - Deterministic SplitMix64 Random Fourier Features + saturating quadratic basis (zero state bytes)
  - CausalEntityHashSketch: domain-agnostic 2-hash conservative discounted target-encoding sketch
    for exact integer coordinate values (M=256 uint16 buckets = 1,024 B)
  - OnlineJointNL: single-timescale joint nonlinear Diagonal Newton strong baseline (<= 1,353 B)
  - GatedModRep: flat 1-level Fixed-Share Bayesian Gate over modular representation experts
    [Linear Fast/Slow + CUSUM Shadow + K=4 Skills, ContNL Fast/Slow, EntitySketch Slow] (<= 1,995 B <= 2 KB)
"""

from __future__ import annotations

import math
import struct
from typing import Any

from genesis import protocol6 as p6
from genesis import protocol9 as p9
from genesis.decoupled_stream import logit
from genesis.realstream import (
    CausalNormalizer,
    GatedStream,
    binary_entropy_and_var,
    clip_prob,
    logloss,
    sigmoid,
)

TYPE_ONLINE_NL = 1
TYPE_GATED_MODREP = 2

_HDR_SIMPLE = struct.Struct("<2sBB")
_HDR_ONLINE_NL = struct.Struct("<2sBBBBIIff")          # 2+4+8+8 = 22 B
_HDR_MODREP = struct.Struct("<2sBBBBBIIHHffff")        # 2+5+8+4+16 = 35 B


def splitmix64(key: int) -> int:
    x = (key * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return x ^ (x >> 31)


def make_rff_matrix(
    d_raw: int,
    n_pairs: int = p9.RFF_NUM_PAIRS,
    scale: float = p9.RFF_SCALE,
) -> tuple[tuple[float, ...], ...]:
    """Deterministic zero-state pseudo-Gaussian Random Fourier Feature projection matrix."""
    sc = scale / math.sqrt(d_raw)
    rows: list[tuple[float, ...]] = []
    for m in range(n_pairs):
        row: list[float] = []
        base = (m + 1) * 10007
        for j in range(d_raw):
            h = splitmix64(base + (j + 1) * 997)
            u1 = ((h & 0xFFFF) / 32768.0) - 1.0
            u2 = (((h >> 16) & 0xFFFF) / 32768.0) - 1.0
            u3 = (((h >> 32) & 0xFFFF) / 32768.0) - 1.0
            row.append((u1 + u2 + u3) * sc)
        rows.append(tuple(row))
    return tuple(rows)


def quad_rff_features(z: list[float], rff_mat: tuple[tuple[float, ...], ...]) -> list[float]:
    """Zero-state continuous nonlinear basis: saturating quadratic + cos/sin RFF pairs."""
    sat = p9.QUAD_SAT_COEF
    cen = p9.QUAD_CENTER
    out = [(zj * zj) / (1.0 + sat * zj * zj) - cen for zj in z]
    cos = math.cos
    sin = math.sin
    d = len(z)
    for row in rff_mat:
        dot = 0.0
        for j in range(d):
            dot += row[j] * z[j]
        out.append(cos(dot))
        out.append(sin(dot))
    return out


def _quantize_i16(v: float, scale: float) -> int:
    q = int(round(v * scale))
    if q > 32767:
        return 32767
    if q < -32768:
        return -32768
    return q


def _quantize_log2_u16(h: float) -> int:
    if h <= 0.0:
        return 0
    q = int(round(math.log2(1.0 + h) * p9.CURV_LOG2_SCALE))
    if q > 65535:
        return 65535
    return q


def _dequantize_log2_u16(q: int) -> float:
    if q <= 0:
        return 0.0
    return (2.0 ** (q / p9.CURV_LOG2_SCALE)) - 1.0


def _quantize_sketch_pair(n_val: float, s_val: float) -> tuple[int, int]:
    sc = p9.SKETCH_QUANT_SCALE
    qn = int(round(n_val * sc))
    if qn < 0:
        qn = 0
    elif qn > 65535:
        qn = 65535
    qs = int(round(s_val * sc))
    if qs < 0:
        qs = 0
    elif qs > qn:
        qs = qn
    return qn, qs


def _validate_g9_header(blob: bytes, expected_type: int) -> None:
    if not isinstance(blob, (bytes, bytearray)):
        raise ValueError("state blob must be bytes")
    if len(blob) > p9.STATE_CAP_BYTES:
        raise ValueError(f"state blob {len(blob)}B exceeds {p9.STATE_CAP_BYTES}B cap")
    if len(blob) < _HDR_SIMPLE.size:
        raise ValueError("state blob truncated before header")
    magic, ver, mtype = _HDR_SIMPLE.unpack_from(blob, 0)
    if magic != p9.STATE_MAGIC:
        raise ValueError(f"invalid E009 state magic: {magic!r}")
    if ver != p9.STATE_VERSION:
        raise ValueError(f"unsupported E009 state version: {ver}")
    if mtype != expected_type:
        raise ValueError(f"E009 model type mismatch: got {mtype}, expected {expected_type}")


class CausalEntityHashSketch:
    """Domain-agnostic causal 2-hash conservative discounted target-encoding sketch.

    For each coordinate j where x_j is integer-valued within tolerance, maps (j, round(x_j))
    via two independent SplitMix64 hashes into M discounted Beta-Binomial buckets (bn, bs).
    Uses ONLY strictly past observations (before step t) to produce d_raw centered log-odds.
    """

    def __init__(
        self,
        d_raw: int,
        m_buckets: int = p9.ENTITY_BUCKETS,
        gamma: float = p9.ENTITY_GAMMA,
        prior_m: float = p9.ENTITY_PRIOR_M,
    ) -> None:
        if m_buckets <= 0 or (m_buckets & (m_buckets - 1)) != 0:
            raise ValueError(f"m_buckets must be power of 2, got {m_buckets}")
        self.d_raw = d_raw
        self.m = m_buckets
        self.mask = m_buckets - 1
        self.gamma = gamma
        self.prior_m = prior_m
        self.reset()

    def reset(self) -> None:
        self.n_base = 0.0
        self.s_base = 0.0
        self.bn = [0.0] * self.m
        self.bs = [0.0] * self.m

    def keys_for(self, x_raw: tuple[float, ...]) -> list[tuple[int, int] | None]:
        mask = self.mask
        tol = p9.ENTITY_INT_TOL
        imax = p9.ENTITY_INT_MAX
        keys: list[tuple[int, int] | None] = []
        for j in range(self.d_raw):
            xv = x_raw[j]
            rv = round(xv)
            if abs(xv - rv) < tol and -imax <= rv <= imax:
                k1 = 0x200003 ^ (j * 1000003) ^ ((rv + 1_000_007) * 9176)
                k2 = 0x50000B ^ (j * 7919) ^ ((rv + 999983) * 31337)
                keys.append((splitmix64(k1) & mask, splitmix64(k2) & mask))
            else:
                keys.append(None)
        return keys

    def features_and_keys(
        self, x_raw: tuple[float, ...]
    ) -> tuple[list[float], list[tuple[int, int] | None]]:
        p0 = (self.s_base + 1.0) / (self.n_base + 2.0)
        lo0 = logit(p0)
        pm = self.prior_m
        pm_p0 = pm * p0
        bn = self.bn
        bs = self.bs
        keys = self.keys_for(x_raw)
        out: list[float] = []
        for pair in keys:
            if pair is None:
                out.append(0.0)
            else:
                i1, i2 = pair
                l1 = logit((bs[i1] + pm_p0) / (bn[i1] + pm)) - lo0
                l2 = logit((bs[i2] + pm_p0) / (bn[i2] + pm)) - lo0
                if l1 * l2 <= 0.0:
                    out.append(0.0)
                elif abs(l1) < abs(l2):
                    out.append(l1)
                else:
                    out.append(l2)
        return out, keys

    def update(self, keys: list[tuple[int, int] | None], y: int) -> None:
        g = self.gamma
        yf = float(y)
        self.n_base = g * self.n_base + 1.0
        self.s_base = g * self.s_base + yf
        bn = self.bn
        bs = self.bs
        for pair in keys:
            if pair is None:
                continue
            i1, i2 = pair
            bn[i1] = g * bn[i1] + 1.0
            bs[i1] = g * bs[i1] + yf
            if i2 != i1:
                bn[i2] = g * bn[i2] + 1.0
                bs[i2] = g * bs[i2] + yf

    def pack_buckets(self) -> list[int]:
        sc = p9.SKETCH_QUANT_SCALE
        bn = self.bn
        bs = self.bs
        out: list[int] = [0] * (2 * self.m)
        for i in range(self.m):
            qn = int(round(bn[i] * sc))
            if qn < 0:
                qn = 0
            elif qn > 65535:
                qn = 65535
            qs = int(round(bs[i] * sc))
            if qs < 0:
                qs = 0
            elif qs > qn:
                qs = qn
            out[2 * i] = qn
            out[2 * i + 1] = qs
        return out

    def restore_buckets(self, vals: tuple[int, ...] | list[int], n_base: float, s_base: float) -> None:
        if len(vals) != 2 * self.m:
            raise ValueError(f"sketch bucket count mismatch: {len(vals)} != {2 * self.m}")
        if not (math.isfinite(n_base) and math.isfinite(s_base)):
            raise ValueError("non-finite sketch base counts")
        if n_base < 0.0 or s_base < 0.0 or s_base > n_base + 1e-4:
            raise ValueError(f"invalid sketch base counts: s={s_base} > n={n_base}")
        inv = 1.0 / p9.SKETCH_QUANT_SCALE
        new_bn = [0.0] * self.m
        new_bs = [0.0] * self.m
        for i in range(self.m):
            qn = vals[2 * i]
            qs = vals[2 * i + 1]
            if qn < 0 or qs < 0 or qs > qn:
                raise ValueError(f"invalid sketch bucket {i}: qs={qs} > qn={qn}")
            new_bn[i] = qn * inv
            new_bs[i] = qs * inv
        self.n_base = n_base
        self.s_base = min(n_base, s_base)
        self.bn = new_bn
        self.bs = new_bs


class OnlineJointNL:
    """Single-timescale joint nonlinear Diagonal Newton baseline with identical Quad+RFF16+EntitySketch features.

    State footprint (d=8, M=256): 22 + 64 + 164 + 82 + 1024 = 1,356 B <= 2,048 B.
    """

    def __init__(
        self,
        d_raw: int,
        lr: float = 0.5,
        gamma: float = 0.985,
        lam_nl: float = 8.0,
        n_rff_pairs: int = p9.RFF_NUM_PAIRS,
        rff_scale: float = p9.RFF_SCALE,
        ent_buckets: int = p9.ENTITY_BUCKETS,
        ent_gamma: float = p9.ENTITY_GAMMA,
        ent_prior: float = p9.ENTITY_PRIOR_M,
    ) -> None:
        if not (0.0 < gamma <= 1.0) or lr <= 0.0 or lam_nl <= 0.0:
            raise ValueError("invalid OnlineJointNL hyperparameters")
        self.d_raw = d_raw
        self.norm = CausalNormalizer(d_raw)
        self.rff_mat = make_rff_matrix(d_raw, n_rff_pairs, rff_scale)
        self.sketch = CausalEntityHashSketch(d_raw, ent_buckets, ent_gamma, ent_prior)
        self.dim = 1 + 3 * d_raw + 2 * n_rff_pairs
        self.lr = lr
        self.gamma = gamma
        self.lam_nl = lam_nl
        self.w_clip = p6.NEWTON_W_CLIP
        self.l2_pull = 1.0 - p6.NEWTON_L2_RATE * (1.0 - gamma)
        self._packer = struct.Struct(
            f"<2sBBBBIIff{2 * d_raw + self.dim}f{self.dim + 2 * ent_buckets}H"
        )
        self.reset()

    def reset(self) -> None:
        self.norm.reset()
        self.sketch.reset()
        self.w = [0.0] * self.dim
        self.h = [0.0] * self.dim
        self.step_count = 0

    def _phi_and_keys(self, x: tuple[float, ...]) -> tuple[list[float], list[tuple[int, int] | None]]:
        phi_l = self.norm.features(x)
        qf_rf = quad_rff_features(phi_l[1:], self.rff_mat)
        ef, keys = self.sketch.features_and_keys(x)
        return phi_l + qf_rf + ef, keys

    def predict_proba(self, x: tuple[float, ...]) -> float:
        phi, _ = self._phi_and_keys(x)
        w = self.w
        dot = 0.0
        for i in range(self.dim):
            dot += w[i] * phi[i]
        return clip_prob(sigmoid(dot))

    def predict(self, x: tuple[float, ...]) -> int:
        return 1 if self.predict_proba(x) >= 0.5 else 0

    def observe(self, x: tuple[float, ...], y: int) -> None:
        if y not in (0, 1):
            raise ValueError(f"y must be 0 or 1, got {y!r}")
        phi, keys = self._phi_and_keys(x)
        w = self.w
        h = self.h
        dim = self.dim
        dot = 0.0
        for i in range(dim):
            dot += w[i] * phi[i]
        p = sigmoid(dot)
        err = float(y) - p
        wt = p * (1.0 - p)
        g = self.gamma
        lam = self.lam_nl
        lr = self.lr
        wc = self.w_clip
        l2 = self.l2_pull
        for i in range(dim):
            pi = phi[i]
            hi = g * h[i] + wt * pi * pi
            h[i] = hi
            wi = l2 * w[i] + lr * err * pi / (hi + lam)
            if wi > wc:
                wi = wc
            elif wi < -wc:
                wi = -wc
            w[i] = wi
        self.sketch.update(keys, y)
        self.norm.update(x)
        self.step_count += 1

    def dump_state(self) -> bytes:
        h_q = [_quantize_log2_u16(v) for v in self.h]
        sk_q = self.sketch.pack_buckets()
        return self._packer.pack(
            p9.STATE_MAGIC,
            p9.STATE_VERSION,
            TYPE_ONLINE_NL,
            0,
            self.d_raw,
            self.norm.n_seen,
            self.step_count,
            self.sketch.n_base,
            self.sketch.s_base,
            *self.norm.mu,
            *self.norm.var,
            *self.w,
            *h_q,
            *sk_q,
        )

    def restore_state(self, blob: bytes) -> None:
        _validate_g9_header(blob, TYPE_ONLINE_NL)
        if len(blob) != self._packer.size:
            raise ValueError(f"expected {self._packer.size}B, got {len(blob)}B")
        vals = self._packer.unpack(blob)
        flags, d_raw, n_seen, step_count = vals[3], vals[4], vals[5], vals[6]
        n_base, s_base = vals[7], vals[8]
        if flags != 0:
            raise ValueError(f"unknown OnlineJointNL flags: {flags}")
        if d_raw != self.d_raw:
            raise ValueError(f"d_raw mismatch: {d_raw} != {self.d_raw}")
        n_f = 2 * d_raw + self.dim
        floats = vals[9 : 9 + n_f]
        for v in floats:
            if not math.isfinite(v):
                raise ValueError("non-finite float in OnlineJointNL state")
        mu = list(floats[0:d_raw])
        var = list(floats[d_raw : 2 * d_raw])
        w = list(floats[2 * d_raw : 2 * d_raw + self.dim])
        if any(v < 0.0 for v in var):
            raise ValueError("negative normalizer variance")
        wc = self.w_clip + 1e-4
        if any(abs(v) > wc for v in w):
            raise ValueError("weight out of bounds in OnlineJointNL state")
        pos = 9 + n_f
        h_q = vals[pos : pos + self.dim]
        sk_q = vals[pos + self.dim :]
        new_h = [_dequantize_log2_u16(q) for q in h_q]
        # Validate sketch before mutating state
        tmp_sk = CausalEntityHashSketch(self.d_raw, self.sketch.m, self.sketch.gamma, self.sketch.prior_m)
        tmp_sk.restore_buckets(sk_q, n_base, s_base)
        self.norm.n_seen = n_seen
        self.norm.mu = mu
        self.norm.var = var
        self.w = w
        self.h = new_h
        self.sketch = tmp_sk
        self.step_count = step_count


class GatedModRep:
    """Flat 1-level Fixed-Share Modular Multi-Representation Gated Stream (<= 2,048 B hard cap).

    Combines 3 orthogonal representation modules in ONE unified Fixed-Share Bayesian Gate:
      - Module L: Linear Fast (+ CUSUM shadow reset) + Linear Slow + K=4 Episodic Linear Skills (int16)
      - Module C: Continuous Nonlinear (saturating quad + 16 deterministic RFF) Fast & Slow
      - Module E: Causal 2-Hash Entity-Identity Target Sketch (M=256 uint16 buckets) -> Slow Entity Expert

    When `gate_enabled=False`, collapses BIT-FOR-BIT to `DiagNewtonOnline(d_raw, lr=lr_lin, gamma=gamma_lf)`.
    Peak binary state (d=8, K=4, M=256): 1,995 B <= 2,048 B.
    """

    def __init__(
        self,
        d_raw: int,
        lr_nl: float = 1.0,
        gamma_cf: float = 0.80,
        gamma_cs: float = 0.992,
        lam_nl: float = 5.0,
        use_cont: bool = True,
        use_ent: bool = True,
        gate_enabled: bool = True,
        max_skills: int = p9.MODREP_MAX_SKILLS,
        lr_lin: float = p9.MODREP_LR_LIN_FAST,
        gamma_lf: float = p9.MODREP_GAMMA_LIN_FAST,
        gamma_ls: float = p9.MODREP_GAMMA_LIN_SLOW,
        lr_lin_slow: float = p9.MODREP_LR_LIN_SLOW,
        alpha_share: float = p9.MODREP_ALPHA_SHARE,
        n_rff_pairs: int = p9.RFF_NUM_PAIRS,
        rff_scale: float = p9.RFF_SCALE,
        ent_buckets: int = p9.ENTITY_BUCKETS,
        ent_gamma: float = p9.ENTITY_GAMMA,
        ent_prior: float = p9.ENTITY_PRIOR_M,
        archive_period: int = p9.MODREP_ARCHIVE_PERIOD,
    ) -> None:
        if not (0.0 < gamma_lf <= 1.0 and 0.0 < gamma_ls <= 1.0):
            raise ValueError("invalid linear gamma")
        if not (0.0 < gamma_cf <= 1.0 and 0.0 < gamma_cs <= 1.0):
            raise ValueError("invalid nonlinear gamma")
        if lr_nl <= 0.0 or lam_nl <= 0.0 or max_skills < 0 or max_skills > 4:
            raise ValueError("invalid GatedModRep hyperparameters")

        self.d_raw = d_raw
        self.norm = CausalNormalizer(d_raw)
        self.dim_lin = 1 + d_raw
        self.gate_enabled = gate_enabled
        self.use_cont = use_cont and gate_enabled
        self.use_ent = use_ent and gate_enabled
        self.max_skills = max_skills if gate_enabled else 0

        self.lr_lin = lr_lin
        self.gamma_lf = gamma_lf
        self.gamma_ls = gamma_ls
        self.lr_lin_slow = lr_lin_slow
        self.lr_nl = lr_nl
        self.gamma_cf = gamma_cf
        self.gamma_cs = gamma_cs
        self.gamma_es = gamma_cs
        self.lam_lin = p6.NEWTON_LAM
        self.lam_nl = lam_nl
        self.lam_ent = 0.5 * lam_nl
        self.alpha_share = alpha_share
        self.archive_period = archive_period
        self.w_clip = p6.NEWTON_W_CLIP

        self._l2_lf = 1.0 - p6.NEWTON_L2_RATE * (1.0 - gamma_lf)
        self._l2_ls = 1.0 - p6.NEWTON_L2_RATE * (1.0 - gamma_ls)
        self._l2_cf = 1.0 - p6.NEWTON_L2_RATE * (1.0 - gamma_cf)
        self._l2_cs = 1.0 - p6.NEWTON_L2_RATE * (1.0 - gamma_cs)
        self._l2_es = self._l2_cs

        self.rff_mat = make_rff_matrix(d_raw, n_rff_pairs, rff_scale) if self.use_cont else ()
        self.dim_cont = (1 + 2 * d_raw + 2 * n_rff_pairs) if self.use_cont else 0
        self.sketch = (
            CausalEntityHashSketch(d_raw, ent_buckets, ent_gamma, ent_prior)
            if self.use_ent
            else None
        )
        self.dim_ent = (1 + 2 * d_raw) if self.use_ent else 0
        self.n_base_exp = 2 + (2 if self.use_cont else 0) + (1 if self.use_ent else 0)

        # Precompiled struct packers (header 35 B)
        self._pack_off = struct.Struct(f"<2sBBBBBIIHHffff{2 * d_raw + 2 * self.dim_lin}f")
        self._pack_on: dict[int, struct.Struct] = {}
        for n_sk in range(self.max_skills + 1):
            parts = ["<2sBBBBBIIHHffff", f"{2 * d_raw + 6 * self.dim_lin}f"]
            if n_sk > 0:
                parts.append(f"{n_sk * self.dim_lin}h")
                parts.append(f"{n_sk}I")
            if self.use_cont:
                parts.append(f"{2 * self.dim_cont}f")
                parts.append(f"{2 * self.dim_cont}H")
            if self.use_ent:
                parts.append(f"{2 * self.dim_ent}f")
                parts.append(f"{2 * ent_buckets}H")
            parts.append(f"{self.n_base_exp + n_sk}f")
            self._pack_on[n_sk] = struct.Struct("".join(parts))

        self.reset()

    def reset(self) -> None:
        self.norm.reset()
        if self.sketch is not None:
            self.sketch.reset()
        self.w_lf = [0.0] * self.dim_lin
        self.h_lf = [0.0] * self.dim_lin
        self.w_ls = [0.0] * self.dim_lin
        self.h_ls = [0.0] * self.dim_lin
        self.w_sh = [0.0] * self.dim_lin
        self.h_sh = [0.0] * self.dim_lin
        self.skills: list[list[float]] = []
        self.skill_recency: list[int] = []

        self.w_cf = [0.0] * self.dim_cont
        self.h_cf = [0.0] * self.dim_cont
        self.w_cs = [0.0] * self.dim_cont
        self.h_cs = [0.0] * self.dim_cont
        self.w_es = [0.0] * self.dim_ent
        self.h_es = [0.0] * self.dim_ent

        self.weights = [1.0 / self.n_base_exp] * self.n_base_exp
        self.step_count = 0
        self.since_archive = 0
        self.cusum = 0.0
        self.shadow_active = False
        self.shadow_n = 0
        self.shadow_llr = 0.0

        # Non-serialized diagnostic telemetry (re-accumulated per block)
        self.n_shadow_promos = 0
        self.n_archives = 0
        self.last_w_lin = 1.0
        self.last_w_skills = 0.0
        self.last_w_cont = 0.0
        self.last_w_ent = 0.0

    @staticmethod
    def _pred_w(w: list[float], phi: list[float]) -> float:
        dot = 0.0
        for i in range(len(w)):
            dot += w[i] * phi[i]
        return clip_prob(sigmoid(dot))

    def _upd_newton(
        self,
        w: list[float],
        h: list[float],
        phi: list[float],
        y: int,
        lr: float,
        gamma: float,
        lam: float,
        l2_pull: float,
    ) -> None:
        n = len(w)
        dot = 0.0
        for i in range(n):
            dot += w[i] * phi[i]
        p = sigmoid(dot)
        err = float(y) - p
        wt = p * (1.0 - p)
        wc = self.w_clip
        for i in range(n):
            pi = phi[i]
            hi = gamma * h[i] + wt * pi * pi
            h[i] = hi
            wi = l2_pull * w[i] + lr * err * pi / (hi + lam)
            if wi > wc:
                wi = wc
            elif wi < -wc:
                wi = -wc
            w[i] = wi

    def _all_probs(self, x: tuple[float, ...]):
        phi_l = self.norm.features(x)
        if not self.gate_enabled:
            pf = self._pred_w(self.w_lf, phi_l)
            return pf, [pf], phi_l, None, None, None
        probs = [self._pred_w(self.w_lf, phi_l), self._pred_w(self.w_ls, phi_l)]
        phi_c = None
        if self.use_cont:
            phi_c = phi_l + quad_rff_features(phi_l[1:], self.rff_mat)
            probs.append(self._pred_w(self.w_cf, phi_c))
            probs.append(self._pred_w(self.w_cs, phi_c))
        phi_e = None
        ekeys = None
        if self.use_ent:
            ef, ekeys = self.sketch.features_and_keys(x)
            phi_e = phi_l + ef
            probs.append(self._pred_w(self.w_es, phi_e))
        for sk in self.skills:
            probs.append(self._pred_w(sk, phi_l))
        p_mix = 0.0
        weights = self.weights
        for i in range(len(probs)):
            p_mix += weights[i] * probs[i]
        return clip_prob(p_mix), probs, phi_l, phi_c, phi_e, ekeys

    def predict_proba(self, x: tuple[float, ...]) -> float:
        return self._all_probs(x)[0]

    def predict(self, x: tuple[float, ...]) -> int:
        return 1 if self.predict_proba(x) >= 0.5 else 0

    def _archive_snapshot(self, w_snap: list[float]) -> None:
        if self.max_skills <= 0:
            return
        dim = self.dim_lin
        skills = self.skills
        best_i = -1
        best_d2 = 1e18
        sep2 = p9.MODREP_SKILL_SEP * p9.MODREP_SKILL_SEP
        for idx, sk in enumerate(skills):
            d2 = 0.0
            for i in range(dim):
                df = w_snap[i] - sk[i]
                d2 += df * df
            if d2 < best_d2:
                best_d2 = d2
                best_i = idx
        if best_i >= 0 and best_d2 < sep2:
            sk = skills[best_i]
            for i in range(dim):
                sk[i] = 0.5 * sk[i] + 0.5 * w_snap[i]
            self.skill_recency[best_i] = self.step_count
            self.n_archives += 1
            return
        if len(skills) < self.max_skills:
            skills.append(w_snap[:])
            self.skill_recency.append(self.step_count)
            init_w = self.alpha_share / (self.n_base_exp + len(skills))
            sc = 1.0 - init_w
            self.weights = [w * sc for w in self.weights] + [init_w]
            self.n_archives += 1
        else:
            b = self.n_base_exp
            weights = self.weights
            n_sk = len(skills)
            top = 0
            top_w = weights[b]
            for i in range(1, n_sk):
                if weights[b + i] > top_w:
                    top_w = weights[b + i]
                    top = i
            ev = -1
            ev_key = (2.0, 1 << 60)
            for i in range(n_sk):
                if i == top:
                    continue
                key = (weights[b + i], self.skill_recency[i])
                if key < ev_key:
                    ev_key = key
                    ev = i
            skills[ev] = w_snap[:]
            self.skill_recency[ev] = self.step_count
            self.n_archives += 1

    def observe(self, x: tuple[float, ...], y: int) -> None:
        if y not in (0, 1):
            raise ValueError(f"y must be 0 or 1, got {y!r}")
        if not self.gate_enabled:
            # BIT-FOR-BIT identical to DiagNewtonOnline(d_raw, lr=lr_lin, gamma=gamma_lf)
            phi_l = self.norm.features(x)
            self._upd_newton(
                self.w_lf, self.h_lf, phi_l, y, self.lr_lin, self.gamma_lf, self.lam_lin, self._l2_lf
            )
            self.norm.update(x)
            self.step_count += 1
            self.last_w_lin = 1.0
            self.last_w_skills = 0.0
            self.last_w_cont = 0.0
            self.last_w_ent = 0.0
            return

        p_mix, probs, phi_l, phi_c, phi_e, ekeys = self._all_probs(x)
        lls = [logloss(p, y) for p in probs]
        m = len(probs)
        mll = min(lls)
        eta = p9.MODREP_ETA_MIX
        un = [self.weights[i] * math.exp(-eta * (lls[i] - mll)) for i in range(m)]
        tot = sum(un)
        if tot > 0.0:
            inv = 1.0 / tot
            post = [u * inv for u in un]
        else:
            post = [1.0 / m] * m
        a_sw = self.alpha_share
        one_m_a = 1.0 - a_sw
        sh_add = a_sw / m
        new_w = [one_m_a * pv + sh_add for pv in post]
        self.weights = new_w

        # Telemetry decomposition
        self.last_w_lin = new_w[0] + new_w[1]
        pos = 2
        if self.use_cont:
            self.last_w_cont = new_w[pos] + new_w[pos + 1]
            pos += 2
        else:
            self.last_w_cont = 0.0
        if self.use_ent:
            self.last_w_ent = new_w[pos]
            pos += 1
        else:
            self.last_w_ent = 0.0
        self.last_w_skills = sum(new_w[pos:])

        rec_w = p9.MODREP_SKILL_RECENCY_W
        b = self.n_base_exp
        for k in range(len(self.skills)):
            if new_w[b + k] > rec_w:
                self.skill_recency[k] = self.step_count

        # Calibrated-surprise CUSUM shadow reset for linear fast expert
        ll_m = logloss(p_mix, y)
        ent_m, var_m = binary_entropy_and_var(p_mix)
        z_s = (ll_m - ent_m) / math.sqrt(var_m + 0.25)
        c_new = self.cusum + z_s - p9.MODREP_CUSUM_DELTA
        self.cusum = c_new if c_new > 0.0 else 0.0
        if not self.shadow_active and self.cusum >= p9.MODREP_CUSUM_THRESH:
            self.shadow_active = True
            self.w_sh = self.w_ls[:]
            self.h_sh = [0.0] * self.dim_lin
            self.shadow_n = 0
            self.shadow_llr = 0.0
        if self.shadow_active:
            psh = self._pred_w(self.w_sh, phi_l)
            ll_sh = logloss(psh, y)
            s_llr = self.shadow_llr + (lls[0] - ll_sh - p9.MODREP_SHADOW_MARGIN)
            self.shadow_llr = s_llr if s_llr > 0.0 else 0.0
            self._upd_newton(
                self.w_sh, self.h_sh, phi_l, y, self.lr_lin, self.gamma_lf, self.lam_lin, self._l2_lf
            )
            self.shadow_n += 1
            if self.shadow_n >= p9.MODREP_SHADOW_MIN_N and self.shadow_llr >= p9.MODREP_SHADOW_THETA:
                if self.since_archive >= p9.MODREP_MIN_DWELL and self.weights[0] >= 0.25:
                    self._archive_snapshot(self.w_lf)
                    self.since_archive = 0
                self.w_lf = self.w_sh[:]
                self.h_lf = self.h_sh[:]
                self.shadow_active = False
                self.cusum = 0.0
                self.shadow_n = 0
                self.shadow_llr = 0.0
                self.n_shadow_promos += 1
            elif self.shadow_n > p9.MODREP_SHADOW_MAX_N:
                self.shadow_active = False
                self.cusum = 0.0
                self.shadow_n = 0
                self.shadow_llr = 0.0

        # Update modular experts
        self._upd_newton(
            self.w_lf, self.h_lf, phi_l, y, self.lr_lin, self.gamma_lf, self.lam_lin, self._l2_lf
        )
        self._upd_newton(
            self.w_ls, self.h_ls, phi_l, y, self.lr_lin_slow, self.gamma_ls, self.lam_lin, self._l2_ls
        )
        if self.use_cont:
            self._upd_newton(
                self.w_cf, self.h_cf, phi_c, y, self.lr_nl * 1.2, self.gamma_cf, self.lam_nl, self._l2_cf
            )
            self._upd_newton(
                self.w_cs, self.h_cs, phi_c, y, self.lr_nl * 0.8, self.gamma_cs, self.lam_nl, self._l2_cs
            )
        if self.use_ent:
            self._upd_newton(
                self.w_es, self.h_es, phi_e, y, self.lr_nl * 0.8, self.gamma_es, self.lam_ent, self._l2_es
            )
            self.sketch.update(ekeys, y)

        self.step_count += 1
        self.since_archive += 1
        if self.archive_period > 0 and self.since_archive >= self.archive_period:
            dim = self.dim_lin
            w_bar = [0.0] * dim
            lin_vecs = [self.w_lf, self.w_ls] + self.skills
            lin_ws = [self.weights[0], self.weights[1]] + self.weights[self.n_base_exp :]
            tot_lw = sum(lin_ws)
            if tot_lw > 1e-9:
                inv_lw = 1.0 / tot_lw
                for wt_c, vec in zip(lin_ws, lin_vecs):
                    f = wt_c * inv_lw
                    for i in range(dim):
                        w_bar[i] += f * vec[i]
                self._archive_snapshot(w_bar)
            self.since_archive = 0
        self.norm.update(x)

    def dump_state(self) -> bytes:
        flags = (
            (1 if self.gate_enabled else 0)
            | (2 if self.shadow_active else 0)
            | (4 if self.use_cont else 0)
            | (8 if self.use_ent else 0)
        )
        n_base = self.sketch.n_base if self.sketch is not None else 0.0
        s_base = self.sketch.s_base if self.sketch is not None else 0.0
        if not self.gate_enabled:
            return self._pack_off.pack(
                p9.STATE_MAGIC,
                p9.STATE_VERSION,
                TYPE_GATED_MODREP,
                flags,
                self.d_raw,
                0,
                self.norm.n_seen,
                self.step_count,
                min(65535, self.since_archive),
                min(65535, self.shadow_n),
                0.0,
                0.0,
                0.0,
                0.0,
                *self.norm.mu,
                *self.norm.var,
                *self.w_lf,
                *self.h_lf,
            )

        n_sk = len(self.skills)
        args: list[Any] = [
            p9.STATE_MAGIC,
            p9.STATE_VERSION,
            TYPE_GATED_MODREP,
            flags,
            self.d_raw,
            n_sk,
            self.norm.n_seen,
            self.step_count,
            min(65535, self.since_archive),
            min(65535, self.shadow_n),
            self.cusum,
            self.shadow_llr,
            n_base,
            s_base,
        ]
        args.extend(self.norm.mu)
        args.extend(self.norm.var)
        args.extend(self.w_lf)
        args.extend(self.h_lf)
        args.extend(self.w_ls)
        args.extend(self.h_ls)
        args.extend(self.w_sh)
        args.extend(self.h_sh)
        if n_sk > 0:
            sc_sk = p9.SKILL_QUANT_SCALE
            for sk in self.skills:
                for v in sk:
                    args.append(_quantize_i16(v, sc_sk))
            args.extend(self.skill_recency)
        if self.use_cont:
            args.extend(self.w_cf)
            args.extend(self.w_cs)
            for v in self.h_cf:
                args.append(_quantize_log2_u16(v))
            for v in self.h_cs:
                args.append(_quantize_log2_u16(v))
        if self.use_ent:
            args.extend(self.w_es)
            args.extend(self.h_es)
            args.extend(self.sketch.pack_buckets())
        args.extend(self.weights)
        return self._pack_on[n_sk].pack(*args)

    def restore_state(self, blob: bytes) -> None:
        _validate_g9_header(blob, TYPE_GATED_MODREP)
        if len(blob) < _HDR_MODREP.size:
            raise ValueError("GatedModRep state truncated before header")
        (
            _,
            _,
            _,
            flags,
            d_raw,
            n_sk,
            n_seen,
            step_count,
            since_arch,
            shadow_n,
            cusum,
            shadow_llr,
            n_base,
            s_base,
        ) = _HDR_MODREP.unpack_from(blob, 0)

        if flags & ~15:
            raise ValueError(f"unknown GatedModRep flags: {flags}")
        gate_on = bool(flags & 1)
        shadow_on = bool(flags & 2)
        cont_on = bool(flags & 4)
        ent_on = bool(flags & 8)
        if gate_on != self.gate_enabled:
            raise ValueError(f"gate_enabled mismatch: {gate_on} != {self.gate_enabled}")
        if cont_on != self.use_cont or ent_on != self.use_ent:
            raise ValueError("module flag mismatch in GatedModRep state")
        if d_raw != self.d_raw:
            raise ValueError(f"d_raw mismatch: {d_raw} != {self.d_raw}")
        for v in (cusum, shadow_llr, n_base, s_base):
            if not math.isfinite(v):
                raise ValueError("non-finite scalar in GatedModRep header")
        if cusum < 0.0 or shadow_llr < 0.0:
            raise ValueError("negative CUSUM or shadow_llr")

        if not gate_on:
            if n_sk != 0 or shadow_on or cont_on or ent_on:
                raise ValueError("invalid flags/skills for gate_enabled=False")
            if len(blob) != self._pack_off.size:
                raise ValueError(f"expected {self._pack_off.size}B, got {len(blob)}B")
            vals = self._pack_off.unpack(blob)
            floats = vals[14:]
            for v in floats:
                if not math.isfinite(v):
                    raise ValueError("non-finite float in GatedModRep(off) state")
            mu = list(floats[0:d_raw])
            var = list(floats[d_raw : 2 * d_raw])
            wf = list(floats[2 * d_raw : 2 * d_raw + self.dim_lin])
            hf = list(floats[2 * d_raw + self.dim_lin : 2 * d_raw + 2 * self.dim_lin])
            if any(v < 0.0 for v in var) or any(v < 0.0 for v in hf):
                raise ValueError("negative variance or curvature")
            wc = self.w_clip + 1e-4
            if any(abs(v) > wc for v in wf):
                raise ValueError("weight out of bounds")
            self.reset()
            self.norm.n_seen = n_seen
            self.norm.mu = mu
            self.norm.var = var
            self.w_lf = wf
            self.h_lf = hf
            self.step_count = step_count
            self.since_archive = since_arch
            self.shadow_n = shadow_n
            return

        if n_sk > self.max_skills:
            raise ValueError(f"n_skills {n_sk} exceeds max_skills {self.max_skills}")
        packer = self._pack_on[n_sk]
        if len(blob) != packer.size:
            raise ValueError(f"expected {packer.size}B, got {len(blob)}B")
        vals = packer.unpack(blob)
        pos = 14
        wc = self.w_clip + 1e-4

        def take_f(k: int) -> list[float]:
            nonlocal pos
            out = list(vals[pos : pos + k])
            pos += k
            for v in out:
                if not math.isfinite(v):
                    raise ValueError("non-finite float in GatedModRep state")
            return out

        mu = take_f(d_raw)
        var = take_f(d_raw)
        wlf = take_f(self.dim_lin)
        hlf = take_f(self.dim_lin)
        wls = take_f(self.dim_lin)
        hls = take_f(self.dim_lin)
        wsh = take_f(self.dim_lin)
        hsh = take_f(self.dim_lin)
        if any(v < 0.0 for v in var) or any(v < 0.0 for v in hlf) or any(v < 0.0 for v in hls) or any(v < 0.0 for v in hsh):
            raise ValueError("negative variance or linear curvature")
        for vec in (wlf, wls, wsh):
            if any(abs(v) > wc for v in vec):
                raise ValueError("linear weight out of bounds")

        skills: list[list[float]] = []
        recency: list[int] = []
        if n_sk > 0:
            inv_sk = 1.0 / p9.SKILL_QUANT_SCALE
            for _ in range(n_sk):
                sk_vec = [q * inv_sk for q in vals[pos : pos + self.dim_lin]]
                pos += self.dim_lin
                if any(abs(v) > wc for v in sk_vec):
                    raise ValueError("quantized skill weight out of bounds")
                skills.append(sk_vec)
            recency = list(vals[pos : pos + n_sk])
            pos += n_sk
            if any(r > step_count for r in recency):
                raise ValueError("skill recency exceeds step_count")

        wcf: list[float] = []
        wcs: list[float] = []
        hcf: list[float] = []
        hcs: list[float] = []
        if self.use_cont:
            wcf = take_f(self.dim_cont)
            wcs = take_f(self.dim_cont)
            if any(abs(v) > wc for v in wcf) or any(abs(v) > wc for v in wcs):
                raise ValueError("cont nonlinear weight out of bounds")
            hcf = [_dequantize_log2_u16(q) for q in vals[pos : pos + self.dim_cont]]
            pos += self.dim_cont
            hcs = [_dequantize_log2_u16(q) for q in vals[pos : pos + self.dim_cont]]
            pos += self.dim_cont

        wes: list[float] = []
        hes: list[float] = []
        tmp_sk = None
        if self.use_ent:
            wes = take_f(self.dim_ent)
            hes = take_f(self.dim_ent)
            if any(abs(v) > wc for v in wes) or any(v < 0.0 for v in hes):
                raise ValueError("entity expert weight/curvature out of bounds")
            n_bvals = 2 * self.sketch.m
            sk_vals = vals[pos : pos + n_bvals]
            pos += n_bvals
            tmp_sk = CausalEntityHashSketch(self.d_raw, self.sketch.m, self.sketch.gamma, self.sketch.prior_m)
            tmp_sk.restore_buckets(sk_vals, n_base, s_base)

        weights = take_f(self.n_base_exp + n_sk)
        if any(v < 0.0 for v in weights) or abs(sum(weights) - 1.0) > 1e-4:
            raise ValueError(f"invalid Fixed-Share simplex weights: {weights}")

        self.reset()
        self.norm.n_seen = n_seen
        self.norm.mu = mu
        self.norm.var = var
        self.w_lf = wlf
        self.h_lf = hlf
        self.w_ls = wls
        self.h_ls = hls
        self.w_sh = wsh
        self.h_sh = hsh
        self.skills = skills
        self.skill_recency = recency
        if self.use_cont:
            self.w_cf = wcf
            self.w_cs = wcs
            self.h_cf = hcf
            self.h_cs = hcs
        if self.use_ent:
            self.w_es = wes
            self.h_es = hes
            self.sketch = tmp_sk
        self.weights = weights
        self.step_count = step_count
        self.since_archive = since_arch
        self.shadow_active = shadow_on
        self.shadow_n = shadow_n
        self.cusum = cusum
        self.shadow_llr = shadow_llr


def estimate_e009_ops(
    model_name: str,
    d_raw: int,
    n_skills: int = 0,
    shadow_active: bool = False,
) -> int:
    """Deterministic analytical scalar-op estimate per step for E009 compute transparency."""
    dim_l = d_raw + 1
    dim_c = 1 + 2 * d_raw + 2 * p9.RFF_NUM_PAIRS
    dim_e = 1 + 2 * d_raw
    dim_j = 1 + 3 * d_raw + 2 * p9.RFF_NUM_PAIRS
    norm_ops = 8 * d_raw
    rff_ops = 2 * p9.RFF_NUM_PAIRS * (d_raw + 4) + 5 * d_raw
    sk_ops = 14 * d_raw
    if model_name == "majority":
        return 4
    if model_name == "persistence":
        return 6
    if model_name in ("online_linear_shared", "gated_off"):
        return norm_ops + 12 * dim_l
    if model_name == "gated_linear":
        return norm_ops + 24 * dim_l + 4 * n_skills * dim_l + (12 * dim_l if shadow_active else 0) + 28
    if model_name in ("online_nl_shared", "online_nl_per_stream"):
        return norm_ops + rff_ops + sk_ops + 12 * dim_j
    if model_name == "gated_nocont":
        return norm_ops + sk_ops + 24 * dim_l + 12 * dim_e + 4 * n_skills * dim_l + (12 * dim_l if shadow_active else 0) + 32
    if model_name == "gated_noent":
        return norm_ops + rff_ops + 24 * dim_l + 24 * dim_c + 4 * n_skills * dim_l + (12 * dim_l if shadow_active else 0) + 32
    if model_name in ("gated_nosk", "gated_modrep"):
        return norm_ops + rff_ops + sk_ops + 24 * dim_l + 24 * dim_c + 12 * dim_e + 4 * n_skills * dim_l + (12 * dim_l if shadow_active else 0) + 36
    return 0


def run_e009_blocks(
    model: Any,
    model_name: str,
    dataset_name: str,
    rows: tuple[tuple[tuple[float, ...], int], ...],
    start_row_offset: int,
    block_size: int,
    check_state_every_step: bool = True,
) -> list[dict[str, object]]:
    """Evaluate one strictly causal online model across consecutive TEST blocks with <= 2 KB check."""
    d_raw = p9.DATASET_MAP[dataset_name].d_raw
    n_blks = len(rows) // block_size
    out: list[dict[str, object]] = []
    prev_p = getattr(model, "n_shadow_promos", 0)
    prev_a = getattr(model, "n_archives", 0)
    is_modrep = isinstance(model, GatedModRep)
    is_glin = isinstance(model, GatedStream)

    for bi in range(n_blks):
        b_start = bi * block_size
        b_end = b_start + block_size
        correct = 0
        tot_ll = 0.0
        tot_brier = 0.0
        peak_b = 0
        ops_total = 0
        sum_w_lin = sum_w_sk = sum_w_cont = sum_w_ent = 0.0

        for t in range(b_start, b_end):
            x, y = rows[t]
            p = model.predict_proba(x)
            if (1 if p >= 0.5 else 0) == y:
                correct += 1
            tot_ll += logloss(p, y)
            diff = p - float(y)
            tot_brier += diff * diff
            n_sk = len(getattr(model, "skills", ()))
            sh_on = bool(getattr(model, "shadow_active", False))
            ops_total += estimate_e009_ops(model_name, d_raw, n_sk, sh_on)
            model.observe(x, y)

            if is_modrep:
                sum_w_lin += model.last_w_lin
                sum_w_sk += model.last_w_skills
                sum_w_cont += model.last_w_cont
                sum_w_ent += model.last_w_ent
            elif is_glin:
                sum_w_lin += model.last_w_fast + model.last_w_slow
                sum_w_sk += model.last_w_skills
            else:
                sum_w_lin += 1.0

            if check_state_every_step:
                sz = len(model.dump_state())
                if sz > p9.STATE_CAP_BYTES:
                    raise RuntimeError(f"{model_name} on {dataset_name} exceeded {p9.STATE_CAP_BYTES}B: {sz}B")
                if sz > peak_b:
                    peak_b = sz

        if not check_state_every_step:
            peak_b = len(model.dump_state())
            if peak_b > p9.STATE_CAP_BYTES:
                raise RuntimeError(f"{model_name} on {dataset_name} exceeded {p9.STATE_CAP_BYTES}B: {peak_b}B")

        cur_p = getattr(model, "n_shadow_promos", 0)
        cur_a = getattr(model, "n_archives", 0)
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
                "peak_B": peak_b,
                "shadow_promos": cur_p - prev_p,
                "archives": cur_a - prev_a,
                "w_lin": sum_w_lin / block_size,
                "w_skills": sum_w_sk / block_size,
                "w_cont": sum_w_cont / block_size,
                "w_ent": sum_w_ent / block_size,
                "ops_total": ops_total,
            }
        )
        prev_p = cur_p
        prev_a = cur_a
    return out
