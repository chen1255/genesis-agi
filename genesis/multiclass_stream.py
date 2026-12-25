"""E010 Real-World Multi-Class Modular Multi-Representation Softmax Gating & 8 KB Binary Codec.

Strictly Python 3.12 standard library only.
Implements:
  - SHA-256-verified multi-class real stream loader (covtype C=7, rialto C=10)
  - SoftmaxDiagNewton: native C-class coupled diagonal-Newton softmax learner
  - MultiClassEntitySketch: domain-agnostic M=64 multi-class 2-hash conservative log-likelihood sketch
  - MultiClassOnlineJointNL: single-timescale joint RFF12 + EntitySketch strong baseline
  - MultiClassGatedModRep: flat 1-level Fixed-Share multi-class modular representation gate
    [Linear Fast/Slow + Multi-Class Calibrated-Surprise CUSUM Shadow + K=2 Skills,
     ContNL RFF12 Fast/Slow, EntitySketch Slow] within strict 8,192 B (8 KB) cap.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import math
import struct
from operator import mul
from pathlib import Path
from typing import Any

from genesis import protocol10 as p10
from genesis.modrep_stream import make_rff_matrix, splitmix64
from genesis.realstream import CausalNormalizer

_REPO_ROOT = Path(__file__).resolve().parent.parent

TYPE_MC_MAJ = 1
TYPE_MC_PER = 2
TYPE_MC_SOFTMAX = 3
TYPE_MC_ONLINE_NL = 4
TYPE_MC_GATED_MODREP = 5

_HDR_SIMPLE = struct.Struct("<2sBB")
_HDR_MC_BASE = struct.Struct("<2sBBBB")                  # magic, ver, type, flags, n_classes
_HDR_MC_SOFTMAX = struct.Struct("<2sBBBBBBII")           # 2+6+8 = 16 B (flags, C, d_raw, pad, n_seen, steps)
_HDR_MC_ONL = struct.Struct("<2sBBBBBBIIf")              # 2+6+8+4 = 20 B (+ base_n)
_HDR_MC_MODREP = struct.Struct("<2sBBBBBBIIHHfff")       # 2+6+8+4+12 = 32 B

# Precomputed exact LUT for uint8 log2 decoding: (2**(q/16) - 1)
_U8_LOG2_LUT: tuple[float, ...] = tuple(
    0.0 if q == 0 else (2.0 ** (q / p10.LOG2_U8_SCALE)) - 1.0 for q in range(256)
)


def _q_i16_w(v: float) -> int:
    q = int(round(v * p10.WEIGHT_QUANT_SCALE))
    if q > 32767:
        return 32767
    if q < -32768:
        return -32768
    return q


def _q_log2_u8(v: float) -> int:
    if v <= 0.0:
        return 0
    q = int(round(math.log2(1.0 + v) * p10.LOG2_U8_SCALE))
    if q > 255:
        return 255
    return q


def softmax_clip(logits: list[float]) -> list[float]:
    m = max(logits)
    exp = math.exp
    lc = p10.LOGIT_CLIP
    ex = [exp(lc if (z - m) > lc else (-lc if (z - m) < -lc else (z - m))) for z in logits]
    inv = 1.0 / sum(ex)
    eps = p10.PROB_EPS
    hi = 1.0 - eps
    out = [eps if (e * inv) < eps else (hi if (e * inv) > hi else (e * inv)) for e in ex]
    inv2 = 1.0 / sum(out)
    return [v * inv2 for v in out]


def mc_logloss(probs: list[float], y: int) -> float:
    p = probs[y]
    return -math.log(p if p > p10.PROB_EPS else p10.PROB_EPS)


def mc_brier(probs: list[float], y: int) -> float:
    s = 0.0
    for k, pk in enumerate(probs):
        d = pk - (1.0 if k == y else 0.0)
        s += d * d
    return s


def mc_entropy_and_var(probs: list[float]) -> tuple[float, float]:
    log = math.log
    eps = p10.PROB_EPS
    nls = [-log(p if p > eps else eps) for p in probs]
    ent = 0.0
    for p, nl in zip(probs, nls):
        ent += p * nl
    var = 0.0
    for p, nl in zip(probs, nls):
        df = nl - ent
        var += p * df * df
    return ent, var


def load_e010_dataset(
    name: str,
    root: Path | None = None,
) -> tuple[tuple[tuple[float, ...], int], ...]:
    """Load pinned E010 multi-class dataset after verifying both .gz and raw SHA-256."""
    if name not in p10.DATASET_MAP:
        raise ValueError(f"unknown E010 dataset: {name!r}")
    spec = p10.DATASET_MAP[name]
    base = _REPO_ROOT if root is None else Path(root)
    gz_bytes = (base / spec.rel_path).read_bytes()
    if len(gz_bytes) != spec.gz_bytes:
        raise ValueError(f"{name} gz size mismatch: {len(gz_bytes)} != {spec.gz_bytes}")
    gz_sha = hashlib.sha256(gz_bytes).hexdigest()
    if gz_sha != spec.gz_sha256:
        raise ValueError(f"{name} gz sha256 mismatch: {gz_sha} != {spec.gz_sha256}")
    raw = gzip.decompress(gz_bytes)
    if len(raw) != spec.raw_bytes:
        raise ValueError(f"{name} raw size mismatch: {len(raw)} != {spec.raw_bytes}")
    raw_sha = hashlib.sha256(raw).hexdigest()
    if raw_sha != spec.raw_sha256:
        raise ValueError(f"{name} raw sha256 mismatch: {raw_sha} != {spec.raw_sha256}")

    reader = csv.reader(io.StringIO(raw.decode("utf-8")))
    _hdr = next(reader)
    rows: list[tuple[tuple[float, ...], int]] = []
    ncols = spec.d_raw + 1
    c = spec.n_classes
    for idx, row in enumerate(reader):
        if len(row) != ncols:
            raise ValueError(f"{name} row {idx} has {len(row)} cols != {ncols}")
        xs = tuple(float(v) for v in row[:-1])
        for v in xs:
            if not math.isfinite(v):
                raise ValueError(f"{name} row {idx} non-finite feature {v!r}")
        y = int(row[-1])
        if not (0 <= y < c):
            raise ValueError(f"{name} row {idx} invalid class {y!r} not in 0..{c-1}")
        rows.append((xs, y))
    if len(rows) != spec.total_rows:
        raise ValueError(f"{name} row count {len(rows)} != {spec.total_rows}")
    return tuple(rows)


def get_e010_split(
    rows: tuple[tuple[tuple[float, ...], int], ...],
    name: str,
    split: str,
) -> tuple[tuple[tuple[float, ...], int], ...]:
    spec = p10.DATASET_MAP[name]
    if split == "sandbox":
        return rows[spec.sandbox_start : spec.sandbox_end]
    if split == "dev":
        return rows[spec.dev_start : spec.dev_end]
    if split == "test":
        return rows[spec.test_start : spec.test_end]
    raise ValueError(f"unknown split: {split!r}")


def _validate_ga_header(blob: bytes, expected_type: int) -> None:
    if not isinstance(blob, (bytes, bytearray)):
        raise ValueError("state blob must be bytes")
    if len(blob) > p10.STATE_CAP_BYTES:
        raise ValueError(f"state blob {len(blob)}B exceeds {p10.STATE_CAP_BYTES}B cap")
    if len(blob) < _HDR_SIMPLE.size:
        raise ValueError("state blob truncated before header")
    magic, ver, mtype = _HDR_SIMPLE.unpack_from(blob, 0)
    if magic != p10.STATE_MAGIC:
        raise ValueError(f"invalid E010 state magic: {magic!r}")
    if ver != p10.STATE_VERSION:
        raise ValueError(f"unsupported E010 state version: {ver}")
    if mtype != expected_type:
        raise ValueError(f"E010 model type mismatch: got {mtype}, expected {expected_type}")


class MultiClassMajorityModel:
    """Cumulative Laplace-smoothed multi-class prior baseline."""

    def __init__(self, n_classes: int, d_raw: int = 1) -> None:
        self.c = n_classes
        self.d_raw = d_raw
        self._packer = struct.Struct(f"<2sBBBBI{n_classes}I")
        self.reset()

    def reset(self) -> None:
        self.n = 0
        self.counts = [0] * self.c

    def predict_proba(self, x: tuple[float, ...]) -> list[float]:
        inv = 1.0 / (self.n + self.c)
        return [(v + 1.0) * inv for v in self.counts]

    def predict(self, x: tuple[float, ...]) -> int:
        probs = self.predict_proba(x)
        return max(range(self.c), key=lambda k: probs[k])

    def observe(self, x: tuple[float, ...], y: int) -> None:
        self.predict_and_observe(x, y)

    def predict_and_observe(self, x: tuple[float, ...], y: int) -> list[float]:
        if not (0 <= y < self.c):
            raise ValueError(f"invalid class {y}")
        probs = self.predict_proba(x)
        self.counts[y] += 1
        self.n += 1
        return probs

    def state_size_bytes(self) -> int:
        return self._packer.size

    def dump_state(self) -> bytes:
        return self._packer.pack(p10.STATE_MAGIC, p10.STATE_VERSION, TYPE_MC_MAJ, 0, self.c, self.n, *self.counts)

    def restore_state(self, blob: bytes) -> None:
        _validate_ga_header(blob, TYPE_MC_MAJ)
        if len(blob) != self._packer.size:
            raise ValueError(f"expected {self._packer.size}B, got {len(blob)}B")
        vals = self._packer.unpack(blob)
        flags, c, n = vals[3], vals[4], vals[5]
        cnts = list(vals[6:])
        if flags != 0 or c != self.c or sum(cnts) != n:
            raise ValueError("inconsistent MultiClassMajorityModel state")
        self.n = n
        self.counts = cnts


class MultiClassPersistenceModel:
    """Laplace-smoothed C x C lag-1 Markov persistence baseline."""

    def __init__(self, n_classes: int, d_raw: int = 1) -> None:
        self.c = n_classes
        self.d_raw = d_raw
        self._packer = struct.Struct(f"<2sBBBBb{n_classes * n_classes}I")
        self.reset()

    def reset(self) -> None:
        self.last_y = -1
        self.trans = [[0] * self.c for _ in range(self.c)]
        self.row_n = [0] * self.c

    def predict_proba(self, x: tuple[float, ...]) -> list[float]:
        if self.last_y < 0:
            inv = 1.0 / self.c
            return [inv] * self.c
        inv = 1.0 / (self.row_n[self.last_y] + self.c)
        return [(v + 1.0) * inv for v in self.trans[self.last_y]]

    def predict(self, x: tuple[float, ...]) -> int:
        probs = self.predict_proba(x)
        return max(range(self.c), key=lambda k: probs[k])

    def observe(self, x: tuple[float, ...], y: int) -> None:
        self.predict_and_observe(x, y)

    def predict_and_observe(self, x: tuple[float, ...], y: int) -> list[float]:
        if not (0 <= y < self.c):
            raise ValueError(f"invalid class {y}")
        probs = self.predict_proba(x)
        if self.last_y >= 0:
            self.trans[self.last_y][y] += 1
            self.row_n[self.last_y] += 1
        self.last_y = y
        return probs

    def state_size_bytes(self) -> int:
        return self._packer.size

    def dump_state(self) -> bytes:
        flat = [v for row in self.trans for v in row]
        return self._packer.pack(
            p10.STATE_MAGIC, p10.STATE_VERSION, TYPE_MC_PER, 0, self.c, self.last_y, *flat
        )

    def restore_state(self, blob: bytes) -> None:
        _validate_ga_header(blob, TYPE_MC_PER)
        if len(blob) != self._packer.size:
            raise ValueError(f"expected {self._packer.size}B, got {len(blob)}B")
        vals = self._packer.unpack(blob)
        flags, c, last_y = vals[3], vals[4], vals[5]
        flat = vals[6:]
        if flags != 0 or c != self.c or not (-1 <= last_y < c):
            raise ValueError("invalid MultiClassPersistenceModel header")
        if last_y == -1 and any(v != 0 for v in flat):
            raise ValueError("inconsistent last_y=-1 state")
        self.last_y = last_y
        self.trans = [list(flat[k * c : (k + 1) * c]) for k in range(c)]
        self.row_n = [sum(row) for row in self.trans]


class SoftmaxDiagNewton:
    """Single-timescale multi-class discounted Diagonal Newton softmax classifier."""

    def __init__(
        self,
        n_classes: int,
        d_raw: int,
        lr: float = 1.0,
        gamma: float = 0.99,
        lam: float = p10.NEWTON_LAM_LIN,
    ) -> None:
        if n_classes < 2 or not (0.0 < gamma <= 1.0) or lr <= 0.0 or lam <= 0.0:
            raise ValueError("invalid SoftmaxDiagNewton hyperparameters")
        self.c = n_classes
        self.d_raw = d_raw
        self.norm = CausalNormalizer(d_raw)
        self.dim = 1 + d_raw
        self.lr = lr
        self.gamma = gamma
        self.lam = lam
        self.w_clip = p10.WEIGHT_CLIP
        self.l2_pull = 1.0 - p10.NEWTON_L2_RATE * (1.0 - gamma)
        n_w = n_classes * self.dim
        self._packer = struct.Struct(f"<2sBBBBBBII{2 * d_raw}f{n_w}h{n_w}B")
        self.reset()

    def reset(self) -> None:
        self.norm.reset()
        self.W = [[0.0] * self.dim for _ in range(self.c)]
        self.H = [[0.0] * self.dim for _ in range(self.c)]
        self.step_count = 0

    def predict_proba(self, x: tuple[float, ...]) -> list[float]:
        phi = self.norm.features(x)
        logits = [sum(map(mul, wk, phi)) for wk in self.W]
        return softmax_clip(logits)

    def predict(self, x: tuple[float, ...]) -> int:
        probs = self.predict_proba(x)
        return max(range(self.c), key=lambda k: probs[k])

    def observe(self, x: tuple[float, ...], y: int) -> None:
        self.predict_and_observe(x, y)

    def predict_and_observe(self, x: tuple[float, ...], y: int) -> list[float]:
        if not (0 <= y < self.c):
            raise ValueError(f"invalid class {y}")
        phi = self.norm.features(x)
        logits = [sum(map(mul, wk, phi)) for wk in self.W]
        probs = softmax_clip(logits)
        g = self.gamma
        lam = self.lam
        lr = self.lr
        wc = self.w_clip
        l2 = self.l2_pull
        dim = self.dim
        phi_sq = [pi * pi for pi in phi]
        for k in range(self.c):
            pk = probs[k]
            err = (1.0 if k == y else 0.0) - pk
            wt = pk * (1.0 - pk)
            wk = self.W[k]
            hk = self.H[k]
            lr_err = lr * err
            for i in range(dim):
                hi = g * hk[i] + wt * phi_sq[i]
                hk[i] = hi
                wi = l2 * wk[i] + lr_err * phi[i] / (hi + lam)
                if wi > wc:
                    wi = wc
                elif wi < -wc:
                    wi = -wc
                wk[i] = wi
        self.norm.update(x)
        self.step_count += 1
        return probs

    def state_size_bytes(self) -> int:
        return self._packer.size

    def dump_state(self) -> bytes:
        wq = [_q_i16_w(v) for row in self.W for v in row]
        hq = [_q_log2_u8(v) for row in self.H for v in row]
        return self._packer.pack(
            p10.STATE_MAGIC,
            p10.STATE_VERSION,
            TYPE_MC_SOFTMAX,
            0,
            self.c,
            self.d_raw,
            0,
            self.norm.n_seen,
            self.step_count,
            *self.norm.mu,
            *self.norm.var,
            *wq,
            *hq,
        )

    def restore_state(self, blob: bytes) -> None:
        _validate_ga_header(blob, TYPE_MC_SOFTMAX)
        if len(blob) != self._packer.size:
            raise ValueError(f"expected {self._packer.size}B, got {len(blob)}B")
        vals = self._packer.unpack(blob)
        flags, c, d_raw, pad, n_seen, step_count = vals[3], vals[4], vals[5], vals[6], vals[7], vals[8]
        if flags != 0 or pad != 0 or c != self.c or d_raw != self.d_raw:
            raise ValueError("SoftmaxDiagNewton header mismatch")
        pos = 9
        mu = list(vals[pos : pos + d_raw])
        pos += d_raw
        var = list(vals[pos : pos + d_raw])
        pos += d_raw
        for v in mu + var:
            if not math.isfinite(v):
                raise ValueError("non-finite normalizer value")
        if any(v < 0.0 for v in var):
            raise ValueError("negative normalizer variance")
        n_w = c * self.dim
        inv_w = 1.0 / p10.WEIGHT_QUANT_SCALE
        wc = self.w_clip + 1e-3
        wq = vals[pos : pos + n_w]
        pos += n_w
        hq = vals[pos : pos + n_w]
        W = []
        H = []
        for k in range(c):
            row_w = [q * inv_w for q in wq[k * self.dim : (k + 1) * self.dim]]
            if any(abs(v) > wc for v in row_w):
                raise ValueError("weight out of bounds in SoftmaxDiagNewton state")
            W.append(row_w)
            H.append([_U8_LOG2_LUT[q] for q in hq[k * self.dim : (k + 1) * self.dim]])
        self.norm.n_seen = n_seen
        self.norm.mu = mu
        self.norm.var = var
        self.W = W
        self.H = H
        self.step_count = step_count


class MultiClassEntitySketch:
    """Domain-agnostic causal M=64 multi-class 2-hash conservative empirical-Bayes sketch.

    Stores M discounted bucket totals bn[b] and class counts bc[b][k] packed as uint8 log2 values
    (total M*(C+1) bytes: 512 B for C=7, 704 B for C=10).
    Outputs C centered conservative class log-likelihood ratios per step strictly causally.
    """

    def __init__(
        self,
        n_classes: int,
        d_raw: int,
        m_buckets: int = p10.ENTITY_BUCKETS,
        gamma: float = p10.ENTITY_GAMMA,
        prior_m: float = p10.ENTITY_PRIOR_M,
    ) -> None:
        if m_buckets <= 0 or (m_buckets & (m_buckets - 1)) != 0:
            raise ValueError("m_buckets must be power of 2")
        self.c = n_classes
        self.d_raw = d_raw
        self.m = m_buckets
        self.mask = m_buckets - 1
        self.gamma = gamma
        self.prior_m = prior_m
        self.reset()

    def reset(self) -> None:
        self.base_n = 0.0
        self.base = [0.0] * self.c
        self.bn = [0.0] * self.m
        self.bc = [[0.0] * self.c for _ in range(self.m)]

    def keys_for(self, x_raw: tuple[float, ...]) -> list[tuple[int, int] | None]:
        mask = self.mask
        tol = p10.ENTITY_INT_TOL
        imax = p10.ENTITY_INT_MAX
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

    def class_scores_and_keys(
        self, x_raw: tuple[float, ...]
    ) -> tuple[list[float], list[tuple[int, int] | None]]:
        c = self.c
        inv0 = 1.0 / (self.base_n + c)
        p0 = [(self.base[k] + 1.0) * inv0 for k in range(c)]
        log = math.log
        eps = p10.PROB_EPS
        log_p0 = [log(v if v > eps else eps) for v in p0]
        pm = self.prior_m
        pm_p0 = [pm * v for v in p0]
        keys = self.keys_for(x_raw)
        scores = [0.0] * c
        n_act = 0
        bn = self.bn
        bc = self.bc
        for pair in keys:
            if pair is None:
                continue
            n_act += 1
            i1, i2 = pair
            if bn[i1] == 0.0 and bn[i2] == 0.0:
                continue
            inv_d1 = 1.0 / (bn[i1] + pm)
            inv_d2 = 1.0 / (bn[i2] + pm)
            c1 = bc[i1]
            c2 = bc[i2]
            for k in range(c):
                p1 = (c1[k] + pm_p0[k]) * inv_d1
                p2 = (c2[k] + pm_p0[k]) * inv_d2
                l1 = log(p1 if p1 > eps else eps) - log_p0[k]
                l2 = log(p2 if p2 > eps else eps) - log_p0[k]
                if l1 * l2 > 0.0:
                    scores[k] += l1 if abs(l1) < abs(l2) else l2
        if n_act > 0:
            inv_s = 1.0 / math.sqrt(n_act)
            sc = p10.ENTITY_SCORE_CLIP
            scores = [sc if (v * inv_s) > sc else (-sc if (v * inv_s) < -sc else (v * inv_s)) for v in scores]
        return scores, keys

    def update(self, keys: list[tuple[int, int] | None], y: int) -> None:
        g = self.gamma
        c = self.c
        self.base_n = g * self.base_n + 1.0
        base = self.base
        for k in range(c):
            base[k] *= g
        base[y] += 1.0
        bn = self.bn
        bc = self.bc
        for pair in keys:
            if pair is None:
                continue
            i1, i2 = pair
            bn[i1] = g * bn[i1] + 1.0
            r1 = bc[i1]
            for k in range(c):
                r1[k] *= g
            r1[y] += 1.0
            if i2 != i1:
                bn[i2] = g * bn[i2] + 1.0
                r2 = bc[i2]
                for k in range(c):
                    r2[k] *= g
                r2[y] += 1.0

    def pack_u8(self) -> list[int]:
        out: list[int] = [0] * (self.m * (self.c + 1))
        pos = 0
        for b in range(self.m):
            qn = _q_log2_u8(self.bn[b])
            out[pos] = qn
            pos += 1
            row = self.bc[b]
            for k in range(self.c):
                qk = _q_log2_u8(row[k])
                if qk > qn:
                    qk = qn
                out[pos] = qk
                pos += 1
        return out

    def restore_u8(self, vals: tuple[int, ...] | list[int], base_n: float, base_vec: list[float]) -> None:
        if len(vals) != self.m * (self.c + 1):
            raise ValueError("entity sketch u8 length mismatch")
        if not math.isfinite(base_n) or base_n < 0.0:
            raise ValueError("invalid entity sketch base_n")
        if len(base_vec) != self.c or any((not math.isfinite(v) or v < 0.0) for v in base_vec):
            raise ValueError("invalid entity sketch base_vec")
        if sum(base_vec) > base_n + 1e-3:
            raise ValueError("entity sketch sum(base) > base_n")
        new_bn = [0.0] * self.m
        new_bc: list[list[float]] = []
        pos = 0
        lut = _U8_LOG2_LUT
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


def _rff_phi(phi_l: list[float], rff_mat: tuple[tuple[float, ...], ...]) -> list[float]:
    z = phi_l[1:]
    out = list(phi_l)
    cos = math.cos
    sin = math.sin
    for row in rff_mat:
        dot = sum(map(mul, row, z))
        out.append(cos(dot))
        out.append(sin(dot))
    return out


class MultiClassOnlineJointNL:
    """Single-timescale multi-class joint nonlinear Softmax baseline (RFF12 + MultiClassEntitySketch)."""

    def __init__(
        self,
        n_classes: int,
        d_raw: int,
        lr: float = 0.6,
        gamma: float = 0.995,
        lam_nl: float = 2.0,
        n_rff_pairs: int = p10.RFF_NUM_PAIRS,
        rff_scale: float = p10.RFF_SCALE,
        ent_buckets: int = p10.ENTITY_BUCKETS,
    ) -> None:
        if n_classes < 2 or not (0.0 < gamma <= 1.0) or lr <= 0.0 or lam_nl <= 0.0:
            raise ValueError("invalid MultiClassOnlineJointNL hyperparameters")
        self.c = n_classes
        self.d_raw = d_raw
        self.norm = CausalNormalizer(d_raw)
        self.rff_mat = make_rff_matrix(d_raw, n_rff_pairs, rff_scale)
        self.sketch = MultiClassEntitySketch(n_classes, d_raw, ent_buckets)
        self.dim_c = 1 + d_raw + 2 * n_rff_pairs
        self.dim_j = self.dim_c + 1  # +1 per-class entity log-likelihood scalar
        self.lr = lr
        self.gamma = gamma
        self.lam_nl = lam_nl
        self.w_clip = p10.WEIGHT_CLIP
        self.l2_pull = 1.0 - p10.NEWTON_L2_RATE * (1.0 - gamma)
        n_w = n_classes * self.dim_j
        n_sk = ent_buckets * (n_classes + 1)
        self._packer = struct.Struct(
            f"<2sBBBBBBIIf{n_classes + 2 * d_raw}f{n_w}h{n_w + n_sk}B"
        )
        self.reset()

    def reset(self) -> None:
        self.norm.reset()
        self.sketch.reset()
        self.W = [[0.0] * self.dim_j for _ in range(self.c)]
        self.H = [[0.0] * self.dim_j for _ in range(self.c)]
        self.step_count = 0

    def _pred_from(self, phi_c: list[float], escores: list[float]) -> list[float]:
        n = self.dim_c
        logits = [sum(map(mul, self.W[k], phi_c)) + self.W[k][n] * escores[k] for k in range(self.c)]
        return softmax_clip(logits)

    def predict_proba(self, x: tuple[float, ...]) -> list[float]:
        phi_c = _rff_phi(self.norm.features(x), self.rff_mat)
        escores, _ = self.sketch.class_scores_and_keys(x)
        return self._pred_from(phi_c, escores)

    def predict(self, x: tuple[float, ...]) -> int:
        probs = self.predict_proba(x)
        return max(range(self.c), key=lambda k: probs[k])

    def observe(self, x: tuple[float, ...], y: int) -> None:
        self.predict_and_observe(x, y)

    def predict_and_observe(self, x: tuple[float, ...], y: int) -> list[float]:
        if not (0 <= y < self.c):
            raise ValueError(f"invalid class {y}")
        phi_c = _rff_phi(self.norm.features(x), self.rff_mat)
        escores, keys = self.sketch.class_scores_and_keys(x)
        probs = self._pred_from(phi_c, escores)
        g = self.gamma
        lam = self.lam_nl
        lr = self.lr
        wc = self.w_clip
        l2 = self.l2_pull
        n = self.dim_c
        phi_sq = [pi * pi for pi in phi_c]
        for k in range(self.c):
            pk = probs[k]
            err = (1.0 if k == y else 0.0) - pk
            wt = pk * (1.0 - pk)
            wk = self.W[k]
            hk = self.H[k]
            lr_err = lr * err
            for i in range(n):
                hi = g * hk[i] + wt * phi_sq[i]
                hk[i] = hi
                wi = l2 * wk[i] + lr_err * phi_c[i] / (hi + lam)
                if wi > wc:
                    wi = wc
                elif wi < -wc:
                    wi = -wc
                wk[i] = wi
            pe = escores[k]
            he = g * hk[n] + wt * pe * pe
            hk[n] = he
            we = l2 * wk[n] + lr_err * pe / (he + lam)
            wk[n] = wc if we > wc else (-wc if we < -wc else we)
        self.sketch.update(keys, y)
        self.norm.update(x)
        self.step_count += 1
        return probs

    def state_size_bytes(self) -> int:
        return self._packer.size

    def dump_state(self) -> bytes:
        wq = [_q_i16_w(v) for row in self.W for v in row]
        hq = [_q_log2_u8(v) for row in self.H for v in row]
        skq = self.sketch.pack_u8()
        return self._packer.pack(
            p10.STATE_MAGIC,
            p10.STATE_VERSION,
            TYPE_MC_ONLINE_NL,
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

    def restore_state(self, blob: bytes) -> None:
        _validate_ga_header(blob, TYPE_MC_ONLINE_NL)
        if len(blob) != self._packer.size:
            raise ValueError(f"expected {self._packer.size}B, got {len(blob)}B")
        vals = self._packer.unpack(blob)
        flags, c, d_raw, pad, n_seen, step_count, base_n = (
            vals[3], vals[4], vals[5], vals[6], vals[7], vals[8], vals[9]
        )
        if flags != 0 or pad != 0 or c != self.c or d_raw != self.d_raw:
            raise ValueError("MultiClassOnlineJointNL header mismatch")
        pos = 10
        base_vec = list(vals[pos : pos + c])
        pos += c
        mu = list(vals[pos : pos + d_raw])
        pos += d_raw
        var = list(vals[pos : pos + d_raw])
        pos += d_raw
        if any((not math.isfinite(v)) for v in mu + var) or any(v < 0.0 for v in var):
            raise ValueError("invalid normalizer state in MultiClassOnlineJointNL")
        n_w = c * self.dim_j
        inv_w = 1.0 / p10.WEIGHT_QUANT_SCALE
        wc = self.w_clip + 1e-3
        wq = vals[pos : pos + n_w]
        pos += n_w
        hq = vals[pos : pos + n_w]
        pos += n_w
        skq = vals[pos:]
        W = []
        H = []
        for k in range(c):
            rw = [q * inv_w for q in wq[k * self.dim_j : (k + 1) * self.dim_j]]
            if any(abs(v) > wc for v in rw):
                raise ValueError("weight out of bounds in MultiClassOnlineJointNL")
            W.append(rw)
            H.append([_U8_LOG2_LUT[q] for q in hq[k * self.dim_j : (k + 1) * self.dim_j]])
        tmp_sk = MultiClassEntitySketch(c, d_raw, self.sketch.m, self.sketch.gamma, self.sketch.prior_m)
        tmp_sk.restore_u8(skq, base_n, base_vec)
        self.norm.n_seen = n_seen
        self.norm.mu = mu
        self.norm.var = var
        self.W = W
        self.H = H
        self.sketch = tmp_sk
        self.step_count = step_count


class MultiClassGatedModRep:
    """Flat 1-level Fixed-Share Multi-Class Modular Multi-Representation Gated Stream (<= 8 KB Cap).

    When `gate_enabled=False`, collapses BIT-FOR-BIT to `SoftmaxDiagNewton(c, d_raw, lr=lr_lin, gamma=gamma_lf)`.
    Peak binary state (rialto C=10, d=27, K=2, shadow=True, M=64): 7,941 B <= 8,192 B.
    """

    def __init__(
        self,
        n_classes: int,
        d_raw: int,
        lr_nl: float = 1.0,
        gamma_cs: float = 0.996,
        lam_nl: float = 2.0,
        use_cont: bool = True,
        use_ent: bool = True,
        gate_enabled: bool = True,
        max_skills: int = p10.MC_MAX_SKILLS,
        lr_lin: float = p10.MC_LR_LIN_FAST,
        gamma_lf: float = p10.MC_GAMMA_LIN_FAST,
        gamma_ls: float = p10.MC_GAMMA_LIN_SLOW,
        lr_lin_slow: float = p10.MC_LR_LIN_SLOW,
        gamma_cf: float = p10.MC_GAMMA_CF,
        alpha_share: float = p10.MC_ALPHA_SHARE,
        n_rff_pairs: int = p10.RFF_NUM_PAIRS,
        rff_scale: float = p10.RFF_SCALE,
        ent_buckets: int = p10.ENTITY_BUCKETS,
        archive_period: int = p10.MC_ARCHIVE_PERIOD,
    ) -> None:
        if n_classes < 2 or not (0.0 < gamma_lf <= 1.0 and 0.0 < gamma_ls <= 1.0):
            raise ValueError("invalid linear params")
        if not (0.0 < gamma_cf <= 1.0 and 0.0 < gamma_cs <= 1.0) or lr_nl <= 0.0 or lam_nl <= 0.0:
            raise ValueError("invalid nonlinear params")
        if max_skills < 0 or max_skills > 4:
            raise ValueError("invalid max_skills")

        self.c = n_classes
        self.d_raw = d_raw
        self.norm = CausalNormalizer(d_raw)
        self.dim_l = 1 + d_raw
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
        self.lam_lin = p10.NEWTON_LAM_LIN
        self.lam_nl = lam_nl
        self.lam_ent = 1.5
        self.alpha_share = alpha_share
        self.archive_period = archive_period
        self.w_clip = p10.WEIGHT_CLIP

        self._l2_lf = 1.0 - p10.NEWTON_L2_RATE * (1.0 - gamma_lf)
        self._l2_ls = 1.0 - p10.NEWTON_L2_RATE * (1.0 - gamma_ls)
        self._l2_cf = 1.0 - p10.NEWTON_L2_RATE * (1.0 - gamma_cf)
        self._l2_cs = 1.0 - p10.NEWTON_L2_RATE * (1.0 - gamma_cs)

        self.rff_mat = make_rff_matrix(d_raw, n_rff_pairs, rff_scale) if self.use_cont else ()
        self.dim_c = (1 + d_raw + 2 * n_rff_pairs) if self.use_cont else 0
        self.sketch = MultiClassEntitySketch(n_classes, d_raw, ent_buckets) if self.use_ent else None
        self.dim_e = (1 + d_raw + 1) if self.use_ent else 0
        self.n_base_exp = 2 + (2 if self.use_cont else 0) + (1 if self.use_ent else 0)

        # Precompile struct packers (header 32 B)
        n_wl = n_classes * self.dim_l
        self._pack_off = struct.Struct(f"<2sBBBBBBIIHHfff{2 * d_raw}f{n_wl}h{n_wl}B")
        self._pack_on: dict[int, struct.Struct] = {}
        for n_sk in range(self.max_skills + 1):
            parts = ["<2sBBBBBBIIHHfff"]
            n_floats = 2 * d_raw + (n_classes if self.use_ent else 0)
            parts.append(f"{n_floats}f")
            # Linear fast + slow + shadow: 3*n_wl int16 W, 3*n_wl uint8 H
            parts.append(f"{3 * n_wl}h{3 * n_wl}B")
            if n_sk > 0:
                parts.append(f"{n_sk * n_wl}h{n_sk}I")
            if self.use_cont:
                n_wc = n_classes * self.dim_c
                parts.append(f"{2 * n_wc}h{2 * n_wc}B")
            if self.use_ent:
                n_we = n_classes * self.dim_e
                n_sk_u8 = ent_buckets * (n_classes + 1)
                parts.append(f"{n_we}h{n_we + n_sk_u8}B")
            parts.append(f"{self.n_base_exp + n_sk}f")
            self._pack_on[n_sk] = struct.Struct("".join(parts))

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
        self.W_sh = [[0.0] * self.dim_l for _ in range(c)]
        self.H_sh = [[0.0] * self.dim_l for _ in range(c)]
        self.skills: list[list[list[float]]] = []
        self.skill_recency: list[int] = []

        self.W_cf = [[0.0] * self.dim_c for _ in range(c)]
        self.H_cf = [[0.0] * self.dim_c for _ in range(c)]
        self.W_cs = [[0.0] * self.dim_c for _ in range(c)]
        self.H_cs = [[0.0] * self.dim_c for _ in range(c)]
        self.W_es = [[0.0] * self.dim_e for _ in range(c)]
        self.H_es = [[0.0] * self.dim_e for _ in range(c)]

        self.weights = [1.0 / self.n_base_exp] * self.n_base_exp
        self.step_count = 0
        self.since_archive = 0
        self.cusum = 0.0
        self.shadow_active = False
        self.shadow_n = 0
        self.shadow_llr = 0.0

        self.n_shadow_promos = 0
        self.n_archives = 0
        self.last_w_lin = 1.0
        self.last_w_skills = 0.0
        self.last_w_cont = 0.0
        self.last_w_ent = 0.0

    def _pred_mat(
        self,
        W: list[list[float]],
        phi: list[float],
        extra: list[float] | None = None,
    ) -> list[float]:
        if extra is None:
            logits = [sum(map(mul, wk, phi)) for wk in W]
        else:
            n = len(phi)
            logits = [sum(map(mul, W[k], phi)) + W[k][n] * extra[k] for k in range(self.c)]
        return softmax_clip(logits)

    def _upd_mat(
        self,
        W: list[list[float]],
        H: list[list[float]],
        phi: list[float],
        probs: list[float],
        y: int,
        lr: float,
        gamma: float,
        lam: float,
        l2: float,
        extra: list[float] | None = None,
    ) -> None:
        n = len(phi)
        wc = self.w_clip
        phi_sq = [pi * pi for pi in phi]
        for k in range(self.c):
            pk = probs[k]
            err = (1.0 if k == y else 0.0) - pk
            wt = pk * (1.0 - pk)
            wk = W[k]
            hk = H[k]
            lr_err = lr * err
            for i in range(n):
                hi = gamma * hk[i] + wt * phi_sq[i]
                hk[i] = hi
                wi = l2 * wk[i] + lr_err * phi[i] / (hi + lam)
                if wi > wc:
                    wi = wc
                elif wi < -wc:
                    wi = -wc
                wk[i] = wi
            if extra is not None:
                pe = extra[k]
                he = gamma * hk[n] + wt * pe * pe
                hk[n] = he
                we = l2 * wk[n] + lr_err * pe / (he + lam)
                wk[n] = wc if we > wc else (-wc if we < -wc else we)

    def _eval_all(self, x: tuple[float, ...]):
        phi_l = self.norm.features(x)
        if not self.gate_enabled:
            pf = self._pred_mat(self.W_lf, phi_l)
            return pf, [pf], phi_l, None, None, None
        plist = [self._pred_mat(self.W_lf, phi_l), self._pred_mat(self.W_ls, phi_l)]
        phi_c = None
        if self.use_cont:
            phi_c = _rff_phi(phi_l, self.rff_mat)
            plist.append(self._pred_mat(self.W_cf, phi_c))
            plist.append(self._pred_mat(self.W_cs, phi_c))
        escores = None
        ekeys = None
        if self.use_ent:
            escores, ekeys = self.sketch.class_scores_and_keys(x)
            plist.append(self._pred_mat(self.W_es, phi_l, escores))
        for sk in self.skills:
            plist.append(self._pred_mat(sk, phi_l))
        pmix = [0.0] * self.c
        for wt, pv in zip(self.weights, plist):
            for k in range(self.c):
                pmix[k] += wt * pv[k]
        return pmix, plist, phi_l, phi_c, escores, ekeys

    def predict_proba(self, x: tuple[float, ...]) -> list[float]:
        return self._eval_all(x)[0]

    def predict(self, x: tuple[float, ...]) -> int:
        probs = self.predict_proba(x)
        return max(range(self.c), key=lambda k: probs[k])

    def _archive_snapshot(self, snap: list[list[float]]) -> None:
        if self.max_skills <= 0:
            return
        sep2 = p10.MC_SKILL_SEP_PER_CLASS * self.c
        best_i = -1
        best_d2 = 1e18
        for idx, sk in enumerate(self.skills):
            d2 = 0.0
            for r1, r2 in zip(snap, sk):
                for a, b in zip(r1, r2):
                    df = a - b
                    d2 += df * df
            if d2 < best_d2:
                best_d2 = d2
                best_i = idx
        if best_i >= 0 and best_d2 < sep2:
            self.skills[best_i] = [
                [0.5 * a + 0.5 * b for a, b in zip(r1, r2)]
                for r1, r2 in zip(self.skills[best_i], snap)
            ]
            self.skill_recency[best_i] = self.step_count
            self.n_archives += 1
            return
        cp = [r[:] for r in snap]
        if len(self.skills) < self.max_skills:
            self.skills.append(cp)
            self.skill_recency.append(self.step_count)
            iw = self.alpha_share / (self.n_base_exp + len(self.skills))
            sc = 1.0 - iw
            self.weights = [w * sc for w in self.weights] + [iw]
            self.n_archives += 1
        else:
            b = self.n_base_exp
            weights = self.weights
            n_sk = len(self.skills)
            top = max(range(n_sk), key=lambda i: weights[b + i])
            ev = min(
                (i for i in range(n_sk) if i != top),
                key=lambda i: (weights[b + i], self.skill_recency[i]),
            )
            self.skills[ev] = cp
            self.skill_recency[ev] = self.step_count
            self.n_archives += 1

    def observe(self, x: tuple[float, ...], y: int) -> None:
        self.predict_and_observe(x, y)

    def predict_and_observe(self, x: tuple[float, ...], y: int) -> list[float]:
        if not (0 <= y < self.c):
            raise ValueError(f"invalid class {y}")
        if not self.gate_enabled:
            # BIT-FOR-BIT identical to SoftmaxDiagNewton(c, d_raw, lr=lr_lin, gamma=gamma_lf)
            phi_l = self.norm.features(x)
            pf = self._pred_mat(self.W_lf, phi_l)
            self._upd_mat(
                self.W_lf, self.H_lf, phi_l, pf, y, self.lr_lin, self.gamma_lf, self.lam_lin, self._l2_lf
            )
            self.norm.update(x)
            self.step_count += 1
            self.last_w_lin = 1.0
            self.last_w_skills = 0.0
            self.last_w_cont = 0.0
            self.last_w_ent = 0.0
            return pf

        pmix, plist, phi_l, phi_c, escores, ekeys = self._eval_all(x)
        lls = [mc_logloss(p, y) for p in plist]
        m = len(plist)
        mll = min(lls)
        un = [self.weights[i] * math.exp(-(lls[i] - mll)) for i in range(m)]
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
        if self.use_ent:
            self.last_w_ent = new_w[pos]
            pos += 1
        else:
            self.last_w_ent = 0.0
        self.last_w_skills = sum(new_w[pos:])

        b = self.n_base_exp
        for k in range(len(self.skills)):
            if new_w[b + k] > p10.MC_SKILL_RECENCY_W:
                self.skill_recency[k] = self.step_count

        # Multi-class calibrated-surprise CUSUM shadow reset on linear fast
        ll_m = mc_logloss(pmix, y)
        ent_m, var_m = mc_entropy_and_var(pmix)
        z_s = (ll_m - ent_m) / math.sqrt(var_m + 0.25)
        c_new = self.cusum + z_s - p10.MC_CUSUM_DELTA
        self.cusum = c_new if c_new > 0.0 else 0.0
        if not self.shadow_active and self.cusum >= p10.MC_CUSUM_THRESH:
            self.shadow_active = True
            self.W_sh = [r[:] for r in self.W_ls]
            self.H_sh = [[0.0] * self.dim_l for _ in range(self.c)]
            self.shadow_n = 0
            self.shadow_llr = 0.0
        if self.shadow_active:
            psh = self._pred_mat(self.W_sh, phi_l)
            s_llr = self.shadow_llr + (lls[0] - mc_logloss(psh, y) - p10.MC_SHADOW_MARGIN)
            self.shadow_llr = s_llr if s_llr > 0.0 else 0.0
            self._upd_mat(
                self.W_sh, self.H_sh, phi_l, psh, y, self.lr_lin, self.gamma_lf, self.lam_lin, self._l2_lf
            )
            self.shadow_n += 1
            if self.shadow_n >= p10.MC_SHADOW_MIN_N and self.shadow_llr >= p10.MC_SHADOW_THETA:
                if self.since_archive >= p10.MC_MIN_DWELL and self.weights[0] >= 0.25:
                    self._archive_snapshot(self.W_lf)
                    self.since_archive = 0
                self.W_lf = [r[:] for r in self.W_sh]
                self.H_lf = [r[:] for r in self.H_sh]
                self.shadow_active = False
                self.cusum = 0.0
                self.shadow_n = 0
                self.shadow_llr = 0.0
                self.n_shadow_promos += 1
            elif self.shadow_n > p10.MC_SHADOW_MAX_N:
                self.shadow_active = False
                self.cusum = 0.0
                self.shadow_n = 0
                self.shadow_llr = 0.0

        # Update modular experts (reusing probabilities already computed in _eval_all!)
        self._upd_mat(
            self.W_lf, self.H_lf, phi_l, plist[0], y, self.lr_lin, self.gamma_lf, self.lam_lin, self._l2_lf
        )
        self._upd_mat(
            self.W_ls, self.H_ls, phi_l, plist[1], y, self.lr_lin_slow, self.gamma_ls, self.lam_lin, self._l2_ls
        )
        idx = 2
        if self.use_cont:
            self._upd_mat(
                self.W_cf, self.H_cf, phi_c, plist[idx], y, self.lr_nl * 1.2, self.gamma_cf, self.lam_nl, self._l2_cf
            )
            self._upd_mat(
                self.W_cs, self.H_cs, phi_c, plist[idx + 1], y, self.lr_nl * 0.8, self.gamma_cs, self.lam_nl, self._l2_cs
            )
            idx += 2
        if self.use_ent:
            self._upd_mat(
                self.W_es, self.H_es, phi_l, plist[idx], y, self.lr_nl * 0.8, self.gamma_cs, self.lam_ent, self._l2_cs, escores
            )
            self.sketch.update(ekeys, y)

        self.step_count += 1
        self.since_archive += 1
        if self.archive_period > 0 and self.since_archive >= self.archive_period:
            self._archive_snapshot(self.W_lf)
            self.since_archive = 0
        self.norm.update(x)
        return pmix

    def state_size_bytes(self) -> int:
        if not self.gate_enabled:
            return self._pack_off.size
        return self._pack_on[len(self.skills)].size

    def dump_state(self) -> bytes:
        flags = (
            (1 if self.gate_enabled else 0)
            | (2 if self.shadow_active else 0)
            | (4 if self.use_cont else 0)
            | (8 if self.use_ent else 0)
        )
        base_n = self.sketch.base_n if self.sketch is not None else 0.0
        if not self.gate_enabled:
            wq = [_q_i16_w(v) for row in self.W_lf for v in row]
            hq = [_q_log2_u8(v) for row in self.H_lf for v in row]
            return self._pack_off.pack(
                p10.STATE_MAGIC,
                p10.STATE_VERSION,
                TYPE_MC_GATED_MODREP,
                flags,
                self.c,
                self.d_raw,
                0,
                self.norm.n_seen,
                self.step_count,
                min(65535, self.since_archive),
                min(65535, self.shadow_n),
                0.0,
                0.0,
                0.0,
                *self.norm.mu,
                *self.norm.var,
                *wq,
                *hq,
            )

        n_sk = len(self.skills)
        args: list[Any] = [
            p10.STATE_MAGIC,
            p10.STATE_VERSION,
            TYPE_MC_GATED_MODREP,
            flags,
            self.c,
            self.d_raw,
            n_sk,
            self.norm.n_seen,
            self.step_count,
            min(65535, self.since_archive),
            min(65535, self.shadow_n),
            self.cusum,
            self.shadow_llr,
            base_n,
        ]
        args.extend(self.norm.mu)
        args.extend(self.norm.var)
        if self.use_ent:
            args.extend(self.sketch.base)
        for mat in (self.W_lf, self.W_ls, self.W_sh):
            for row in mat:
                for v in row:
                    args.append(_q_i16_w(v))
        for mat in (self.H_lf, self.H_ls, self.H_sh):
            for row in mat:
                for v in row:
                    args.append(_q_log2_u8(v))
        if n_sk > 0:
            for sk in self.skills:
                for row in sk:
                    for v in row:
                        args.append(_q_i16_w(v))
            args.extend(self.skill_recency)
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
        return self._pack_on[n_sk].pack(*args)

    def restore_state(self, blob: bytes) -> None:
        _validate_ga_header(blob, TYPE_MC_GATED_MODREP)
        if len(blob) < _HDR_MC_MODREP.size:
            raise ValueError("MultiClassGatedModRep state truncated before header")
        (
            _,
            _,
            _,
            flags,
            c,
            d_raw,
            n_sk,
            n_seen,
            step_count,
            since_arch,
            shadow_n,
            cusum,
            shadow_llr,
            base_n,
        ) = _HDR_MC_MODREP.unpack_from(blob, 0)
        if flags & ~15:
            raise ValueError(f"unknown flags: {flags}")
        gate_on = bool(flags & 1)
        shadow_on = bool(flags & 2)
        cont_on = bool(flags & 4)
        ent_on = bool(flags & 8)
        if gate_on != self.gate_enabled or cont_on != self.use_cont or ent_on != self.use_ent:
            raise ValueError("flag mismatch in MultiClassGatedModRep state")
        if c != self.c or d_raw != self.d_raw:
            raise ValueError("dimension mismatch in MultiClassGatedModRep state")
        for v in (cusum, shadow_llr, base_n):
            if not math.isfinite(v):
                raise ValueError("non-finite scalar in header")
        if cusum < 0.0 or shadow_llr < 0.0 or base_n < 0.0:
            raise ValueError("negative scalar in header")

        inv_w = 1.0 / p10.WEIGHT_QUANT_SCALE
        wc = self.w_clip + 1e-3
        lut = _U8_LOG2_LUT

        if not gate_on:
            if n_sk != 0 or shadow_on or cont_on or ent_on:
                raise ValueError("invalid flags for gate_enabled=False")
            if len(blob) != self._pack_off.size:
                raise ValueError(f"expected {self._pack_off.size}B, got {len(blob)}B")
            vals = self._pack_off.unpack(blob)
            pos = 14
            mu = list(vals[pos : pos + d_raw])
            pos += d_raw
            var = list(vals[pos : pos + d_raw])
            pos += d_raw
            if any(not math.isfinite(v) for v in mu + var) or any(v < 0.0 for v in var):
                raise ValueError("invalid normalizer in gate_off state")
            n_wl = c * self.dim_l
            wq = vals[pos : pos + n_wl]
            pos += n_wl
            hq = vals[pos : pos + n_wl]
            W_lf = []
            H_lf = []
            for k in range(c):
                rw = [q * inv_w for q in wq[k * self.dim_l : (k + 1) * self.dim_l]]
                if any(abs(v) > wc for v in rw):
                    raise ValueError("weight out of bounds")
                W_lf.append(rw)
                H_lf.append([lut[q] for q in hq[k * self.dim_l : (k + 1) * self.dim_l]])
            self.reset()
            self.norm.n_seen = n_seen
            self.norm.mu = mu
            self.norm.var = var
            self.W_lf = W_lf
            self.H_lf = H_lf
            self.step_count = step_count
            self.since_archive = since_arch
            self.shadow_n = shadow_n
            return

        if n_sk > self.max_skills:
            raise ValueError(f"n_skills {n_sk} > max_skills {self.max_skills}")
        packer = self._pack_on[n_sk]
        if len(blob) != packer.size:
            raise ValueError(f"expected {packer.size}B, got {len(blob)}B")
        vals = packer.unpack(blob)
        pos = 14

        def take_f(k: int) -> list[float]:
            nonlocal pos
            out = list(vals[pos : pos + k])
            pos += k
            if any(not math.isfinite(v) for v in out):
                raise ValueError("non-finite float in MultiClassGatedModRep state")
            return out

        def take_w_mat(dim: int) -> list[list[float]]:
            nonlocal pos
            mat: list[list[float]] = []
            for _ in range(c):
                row = [q * inv_w for q in vals[pos : pos + dim]]
                pos += dim
                if any(abs(v) > wc for v in row):
                    raise ValueError("weight out of bounds")
                mat.append(row)
            return mat

        def take_h_mat(dim: int) -> list[list[float]]:
            nonlocal pos
            mat: list[list[float]] = []
            for _ in range(c):
                mat.append([lut[q] for q in vals[pos : pos + dim]])
                pos += dim
            return mat

        mu = take_f(d_raw)
        var = take_f(d_raw)
        if any(v < 0.0 for v in var):
            raise ValueError("negative normalizer variance")
        base_vec = take_f(c) if self.use_ent else []

        W_lf = take_w_mat(self.dim_l)
        W_ls = take_w_mat(self.dim_l)
        W_sh = take_w_mat(self.dim_l)
        H_lf = take_h_mat(self.dim_l)
        H_ls = take_h_mat(self.dim_l)
        H_sh = take_h_mat(self.dim_l)

        skills: list[list[list[float]]] = []
        recency: list[int] = []
        if n_sk > 0:
            for _ in range(n_sk):
                skills.append(take_w_mat(self.dim_l))
            recency = list(vals[pos : pos + n_sk])
            pos += n_sk
            if any(r > step_count for r in recency):
                raise ValueError("skill recency exceeds step_count")

        W_cf: list[list[float]] = []
        W_cs: list[list[float]] = []
        H_cf: list[list[float]] = []
        H_cs: list[list[float]] = []
        if self.use_cont:
            W_cf = take_w_mat(self.dim_c)
            W_cs = take_w_mat(self.dim_c)
            H_cf = take_h_mat(self.dim_c)
            H_cs = take_h_mat(self.dim_c)

        W_es: list[list[float]] = []
        H_es: list[list[float]] = []
        tmp_sk = None
        if self.use_ent:
            W_es = take_w_mat(self.dim_e)
            H_es = take_h_mat(self.dim_e)
            n_sk_u8 = self.sketch.m * (c + 1)
            sk_u8 = vals[pos : pos + n_sk_u8]
            pos += n_sk_u8
            tmp_sk = MultiClassEntitySketch(c, d_raw, self.sketch.m, self.sketch.gamma, self.sketch.prior_m)
            tmp_sk.restore_u8(sk_u8, base_n, base_vec)

        weights = take_f(self.n_base_exp + n_sk)
        if any(v < 0.0 for v in weights) or abs(sum(weights) - 1.0) > 1e-4:
            raise ValueError(f"invalid Fixed-Share simplex weights: {weights}")

        self.reset()
        self.norm.n_seen = n_seen
        self.norm.mu = mu
        self.norm.var = var
        self.W_lf = W_lf
        self.H_lf = H_lf
        self.W_ls = W_ls
        self.H_ls = H_ls
        self.W_sh = W_sh
        self.H_sh = H_sh
        self.skills = skills
        self.skill_recency = recency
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
        self.since_archive = since_arch
        self.shadow_active = shadow_on
        self.shadow_n = shadow_n
        self.cusum = cusum
        self.shadow_llr = shadow_llr


def _softmax_obj_and_grad(
    W: list[list[float]],
    phis: list[list[float]],
    ys: list[int],
    n_classes: int,
    l2: float,
) -> tuple[float, list[list[float]]]:
    dim = len(phis[0])
    obj = 0.0
    G = [[0.0] * dim for _ in range(n_classes)]
    for k in range(n_classes):
        wk = W[k]
        gk = G[k]
        gk[0] = 1e-3 * wk[0]
        obj += 0.5e-3 * wk[0] * wk[0]
        for i in range(1, dim):
            wki = wk[i]
            gk[i] = l2 * wki
            obj += 0.5 * l2 * wki * wki
    for phi, y in zip(phis, ys):
        logits = [sum(map(mul, wk, phi)) for wk in W]
        m = max(logits)
        exps = [math.exp(z - m) for z in logits]
        s = sum(exps)
        obj += math.log(s) - (logits[y] - m)
        inv = 1.0 / s
        for k in range(n_classes):
            diff = exps[k] * inv - (1.0 if k == y else 0.0)
            gk = G[k]
            for i in range(dim):
                gk[i] += diff * phi[i]
    return obj, G


def _softmax_obj_only(
    W: list[list[float]],
    phis: list[list[float]],
    ys: list[int],
    n_classes: int,
    l2: float,
) -> float:
    dim = len(phis[0])
    obj = 0.0
    for k in range(n_classes):
        wk = W[k]
        obj += 0.5e-3 * wk[0] * wk[0]
        for i in range(1, dim):
            wki = wk[i]
            obj += 0.5 * l2 * wki * wki
    for phi, y in zip(phis, ys):
        logits = [sum(map(mul, wk, phi)) for wk in W]
        m = max(logits)
        s = sum(math.exp(z - m) for z in logits)
        obj += math.log(s) - (logits[y] - m)
    return obj


def fit_batch_softmax(
    phis: list[list[float]],
    ys: list[int],
    n_classes: int,
    l2: float = p10.ORACLE_BLOCK_L2,
    iters: int = p10.ORACLE_BLOCK_ITERS,
) -> list[list[float]]:
    """Deterministic L-BFGS with Armijo backtracking for convex L2 multi-class softmax oracle."""
    dim = len(phis[0])
    W = [[0.0] * dim for _ in range(n_classes)]
    if not ys:
        return W
    n_params = n_classes * dim
    hist_s: list[list[float]] = []
    hist_y: list[list[float]] = []
    hist_rho: list[float] = []
    max_hist = 7
    obj, G = _softmax_obj_and_grad(W, phis, ys, n_classes, l2)
    g_flat = [v for row in G for v in row]

    for _ in range(iters):
        gnorm2 = sum(map(mul, g_flat, g_flat))
        if gnorm2 < 1e-10:
            break
        # L-BFGS two-loop recursion
        q = g_flat[:]
        m_cur = len(hist_s)
        alphas = [0.0] * m_cur
        for j in range(m_cur - 1, -1, -1):
            a = hist_rho[j] * sum(map(mul, hist_s[j], q))
            alphas[j] = a
            yj = hist_y[j]
            q = [qi - a * yi for qi, yi in zip(q, yj)]
        if m_cur > 0:
            yy = sum(map(mul, hist_y[-1], hist_y[-1]))
            sy = sum(map(mul, hist_s[-1], hist_y[-1]))
            scale = (sy / yy) if yy > 1e-18 else 1.0
        else:
            scale = 1.0 / (len(ys) * 0.25 + l2)
        r = [scale * qi for qi in q]
        for j in range(m_cur):
            b = hist_rho[j] * sum(map(mul, hist_y[j], r))
            coef = alphas[j] - b
            sj = hist_s[j]
            r = [ri + coef * si for ri, si in zip(r, sj)]
        d_flat = [-ri for ri in r]
        g_dot_d = sum(map(mul, g_flat, d_flat))
        if g_dot_d >= 0.0:
            # Safeguard descent direction
            s0 = 1.0 / (len(ys) * 0.25 + l2)
            d_flat = [-s0 * gi for gi in g_flat]
            g_dot_d = sum(map(mul, g_flat, d_flat))

        # Armijo backtracking line search
        step = 1.0
        accepted = False
        W_try = W
        obj_try = obj
        for _ls in range(14):
            W_try = [
                [W[k][i] + step * d_flat[k * dim + i] for i in range(dim)]
                for k in range(n_classes)
            ]
            obj_try = _softmax_obj_only(W_try, phis, ys, n_classes, l2)
            if obj_try <= obj + 1e-4 * step * g_dot_d:
                accepted = True
                break
            step *= 0.5
        if not accepted:
            break

        s_vec = [step * di for di in d_flat]
        W = W_try
        obj_new, G_new = _softmax_obj_and_grad(W, phis, ys, n_classes, l2)
        g_new_flat = [v for row in G_new for v in row]
        y_vec = [gn - go for gn, go in zip(g_new_flat, g_flat)]
        sy = sum(map(mul, s_vec, y_vec))
        if sy > 1e-12:
            if len(hist_s) >= max_hist:
                hist_s.pop(0)
                hist_y.pop(0)
                hist_rho.pop(0)
            hist_s.append(s_vec)
            hist_y.append(y_vec)
            hist_rho.append(1.0 / sy)
        obj = obj_new
        g_flat = g_new_flat
        if abs(step) < 1e-12 or n_params == 0:
            break
    return W


def estimate_e010_ops(
    model_name: str,
    n_classes: int,
    d_raw: int,
    n_skills: int = 0,
    shadow_active: bool = False,
) -> int:
    dim_l = d_raw + 1
    dim_c = d_raw + 1 + 2 * p10.RFF_NUM_PAIRS
    dim_e = d_raw + 2
    dim_j = dim_c + 1
    norm_ops = 8 * d_raw
    rff_ops = 2 * p10.RFF_NUM_PAIRS * (d_raw + 4)
    sk_ops = 8 * d_raw * n_classes
    if model_name == "majority":
        return 2 * n_classes
    if model_name == "persistence":
        return 2 * n_classes + 2
    if model_name in ("online_linear_shared", "gated_off"):
        return norm_ops + 12 * n_classes * dim_l
    if model_name == "gated_linear":
        return norm_ops + (24 + 4 * n_skills + (12 if shadow_active else 0)) * n_classes * dim_l + 6 * n_classes
    if model_name in ("online_nl_shared", "online_nl_per_stream"):
        return norm_ops + rff_ops + sk_ops + 12 * n_classes * dim_j
    if model_name == "gated_nocont":
        return norm_ops + sk_ops + (24 + 4 * n_skills + (12 if shadow_active else 0)) * n_classes * dim_l + 12 * n_classes * dim_e + 8 * n_classes
    if model_name == "gated_noent":
        return norm_ops + rff_ops + (24 + 4 * n_skills + (12 if shadow_active else 0)) * n_classes * dim_l + 24 * n_classes * dim_c + 8 * n_classes
    if model_name in ("gated_nosk", "gated_modrep"):
        return (
            norm_ops
            + rff_ops
            + sk_ops
            + (24 + 4 * n_skills + (12 if shadow_active else 0)) * n_classes * dim_l
            + 24 * n_classes * dim_c
            + 12 * n_classes * dim_e
            + 10 * n_classes
        )
    return 0


def run_e010_blocks(
    model: Any,
    model_name: str,
    dataset_name: str,
    rows: tuple[tuple[tuple[float, ...], int], ...],
    start_row_offset: int,
    block_size: int,
    check_state_every_step: bool = True,
) -> list[dict[str, object]]:
    spec = p10.DATASET_MAP[dataset_name]
    c = spec.n_classes
    d_raw = spec.d_raw
    n_blks = len(rows) // block_size
    out: list[dict[str, object]] = []
    prev_p = getattr(model, "n_shadow_promos", 0)
    prev_a = getattr(model, "n_archives", 0)
    is_modrep = isinstance(model, MultiClassGatedModRep)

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
            n_sk = len(getattr(model, "skills", ()))
            sh_on = bool(getattr(model, "shadow_active", False))
            ops_total += estimate_e010_ops(model_name, c, d_raw, n_sk, sh_on)
            probs = model.predict_and_observe(x, y)
            pred = max(range(c), key=lambda k: probs[k])
            if pred == y:
                correct += 1
            tot_ll += mc_logloss(probs, y)
            tot_brier += mc_brier(probs, y)

            if is_modrep:
                sum_w_lin += model.last_w_lin
                sum_w_sk += model.last_w_skills
                sum_w_cont += model.last_w_cont
                sum_w_ent += model.last_w_ent
            else:
                sum_w_lin += 1.0

            if check_state_every_step:
                sz = model.state_size_bytes()
                if sz > p10.STATE_CAP_BYTES:
                    raise RuntimeError(f"{model_name} on {dataset_name} exceeded {p10.STATE_CAP_BYTES}B: {sz}B")
                if sz > peak_b:
                    peak_b = sz

        actual_b = len(model.dump_state())
        if actual_b != model.state_size_bytes():
            raise RuntimeError(
                f"{model_name} on {dataset_name} state_size_bytes()={model.state_size_bytes()} != dump_state()={actual_b}"
            )
        if actual_b > p10.STATE_CAP_BYTES:
            raise RuntimeError(f"{model_name} on {dataset_name} exceeded {p10.STATE_CAP_BYTES}B: {actual_b}B")
        if actual_b > peak_b:
            peak_b = actual_b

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
