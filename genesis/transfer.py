"""E004 contextual transfer models, Wald SPRT gated memory, and 256-byte binary state codec."""
import math
import struct

from genesis import protocol4 as p4
from genesis.memory import check_bit

TAG_NOCONTEXT = 1
TAG_ORACLE = 2
TAG_LINEAR = 3
TAG_GATED = 4

MAX_Q_WEIGHT = int(round(p4.W_CLIP * p4.Q_SCALE))


def check_context(x):
    """Validate that context x is a DIM-tuple/sequence of integer values in {-1, +1}."""
    if not isinstance(x, (tuple, list)) or len(x) != p4.DIM:
        raise ValueError(f"context must have length {p4.DIM}")
    for v in x:
        if type(v) is not int or v not in (-1, 1):
            raise ValueError("context entries must be integer -1 or 1")


def sigmoid(z):
    if z > p4.LOGIT_CLIP:
        z = p4.LOGIT_CLIP
    elif z < -p4.LOGIT_CLIP:
        z = -p4.LOGIT_CLIP
    return 1.0 / (1.0 + math.exp(-z))


def dot(a, b):
    s = 0.0
    for x, y in zip(a, b):
        s += x * y
    return s


def norm2(vec):
    return math.sqrt(sum(v * v for v in vec))


def quantize(v):
    if v > p4.W_CLIP:
        v = p4.W_CLIP
    elif v < -p4.W_CLIP:
        v = -p4.W_CLIP
    return round(v * p4.Q_SCALE) / p4.Q_SCALE


def _pack_vec(vec):
    qs = []
    for v in vec:
        if not math.isfinite(v):
            raise ValueError("non-finite weight value")
        q = int(round(v * p4.Q_SCALE))
        if q < -MAX_Q_WEIGHT or q > MAX_Q_WEIGHT:
            raise ValueError("weight out of quantized bounds")
        qs.append(q)
    return struct.pack(f">{p4.DIM}h", *qs)


def _unpack_vec(buf):
    qs = struct.unpack(f">{p4.DIM}h", buf)
    for q in qs:
        if q < -MAX_Q_WEIGHT or q > MAX_Q_WEIGHT:
            raise ValueError("quantized weight out of bounds")
    return [q / p4.Q_SCALE for q in qs]


class NoContext:
    """Pinned nocontext lower bound: exponential-decay marginal bit tracker (ignores context)."""

    def __init__(self, decay=p4.NOCONTEXT_DECAY):
        if (
            isinstance(decay, bool)
            or not isinstance(decay, (int, float))
            or not math.isfinite(decay)
            or not (0.0 < decay <= 1.0)
        ):
            raise ValueError("decay must be a finite float in (0, 1]")
        self.decay = float(decay)
        self.balance = 0.0

    def predict(self, x):
        check_context(x)
        return int(self.balance > 0.0)

    def observe(self, x, bit):
        check_context(x)
        check_bit(bit)
        self.balance = self.decay * self.balance + (2 * bit - 1)
        return False


class Oracle:
    """Theoretical upper bound knowing the true target weight vector and task boundary."""

    def __init__(self, w_true):
        check_context(w_true)
        self.w = tuple(w_true)

    def predict(self, x):
        check_context(x)
        return int(dot(self.w, x) > 0.0)

    def observe(self, x, bit):
        check_context(x)
        check_bit(bit)
        return False


class OnlineLinear:
    """Online L2-decayed logistic SGD predictor (scratch, shuffled, and naive_transfer)."""

    def __init__(self, lr=0.08, decay=0.96):
        for name, val, lo, hi in (
            ("lr", lr, 0.0, 10.0),
            ("decay", decay, 0.0, 1.0),
        ):
            if (
                isinstance(val, bool)
                or not isinstance(val, (int, float))
                or not math.isfinite(val)
                or not (lo < val <= hi)
            ):
                raise ValueError(f"{name} out of valid range")
        self.lr = float(lr)
        self.decay = float(decay)
        self.w = [0.0] * p4.DIM

    def predict(self, x):
        check_context(x)
        return int(dot(self.w, x) > 0.0)

    def observe(self, x, bit):
        check_context(x)
        check_bit(bit)
        p = sigmoid(dot(self.w, x))
        err = bit - p
        lr = self.lr
        dec = self.decay
        w = self.w
        for j in range(p4.DIM):
            w[j] = quantize(dec * w[j] + lr * err * x[j])
        return False


class GatedMemory:
    """Slow consensus + episodic skill bank + fast shadow-promoted working memory + Wald SPRT gate.

    When gate_enabled=False, reduces bit-for-bit identically to OnlineLinear(lr_fast, decay_fast).
    Peak serialized state for D=12, K=4 is 252 bytes <= 256 bytes.
    """

    def __init__(
        self,
        lr_fast=p4.GATED_LR_FAST,
        decay_fast=0.96,
        lr_slow=p4.GATED_LR_SLOW,
        decay_slow=p4.GATED_DECAY_SLOW,
        l_gate=2.4,
        l_headroom=p4.GATED_LLR_HEADROOM,
        tau_fast=4,
        tau_ep=p4.GATED_TAU_EP,
        warmup_fast=p4.GATED_WARMUP_FAST,
        warmup_ep=p4.GATED_WARMUP_EP,
        max_skills=p4.GATED_MAX_SKILLS,
        gate_enabled=True,
    ):
        if type(max_skills) is not int or not (0 <= max_skills <= p4.GATED_MAX_SKILLS):
            raise ValueError(f"max_skills must be an integer in [0, {p4.GATED_MAX_SKILLS}]")
        if type(tau_fast) is not int or tau_fast < 1 or tau_fast > 255:
            raise ValueError("tau_fast must be an integer in [1, 255]")
        if type(tau_ep) is not int or tau_ep < 1 or tau_ep > 255:
            raise ValueError("tau_ep must be an integer in [1, 255]")
        if type(warmup_fast) is not int or warmup_fast < 1:
            raise ValueError("warmup_fast must be a positive integer")
        if type(warmup_ep) is not int or warmup_ep < 1:
            raise ValueError("warmup_ep must be a positive integer")
        for name, val, lo, hi in (
            ("lr_fast", lr_fast, 0.0, 10.0),
            ("decay_fast", decay_fast, 0.0, 1.0),
            ("lr_slow", lr_slow, 0.0, 10.0),
            ("decay_slow", decay_slow, 0.0, 1.0),
            ("l_gate", l_gate, 0.0, 100.0),
            ("l_headroom", l_headroom, 0.0, 100.0),
        ):
            if (
                isinstance(val, bool)
                or not isinstance(val, (int, float))
                or not math.isfinite(val)
                or not (lo < val <= hi)
            ):
                raise ValueError(f"{name} out of valid range")
        if type(gate_enabled) is not bool:
            raise ValueError("gate_enabled must be bool")

        self.lr_fast = float(lr_fast)
        self.decay_fast = float(decay_fast)
        self.lr_slow = float(lr_slow)
        self.decay_slow = float(decay_slow)
        self.l_gate = float(l_gate)
        self.l_cap = float(l_gate) + float(l_headroom)
        self.tau_fast = tau_fast
        self.tau_ep = tau_ep
        self.warmup_fast = warmup_fast
        self.warmup_ep = warmup_ep
        self.max_skills = max_skills
        self.gate_enabled = gate_enabled

        self.w_fast = [0.0] * p4.DIM
        self.w_shadow = [0.0] * p4.DIM
        self.w_ep = [0.0] * p4.DIM
        self.w_slow = [0.0] * p4.DIM
        self.skills = [[0.0] * p4.DIM for _ in range(max_skills)]
        self.n_skills = 0
        self.next_slot = 0
        self.llr_mem = [0.0] * (1 + max_skills)
        self.llr_fast = 0.0
        self.ev_fast = 0
        self.ev_ep = 0
        self.age_fast = 0
        self.age_ep = 0
        self.steps = 0

    def _active_memories(self):
        mems = []
        if self.steps >= self.warmup_ep and norm2(self.w_slow) > p4.GATED_MIN_NORM:
            mems.append((0, self.w_slow))
        for k in range(self.n_skills):
            if norm2(self.skills[k]) > p4.GATED_MIN_NORM:
                mems.append((1 + k, self.skills[k]))
        return mems

    def routed_to_slow(self):
        """Return True iff the gate currently routes prediction to a slow memory."""
        if not self.gate_enabled:
            return False
        mems = self._active_memories()
        if not mems:
            return False
        best_idx, _ = max(mems, key=lambda item: (self.llr_mem[item[0]], -item[0]))
        best_l = self.llr_mem[best_idx]
        return best_l >= self.l_gate and best_l > self.llr_fast

    def _select_vec(self):
        if not self.gate_enabled:
            return self.w_fast
        mems = self._active_memories()
        if not mems:
            return self.w_fast
        best_idx, best_vec = max(mems, key=lambda item: (self.llr_mem[item[0]], -item[0]))
        best_l = self.llr_mem[best_idx]
        if best_l >= self.l_gate and best_l > self.llr_fast:
            return best_vec
        return self.w_fast

    def predict(self, x):
        check_context(x)
        return int(dot(self._select_vec(), x) > 0.0)

    def _llr_step(self, cur, vec, x, bit):
        z = dot(vec, x)
        if z == 0.0:
            return cur
        hit = (1 if z > 0.0 else 0) == bit
        nxt = cur + (p4.GATED_LLR_HIT if hit else p4.GATED_LLR_MISS)
        if nxt < 0.0:
            return 0.0
        if nxt > self.l_cap:
            return self.l_cap
        return nxt

    def _save_skill(self):
        if self.max_skills == 0:
            return
        n = norm2(self.w_ep)
        if n < p4.GATED_MIN_SAVE_NORM:
            return
        scale = p4.GATED_SKILL_NORM / n
        proto = [quantize(v * scale) for v in self.w_ep]
        pnorm = norm2(proto)

        best_k = None
        best_cos = p4.GATED_DEDUP_COS
        for k in range(self.n_skills):
            sn = norm2(self.skills[k])
            if sn > 1e-9 and pnorm > 1e-9:
                c = dot(proto, self.skills[k]) / (pnorm * sn)
                if c > best_cos:
                    best_cos = c
                    best_k = k

        if best_k is not None:
            for j in range(p4.DIM):
                self.skills[best_k][j] = quantize(
                    0.5 * self.skills[best_k][j] + 0.5 * proto[j]
                )
        elif self.n_skills < self.max_skills:
            self.skills[self.n_skills] = proto
            self.llr_mem[1 + self.n_skills] = 0.0
            self.n_skills += 1
        else:
            self.skills[self.next_slot] = proto
            self.llr_mem[1 + self.next_slot] = 0.0
            self.next_slot = (self.next_slot + 1) % self.max_skills

    def observe(self, x, bit):
        check_context(x)
        check_bit(bit)
        if not self.gate_enabled:
            p = sigmoid(dot(self.w_fast, x))
            err = bit - p
            lr = self.lr_fast
            dec = self.decay_fast
            wf = self.w_fast
            for j in range(p4.DIM):
                wf[j] = quantize(dec * wf[j] + lr * err * x[j])
            return False

        # 1. Causal Wald SPRT LLR scoring BEFORE modifying any weights
        if self.steps >= self.warmup_ep and norm2(self.w_slow) > p4.GATED_MIN_NORM:
            self.llr_mem[0] = self._llr_step(self.llr_mem[0], self.w_slow, x, bit)
        for k in range(self.n_skills):
            self.llr_mem[1 + k] = self._llr_step(
                self.llr_mem[1 + k], self.skills[k], x, bit
            )
        self.llr_fast = self._llr_step(self.llr_fast, self.w_fast, x, bit)

        # 2. Symmetric (+1/-1) CUSUM error evidence
        if self.age_fast >= self.warmup_fast:
            if (1 if dot(self.w_fast, x) > 0.0 else 0) != bit:
                self.ev_fast = min(255, self.ev_fast + 1)
            elif self.ev_fast > 0:
                self.ev_fast -= 1

        if self.age_ep >= self.warmup_ep:
            if (1 if dot(self.w_ep, x) > 0.0 else 0) != bit:
                self.ev_ep = min(255, self.ev_ep + 1)
            elif self.ev_ep > 0:
                self.ev_ep -= 1

        # 3. Shadow working buffer (continuous analogue of E003 retain-k)
        if self.ev_fast > 0:
            p_sh = sigmoid(dot(self.w_shadow, x))
            err_sh = bit - p_sh
            for j in range(p4.DIM):
                self.w_shadow[j] = quantize(self.w_shadow[j] + self.lr_fast * err_sh * x[j])
        elif any(v != 0.0 for v in self.w_shadow):
            self.w_shadow = [0.0] * p4.DIM

        # 4. Independent fast, calm-episode, and continuous slow updates
        p_fast = sigmoid(dot(self.w_fast, x))
        err_fast = bit - p_fast
        for j in range(p4.DIM):
            self.w_fast[j] = quantize(
                self.decay_fast * self.w_fast[j] + self.lr_fast * err_fast * x[j]
            )

        if self.ev_ep == 0:
            p_ep = sigmoid(dot(self.w_ep, x))
            err_ep = bit - p_ep
            for j in range(p4.DIM):
                self.w_ep[j] = quantize(self.w_ep[j] + self.lr_fast * err_ep * x[j])

        p_slow = sigmoid(dot(self.w_slow, x))
        err_slow = bit - p_slow
        for j in range(p4.DIM):
            self.w_slow[j] = quantize(
                self.decay_slow * self.w_slow[j] + self.lr_slow * err_slow * x[j]
            )

        self.age_fast = min(65535, self.age_fast + 1)
        self.age_ep = min(65535, self.age_ep + 1)
        self.steps = min(65535, self.steps + 1)

        # 5. Fast shadow promotion and conservative episodic skill consolidation
        reset_fast = False
        if self.age_fast >= self.warmup_fast and self.ev_fast >= self.tau_fast:
            self.w_fast = list(self.w_shadow)
            self.w_shadow = [0.0] * p4.DIM
            self.llr_fast = 0.0
            self.ev_fast = 0
            self.age_fast = 0
            reset_fast = True

        if self.age_ep >= self.warmup_ep and self.ev_ep >= self.tau_ep:
            self._save_skill()
            self.w_ep = list(self.w_fast)
            self.ev_ep = 0
            self.age_ep = 0

        return reset_fast


def estimate_step_ops(model):
    """Deterministic count of scalar arithmetic + exp ops for one predict+observe step."""
    d = p4.DIM
    if isinstance(model, NoContext):
        return 2
    if isinstance(model, Oracle):
        return d
    if isinstance(model, OnlineLinear):
        return 4 * d + 1
    if isinstance(model, GatedMemory):
        if not model.gate_enabled:
            return 4 * d + 1
        active_slow = int(model.steps >= model.warmup_ep)
        ops = d  # predict dot
        ops += (1 + active_slow + model.n_skills) * d  # LLR dot evaluations
        if model.age_fast >= model.warmup_fast:
            ops += d
        if model.age_ep >= model.warmup_ep:
            ops += d
        if model.ev_fast > 0:
            ops += 3 * d + 1  # shadow update
        ops += 3 * d + 1  # w_fast update
        if model.ev_ep == 0:
            ops += 3 * d + 1  # w_ep update
        ops += 3 * d + 1  # w_slow update
        return ops
    raise TypeError(f"unsupported model type: {type(model).__name__}")


def dump_state(model):
    """Serialize recoverable E004 predictor state into compact binary bytes (<= 256 bytes)."""
    if isinstance(model, NoContext):
        bal = float(model.balance)
        if not math.isfinite(bal):
            raise ValueError("non-finite NoContext balance")
        return struct.pack(">Bd", TAG_NOCONTEXT, bal)

    if isinstance(model, Oracle):
        check_context(model.w)
        return struct.pack(f">B{p4.DIM}b", TAG_ORACLE, *model.w)

    if isinstance(model, OnlineLinear):
        if len(model.w) != p4.DIM:
            raise ValueError("invalid OnlineLinear weight dimension")
        return struct.pack(">B", TAG_LINEAR) + _pack_vec(model.w)

    if isinstance(model, GatedMemory):
        if not (0 <= model.n_skills <= model.max_skills <= p4.GATED_MAX_SKILLS):
            raise ValueError("invalid GatedMemory skill counts")
        if model.max_skills == 0 and model.next_slot != 0:
            raise ValueError("invalid next_slot for max_skills=0")
        if model.max_skills > 0 and not (0 <= model.next_slot < model.max_skills):
            raise ValueError("invalid GatedMemory next_slot")
        llrs = [float(model.llr_fast)] + [float(v) for v in model.llr_mem]
        if len(llrs) != 2 + model.max_skills:
            raise ValueError("invalid LLR array length")
        for v in llrs:
            if not math.isfinite(v) or not (0.0 <= v <= model.l_cap + 1e-12):
                raise ValueError("invalid GatedMemory LLR value")
        header = struct.pack(
            ">BBBBBBHHH",
            TAG_GATED,
            model.max_skills,
            model.n_skills,
            model.next_slot,
            model.ev_fast,
            model.ev_ep,
            model.age_fast,
            model.age_ep,
            model.steps,
        )
        llr_bytes = struct.pack(f">{len(llrs)}d", *llrs)
        vec_bytes = (
            _pack_vec(model.w_fast)
            + _pack_vec(model.w_shadow)
            + _pack_vec(model.w_ep)
            + _pack_vec(model.w_slow)
            + b"".join(_pack_vec(model.skills[k]) for k in range(model.n_skills))
        )
        blob = header + llr_bytes + vec_bytes
        if len(blob) > p4.STATE_BYTES:
            raise ValueError(f"GatedMemory state exceeds {p4.STATE_BYTES} bytes")
        return blob

    raise TypeError(f"unsupported model type: {type(model).__name__}")


def restore_state(
    data,
    *,
    decay=p4.NOCONTEXT_DECAY,
    lr=0.08,
    linear_decay=0.96,
    gated_kwargs=None,
):
    """Restore E004 predictor from binary bytes with strict bounds and validity validation."""
    if not isinstance(data, (bytes, bytearray)):
        raise ValueError("state must be bytes")
    blob = bytes(data)
    if not blob or len(blob) > p4.STATE_BYTES:
        raise ValueError("state byte length out of bounds")
    tag = blob[0]

    if tag == TAG_NOCONTEXT:
        if len(blob) != 9:
            raise ValueError("invalid NoContext state length")
        _, balance = struct.unpack(">Bd", blob)
        if not math.isfinite(balance):
            raise ValueError("non-finite NoContext balance")
        m = NoContext(decay=decay)
        m.balance = balance
        return m

    if tag == TAG_ORACLE:
        if len(blob) != 1 + p4.DIM:
            raise ValueError("invalid Oracle state length")
        vals = struct.unpack(f">B{p4.DIM}b", blob)[1:]
        if any(v not in (-1, 1) for v in vals):
            raise ValueError("Oracle weights must be in {-1, +1}")
        return Oracle(vals)

    if tag == TAG_LINEAR:
        if len(blob) != 1 + 2 * p4.DIM:
            raise ValueError("invalid OnlineLinear state length")
        w = _unpack_vec(blob[1:])
        m = OnlineLinear(lr=lr, decay=linear_decay)
        m.w = w
        return m

    if tag == TAG_GATED:
        if len(blob) < 12:
            raise ValueError("truncated GatedMemory header")
        (
            _,
            max_skills,
            n_skills,
            next_slot,
            ev_fast,
            ev_ep,
            age_fast,
            age_ep,
            steps,
        ) = struct.unpack(">BBBBBBHHH", blob[:12])
        if max_skills > p4.GATED_MAX_SKILLS:
            raise ValueError("max_skills exceeds protocol limit")
        if n_skills > max_skills:
            raise ValueError("n_skills exceeds max_skills")
        if max_skills == 0 and next_slot != 0:
            raise ValueError("non-zero next_slot when max_skills is 0")
        if max_skills > 0 and next_slot >= max_skills:
            raise ValueError("next_slot out of range")

        n_llrs = 2 + max_skills
        n_vecs = 4 + n_skills
        vec_size = 2 * p4.DIM
        expected_len = 12 + n_llrs * 8 + n_vecs * vec_size
        if len(blob) != expected_len:
            raise ValueError("GatedMemory state length mismatch")

        kwargs = dict(gated_kwargs or {})
        kwargs["max_skills"] = max_skills
        m = GatedMemory(**kwargs)

        llr_end = 12 + n_llrs * 8
        llrs = struct.unpack(f">{n_llrs}d", blob[12:llr_end])
        for v in llrs:
            if not math.isfinite(v) or not (0.0 <= v <= m.l_cap + 1e-12):
                raise ValueError("GatedMemory LLR value out of bounds")

        vecs = []
        off = llr_end
        for _ in range(n_vecs):
            vecs.append(_unpack_vec(blob[off : off + vec_size]))
            off += vec_size

        m.n_skills = n_skills
        m.next_slot = next_slot
        m.ev_fast = ev_fast
        m.ev_ep = ev_ep
        m.age_fast = age_fast
        m.age_ep = age_ep
        m.steps = steps
        m.llr_fast = llrs[0]
        m.llr_mem = list(llrs[1:])
        m.w_fast = vecs[0]
        m.w_shadow = vecs[1]
        m.w_ep = vecs[2]
        m.w_slow = vecs[3]
        for k in range(n_skills):
            m.skills[k] = vecs[4 + k]
        return m

    raise ValueError(f"unknown state tag: {tag}")
