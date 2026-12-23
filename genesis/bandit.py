"""E005a partial-feedback contextual bandit models, multiplicity-corrected SPRT gate, and 512-byte codec."""
import math
import struct

from genesis import protocol5a as p5
from genesis.memory import check_bit

TAG_RANDOM = 1
TAG_NOCONTEXT = 2
TAG_ORACLE = 3
TAG_LINEAR = 4
TAG_GATED = 5

MAT_SIZE = p5.K_ARMS * p5.DIM
MAX_Q_WEIGHT = int(round(p5.W_CLIP * p5.Q_SCALE))


def check_context(x):
    if not isinstance(x, (tuple, list)) or len(x) != p5.DIM:
        raise ValueError(f"context must have length {p5.DIM}")
    for v in x:
        if type(v) is not int or v not in (-1, 1):
            raise ValueError("context entries must be integer -1 or 1")


def check_action(action):
    if type(action) is not int or not (0 <= action < p5.K_ARMS):
        raise ValueError(f"action must be an integer in [0, {p5.K_ARMS - 1}]")


def sigmoid(z):
    if z > p5.LOGIT_CLIP:
        z = p5.LOGIT_CLIP
    elif z < -p5.LOGIT_CLIP:
        z = -p5.LOGIT_CLIP
    return 1.0 / (1.0 + math.exp(-z))


def dot(a, b):
    s = 0.0
    for x, y in zip(a, b):
        s += x * y
    return s


def mat_norm2(W):
    return math.sqrt(sum(v * v for row in W for v in row))


def mat_dot(A, B):
    s = 0.0
    for ra, rb in zip(A, B):
        for a, b in zip(ra, rb):
            s += a * b
    return s


def quantize(v):
    if v > p5.W_CLIP:
        v = p5.W_CLIP
    elif v < -p5.W_CLIP:
        v = -p5.W_CLIP
    return round(v * p5.Q_SCALE) / p5.Q_SCALE


def _pack_mat(W):
    if len(W) != p5.K_ARMS or any(len(row) != p5.DIM for row in W):
        raise ValueError("invalid bandit weight matrix shape")
    qs = []
    for row in W:
        for v in row:
            if not math.isfinite(v):
                raise ValueError("non-finite weight value")
            q = int(round(v * p5.Q_SCALE))
            if q < -MAX_Q_WEIGHT or q > MAX_Q_WEIGHT:
                raise ValueError("weight out of quantized bounds")
            qs.append(q)
    return struct.pack(f">{MAT_SIZE}h", *qs)


def _unpack_mat(buf):
    qs = struct.unpack(f">{MAT_SIZE}h", buf)
    for q in qs:
        if q < -MAX_Q_WEIGHT or q > MAX_Q_WEIGHT:
            raise ValueError("quantized weight out of bounds")
    return [
        [qs[a * p5.DIM + j] / p5.Q_SCALE for j in range(p5.DIM)]
        for a in range(p5.K_ARMS)
    ]


def _check_finite_range(name, val, lo, hi, *, lo_inclusive=False):
    if (
        isinstance(val, bool)
        or not isinstance(val, (int, float))
        or not math.isfinite(val)
    ):
        raise ValueError(f"{name} must be a finite number")
    ok_lo = (val >= lo) if lo_inclusive else (val > lo)
    if not (ok_lo and val <= hi):
        raise ValueError(f"{name} out of valid range")


class RandomBandit:
    """Deterministic round-robin lower bound (uniform 25% arm coverage, read-only choose_action)."""

    def __init__(self):
        self.step = 0

    def choose_action(self, x):
        check_context(x)
        return self.step % p5.K_ARMS

    def observe_feedback(self, x, action, reward):
        check_context(x)
        check_action(action)
        check_bit(reward)
        self.step = (self.step + 1) & 0xFFFF
        return False


class NoContextBandit:
    """Pinned Garivier-Moulines Discounted UCB ignoring context x."""

    def __init__(self, decay=p5.NOCONTEXT_DECAY, c_ucb=p5.NOCONTEXT_UCB):
        _check_finite_range("decay", decay, 0.0, 1.0)
        _check_finite_range("c_ucb", c_ucb, 0.0, 10.0, lo_inclusive=True)
        self.decay = float(decay)
        self.c_ucb = float(c_ucb)
        self.n = [0.0] * p5.K_ARMS
        self.r = [0.0] * p5.K_ARMS

    def choose_action(self, x):
        check_context(x)
        tot = max(2.0, sum(self.n))
        log_tot = math.log(tot)
        best_a = 0
        best_score = -1e18
        for a in range(p5.K_ARMS):
            mean_r = (self.r[a] + 0.5) / (self.n[a] + 1.0)
            bonus = self.c_ucb * math.sqrt(log_tot / (self.n[a] + 1.0))
            sc = mean_r + bonus
            if sc > best_score:
                best_score = sc
                best_a = a
        return best_a

    def observe_feedback(self, x, action, reward):
        check_context(x)
        check_action(action)
        check_bit(reward)
        dec = self.decay
        for a in range(p5.K_ARMS):
            self.n[a] *= dec
            self.r[a] *= dec
        self.n[action] += 1.0
        self.r[action] += reward
        return False


class OracleBandit:
    """Theoretical upper bound knowing the true target arm reward matrix."""

    def __init__(self, W_true):
        if not isinstance(W_true, (tuple, list)) or len(W_true) != p5.K_ARMS:
            raise ValueError(f"W_true must have {p5.K_ARMS} arms")
        for row in W_true:
            check_context(row)
        self.W = tuple(tuple(row) for row in W_true)

    def choose_action(self, x):
        check_context(x)
        return max(range(p5.K_ARMS), key=lambda a: (dot(self.W[a], x), -a))

    def observe_feedback(self, x, action, reward):
        check_context(x)
        check_action(action)
        check_bit(reward)
        return False


class OnlineLinearBandit:
    """Discounted Linear Logistic UCB contextual bandit (scratch, shuffled, naive_transfer)."""

    def __init__(self, lr=0.25, decay=0.96, c_ucb=0.15):
        _check_finite_range("lr", lr, 0.0, 10.0)
        _check_finite_range("decay", decay, 0.0, 1.0)
        _check_finite_range("c_ucb", c_ucb, 0.0, 10.0, lo_inclusive=True)
        self.lr = float(lr)
        self.decay = float(decay)
        self.c_ucb = float(c_ucb)
        self.W = [[0.0] * p5.DIM for _ in range(p5.K_ARMS)]
        self.n = [0.0] * p5.K_ARMS

    def choose_action(self, x):
        check_context(x)
        tot = max(2.0, sum(self.n))
        log_tot = math.log(tot)
        best_a = 0
        best_score = -1e18
        for a in range(p5.K_ARMS):
            p = sigmoid(dot(self.W[a], x))
            bonus = self.c_ucb * math.sqrt(log_tot / (self.n[a] + 1.0))
            sc = p + bonus
            if sc > best_score:
                best_score = sc
                best_a = a
        return best_a

    def observe_feedback(self, x, action, reward):
        check_context(x)
        check_action(action)
        check_bit(reward)
        dec = self.decay
        for a in range(p5.K_ARMS):
            self.n[a] *= dec
            if a != action and dec < 1.0:
                wa = self.W[a]
                for j in range(p5.DIM):
                    wa[j] = quantize(dec * wa[j])
        wa = self.W[action]
        err = reward - sigmoid(dot(wa, x))
        lr = self.lr
        for j in range(p5.DIM):
            wa[j] = quantize(dec * wa[j] + lr * err * x[j])
        self.n[action] += 1.0
        return False


class GatedBandit:
    """Complementary Learning Bandit under strict partial feedback (peak 476B <= 512B).

    - Slow consensus W_slow + K=4 episodic skill bank skills[0..K-1]
    - Fast working memory W_fast + shadow buffer W_shadow + UCB counts n_fast
    - Improvement 1: Multiplicity-corrected skill gate l_gate + mult_c * ln(n_skills + 1)
    - Improvement 2: Stability-aware CUSUM shift promotion resetting BOTH W_fast <- W_shadow AND n_fast <- 0
    - gate_enabled=False reduces bit-for-bit identically to OnlineLinearBandit(lr_fast, decay_fast, c_ucb).
    """

    def __init__(
        self,
        lr_fast=p5.GATED_LR_FAST,
        decay_fast=0.97,
        c_ucb=p5.GATED_UCB,
        lr_slow=p5.GATED_LR_SLOW,
        decay_slow=p5.GATED_DECAY_SLOW,
        l_gate=2.0,
        l_headroom=p5.GATED_LLR_HEADROOM,
        mult_c=p5.GATED_MULT_C,
        tau_fast=3,
        tau_ep=p5.GATED_TAU_EP,
        warmup_fast=p5.GATED_WARMUP_FAST,
        warmup_ep=p5.GATED_WARMUP_EP,
        max_skills=p5.GATED_MAX_SKILLS,
        gate_enabled=True,
    ):
        if type(max_skills) is not int or not (0 <= max_skills <= p5.GATED_MAX_SKILLS):
            raise ValueError(f"max_skills must be in [0, {p5.GATED_MAX_SKILLS}]")
        if type(tau_fast) is not int or not (1 <= tau_fast <= 255):
            raise ValueError("tau_fast must be in [1, 255]")
        if type(tau_ep) is not int or not (1 <= tau_ep <= 255):
            raise ValueError("tau_ep must be in [1, 255]")
        if type(warmup_fast) is not int or warmup_fast < 1:
            raise ValueError("warmup_fast must be positive int")
        if type(warmup_ep) is not int or warmup_ep < 1:
            raise ValueError("warmup_ep must be positive int")
        if type(gate_enabled) is not bool:
            raise ValueError("gate_enabled must be bool")
        _check_finite_range("lr_fast", lr_fast, 0.0, 10.0)
        _check_finite_range("decay_fast", decay_fast, 0.0, 1.0)
        _check_finite_range("c_ucb", c_ucb, 0.0, 10.0, lo_inclusive=True)
        _check_finite_range("lr_slow", lr_slow, 0.0, 10.0)
        _check_finite_range("decay_slow", decay_slow, 0.0, 1.0)
        _check_finite_range("l_gate", l_gate, 0.0, 100.0)
        _check_finite_range("l_headroom", l_headroom, 0.0, 100.0)
        _check_finite_range("mult_c", mult_c, 0.0, 20.0, lo_inclusive=True)

        self.lr_fast = float(lr_fast)
        self.decay_fast = float(decay_fast)
        self.c_ucb = float(c_ucb)
        self.lr_slow = float(lr_slow)
        self.decay_slow = float(decay_slow)
        self.l_gate = float(l_gate)
        self.mult_c = float(mult_c)
        self.l_cap = (
            float(l_gate)
            + float(l_headroom)
            + float(mult_c) * math.log(max_skills + 1)
        )
        self.tau_fast = tau_fast
        self.tau_ep = tau_ep
        self.warmup_fast = warmup_fast
        self.warmup_ep = warmup_ep
        self.max_skills = max_skills
        self.gate_enabled = gate_enabled

        self.W_fast = [[0.0] * p5.DIM for _ in range(p5.K_ARMS)]
        self.W_shadow = [[0.0] * p5.DIM for _ in range(p5.K_ARMS)]
        self.W_ep = [[0.0] * p5.DIM for _ in range(p5.K_ARMS)]
        self.W_slow = [[0.0] * p5.DIM for _ in range(p5.K_ARMS)]
        self.skills = [
            [[0.0] * p5.DIM for _ in range(p5.K_ARMS)] for _ in range(max_skills)
        ]
        self.n_fast = [0.0] * p5.K_ARMS
        self.n_skills = 0
        self.next_slot = 0
        self.llr_mem = [0.0] * (1 + max_skills)
        self.llr_fast = 0.0
        self.ev_fast = 0
        self.ev_ep = 0
        self.age_fast = 0
        self.age_ep = 0
        self.steps = 0

    def _select_model(self):
        if not self.gate_enabled:
            return False, self.W_fast
        best_margin = 0.0
        best_W = None
        if self.steps >= self.warmup_ep and mat_norm2(self.W_slow) > p5.GATED_MIN_NORM:
            if self.llr_mem[0] >= self.l_gate and self.llr_mem[0] > self.llr_fast:
                best_margin = self.llr_mem[0] - self.l_gate
                best_W = self.W_slow
        if self.n_skills > 0:
            sk_thresh = self.l_gate + self.mult_c * math.log(self.n_skills + 1)
            for k in range(self.n_skills):
                if mat_norm2(self.skills[k]) > p5.GATED_MIN_NORM:
                    lk = self.llr_mem[1 + k]
                    if lk >= sk_thresh and lk > self.llr_fast:
                        margin = lk - sk_thresh
                        if best_W is None or margin > best_margin:
                            best_margin = margin
                            best_W = self.skills[k]
        if best_W is not None:
            return True, best_W
        return False, self.W_fast

    def routed_to_slow(self):
        return self._select_model()[0]

    def choose_action(self, x):
        check_context(x)
        is_slow, W = self._select_model()
        if is_slow:
            return max(range(p5.K_ARMS), key=lambda a: (dot(W[a], x), -a))
        tot = max(2.0, sum(self.n_fast))
        log_tot = math.log(tot)
        best_a = 0
        best_score = -1e18
        for a in range(p5.K_ARMS):
            p = sigmoid(dot(W[a], x))
            bonus = self.c_ucb * math.sqrt(log_tot / (self.n_fast[a] + 1.0))
            sc = p + bonus
            if sc > best_score:
                best_score = sc
                best_a = a
        return best_a

    def _llr_step(self, cur, W, x, action, reward):
        z = dot(W[action], x)
        if z == 0.0:
            return cur
        hit = (1 if z > 0.0 else 0) == reward
        nxt = cur + (p5.GATED_LLR_HIT if hit else p5.GATED_LLR_MISS)
        if nxt < 0.0:
            return 0.0
        if nxt > self.l_cap:
            return self.l_cap
        return nxt

    def _save_skill(self):
        if self.max_skills == 0:
            return
        n = mat_norm2(self.W_ep)
        if n < p5.GATED_MIN_SAVE_NORM:
            return
        scale = p5.GATED_SKILL_NORM / n
        proto = [[quantize(v * scale) for v in row] for row in self.W_ep]
        pnorm = mat_norm2(proto)

        best_k = None
        best_cos = p5.GATED_DEDUP_COS
        for k in range(self.n_skills):
            sn = mat_norm2(self.skills[k])
            if sn > 1e-9 and pnorm > 1e-9:
                c = mat_dot(proto, self.skills[k]) / (pnorm * sn)
                if c > best_cos:
                    best_cos = c
                    best_k = k

        if best_k is not None:
            for a in range(p5.K_ARMS):
                for j in range(p5.DIM):
                    self.skills[best_k][a][j] = quantize(
                        0.5 * self.skills[best_k][a][j] + 0.5 * proto[a][j]
                    )
        elif self.n_skills < self.max_skills:
            self.skills[self.n_skills] = proto
            self.llr_mem[1 + self.n_skills] = 0.0
            self.n_skills += 1
        else:
            self.skills[self.next_slot] = proto
            self.llr_mem[1 + self.next_slot] = 0.0
            self.next_slot = (self.next_slot + 1) % self.max_skills

    def observe_feedback(self, x, action, reward):
        check_context(x)
        check_action(action)
        check_bit(reward)
        if not self.gate_enabled:
            dec = self.decay_fast
            for a in range(p5.K_ARMS):
                self.n_fast[a] *= dec
                if a != action and dec < 1.0:
                    wa = self.W_fast[a]
                    for j in range(p5.DIM):
                        wa[j] = quantize(dec * wa[j])
            wa = self.W_fast[action]
            err = reward - sigmoid(dot(wa, x))
            lr = self.lr_fast
            for j in range(p5.DIM):
                wa[j] = quantize(dec * wa[j] + lr * err * x[j])
            self.n_fast[action] += 1.0
            return False

        # 1. Causal off-policy Wald SPRT scoring on ONLY the chosen arm's observed feedback
        if self.steps >= self.warmup_ep and mat_norm2(self.W_slow) > p5.GATED_MIN_NORM:
            self.llr_mem[0] = self._llr_step(
                self.llr_mem[0], self.W_slow, x, action, reward
            )
        for k in range(self.n_skills):
            self.llr_mem[1 + k] = self._llr_step(
                self.llr_mem[1 + k], self.skills[k], x, action, reward
            )
        self.llr_fast = self._llr_step(self.llr_fast, self.W_fast, x, action, reward)

        # 2. Symmetric (+1/-1) CUSUM reward-prediction error evidence
        if self.age_fast >= self.warmup_fast:
            if (1 if dot(self.W_fast[action], x) > 0.0 else 0) != reward:
                self.ev_fast = min(255, self.ev_fast + 1)
            elif self.ev_fast > 0:
                self.ev_fast -= 1

        if self.age_ep >= self.warmup_ep:
            if (1 if dot(self.W_ep[action], x) > 0.0 else 0) != reward:
                self.ev_ep = min(255, self.ev_ep + 1)
            elif self.ev_ep > 0:
                self.ev_ep -= 1

        # 3. Shadow working buffer update on suspect steps
        if self.ev_fast > 0:
            ws = self.W_shadow[action]
            err_s = reward - sigmoid(dot(ws, x))
            for j in range(p5.DIM):
                ws[j] = quantize(ws[j] + self.lr_fast * err_s * x[j])
        elif any(v != 0.0 for row in self.W_shadow for v in row):
            self.W_shadow = [[0.0] * p5.DIM for _ in range(p5.K_ARMS)]

        # 4. Fast working memory update (decay all arms, gradient on chosen arm only)
        dec = self.decay_fast
        for a in range(p5.K_ARMS):
            self.n_fast[a] *= dec
            if a != action and dec < 1.0:
                wa = self.W_fast[a]
                for j in range(p5.DIM):
                    wa[j] = quantize(dec * wa[j])
        wa = self.W_fast[action]
        err_f = reward - sigmoid(dot(wa, x))
        for j in range(p5.DIM):
            wa[j] = quantize(dec * wa[j] + self.lr_fast * err_f * x[j])
        self.n_fast[action] += 1.0

        # 5. Calm episode prototype W_ep update (frozen whenever ev_ep > 0)
        if self.ev_ep == 0:
            we = self.W_ep[action]
            err_e = reward - sigmoid(dot(we, x))
            for j in range(p5.DIM):
                we[j] = quantize(we[j] + self.lr_fast * err_e * x[j])

        # 6. Continuous slow cross-task consensus W_slow update
        wsl = self.W_slow[action]
        err_sl = reward - sigmoid(dot(wsl, x))
        for j in range(p5.DIM):
            wsl[j] = quantize(self.decay_slow * wsl[j] + self.lr_slow * err_sl * x[j])

        self.age_fast = min(65535, self.age_fast + 1)
        self.age_ep = min(65535, self.age_ep + 1)
        self.steps = min(65535, self.steps + 1)

        # 7a. Shift promotion: W_shadow -> W_fast AND reset UCB counts to re-open exploration
        reset_fast = False
        if self.age_fast >= self.warmup_fast and self.ev_fast >= self.tau_fast:
            self.W_fast = [list(row) for row in self.W_shadow]
            self.W_shadow = [[0.0] * p5.DIM for _ in range(p5.K_ARMS)]
            self.n_fast = [0.0] * p5.K_ARMS
            self.llr_fast = 0.0
            self.ev_fast = 0
            self.age_fast = 0
            reset_fast = True

        # 7b. Conservative episodic consolidation
        if self.age_ep >= self.warmup_ep and self.ev_ep >= self.tau_ep:
            self._save_skill()
            self.W_ep = [list(row) for row in self.W_fast]
            self.ev_ep = 0
            self.age_ep = 0

        return reset_fast


def estimate_step_ops(model):
    """Deterministic count of scalar arithmetic + exp/sqrt ops for one choose_action + observe_feedback step."""
    k = p5.K_ARMS
    d = p5.DIM
    if isinstance(model, RandomBandit):
        return 2
    if isinstance(model, NoContextBandit):
        return 4 * k + 1 + 2 * k  # UCB arm scoring + decay/update
    if isinstance(model, OracleBandit):
        return k * d
    if isinstance(model, OnlineLinearBandit):
        # choose: k*(d + 3) + 1; observe: k decay counts + (k-1)*d weight decays (if dec<1) + (3*d+1) chosen arm
        dec_ops = (k - 1) * d if model.decay < 1.0 else 0
        return k * (d + 3) + 1 + k + dec_ops + 3 * d + 1
    if isinstance(model, GatedBandit):
        if not model.gate_enabled:
            dec_ops = (k - 1) * d if model.decay_fast < 1.0 else 0
            return k * (d + 3) + 1 + k + dec_ops + 3 * d + 1
        is_slow = model.routed_to_slow()
        ops = k * d if is_slow else (k * (d + 3) + 1)
        active_slow = int(model.steps >= model.warmup_ep)
        ops += (1 + active_slow + model.n_skills) * d  # SPRT single-arm dot evaluations
        if model.age_fast >= model.warmup_fast:
            ops += d
        if model.age_ep >= model.warmup_ep:
            ops += d
        if model.ev_fast > 0:
            ops += 3 * d + 1
        dec_ops = (k - 1) * d if model.decay_fast < 1.0 else 0
        ops += k + dec_ops + 3 * d + 1  # W_fast update
        if model.ev_ep == 0:
            ops += 3 * d + 1  # W_ep update
        ops += 3 * d + 1  # W_slow update
        return ops
    raise TypeError(f"unsupported bandit type: {type(model).__name__}")


def dump_state(model):
    """Serialize recoverable E005a bandit state into compact binary bytes (<= 512 bytes)."""
    if isinstance(model, RandomBandit):
        if type(model.step) is not int or not (0 <= model.step <= 65535):
            raise ValueError("invalid RandomBandit step")
        return struct.pack(">BH", TAG_RANDOM, model.step)

    if isinstance(model, NoContextBandit):
        if len(model.n) != p5.K_ARMS or len(model.r) != p5.K_ARMS:
            raise ValueError("invalid NoContextBandit array lengths")
        vals = [float(x) for x in model.n] + [float(x) for x in model.r]
        for i in range(p5.K_ARMS):
            ni, ri = vals[i], vals[p5.K_ARMS + i]
            if not (math.isfinite(ni) and math.isfinite(ri) and ni >= 0.0 and 0.0 <= ri <= ni + 1e-9):
                raise ValueError("invalid NoContextBandit counts/rewards")
        return struct.pack(f">B{2 * p5.K_ARMS}d", TAG_NOCONTEXT, *vals)

    if isinstance(model, OracleBandit):
        flat = [v for row in model.W for v in row]
        if len(flat) != MAT_SIZE or any(type(v) is not int or v not in (-1, 1) for v in flat):
            raise ValueError("invalid OracleBandit weights")
        return struct.pack(f">B{MAT_SIZE}b", TAG_ORACLE, *flat)

    if isinstance(model, OnlineLinearBandit):
        if len(model.n) != p5.K_ARMS:
            raise ValueError("invalid OnlineLinearBandit arm counts")
        ns = [float(x) for x in model.n]
        if any(not math.isfinite(x) or x < 0.0 for x in ns):
            raise ValueError("invalid OnlineLinearBandit arm count values")
        return struct.pack(f">B{p5.K_ARMS}d", TAG_LINEAR, *ns) + _pack_mat(model.W)

    if isinstance(model, GatedBandit):
        if (
            type(model.max_skills) is not int
            or type(model.n_skills) is not int
            or type(model.next_slot) is not int
            or not (0 <= model.n_skills <= model.max_skills <= p5.GATED_MAX_SKILLS)
        ):
            raise ValueError("invalid GatedBandit skill counts")
        if model.max_skills == 0 and model.next_slot != 0:
            raise ValueError("invalid next_slot when max_skills=0")
        if model.max_skills > 0 and not (0 <= model.next_slot < model.max_skills):
            raise ValueError("invalid GatedBandit next_slot")
        if (
            type(model.ev_fast) is not int
            or not (0 <= model.ev_fast <= 255)
            or type(model.ev_ep) is not int
            or not (0 <= model.ev_ep <= 255)
            or type(model.age_fast) is not int
            or not (0 <= model.age_fast <= 65535)
            or type(model.age_ep) is not int
            or not (0 <= model.age_ep <= 65535)
            or type(model.steps) is not int
            or not (0 <= model.steps <= 65535)
        ):
            raise ValueError("invalid GatedBandit counter bounds")
        ns = [float(x) for x in model.n_fast]
        if len(ns) != p5.K_ARMS or any(not math.isfinite(x) or x < 0.0 for x in ns):
            raise ValueError("invalid GatedBandit n_fast values")
        llrs = [float(model.llr_fast)] + [float(v) for v in model.llr_mem]
        if len(llrs) != 2 + model.max_skills:
            raise ValueError("invalid GatedBandit LLR length")
        if any(not math.isfinite(v) or not (0.0 <= v <= model.l_cap + 1e-12) for v in llrs):
            raise ValueError("invalid GatedBandit LLR value")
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
        n_bytes = struct.pack(f">{p5.K_ARMS}d", *ns)
        llr_bytes = struct.pack(f">{len(llrs)}d", *llrs)
        mat_bytes = (
            _pack_mat(model.W_fast)
            + _pack_mat(model.W_shadow)
            + _pack_mat(model.W_ep)
            + _pack_mat(model.W_slow)
            + b"".join(_pack_mat(model.skills[k]) for k in range(model.n_skills))
        )
        blob = header + n_bytes + llr_bytes + mat_bytes
        if len(blob) > p5.STATE_BYTES:
            raise ValueError(f"GatedBandit state exceeds {p5.STATE_BYTES} bytes")
        return blob

    raise TypeError(f"unsupported bandit type: {type(model).__name__}")


def restore_state(
    data,
    *,
    nocontext_decay=p5.NOCONTEXT_DECAY,
    nocontext_ucb=p5.NOCONTEXT_UCB,
    lr=0.25,
    decay=0.96,
    c_ucb=0.15,
    gated_kwargs=None,
):
    """Restore E005a bandit from binary bytes with strict bounds and validity validation."""
    if not isinstance(data, (bytes, bytearray)):
        raise ValueError("state must be bytes")
    blob = bytes(data)
    if not blob or len(blob) > p5.STATE_BYTES:
        raise ValueError("state byte length out of bounds")
    tag = blob[0]

    if tag == TAG_RANDOM:
        if len(blob) != 3:
            raise ValueError("invalid RandomBandit state length")
        _, step = struct.unpack(">BH", blob)
        m = RandomBandit()
        m.step = step
        return m

    if tag == TAG_NOCONTEXT:
        expected = 1 + 2 * p5.K_ARMS * 8
        if len(blob) != expected:
            raise ValueError("invalid NoContextBandit state length")
        vals = struct.unpack(f">B{2 * p5.K_ARMS}d", blob)[1:]
        ns = list(vals[: p5.K_ARMS])
        rs = list(vals[p5.K_ARMS :])
        for ni, ri in zip(ns, rs):
            if not (math.isfinite(ni) and math.isfinite(ri) and ni >= 0.0 and 0.0 <= ri <= ni + 1e-9):
                raise ValueError("invalid NoContextBandit counts/rewards")
        m = NoContextBandit(decay=nocontext_decay, c_ucb=nocontext_ucb)
        m.n = ns
        m.r = rs
        return m

    if tag == TAG_ORACLE:
        if len(blob) != 1 + MAT_SIZE:
            raise ValueError("invalid OracleBandit state length")
        vals = struct.unpack(f">B{MAT_SIZE}b", blob)[1:]
        if any(v not in (-1, 1) for v in vals):
            raise ValueError("OracleBandit weights must be in {-1, +1}")
        W = tuple(
            tuple(vals[a * p5.DIM + j] for j in range(p5.DIM))
            for a in range(p5.K_ARMS)
        )
        return OracleBandit(W)

    if tag == TAG_LINEAR:
        n_end = 1 + p5.K_ARMS * 8
        if len(blob) != n_end + 2 * MAT_SIZE:
            raise ValueError("invalid OnlineLinearBandit state length")
        ns = list(struct.unpack(f">B{p5.K_ARMS}d", blob[:n_end])[1:])
        if any(not math.isfinite(x) or x < 0.0 for x in ns):
            raise ValueError("invalid OnlineLinearBandit arm counts")
        W = _unpack_mat(blob[n_end:])
        m = OnlineLinearBandit(lr=lr, decay=decay, c_ucb=c_ucb)
        m.n = ns
        m.W = W
        return m

    if tag == TAG_GATED:
        if len(blob) < 12:
            raise ValueError("truncated GatedBandit header")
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
        if max_skills > p5.GATED_MAX_SKILLS:
            raise ValueError("max_skills exceeds protocol limit")
        if n_skills > max_skills:
            raise ValueError("n_skills exceeds max_skills")
        if max_skills == 0 and next_slot != 0:
            raise ValueError("non-zero next_slot when max_skills is 0")
        if max_skills > 0 and next_slot >= max_skills:
            raise ValueError("next_slot out of range")

        n_llrs = 2 + max_skills
        n_mats = 4 + n_skills
        mat_bytes_len = 2 * MAT_SIZE
        n_end = 12 + p5.K_ARMS * 8
        llr_end = n_end + n_llrs * 8
        expected_len = llr_end + n_mats * mat_bytes_len
        if len(blob) != expected_len:
            raise ValueError("GatedBandit state length mismatch")

        kwargs = dict(gated_kwargs or {})
        kwargs["max_skills"] = max_skills
        m = GatedBandit(**kwargs)

        ns = list(struct.unpack(f">{p5.K_ARMS}d", blob[12:n_end]))
        if any(not math.isfinite(x) or x < 0.0 for x in ns):
            raise ValueError("invalid GatedBandit n_fast values")

        llrs = struct.unpack(f">{n_llrs}d", blob[n_end:llr_end])
        if any(not math.isfinite(v) or not (0.0 <= v <= m.l_cap + 1e-12) for v in llrs):
            raise ValueError("GatedBandit LLR value out of bounds")

        mats = []
        off = llr_end
        for _ in range(n_mats):
            mats.append(_unpack_mat(blob[off : off + mat_bytes_len]))
            off += mat_bytes_len

        m.n_skills = n_skills
        m.next_slot = next_slot
        m.ev_fast = ev_fast
        m.ev_ep = ev_ep
        m.age_fast = age_fast
        m.age_ep = age_ep
        m.steps = steps
        m.n_fast = ns
        m.llr_fast = llrs[0]
        m.llr_mem = list(llrs[1:])
        m.W_fast = mats[0]
        m.W_shadow = mats[1]
        m.W_ep = mats[2]
        m.W_slow = mats[3]
        for k in range(n_skills):
            m.skills[k] = mats[4 + k]
        return m

    raise ValueError(f"unknown state tag: {tag}")
