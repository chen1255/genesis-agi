"""E005b action-conditioned dynamic world models, in-simulation Value Iteration planner, and 640-byte state codec."""
import math
import struct

from genesis import protocol5b as p5b

TAG_RANDOM = 1
TAG_MODEL_FREE = 2
TAG_ORACLE = 3
TAG_TABULAR = 4
TAG_GATED = 5

TAB_SIZE = p5b.N_ZONES * p5b.N_ACTIONS * p5b.N_MOVES  # 60
ZA_SIZE = p5b.N_ZONES * p5b.N_ACTIONS                 # 12
SIMP_BYTES = ZA_SIZE * (p5b.N_MOVES - 1)              # 48
MF_SIZE = p5b.N_STATES * p5b.N_ACTIONS                # 72
MAX_Q_VAL = int(round(p5b.Q_VAL_CLIP * p5b.Q_VAL_SCALE))  # 16384

_S_RANDOM = struct.Struct(">BH")
_S_MF = struct.Struct(f">B{MF_SIZE}h{MF_SIZE}H")
_S_ORACLE = struct.Struct(f">B{ZA_SIZE}B")
_S_TAB = struct.Struct(f">B{TAB_SIZE}H")
_S_GATED_HDR = struct.Struct(">BBBBBBBBHHHHH")
_S_MAT60H = struct.Struct(f">{TAB_SIZE}H")
_S_MAT60B = struct.Struct(f">{TAB_SIZE}B")
_S_SIMP48 = struct.Struct(f">{SIMP_BYTES}B")
_S_LLR = {k: struct.Struct(f">{2 + k}d") for k in range(p5b.GATED_MAX_SKILLS + 1)}

UNIFORM_MOVES = (0.2, 0.2, 0.2, 0.2, 0.2)
UNIFORM_TABLE = tuple(
    tuple(UNIFORM_MOVES for _ in range(p5b.N_ACTIONS))
    for _ in range(p5b.N_ZONES)
)
VI_BASE_OPS = (p5b.H_PLAN * (p5b.N_STATES - 1) + 1) * p5b.N_ACTIONS * 10


def check_state(state):
    if type(state) is not int or not (0 <= state < p5b.N_STATES):
        raise ValueError(f"state must be an integer in [0, {p5b.N_STATES - 1}]")


def check_action(action):
    if type(action) is not int or not (0 <= action < p5b.N_ACTIONS):
        raise ValueError(f"action must be an integer in [0, {p5b.N_ACTIONS - 1}]")


def check_goal_hazards(goal, hazards):
    check_state(goal)
    if not isinstance(hazards, (set, frozenset, tuple, list)):
        raise ValueError("hazards must be a collection of valid states")
    for h in hazards:
        check_state(h)
        if h == goal:
            raise ValueError("goal cannot also be a hazard")


def move_from_transition(state, next_state):
    check_state(state)
    check_state(next_state)
    nxt = p5b.NEXT_STATE[state]
    if nxt[0] == next_state:
        return 0
    if nxt[1] == next_state:
        return 1
    if nxt[2] == next_state:
        return 2
    if nxt[3] == next_state:
        return 3
    if nxt[4] == next_state:
        return 4
    raise ValueError(f"unreachable 1-step transition: {state} -> {next_state}")


def check_transition(transition):
    if not isinstance(transition, (tuple, list)) or len(transition) != 4:
        raise ValueError("transition must be a 4-tuple (state, action, reward, next_state)")
    s, a, r, ns = transition
    check_state(s)
    check_action(a)
    if isinstance(r, bool) or not isinstance(r, (int, float)) or not math.isfinite(r):
        raise ValueError("reward must be a finite number")
    m = move_from_transition(s, ns)
    return s, a, float(r), ns, m


def _check_finite_range(name, val, lo, hi, *, lo_inclusive=False):
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
        raise ValueError(f"{name} must be a finite number")
    ok_lo = (val >= lo) if lo_inclusive else (val > lo)
    if not (ok_lo and val <= hi):
        raise ValueError(f"{name} out of valid range")


def quantize_cnt(v):
    if v <= 0.0:
        return 0.0
    if v >= p5b.MAX_CNT:
        return p5b.MAX_CNT
    return round(v * p5b.Q_CNT) / p5b.Q_CNT


def quantize_q(v):
    if v > p5b.Q_VAL_CLIP:
        v = p5b.Q_VAL_CLIP
    elif v < -p5b.Q_VAL_CLIP:
        v = -p5b.Q_VAL_CLIP
    return round(v * p5b.Q_VAL_SCALE) / p5b.Q_VAL_SCALE


def quantize_simplex(probs):
    """Quantize a 5-element probability vector onto the exact 255-grid simplex (deterministic)."""
    raw = [max(0.0, float(v)) for v in probs]
    s = sum(raw)
    if not math.isfinite(s) or s <= 0.0:
        return [51 / 255.0] * p5b.N_MOVES
    scaled = [v * p5b.SIMPLEX_SCALE / s for v in raw]
    ints = [int(math.floor(x)) for x in scaled]
    rem = p5b.SIMPLEX_SCALE - sum(ints)
    order = sorted(range(p5b.N_MOVES), key=lambda i: (-(scaled[i] - ints[i]), i))
    for i in order[:rem]:
        ints[i] += 1
    return [v / p5b.SIMPLEX_SCALE for v in ints]


def _moves_to_state_dist(state, move_probs):
    dist = [0.0] * p5b.N_STATES
    nxt = p5b.NEXT_STATE[state]
    for m in range(p5b.N_MOVES):
        dist[nxt[m]] += move_probs[m]
    return tuple(dist)


def regime_to_probs(regime):
    """Expand a 3x4 canonical/permuted regime matrix into exact 3x4x5 transition probabilities."""
    out = []
    for z in range(p5b.N_ZONES):
        zr = []
        for a in range(p5b.N_ACTIONS):
            row = [p5b.P_SLIP] * p5b.N_MOVES
            row[regime[z][a]] = p5b.P_MAIN
            zr.append(tuple(row))
        out.append(tuple(zr))
    return tuple(out)


def plan_action(probs, counts, state, goal, hazards, c_exp=0.0):
    """Deterministic, read-only bounded Value Iteration strictly inside the model's simulated dynamics."""
    check_state(state)
    check_goal_hazards(goal, hazards)

    rews = [p5b.STEP_COST] * p5b.N_STATES
    rews[goal] = p5b.GOAL_REW
    for h in hazards:
        rews[h] = p5b.HAZ_REW

    if c_exp > 0.0 and counts is not None:
        bon = tuple(
            tuple(c_exp / math.sqrt(counts[z][a] + 1.0) for a in range(p5b.N_ACTIONS))
            for z in range(p5b.N_ZONES)
        )
    else:
        bon = ((0.0, 0.0, 0.0, 0.0),) * p5b.N_ZONES

    # Pre-unpack per-zone probability rows & bonuses once (3 zones -> zero subscripting in inner loop)
    zone_rows = []
    for z in range(p5b.N_ZONES):
        pz0, pz1, pz2, pz3 = probs[z]
        bz0, bz1, bz2, bz3 = bon[z]
        zone_rows.append((
            pz0[0], pz0[1], pz0[2], pz0[3], pz0[4], bz0,
            pz1[0], pz1[1], pz1[2], pz1[3], pz1[4], bz1,
            pz2[0], pz2[1], pz2[2], pz2[3], pz2[4], bz2,
            pz3[0], pz3[1], pz3[2], pz3[3], pz3[4], bz3,
        ))
    active_states = [
        (s, zone_rows[p5b.ZONE_OF[s]], p5b.NEXT_STATE[s], rews[s])
        for s in range(p5b.N_STATES)
        if s != goal
    ]
    gamma = p5b.GAMMA

    val = list(rews)
    val_next = list(rews)
    for _ in range(p5b.H_PLAN):
        for s, zr, (n0, n1, n2, n3, n4), rs in active_states:
            v0, v1, v2, v3, v4 = val[n0], val[n1], val[n2], val[n3], val[n4]
            best_q = zr[0] * v0 + zr[1] * v1 + zr[2] * v2 + zr[3] * v3 + zr[4] * v4 + zr[5]
            q = zr[6] * v0 + zr[7] * v1 + zr[8] * v2 + zr[9] * v3 + zr[10] * v4 + zr[11]
            if q > best_q:
                best_q = q
            q = zr[12] * v0 + zr[13] * v1 + zr[14] * v2 + zr[15] * v3 + zr[16] * v4 + zr[17]
            if q > best_q:
                best_q = q
            q = zr[18] * v0 + zr[19] * v1 + zr[20] * v2 + zr[21] * v3 + zr[22] * v4 + zr[23]
            if q > best_q:
                best_q = q
            val_next[s] = rs + gamma * best_q
        val, val_next = val_next, val

    zr = zone_rows[p5b.ZONE_OF[state]]
    n0, n1, n2, n3, n4 = p5b.NEXT_STATE[state]
    v0, v1, v2, v3, v4 = val[n0], val[n1], val[n2], val[n3], val[n4]
    best_a = 0
    best_q = zr[0] * v0 + zr[1] * v1 + zr[2] * v2 + zr[3] * v3 + zr[4] * v4 + zr[5]
    q = zr[6] * v0 + zr[7] * v1 + zr[8] * v2 + zr[9] * v3 + zr[10] * v4 + zr[11]
    if q > best_q:
        best_q = q
        best_a = 1
    q = zr[12] * v0 + zr[13] * v1 + zr[14] * v2 + zr[15] * v3 + zr[16] * v4 + zr[17]
    if q > best_q:
        best_q = q
        best_a = 2
    q = zr[18] * v0 + zr[19] * v1 + zr[20] * v2 + zr[21] * v3 + zr[22] * v4 + zr[23]
    if q > best_q:
        best_a = 3
    return best_a


def _pack_cnt_table(tbl):
    if len(tbl) != 3:
        raise ValueError("invalid count table shape")
    qs = [0] * 60
    idx = 0
    max_cnt = p5b.MAX_CNT
    q_cnt = p5b.Q_CNT
    for zz in tbl:
        if len(zz) != 4:
            raise ValueError("invalid count table shape")
        for aa in zz:
            if len(aa) != 5:
                raise ValueError("invalid count table shape")
            for v in aa:
                tv = type(v)
                if (tv is not float and tv is not int) or not (0.0 <= v <= max_cnt):
                    raise ValueError("count value out of bounds")
                q = round(v * q_cnt)
                if q < 0 or q > 65535:
                    raise ValueError("quantized count out of bounds")
                qs[idx] = q
                idx += 1
    return _S_MAT60H.pack(*qs)


def _unpack_cnt_table(buf):
    qs = _S_MAT60H.unpack(buf)
    inv = 1.0 / p5b.Q_CNT
    out = []
    idx = 0
    for _ in range(p5b.N_ZONES):
        zr = []
        for _ in range(p5b.N_ACTIONS):
            zr.append([
                qs[idx] * inv,
                qs[idx + 1] * inv,
                qs[idx + 2] * inv,
                qs[idx + 3] * inv,
                qs[idx + 4] * inv,
            ])
            idx += 5
        out.append(zr)
    return out


def _pack_u8_table(tbl):
    if len(tbl) != 3:
        raise ValueError("invalid uint8 count table shape")
    buf = bytearray(60)
    idx = 0
    for zz in tbl:
        if len(zz) != 4:
            raise ValueError("invalid uint8 count table shape")
        for aa in zz:
            if len(aa) != 5:
                raise ValueError("invalid uint8 count table shape")
            for v in aa:
                if type(v) is not int or not (0 <= v <= 255):
                    raise ValueError("uint8 table entry out of bounds")
                buf[idx] = v
                idx += 1
    return bytes(buf)


def _unpack_u8_table(buf):
    vals = _S_MAT60B.unpack(buf)
    out = []
    idx = 0
    for _ in range(p5b.N_ZONES):
        zr = []
        for _ in range(p5b.N_ACTIONS):
            zr.append(list(vals[idx : idx + 5]))
            idx += 5
        out.append(zr)
    return out


def _pack_simplex_table(tbl):
    if len(tbl) != 3:
        raise ValueError("invalid simplex table shape")
    buf = bytearray(48)
    idx = 0
    for zz in tbl:
        if len(zz) != 4:
            raise ValueError("invalid simplex table shape")
        for aa in zz:
            if len(aa) != 5:
                raise ValueError("invalid simplex table shape")
            v0, v1, v2, v3, v4 = aa
            if (
                (type(v0) is not float and type(v0) is not int)
                or (type(v1) is not float and type(v1) is not int)
                or (type(v2) is not float and type(v2) is not int)
                or (type(v3) is not float and type(v3) is not int)
                or (type(v4) is not float and type(v4) is not int)
                or not (0.0 <= v0 <= 1.0 and 0.0 <= v1 <= 1.0 and 0.0 <= v2 <= 1.0 and 0.0 <= v3 <= 1.0 and 0.0 <= v4 <= 1.0)
            ):
                raise ValueError("invalid simplex probability")
            q0 = round(v0 * 255)
            q1 = round(v1 * 255)
            q2 = round(v2 * 255)
            q3 = round(v3 * 255)
            q4 = round(v4 * 255)
            if q0 + q1 + q2 + q3 + q4 != 255:
                raise ValueError("invalid simplex quantization row")
            buf[idx] = q1
            buf[idx + 1] = q2
            buf[idx + 2] = q3
            buf[idx + 3] = q4
            idx += 4
    return bytes(buf)


def _unpack_simplex_table(buf):
    vals = _S_SIMP48.unpack(buf)
    out = []
    idx = 0
    for _ in range(p5b.N_ZONES):
        zr = []
        for _ in range(p5b.N_ACTIONS):
            q1, q2, q3, q4 = vals[idx], vals[idx + 1], vals[idx + 2], vals[idx + 3]
            idx += 4
            s = q1 + q2 + q3 + q4
            if s > p5b.SIMPLEX_SCALE:
                raise ValueError("corrupted simplex row exceeds 255")
            q0 = p5b.SIMPLEX_SCALE - s
            zr.append(
                [
                    q0 / p5b.SIMPLEX_SCALE,
                    q1 / p5b.SIMPLEX_SCALE,
                    q2 / p5b.SIMPLEX_SCALE,
                    q3 / p5b.SIMPLEX_SCALE,
                    q4 / p5b.SIMPLEX_SCALE,
                ]
            )
        out.append(zr)
    return out


class RandomWorld:
    """Deterministic round-robin lower bound with uniform next-state predictions."""

    def __init__(self):
        self.step = 0

    def transition_table(self):
        return UNIFORM_TABLE

    def predict_next_moves(self, state, action):
        check_state(state)
        check_action(action)
        return UNIFORM_MOVES

    def predict_next(self, state, action):
        return _moves_to_state_dist(state, self.predict_next_moves(state, action))

    def choose_action(self, state, goal, hazards):
        check_state(state)
        check_goal_hazards(goal, hazards)
        return self.step % p5b.N_ACTIONS

    def update(self, transition, goal=None):
        check_transition(transition)
        if goal is not None:
            check_state(goal)
        self.step = (self.step + 1) & 0xFFFF
        return False


class ModelFreeQ:
    """Model-free tabular Q-learning lower bound (no explicit transition model)."""

    def __init__(self, lr=0.25, c_exp=0.20):
        _check_finite_range("lr", lr, 0.0, 1.0)
        _check_finite_range("c_exp", c_exp, 0.0, 10.0, lo_inclusive=True)
        self.lr = float(lr)
        self.c_exp = float(c_exp)
        self.Q = [[0.0] * p5b.N_ACTIONS for _ in range(p5b.N_STATES)]
        self.N = [[0] * p5b.N_ACTIONS for _ in range(p5b.N_STATES)]

    def transition_table(self):
        return UNIFORM_TABLE

    def predict_next_moves(self, state, action):
        check_state(state)
        check_action(action)
        return UNIFORM_MOVES

    def predict_next(self, state, action):
        return _moves_to_state_dist(state, self.predict_next_moves(state, action))

    def choose_action(self, state, goal, hazards):
        check_state(state)
        check_goal_hazards(goal, hazards)
        best_a = 0
        best_sc = -1e18
        qs = self.Q[state]
        ns = self.N[state]
        c_exp = self.c_exp
        for a in range(p5b.N_ACTIONS):
            sc = qs[a] + c_exp / math.sqrt(ns[a] + 1.0)
            if sc > best_sc:
                best_sc = sc
                best_a = a
        return best_a

    def update(self, transition, goal=None):
        s, a, r, ns, _ = check_transition(transition)
        if goal is not None:
            check_state(goal)
        target = r + (0.0 if (goal is not None and ns == goal) else p5b.GAMMA * max(self.Q[ns]))
        self.Q[s][a] = quantize_q(self.Q[s][a] + self.lr * (target - self.Q[s][a]))
        self.N[s][a] = min(65535, self.N[s][a] + 1)
        return False


class OracleWorld:
    """Theoretical upper bound knowing the true regime transition dynamics."""

    def __init__(self, regime):
        if not isinstance(regime, (tuple, list)) or len(regime) != p5b.N_ZONES:
            raise ValueError(f"regime must have {p5b.N_ZONES} zones")
        clean = []
        for row in regime:
            if not isinstance(row, (tuple, list)) or len(row) != p5b.N_ACTIONS:
                raise ValueError(f"each regime zone must have {p5b.N_ACTIONS} actions")
            for d in row:
                if type(d) is not int or d not in (1, 2, 3, 4):
                    raise ValueError("regime direction must be an integer in {1, 2, 3, 4}")
            clean.append(tuple(row))
        self.regime = tuple(clean)
        self.P = regime_to_probs(self.regime)

    def transition_table(self):
        return self.P

    def predict_next_moves(self, state, action):
        check_state(state)
        check_action(action)
        return self.P[p5b.ZONE_OF[state]][action]

    def predict_next(self, state, action):
        return _moves_to_state_dist(state, self.predict_next_moves(state, action))

    def choose_action(self, state, goal, hazards):
        return plan_action(self.P, None, state, goal, hazards, c_exp=0.0)

    def update(self, transition, goal=None):
        check_transition(transition)
        if goal is not None:
            check_state(goal)
        return False


class TabularWorld:
    """Static (decay=1.0) or fixed-decay online tabular transition model (scratch/shuffled/static/decay)."""

    def __init__(self, decay=0.95, alpha=p5b.ALPHA_SMOOTH, c_exp=0.20):
        _check_finite_range("decay", decay, 0.0, 1.0)
        _check_finite_range("alpha", alpha, 0.0, 10.0)
        _check_finite_range("c_exp", c_exp, 0.0, 10.0, lo_inclusive=True)
        self.decay = float(decay)
        self.alpha = float(alpha)
        self.c_exp = float(c_exp)
        self.C = [
            [[0.0] * p5b.N_MOVES for _ in range(p5b.N_ACTIONS)]
            for _ in range(p5b.N_ZONES)
        ]

    def _probs_and_counts(self):
        alpha = self.alpha
        a5 = alpha * p5b.N_MOVES
        probs = []
        tots = []
        for z in range(p5b.N_ZONES):
            pz = []
            tz = []
            for a in range(p5b.N_ACTIONS):
                row = self.C[z][a]
                tot = row[0] + row[1] + row[2] + row[3] + row[4]
                inv_d = 1.0 / (tot + a5)
                pz.append(
                    (
                        (row[0] + alpha) * inv_d,
                        (row[1] + alpha) * inv_d,
                        (row[2] + alpha) * inv_d,
                        (row[3] + alpha) * inv_d,
                        (row[4] + alpha) * inv_d,
                    )
                )
                tz.append(tot)
            probs.append(tuple(pz))
            tots.append(tuple(tz))
        return tuple(probs), tuple(tots)

    def transition_table(self):
        return self._probs_and_counts()[0]

    def predict_next_moves(self, state, action):
        check_state(state)
        check_action(action)
        row = self.C[p5b.ZONE_OF[state]][action]
        alpha = self.alpha
        denom = (row[0] + row[1] + row[2] + row[3] + row[4]) + alpha * p5b.N_MOVES
        return tuple((c + alpha) / denom for c in row)

    def predict_next(self, state, action):
        return _moves_to_state_dist(state, self.predict_next_moves(state, action))

    def choose_action(self, state, goal, hazards):
        probs, tots = self._probs_and_counts()
        return plan_action(probs, tots, state, goal, hazards, c_exp=self.c_exp)

    def update(self, transition, goal=None):
        s, a, _, _, m = check_transition(transition)
        if goal is not None:
            check_state(goal)
        z = p5b.ZONE_OF[s]
        dec = self.decay
        if dec < 1.0:
            s64 = dec * 64.0
            inv64 = 0.015625
            for zz in range(3):
                cz = self.C[zz]
                for aa in range(4):
                    row = cz[aa]
                    if row[0]: row[0] = round(row[0] * s64) * inv64
                    if row[1]: row[1] = round(row[1] * s64) * inv64
                    if row[2]: row[2] = round(row[2] * s64) * inv64
                    if row[3]: row[3] = round(row[3] * s64) * inv64
                    if row[4]: row[4] = round(row[4] * s64) * inv64
        self.C[z][a][m] = quantize_cnt(self.C[z][a][m] + 1.0)
        return False


class GatedWorld:
    """Modular Gated Online World Model (peak 546 B <= 640 B).

    - Modular per-zone +1/-1 CUSUM shift promotion + coordinated global shift trigger
    - Slow consensus Dirichlet prior + K=4 episodic physics skill bank with multiplicity-corrected SPRT
    - gate_enabled=False reduces bit-for-bit identically to TabularWorld(decay_fast, alpha, c_exp).
    """

    def __init__(
        self,
        decay_fast=0.995,
        alpha=p5b.ALPHA_SMOOTH,
        c_exp=0.20,
        lr_slow=p5b.GATED_LR_SLOW,
        p_null=p5b.GATED_P_NULL,
        l_gate=2.2,
        l_headroom=p5b.GATED_LLR_HEADROOM,
        mult_c=p5b.GATED_MULT_C,
        llr_margin=p5b.GATED_LLR_MARGIN,
        kappa=p5b.GATED_KAPPA,
        slow_kappa_mult=p5b.GATED_SLOW_KAPPA_MULT,
        tau_fast=p5b.GATED_TAU_FAST,
        tau_global=p5b.GATED_TAU_GLOBAL,
        tau_ep=p5b.GATED_TAU_EP,
        warmup_zone=p5b.GATED_WARMUP_ZONE,
        warmup_ep=p5b.GATED_WARMUP_EP,
        max_skills=p5b.GATED_MAX_SKILLS,
        gate_enabled=True,
    ):
        if type(max_skills) is not int or not (0 <= max_skills <= p5b.GATED_MAX_SKILLS):
            raise ValueError(f"max_skills must be in [0, {p5b.GATED_MAX_SKILLS}]")
        if type(tau_fast) is not int or not (1 <= tau_fast <= 255):
            raise ValueError("tau_fast must be in [1, 255]")
        if type(tau_global) is not int or not (1 <= tau_global <= 255 * p5b.N_ZONES):
            raise ValueError("tau_global out of range")
        if type(tau_ep) is not int or not (1 <= tau_ep <= 255):
            raise ValueError("tau_ep must be in [1, 255]")
        if type(warmup_zone) is not int or warmup_zone < 1:
            raise ValueError("warmup_zone must be positive int")
        if type(warmup_ep) is not int or warmup_ep < 1:
            raise ValueError("warmup_ep must be positive int")
        if type(gate_enabled) is not bool:
            raise ValueError("gate_enabled must be bool")
        _check_finite_range("decay_fast", decay_fast, 0.0, 1.0)
        _check_finite_range("alpha", alpha, 0.0, 10.0)
        _check_finite_range("c_exp", c_exp, 0.0, 10.0, lo_inclusive=True)
        _check_finite_range("lr_slow", lr_slow, 0.0, 1.0)
        _check_finite_range("p_null", p_null, 0.0, 1.0)
        _check_finite_range("l_gate", l_gate, 0.0, 100.0)
        _check_finite_range("l_headroom", l_headroom, 0.0, 100.0)
        _check_finite_range("mult_c", mult_c, 0.0, 20.0, lo_inclusive=True)
        _check_finite_range("llr_margin", llr_margin, 0.0, 50.0, lo_inclusive=True)
        _check_finite_range("kappa", kappa, 0.0, 100.0)
        _check_finite_range("slow_kappa_mult", slow_kappa_mult, 0.0, 10.0)

        self.decay_fast = float(decay_fast)
        self.alpha = float(alpha)
        self.c_exp = float(c_exp)
        self.lr_slow = float(lr_slow)
        self.p_null = float(p_null)
        self.l_gate = float(l_gate)
        self.mult_c = float(mult_c)
        self.llr_margin = float(llr_margin)
        self.l_cap = float(l_gate) + float(l_headroom) + float(mult_c) * math.log(max_skills + 1)
        self.kappa = float(kappa)
        self.slow_kappa_mult = float(slow_kappa_mult)
        self.tau_fast = tau_fast
        self.tau_global = tau_global
        self.tau_ep = tau_ep
        self.warmup_zone = warmup_zone
        self.warmup_ep = warmup_ep
        self.max_skills = max_skills
        self.gate_enabled = gate_enabled

        self.fast = [
            [[0.0] * p5b.N_MOVES for _ in range(p5b.N_ACTIONS)]
            for _ in range(p5b.N_ZONES)
        ]
        self.shadow = [
            [[0] * p5b.N_MOVES for _ in range(p5b.N_ACTIONS)]
            for _ in range(p5b.N_ZONES)
        ]
        self.ep = [
            [[0] * p5b.N_MOVES for _ in range(p5b.N_ACTIONS)]
            for _ in range(p5b.N_ZONES)
        ]
        self.slow = [
            [quantize_simplex(UNIFORM_MOVES) for _ in range(p5b.N_ACTIONS)]
            for _ in range(p5b.N_ZONES)
        ]
        self.skills = [
            [
                [quantize_simplex(UNIFORM_MOVES) for _ in range(p5b.N_ACTIONS)]
                for _ in range(p5b.N_ZONES)
            ]
            for _ in range(max_skills)
        ]
        self.n_skills = 0
        self.next_slot = 0
        self.llr_fast = 0.0
        self.llr_mem = [0.0] * (1 + max_skills)
        self.ev_zone = [0] * p5b.N_ZONES
        self.ev_ep = 0
        self.age_zone = [0] * p5b.N_ZONES
        self.age_ep = 0
        self.steps = 0

    def _row_prob(self, tbl, z, a, alpha=None):
        al = self.alpha if alpha is None else alpha
        row = tbl[z][a]
        denom = (row[0] + row[1] + row[2] + row[3] + row[4]) + al * p5b.N_MOVES
        return tuple((c + al) / denom for c in row)

    def _sharpen_slow(self):
        out = []
        for z in range(p5b.N_ZONES):
            pz = []
            for a in range(p5b.N_ACTIONS):
                row = self.slow[z][a]
                s0 = row[0] * row[0] + 1e-4
                s1 = row[1] * row[1] + 1e-4
                s2 = row[2] * row[2] + 1e-4
                s3 = row[3] * row[3] + 1e-4
                s4 = row[4] * row[4] + 1e-4
                inv_t = 1.0 / (s0 + s1 + s2 + s3 + s4)
                pz.append((s0 * inv_t, s1 * inv_t, s2 * inv_t, s3 * inv_t, s4 * inv_t))
            out.append(tuple(pz))
        return tuple(out)

    def _select_prior(self):
        # mode: 0=fast only, 1=slow Dirichlet prior, 2=verified episodic skill
        if not self.gate_enabled:
            return 0, None, 0.0
        best_mode = 0
        best_margin = 0.0
        best_P = None
        best_kappa = 0.0
        if self.steps >= self.warmup_ep:
            if self.llr_mem[0] >= self.l_gate and self.llr_mem[0] > self.llr_fast - self.llr_margin:
                best_mode = 1
                best_margin = self.llr_mem[0] - self.l_gate
                best_P = self._sharpen_slow()
                best_kappa = self.kappa * self.slow_kappa_mult
        if self.n_skills > 0:
            sk_thresh = self.l_gate + self.mult_c * math.log(self.n_skills + 1)
            for k in range(self.n_skills):
                lk = self.llr_mem[1 + k]
                if lk >= sk_thresh and lk > self.llr_fast:
                    margin = lk - sk_thresh
                    if best_mode == 0 or margin > best_margin:
                        best_mode = 2
                        best_margin = margin
                        best_P = self.skills[k]
                        best_kappa = self.kappa
        return best_mode, best_P, best_kappa

    def routed_to_slow(self):
        return self._select_prior()[0] > 0

    def _effective_probs_and_counts(self):
        mode, prior, kap = self._select_prior()
        if mode == 2:
            probs = tuple(tuple(tuple(row) for row in zz) for zz in prior)
            tots = tuple(tuple(kap for _ in range(p5b.N_ACTIONS)) for _ in range(p5b.N_ZONES))
            return probs, tots, True
        alpha = self.alpha
        a5 = alpha * p5b.N_MOVES
        probs = []
        tots = []
        for z in range(p5b.N_ZONES):
            pz = []
            tz = []
            for a in range(p5b.N_ACTIONS):
                row = self.fast[z][a]
                tot = row[0] + row[1] + row[2] + row[3] + row[4]
                if mode == 1:
                    pr = prior[z][a]
                    inv_d = 1.0 / (tot + kap + a5)
                    pz.append(
                        (
                            (row[0] + kap * pr[0] + alpha) * inv_d,
                            (row[1] + kap * pr[1] + alpha) * inv_d,
                            (row[2] + kap * pr[2] + alpha) * inv_d,
                            (row[3] + kap * pr[3] + alpha) * inv_d,
                            (row[4] + kap * pr[4] + alpha) * inv_d,
                        )
                    )
                    tz.append(tot + kap)
                else:
                    inv_d = 1.0 / (tot + a5)
                    pz.append(
                        (
                            (row[0] + alpha) * inv_d,
                            (row[1] + alpha) * inv_d,
                            (row[2] + alpha) * inv_d,
                            (row[3] + alpha) * inv_d,
                            (row[4] + alpha) * inv_d,
                        )
                    )
                    tz.append(tot)
            probs.append(tuple(pz))
            tots.append(tuple(tz))
        return tuple(probs), tuple(tots), (mode > 0)

    def transition_table(self):
        return self._effective_probs_and_counts()[0]

    def predict_next_moves(self, state, action):
        check_state(state)
        check_action(action)
        return self.transition_table()[p5b.ZONE_OF[state]][action]

    def predict_next(self, state, action):
        return _moves_to_state_dist(state, self.predict_next_moves(state, action))

    def choose_action(self, state, goal, hazards):
        probs, tots, is_slow = self._effective_probs_and_counts()
        return plan_action(probs, tots, state, goal, hazards, c_exp=(0.0 if is_slow else self.c_exp))

    def _llr_step(self, cur, p_obs):
        nxt = cur + math.log(max(1e-6, p_obs) / self.p_null)
        if nxt < 0.0:
            return 0.0
        if nxt > self.l_cap:
            return self.l_cap
        return nxt

    def _save_skill(self):
        if self.max_skills == 0:
            return
        proto = [
            [quantize_simplex(self._row_prob(self.ep, z, a, alpha=p5b.ALPHA_SMOOTH)) for a in range(p5b.N_ACTIONS)]
            for z in range(p5b.N_ZONES)
        ]
        best_k = None
        best_tv = p5b.GATED_DEDUP_TV
        for k in range(self.n_skills):
            tv = (
                sum(
                    0.5 * sum(abs(proto[z][a][m] - self.skills[k][z][a][m]) for m in range(p5b.N_MOVES))
                    for z in range(p5b.N_ZONES)
                    for a in range(p5b.N_ACTIONS)
                )
                / ZA_SIZE
            )
            if tv < best_tv:
                best_tv = tv
                best_k = k
        if best_k is not None:
            for z in range(p5b.N_ZONES):
                for a in range(p5b.N_ACTIONS):
                    self.skills[best_k][z][a] = quantize_simplex(
                        [
                            0.5 * self.skills[best_k][z][a][m] + 0.5 * proto[z][a][m]
                            for m in range(p5b.N_MOVES)
                        ]
                    )
        elif self.n_skills < self.max_skills:
            self.skills[self.n_skills] = proto
            self.llr_mem[1 + self.n_skills] = 0.0
            self.n_skills += 1
        else:
            slot = self.next_slot
            for _ in range(self.max_skills):
                if self.llr_mem[1 + slot] < 0.5 * self.l_gate:
                    break
                slot = (slot + 1) % self.max_skills
            self.skills[slot] = proto
            self.llr_mem[1 + slot] = 0.0
            self.next_slot = (slot + 1) % self.max_skills

    def update(self, transition, goal=None):
        s, a, _, _, m = check_transition(transition)
        if goal is not None:
            check_state(goal)
        z = p5b.ZONE_OF[s]

        if not self.gate_enabled:
            dec = self.decay_fast
            if dec < 1.0:
                s64 = dec * 64.0
                inv64 = 0.015625
                for zz in range(3):
                    fz = self.fast[zz]
                    for aa in range(4):
                        row = fz[aa]
                        if row[0]: row[0] = round(row[0] * s64) * inv64
                        if row[1]: row[1] = round(row[1] * s64) * inv64
                        if row[2]: row[2] = round(row[2] * s64) * inv64
                        if row[3]: row[3] = round(row[3] * s64) * inv64
                        if row[4]: row[4] = round(row[4] * s64) * inv64
            self.fast[z][a][m] = quantize_cnt(self.fast[z][a][m] + 1.0)
            return False

        # 1. Exact categorical SPRT scoring against p_null
        row_f = self.fast[z][a]
        p_fast = self._row_prob(self.fast, z, a)[m]
        self.llr_fast = self._llr_step(self.llr_fast, p_fast)
        if self.steps >= self.warmup_ep:
            row_sl = self.slow[z][a]
            sq = [v * v + 1e-4 for v in row_sl]
            self.llr_mem[0] = self._llr_step(self.llr_mem[0], sq[m] / sum(sq))
        for k in range(self.n_skills):
            self.llr_mem[1 + k] = self._llr_step(self.llr_mem[1 + k], self.skills[k][z][a][m])

        # 2a. Modular per-zone symmetric (+1/-1) mode-error CUSUM
        if self.age_zone[z] >= self.warmup_zone and sum(row_f) >= 0.5:
            pred_f = max(range(p5b.N_MOVES), key=lambda mm: (row_f[mm], -mm))
            if pred_f != m:
                self.ev_zone[z] = min(255, self.ev_zone[z] + 1)
            elif self.ev_zone[z] > 0:
                self.ev_zone[z] -= 1

        # 2b. Global calm episode prototype CUSUM
        row_e = self.ep[z][a]
        if self.age_ep >= self.warmup_ep and sum(row_e) >= 1:
            pred_e = max(range(p5b.N_MOVES), key=lambda mm: (row_e[mm], -mm))
            if pred_e != m:
                self.ev_ep = min(255, self.ev_ep + 1)
            elif self.ev_ep > 0:
                self.ev_ep -= 1

        # 3. Zone-local shadow buffer update
        if self.ev_zone[z] > 0:
            self.shadow[z][a][m] = min(255, self.shadow[z][a][m] + 1)
        elif any(v > 0 for aa in self.shadow[z] for v in aa):
            self.shadow[z] = [[0] * p5b.N_MOVES for _ in range(p5b.N_ACTIONS)]

        # 4. Fast table update
        dec = self.decay_fast
        if dec < 1.0:
            s64 = dec * 64.0
            inv64 = 0.015625
            for zz in range(3):
                fz = self.fast[zz]
                for aa in range(4):
                    row = fz[aa]
                    if row[0]: row[0] = round(row[0] * s64) * inv64
                    if row[1]: row[1] = round(row[1] * s64) * inv64
                    if row[2]: row[2] = round(row[2] * s64) * inv64
                    if row[3]: row[3] = round(row[3] * s64) * inv64
                    if row[4]: row[4] = round(row[4] * s64) * inv64
        self.fast[z][a][m] = quantize_cnt(self.fast[z][a][m] + 1.0)

        # 5. Calm episode prototype update (frozen whenever ev_ep > 0)
        if self.ev_ep == 0:
            self.ep[z][a][m] = min(255, self.ep[z][a][m] + 1)

        # 6. Slow cross-regime consensus exponential moving distribution
        lr = self.lr_slow
        row_s = self.slow[z][a]
        self.slow[z][a] = quantize_simplex(
            [(1.0 - lr) * row_s[mm] + (lr if mm == m else 0.0) for mm in range(p5b.N_MOVES)]
        )

        self.age_zone[z] = min(65535, self.age_zone[z] + 1)
        self.age_ep = min(65535, self.age_ep + 1)
        self.steps = min(65535, self.steps + 1)

        # 7a. Modular + coordinated global shift promotion
        reset_fast = False
        if sum(self.ev_zone) >= self.tau_global:
            for zz in range(p5b.N_ZONES):
                if self.age_zone[zz] >= self.warmup_zone and self.ev_zone[zz] >= 2:
                    self.fast[zz] = [[float(v) for v in row] for row in self.shadow[zz]]
                    self.shadow[zz] = [[0] * p5b.N_MOVES for _ in range(p5b.N_ACTIONS)]
                    self.ev_zone[zz] = 0
                    self.age_zone[zz] = 0
                    reset_fast = True
            if reset_fast:
                self.llr_fast = 0.0
        elif self.age_zone[z] >= self.warmup_zone and self.ev_zone[z] >= self.tau_fast:
            self.fast[z] = [[float(v) for v in row] for row in self.shadow[z]]
            self.shadow[z] = [[0] * p5b.N_MOVES for _ in range(p5b.N_ACTIONS)]
            self.ev_zone[z] = 0
            self.age_zone[z] = 0
            self.llr_fast *= 0.5
            reset_fast = True

        # 7b. Conservative episodic consolidation
        if self.age_ep >= self.warmup_ep and self.ev_ep >= self.tau_ep:
            self._save_skill()
            self.ep = [
                [[min(255, int(round(v))) for v in row] for row in zz]
                for zz in self.fast
            ]
            self.ev_ep = 0
            self.age_ep = 0

        return reset_fast


def estimate_step_ops(model):
    """Deterministic scalar op count for one choose_action + update step."""
    if isinstance(model, RandomWorld):
        return 2
    if isinstance(model, ModelFreeQ):
        return p5b.N_ACTIONS * 3 + p5b.N_ACTIONS + 3
    if isinstance(model, OracleWorld):
        return VI_BASE_OPS
    if isinstance(model, TabularWorld):
        ops = VI_BASE_OPS + TAB_SIZE
        if model.c_exp > 0.0:
            ops += ZA_SIZE * 3
        if model.decay < 1.0:
            ops += TAB_SIZE
        return ops + 1
    if isinstance(model, GatedWorld):
        if not model.gate_enabled:
            ops = VI_BASE_OPS + TAB_SIZE
            if model.c_exp > 0.0:
                ops += ZA_SIZE * 3
            if model.decay_fast < 1.0:
                ops += TAB_SIZE
            return ops + 1
        mode, _, _ = model._select_prior()
        ops = VI_BASE_OPS
        if mode == 0:
            ops += TAB_SIZE + (ZA_SIZE * 3 if model.c_exp > 0.0 else 0)
        elif mode == 1:
            ops += TAB_SIZE * 3  # sharpen slow + Dirichlet blend
        active_slow = int(model.steps >= model.warmup_ep)
        ops += (1 + active_slow + model.n_skills) * 4  # categorical SPRT updates
        if model.decay_fast < 1.0:
            ops += TAB_SIZE
        ops += p5b.N_MOVES * 3 + 10  # slow EMA + CUSUM + counters
        return ops
    raise TypeError(f"unsupported world model type: {type(model).__name__}")


def dump_state(model):
    """Serialize recoverable E005b model state into compact binary bytes (<= 640 bytes)."""
    if isinstance(model, RandomWorld):
        if type(model.step) is not int or not (0 <= model.step <= 65535):
            raise ValueError("invalid RandomWorld step")
        return _S_RANDOM.pack(TAG_RANDOM, model.step)

    if isinstance(model, ModelFreeQ):
        if len(model.Q) != p5b.N_STATES or len(model.N) != p5b.N_STATES:
            raise ValueError("invalid ModelFreeQ table shapes")
        qs = [0] * MF_SIZE
        ns = [0] * MF_SIZE
        idx = 0
        q_clip = p5b.Q_VAL_CLIP
        q_scale = p5b.Q_VAL_SCALE
        for s in range(p5b.N_STATES):
            qrow = model.Q[s]
            nrow = model.N[s]
            if len(qrow) != 4 or len(nrow) != 4:
                raise ValueError("invalid ModelFreeQ action length")
            for a in range(4):
                qv = qrow[a]
                nv = nrow[a]
                tqv = type(qv)
                if (tqv is not float and tqv is not int) or not (-q_clip <= qv <= q_clip):
                    raise ValueError("ModelFreeQ value out of bounds")
                qi = round(qv * q_scale)
                if qi < -MAX_Q_VAL or qi > MAX_Q_VAL:
                    raise ValueError("ModelFreeQ value out of bounds")
                if type(nv) is not int or not (0 <= nv <= 65535):
                    raise ValueError("invalid ModelFreeQ count")
                qs[idx] = qi
                ns[idx] = nv
                idx += 1
        return _S_MF.pack(TAG_MODEL_FREE, *qs, *ns)

    if isinstance(model, OracleWorld):
        flat = [d for row in model.regime for d in row]
        if len(flat) != ZA_SIZE or any(type(d) is not int or d not in (1, 2, 3, 4) for d in flat):
            raise ValueError("invalid OracleWorld regime")
        return _S_ORACLE.pack(TAG_ORACLE, *flat)

    if isinstance(model, TabularWorld):
        return bytes([TAG_TABULAR]) + _pack_cnt_table(model.C)

    if isinstance(model, GatedWorld):
        if (
            type(model.max_skills) is not int
            or type(model.n_skills) is not int
            or type(model.next_slot) is not int
            or not (0 <= model.n_skills <= model.max_skills <= p5b.GATED_MAX_SKILLS)
        ):
            raise ValueError("invalid GatedWorld skill counts")
        if model.max_skills == 0 and model.next_slot != 0:
            raise ValueError("invalid next_slot when max_skills=0")
        if model.max_skills > 0 and not (0 <= model.next_slot < model.max_skills):
            raise ValueError("invalid GatedWorld next_slot")
        if len(model.ev_zone) != p5b.N_ZONES or len(model.age_zone) != p5b.N_ZONES:
            raise ValueError("invalid GatedWorld zone counter lengths")
        if (
            any(type(v) is not int or not (0 <= v <= 255) for v in model.ev_zone)
            or type(model.ev_ep) is not int
            or not (0 <= model.ev_ep <= 255)
            or any(type(v) is not int or not (0 <= v <= 65535) for v in model.age_zone)
            or type(model.age_ep) is not int
            or not (0 <= model.age_ep <= 65535)
            or type(model.steps) is not int
            or not (0 <= model.steps <= 65535)
        ):
            raise ValueError("invalid GatedWorld counter bounds")
        llrs = [float(model.llr_fast)] + [float(v) for v in model.llr_mem]
        if len(llrs) != 2 + model.max_skills:
            raise ValueError("invalid GatedWorld LLR length")
        if any(not math.isfinite(v) or not (0.0 <= v <= model.l_cap + 1e-12) for v in llrs):
            raise ValueError("invalid GatedWorld LLR value")

        header = _S_GATED_HDR.pack(
            TAG_GATED,
            model.max_skills,
            model.n_skills,
            model.next_slot,
            model.ev_zone[0],
            model.ev_zone[1],
            model.ev_zone[2],
            model.ev_ep,
            model.age_zone[0],
            model.age_zone[1],
            model.age_zone[2],
            model.age_ep,
            model.steps,
        )
        llr_bytes = _S_LLR[model.max_skills].pack(*llrs)
        body = (
            _pack_cnt_table(model.fast)
            + _pack_u8_table(model.shadow)
            + _pack_u8_table(model.ep)
            + _pack_simplex_table(model.slow)
            + b"".join(_pack_simplex_table(model.skills[k]) for k in range(model.n_skills))
        )
        blob = header + llr_bytes + body
        if len(blob) > p5b.STATE_BYTES:
            raise ValueError(f"GatedWorld state exceeds {p5b.STATE_BYTES} bytes")
        return blob

    raise TypeError(f"unsupported world model type: {type(model).__name__}")


def restore_state(
    data,
    *,
    mf_lr=0.25,
    mf_cexp=0.20,
    decay=0.95,
    alpha=p5b.ALPHA_SMOOTH,
    c_exp=0.20,
    gated_kwargs=None,
):
    """Restore E005b world model from binary bytes with strict bounds and validity validation."""
    if not isinstance(data, (bytes, bytearray)):
        raise ValueError("state must be bytes")
    blob = bytes(data)
    if not blob or len(blob) > p5b.STATE_BYTES:
        raise ValueError("state byte length out of bounds")
    tag = blob[0]

    if tag == TAG_RANDOM:
        if len(blob) != _S_RANDOM.size:
            raise ValueError("invalid RandomWorld state length")
        _, step = _S_RANDOM.unpack(blob)
        m = RandomWorld()
        m.step = step
        return m

    if tag == TAG_MODEL_FREE:
        if len(blob) != _S_MF.size:
            raise ValueError("invalid ModelFreeQ state length")
        unpacked = _S_MF.unpack(blob)[1:]
        qs = unpacked[:MF_SIZE]
        ns = unpacked[MF_SIZE:]
        if any(q < -MAX_Q_VAL or q > MAX_Q_VAL for q in qs):
            raise ValueError("ModelFreeQ quantized value out of bounds")
        m = ModelFreeQ(lr=mf_lr, c_exp=mf_cexp)
        m.Q = [
            [qs[s * p5b.N_ACTIONS + a] / p5b.Q_VAL_SCALE for a in range(p5b.N_ACTIONS)]
            for s in range(p5b.N_STATES)
        ]
        m.N = [
            [ns[s * p5b.N_ACTIONS + a] for a in range(p5b.N_ACTIONS)]
            for s in range(p5b.N_STATES)
        ]
        return m

    if tag == TAG_ORACLE:
        if len(blob) != _S_ORACLE.size:
            raise ValueError("invalid OracleWorld state length")
        vals = _S_ORACLE.unpack(blob)[1:]
        if any(v not in (1, 2, 3, 4) for v in vals):
            raise ValueError("OracleWorld directions must be in {1, 2, 3, 4}")
        reg = tuple(
            tuple(vals[z * p5b.N_ACTIONS + a] for a in range(p5b.N_ACTIONS))
            for z in range(p5b.N_ZONES)
        )
        return OracleWorld(reg)

    if tag == TAG_TABULAR:
        if len(blob) != _S_TAB.size:
            raise ValueError("invalid TabularWorld state length")
        m = TabularWorld(decay=decay, alpha=alpha, c_exp=c_exp)
        m.C = _unpack_cnt_table(blob[1:])
        return m

    if tag == TAG_GATED:
        if len(blob) < _S_GATED_HDR.size:
            raise ValueError("truncated GatedWorld header")
        (
            _,
            max_skills,
            n_skills,
            next_slot,
            ev0,
            ev1,
            ev2,
            ev_ep,
            age0,
            age1,
            age2,
            age_ep,
            steps,
        ) = _S_GATED_HDR.unpack(blob[: _S_GATED_HDR.size])
        if max_skills > p5b.GATED_MAX_SKILLS:
            raise ValueError("max_skills exceeds protocol limit")
        if n_skills > max_skills:
            raise ValueError("n_skills exceeds max_skills")
        if max_skills == 0 and next_slot != 0:
            raise ValueError("non-zero next_slot when max_skills is 0")
        if max_skills > 0 and next_slot >= max_skills:
            raise ValueError("next_slot out of range")

        llr_struct = _S_LLR[max_skills]
        llr_start = _S_GATED_HDR.size
        llr_end = llr_start + llr_struct.size
        fast_end = llr_end + _S_MAT60H.size
        shad_end = fast_end + _S_MAT60B.size
        ep_end = shad_end + _S_MAT60B.size
        slow_end = ep_end + _S_SIMP48.size
        expected_len = slow_end + n_skills * _S_SIMP48.size
        if len(blob) != expected_len:
            raise ValueError("GatedWorld state length mismatch")

        kwargs = dict(gated_kwargs or {})
        kwargs["max_skills"] = max_skills
        m = GatedWorld(**kwargs)

        llrs = llr_struct.unpack(blob[llr_start:llr_end])
        if any(not math.isfinite(v) or not (0.0 <= v <= m.l_cap + 1e-12) for v in llrs):
            raise ValueError("GatedWorld LLR value out of bounds")

        m.n_skills = n_skills
        m.next_slot = next_slot
        m.ev_zone = [ev0, ev1, ev2]
        m.ev_ep = ev_ep
        m.age_zone = [age0, age1, age2]
        m.age_ep = age_ep
        m.steps = steps
        m.llr_fast = llrs[0]
        m.llr_mem = list(llrs[1:])
        m.fast = _unpack_cnt_table(blob[llr_end:fast_end])
        m.shadow = _unpack_u8_table(blob[fast_end:shad_end])
        m.ep = _unpack_u8_table(blob[shad_end:ep_end])
        m.slow = _unpack_simplex_table(blob[ep_end:slow_end])
        off = slow_end
        for k in range(n_skills):
            m.skills[k] = _unpack_simplex_table(blob[off : off + _S_SIMP48.size])
            off += _S_SIMP48.size
        return m

    raise ValueError(f"unknown state tag: {tag}")
