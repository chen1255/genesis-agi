"""E003 adaptive memory models, exact uncompressed ADWIN, and binary state codec."""
from collections import deque
import math
import struct

from genesis.memory import AdaptiveMemory, Discounted, check_bit
from genesis.model import Frequency
from genesis.protocol import WINDOWS
from genesis.protocol3 import DELTA, LIMIT, STATE_BYTES

WARMUP = 21

TAG_FREQ_ALL = 1
TAG_FREQ_WIN = 2
TAG_DISCOUNTED = 3
TAG_ADAPTIVE_V1 = 4
TAG_EVIDENCE_RESET = 5
TAG_ADWIN = 6

MAX_ADWIN_BITS = (STATE_BYTES - 3) * 8


def pack_bits(bits):
    """Pack an iterable of binary ints (0/1) LSB-first into compact bytes."""
    seq = list(bits)
    out = bytearray((len(seq) + 7) // 8)
    for i, bit in enumerate(seq):
        check_bit(bit)
        if bit:
            out[i >> 3] |= 1 << (i & 7)
    return bytes(out)


def unpack_bits(buf, count):
    """Unpack count bits from buf and reject mismatched length or non-zero padding."""
    if type(count) is not int or count < 0:
        raise ValueError("bit count must be a non-negative integer")
    expected = (count + 7) // 8
    if len(buf) != expected:
        raise ValueError("packed bit buffer length mismatch")
    rem = count & 7
    if rem and (buf[-1] >> rem) != 0:
        raise ValueError("non-zero padding bits in packed buffer")
    return [(buf[i >> 3] >> (i & 7)) & 1 for i in range(count)]


class EvidenceReset:
    """Second-generation adaptive memory with directional error evidence reset."""

    def __init__(self, limit=LIMIT, threshold=None, warmup=WARMUP, retain=None):
        if type(limit) is not int or limit < 1 or limit > 255:
            raise ValueError("limit must be an integer in [1, 255]")
        if type(warmup) is not int or warmup < 1 or warmup > limit:
            raise ValueError("warmup must be an integer in [1, limit]")
        if threshold is not None and (type(threshold) is not int or threshold < 1 or threshold > 255):
            raise ValueError("threshold must be None or an integer in [1, 255]")
        if retain is None:
            retain = threshold if threshold is not None else limit
        if type(retain) is not int or retain < 1 or retain > limit:
            raise ValueError("retain must be an integer in [1, limit]")
        self.limit = limit
        self.threshold = threshold
        self.warmup = warmup
        self.retain = retain
        self.history = deque()
        self.ones = 0
        self.evidence = 0

    def predict(self):
        return int(2 * self.ones > len(self.history))

    def observe(self, bit):
        check_bit(bit)
        pred = self.predict()
        if bit != pred:
            self.evidence += 1
        elif self.evidence > 0:
            self.evidence -= 1

        if len(self.history) == self.limit:
            self.ones -= self.history.popleft()
        self.history.append(bit)
        self.ones += bit

        if self.predict() != pred:
            self.evidence = 0

        if (
            self.threshold is not None
            and len(self.history) >= self.warmup
            and self.evidence >= self.threshold
        ):
            keep = list(self.history)[-self.retain:]
            self.history = deque(keep)
            self.ones = sum(keep)
            self.evidence = 0
            return True
        return False


class ADWIN:
    """Uncompressed ADWIN0 from Bifet & Gavalda (2007), Section 3.2."""

    def __init__(self, delta=DELTA):
        if (
            isinstance(delta, bool)
            or not isinstance(delta, (int, float))
            or not math.isfinite(delta)
            or not (0.0 < delta < 1.0)
        ):
            raise ValueError("delta must be a finite float in (0, 1)")
        self.delta = float(delta)
        self.window = deque()
        self.ones = 0
        self._mask = 0

    def predict(self):
        return int(2 * self.ones > len(self.window))

    def _has_cut(self):
        n = len(self.window)
        total = self.ones
        if n < 2 or total == 0 or total == n:
            return False
        c = math.log(4.0 * n / self.delta) / 2.0
        # Exact algebraic equivalent: |s0*n - total*n0|^2 > n * n0 * n1 * c.
        # Use a conservative 1e-9 pre-filter, then verify the literal formula.
        thresh = n * c * (1.0 - 1e-9)
        s0 = 0
        n0 = 0
        for bit in self.window:
            n0 += 1
            if n0 == n:
                break
            s0 += bit
            d = s0 * n - total * n0
            n1 = n - n0
            if d * d >= thresh * (n0 * n1):
                eps = math.sqrt((1.0 / n0 + 1.0 / n1) * c)
                if abs(s0 / n0 - (total - s0) / n1) > eps:
                    return True
        return False

    def observe(self, bit):
        check_bit(bit)
        if bit:
            self._mask |= 1 << len(self.window)
        self.window.append(bit)
        self.ones += bit
        cut = False
        while self._has_cut():
            self.ones -= self.window.popleft()
            self._mask >>= 1
            cut = True
        return cut


def dump_state(model):
    """Serialize recoverable predictor state into compact binary bytes."""
    if isinstance(model, Frequency):
        if model.window is None:
            if model.count < 0 or not (0 <= model.ones <= model.count):
                raise ValueError("invalid Frequency counts")
            return struct.pack(">BII", TAG_FREQ_ALL, model.count, model.ones)
        bits = list(model.recent)
        if len(bits) != model.count or model.count > model.window or not (0 <= model.ones <= model.count):
            raise ValueError("inconsistent bounded Frequency state")
        return struct.pack(">BHH", TAG_FREQ_WIN, model.window, len(bits)) + pack_bits(bits)
    if isinstance(model, Discounted):
        bal = float(model.balance)
        if not math.isfinite(bal):
            raise ValueError("non-finite Discounted balance")
        return struct.pack(">Bd", TAG_DISCOUNTED, bal)
    if isinstance(model, AdaptiveMemory):
        if len(model.history) > max(WINDOWS):
            raise ValueError("AdaptiveMemory history exceeds max window")
        losses = [float(x) for x in model.loss]
        if len(losses) != len(WINDOWS) or any(not math.isfinite(x) or x < 0.0 for x in losses):
            raise ValueError("invalid AdaptiveMemory losses")
        fixed_byte = 0 if model.fixed is None else model.fixed
        return (
            struct.pack(
                ">BBB3d",
                TAG_ADAPTIVE_V1,
                fixed_byte,
                len(model.history),
                losses[0],
                losses[1],
                losses[2],
            )
            + pack_bits(model.history)
        )
    if isinstance(model, EvidenceReset):
        if len(model.history) > model.limit or not (0 <= model.ones <= len(model.history)):
            raise ValueError("inconsistent EvidenceReset state")
        if model.evidence < 0 or model.evidence > model.limit:
            raise ValueError("EvidenceReset evidence out of bounds")
        th_byte = 0 if model.threshold is None else model.threshold
        return (
            struct.pack(
                ">BBBBBHB",
                TAG_EVIDENCE_RESET,
                model.limit,
                model.warmup,
                th_byte,
                model.retain,
                model.evidence,
                len(model.history),
            )
            + pack_bits(model.history)
        )
    if isinstance(model, ADWIN):
        n = len(model.window)
        if not (0 <= model.ones <= n):
            raise ValueError("inconsistent ADWIN state")
        nbytes = (n + 7) // 8
        return struct.pack(">BH", TAG_ADWIN, n) + model._mask.to_bytes(nbytes, "little")
    raise TypeError(f"unsupported model type: {type(model).__name__}")


def restore_state(data, *, delta=DELTA):
    """Restore predictor from binary bytes with strict bounds and validity checks."""
    if not isinstance(data, (bytes, bytearray)):
        raise ValueError("state must be bytes")
    blob = bytes(data)
    if not blob or len(blob) > STATE_BYTES:
        raise ValueError("state byte length out of bounds")
    tag = blob[0]

    if tag == TAG_FREQ_ALL:
        if len(blob) != 9:
            raise ValueError("invalid Frequency(all) state length")
        _, count, ones = struct.unpack(">BII", blob)
        if not (0 <= ones <= count):
            raise ValueError("invalid Frequency counts: ones > count")
        m = Frequency()
        m.count = count
        m.ones = ones
        return m

    if tag == TAG_FREQ_WIN:
        if len(blob) < 5:
            raise ValueError("truncated Frequency(window) state")
        _, window, count = struct.unpack(">BHH", blob[:5])
        max_window = (STATE_BYTES - 5) * 8
        if window < 1 or window > max_window:
            raise ValueError("invalid Frequency window size")
        if count > window:
            raise ValueError("history count exceeds window")
        bits = unpack_bits(blob[5:], count)
        ones = sum(bits)
        if not (0 <= ones <= count):
            raise ValueError("invalid ones count")
        m = Frequency(window)
        m.recent = deque(bits)
        m.count = count
        m.ones = ones
        return m

    if tag == TAG_DISCOUNTED:
        if len(blob) != 9:
            raise ValueError("invalid Discounted state length")
        _, balance = struct.unpack(">Bd", blob)
        if not math.isfinite(balance):
            raise ValueError("non-finite Discounted balance")
        m = Discounted()
        m.balance = balance
        return m

    if tag == TAG_ADAPTIVE_V1:
        if len(blob) < 27:
            raise ValueError("truncated AdaptiveMemory state")
        _, fixed_byte, count, l0, l1, l2 = struct.unpack(">BBB3d", blob[:27])
        fixed = None if fixed_byte == 0 else fixed_byte
        if fixed is not None and fixed not in WINDOWS:
            raise ValueError("invalid AdaptiveMemory fixed window")
        if count > max(WINDOWS):
            raise ValueError("AdaptiveMemory history exceeds max window")
        losses = [l0, l1, l2]
        if any(not math.isfinite(x) or x < 0.0 for x in losses):
            raise ValueError("invalid AdaptiveMemory loss values")
        bits = unpack_bits(blob[27:], count)
        m = AdaptiveMemory(fixed)
        m.history = bits
        m.loss = losses
        return m

    if tag == TAG_EVIDENCE_RESET:
        if len(blob) < 8:
            raise ValueError("truncated EvidenceReset state")
        _, limit, warmup, th_byte, retain, evidence, count = struct.unpack(
            ">BBBBBHB", blob[:8]
        )
        if limit < 1 or limit > LIMIT:
            raise ValueError("EvidenceReset limit out of bounds")
        if warmup < 1 or warmup > limit:
            raise ValueError("EvidenceReset warmup out of bounds")
        threshold = None if th_byte == 0 else th_byte
        if retain < 1 or retain > limit:
            raise ValueError("EvidenceReset retain out of bounds")
        if count > limit:
            raise ValueError("EvidenceReset history count exceeds limit")
        if evidence > limit:
            raise ValueError("EvidenceReset evidence exceeds limit")
        bits = unpack_bits(blob[8:], count)
        ones = sum(bits)
        if not (0 <= ones <= count):
            raise ValueError("invalid ones count")
        m = EvidenceReset(limit=limit, threshold=threshold, warmup=warmup, retain=retain)
        m.history = deque(bits)
        m.ones = ones
        m.evidence = evidence
        return m

    if tag == TAG_ADWIN:
        if len(blob) < 3:
            raise ValueError("truncated ADWIN state")
        _, count = struct.unpack(">BH", blob[:3])
        if count > MAX_ADWIN_BITS:
            raise ValueError("ADWIN window exceeds state byte budget")
        bits = unpack_bits(blob[3:], count)
        ones = sum(bits)
        if not (0 <= ones <= count):
            raise ValueError("invalid ones count")
        m = ADWIN(delta=delta)
        m.window = deque(bits)
        m.ones = ones
        m._mask = int.from_bytes(blob[3:], "little")
        return m

    raise ValueError(f"unknown state tag: {tag}")
