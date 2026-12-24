import math
import random
import struct
import unittest

import genesis
from genesis import experiment as e1
from genesis import protocol as p2
from genesis import protocol3 as p3
from genesis import protocol4 as p4
from genesis import protocol5a as p5
from genesis import protocol5b as p5b
from genesis.adaptive import (
    ADWIN,
    MAX_ADWIN_BITS,
    TAG_ADAPTIVE_V1,
    TAG_ADWIN,
    TAG_DISCOUNTED,
    TAG_EVIDENCE_RESET,
    TAG_FREQ_ALL,
    TAG_FREQ_WIN,
    WARMUP,
    EvidenceReset,
    dump_state,
    restore_state,
)
from genesis.e002 import stream
from genesis.e003 import evaluate, models
from genesis.memory import AdaptiveMemory, Discounted
from genesis.model import Frequency


def _naive_adwin_cut(window, delta):
    n = len(window)
    if n < 2:
        return False
    c = math.log(4.0 * n / delta) / 2.0
    total = sum(window)
    s0 = 0
    for n0 in range(1, n):
        s0 += window[n0 - 1]
        n1 = n - n0
        s1 = total - s0
        eps = math.sqrt((1.0 / n0 + 1.0 / n1) * c)
        if abs(s0 / n0 - s1 / n1) > eps:
            return True
    return False


class TestE003(unittest.TestCase):
    def test_version_defined(self):
        self.assertIsInstance(genesis.__version__, str)
        self.assertGreaterEqual(len(genesis.__version__.split(".")), 3)

    def test_seed_disjointness(self):
        sets = [
            set(e1.SEEDS),
            set(p2.DEV),
            set(p2.TEST),
            set(p3.DEV),
            set(p3.TEST),
            set(p4.SANDBOX),
            set(p4.DEV),
            set(p4.TEST),
            set(p5.DEV),
            set(p5.TEST),
            set(p5b.DEV),
            set(p5b.TEST),
        ]
        total = sum(len(s) for s in sets)
        union = set().union(*sets)
        self.assertEqual(total, len(union))

    def test_evidence_reset_mechanics(self):
        m = EvidenceReset(limit=51, threshold=4, warmup=21, retain=4)
        self.assertEqual(m.predict(), 0)
        for _ in range(25):
            self.assertFalse(m.observe(1))
        self.assertEqual(m.predict(), 1)
        self.assertEqual(m.evidence, 0)
        # 3 errors below threshold=4: no reset
        for _ in range(3):
            self.assertFalse(m.observe(0))
        self.assertEqual(m.evidence, 3)
        self.assertEqual(len(m.history), 28)
        # 1 correct bit reduces evidence by 1
        self.assertFalse(m.observe(1))
        self.assertEqual(m.evidence, 2)
        # 2 more errors hit threshold=4 and trigger reset keeping last 4 bits
        self.assertFalse(m.observe(0))
        self.assertTrue(m.observe(0))
        self.assertEqual(m.evidence, 0)
        self.assertEqual(list(m.history), [0, 1, 0, 0])
        self.assertEqual(m.predict(), 0)

    def test_disabled_detection_matches_fixed51(self):
        for scenario in p2.SCENARIOS:
            data, a, b = stream(2000, scenario)
            ref = evaluate(Frequency(51), data, a, b, scenario)
            disabled = evaluate(
                EvidenceReset(limit=51, threshold=None, warmup=WARMUP),
                data,
                a,
                b,
                scenario,
            )
            self.assertEqual(ref[:4], disabled[:4])
            self.assertEqual(ref[6], disabled[6])
            self.assertEqual(disabled[5], 0)

    def test_adwin_matches_naive_reference(self):
        rng = random.Random(42)
        seq = [int(rng.random() < 0.7) for _ in range(120)] + [
            int(rng.random() < 0.25) for _ in range(120)
        ]
        fast = ADWIN(p3.DELTA)
        ref_win = []
        for bit in seq:
            ref_pred = int(2 * sum(ref_win) > len(ref_win))
            self.assertEqual(fast.predict(), ref_pred)
            fast_cut = fast.observe(bit)
            ref_win.append(bit)
            ref_cut = False
            while _naive_adwin_cut(ref_win, p3.DELTA):
                ref_win.pop(0)
                ref_cut = True
            self.assertEqual(fast_cut, ref_cut)
            self.assertEqual(list(fast.window), ref_win)

    def test_adwin_max_600_bits_within_budget(self):
        m = ADWIN(p3.DELTA)
        for _ in range(p2.LENGTH):
            m.observe(1)
        blob = dump_state(m)
        self.assertEqual(len(m.window), 600)
        self.assertEqual(len(blob), 78)
        self.assertLessEqual(len(blob), p3.STATE_BYTES)
        restored = restore_state(blob)
        self.assertEqual(list(restored.window), list(m.window))
        self.assertEqual(restored.ones, m.ones)

    def test_state_roundtrip_all_models(self):
        data, _, _ = stream(2005, "abrupt")
        all_models = [Frequency(), *models(8).values()]
        for model in all_models:
            for bit in data[:250]:
                model.observe(bit)
                blob = dump_state(model)
                self.assertLessEqual(len(blob), p3.STATE_BYTES)
            clone = restore_state(dump_state(model))
            for bit in data[250:350]:
                self.assertEqual(clone.predict(), model.predict())
                clone.observe(bit)
                model.observe(bit)
            self.assertEqual(dump_state(clone), dump_state(model))

    def test_state_isolation(self):
        a, b = EvidenceReset(threshold=6), EvidenceReset(threshold=6)
        a.observe(1)
        self.assertEqual(len(b.history), 0)
        c, d = ADWIN(), ADWIN()
        c.observe(1)
        self.assertEqual(len(d.window), 0)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            EvidenceReset(limit=0)
        with self.assertRaises(ValueError):
            EvidenceReset(limit=51, warmup=52)
        with self.assertRaises(ValueError):
            EvidenceReset(limit=51, threshold=0)
        with self.assertRaises(ValueError):
            ADWIN(delta=0.0)
        with self.assertRaises(ValueError):
            ADWIN(delta=1.0)
        with self.assertRaises(ValueError):
            ADWIN(delta=float("nan"))
        for m in (EvidenceReset(threshold=6), ADWIN()):
            with self.assertRaises(ValueError):
                m.observe(2)
            with self.assertRaises(ValueError):
                m.observe(True)

    def test_restore_state_negative_cases(self):
        bad_blobs = [
            "not-bytes",
            b"",
            b"\x01" * (p3.STATE_BYTES + 1),
            b"\x99\x00",  # unknown tag
            # TAG_FREQ_ALL: bad length and ones > count
            struct.pack(">BI", TAG_FREQ_ALL, 1),
            struct.pack(">BII", TAG_FREQ_ALL, 5, 6),
            # TAG_FREQ_WIN: window=0, window too large, count>window, non-zero padding, trailing byte
            struct.pack(">BHH", TAG_FREQ_WIN, 0, 0),
            struct.pack(">BHH", TAG_FREQ_WIN, 1000, 0),
            struct.pack(">BHH", TAG_FREQ_WIN, 5, 6) + b"\x00",
            struct.pack(">BHH", TAG_FREQ_WIN, 5, 3) + b"\x80",
            struct.pack(">BHH", TAG_FREQ_WIN, 5, 3) + b"\x00\x00",
            # TAG_DISCOUNTED: non-finite floats & bad length
            struct.pack(">Bd", TAG_DISCOUNTED, float("nan")),
            struct.pack(">Bd", TAG_DISCOUNTED, float("inf")),
            struct.pack(">Bd", TAG_DISCOUNTED, float("-inf")),
            struct.pack(">Bf", TAG_DISCOUNTED, 1.0),
            # TAG_ADAPTIVE_V1: invalid fixed window, count>51, non-finite or negative loss, bad padding
            struct.pack(">BBB3d", TAG_ADAPTIVE_V1, 7, 0, 0.0, 0.0, 0.0),
            struct.pack(">BBB3d", TAG_ADAPTIVE_V1, 0, 52, 0.0, 0.0, 0.0) + b"\x00" * 7,
            struct.pack(">BBB3d", TAG_ADAPTIVE_V1, 0, 0, float("nan"), 0.0, 0.0),
            struct.pack(">BBB3d", TAG_ADAPTIVE_V1, 0, 0, float("inf"), 0.0, 0.0),
            struct.pack(">BBB3d", TAG_ADAPTIVE_V1, 0, 0, -0.1, 0.0, 0.0),
            struct.pack(">BBB3d", TAG_ADAPTIVE_V1, 0, 1, 0.0, 0.0, 0.0) + b"\x02",
            # TAG_EVIDENCE_RESET: limit=0, limit>51, warmup>limit, retain>limit, count>limit, evidence>limit
            struct.pack(">BBBBBHB", TAG_EVIDENCE_RESET, 0, 1, 8, 8, 0, 0),
            struct.pack(">BBBBBHB", TAG_EVIDENCE_RESET, 52, 21, 8, 8, 0, 0),
            struct.pack(">BBBBBHB", TAG_EVIDENCE_RESET, 20, 21, 8, 8, 0, 0),
            struct.pack(">BBBBBHB", TAG_EVIDENCE_RESET, 20, 10, 8, 21, 0, 0),
            struct.pack(">BBBBBHB", TAG_EVIDENCE_RESET, 20, 10, 8, 8, 0, 21) + b"\x00" * 3,
            struct.pack(">BBBBBHB", TAG_EVIDENCE_RESET, 20, 10, 8, 8, 21, 0),
            # TAG_ADWIN: truncated, count > MAX_ADWIN_BITS, non-zero padding
            struct.pack(">BB", TAG_ADWIN, 1),
            struct.pack(">BH", TAG_ADWIN, MAX_ADWIN_BITS + 1) + b"\x00" * 77,
            struct.pack(">BH", TAG_ADWIN, 3) + b"\x08",
        ]
        for blob in bad_blobs:
            with self.subTest(blob=blob):
                with self.assertRaises(ValueError):
                    restore_state(blob)
        with self.assertRaises(ValueError):
            restore_state(dump_state(ADWIN()), delta=float("nan"))

    def test_dump_state_rejects_corrupted_in_memory_models(self):
        m = Frequency()
        m.count = 3
        m.ones = 4
        with self.assertRaises(ValueError):
            dump_state(m)
        d = Discounted()
        d.balance = float("inf")
        with self.assertRaises(ValueError):
            dump_state(d)
        v1 = AdaptiveMemory()
        v1.loss[0] = float("nan")
        with self.assertRaises(ValueError):
            dump_state(v1)
