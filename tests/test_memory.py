import unittest

from genesis import protocol as p
from genesis.e002 import stream, recovery, evaluate
from genesis.memory import AdaptiveMemory, Discounted
from genesis.model import Frequency


class TestMemory(unittest.TestCase):
    def test_isolated(self):
        self.assertFalse(set(p.DEV) & set(p.TEST))
        a, b = AdaptiveMemory(), AdaptiveMemory()
        a.observe(1)
        self.assertEqual(b.history, [])
        self.assertEqual(b.loss, [0]*3)

    def test_causal_and_bounded(self):
        m = AdaptiveMemory()
        self.assertEqual(m.active(), 51)
        m.observe(1)
        self.assertEqual(m.loss, [1]*3)
        for _ in range(80):
            m.observe(1)
        for _ in range(5):
            m.observe(0)
        self.assertEqual((len(m.history), m.active(), m.predict()), (51, 5, 0))
        self.assertEqual(m.history, [1]*46 + [0]*5)

    def test_ablation(self):
        data, a, b = stream(100, "return")
        for w in p.WINDOWS:
            ref = evaluate(Frequency(w), data, a, b, "return")
            locked = evaluate(AdaptiveMemory(w), data, a, b, "return")
            self.assertEqual(ref[:4], locked[:4])
            self.assertEqual(locked[-1], 0)

    def test_streams(self):
        base, a, b = stream(110, "stable")
        abrupt, _, _ = stream(110, "abrupt")
        back, _, _ = stream(110, "return")
        ramp, _, _ = stream(110, "gradual")
        self.assertEqual(base[:a], abrupt[:a])
        self.assertEqual(back, abrupt[:b]+base[b:])
        self.assertEqual(ramp[:a], base[:a])
        self.assertEqual(ramp[a+80:], abrupt[a+80:])
        self.assertEqual(stream(110, "stable"), (base, a, b))

    def test_recovery(self):
        self.assertEqual(recovery([1]*120), 40)
        self.assertEqual(recovery([0]*96+[1]*24), 120)
        self.assertEqual(recovery([0]*120), 121)

    def test_decay_and_invalid(self):
        m = Discounted()
        m.observe(1)
        m.observe(0)
        self.assertAlmostEqual(m.balance, -0.05)
        for model in [m, AdaptiveMemory()]:
            with self.assertRaises(ValueError):
                model.observe(2)
        with self.assertRaises(ValueError):
            AdaptiveMemory(10)
