import unittest

from genesis.model import Frequency
from genesis.experiment import HALF, score, stream, rows, report


class TestGenesis(unittest.TestCase):
    def test_no_lookahead(self):
        self.assertEqual(score(Frequency(), [1, 1, 0, 0, 0]), [0, 1, 0, 0, 1])

    def test_evict(self):
        m = Frequency(3)
        score(m, [1]*10 + [0, 0])
        self.assertEqual((m.count, m.ones, m.predict()), (3, 1, 0))

    def test_invalid(self):
        for n in (0, -2, 1.5, True):
            with self.assertRaises(ValueError):
                Frequency(n)
        with self.assertRaises(ValueError):
            Frequency().observe(2)

    def test_pairing(self):
        a, b = [list(stream(7, flip)) for flip in (False, True)]
        self.assertEqual(a[:HALF], b[:HALF])
        self.assertEqual(a[HALF:], [1-x for x in b[HALF:]])

    def test_replay(self):
        data = list(rows())
        self.assertEqual(data, list(rows()))
        self.assertEqual(len(data), 600)
        self.assertEqual(len({(r["seed"], r["condition"], r["method"]) for r in data}), 600)
        self.assertEqual(report(data), report(data[::-1]))
        for r in data:
            self.assertEqual(r['first'] + r['second'], r['total'])
            self.assertLessEqual(r['early'], r['second'])

    def test_clean_change(self):
        seq = [1]*20 + [0]*10
        self.assertEqual(sum(score(Frequency(3), seq)[20:]), 8)
        self.assertEqual(sum(score(Frequency(), seq)[20:]), 0)
