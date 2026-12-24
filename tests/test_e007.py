"""Unit tests for E007 delayed partial-feedback & budgeted active querying protocol, models, and 512B codec.

Strictly NEVER inspects or tunes on E007 DEV or TEST splits; real-stream tests use SANDBOX only.
"""

from __future__ import annotations

import math
import struct
import unittest

from genesis import e007
from genesis import protocol7 as p7
from genesis.active_stream import (
    TYPE_ACT_GATED,
    TYPE_ACT_NEWTON,
    TYPE_MAJ,
    TYPE_PER,
    DelayedMajorityModel,
    DelayedPersistenceModel,
    DetActiveDiagNewton,
    DetActiveGatedStream,
    run_delayed_stream_blocks,
)
from genesis.realstream import get_split, load_dataset


class _AlwaysQueryAdversary:
    """Adversarial model requesting a label at EVERY step to test hard token-bucket enforcement."""

    def __init__(self, d_raw: int) -> None:
        self.d_raw = d_raw
        self.seen_labels = 0

    def predict_proba(self, x: tuple[float, ...]) -> float:
        return 0.5

    def propose_query(self, t: int, x: tuple[float, ...], tokens: float) -> tuple[bool, bool, float]:
        return True, False, 0.0

    def after_query(self, is_probe: bool, granted: bool) -> None:
        pass

    def observe_unlabeled(self, x: tuple[float, ...]) -> None:
        pass

    def observe_labeled(self, x_old: tuple[float, ...], y_old: int, is_probe: bool) -> None:
        self.seen_labels += 1

    def dump_state(self) -> bytes:
        return b"G7\x01\x01"


class TestE007ProtocolAndHarness(unittest.TestCase):
    def test_protocol_and_grids(self) -> None:
        p7.validate_protocol()
        self.assertEqual(len(p7.ONLINE_LR_GRID) * len(p7.ONLINE_GAMMA_GRID), 24)
        self.assertEqual(
            len(p7.GATED_LR_FAST_GRID)
            * len(p7.GATED_GAMMA_FAST_GRID)
            * len(p7.GATED_GAMMA_SLOW_GRID)
            * len(p7.GATED_W_BALD_GRID),
            24,
        )

    def test_token_bucket_hard_budget_even_against_always_query_adversary(self) -> None:
        rows = tuple(((float(t % 7), 1.0, -1.0, 0.5, 0.0, 0.2), t % 2) for t in range(400))
        adv = _AlwaysQueryAdversary(6)
        blks = run_delayed_stream_blocks(
            model=adv,
            model_name="majority_20",
            dataset_name="elec",
            rows=rows,
            start_row_offset=0,
            block_size=100,
            delay=12,
            budget=0.20,
            burst=8.0,
            check_state_every_step=True,
        )
        total_q = sum(int(b["queries"]) for b in blks)
        self.assertLessEqual(total_q, int(0.20 * 400) + 1)
        for b in blks:
            self.assertLessEqual(int(b["queries"]), int(0.20 * 100) + 8)

    def test_strict_delay_and_unqueried_label_causality(self) -> None:
        """Verify: (1) unqueried labels never affect predictions; (2) queried label at s has zero effect before s+delay."""
        base = [((math.sin(0.2 * t), math.cos(0.1 * t), 0.3, -0.2, 0.1, 0.5), t % 2) for t in range(100)]
        # Flip ALL labels on steps t % 5 != 0 (never queried by periodic model)
        flipped_unq = [(x, (1 - y) if (t % 5 != 0) else y) for t, (x, y) in enumerate(base)]
        # Flip label at queried step t = 10 -> with delay = 12, predictions for t <= 21 MUST be bit-exact!
        flipped_delayed = [(x, (1 - y) if t == 10 else y) for t, (x, y) in enumerate(base)]

        def trace(stream, model):
            from collections import deque

            q = deque()
            preds = []
            tokens = p7.TOKEN_INIT
            for t, (x, y) in enumerate(stream):
                while q and q[0][0] <= t:
                    _, xo, yo, isp = q.popleft()
                    model.observe_labeled(xo, yo, isp)
                preds.append(model.predict_proba(x))
                if t > 0:
                    tokens = min(p7.TOKEN_BURST, tokens + p7.LABEL_BUDGET)
                want, isp, _ = model.propose_query(t, x, tokens)
                granted = want and (tokens >= 1.0)
                if granted:
                    tokens -= 1.0
                    q.append((t + 12, x, y, isp))
                model.after_query(isp, granted)
                model.observe_unlabeled(x)
            return preds

        p_base = trace(base, DetActiveGatedStream(6, policy="periodic"))
        p_unq = trace(flipped_unq, DetActiveGatedStream(6, policy="periodic"))
        self.assertEqual(p_base, p_unq)

        p_del = trace(flipped_delayed, DetActiveGatedStream(6, policy="periodic"))
        # Step 10 label matures at step 22 -> steps 0..21 MUST match bit-for-bit!
        self.assertEqual(p_base[:22], p_del[:22])
        # After step 22, predictions diverge because the delayed label arrived
        self.assertNotEqual(p_base[22:], p_del[22:])

    def test_readonly_predict_and_propose_query(self) -> None:
        m = DetActiveGatedStream(6, policy="bald")
        x = (0.1, -0.2, 0.3, 0.4, -0.5, 0.6)
        m.observe_unlabeled(x)
        m.observe_labeled(x, 1, True)
        snap = m.dump_state()
        for _ in range(5):
            p1 = m.predict_proba(x)
            q1 = m.propose_query(10, x, 3.0)
            p2 = m.predict_proba((9.0, -9.0, 5.0, 0.0, 1.0, -1.0))
            self.assertTrue(0.0 < p1 < 1.0 and 0.0 < p2 < 1.0)
            self.assertEqual(len(q1), 3)
        self.assertEqual(m.dump_state(), snap)

    def test_bald_mutual_information_properties(self) -> None:
        m = DetActiveGatedStream(4, policy="bald")
        m.observe_unlabeled((1.0, -1.0, 0.5, 0.2))
        m.observe_unlabeled((-1.0, 1.0, -0.5, -0.2))
        x = (1.0, -1.0, 0.5, 0.2)
        # Equal experts -> BALD = 0
        m.w_fast = [0.0, 1.0, 0.0, 0.0, 0.0]
        m.w_slow = [0.0, 1.0, 0.0, 0.0, 0.0]
        _, b0 = m.compute_uncertainty_and_bald(x)
        self.assertAlmostEqual(b0, 0.0, places=9)
        # Opposing experts -> BALD strictly positive
        m.w_slow = [0.0, -1.0, 0.0, 0.0, 0.0]
        u1, b1 = m.compute_uncertainty_and_bald(x)
        self.assertGreater(b1, 0.05)
        self.assertLessEqual(b1, u1 + 1e-9)


class TestE007AblationAndCodec(unittest.TestCase):
    def test_gated_off_bit_exact_with_active_diag_newton_on_sandbox(self) -> None:
        for spec in p7.DATASETS:
            sb = get_split(load_dataset(spec.name), spec.name, "sandbox")[:600]
            dn = DetActiveDiagNewton(spec.d_raw, lr=1.5, gamma=0.76, policy="uncert")
            go = DetActiveGatedStream(spec.d_raw, lr_fast=1.5, gamma_fast=0.76, gate_enabled=False, policy="bald")
            r_dn = run_delayed_stream_blocks(
                dn, "online_uncert_shared", spec.name, sb, 0, 200, p7.DELAYS[spec.name]
            )
            r_go = run_delayed_stream_blocks(
                go, "gated_off", spec.name, sb, 0, 200, p7.DELAYS[spec.name]
            )
            for b1, b2 in zip(r_dn, r_go):
                self.assertEqual(b1["acc"], b2["acc"])
                self.assertEqual(b1["logloss"], b2["logloss"])
                self.assertEqual(b1["queries"], b2["queries"])
            self.assertEqual(dn.w, go.w_fast)
            self.assertEqual(dn.h, go.h_fast)
            self.assertEqual(dn.ctrl.tau, go.ctrl.tau)

    def test_512B_hard_cap_exact_499B_peak_and_idempotent_roundtrip(self) -> None:
        # Force K=4 distinct skills on weather (d_raw=8) -> exact 499B <= 512B
        m = DetActiveGatedStream(8, lr_fast=1.5, gamma_fast=0.76, max_skills=4, archive_period=20)
        for reg in range(4):
            for k in range(25):
                t = reg * 25 + k
                x = tuple(
                    (2.0 if (k % 2 == 0) else -2.0) if j == reg else (0.1 * math.sin(t + j))
                    for j in range(8)
                )
                y = 1 if (k % 2 == 0) else 0
                m.observe_unlabeled(x)
                m.observe_labeled(x, y, False)
                m.after_query(False, (t % 3) == 0)
        m.shadow_active = True
        self.assertEqual(len(m.skills), 4)
        blob = m.dump_state()
        self.assertEqual(len(blob), 499)
        self.assertLessEqual(len(blob), p7.STATE_CAP_BYTES)
        m2 = DetActiveGatedStream(8, max_skills=4, archive_period=5)
        m2.restore_state(blob)
        self.assertEqual(m2.dump_state(), blob)
        probe_x = tuple(0.1 * j for j in range(8))
        self.assertAlmostEqual(m.predict_proba(probe_x), m2.predict_proba(probe_x), places=5)
        self.assertAlmostEqual(m.ctrl.tau, m2.ctrl.tau, places=5)

        # Roundtrip for all other budgeted model types
        for cls in (DelayedMajorityModel, DelayedPersistenceModel, DetActiveDiagNewton):
            inst = cls(6)
            inst.observe_unlabeled((0.1, 0.2, 0.3, 0.4, 0.5, 0.6))
            inst.observe_labeled((0.1, 0.2, 0.3, 0.4, 0.5, 0.6), 1, True)
            b = inst.dump_state()
            self.assertLessEqual(len(b), p7.STATE_CAP_BYTES)
            clone = cls(6)
            clone.restore_state(b)
            self.assertEqual(clone.dump_state(), b)

    def test_restore_state_negative_cases(self) -> None:
        maj = DelayedMajorityModel(6)
        for bad in (
            b"",
            b"G6\x01\x01" + b"\x00" * 8,  # wrong magic (E006 instead of E007)
            b"G7\x02\x01" + b"\x00" * 8,  # wrong version
            b"G7\x01\x02" + b"\x00" * 8,  # wrong model type
            b"G7\x01\x01" + b"\x00" * 600,  # > 512B
            struct.pack("<2sBBII", b"G7", 1, TYPE_MAJ, 3, 4),  # ones > n
        ):
            with self.assertRaises(ValueError):
                maj.restore_state(bad)

        per = DelayedPersistenceModel(6)
        with self.assertRaises(ValueError):
            per.restore_state(struct.pack("<2sBBbIIII", b"G7", 1, TYPE_PER, 2, 0, 0, 0, 0))
        with self.assertRaises(ValueError):
            per.restore_state(struct.pack("<2sBBbIIII", b"G7", 1, TYPE_PER, -1, 1, 0, 0, 0))

        dn = DetActiveDiagNewton(4)
        dn_bad = DetActiveDiagNewton(4)
        dn_bad.ctrl.tau = 9.0
        with self.assertRaises(ValueError):
            dn.restore_state(dn_bad.dump_state())
        dn_bad = DetActiveDiagNewton(4)
        dn_bad.h[0] = -1.0
        with self.assertRaises(ValueError):
            dn.restore_state(dn_bad.dump_state())

        ga = DetActiveGatedStream(4, max_skills=2)
        ga_off = DetActiveGatedStream(4, gate_enabled=False)
        with self.assertRaises(ValueError):
            ga_off.restore_state(ga.dump_state())
        with self.assertRaises(ValueError):
            ga.restore_state(ga_off.dump_state())

        ga_bad = DetActiveGatedStream(4, max_skills=2)
        ga_bad.ctrl.tau = -0.5
        with self.assertRaises(ValueError):
            ga.restore_state(ga_bad.dump_state())

        ga_bad = DetActiveGatedStream(4, max_skills=2)
        ga_bad.weights = [0.6, 0.6]
        with self.assertRaises(ValueError):
            ga.restore_state(ga_bad.dump_state())

        ga_bad = DetActiveGatedStream(4, max_skills=2)
        ga_bad.skills = [[0.0] * 5]
        ga_bad.skill_recency = [99]
        ga_bad.weights = [0.4, 0.4, 0.2]
        ga_bad.labeled_steps = 5
        with self.assertRaises(ValueError):
            ga.restore_state(ga_bad.dump_state())

    def test_csv_roundtrip_helper(self) -> None:
        sample = [
            {
                "dataset": "elec",
                "block_id": 0,
                "start_row": 11520,
                "end_row": 11904,
                "model": "gated_active",
                "acc": 0.88125,
                "logloss": 0.28512345,
                "brier": 0.085,
                "queries": 76,
                "query_rate": 76 / 384,
                "peak_B": 403,
                "shadow_promos": 1,
                "archives": 2,
                "w_fast": 0.5,
                "w_slow": 0.1,
                "w_skills": 0.4,
                "mean_bald": 0.032,
                "ops_total": 90000,
            }
        ]
        parsed = e007.parse_runs_csv(e007.format_runs_csv(sample))
        self.assertEqual(len(parsed), 1)
        self.assertAlmostEqual(float(parsed[0]["logloss"]), 0.28512345, places=8)
        self.assertEqual(int(parsed[0]["queries"]), 76)


if __name__ == "__main__":
    unittest.main()
