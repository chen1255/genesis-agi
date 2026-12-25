"""Comprehensive unit tests for E011 6 KB real-world multi-class contextual bandit & binary codec."""

from __future__ import annotations

import math
import unittest

from genesis import e011
from genesis import protocol11 as p11
from genesis.multiclass_bandit import (
    GatedModRepBandit,
    NonContextualBanditUCB,
    SingleBanditSoftmax,
    binary_event_brier,
    binary_event_logloss,
    run_e011_blocks,
)
from genesis.multiclass_stream import get_e010_split, load_e010_dataset


class TestE011ProtocolAndCausality(unittest.TestCase):
    def test_protocol_invariants_and_grids(self) -> None:
        p11.validate_protocol()
        self.assertEqual(p11.STATE_CAP_BYTES, 6144)
        self.assertEqual(p11.STATE_MAGIC, b"GB")
        self.assertAlmostEqual(binary_event_logloss(0.5, 1), math.log(2.0), places=6)
        self.assertAlmostEqual(binary_event_brier(0.25, 1), 0.5625, places=6)

    def test_strict_one_bit_partial_feedback_zero_label_leakage_all_bandit_models(self) -> None:
        """Prove mathematically that when arm != y_true (rew==0), altering y_true among other wrong classes
        produces BIT-FOR-BIT IDENTICAL binary state and subsequent actions across ALL bandit model classes!
        """
        factories = [
            lambda: NonContextualBanditUCB(5, 3),
            lambda: SingleBanditSoftmax(5, 3, use_nl=False, c_ucb=0.0, eps=0.08),
            lambda: SingleBanditSoftmax(5, 3, use_nl=False, c_ucb=0.5),
            lambda: SingleBanditSoftmax(5, 3, use_nl=True, lam=4.0, c_ucb=0.5),
            lambda: GatedModRepBandit(5, 3, gate_enabled=False, c_ucb=0.5),
            lambda: GatedModRepBandit(5, 3, use_cont=False, use_ent=True, c_ucb=0.5),
            lambda: GatedModRepBandit(5, 3, use_cont=True, use_ent=False, c_ucb=0.5),
            lambda: GatedModRepBandit(5, 3, c_ucb=0.5),
        ]
        for fac in factories:
            m1, m2 = fac(), fac()
            for t in range(40):
                x = (float(t % 5), 0.25 * ((t * 3) % 7 - 3), float((t * 2) % 4))
                a1, q1 = m1.select_action(x)
                # Read-only guarantee: repeated select_action returns identical result & state!
                b_pre = m1.dump_state()
                self.assertEqual((a1, q1), m1.select_action(x))
                self.assertEqual(m1.dump_state(), b_pre)
                self.assertEqual((a1, q1), m2.select_action(x))

                # Pick two DIFFERENT unseen true classes both != a1 (both give rew=0!)
                wrong_a = (a1 + 1) % 5
                wrong_b = (a1 + 3) % 5
                self.assertNotEqual(wrong_a, wrong_b)
                if t % 3 == 0:
                    # Positive reward step (identical y == a1)
                    _, r1, _ = m1.act_and_observe_bandit(x, a1)
                    _, r2, _ = m2.act_and_observe_bandit(x, a1)
                    self.assertEqual((r1, r2), (1, 1))
                else:
                    # Zero reward step with DIFFERENT hidden true labels -> state MUST stay BIT-EXACT!
                    _, r1, _ = m1.act_and_observe_bandit(x, wrong_a)
                    _, r2, _ = m2.act_and_observe_bandit(x, wrong_b)
                    self.assertEqual((r1, r2), (0, 0))
                self.assertEqual(m1.dump_state(), m2.dump_state(), f"{type(m1).__name__} leaked hidden label at t={t}")

    def test_fused_act_and_observe_matches_separate_calls_and_state_size_bytes(self) -> None:
        sb = get_e010_split(load_e010_dataset("covtype"), "covtype", "sandbox")[:80]
        pairs = [
            (NonContextualBanditUCB(7, 12), NonContextualBanditUCB(7, 12)),
            (SingleBanditSoftmax(7, 12, use_nl=False, c_ucb=0.0, eps=0.08), SingleBanditSoftmax(7, 12, use_nl=False, c_ucb=0.0, eps=0.08)),
            (SingleBanditSoftmax(7, 12, use_nl=False, c_ucb=0.5), SingleBanditSoftmax(7, 12, use_nl=False, c_ucb=0.5)),
            (SingleBanditSoftmax(7, 12, use_nl=True, lam=4.0, c_ucb=0.5), SingleBanditSoftmax(7, 12, use_nl=True, lam=4.0, c_ucb=0.5)),
            (GatedModRepBandit(7, 12, gate_enabled=False, c_ucb=0.5), GatedModRepBandit(7, 12, gate_enabled=False, c_ucb=0.5)),
            (GatedModRepBandit(7, 12, c_ucb=0.5), GatedModRepBandit(7, 12, c_ucb=0.5)),
        ]
        for m_sep, m_fus in pairs:
            for t, (x, y) in enumerate(sb):
                a_s, q_s = m_sep.select_action(x)
                r_s = 1 if a_s == y else 0
                m_sep.observe_feedback(x, a_s, r_s)
                a_f, r_f, q_f = m_fus.act_and_observe_bandit(x, y)
                self.assertEqual((a_s, r_s, q_s), (a_f, r_f, q_f), f"step {t} {type(m_sep).__name__}")
                b_s = m_sep.dump_state()
                b_f = m_fus.dump_state()
                self.assertEqual(b_s, b_f)
                self.assertEqual(m_fus.state_size_bytes(), len(b_f))

    def test_gated_off_bit_exact_with_single_linear_bandit_both_sandboxes(self) -> None:
        for spec in p11.DATASETS:
            sb = get_e010_split(load_e010_dataset(spec.name), spec.name, "sandbox")[:200]
            m_off = GatedModRepBandit(spec.n_classes, spec.d_raw, gate_enabled=False, c_ucb=0.5)
            m_ref = SingleBanditSoftmax(
                spec.n_classes, spec.d_raw, use_nl=False,
                lr=p11.MB_LR_LIN_FAST, gamma=p11.MB_GAMMA_LIN_FAST, lam=p11.NEWTON_LAM_LIN, c_ucb=0.5,
            )
            for t, (x, y) in enumerate(sb):
                self.assertEqual(m_off.act_and_observe_bandit(x, y), m_ref.act_and_observe_bandit(x, y), f"{spec.name} t={t}")
            self.assertEqual(m_off.W_lf, m_ref.W)
            self.assertEqual(m_off.H_lf, m_ref.H)

    def test_nonlinear_quadrant_and_entity_bandit_learning_from_1bit_feedback(self) -> None:
        # 4-arm XOR/radial nonlinear bandit (uniform random order): linear stuck near 25%, GatedModRepBandit learns from 1-bit feedback!
        import random
        rng = random.Random(11)
        lin = SingleBanditSoftmax(4, 2, use_nl=False, lr=1.0, gamma=0.995, lam=1.0, c_ucb=0.5)
        mod = GatedModRepBandit(4, 2, lr_nl=1.2, lam_nl=3.0, c_ucb=0.5)
        pts = [(-1.3, -1.3, 0), (1.3, 1.3, 0), (-1.3, 1.3, 1), (1.3, -1.3, 1), (0.0, 1.8, 2), (0.0, -1.8, 2), (1.8, 0.0, 3), (-1.8, 0.0, 3)]
        rl = rm = 0
        for t in range(1400):
            x0, x1, y = pts[rng.randrange(8)]
            x = (x0 + 0.07 * ((t % 3) - 1) + 0.031, x1 + 0.07 * (((t // 3) % 3) - 1) + 0.029)
            _, r1, _ = lin.act_and_observe_bandit(x, y)
            _, r2, _ = mod.act_and_observe_bandit(x, y)
            if t >= 400:
                rl += r1
                rm += r2
        self.assertGreater(rm / 1000.0, 0.60)
        self.assertLess(rl / 1000.0, 0.48)
        self.assertGreater((rm - rl) / 1000.0, 0.18)
        self.assertGreater(mod.last_w_cont, 0.55)

        # 5-arm arbitrary discrete integer entity bandit: EM EntitySketch learns purely from 1-bit reward!
        lin2 = SingleBanditSoftmax(5, 2, use_nl=False, lr=1.0, gamma=0.99, lam=1.0, c_ucb=0.5)
        mod2 = GatedModRepBandit(5, 2, lr_nl=1.2, lam_nl=3.0, c_ucb=0.5)
        rl2 = rm2 = 0
        for t in range(1200):
            eid = float((t * 7) % 25)
            y = int(eid) % 5
            x = (eid, 0.3 * (((t // 5) % 5) - 2))
            _, r1, _ = lin2.act_and_observe_bandit(x, y)
            _, r2, _ = mod2.act_and_observe_bandit(x, y)
            if t >= 400:
                rl2 += r1
                rm2 += r2
        self.assertGreater(rm2 / 800.0, 0.65)
        self.assertLess(rl2 / 800.0, 0.35)
        self.assertGreater((rm2 - rl2) / 800.0, 0.35)
        self.assertGreater(mod2.last_w_ent, 0.50)


class TestE011BinaryCodec6KB(unittest.TestCase):
    def test_exact_6KB_cap_and_idempotent_roundtrip_all_models(self) -> None:
        # Worst case: rialto (C=10, d=27) -> exact 5,950 B <= 6,144 B!
        m = GatedModRepBandit(10, 27)
        for t in range(40):
            x = tuple(float((t + j * 3) % 7) for j in range(27))
            m.act_and_observe_bandit(x, t % 10)
        blob = m.dump_state()
        self.assertEqual(len(blob), 5950)
        self.assertLessEqual(len(blob), p11.STATE_CAP_BYTES)
        m2 = GatedModRepBandit(10, 27)
        m2.restore_state(blob)
        self.assertEqual(blob, m2.dump_state())

        # Roundtrip ALL model classes & variants on both (7, 12) and (10, 27)
        for c, d in ((7, 12), (10, 27)):
            variants = [
                (NonContextualBanditUCB(c, d), NonContextualBanditUCB(c, d)),
                (SingleBanditSoftmax(c, d, use_nl=False, c_ucb=0.0, eps=0.05), SingleBanditSoftmax(c, d, use_nl=False, c_ucb=0.0, eps=0.05)),
                (SingleBanditSoftmax(c, d, use_nl=False, c_ucb=0.5), SingleBanditSoftmax(c, d, use_nl=False, c_ucb=0.5)),
                (SingleBanditSoftmax(c, d, use_nl=True, lam=4.0, c_ucb=0.5), SingleBanditSoftmax(c, d, use_nl=True, lam=4.0, c_ucb=0.5)),
                (GatedModRepBandit(c, d, gate_enabled=False), GatedModRepBandit(c, d, gate_enabled=False)),
                (GatedModRepBandit(c, d, use_cont=False, use_ent=True), GatedModRepBandit(c, d, use_cont=False, use_ent=True)),
                (GatedModRepBandit(c, d, use_cont=True, use_ent=False), GatedModRepBandit(c, d, use_cont=True, use_ent=False)),
                (GatedModRepBandit(c, d), GatedModRepBandit(c, d)),
            ]
            for a, b in variants:
                for t in range(30):
                    x = tuple(float((t + j * 2) % 6) for j in range(d))
                    a.act_and_observe_bandit(x, (t + d) % c)
                b1 = a.dump_state()
                self.assertLessEqual(len(b1), p11.STATE_CAP_BYTES)
                self.assertEqual(a.state_size_bytes(), len(b1))
                b.restore_state(b1)
                self.assertEqual(b1, b.dump_state())

    def test_restore_state_negative_validation(self) -> None:
        m = GatedModRepBandit(7, 12)
        for t in range(20):
            m.act_and_observe_bandit(tuple(float((t + j) % 5) for j in range(12)), t % 7)
        valid = bytearray(m.dump_state())

        for mut in (
            b"XX" + valid[2:],
            valid[:2] + bytes([99]) + valid[3:],
            valid[:3] + bytes([99]) + valid[4:],
            valid[:10],
            bytes(valid) + b"\x00" * 7000,
        ):
            with self.assertRaises(ValueError):
                m.restore_state(bytes(mut))

        # Unknown flag bit
        bf = bytearray(valid)
        bf[4] |= 0x80
        with self.assertRaises(ValueError):
            m.restore_state(bytes(bf))

        # Corrupt entity sketch bucket: qk > qn in SingleBanditSoftmax(use_nl=True)
        nl = SingleBanditSoftmax(7, 12, use_nl=True, lam=4.0)
        for t in range(20):
            nl.act_and_observe_bandit(tuple(float(t % 5) for _ in range(12)), t % 7)
        nb = bytearray(nl.dump_state())
        nb[-8] = 4
        nb[-7] = 19
        with self.assertRaises(ValueError):
            nl.restore_state(bytes(nb))

        # Invalid arm or reward rejected
        with self.assertRaises(ValueError):
            m.observe_feedback((0.0,) * 12, 7, 1)
        with self.assertRaises(ValueError):
            m.observe_feedback((0.0,) * 12, 0, 2)

    def test_runner_and_csv_roundtrip(self) -> None:
        sb = get_e010_split(load_e010_dataset("covtype"), "covtype", "sandbox")[:800]
        m = GatedModRepBandit(7, 12)
        rows = run_e011_blocks(m, "gated_modrep_bandit", "covtype", sb, 0, 400, check_state_every_step=True)
        self.assertEqual(len(rows), 2)
        for r in rows:
            self.assertLessEqual(int(r["peak_B"]), p11.STATE_CAP_BYTES)
            self.assertAlmostEqual(float(r["w_lin"]) + float(r["w_cont"]) + float(r["w_ent"]), 1.0, places=5)
            self.assertAlmostEqual(float(r["reward"]) + float(r["regret"]), 1.0, places=7)
        txt = e011.format_runs_csv(rows)
        parsed = e011.parse_runs_csv(txt)
        self.assertEqual(len(parsed), 2)
        self.assertAlmostEqual(float(parsed[0]["reward"]), float(rows[0]["reward"]), places=7)


if __name__ == "__main__":
    unittest.main()
