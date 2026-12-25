"""Comprehensive unit tests for E016 8 KB Asymmetric Critical-Risk (5x) & Unknown Dynamic SLA (30% <-> 10%) HITL."""

from __future__ import annotations

import copy
import math
import random
import unittest
from collections import deque

from genesis import e016, protocol16 as p16
from genesis.multiclass_bandit_dim import get_e013_split, load_e013_dataset
from genesis.risk_pi_abstain import (
    DUAL_MODE_FIXED_B,
    DUAL_MODE_FIXED_CHOW,
    DUAL_MODE_NEVER,
    DUAL_MODE_PERIODIC,
    DUAL_MODE_PI,
    GatedRiskPI,
    OnlineTempScaler,
    SingleRiskPI,
    run_e016_blocks,
    run_e016_stream_cost,
)
from genesis.selective_abstain import ABSTAIN


class TestE016CausalityRiskAndPIControl(unittest.TestCase):
    def test_protocol_and_dynamic_sla_invariants(self) -> None:
        self.assertEqual(p16.STATE_CAP_BYTES, 8192)
        self.assertEqual(p16.COST_CRITICAL, 5.0)
        self.assertEqual(p16.COST_ROUTINE, 1.0)
        self.assertEqual(p16.COST_ABSTAIN, 0.25)
        self.assertEqual(p16.HUMAN_DELAY, 10)
        self.assertEqual(len(p16.MODEL_NAMES), 15)
        self.assertEqual(p16.sla_rate(0), 0.30)
        self.assertEqual(p16.sla_rate(1599), 0.30)
        self.assertEqual(p16.sla_rate(1600), 0.10)
        self.assertEqual(p16.sla_rate(3199), 0.10)
        self.assertEqual(p16.sla_rate(3200), 0.30)
        self.assertEqual(len(p16.LIN_RISK_LR_GRID) * len(p16.LIN_RISK_GAMMA_GRID) * len(p16.LIN_RISK_ETA_GRID), 12)
        self.assertEqual(len(p16.GATED_LIN_LR_GRID) * len(p16.GATED_LIN_GAMMA_FAST_GRID) * len(p16.GATED_LIN_ETA_GRID), 12)
        self.assertEqual(len(p16.NL_RISK_LR_GRID) * len(p16.NL_RISK_LAM0_GRID) * len(p16.NL_RISK_ETA_GRID), 12)
        self.assertEqual(len(p16.MODREP_LR_NL_GRID) * len(p16.MODREP_LAM0_NL_GRID) * len(p16.MODREP_ETA_GRID), 12)

    def test_bayes_asymmetric_risk_action_and_temp_scaler_calibration(self) -> None:
        """Verify Bayes minimum expected-risk action protects critical classes when 5*p_crit > 1*p_routine,
        and 8-B OnlineTempScaler cools overconfident logits under 1-bit feedback.
        """
        # 1) When p = [0.25 (crit, w=5), 0.60 (rout, w=1), 0.15 (rout, w=1)],
        #    argmax p picks class 1 (expected loss 0.25*5 + 0.15*1 = 1.40),
        #    while Bayes risk action picks class 0 (expected loss 0.60*1 + 0.15*1 = 0.75)!
        from genesis.risk_pi_abstain import _decide_from_probs

        cw = p16.class_miss_weights(4)  # (5, 1, 1, 5)
        probs = [0.25, 0.55, 0.15, 0.05]
        dec_risk, a_risk, _ = _decide_from_probs(probs, cw, True, DUAL_MODE_NEVER, 0.0, 0.0, 0.0, 0)
        dec_blind, a_blind, _ = _decide_from_probs(probs, cw, False, DUAL_MODE_NEVER, 0.0, 0.0, 0.0, 0)
        self.assertEqual((dec_risk, a_risk), (0, 0))
        self.assertEqual((dec_blind, a_blind), (1, 1))

        # 2) OnlineTempScaler cools severely overconfident predictions under 1-bit feedback
        ts = OnlineTempScaler()
        rng = random.Random(16001)
        q_over = [0.95, 0.02, 0.02, 0.01]  # claims 95% confident, actually 60% accurate
        for _ in range(300):
            p, z = ts.calibrate(q_over)
            rew = 1 if rng.random() < 0.60 else 0
            ts.update_bandit(z, 0, rew)
        p_after, _ = ts.calibrate(q_over)
        self.assertLess(ts.theta, -0.3)
        self.assertLess(p_after[0], 0.78)

    def test_strict_delayed_and_one_bit_zero_label_leakage_and_readonly_decide(self) -> None:
        c, d_raw = 6, 12
        rng = random.Random(202616)
        stream = [
            (tuple(float(rng.randint(0, 8)) for _ in range(d_raw)), rng.randrange(c))
            for _ in range(70)
        ]
        factories = [
            lambda: SingleRiskPI(c, d_raw, use_nl=False, lr=1.0, gamma=0.99),
            lambda: SingleRiskPI(c, d_raw, use_nl=True, lr=1.0, gamma=0.992, lam0=2.0, dim_scaled=True),
            lambda: GatedRiskPI(c, d_raw, lr_nl=1.0, lam0_nl=2.0, eta_i=0.014),
            lambda: GatedRiskPI(c, d_raw, risk_aware=False, dual_mode=DUAL_MODE_PI),
            lambda: GatedRiskPI(c, d_raw, dual_mode=DUAL_MODE_FIXED_B),
            lambda: GatedRiskPI(c, d_raw, gate_enabled=False),
        ]
        for make_m in factories:
            m = make_m()
            x0, _ = stream[0]
            b0 = m.dump_state()
            d0 = m.decide(x0, tokens=8.0)
            self.assertEqual(b0, m.dump_state())
            self.assertEqual(m.decide(x0, tokens=8.0), d0)
            with self.assertRaises(ValueError):
                m.observe_step(x0, ABSTAIN, d0[1], 0, True, 7.0)

            m1, m2 = make_m(), make_m()
            q1, q2 = deque(), deque()
            tok1 = tok2 = p16.TOKEN_INIT
            probe_t = None

            for t, (x, y) in enumerate(stream):
                while q1 and q1[0][0] <= t:
                    _, xo, yo = q1.popleft()
                    m1.observe_delayed_label(xo, yo)
                while q2 and q2[0][0] <= t:
                    _, xo, yo = q2.popleft()
                    m2.observe_delayed_label(xo, yo)
                bt = p16.sla_rate(t)
                tok1 = min(p16.TOKEN_CAP, tok1 + bt)
                tok2 = min(p16.TOKEN_CAP, tok2 + bt)
                d1 = m1.decide(x, tok1)
                d2 = m2.decide(x, tok2)
                if probe_t is None or t < probe_t + p16.HUMAN_DELAY:
                    self.assertEqual(d1, d2)
                    self.assertEqual(m1.dump_state(), m2.dump_state())

                dec1, a1, _p1, w1 = d1
                dec2, a2, _p2, w2 = d2
                if probe_t is None and dec1 == ABSTAIN:
                    probe_t = t
                    tok1 -= 1.0
                    tok2 -= 1.0
                    m1.observe_step(x, ABSTAIN, a1, None, w1, tok1)
                    m2.observe_step(x, ABSTAIN, a2, None, w2, tok2)
                    q1.append((t + p16.HUMAN_DELAY, x, y))
                    q2.append((t + p16.HUMAN_DELAY, x, (y + 1) % c))
                    continue

                if dec1 == ABSTAIN:
                    tok1 -= 1.0
                    m1.observe_step(x, ABSTAIN, a1, None, w1, tok1)
                    q1.append((t + p16.HUMAN_DELAY, x, y))
                else:
                    m1.observe_step(x, dec1, a1, 1 if dec1 == y else 0, w1, tok1)

                if dec2 == ABSTAIN:
                    tok2 -= 1.0
                    m2.observe_step(x, ABSTAIN, a2, None, w2, tok2)
                    q2.append((t + p16.HUMAN_DELAY, x, y))
                else:
                    m2.observe_step(x, dec2, a2, 1 if dec2 == y else 0, w2, tok2)

            self.assertIsNotNone(probe_t)
            self.assertNotEqual(m1.dump_state(), m2.dump_state())

    def test_budget_blind_pi_adapts_to_30_10_sla_shifts_and_respects_hard_cap(self) -> None:
        """Under alternating 30% <-> 10% SLA shifts, budget-blind PI controller respects hard SLA cap
        and slashes starvation compared to both greedy Chow and E015 fixed-B dual control.
        """
        c, d_raw = 6, 8
        rng = random.Random(16002)
        rows = tuple((tuple(rng.gauss(0.0, 1.0) for _ in range(d_raw)), rng.randrange(c)) for _ in range(3200))
        m_pi = GatedRiskPI(c, d_raw, eta_i=0.014, dual_mode=DUAL_MODE_PI)
        m_fb = GatedRiskPI(c, d_raw, eta_i=0.014, dual_mode=DUAL_MODE_FIXED_B)
        m_fc = GatedRiskPI(c, d_raw, eta_i=0.014, dual_mode=DUAL_MODE_FIXED_CHOW)

        b_pi = run_e016_blocks(m_pi, "gated_risk_pi", "covtype", rows, 0, block_size=400)
        b_fb = run_e016_blocks(m_fb, "gated_fixed_b_dual", "covtype", rows, 0, block_size=400)
        b_fc = run_e016_blocks(m_fc, "gated_fixed_chow", "covtype", rows, 0, block_size=400)

        max_rate = p16.max_allowed_abstain_rate(len(rows))
        for blks in (b_pi, b_fb, b_fc):
            self.assertLessEqual(sum(b["abstain_rate"] for b in blks) / len(blks), max_rate)

        stv_pi = sum(b["starved_rate"] for b in b_pi) / len(b_pi)
        stv_fb = sum(b["starved_rate"] for b in b_fb) / len(b_fb)
        stv_fc = sum(b["starved_rate"] for b in b_fc) / len(b_fc)
        self.assertLess(stv_pi, stv_fb)
        self.assertLess(stv_pi, 0.10 * stv_fc)

    def test_gated_off_bit_exact_and_fused_equivalence_all_4_sandboxes(self) -> None:
        for ds in p16.DATASET_NAMES:
            spec = p16.DATASET_MAP[ds]
            rows = get_e013_split(load_e013_dataset(ds), ds, "sandbox")[:300]
            m_off = GatedRiskPI(spec.n_classes, spec.d_raw, gate_enabled=False, eta_i=0.014)
            m_ref = SingleRiskPI(
                spec.n_classes, spec.d_raw, use_nl=False,
                lr=p16.MB_LR_LIN_FAST, gamma=p16.MB_GAMMA_LIN_FAST, lam0=p16.MB_LAM0_LIN_FAST,
                dim_scaled=True, eta_i=0.014, use_temp=True, risk_aware=True, dual_mode=DUAL_MODE_PI,
            )
            self.assertEqual(run_e016_stream_cost(m_off, rows), run_e016_stream_cost(m_ref, rows))
            self.assertEqual(m_off.W_lf, m_ref.W)
            self.assertEqual(m_off.temp.theta, m_ref.temp.theta)
            self.assertEqual(m_off.lam_dual, m_ref.lam_dual)

            # Verify fused step_fused == decide + observe_step bit-for-bit
            m_a = GatedRiskPI(spec.n_classes, spec.d_raw, eta_i=0.014)
            m_b = GatedRiskPI(spec.n_classes, spec.d_raw, eta_i=0.014)
            qa, qb = deque(), deque()
            ta = tb = p16.TOKEN_INIT
            for t, (x, y) in enumerate(rows[:120]):
                while qa and qa[0][0] <= t:
                    _, xo, yo = qa.popleft()
                    m_a.observe_delayed_label(xo, yo)
                while qb and qb[0][0] <= t:
                    _, xo, yo = qb.popleft()
                    m_b.observe_delayed_label(xo, yo)
                bt = p16.sla_rate(t)
                ta = min(p16.TOKEN_CAP, ta + bt)
                tb = min(p16.TOKEN_CAP, tb + bt)
                da, asa, pa, wa, _ca, _oka, ta = m_a.step_fused(x, y, ta)
                if da == ABSTAIN:
                    qa.append((t + p16.HUMAN_DELAY, x, y))

                db, asb, pb, wb = m_b.decide(x, tb)
                self.assertEqual((da, asa, pa, wa), (db, asb, pb, wb))
                if db == ABSTAIN:
                    tb -= 1.0
                    m_b.observe_step(x, ABSTAIN, asb, None, wb, tb)
                    qb.append((t + p16.HUMAN_DELAY, x, y))
                else:
                    m_b.observe_step(x, db, asb, 1 if db == y else 0, wb, tb)
                self.assertAlmostEqual(ta, tb, places=12)
            self.assertEqual(m_a.dump_state(), m_b.dump_state())


class TestE016BinaryCodec8KBAndParallel(unittest.TestCase):
    def test_exact_8KB_cap_and_midflight_roundtrip_all_models_all_4_domains(self) -> None:
        for ds in p16.DATASET_NAMES:
            spec = p16.DATASET_MAP[ds]
            rows = get_e013_split(load_e013_dataset(ds), ds, "sandbox")[:150]
            c, d = spec.n_classes, spec.d_raw
            factories = [
                lambda: SingleRiskPI(c, d, use_nl=False, lr=0.8, gamma=0.995, eta_i=0.014),
                lambda: SingleRiskPI(c, d, use_nl=True, lr=1.0, gamma=0.992, lam0=2.0, dim_scaled=True, eta_i=0.014),
                lambda: GatedRiskPI(c, d, gate_enabled=False, eta_i=0.014),
                lambda: GatedRiskPI(c, d, use_temp=False, risk_aware=False, dual_mode=DUAL_MODE_NEVER),
                lambda: GatedRiskPI(c, d, use_temp=False, risk_aware=False, dual_mode=DUAL_MODE_PERIODIC),
                lambda: GatedRiskPI(c, d, use_cont=False, use_ent=False, eta_i=0.014),
                lambda: GatedRiskPI(c, d, use_cont=False, use_ent=True, eta_i=0.014),
                lambda: GatedRiskPI(c, d, use_cont=True, use_ent=False, eta_i=0.014),
                lambda: GatedRiskPI(c, d, risk_aware=False, dual_mode=DUAL_MODE_PI, eta_i=0.014),
                lambda: GatedRiskPI(c, d, dual_mode=DUAL_MODE_FIXED_CHOW, eta_i=0.014),
                lambda: GatedRiskPI(c, d, dual_mode=DUAL_MODE_FIXED_B, eta_i=0.014),
                lambda: GatedRiskPI(c, d, use_temp=False, eta_i=0.014),
                lambda: GatedRiskPI(c, d, eta_i=0.014),
                lambda: GatedRiskPI(c, d, full_oracle=True, eta_i=0.014),
            ]
            for make_m in factories:
                m1 = make_m()
                q1: deque[tuple[int, tuple[float, ...], int]] = deque()
                tok1 = p16.TOKEN_INIT
                for t, (x, y) in enumerate(rows[:90]):
                    while q1 and q1[0][0] <= t:
                        _, xo, yo = q1.popleft()
                        m1.observe_delayed_label(xo, yo)
                    tok1 = min(p16.TOKEN_CAP, tok1 + p16.sla_rate(t))
                    dec, *_, tok1 = m1.step_fused(x, y, tok1)
                    if dec == ABSTAIN:
                        q1.append((t + p16.HUMAN_DELAY, x, y))

                blob1 = m1.dump_state()
                self.assertEqual(len(blob1), m1.state_size_bytes())
                self.assertLessEqual(len(blob1), p16.STATE_CAP_BYTES)

                m2 = make_m()
                m2.restore_state(blob1)
                self.assertEqual(m2.dump_state(), blob1)

                m1.restore_state(blob1)
                q2 = copy.deepcopy(q1)
                tok2 = tok1
                for t_off, (x, y) in enumerate(rows[90:]):
                    t = 90 + t_off
                    while q1 and q1[0][0] <= t:
                        _, xo, yo = q1.popleft()
                        m1.observe_delayed_label(xo, yo)
                    while q2 and q2[0][0] <= t:
                        _, xo, yo = q2.popleft()
                        m2.observe_delayed_label(xo, yo)
                    bt = p16.sla_rate(t)
                    tok1 = min(p16.TOKEN_CAP, tok1 + bt)
                    tok2 = min(p16.TOKEN_CAP, tok2 + bt)
                    r1 = m1.step_fused(x, y, tok1)
                    r2 = m2.step_fused(x, y, tok2)
                    self.assertEqual(r1, r2)
                    tok1, tok2 = r1[-1], r2[-1]
                    if r1[0] == ABSTAIN:
                        q1.append((t + p16.HUMAN_DELAY, x, y))
                        q2.append((t + p16.HUMAN_DELAY, x, y))
                self.assertEqual(m1.dump_state(), m2.dump_state())

    def test_restore_state_negative_validation_and_csv_roundtrip(self) -> None:
        m = GatedRiskPI(10, 27, eta_i=0.014)
        self.assertLessEqual(m.state_size_bytes(), p16.STATE_CAP_BYTES)
        blob = bytearray(m.dump_state())
        with self.assertRaises(ValueError):
            m.restore_state(b"BAD")
        bad_magic = bytearray(blob)
        bad_magic[0] = ord("X")
        with self.assertRaises(ValueError):
            m.restore_state(bytes(bad_magic))
        bad_ver = bytearray(blob)
        bad_ver[2] = 99
        with self.assertRaises(ValueError):
            m.restore_state(bytes(bad_ver))
        bad_np = bytearray(blob)
        bad_np[6] = p16.HUMAN_DELAY + 1
        with self.assertRaises(ValueError):
            m.restore_state(bytes(bad_np))
        with self.assertRaises(ValueError):
            m.restore_state(bytes(blob[:-1]))

        cov_sb = get_e013_split(load_e013_dataset("covtype"), "covtype", "sandbox")[:800]
        blks = run_e016_blocks(GatedRiskPI(7, 12), "gated_risk_pi", "covtype", cov_sb, 0, block_size=400)
        csv_txt = e016.format_runs_csv(blks)
        parsed = e016.parse_runs_csv(csv_txt)
        self.assertEqual(len(parsed), 2)
        self.assertEqual(e016.format_runs_csv(parsed), csv_txt)

    def test_parallel_workers_bit_exact_on_4_sandboxes(self) -> None:
        ds_all = {ds: load_e013_dataset(ds) for ds in p16.DATASET_NAMES}
        orig_get = e016.get_e013_split
        try:
            e016.get_e013_split = lambda rows, name, split: orig_get(rows, name, "sandbox")[:200]
            s1 = e016.select_on_dev(ds_all, jobs=1)
            s2 = e016.select_on_dev(ds_all, jobs=2)
            self.assertEqual(s1, s2)
        finally:
            e016.get_e013_split = orig_get


if __name__ == "__main__":
    unittest.main()
