"""Unit tests for E014 (8 KB 4-Domain Cost-Sensitive Selective Abstention & Unbiased Online Platt Meta-Calibrator)."""

from __future__ import annotations

import multiprocessing
import random
import struct
import unittest
from concurrent.futures import ProcessPoolExecutor

from genesis import e014, protocol14 as p14
from genesis.multiclass_bandit_dim import get_e013_split, load_e013_dataset
from genesis.selective_abstain import (
    ABSTAIN,
    AlwaysAbstainModel,
    GatedModRepAbstain,
    OnlinePlattCalibrator,
    SingleAbstainSoftmax,
    run_e014_blocks,
)


class TestE014CausalityCalibrationAndEquivalence(unittest.TestCase):
    def test_protocol_and_4_datasets_ready(self) -> None:
        p14.validate_protocol()
        self.assertEqual(len(p14.DATASETS), 4)
        self.assertEqual(p14.COST_ABSTAIN, 0.25)
        self.assertEqual(p14.TAU_BAYES, 0.75)

    def test_strict_asymmetric_feedback_zero_label_leakage_and_readonly_decide(self) -> None:
        """Prove:
        1. decide(x) is strictly read-only.
        2. When acting autonomously and wrong (decision >= 0, r_t == 0), changing y_true among
           other wrong classes produces bit-for-bit identical outputs and state!
        3. When ABSTAIN (-1), human label y_true updates model & sketch cleanly.
        """
        rng = random.Random(1414)
        x_warm = (1.0, 2.0, 3.0, 4.0, 5.0, 6.0)
        x_test = (1.0, 2.0, 3.0, 4.0, 5.0, 6.0)
        factories = (
            lambda: SingleAbstainSoftmax(6, 6, use_nl=False, lr=1.2, gamma=0.99, cal_gamma=0.99),
            lambda: SingleAbstainSoftmax(6, 6, use_nl=True, lr=1.2, gamma=0.994, lam0=1.5, dim_scaled=True),
            lambda: GatedModRepAbstain(6, 6, lr_nl=1.2, lam0_nl=1.5, cal_gamma=0.992),
        )
        for make_m in factories:
            m1 = make_m()
            m2 = make_m()
            # Warm up on class 0 until model becomes confident enough to act autonomously (>0.75)
            for _ in range(40):
                m1.act_and_observe(x_warm, 0)
                m2.act_and_observe(x_warm, 0)
            blob_before = m1.dump_state()
            dec, a_star, p_cal = m1.decide(x_test)
            self.assertEqual(m1.dump_state(), blob_before, "decide() must be strictly read-only")
            self.assertEqual(dec, 0, "expected autonomous action 0 after 40 consistent observations")
            self.assertGreaterEqual(p_cal, p14.TAU_BAYES)

            # Now feed two DIFFERENT wrong labels (y=2 vs y=5) -> autonomous 1-bit feedback r_t=0 must be IDENTICAL!
            o1 = m1.act_and_observe(x_test, 2)
            o2 = m2.act_and_observe(x_test, 5)
            self.assertEqual(o1[0], 0)
            self.assertEqual(o1[3], p14.COST_ERROR)
            self.assertEqual(o1[4], 0)
            self.assertEqual(o1, o2)
            self.assertEqual(m1.dump_state(), m2.dump_state())

            # Fresh model abstains on cold start and learns differently from y=1 vs y=4 via human oracle
            c1 = make_m()
            c2 = make_m()
            x_cold = tuple(rng.gauss(0.0, 1.0) for _ in range(6))
            d1, _, _, cost1, _ = c1.act_and_observe(x_cold, 1)
            d2, _, _, cost2, _ = c2.act_and_observe(x_cold, 4)
            self.assertEqual(d1, ABSTAIN)
            self.assertEqual(d2, ABSTAIN)
            self.assertEqual(cost1, p14.COST_ABSTAIN)
            self.assertEqual(cost2, p14.COST_ABSTAIN)
            self.assertNotEqual(c1.dump_state(), c2.dump_state())

    def test_online_platt_calibrator_fixes_overconfidence_and_cuts_cost(self) -> None:
        rng = random.Random(1400)
        cal = OnlinePlattCalibrator(gamma=0.99, use_epi_js=False)
        raw_cost = 0.0
        cal_cost = 0.0
        # Severe overconfidence: raw model constantly outputs q=0.90 while true accuracy is only 50%!
        for t in range(600):
            q_raw = 0.90
            ok = 1 if rng.random() < 0.50 else 0
            p_cal = cal.predict(q_raw)
            if t >= 100:
                raw_cost += (0.0 if ok else 1.0)  # raw 0.90 >= 0.75 always acts -> cost ~0.50
                cal_cost += p14.COST_ABSTAIN if p_cal < p14.TAU_BAYES else (0.0 if ok else 1.0)
            cal.update(q_raw, ok)
        self.assertLess(cal.predict(0.90), 0.65)
        self.assertLess(cal_cost / 500, 0.28)
        self.assertGreater(raw_cost / 500, 0.42)

    def test_gated_off_bit_exact_and_fused_equivalence_all_4_sandboxes(self) -> None:
        for spec in p14.DATASETS:
            sb = get_e013_split(load_e013_dataset(spec.name), spec.name, "sandbox")[:200]
            m_off = GatedModRepAbstain(spec.n_classes, spec.d_raw, gate_enabled=False, cal_gamma=0.992)
            m_ref = SingleAbstainSoftmax(
                spec.n_classes, spec.d_raw, use_nl=False,
                lr=p14.MB_LR_LIN_FAST, gamma=p14.MB_GAMMA_LIN_FAST,
                lam0=p14.MB_LAM0_LIN_FAST, dim_scaled=True,
                cal_gamma=0.992, use_cal=True,
            )
            m_sep = GatedModRepAbstain(spec.n_classes, spec.d_raw, cal_gamma=0.992)
            m_fus = GatedModRepAbstain(spec.n_classes, spec.d_raw, cal_gamma=0.992)
            for x, y in sb:
                self.assertEqual(m_off.act_and_observe(x, y), m_ref.act_and_observe(x, y))
                dec, a_star, p_cal = m_sep.decide(x)
                ok = 1 if a_star == y else 0
                if dec == ABSTAIN:
                    cost = p14.COST_ABSTAIN
                    m_sep.observe_outcome(x, dec, a_star, y)
                else:
                    cost = 0.0 if ok == 1 else p14.COST_ERROR
                    m_sep.observe_outcome(x, dec, a_star, ok)
                self.assertEqual((dec, a_star, p_cal, cost, ok), m_fus.act_and_observe(x, y))


class TestE014BinaryCodec8KBAndParallel(unittest.TestCase):
    def test_exact_8KB_cap_and_idempotent_roundtrip_all_4_domains(self) -> None:
        rng = random.Random(14014)
        for spec in p14.DATASETS:
            c, d = spec.n_classes, spec.d_raw
            xs = [tuple(rng.gauss(0.0, 1.0) for _ in range(d)) for _ in range(15)]
            ys = [rng.randrange(c) for _ in range(15)]
            factories = [
                lambda c=c, d=d: AlwaysAbstainModel(c, d),
                lambda c=c, d=d: SingleAbstainSoftmax(c, d, use_nl=False, cal_gamma=0.99),
                lambda c=c, d=d: SingleAbstainSoftmax(c, d, use_nl=True, lam0=2.0, dim_scaled=True, cal_gamma=0.992),
                lambda c=c, d=d: GatedModRepAbstain(c, d, gate_enabled=False, cal_gamma=0.992),
                lambda c=c, d=d: GatedModRepAbstain(c, d, never_abstain=True, use_cal=False),
                lambda c=c, d=d: GatedModRepAbstain(c, d, use_cal=False),
                lambda c=c, d=d: GatedModRepAbstain(c, d, use_cal=True, use_epi_js=True, cal_gamma=0.992),
                lambda c=c, d=d: GatedModRepAbstain(c, d, use_cont=False, use_ent=False, cal_gamma=0.992),
                lambda c=c, d=d: GatedModRepAbstain(c, d, use_cont=False, use_ent=True, cal_gamma=0.992),
                lambda c=c, d=d: GatedModRepAbstain(c, d, use_cont=True, use_ent=False, cal_gamma=0.992),
                lambda c=c, d=d: GatedModRepAbstain(c, d, use_cont=True, use_ent=True, cal_gamma=0.992),
            ]
            for make_m in factories:
                m = make_m()
                for x, y in zip(xs, ys):
                    m.act_and_observe(x, y)
                blob1 = m.dump_state()
                self.assertEqual(len(blob1), m.state_size_bytes())
                self.assertLessEqual(len(blob1), p14.STATE_CAP_BYTES)
                m_clone = make_m()
                m_clone.restore_state(blob1)
                self.assertEqual(m_clone.dump_state(), blob1)

    def test_restore_state_negative_validation_and_csv_roundtrip(self) -> None:
        m = GatedModRepAbstain(6, 32, cal_gamma=0.992)
        blob = m.dump_state()
        for bad in (
            b"",
            b"GD" + blob[2:],
            blob[:2] + b"\x99" + blob[3:],
            blob[:3] + b"\x77" + blob[4:],
            blob[:-1],
            blob + b"\x00",
            b"\x00" * (p14.STATE_CAP_BYTES + 1),
        ):
            with self.assertRaises(ValueError):
                m.restore_state(bad)

        # Negative validation on OnlinePlattCalibrator NaN / negative curvature / out-of-bounds weight
        cal = OnlinePlattCalibrator(gamma=0.992, use_epi_js=False)
        for bad_vals in (
            [float("nan"), 1.0, 0.0, 0.0],
            [0.0, 1.0, -0.5, 0.0],
            [10.0, 1.0, 0.0, 0.0],
        ):
            with self.assertRaises(ValueError):
                cal.restore_floats(bad_vals)

        sb_gas = get_e013_split(load_e013_dataset("gasdrift"), "gasdrift", "sandbox")[:400]
        rows = run_e014_blocks(m, "gated_modrep_abst", "gasdrift", sb_gas, 0, 200, check_state_every_step=True)
        self.assertEqual(len(rows), 2)
        for r in rows:
            self.assertLessEqual(int(r["peak_B"]), p14.STATE_CAP_BYTES)
            self.assertAlmostEqual(float(r["coverage"]) + float(r["abstain_rate"]), 1.0, places=7)
            self.assertAlmostEqual(float(r["w_lin"]) + float(r["w_cont"]) + float(r["w_ent"]), 1.0, places=5)
        parsed = e014.parse_runs_csv(e014.format_runs_csv(rows))
        self.assertEqual(len(parsed), 2)
        self.assertAlmostEqual(float(parsed[0]["cost"]), float(rows[0]["cost"]), places=7)

    def test_parallel_workers_bit_exact_on_4_sandboxes(self) -> None:
        sb_mini = {
            name: get_e013_split(load_e013_dataset(name), name, "sandbox")[:100]
            for name in p14.DATASET_NAMES
        }
        e014._FORK_DEV_SPLITS = sb_mini
        tasks = [
            ("gated_modrep", 0, name, (1.0, 2.0, 0.992))
            for name in p14.DATASET_NAMES
        ] + [
            ("nl_abst", 0, name, (1.0, 1.5, 0.992))
            for name in p14.DATASET_NAMES
        ]
        seq = [e014._eval_dev_task(t) for t in tasks]
        if e014._can_fork(2):
            ctx = multiprocessing.get_context("fork")
            with ProcessPoolExecutor(max_workers=2, mp_context=ctx) as ex:
                par = list(ex.map(e014._eval_dev_task, tasks))
            self.assertEqual(seq, par)


if __name__ == "__main__":
    unittest.main()
