"""Comprehensive unit tests for E012 8 KB 3-domain multi-class contextual bandit, PosOnly sketch, and Page-Hinkley UCB."""

from __future__ import annotations

import struct
import tempfile
import unittest
from pathlib import Path

from genesis import e012
from genesis import protocol12 as p12
from genesis.multiclass_bandit_ph import (
    BanditEntitySketchPosOnly,
    GatedModRepBanditPH,
    NonContextualBanditUCB12,
    SingleBanditSoftmaxPH,
    _ph_effective_c,
    _ph_update,
    get_e012_split,
    load_e012_dataset,
    run_e012_blocks,
)


class TestE012DataProtocolAndCausality(unittest.TestCase):
    def test_protocol_and_all_3_datasets_dual_sha256(self) -> None:
        p12.validate_protocol()
        self.assertEqual(p12.STATE_CAP_BYTES, 8192)
        for spec in p12.DATASETS:
            rows = load_e012_dataset(spec.name)
            self.assertEqual(len(rows), spec.total_rows)
            self.assertEqual(len(get_e012_split(rows, spec.name, "sandbox")), spec.sandbox_end)
            self.assertEqual(len(get_e012_split(rows, spec.name, "dev")), spec.dev_end - spec.dev_start)
            self.assertEqual(len(get_e012_split(rows, spec.name, "test")), spec.test_blocks * spec.block_size)
            self.assertEqual(len(rows[0][0]), spec.d_raw)

    def test_tampered_insects_dataset_rejected(self) -> None:
        repo = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as td:
            dst = Path(td) / "data" / "e012"
            dst.mkdir(parents=True)
            raw = bytearray((repo / "data" / "e012" / "insects_40k.csv.gz").read_bytes())
            raw[-7] ^= 0xFF
            (dst / "insects_40k.csv.gz").write_bytes(bytes(raw))
            with self.assertRaises(ValueError):
                load_e012_dataset("insects", root=Path(td))

    def test_zero_label_leakage_and_pos_only_sketch_invariant(self) -> None:
        # 1. PosOnly EntitySketch MUST NOT increment counts on reward == 0!
        sk = BanditEntitySketchPosOnly(6, 4)
        _, keys = sk.class_scores_and_keys((1.0, 2.0, 0.5, 3.0))
        self.assertGreater(len(keys), 0)
        for _ in range(10):
            sk.update_bandit(keys, arm=2, reward=0)
        self.assertEqual(sk.base_n, 0.0)
        self.assertEqual(sum(sk.bn), 0.0)
        sk.update_bandit(keys, arm=2, reward=1)
        self.assertEqual(sk.base_n, 1.0)
        self.assertEqual(sk.base[2], 1.0)

        # 2. Strict 1-bit partial feedback zero hidden-label leakage across ALL bandit classes!
        factories = [
            lambda: NonContextualBanditUCB12(6, 3),
            lambda: SingleBanditSoftmaxPH(6, 3, use_nl=False, c_ucb=0.0, eps=0.08),
            lambda: SingleBanditSoftmaxPH(6, 3, use_nl=False, c_ucb=0.6, ph_gated=True),
            lambda: SingleBanditSoftmaxPH(6, 3, use_nl=True, lam=4.0, c_ucb=0.6),
            lambda: GatedModRepBanditPH(6, 3, gate_enabled=False, c_ucb=0.8),
            lambda: GatedModRepBanditPH(6, 3, use_cont=False, use_ent=True, c_ucb=0.8),
            lambda: GatedModRepBanditPH(6, 3, use_cont=True, use_ent=False, c_ucb=0.8),
            lambda: GatedModRepBanditPH(6, 3, c_ucb=0.8, ph_gated=True),
        ]
        for fac in factories:
            m1, m2 = fac(), fac()
            for t in range(40):
                x = (float(t % 5), 0.3 * ((t * 3) % 7 - 3), float((t * 2) % 4))
                a1, q1 = m1.select_action(x)
                b_pre = m1.dump_state()
                self.assertEqual((a1, q1), m1.select_action(x))
                self.assertEqual(m1.dump_state(), b_pre)
                self.assertEqual((a1, q1), m2.select_action(x))
                wrong_a = (a1 + 1) % 6
                wrong_b = (a1 + 4) % 6
                if t % 3 == 0:
                    _, r1, _ = m1.act_and_observe_bandit(x, a1)
                    _, r2, _ = m2.act_and_observe_bandit(x, a1)
                    self.assertEqual((r1, r2), (1, 1))
                else:
                    _, r1, _ = m1.act_and_observe_bandit(x, wrong_a)
                    _, r2, _ = m2.act_and_observe_bandit(x, wrong_b)
                    self.assertEqual((r1, r2), (0, 0))
                self.assertEqual(m1.dump_state(), m2.dump_state(), f"{type(m1).__name__} leaked hidden label at t={t}")

    def test_page_hinkley_silent_when_calm_and_spikes_on_drift(self) -> None:
        ell_bar, ph = 0.50, 0.0
        # 100 calm high-confidence correct predictions -> ph_cusum stays 0, c_eff == 0!
        for t in range(100):
            ell_bar, ph = _ph_update(ell_bar, ph, q_arm=0.88, reward=1, step_count=t)
        self.assertEqual(_ph_effective_c(0.8, ph, ph_gated=True), 0.0)
        # Sudden abrupt drift (10 confident failures in a row!) -> ph spikes past PH_TAU_ON -> c_eff > 0!
        for t in range(100, 110):
            ell_bar, ph = _ph_update(ell_bar, ph, q_arm=0.88, reward=0, step_count=t)
        self.assertGreater(_ph_effective_c(0.8, ph, ph_gated=True), 0.5)

    def test_gated_off_bit_exact_and_fused_equivalence_all_3_sandboxes(self) -> None:
        for spec in p12.DATASETS:
            sb = get_e012_split(load_e012_dataset(spec.name), spec.name, "sandbox")[:150]
            m_off = GatedModRepBanditPH(spec.n_classes, spec.d_raw, gate_enabled=False, ph_gated=True, c_ucb=0.8)
            m_ref = SingleBanditSoftmaxPH(
                spec.n_classes, spec.d_raw, use_nl=False,
                lr=p12.MB_LR_LIN_FAST, gamma=p12.MB_GAMMA_LIN_FAST, lam=p12.NEWTON_LAM_LIN, c_ucb=0.8, ph_gated=True,
            )
            for t, (x, y) in enumerate(sb):
                self.assertEqual(m_off.act_and_observe_bandit(x, y), m_ref.act_and_observe_bandit(x, y), f"{spec.name} t={t}")
            self.assertEqual(m_off.W_lf, m_ref.W)
            self.assertEqual(m_off.H_lf, m_ref.H)
            self.assertEqual(m_off.ph_cusum, m_ref.ph_cusum)

        # Separate select_action + observe_feedback == fused act_and_observe_bandit bit-for-bit
        sb_ins = get_e012_split(load_e012_dataset("insects"), "insects", "sandbox")[:60]
        m_sep, m_fus = GatedModRepBanditPH(6, 33, c_ucb=0.8), GatedModRepBanditPH(6, 33, c_ucb=0.8)
        for t, (x, y) in enumerate(sb_ins):
            a_s, q_s = m_sep.select_action(x)
            r_s = 1 if a_s == y else 0
            m_sep.observe_feedback(x, a_s, r_s)
            a_f, r_f, q_f = m_fus.act_and_observe_bandit(x, y)
            self.assertEqual((a_s, r_s, q_s), (a_f, r_f, q_f), f"step {t}")
            self.assertEqual(m_sep.dump_state(), m_fus.dump_state())
            self.assertEqual(m_fus.state_size_bytes(), len(m_fus.dump_state()))


class TestE012BinaryCodec8KB(unittest.TestCase):
    def test_exact_8KB_cap_and_idempotent_roundtrip_all_3_domains(self) -> None:
        # Worst case: rialto (C=10, d=27, Quad+RFF12 + PosOnly M=64 + PH) -> exact 7,578 B <= 8,192 B!
        m = GatedModRepBanditPH(10, 27)
        for t in range(40):
            x = tuple(float((t + j * 3) % 7) for j in range(27))
            m.act_and_observe_bandit(x, t % 10)
        blob = m.dump_state()
        self.assertEqual(len(blob), 7578)
        self.assertLessEqual(len(blob), p12.STATE_CAP_BYTES)
        m2 = GatedModRepBanditPH(10, 27)
        m2.restore_state(blob)
        self.assertEqual(blob, m2.dump_state())

        # Roundtrip ALL model types & variants across ALL 3 shapes: (7,12), (10,27), (6,33)
        for c, d in ((7, 12), (10, 27), (6, 33)):
            variants = [
                (NonContextualBanditUCB12(c, d), NonContextualBanditUCB12(c, d)),
                (SingleBanditSoftmaxPH(c, d, use_nl=False, c_ucb=0.0, eps=0.05), SingleBanditSoftmaxPH(c, d, use_nl=False, c_ucb=0.0, eps=0.05)),
                (SingleBanditSoftmaxPH(c, d, use_nl=False, c_ucb=0.5, ph_gated=True), SingleBanditSoftmaxPH(c, d, use_nl=False, c_ucb=0.5, ph_gated=True)),
                (SingleBanditSoftmaxPH(c, d, use_nl=True, lam=4.0, c_ucb=0.5), SingleBanditSoftmaxPH(c, d, use_nl=True, lam=4.0, c_ucb=0.5)),
                (GatedModRepBanditPH(c, d, gate_enabled=False), GatedModRepBanditPH(c, d, gate_enabled=False)),
                (GatedModRepBanditPH(c, d, use_cont=False, use_ent=True), GatedModRepBanditPH(c, d, use_cont=False, use_ent=True)),
                (GatedModRepBanditPH(c, d, use_cont=True, use_ent=False), GatedModRepBanditPH(c, d, use_cont=True, use_ent=False)),
                (GatedModRepBanditPH(c, d, ph_gated=False), GatedModRepBanditPH(c, d, ph_gated=False)),
                (GatedModRepBanditPH(c, d, ph_gated=True), GatedModRepBanditPH(c, d, ph_gated=True)),
            ]
            for a, b in variants:
                for t in range(30):
                    x = tuple(float((t + j * 2) % 6) for j in range(d))
                    a.act_and_observe_bandit(x, (t + d) % c)
                b1 = a.dump_state()
                self.assertLessEqual(len(b1), p12.STATE_CAP_BYTES)
                self.assertEqual(a.state_size_bytes(), len(b1))
                b.restore_state(b1)
                self.assertEqual(b1, b.dump_state())

    def test_restore_state_negative_validation_and_runner_csv(self) -> None:
        m = GatedModRepBanditPH(6, 33)
        for t in range(20):
            m.act_and_observe_bandit(tuple(float((t + j) % 5) for j in range(33)), t % 6)
        valid = bytearray(m.dump_state())
        for mut in (
            b"XX" + valid[2:],
            valid[:2] + bytes([99]) + valid[3:],
            valid[:3] + bytes([99]) + valid[4:],
            valid[:12],
            bytes(valid) + b"\x00" * 9000,
        ):
            with self.assertRaises(ValueError):
                m.restore_state(bytes(mut))

        # Negative ph_cusum in header rejected (bytes 24..28)
        bp = bytearray(valid)
        struct.pack_into("<f", bp, 24, -1.0)
        with self.assertRaises(ValueError):
            m.restore_state(bytes(bp))

        # NaN ell_bar in header rejected (bytes 20..24)
        bn = bytearray(valid)
        struct.pack_into("<f", bn, 20, float("nan"))
        with self.assertRaises(ValueError):
            m.restore_state(bytes(bn))

        # Runner & CSV roundtrip on insects sandbox
        sb = get_e012_split(load_e012_dataset("insects"), "insects", "sandbox")[:800]
        rows = run_e012_blocks(GatedModRepBanditPH(6, 33), "gated_modrep_ph", "insects", sb, 0, 400, check_state_every_step=True)
        self.assertEqual(len(rows), 2)
        for r in rows:
            self.assertLessEqual(int(r["peak_B"]), p12.STATE_CAP_BYTES)
            self.assertAlmostEqual(float(r["w_lin"]) + float(r["w_cont"]) + float(r["w_ent"]), 1.0, places=5)
        parsed = e012.parse_runs_csv(e012.format_runs_csv(rows))
        self.assertEqual(len(parsed), 2)
        self.assertAlmostEqual(float(parsed[0]["reward"]), float(rows[0]["reward"]), places=7)

    def test_parallel_workers_bit_exact_on_sandbox(self) -> None:
        sb_mini = {
            name: get_e012_split(load_e012_dataset(name), name, "sandbox")[:120]
            for name in p12.DATASET_NAMES
        }
        e012._FORK_DEV_SPLITS = sb_mini
        tasks = [
            ("gated_modrep", 0, name, (1.4, 3.0, 0.8))
            for name in p12.DATASET_NAMES
        ] + [
            ("nl_ucb", 0, name, (1.0, 3.0, 0.3))
            for name in p12.DATASET_NAMES
        ]
        seq = [e012._eval_dev_task(t) for t in tasks]
        if e012._can_fork(2):
            import multiprocessing
            from concurrent.futures import ProcessPoolExecutor

            ctx = multiprocessing.get_context("fork")
            with ProcessPoolExecutor(max_workers=2, mp_context=ctx) as ex:
                par = list(ex.map(e012._eval_dev_task, tasks))
            self.assertEqual(seq, par)


if __name__ == "__main__":
    unittest.main()
