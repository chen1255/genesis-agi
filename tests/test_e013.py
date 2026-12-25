"""Unit tests for E013 (8 KB 4-Domain Dimension-Aware Multi-Class Contextual Bandit & UniversalPosOnlySketch)."""

from __future__ import annotations

import copy
import multiprocessing
import random
import shutil
import tempfile
import unittest
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from genesis import e013, protocol13 as p13
from genesis.multiclass_bandit_dim import (
    GatedModRepBanditDim,
    NonContextualBanditUCB13,
    SingleBanditSoftmaxDim,
    UniversalPosOnlySketch,
    _ph_drift_eps,
    get_e013_split,
    load_e013_dataset,
    run_e013_blocks,
)


class TestE013DataProtocolAndMechanisms(unittest.TestCase):
    def test_protocol_and_all_4_datasets_dual_sha256(self) -> None:
        p13.validate_protocol()
        for spec in p13.DATASETS:
            rows = load_e013_dataset(spec.name)
            self.assertEqual(len(rows), spec.total_rows)
            self.assertEqual(len(rows[0][0]), spec.d_raw)
            sb = get_e013_split(rows, spec.name, "sandbox")
            dv = get_e013_split(rows, spec.name, "dev")
            ts = get_e013_split(rows, spec.name, "test")
            self.assertEqual(len(sb) + len(dv) + len(ts), spec.total_rows)
            self.assertEqual(len(ts), spec.test_blocks * spec.block_size)

    def test_tampered_gasdrift_dataset_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            dst = root / p13.GASDRIFT_SPEC.rel_path
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(Path(p13.GASDRIFT_SPEC.rel_path), dst)
            raw = bytearray(dst.read_bytes())
            raw[-1] ^= 0xFF
            dst.write_bytes(bytes(raw))
            with self.assertRaises(ValueError):
                load_e013_dataset("gasdrift", root=root)

    def test_zero_label_leakage_and_universal_sketch_modes(self) -> None:
        # 1. Strict 1-bit partial feedback invariance when reward == 0 across all bandit classes
        rng = random.Random(1313)
        x = tuple(rng.gauss(0.0, 1.0) for _ in range(10))
        factories = (
            lambda: NonContextualBanditUCB13(6, 10),
            lambda: SingleBanditSoftmaxDim(6, 10, use_nl=False, lr=1.0, gamma=0.99, c_ucb=0.5),
            lambda: SingleBanditSoftmaxDim(6, 10, use_nl=True, lr=1.0, gamma=0.994, lam0=1.5, dim_scaled=True, c_ucb=0.5),
            lambda: GatedModRepBanditDim(6, 10, lr_nl=1.0, lam0_nl=1.5, c_ucb=1.2, eps_drift=0.03),
        )
        for make_m in factories:
            m1 = make_m()
            m2 = make_m()
            arm, _ = m1.select_action(x)
            y_a = (arm + 1) % 6
            y_b = (arm + 3) % 6
            out1 = m1.act_and_observe_bandit(x, y_a)
            out2 = m2.act_and_observe_bandit(x, y_b)
            self.assertEqual(out1[1], 0)
            self.assertEqual(out1, out2)
            self.assertEqual(m1.dump_state(), m2.dump_state())

        # 2. UniversalPosOnlySketch: integer keys on discrete input, z-bin keys on continuous input, zero write on r=0
        sk_univ = UniversalPosOnlySketch(6, 8, use_zbin_fallback=True)
        sk_int = UniversalPosOnlySketch(6, 8, use_zbin_fallback=False)
        x_int = (1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0)
        x_cont = (1.2345, -0.7891, 2.3456, -1.4567, 0.5678, -2.6789, 3.1415, -0.2718)
        z_cont = [0.5, -0.5, 1.2, -1.0, 0.2, -1.8, 2.1, -0.1]
        _, k_int_u = sk_univ.class_scores_and_keys_z(x_int, z_cont)
        _, k_int_i = sk_int.class_scores_and_keys_z(x_int, z_cont)
        self.assertEqual(k_int_u, k_int_i)
        self.assertGreater(len(k_int_u), 0)

        _, k_cont_u = sk_univ.class_scores_and_keys_z(x_cont, z_cont)
        _, k_cont_i = sk_int.class_scores_and_keys_z(x_cont, z_cont)
        self.assertEqual(len(k_cont_u), 8)
        self.assertEqual(len(k_cont_i), 0)

        sk_univ.update_bandit(k_cont_u, arm=2, reward=0)
        self.assertEqual(sk_univ.base_n, 0.0)
        self.assertEqual(sum(sk_univ.bn), 0.0)
        sk_univ.update_bandit(k_cont_u, arm=2, reward=1)
        self.assertEqual(sk_univ.base_n, 1.0)
        self.assertEqual(sk_univ.base[2], 1.0)

    def test_ph_drift_eps_calm_vs_spike_and_dim_scaling(self) -> None:
        self.assertEqual(_ph_drift_eps(0.03, 0.0), 0.0)
        self.assertEqual(_ph_drift_eps(0.03, p13.PH_TAU_ON), 0.0)
        self.assertGreater(_ph_drift_eps(0.03, p13.PH_TAU_ON + 1.0), 0.0)
        self.assertAlmostEqual(_ph_drift_eps(0.03, p13.PH_TAU_FULL + 1.0), 0.03, places=12)

        # Verify Fast uses sqrt(D/16) and Slow uses linear (D/16)
        m_low = GatedModRepBanditDim(7, 12, lam0_nl=2.0)
        m_hi = GatedModRepBanditDim(6, 33, lam0_nl=2.0)
        self.assertGreater(m_hi.lam_ls / m_low.lam_ls, m_hi.lam_lf / m_low.lam_lf)
        self.assertGreater(m_hi.lam_cs / m_low.lam_cs, m_hi.lam_cf / m_low.lam_cf)

    def test_gated_off_bit_exact_and_fused_equivalence_all_4_sandboxes(self) -> None:
        for spec in p13.DATASETS:
            sb = get_e013_split(load_e013_dataset(spec.name), spec.name, "sandbox")[:200]
            m_off = GatedModRepBanditDim(spec.n_classes, spec.d_raw, gate_enabled=False, c_ucb=1.2, eps_drift=0.03)
            m_ref = SingleBanditSoftmaxDim(
                spec.n_classes, spec.d_raw, use_nl=False,
                lr=p13.MB_LR_LIN_FAST, gamma=p13.MB_GAMMA_LIN_FAST,
                lam0=p13.MB_LAM0_LIN_FAST, dim_scaled=True,
                c_ucb=1.2, eps_drift=0.03, eps_seed=p13.MODREP_EPS_SEED,
            )
            m_sep = GatedModRepBanditDim(spec.n_classes, spec.d_raw, c_ucb=1.2, eps_drift=0.03)
            m_fus = GatedModRepBanditDim(spec.n_classes, spec.d_raw, c_ucb=1.2, eps_drift=0.03)
            for x, y in sb:
                self.assertEqual(m_off.act_and_observe_bandit(x, y), m_ref.act_and_observe_bandit(x, y))
                self.assertEqual(m_off.last_eps_eff, m_ref.last_eps_eff)
                a, q = m_sep.select_action(x)
                r = 1 if a == y else 0
                m_sep.observe_feedback(x, a, r)
                self.assertEqual((a, r, q), m_fus.act_and_observe_bandit(x, y))


class TestE013BinaryCodec8KBAndParallel(unittest.TestCase):
    def test_exact_8KB_cap_and_idempotent_roundtrip_all_4_domains(self) -> None:
        rng = random.Random(13013)
        for spec in p13.DATASETS:
            c, d = spec.n_classes, spec.d_raw
            xs = [tuple(rng.gauss(0.0, 1.0) for _ in range(d)) for _ in range(15)]
            ys = [rng.randrange(c) for _ in range(15)]
            factories = [
                lambda c=c, d=d: NonContextualBanditUCB13(c, d),
                lambda c=c, d=d: SingleBanditSoftmaxDim(c, d, use_nl=False, eps=0.02),
                lambda c=c, d=d: SingleBanditSoftmaxDim(c, d, use_nl=True, lam0=1.5, dim_scaled=True, c_ucb=0.5),
                lambda c=c, d=d: GatedModRepBanditDim(c, d, gate_enabled=False, c_ucb=1.2, eps_drift=0.03),
                lambda c=c, d=d: GatedModRepBanditDim(c, d, use_cont=False, use_ent=False, c_ucb=1.2, eps_drift=0.03),
                lambda c=c, d=d: GatedModRepBanditDim(c, d, use_cont=False, use_ent=True, c_ucb=1.2, eps_drift=0.03),
                lambda c=c, d=d: GatedModRepBanditDim(c, d, use_cont=True, use_ent=False, c_ucb=1.2, eps_drift=0.03),
                lambda c=c, d=d: GatedModRepBanditDim(c, d, use_cont=True, use_ent=True, univ_sketch=False, c_ucb=1.2, eps_drift=0.03),
                lambda c=c, d=d: GatedModRepBanditDim(c, d, use_cont=True, use_ent=True, univ_sketch=True, c_ucb=1.2, eps_drift=0.03),
            ]
            for make_m in factories:
                m = make_m()
                for x, y in zip(xs, ys):
                    m.act_and_observe_bandit(x, y)
                blob1 = m.dump_state()
                self.assertEqual(len(blob1), m.state_size_bytes())
                self.assertLessEqual(len(blob1), p13.STATE_CAP_BYTES)
                m_clone = make_m()
                m_clone.restore_state(blob1)
                self.assertEqual(m_clone.dump_state(), blob1)

    def test_restore_state_negative_validation_and_csv_roundtrip(self) -> None:
        m = GatedModRepBanditDim(6, 32, c_ucb=1.2, eps_drift=0.03)
        blob = m.dump_state()
        for bad in (
            b"",
            b"GC" + blob[2:],
            blob[:2] + b"\x99" + blob[3:],
            blob[:3] + b"\x77" + blob[4:],
            blob[:-1],
            blob + b"\x00",
            b"\x00" * (p13.STATE_CAP_BYTES + 1),
        ):
            with self.assertRaises(ValueError):
                m.restore_state(bad)

        sb_gas = get_e013_split(load_e013_dataset("gasdrift"), "gasdrift", "sandbox")[:400]
        rows = run_e013_blocks(m, "gated_modrep_dim", "gasdrift", sb_gas, 0, 200, check_state_every_step=True)
        self.assertEqual(len(rows), 2)
        for r in rows:
            self.assertLessEqual(int(r["peak_B"]), p13.STATE_CAP_BYTES)
            self.assertAlmostEqual(float(r["w_lin"]) + float(r["w_cont"]) + float(r["w_ent"]), 1.0, places=5)
        parsed = e013.parse_runs_csv(e013.format_runs_csv(rows))
        self.assertEqual(len(parsed), 2)
        self.assertAlmostEqual(float(parsed[0]["reward"]), float(rows[0]["reward"]), places=7)

    def test_parallel_workers_bit_exact_on_4_sandboxes(self) -> None:
        sb_mini = {
            name: get_e013_split(load_e013_dataset(name), name, "sandbox")[:100]
            for name in p13.DATASET_NAMES
        }
        e013._FORK_DEV_SPLITS = sb_mini
        tasks = [
            ("gated_modrep", 0, name, (1.0, 1.5, 1.2, 0.03))
            for name in p13.DATASET_NAMES
        ] + [
            ("nl_ucb", 0, name, (1.0, 1.5, 0.5))
            for name in p13.DATASET_NAMES
        ]
        seq = [e013._eval_dev_task(t) for t in tasks]
        if e013._can_fork(2):
            ctx = multiprocessing.get_context("fork")
            with ProcessPoolExecutor(max_workers=2, mp_context=ctx) as ex:
                par = list(ex.map(e013._eval_dev_task, tasks))
            self.assertEqual(seq, par)


if __name__ == "__main__":
    unittest.main()
