"""Comprehensive unit tests for E010 8 KB real-world multi-class modular gating & binary codec."""

from __future__ import annotations

import math
import shutil
import struct
import tempfile
import unittest
from pathlib import Path

from genesis import e010
from genesis import protocol10 as p10
from genesis.multiclass_stream import (
    MultiClassGatedModRep,
    MultiClassMajorityModel,
    MultiClassOnlineJointNL,
    MultiClassPersistenceModel,
    SoftmaxDiagNewton,
    _HDR_MC_MODREP,
    _HDR_MC_ONL,
    get_e010_split,
    load_e010_dataset,
    mc_brier,
    mc_entropy_and_var,
    mc_logloss,
    run_e010_blocks,
    softmax_clip,
)


class TestE010DataAndProtocol(unittest.TestCase):
    def test_protocol_and_both_datasets_sha256_integrity(self) -> None:
        p10.validate_protocol()
        self.assertEqual(p10.STATE_CAP_BYTES, 8192)
        for spec in p10.DATASETS:
            rows = load_e010_dataset(spec.name)
            self.assertEqual(len(rows), spec.total_rows)
            self.assertEqual(len(get_e010_split(rows, spec.name, "sandbox")), spec.sandbox_end)
            self.assertEqual(len(get_e010_split(rows, spec.name, "dev")), spec.dev_end - spec.dev_start)
            self.assertEqual(len(get_e010_split(rows, spec.name, "test")), spec.test_blocks * spec.block_size)
            self.assertEqual(len(rows[0][0]), spec.d_raw)

    def test_tampered_dataset_rejected(self) -> None:
        repo = Path(__file__).resolve().parent.parent
        with tempfile.TemporaryDirectory() as td:
            dst = Path(td) / "data" / "e010"
            dst.mkdir(parents=True)
            src = repo / "data" / "e010" / "covtype_36k.csv.gz"
            raw = bytearray(src.read_bytes())
            raw[-5] ^= 0xFF
            (dst / "covtype_36k.csv.gz").write_bytes(bytes(raw))
            with self.assertRaises(ValueError):
                load_e010_dataset("covtype", root=Path(td))

    def test_multiclass_math_invariants(self) -> None:
        p = softmax_clip([0.0, 0.0, 0.0, 0.0])
        self.assertAlmostEqual(sum(p), 1.0, places=6)
        self.assertAlmostEqual(mc_logloss(p, 2), math.log(4.0), places=5)
        ent, var = mc_entropy_and_var(p)
        self.assertAlmostEqual(ent, math.log(4.0), places=5)
        self.assertAlmostEqual(var, 0.0, places=5)
        self.assertAlmostEqual(mc_brier([1.0, 0.0, 0.0], 0), 0.0, places=6)
        self.assertAlmostEqual(mc_brier([0.0, 1.0, 0.0], 0), 2.0, places=6)


class TestE010CausalityMechanismsAndAblation(unittest.TestCase):
    def test_readonly_predict_and_zero_lookahead_all_models(self) -> None:
        factories = [
            lambda: MultiClassMajorityModel(4, 3),
            lambda: MultiClassPersistenceModel(4, 3),
            lambda: SoftmaxDiagNewton(4, 3),
            lambda: MultiClassOnlineJointNL(4, 3),
            lambda: MultiClassGatedModRep(4, 3),
        ]
        for fac in factories:
            m1, m2 = fac(), fac()
            for t in range(30):
                x = (float(t % 5), 0.2 * (t % 7) - 0.6, float((t * 3) % 4))
                y = t % 4
                m1.observe(x, y)
                m2.observe(x, y)
            b_before = m1.dump_state()
            xq = (2.0, 0.3, 1.0)
            p1a = m1.predict_proba(xq)
            p1b = m1.predict_proba(xq)
            self.assertEqual(p1a, p1b)
            self.assertEqual(m1.dump_state(), b_before)
            self.assertEqual(p1a, m2.predict_proba(xq))
            m1.observe(xq, 0)
            m2.observe(xq, 3)
            self.assertNotEqual(m1.predict_proba(xq), m2.predict_proba(xq))

    def test_multiclass_nonlinear_quadrant_and_entity_routing(self) -> None:
        # 4-class radial/XOR nonlinear problem: linear Softmax stuck near uniform, GatedModRep separates!
        lin = SoftmaxDiagNewton(4, 2, lr=1.0, gamma=0.98)
        mod = MultiClassGatedModRep(4, 2, lr_nl=1.0, gamma_cs=0.995, lam_nl=2.0)
        pts = [(-1.3, -1.3, 0), (1.3, 1.3, 0), (-1.3, 1.3, 1), (1.3, -1.3, 1), (0.0, 1.8, 2), (0.0, -1.8, 2), (1.8, 0.0, 3), (-1.8, 0.0, 3)]
        ll_l = ll_m = 0.0
        for t in range(600):
            x0, x1, y = pts[t % 8]
            x = (x0 + 0.05 * ((t % 3) - 1), x1 + 0.05 * (((t // 3) % 3) - 1))
            pl = lin.predict_proba(x)
            pm = mod.predict_proba(x)
            if t >= 200:
                ll_l += mc_logloss(pl, y)
                ll_m += mc_logloss(pm, y)
            lin.observe(x, y)
            mod.observe(x, y)
        self.assertLess(ll_m / 400.0, 0.95)
        self.assertGreater(ll_l / 400.0, 1.25)
        self.assertGreater((ll_l - ll_m) / 400.0, 0.35)
        self.assertGreater(mod.last_w_cont, 0.65)

        # 5-class arbitrary integer entity mapping: EntitySketch separates causally!
        lin2 = SoftmaxDiagNewton(5, 2, lr=1.0, gamma=0.99)
        mod2 = MultiClassGatedModRep(5, 2, lr_nl=1.0, gamma_cs=0.996, lam_nl=2.0)
        ll_l2 = ll_m2 = 0.0
        for t in range(600):
            eid = float((t * 7) % 25)
            y = int(eid) % 5
            x = (eid, 0.3 * (((t // 5) % 5) - 2))
            pl = lin2.predict_proba(x)
            pm = mod2.predict_proba(x)
            if t >= 150:
                ll_l2 += mc_logloss(pl, y)
                ll_m2 += mc_logloss(pm, y)
            lin2.observe(x, y)
            mod2.observe(x, y)
        self.assertLess(ll_m2 / 450.0, 0.35)
        self.assertGreater(ll_l2 / 450.0, 1.45)
        self.assertGreater(mod2.last_w_ent, 0.55)

    def test_gated_off_bit_exact_with_softmax_diag_newton_both_sandboxes(self) -> None:
        for spec in p10.DATASETS:
            sb = get_e010_split(load_e010_dataset(spec.name), spec.name, "sandbox")[:200]
            m_off = MultiClassGatedModRep(
                spec.n_classes, spec.d_raw, gate_enabled=False, lr_lin=p10.MC_LR_LIN_FAST, gamma_lf=p10.MC_GAMMA_LIN_FAST
            )
            m_ref = SoftmaxDiagNewton(spec.n_classes, spec.d_raw, lr=p10.MC_LR_LIN_FAST, gamma=p10.MC_GAMMA_LIN_FAST)
            for t, (x, y) in enumerate(sb):
                self.assertEqual(m_off.predict_proba(x), m_ref.predict_proba(x), f"{spec.name} step {t}")
                m_off.observe(x, y)
                m_ref.observe(x, y)
            self.assertEqual(m_off.W_lf, m_ref.W)
            self.assertEqual(m_off.H_lf, m_ref.H)


class TestE010BinaryCodec8KB(unittest.TestCase):
    def test_worst_case_8KB_cap_and_idempotent_roundtrip_all_models(self) -> None:
        # Worst case: rialto (C=10, d=27, K=2 full skills, shadow_active=True) <= 8,192 B!
        m = MultiClassGatedModRep(10, 27, archive_period=30, max_skills=2)
        for reg in range(3):
            for t in range(45):
                vals = [((t * (j + 2) + reg * 7) % 9 - 4) * 0.5 for j in range(27)]
                y = (reg * 3 + (1 if vals[reg] >= 0 else 0)) % 10
                m.observe(tuple(vals), y)
        m.shadow_active = True
        self.assertEqual(len(m.skills), 2)
        blob = m.dump_state()
        self.assertLessEqual(len(blob), p10.STATE_CAP_BYTES)
        self.assertEqual(len(blob), 7938)

        m2 = MultiClassGatedModRep(10, 27, archive_period=30, max_skills=2)
        m2.restore_state(blob)
        self.assertEqual(blob, m2.dump_state())
        xq = tuple(0.2 * ((j % 5) - 2) for j in range(27))
        for p1, p2 in zip(m.predict_proba(xq), m2.predict_proba(xq)):
            self.assertAlmostEqual(p1, p2, places=2)

        # Roundtrip ALL model types & variants on both (C=7,d=12) and (C=10,d=27)
        for c, d in ((7, 12), (10, 27)):
            variants = [
                (MultiClassMajorityModel(c, d), MultiClassMajorityModel(c, d)),
                (MultiClassPersistenceModel(c, d), MultiClassPersistenceModel(c, d)),
                (SoftmaxDiagNewton(c, d), SoftmaxDiagNewton(c, d)),
                (MultiClassOnlineJointNL(c, d), MultiClassOnlineJointNL(c, d)),
                (MultiClassGatedModRep(c, d, gate_enabled=False), MultiClassGatedModRep(c, d, gate_enabled=False)),
                (MultiClassGatedModRep(c, d, use_cont=False, use_ent=True), MultiClassGatedModRep(c, d, use_cont=False, use_ent=True)),
                (MultiClassGatedModRep(c, d, use_cont=True, use_ent=False), MultiClassGatedModRep(c, d, use_cont=True, use_ent=False)),
                (MultiClassGatedModRep(c, d, max_skills=0), MultiClassGatedModRep(c, d, max_skills=0)),
                (MultiClassGatedModRep(c, d, archive_period=15), MultiClassGatedModRep(c, d, archive_period=15)),
            ]
            for a, b in variants:
                for t in range(35):
                    x = tuple(float((t + j * 3) % 7) for j in range(d))
                    a.observe(x, (t + d) % c)
                b1 = a.dump_state()
                self.assertLessEqual(len(b1), p10.STATE_CAP_BYTES)
                b.restore_state(b1)
                self.assertEqual(b1, b.dump_state())

    def test_restore_state_negative_validation(self) -> None:
        m = MultiClassGatedModRep(7, 12, archive_period=10)
        for t in range(25):
            m.observe(tuple(float((t + j) % 6) for j in range(12)), t % 7)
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

        # Unknown flag bit
        bf = bytearray(valid)
        bf[4] |= 0x80
        with self.assertRaises(ValueError):
            m.restore_state(bytes(bf))

        # Negative cusum
        hv = list(_HDR_MC_MODREP.unpack_from(valid, 0))
        hv[11] = -0.5
        bc = bytearray(valid)
        _HDR_MC_MODREP.pack_into(bc, 0, *hv)
        with self.assertRaises(ValueError):
            m.restore_state(bytes(bc))

        # NaN in header
        hv = list(_HDR_MC_MODREP.unpack_from(valid, 0))
        hv[12] = float("nan")
        bn = bytearray(valid)
        _HDR_MC_MODREP.pack_into(bn, 0, *hv)
        with self.assertRaises(ValueError):
            m.restore_state(bytes(bn))

        # Corrupt entity sketch bucket: class count qk > bucket total qn (in MultiClassOnlineJointNL)
        onl = MultiClassOnlineJointNL(7, 12)
        for t in range(20):
            onl.observe(tuple(float(t % 5) for _ in range(12)), t % 7)
        ob = bytearray(onl.dump_state())
        # Last 8 bytes are bucket 63: [qn, qk0..qk6]; set qn=5, qk0=20 -> invalid!
        ob[-8] = 5
        ob[-7] = 20
        with self.assertRaises(ValueError):
            onl.restore_state(bytes(ob))

        # Invalid class label rejected
        with self.assertRaises(ValueError):
            m.observe((0.0,) * 12, 7)
        with self.assertRaises(ValueError):
            onl.observe((0.0,) * 12, -1)

    def test_runner_csv_roundtrip_and_oracle_helper(self) -> None:
        sb = get_e010_split(load_e010_dataset("covtype"), "covtype", "sandbox")[:800]
        m = MultiClassGatedModRep(7, 12)
        rows = run_e010_blocks(m, "gated_modrep", "covtype", sb, 0, 400, check_state_every_step=True)
        self.assertEqual(len(rows), 2)
        for r in rows:
            self.assertLessEqual(int(r["peak_B"]), p10.STATE_CAP_BYTES)
            w_sum = float(r["w_lin"]) + float(r["w_skills"]) + float(r["w_cont"]) + float(r["w_ent"])
            self.assertAlmostEqual(w_sum, 1.0, places=5)
        text = e010.format_runs_csv(rows)
        parsed = e010.parse_runs_csv(text)
        self.assertEqual(len(parsed), 2)
        self.assertAlmostEqual(float(parsed[0]["logloss"]), float(rows[0]["logloss"]), places=7)
        or_rows = e010._eval_oracle_linear_block("covtype", sb, 0, 400)
        self.assertEqual(len(or_rows), 2)
        for r in or_rows:
            self.assertGreater(float(r["acc"]), 0.70)
            self.assertLess(float(r["logloss"]), 0.85)
        sb_r = get_e010_split(load_e010_dataset("rialto"), "rialto", "sandbox")[:800]
        or_r = e010._eval_oracle_linear_block("rialto", sb_r, 0, 400)
        self.assertEqual(len(or_r), 2)
        for r in or_r:
            self.assertGreater(float(r["acc"]), 0.55)
            self.assertLess(float(r["logloss"]), 1.65)

    def test_predict_and_observe_bit_exact_and_state_size_bytes(self) -> None:
        sb = get_e010_split(load_e010_dataset("covtype"), "covtype", "sandbox")[:80]
        pairs = [
            (MultiClassMajorityModel(7, 12), MultiClassMajorityModel(7, 12)),
            (MultiClassPersistenceModel(7, 12), MultiClassPersistenceModel(7, 12)),
            (SoftmaxDiagNewton(7, 12), SoftmaxDiagNewton(7, 12)),
            (MultiClassOnlineJointNL(7, 12), MultiClassOnlineJointNL(7, 12)),
            (MultiClassGatedModRep(7, 12, gate_enabled=False), MultiClassGatedModRep(7, 12, gate_enabled=False)),
            (MultiClassGatedModRep(7, 12, archive_period=20), MultiClassGatedModRep(7, 12, archive_period=20)),
        ]
        for m_sep, m_fused in pairs:
            for t, (x, y) in enumerate(sb):
                p_sep = m_sep.predict_proba(x)
                m_sep.observe(x, y)
                p_fused = m_fused.predict_and_observe(x, y)
                self.assertEqual(p_sep, p_fused, f"step {t} {type(m_sep).__name__}")
                b_sep = m_sep.dump_state()
                b_fused = m_fused.dump_state()
                self.assertEqual(b_sep, b_fused, f"state step {t} {type(m_sep).__name__}")
                self.assertEqual(m_fused.state_size_bytes(), len(b_fused))


if __name__ == "__main__":
    unittest.main()
