"""Comprehensive unit tests for E009 modular multi-representation Fixed-Share gating & 2 KB codec."""

from __future__ import annotations

import math
import struct
import unittest

from genesis import e009
from genesis import protocol9 as p9
from genesis.decoupled_stream import get_e008_split, load_e008_dataset
from genesis.modrep_stream import (
    CausalEntityHashSketch,
    GatedModRep,
    OnlineJointNL,
    _HDR_MODREP,
    _HDR_ONLINE_NL,
    _dequantize_log2_u16,
    _quantize_log2_u16,
    make_rff_matrix,
    quad_rff_features,
    run_e009_blocks,
)
from genesis.realstream import DiagNewtonOnline, logloss


class TestE009ProtocolAndFeatures(unittest.TestCase):
    def test_protocol_and_symmetric_24_grids(self) -> None:
        p9.validate_protocol()
        self.assertEqual(p9.STATE_CAP_BYTES, 2048)
        self.assertEqual(len(p9.MODEL_NAMES), 12)
        self.assertEqual(len(p9.ONLINE_MODELS), 11)
        self.assertEqual(len(p9.LINEAR_LR_GRID) * len(p9.LINEAR_GAMMA_GRID), 24)
        self.assertEqual(
            len(p9.GATED_LIN_LR_FAST_GRID)
            * len(p9.GATED_LIN_GAMMA_FAST_GRID)
            * len(p9.GATED_LIN_GAMMA_SLOW_GRID)
            * len(p9.GATED_LIN_ALPHA_GRID),
            24,
        )
        self.assertEqual(
            len(p9.ONLINE_NL_LR_GRID) * len(p9.ONLINE_NL_GAMMA_GRID) * len(p9.ONLINE_NL_LAM_GRID),
            24,
        )
        self.assertEqual(
            len(p9.MODREP_LR_NL_GRID)
            * len(p9.MODREP_GAMMA_CF_GRID)
            * len(p9.MODREP_GAMMA_CS_GRID)
            * len(p9.MODREP_LAM_NL_GRID),
            24,
        )

    def test_rff_determinism_and_xor_nonlinear_separability(self) -> None:
        m1 = make_rff_matrix(2, 8, 0.65)
        m2 = make_rff_matrix(2, 8, 0.65)
        self.assertEqual(m1, m2)
        self.assertEqual(len(quad_rff_features([0.5, -0.5], m1)), 2 + 16)

        # Synthetic 2D XOR stream: linear model stuck at ~50%, GatedModRep separates cleanly
        lin = DiagNewtonOnline(2, lr=1.0, gamma=0.98)
        mod = GatedModRep(2, lr_nl=1.0, gamma_cf=0.88, gamma_cs=0.992, lam_nl=3.0)
        pts = [(-1.2, -1.2, 0), (1.2, 1.2, 0), (-1.2, 1.2, 1), (1.2, -1.2, 1)]
        ll_lin = ll_mod = 0.0
        for step in range(400):
            x0, x1, y = pts[step % 4]
            x = (x0 + 0.05 * ((step % 5) - 2), x1 + 0.05 * (((step // 4) % 5) - 2))
            p_l = lin.predict_proba(x)
            p_m = mod.predict_proba(x)
            if step >= 160:
                ll_lin += logloss(p_l, y)
                ll_mod += logloss(p_m, y)
            lin.observe(x, y)
            mod.observe(x, y)
        self.assertLess(ll_mod / 240.0, 0.25)
        self.assertGreater(ll_lin / 240.0, 0.65)
        self.assertGreater(mod.last_w_cont, 0.70)

    def test_entity_sketch_learns_arbitrary_integer_id_mapping_causally(self) -> None:
        # High-cardinality non-monotonic integer IDs: even IDs -> 1, odd IDs -> 0
        # Linear feature cannot separate; EntitySketch separates cleanly and strictly causally!
        lin = DiagNewtonOnline(2, lr=1.0, gamma=0.99)
        mod = GatedModRep(2, lr_nl=1.0, gamma_cf=0.88, gamma_cs=0.996, lam_nl=4.0)
        ll_lin = ll_mod = 0.0
        for step in range(500):
            ent_id = float((step * 7) % 24)
            y = 1 if (int(ent_id) % 2 == 0) else 0
            x = (ent_id, float((step % 7) - 3) * 0.25)
            pl = lin.predict_proba(x)
            pm = mod.predict_proba(x)
            if step >= 150:
                ll_lin += logloss(pl, y)
                ll_mod += logloss(pm, y)
            lin.observe(x, y)
            mod.observe(x, y)
        self.assertLess(ll_mod / 350.0, 0.25)
        self.assertGreater(ll_lin / 350.0, 0.65)
        self.assertGreater(mod.last_w_ent, 0.55)


class TestE009CausalityAndBitExactAblation(unittest.TestCase):
    def test_readonly_predict_and_strict_zero_lookahead(self) -> None:
        for cls in (OnlineJointNL, GatedModRep):
            m1 = cls(4)
            m2 = cls(4)
            prefix = [((float(i % 5), 0.1 * i, -0.3 * (i % 3), float(i % 7)), i % 2) for i in range(40)]
            for x, y in prefix:
                m1.observe(x, y)
                m2.observe(x, y)
            blob_before = m1.dump_state()
            xq = (2.0, 0.7, -0.4, 5.0)
            p1a = m1.predict_proba(xq)
            p1b = m1.predict_proba(xq)
            self.assertEqual(p1a, p1b)
            self.assertEqual(m1.dump_state(), blob_before)
            # Divergent future labels on m1 vs m2 cannot retroactively alter prediction at xq
            self.assertEqual(p1a, m2.predict_proba(xq))
            m1.observe(xq, 1)
            m2.observe(xq, 0)
            self.assertNotEqual(m1.predict_proba(xq), m2.predict_proba(xq))

    def test_gated_off_bit_exact_with_diag_newton_across_all_3_sandboxes(self) -> None:
        for spec in p9.DATASETS:
            sb = get_e008_split(load_e008_dataset(spec.name), spec.name, "sandbox")[:300]
            m_off = GatedModRep(spec.d_raw, gate_enabled=False, lr_lin=1.0, gamma_lf=0.78)
            m_ref = DiagNewtonOnline(spec.d_raw, lr=1.0, gamma=0.78)
            for t, (x, y) in enumerate(sb):
                p1 = m_off.predict_proba(x)
                p2 = m_ref.predict_proba(x)
                self.assertEqual(p1, p2, f"{spec.name} step {t} mismatch")
                m_off.observe(x, y)
                m_ref.observe(x, y)
            self.assertEqual(m_off.w_lf, m_ref.w)
            self.assertEqual(m_off.h_lf, m_ref.h)


class TestE009BinaryCodec2KB(unittest.TestCase):
    def test_exact_peak_sizes_and_idempotent_roundtrip_all_variants(self) -> None:
        # Verify exact worst-case size on weather (d=8, K=4 skills) == 1,995 B <= 2,048 B
        m = GatedModRep(8, archive_period=40)
        # Force 4 distinct skills across 4 orthogonal linear regimes
        for reg in range(4):
            for t in range(60):
                vals = [((t * (j + 3) + reg * 5) % 7 - 3) * 0.6 for j in range(8)]
                y = 1 if vals[reg] >= 0.0 else 0
                m.observe(tuple(vals), y)
        self.assertEqual(len(m.skills), 4)
        blob = m.dump_state()
        self.assertEqual(len(blob), 1995)
        self.assertLessEqual(len(blob), p9.STATE_CAP_BYTES)

        # Idempotent roundtrip: restore -> dump -> exact same bytes & predictions
        m2 = GatedModRep(8, archive_period=40)
        m2.restore_state(blob)
        blob2 = m2.dump_state()
        self.assertEqual(blob, blob2)
        for j in range(5):
            xq = (0.5, -0.3, 1.1, -0.8, 3.0, 4.0, 5.0, 6.0)
            self.assertAlmostEqual(m.predict_proba(xq), m2.predict_proba(xq), places=3)
            m.observe(xq, j % 2)
            m2.observe(xq, j % 2)
            self.assertLessEqual(len(m2.dump_state()), p9.STATE_CAP_BYTES)

        # Verify all other variants & OnlineJointNL across d=6,7,8
        expected_full = {6: 1835, 7: 1915, 8: 1995}
        for d_raw, exp_b in expected_full.items():
            for kw in (
                dict(use_cont=True, use_ent=True, max_skills=4),
                dict(use_cont=False, use_ent=True, max_skills=4),
                dict(use_cont=True, use_ent=False, max_skills=4),
                dict(use_cont=True, use_ent=True, max_skills=0),
                dict(gate_enabled=False),
            ):
                inst = GatedModRep(d_raw, archive_period=20, **kw)
                for t in range(95):
                    x = tuple(float((t + j * 3) % 9) for j in range(d_raw))
                    inst.observe(x, (t + d_raw) % 2)
                b1 = inst.dump_state()
                self.assertLessEqual(len(b1), p9.STATE_CAP_BYTES)
                if kw.get("use_cont") and kw.get("use_ent") and kw.get("max_skills") == 4 and len(inst.skills) == 4:
                    self.assertEqual(len(b1), exp_b)
                clone = GatedModRep(d_raw, archive_period=20, **kw)
                clone.restore_state(b1)
                self.assertEqual(b1, clone.dump_state())

            # OnlineJointNL exact peak <= 1,356 B <= 2,048 B
            onl = OnlineJointNL(d_raw)
            for t in range(50):
                x = tuple(float((t + j) % 7) for j in range(d_raw))
                onl.observe(x, t % 2)
            ob1 = onl.dump_state()
            self.assertLessEqual(len(ob1), p9.STATE_CAP_BYTES)
            if d_raw == 8:
                self.assertEqual(len(ob1), 1356)
            onl2 = OnlineJointNL(d_raw)
            onl2.restore_state(ob1)
            self.assertEqual(ob1, onl2.dump_state())

    def test_log2_u16_curvature_roundtrip_accuracy(self) -> None:
        for h in (0.0, 0.001, 0.1, 1.5, 25.0, 1000.0, 50000.0):
            q = _quantize_log2_u16(h)
            h_rec = _dequantize_log2_u16(q)
            self.assertLessEqual(abs(h_rec - h), max(1e-3, 5e-4 * (1.0 + h)))

    def test_restore_state_negative_validation(self) -> None:
        m = GatedModRep(6, archive_period=10)
        for t in range(25):
            m.observe(tuple(float((t + j) % 5) for j in range(6)), t % 2)
        valid = bytearray(m.dump_state())

        # Wrong magic / version / type / oversized / truncated
        for mut in (
            b"XX" + valid[2:],
            valid[:2] + bytes([99]) + valid[3:],
            valid[:3] + bytes([99]) + valid[4:],
            valid[:10],
            bytes(valid) + b"\x00" * 500,
        ):
            with self.assertRaises(ValueError):
                m.restore_state(bytes(mut))

        # Unknown flags bit
        bad_flags = bytearray(valid)
        bad_flags[4] |= 0x40
        with self.assertRaises(ValueError):
            m.restore_state(bytes(bad_flags))

        # Negative cusum in header
        vals = list(_HDR_MODREP.unpack_from(valid, 0))
        vals[10] = -1.0
        bad_cusum = bytearray(valid)
        _HDR_MODREP.pack_into(bad_cusum, 0, *vals)
        with self.assertRaises(ValueError):
            m.restore_state(bytes(bad_cusum))

        # NaN in header
        vals = list(_HDR_MODREP.unpack_from(valid, 0))
        vals[11] = float("nan")
        bad_nan = bytearray(valid)
        _HDR_MODREP.pack_into(bad_nan, 0, *vals)
        with self.assertRaises(ValueError):
            m.restore_state(bytes(bad_nan))

        # Corrupt sketch bucket: bs > bn (in OnlineJointNL)
        onl = OnlineJointNL(6)
        for t in range(15):
            onl.observe(tuple(float(t % 4) for _ in range(6)), t % 2)
        ob = bytearray(onl.dump_state())
        # Last 2 uint16s are (bn[255], bs[255]); set bn=10, bs=20 -> invalid!
        struct.pack_into("<HH", ob, len(ob) - 4, 10, 20)
        with self.assertRaises(ValueError):
            onl.restore_state(bytes(ob))

        # Corrupt OnlineJointNL base counts s_base > n_base
        ov = list(_HDR_ONLINE_NL.unpack_from(onl.dump_state(), 0))
        ov[7], ov[8] = 5.0, 9.0
        bad_ob = bytearray(onl.dump_state())
        _HDR_ONLINE_NL.pack_into(bad_ob, 0, *ov)
        with self.assertRaises(ValueError):
            onl.restore_state(bytes(bad_ob))

        # Invalid label rejected
        with self.assertRaises(ValueError):
            m.observe((0.0,) * 6, 2)
        with self.assertRaises(ValueError):
            onl.observe((0.0,) * 6, -1)

    def test_csv_roundtrip_and_runner_helper(self) -> None:
        sb = get_e008_split(load_e008_dataset("elec"), "elec", "sandbox")[:768]
        m = GatedModRep(6)
        rows = run_e009_blocks(m, "gated_modrep", "elec", sb, 0, 384, check_state_every_step=True)
        self.assertEqual(len(rows), 2)
        for r in rows:
            self.assertLessEqual(int(r["peak_B"]), p9.STATE_CAP_BYTES)
            w_sum = float(r["w_lin"]) + float(r["w_skills"]) + float(r["w_cont"]) + float(r["w_ent"])
            self.assertAlmostEqual(w_sum, 1.0, places=5)
        text = e009.format_runs_csv(rows)
        parsed = e009.parse_runs_csv(text)
        self.assertEqual(len(parsed), 2)
        self.assertAlmostEqual(float(parsed[0]["logloss"]), float(rows[0]["logloss"]), places=7)
        or_rows = e009._eval_oracle_linear_block("elec", sb, 0, 384)
        self.assertEqual(len(or_rows), 2)
        self.assertGreater(float(or_rows[0]["acc"]), 0.5)


if __name__ == "__main__":
    unittest.main()
