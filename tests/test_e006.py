"""Unit tests for E006 real-world streaming protocol, models, 512B binary codec, and causality.

Strictly NEVER inspects or tunes on E006 DEV or TEST data; all real-stream checks
use ONLY the isolated SANDBOX prefix or synthetic micro-streams.
"""

from __future__ import annotations

import gzip
import math
import struct
import tempfile
import unittest
from pathlib import Path

from genesis import e006
from genesis import protocol6 as p6
from genesis.realstream import (
    TYPE_DIAG_NEWTON,
    TYPE_GATED_STREAM,
    TYPE_MAJORITY,
    TYPE_NOCONTEXT,
    TYPE_PERSISTENCE,
    CausalNormalizer,
    DiagNewtonOnline,
    GatedStream,
    MajorityModel,
    NoContextDiscountModel,
    PersistenceMarkov1Model,
    binary_entropy_and_var,
    clip_prob,
    estimate_step_ops,
    fit_batch_logistic,
    get_split,
    load_dataset,
    logloss,
    sigmoid,
)


def _make_synthetic_stream(n: int = 300, d: int = 6) -> list[tuple[tuple[float, ...], int]]:
    rows: list[tuple[tuple[float, ...], int]] = []
    for t in range(n):
        xs = tuple(math.sin(0.13 * t + 0.7 * j) * (1.0 + 0.3 * j) for j in range(d))
        # Regime flip halfway through
        sgn = 1.0 if t < n // 2 else -1.0
        score = sgn * (1.5 * xs[0] - 0.9 * xs[1] + 0.5 * xs[2])
        y = 1 if score >= 0.0 else 0
        rows.append((xs, y))
    return rows


class TestProtocolAndDataIntegrity(unittest.TestCase):
    def test_protocol_invariants_and_symmetric_grids(self) -> None:
        p6.validate_protocol()
        self.assertEqual(len(p6.DATASETS), 2)
        self.assertEqual(
            len(p6.ONLINE_LINEAR_LR_GRID) * len(p6.ONLINE_LINEAR_GAMMA_GRID),
            24,
        )
        self.assertEqual(
            len(p6.GATED_LR_FAST_GRID)
            * len(p6.GATED_GAMMA_FAST_GRID)
            * len(p6.GATED_GAMMA_SLOW_GRID)
            * len(p6.GATED_ALPHA_SHARE_GRID),
            24,
        )
        for spec in p6.DATASETS:
            sb = set(range(spec.sandbox_start, spec.sandbox_end))
            dv = set(range(spec.dev_start, spec.dev_end))
            ts = set(range(spec.test_start, spec.test_end))
            self.assertTrue(sb.isdisjoint(dv))
            self.assertTrue(sb.isdisjoint(ts))
            self.assertTrue(dv.isdisjoint(ts))
            self.assertEqual(len(sb) + len(dv) + len(ts), spec.total_rows)

    def test_load_dataset_sha256_and_split_counts(self) -> None:
        for spec in p6.DATASETS:
            rows = load_dataset(spec.name)
            self.assertEqual(len(rows), spec.total_rows)
            sb = get_split(rows, spec.name, "sandbox")
            dv = get_split(rows, spec.name, "dev")
            ts = get_split(rows, spec.name, "test")
            self.assertEqual(len(sb), spec.sandbox_end - spec.sandbox_start)
            self.assertEqual(len(dv), spec.dev_end - spec.dev_start)
            self.assertEqual(len(ts), spec.test_end - spec.test_start)
            # Only inspect schema of sandbox prefix
            for xs, y in sb[:20]:
                self.assertEqual(len(xs), spec.d_raw)
                self.assertIn(y, (0, 1))
                self.assertTrue(all(math.isfinite(v) for v in xs))
            with self.assertRaises(ValueError):
                get_split(rows, spec.name, "invalid_split")
        with self.assertRaises(ValueError):
            load_dataset("unknown_dataset")

    def test_tampered_dataset_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dst = root / "data" / "e006"
            dst.mkdir(parents=True)
            (dst / "weather.csv.gz").write_bytes(gzip.compress(b"a,b\n1,0\n"))
            with self.assertRaises(ValueError):
                load_dataset("weather", root=root)


class TestCausalityAndIsolation(unittest.TestCase):
    def test_normalizer_read_only_and_constant_feature_safe(self) -> None:
        norm = CausalNormalizer(d_raw=4)
        self.assertEqual(norm.features((10.0, -5.0, 0.0, 99.0)), [1.0, 0.0, 0.0, 0.0, 0.0])
        self.assertEqual(norm.n_seen, 0)
        # Feed constant feature in coord 2 for 50 steps -> z must stay 0.0 (no div-by-zero)
        for t in range(50):
            x = (float(t), -float(t), 0.422915, 100.0 + (t % 3))
            phi1 = norm.features(x)
            phi2 = norm.features(x)
            self.assertEqual(phi1, phi2)
            self.assertEqual(phi1[3], 0.0)
            self.assertTrue(all(-p6.CLIP_Z <= v <= p6.CLIP_Z for v in phi1[1:]))
            norm.update(x)
        # Sudden activation of constant feature -> cleanly clipped to [-4, +4]
        phi_jump = norm.features((50.0, -50.0, 10.0, 100.0))
        self.assertEqual(phi_jump[3], p6.CLIP_Z)
        with self.assertRaises(ValueError):
            norm.features((1.0, 2.0))

    def test_predict_is_read_only_and_future_invariant_all_online_models(self) -> None:
        stream_a = _make_synthetic_stream(120, d=6)
        # Identical prefix [0:80), completely different future [80:120)
        stream_b = stream_a[:80] + [((9.0, -9.0, 5.0, 0.0, 1.0, -1.0), 1 - y) for _, y in stream_a[80:]]

        factories = [
            lambda: MajorityModel(6),
            lambda: PersistenceMarkov1Model(6),
            lambda: NoContextDiscountModel(6),
            lambda: DiagNewtonOnline(6, lr=1.0, gamma=0.90),
            lambda: GatedStream(6, lr_fast=1.5, gamma_fast=0.80, gate_enabled=False),
            lambda: GatedStream(6, lr_fast=1.5, gamma_fast=0.80, max_skills=0),
            lambda: GatedStream(6, lr_fast=1.5, gamma_fast=0.80, max_skills=4),
        ]
        for factory in factories:
            ma = factory()
            mb = factory()
            for t in range(80):
                xa, ya = stream_a[t]
                xb, yb = stream_b[t]
                # Repeated predict_proba/predict with unrelated probe must not mutate state
                p1 = ma.predict_proba(xa)
                _ = ma.predict_proba((100.0, -100.0, 50.0, 0.0, 0.0, 0.0))
                p2 = ma.predict_proba(xa)
                self.assertEqual(p1, p2)
                self.assertEqual(ma.predict(xa), 1 if p1 >= 0.5 else 0)
                self.assertEqual(p1, mb.predict_proba(xb))
                ma.observe(xa, ya)
                mb.observe(xb, yb)

    def test_reset_and_instance_isolation(self) -> None:
        stream = _make_synthetic_stream(100, d=6)
        m1 = GatedStream(6)
        m2 = GatedStream(6)
        preds_first = []
        for x, y in stream:
            preds_first.append(m1.predict_proba(x))
            m1.observe(x, y)
        # m2 must still be completely untouched
        self.assertEqual(m2.step_count, 0)
        self.assertEqual(m2.predict_proba(stream[0][0]), 0.5)
        m1.reset()
        preds_second = []
        for x, y in stream:
            preds_second.append(m1.predict_proba(x))
            m1.observe(x, y)
        self.assertEqual(preds_first, preds_second)

    def test_invalid_label_rejected(self) -> None:
        for m in (
            MajorityModel(4),
            PersistenceMarkov1Model(4),
            NoContextDiscountModel(4),
            DiagNewtonOnline(4),
            GatedStream(4),
        ):
            with self.assertRaises(ValueError):
                m.observe((0.0, 0.0, 0.0, 0.0), 2)


class TestAblationEquivalence(unittest.TestCase):
    def test_gated_off_bit_exact_with_diag_newton_on_sandbox(self) -> None:
        """Verify gated_off == DiagNewtonOnline bit-for-bit on SANDBOX prefixes of both datasets."""
        for spec in p6.DATASETS:
            rows = get_split(load_dataset(spec.name), spec.name, "sandbox")[:600]
            dn = DiagNewtonOnline(spec.d_raw, lr=1.5, gamma=0.78)
            go = GatedStream(spec.d_raw, lr_fast=1.5, gamma_fast=0.78, gate_enabled=False)
            for idx, (x, y) in enumerate(rows):
                p_dn = dn.predict_proba(x)
                p_go = go.predict_proba(x)
                self.assertEqual(
                    p_dn,
                    p_go,
                    f"bit mismatch on {spec.name} step {idx}: {p_dn} != {p_go}",
                )
                dn.observe(x, y)
                go.observe(x, y)
            self.assertEqual(dn.w, go.w_fast)
            self.assertEqual(dn.h, go.h_fast)
            self.assertEqual(dn.norm.mu, go.norm.mu)
            self.assertEqual(dn.norm.var, go.norm.var)


class TestBinaryStateBudgetAndCodec(unittest.TestCase):
    def test_512B_hard_cap_and_roundtrip_all_models_on_sandbox(self) -> None:
        for spec in p6.DATASETS:
            sb = get_split(load_dataset(spec.name), spec.name, "sandbox")[:900]
            d = spec.d_raw
            models = [
                MajorityModel(d),
                PersistenceMarkov1Model(d),
                NoContextDiscountModel(d),
                DiagNewtonOnline(d, lr=1.0, gamma=0.90),
                GatedStream(d, lr_fast=1.5, gamma_fast=0.78, gate_enabled=False),
                GatedStream(d, lr_fast=1.5, gamma_fast=0.78, max_skills=0),
                GatedStream(d, lr_fast=1.5, gamma_fast=0.78, max_skills=4, archive_period=100),
            ]
            for m in models:
                peak = 0
                for t, (x, y) in enumerate(sb):
                    m.observe(x, y)
                    blob = m.dump_state()
                    self.assertLessEqual(len(blob), p6.STATE_CAP_BYTES)
                    if len(blob) > peak:
                        peak = len(blob)
                    # Spot-check lossless idempotent roundtrip mid-stream & at end
                    if t in (0, 250, 899):
                        clone = type(m)(d) if not isinstance(m, GatedStream) else GatedStream(
                            d,
                            lr_fast=m.lr_fast,
                            gamma_fast=m.gamma_fast,
                            gate_enabled=m.gate_enabled,
                            max_skills=m.max_skills,
                            archive_period=m.archive_period,
                        )
                        clone.restore_state(blob)
                        # Byte-for-byte idempotence of dump(restore(blob)) == blob
                        self.assertEqual(clone.dump_state(), blob)
                        # Predictions match closely (float64 -> float32 precision)
                        probe_x = sb[min(t + 1, len(sb) - 1)][0]
                        self.assertAlmostEqual(
                            m.predict_proba(probe_x),
                            clone.predict_proba(probe_x),
                            places=5,
                        )
                self.assertGreater(peak, 0)

    def test_weather_full_k4_skills_peak_size_exact_491B(self) -> None:
        m = GatedStream(8, max_skills=4, archive_period=20, skill_sep=0.0)
        # Force 4 distinct skills + active shadow
        for t in range(120):
            x = tuple(math.sin(0.2 * t + j) for j in range(8))
            m.observe(x, t % 2)
        m.shadow_active = True
        self.assertEqual(len(m.skills), 4)
        blob = m.dump_state()
        self.assertEqual(len(blob), 491)
        self.assertLessEqual(len(blob), p6.STATE_CAP_BYTES)
        m2 = GatedStream(8, max_skills=4, archive_period=20, skill_sep=0.0)
        m2.restore_state(blob)
        self.assertEqual(m2.dump_state(), blob)

    def test_restore_state_negative_validation(self) -> None:
        # 1. Generic header/size errors
        maj = MajorityModel(6)
        for bad in (
            b"",
            b"X6\x01\x01" + b"\x00" * 8,
            b"G6\x09\x01" + b"\x00" * 8,
            b"G6\x01\x02" + b"\x00" * 8,
            b"G6\x01\x01" + b"\x00" * 600,
        ):
            with self.assertRaises(ValueError):
                maj.restore_state(bad)
        with self.assertRaises(ValueError):
            maj.restore_state("not_bytes")  # type: ignore[arg-type]

        # 2. Majority ones > n
        bad_maj = struct.pack("<2sBBII", b"G6", 1, TYPE_MAJORITY, 5, 6)
        with self.assertRaises(ValueError):
            maj.restore_state(bad_maj)

        # 3. Persistence invalid last_y & inconsistent counts
        per = PersistenceMarkov1Model(6)
        with self.assertRaises(ValueError):
            per.restore_state(struct.pack("<2sBBbIIII", b"G6", 1, TYPE_PERSISTENCE, 2, 0, 0, 0, 0))
        with self.assertRaises(ValueError):
            per.restore_state(struct.pack("<2sBBbIIII", b"G6", 1, TYPE_PERSISTENCE, -1, 1, 0, 0, 0))
        with self.assertRaises(ValueError):
            per.restore_state(struct.pack("<2sBBbIIII", b"G6", 1, TYPE_PERSISTENCE, 1, 2, 3, 0, 0))

        # 4. NoContext NaN / negative / eff_ones > eff_n
        nc = NoContextDiscountModel(6)
        for eff_n, eff_ones in (
            (float("nan"), 0.0),
            (float("inf"), 0.0),
            (-1.0, 0.0),
            (2.0, 2.5),
        ):
            with self.assertRaises(ValueError):
                nc.restore_state(struct.pack("<2sBBff", b"G6", 1, TYPE_NOCONTEXT, eff_n, eff_ones))

        # 5. DiagNewtonOnline: wrong d_raw, negative var, negative h, NaN, out-of-bounds w
        dn = DiagNewtonOnline(4)
        valid_dn = dn.dump_state()
        # Wrong d_raw
        bad_d = bytearray(valid_dn)
        bad_d[3] = 5
        with self.assertRaises(ValueError):
            dn.restore_state(bytes(bad_d))
        # Negative var
        dn_bad = DiagNewtonOnline(4)
        dn_bad.norm.var[0] = -0.1
        with self.assertRaises(ValueError):
            dn.restore_state(dn_bad.dump_state())
        # Negative h
        dn_bad = DiagNewtonOnline(4)
        dn_bad.h[0] = -1.0
        with self.assertRaises(ValueError):
            dn.restore_state(dn_bad.dump_state())
        # NaN w
        dn_bad = DiagNewtonOnline(4)
        dn_bad.w[0] = float("nan")
        with self.assertRaises(ValueError):
            dn.restore_state(dn_bad.dump_state())
        # Out-of-bounds w
        dn_bad = DiagNewtonOnline(4)
        dn_bad.w[0] = 25.0
        with self.assertRaises(ValueError):
            dn.restore_state(dn_bad.dump_state())

        # 6. GatedStream: gate_enabled mismatch, non-simplex weights, negative cusum, bad recency, n_skills > max
        gs = GatedStream(4, max_skills=2)
        gs.observe((0.1, 0.2, 0.3, 0.4), 1)
        gs_off = GatedStream(4, gate_enabled=False)
        with self.assertRaises(ValueError):
            gs_off.restore_state(gs.dump_state())
        with self.assertRaises(ValueError):
            gs.restore_state(gs_off.dump_state())

        # Non-simplex weights
        gs_bad = GatedStream(4, max_skills=2)
        gs_bad.weights = [0.8, 0.8]
        with self.assertRaises(ValueError):
            gs.restore_state(gs_bad.dump_state())
        gs_bad.weights = [-0.2, 1.2]
        with self.assertRaises(ValueError):
            gs.restore_state(gs_bad.dump_state())

        # Negative CUSUM
        gs_bad = GatedStream(4, max_skills=2)
        gs_bad.cusum = -0.5
        with self.assertRaises(ValueError):
            gs.restore_state(gs_bad.dump_state())

        # Skill recency > step_count
        gs_bad = GatedStream(4, max_skills=2)
        gs_bad.skills = [[0.0] * 5]
        gs_bad.skill_recency = [999]
        gs_bad.weights = [0.4, 0.4, 0.2]
        gs_bad.step_count = 10
        with self.assertRaises(ValueError):
            gs.restore_state(gs_bad.dump_state())

        # n_skills exceeding target model max_skills
        gs_k3 = GatedStream(4, max_skills=3)
        gs_k3.skills = [[0.0] * 5, [0.1] * 5, [0.2] * 5]
        gs_k3.skill_recency = [0, 0, 0]
        gs_k3.weights = [0.2, 0.2, 0.2, 0.2, 0.2]
        with self.assertRaises(ValueError):
            gs.restore_state(gs_k3.dump_state())


class TestMechanismAndSummaryHelpers(unittest.TestCase):
    def test_shadow_promotion_and_lru_active_skill_protection(self) -> None:
        # Phase 1: learn rule A -> archive skills; Phase 2: abrupt inversion -> shadow activates & promotes
        m = GatedStream(4, lr_fast=1.5, gamma_fast=0.80, max_skills=2, archive_period=50, skill_sep=0.2)
        for t in range(160):
            x = (1.0 if (t % 2 == 0) else -1.0, 0.5, -0.5, 0.0)
            y = 1 if x[0] > 0 else 0
            m.observe(x, y)
        self.assertGreaterEqual(len(m.skills), 1)
        # Abrupt inversion: flip labels to trigger ensemble surprise CUSUM & shadow promotion
        for t in range(160, 260):
            x = (1.0 if (t % 2 == 0) else -1.0, 0.5, -0.5, 0.0)
            y = 0 if x[0] > 0 else 1
            m.observe(x, y)
        self.assertGreaterEqual(m.n_shadow_promos, 1)
        self.assertLessEqual(len(m.skills), 2)

    def test_binary_entropy_and_batch_logistic(self) -> None:
        h, v = binary_entropy_and_var(0.5)
        self.assertAlmostEqual(h, math.log(2.0), places=7)
        self.assertAlmostEqual(v, 0.0, places=7)
        h2, v2 = binary_entropy_and_var(0.2)
        self.assertGreater(h2, 0.0)
        self.assertGreater(v2, 0.0)

        # Linearly separable batch fit achieves 100% accuracy
        phis = [[1.0, -2.0], [1.0, -1.0], [1.0, 1.0], [1.0, 2.0]] * 10
        ys = [0, 0, 1, 1] * 10
        w = fit_batch_logistic(phis, ys, l2=0.5)
        for phi, y in zip(phis[:4], ys[:4]):
            p = clip_prob(sigmoid(sum(a * b for a, b in zip(w, phi))))
            self.assertEqual(1 if p >= 0.5 else 0, y)

    def test_paired_block_stats_and_csv_roundtrip(self) -> None:
        mu, se, lo, hi, w, t, l = e006.paired_block_stats(
            [0.10, 0.20, 0.30, 0.40],
            [0.15, 0.20, 0.35, 0.50],
            lower_is_better=True,
        )
        self.assertAlmostEqual(mu, -0.05, places=7)
        self.assertEqual((w, t, l), (3, 1, 0))
        self.assertLess(lo, mu)
        self.assertGreater(hi, mu)

        sample_rows = [
            {
                "dataset": "elec",
                "block_id": 0,
                "start_row": 11520,
                "end_row": 11904,
                "model": "gated_stream",
                "acc": 0.91234567,
                "logloss": 0.16543211,
                "brier": 0.05123456,
                "peak_B": 394,
                "shadow_promos": 1,
                "archives": 2,
                "w_fast": 0.65,
                "w_slow": 0.05,
                "w_skills": 0.30,
                "ops_total": 123456,
            }
        ]
        csv_text = e006.format_runs_csv(sample_rows)
        parsed = e006.parse_runs_csv(csv_text)
        self.assertEqual(len(parsed), 1)
        self.assertAlmostEqual(float(parsed[0]["logloss"]), 0.16543211, places=8)
        self.assertEqual(int(parsed[0]["peak_B"]), 394)
        self.assertGreater(estimate_step_ops("gated_stream", 8, 4, True), estimate_step_ops("online_linear_shared", 8))


if __name__ == "__main__":
    unittest.main()
