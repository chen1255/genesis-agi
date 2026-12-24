"""Unit tests for E008 3-stream decoupled unbiased-probe routing, Platt calibration, and 512B int16-skill codec.

Strictly NEVER inspects or tunes on E008 DEV or TEST splits; real-stream tests use SANDBOX only.
"""

from __future__ import annotations

import gzip
import math
import struct
import tempfile
import unittest
from pathlib import Path

from genesis import e008
from genesis import protocol8 as p8
from genesis.decoupled_stream import (
    TYPE_CAL_NEWTON,
    TYPE_DECOUPLED_GATED,
    TYPE_MAJ,
    TYPE_PER,
    CalibratedActiveDiagNewton,
    DecoupledCalibratedGated,
    E008MajorityModel,
    E008PersistenceModel,
    get_e008_split,
    load_e008_dataset,
    run_e008_blocks,
)


class TestE008DataAndProtocol(unittest.TestCase):
    def test_protocol_and_all_3_datasets_sha256(self) -> None:
        p8.validate_protocol()
        self.assertEqual(p8.DATASET_NAMES, ("elec", "weather", "airlines"))
        for spec in p8.DATASETS:
            rows = load_e008_dataset(spec.name)
            self.assertEqual(len(rows), spec.total_rows)
            sb = get_e008_split(rows, spec.name, "sandbox")
            dv = get_e008_split(rows, spec.name, "dev")
            ts = get_e008_split(rows, spec.name, "test")
            self.assertEqual(len(sb) + len(dv) + len(ts), spec.total_rows)
            for xs, y in sb[:15]:
                self.assertEqual(len(xs), spec.d_raw)
                self.assertIn(y, (0, 1))
                self.assertTrue(all(math.isfinite(v) for v in xs))

    def test_tampered_airlines_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dst = Path(tmp) / "data" / "e008"
            dst.mkdir(parents=True)
            (dst / "airlines_48k.csv.gz").write_bytes(gzip.compress(b"a,b\n1,0\n"))
            with self.assertRaises(ValueError):
                load_e008_dataset("airlines", root=Path(tmp))


class TestE008DecouplingAndCalibration(unittest.TestCase):
    def test_channel_decoupling_active_samples_never_mutate_gate_or_calibrator(self) -> None:
        m = DecoupledCalibratedGated(6, use_cal=True, policy="decoupled")
        x = (0.5, -0.5, 1.0, -1.0, 0.2, -0.2)
        m.observe_unlabeled(x)
        # First feed one probe so weights/calibrator are active
        m.observe_labeled(x, 1, is_probe=True)
        w_snap = m.weights[:]
        cal_snap = (m.a_cal, m.b_cal, m.ha_cal, m.hb_cal)
        cusum_snap = m.cusum
        # Now feed 20 active (non-probe) samples -> gate, Platt calibrator, and CUSUM MUST NOT change!
        for k in range(20):
            xk = (float(k % 3) - 1.0, 0.3, -0.7, 0.1, 0.4, -0.2)
            m.observe_unlabeled(xk)
            m.observe_labeled(xk, k % 2, is_probe=False)
        self.assertEqual(m.weights, w_snap)
        self.assertEqual((m.a_cal, m.b_cal, m.ha_cal, m.hb_cal), cal_snap)
        self.assertEqual(m.cusum, cusum_snap)
        # Feeding an unbiased probe DOES update Platt calibrator
        m.observe_labeled(x, 0, is_probe=True)
        self.assertNotEqual((m.a_cal, m.b_cal), cal_snap[:2])

    def test_platt_calibrator_corrects_imbalanced_prior_shift(self) -> None:
        # Synthetic stream: base rate is 20% positive, raw model thinks 50% -> unbiased probes must pull b_cal < 0
        m = DecoupledCalibratedGated(4, use_cal=True, policy="decoupled")
        for t in range(100):
            x = (0.0, 0.0, 0.0, 0.0)
            m.observe_unlabeled(x)
            y = 1 if (t % 5 == 0) else 0
            m.observe_labeled(x, y, is_probe=True)
        self.assertLess(m.b_cal, -0.1)

    def test_gated_off_bit_exact_across_all_3_sandbox_streams(self) -> None:
        for spec in p8.DATASETS:
            sb = get_e008_split(load_e008_dataset(spec.name), spec.name, "sandbox")[:400]
            dn = CalibratedActiveDiagNewton(spec.d_raw, lr=1.2, gamma=0.94, policy="uncert", use_cal=False)
            go = DecoupledCalibratedGated(
                spec.d_raw, lr_fast=1.2, gamma_fast=0.94, policy="decoupled", use_cal=False, gate_enabled=False
            )
            b1 = run_e008_blocks(dn, "online_uncert_shared", spec.name, sb, 0, 200, p8.DELAYS[spec.name])
            b2 = run_e008_blocks(go, "gated_off", spec.name, sb, 0, 200, p8.DELAYS[spec.name])
            for r1, r2 in zip(b1, b2):
                self.assertEqual(r1["acc"], r2["acc"])
                self.assertEqual(r1["logloss"], r2["logloss"])
                self.assertEqual(r1["queries"], r2["queries"])
            self.assertEqual(dn.w, go.w_fast)
            self.assertEqual(dn.h, go.h_fast)
            self.assertEqual(dn.ctrl.tau, go.ctrl.tau)


class TestE008BinaryCodec512B(unittest.TestCase):
    def test_exact_443B_peak_with_int16_skills_and_idempotent_roundtrip(self) -> None:
        m = DecoupledCalibratedGated(8, lr_fast=1.2, gamma_fast=0.88, max_skills=4, archive_period=20)
        for reg in range(4):
            for k in range(25):
                t = reg * 25 + k
                x = tuple((2.0 if (k % 2 == 0) else -2.0) if j == reg else (0.1 * math.sin(t + j)) for j in range(8))
                y = 1 if (k % 2 == 0) else 0
                m.observe_unlabeled(x)
                m.observe_labeled(x, y, is_probe=(k % 5 == 0))
                m.after_query(k % 5 == 0, (t % 3) == 0)
        m.shadow_active = True
        self.assertEqual(len(m.skills), 4)
        blob = m.dump_state()
        self.assertEqual(len(blob), 443)
        self.assertLessEqual(len(blob), p8.STATE_CAP_BYTES)
        m2 = DecoupledCalibratedGated(8, lr_fast=1.2, gamma_fast=0.88, max_skills=4, archive_period=20)
        m2.restore_state(blob)
        # Exact byte-for-byte idempotence (2048 is exact power of 2!)
        self.assertEqual(m2.dump_state(), blob)
        probe_x = tuple(0.2 * j for j in range(8))
        self.assertAlmostEqual(m.predict_proba(probe_x), m2.predict_proba(probe_x), places=3)
        self.assertAlmostEqual(m.a_cal, m2.a_cal, places=5)
        self.assertAlmostEqual(m.b_cal, m2.b_cal, places=5)

        # All other E008 model codecs roundtrip cleanly <= 512B
        for inst in (
            E008MajorityModel(7),
            E008PersistenceModel(7),
            CalibratedActiveDiagNewton(7, use_cal=False),
            CalibratedActiveDiagNewton(7, use_cal=True),
            DecoupledCalibratedGated(7, gate_enabled=False, use_cal=False),
        ):
            x = tuple(0.1 * j for j in range(7))
            inst.observe_unlabeled(x)
            inst.observe_labeled(x, 1, is_probe=True)
            b = inst.dump_state()
            self.assertLessEqual(len(b), p8.STATE_CAP_BYTES)
            clone = type(inst)(7, use_cal=inst.use_cal) if isinstance(inst, CalibratedActiveDiagNewton) else (
                DecoupledCalibratedGated(7, gate_enabled=False, use_cal=False)
                if isinstance(inst, DecoupledCalibratedGated)
                else type(inst)(7)
            )
            clone.restore_state(b)
            self.assertEqual(clone.dump_state(), b)

    def test_restore_state_negative_validation(self) -> None:
        maj = E008MajorityModel(6)
        for bad in (
            b"",
            b"G7\x01\x01" + b"\x00" * 8,
            b"G8\x02\x01" + b"\x00" * 8,
            b"G8\x01\x02" + b"\x00" * 8,
            b"G8\x01\x01" + b"\x00" * 600,
            struct.pack("<2sBBII", b"G8", 1, TYPE_MAJ, 2, 3),
        ):
            with self.assertRaises(ValueError):
                maj.restore_state(bad)

        cn = CalibratedActiveDiagNewton(4, use_cal=True)
        cn_bad = CalibratedActiveDiagNewton(4, use_cal=True)
        cn_bad.a_cal = 5.0
        with self.assertRaises(ValueError):
            cn.restore_state(cn_bad.dump_state())
        cn_bad = CalibratedActiveDiagNewton(4, use_cal=True)
        cn_bad.b_cal = -5.0
        with self.assertRaises(ValueError):
            cn.restore_state(cn_bad.dump_state())
        cn_nocal = CalibratedActiveDiagNewton(4, use_cal=False)
        with self.assertRaises(ValueError):
            cn.restore_state(cn_nocal.dump_state())

        gd = DecoupledCalibratedGated(4, max_skills=2, use_cal=True)
        gd_bad = DecoupledCalibratedGated(4, max_skills=2, use_cal=True)
        gd_bad.ha_cal = -1.0
        with self.assertRaises(ValueError):
            gd.restore_state(gd_bad.dump_state())
        gd_bad = DecoupledCalibratedGated(4, max_skills=2, use_cal=True)
        gd_bad.weights = [0.7, 0.7]
        with self.assertRaises(ValueError):
            gd.restore_state(gd_bad.dump_state())
        gd_nocal = DecoupledCalibratedGated(4, max_skills=2, use_cal=False)
        with self.assertRaises(ValueError):
            gd.restore_state(gd_nocal.dump_state())


if __name__ == "__main__":
    unittest.main()
