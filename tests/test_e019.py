"""Unit tests for E019 8 KB 4-Domain 3-Tier Heterogeneous Human Team L2D & BMA Discovery."""

from __future__ import annotations

import math
import random
import struct
import unittest

from genesis import protocol19 as p19
from genesis.e019 import (
    build_e019_model,
    build_summary,
    format_runs_csv,
    parse_runs_csv,
)
from genesis.multiclass_bandit_dim import get_e013_split, load_e013_dataset
from genesis.tier3_l2d import (
    DUAL_MODE_PERIODIC_RR,
    MON_MODE_FLAT,
    MON_MODE_HIER_BMA,
    MON_MODE_NAIVE,
    MON_MODE_SCALAR,
    MON_MODE_STATIC,
    GatedTier3L2D,
    SingleTier3L2D,
    Tier3HierarchicalBMAMonitor,
    run_e019_blocks,
    run_e019_stream_cost,
)


def _dummy_selection() -> dict:
    return {
        "protocol": "E019",
        "lin_tier3_l2d_pi": {"lr": 1.0, "gamma": 0.99, "eta_i": 0.014, "dev_macro4_cost": 0.4},
        "gated_lin_tier3_l2d": {"lr_lin": 1.0, "gamma_lf": 0.95, "eta_i": 0.014, "dev_macro4_cost": 0.39},
        "nl_tier3_l2d_shared": {"lr": 1.0, "lam0": 2.0, "eta_i": 0.014, "dev_macro4_cost": 0.38},
        "nl_tier3_l2d_per_stream": {
            spec.name: {"lr": 1.0, "lam0": 2.0, "eta_i": 0.014, "dev_cost": 0.38}
            for spec in p19.DATASETS
        },
        "gated_tier3_l2d_pi": {"lr_nl": 1.0, "lam0_nl": 2.0, "eta_i": 0.014, "dev_macro4_cost": 0.36},
    }


def _synth_stream(n: int, c: int, d: int, seed: int = 19, discrete_frac: float = 0.0) -> tuple[tuple[tuple[float, ...], int], ...]:
    rng = random.Random(seed)
    rows = []
    for t in range(n):
        y = t % c
        x = []
        for j in range(d):
            if discrete_frac > 0.0 and j < int(d * discrete_frac):
                x.append(float((y + j) % 3))
            else:
                x.append(rng.gauss(0.8 if (j % c) == y else -0.2, 0.7))
        rows.append((tuple(x), y))
    return tuple(rows)


class TestE019(unittest.TestCase):
    def test_protocol_invariants_and_channel(self) -> None:
        self.assertEqual(p19.M_HUMANS, 3)
        self.assertEqual(p19.COST_REVIEW_BY_HUMAN, (0.15, 0.15, 0.55))
        self.assertEqual(p19.BUDGET_PER_HUMAN, (0.10, 0.10, 0.05))
        self.assertAlmostEqual(sum(p19.BUDGET_PER_HUMAN), 0.25, places=12)
        self.assertEqual(len(p19.MODEL_NAMES), 20)
        self.assertEqual(len(set(p19.MODEL_NAMES)), 20)
        self.assertEqual(p19.STATE_MAGIC, b"GJ")
        self.assertEqual(p19.STATE_CAP_BYTES, 8192)

        # Symmetric 12-config grids across all 4 tuned families
        self.assertEqual(len(p19.LIN_LR_GRID) * len(p19.LIN_GAMMA_GRID) * len(p19.LIN_ETA_GRID), 12)
        self.assertEqual(len(p19.GATED_LIN_LR_GRID) * len(p19.GATED_LIN_GAMMA_FAST_GRID) * len(p19.GATED_LIN_ETA_GRID), 12)
        self.assertEqual(len(p19.NL_LR_GRID) * len(p19.NL_LAM0_GRID) * len(p19.NL_ETA_GRID), 12)
        self.assertEqual(len(p19.MODREP_LR_NL_GRID) * len(p19.MODREP_LAM0_NL_GRID) * len(p19.MODREP_ETA_GRID), 12)

        # Verify role swap at SHIFT_PERIOD=1600 and universal Chief H2 = 0.02
        e0_a, e1_a, e2_a = p19.true_tier3_eta_matrix(0, 6)
        e0_b, e1_b, e2_b = p19.true_tier3_eta_matrix(p19.SHIFT_PERIOD, 6)
        self.assertEqual(e0_a, (0.02, 0.50, 0.02, 0.50, 0.02, 0.50))
        self.assertEqual(e1_a, (0.50, 0.02, 0.50, 0.02, 0.50, 0.02))
        self.assertEqual(e2_a, (0.02,) * 6)
        self.assertEqual(e0_b, e1_a)
        self.assertEqual(e1_b, e0_a)
        self.assertEqual(e2_b, e2_a)

        # Deterministic noisy label channel & empirical error rates
        errs = [0, 0, 0]
        n_tr = 3000
        for t in range(n_tr):
            for m in range(3):
                yt, he = p19.sample_tier3_label("covtype", "sandbox", t % 1500, m, 0, 7)
                yt2, he2 = p19.sample_tier3_label("covtype", "sandbox", t % 1500, m, 0, 7)
                self.assertEqual((yt, he), (yt2, he2))
                self.assertEqual(he, yt != 0)
                if he:
                    errs[m] += 1
        # Before swap (step < 1500), class 0 is even -> H0 ~2%, H1 ~50%, H2 ~2%
        self.assertLess(errs[0] / n_tr, 0.05)
        self.assertGreater(errs[1] / n_tr, 0.44)
        self.assertLess(errs[2] / n_tr, 0.05)

    def test_state_cap_and_midflight_roundtrip_all_models(self) -> None:
        sel = _dummy_selection()
        max_b = 0
        for spec in p19.DATASETS:
            for m_name in p19.MODEL_NAMES:
                m = build_e019_model(m_name, spec.name, spec.n_classes, spec.d_raw, sel)
                sz = m.state_size_bytes()
                self.assertLessEqual(sz, p19.STATE_CAP_BYTES, f"{m_name}/{spec.name} {sz}B > 8192B")
                max_b = max(max_b, sz)
        self.assertLessEqual(max_b, p19.STATE_CAP_BYTES)

        # Mid-flight roundtrip with active pending_z tickets across all 3 desks on rialto dims (C=10, d=27)
        stream = _synth_stream(120, 10, 27, seed=42, discrete_frac=0.3)
        for cls_name in ("lin_tier3_l2d_pi", "nl_tier3_l2d_shared", "gated_off", "gated_tier3_l2d_pi", "periodic_25_rr"):
            m1 = build_e019_model(cls_name, "rialto", 10, 27, sel)
            m2 = build_e019_model(cls_name, "rialto", 10, 27, sel)
            tokens = list(p19.TOKEN_INIT)
            pend = []
            for t in range(85):
                x, y = stream[t]
                while pend and pend[0][0] <= t:
                    _, xo, yto = pend.pop(0)
                    m1.observe_delayed_human(xo, yto)
                for k in range(3):
                    tokens[k] = min(p19.TOKEN_CAP[k], tokens[k] + p19.BUDGET_PER_HUMAN[k])
                yh = [p19.sample_tier3_label("rialto", "sandbox", t, k, y, 10)[0] for k in range(3)]
                dec, _, _, _, tokens = m1.decide_and_update(x, tokens, y, yh)
                if dec < 0:
                    dm = p19.defer_expert_index(dec)
                    pend.append((t + p19.HUMAN_DELAY, x, yh[dm]))

            blob = m1.serialize_state()
            self.assertEqual(len(blob), m1.state_size_bytes())
            self.assertLessEqual(len(blob), p19.STATE_CAP_BYTES)
            m2.restore_state(blob)
            self.assertEqual(m2.serialize_state(), blob)

            # Continued rollout after restore matches m1 (modulo int16/u8 quant already baked into m2)
            # Re-restore m1 from same blob -> bit-exact trajectories for remaining 35 steps!
            m1.restore_state(blob)
            t1, t2 = list(tokens), list(tokens)
            p1, p2 = list(pend), list(pend)
            for t in range(85, 120):
                x, y = stream[t]
                while p1 and p1[0][0] <= t:
                    _, xo, yto = p1.pop(0)
                    m1.observe_delayed_human(xo, yto)
                while p2 and p2[0][0] <= t:
                    _, xo, yto = p2.pop(0)
                    m2.observe_delayed_human(xo, yto)
                for k in range(3):
                    t1[k] = min(p19.TOKEN_CAP[k], t1[k] + p19.BUDGET_PER_HUMAN[k])
                    t2[k] = min(p19.TOKEN_CAP[k], t2[k] + p19.BUDGET_PER_HUMAN[k])
                yh = [p19.sample_tier3_label("rialto", "sandbox", t, k, y, 10)[0] for k in range(3)]
                d1, a1, pc1, w1, t1 = m1.decide_and_update(x, t1, y, yh)
                d2, a2, pc2, w2, t2 = m2.decide_and_update(x, t2, y, yh)
                self.assertEqual((d1, a1, w1, t1), (d2, a2, w2, t2))
                self.assertEqual(pc1, pc2)
                if d1 < 0:
                    dm = p19.defer_expert_index(d1)
                    p1.append((t + p19.HUMAN_DELAY, x, yh[dm]))
                    p2.append((t + p19.HUMAN_DELAY, x, yh[dm]))

    def test_negative_state_validation(self) -> None:
        m = GatedTier3L2D(6, 12)
        blob = bytearray(m.serialize_state())

        # Truncated
        with self.assertRaises(ValueError):
            m.restore_state(bytes(blob[:-1]))

        # Bad magic
        bad = bytearray(blob)
        bad[0:2] = b"GI"
        with self.assertRaises(ValueError):
            m.restore_state(bytes(bad))

        # Bad version
        bad = bytearray(blob)
        bad[2] = 99
        with self.assertRaises(ValueError):
            m.restore_state(bytes(bad))

        # Bad flags2
        bad = bytearray(blob)
        bad[7] ^= 0x01
        with self.assertRaises(ValueError):
            m.restore_state(bytes(bad))

        # Bad rr_next >= 5
        bad = bytearray(blob)
        bad[10] = 5
        with self.assertRaises(ValueError):
            m.restore_state(bytes(bad))

        # Bad lam_dual (NaN)
        vals_nan = list(m._packer.unpack(bytes(blob)))
        vals_nan[13] = float("nan")
        with self.assertRaises(ValueError):
            m.restore_state(m._packer.pack(*vals_nan))

        # Bad g_gen (> 1.0)
        vals = list(m._packer.unpack(bytes(blob)))
        # Header has 13 fields, lam_dual has 3, monitor has 1 + 2*3*6 + 3*3 = 46; g_gen is last 3 of monitor
        g_idx = 13 + 3 + m.monitor.num_floats() - 1
        vals[g_idx] = 1.5
        with self.assertRaises(ValueError):
            m.restore_state(m._packer.pack(*vals))

        # Bad pending desk_m == 3
        m_lin = SingleTier3L2D(6, 12, use_nl=False)
        b2 = bytearray(m_lin.serialize_state())
        vals2 = list(m_lin._packer.unpack(bytes(b2)))
        vals2[7] = 1  # n_p = 1
        # metas is the last 10 uint8s for SingleTier3L2D(use_nl=False)
        vals2[-10] = (3 << 4) | 1  # desk_m = 3 invalid
        with self.assertRaises(ValueError):
            m_lin.restore_state(m_lin._packer.pack(*vals2))

    def test_gated_off_bit_exact_equivalence(self) -> None:
        stream = _synth_stream(250, 7, 12, seed=77)
        m_off = GatedTier3L2D(7, 12, gate_enabled=False, lr_lin=p19.MB_LR_LIN_FAST, gamma_lf=p19.MB_GAMMA_LIN_FAST, eta_i=0.014)
        m_lin = SingleTier3L2D(7, 12, use_nl=False, lr=p19.MB_LR_LIN_FAST, gamma=p19.MB_GAMMA_LIN_FAST, lam0=p19.MB_LAM0_LIN_FAST, dim_scaled=True, eta_i=0.014)

        t1, t2 = list(p19.TOKEN_INIT), list(p19.TOKEN_INIT)
        p1, p2 = [], []
        for t, (x, y) in enumerate(stream):
            while p1 and p1[0][0] <= t:
                _, xo, yto = p1.pop(0)
                m_off.observe_delayed_human(xo, yto)
            while p2 and p2[0][0] <= t:
                _, xo, yto = p2.pop(0)
                m_lin.observe_delayed_human(xo, yto)
            for k in range(3):
                t1[k] = min(p19.TOKEN_CAP[k], t1[k] + p19.BUDGET_PER_HUMAN[k])
                t2[k] = min(p19.TOKEN_CAP[k], t2[k] + p19.BUDGET_PER_HUMAN[k])
            yh = [p19.sample_tier3_label("covtype", "sandbox", t, k, y, 7)[0] for k in range(3)]
            d1, a1, pc1, w1, t1 = m_off.decide_and_update(x, t1, y, yh)
            d2, a2, pc2, w2, t2 = m_lin.decide_and_update(x, t2, y, yh)
            self.assertEqual(d1, d2)
            self.assertEqual(a1, a2)
            self.assertEqual(w1, w2)
            self.assertEqual(pc1, pc2)
            self.assertEqual(t1, t2)
            if d1 < 0:
                dm = p19.defer_expert_index(d1)
                p1.append((t + p19.HUMAN_DELAY, x, yh[dm]))
                p2.append((t + p19.HUMAN_DELAY, x, yh[dm]))

    def test_zero_ulp_continuous_entity_gating(self) -> None:
        # Pure continuous features -> zero discrete entity keys -> full and noent must be BIT-EXACT!
        stream = _synth_stream(200, 6, 33, seed=101, discrete_frac=0.0)
        m_full = GatedTier3L2D(6, 33, use_cont=True, use_ent=True, lr_nl=1.0, lam0_nl=2.0, eta_i=0.014)
        m_noent = GatedTier3L2D(6, 33, use_cont=True, use_ent=False, lr_nl=1.0, lam0_nl=2.0, eta_i=0.014)
        c_full = run_e019_stream_cost(m_full, stream, "insects", "sandbox", 6)
        c_noent = run_e019_stream_cost(m_noent, stream, "insects", "sandbox", 6)
        self.assertEqual(c_full, c_noent)

    def test_budget_conservation_and_no_chief_and_periodic_rr(self) -> None:
        stream = _synth_stream(400, 6, 12, seed=55)

        # periodic_25_rr hits exact 10% / 10% / 5% split
        m_rr = GatedTier3L2D(6, 12, dual_mode=DUAL_MODE_PERIODIC_RR, risk_aware=False, use_temp=False, eta_i=0.0)
        rows_rr = run_e019_blocks(m_rr, stream, "insects", "sandbox", 6, 400, 0, "periodic_25_rr")
        self.assertAlmostEqual(rows_rr[0]["def_h0_rate"], 0.10, places=6)
        self.assertAlmostEqual(rows_rr[0]["def_h1_rate"], 0.10, places=6)
        self.assertAlmostEqual(rows_rr[0]["def_h2_rate"], 0.05, places=6)

        # no_chief sends strictly 0 deferrals to H2
        m_nc = GatedTier3L2D(6, 12, allow_chief=False)
        rows_nc = run_e019_blocks(m_nc, stream, "insects", "sandbox", 6, 400, 0, "gated_no_chief")
        self.assertEqual(rows_nc[0]["def_h2_rate"], 0.0)
        self.assertEqual(rows_nc[0]["n_def_h2"], 0)

    def test_causal_non_leakage(self) -> None:
        stream1 = _synth_stream(60, 6, 12, seed=31)
        stream2 = list(stream1)
        # Mutate all future steps >= 30
        for t in range(30, 60):
            stream2[t] = (tuple(-v for v in stream1[t][0]), (stream1[t][1] + 1) % 6)
        stream2_t = tuple(stream2)

        m1 = GatedTier3L2D(6, 12)
        m2 = GatedTier3L2D(6, 12)
        t1, t2 = list(p19.TOKEN_INIT), list(p19.TOKEN_INIT)
        for t in range(30):
            for k in range(3):
                t1[k] = min(p19.TOKEN_CAP[k], t1[k] + p19.BUDGET_PER_HUMAN[k])
                t2[k] = min(p19.TOKEN_CAP[k], t2[k] + p19.BUDGET_PER_HUMAN[k])
            x1, y1 = stream1[t]
            x2, y2 = stream2_t[t]
            yh1 = [p19.sample_tier3_label("insects", "sandbox", t, k, y1, 6)[0] for k in range(3)]
            yh2 = [p19.sample_tier3_label("insects", "sandbox", t, k, y2, 6)[0] for k in range(3)]
            d1, a1, pc1, _, t1 = m1.decide_and_update(x1, t1, y1, yh1)
            d2, a2, pc2, _, t2 = m2.decide_and_update(x2, t2, y2, yh2)
            self.assertEqual((d1, a1, pc1, t1), (d2, a2, pc2, t2))

    def test_bma_monitor_discovers_generalist_vs_specialists_and_swaps(self) -> None:
        mon = Tier3HierarchicalBMAMonitor(3, 6, mode=MON_MODE_HIER_BMA)
        # Qualify monitor on autonomous steps
        for _ in range(40):
            mon.observe_reality(1)
        self.assertTrue(mon.is_qualified())

        rng = random.Random(2026)
        # Shift 0: H0 even specialist (0.02/0.50), H1 odd specialist (0.50/0.02), H2 universal generalist (0.02)
        # Feed H2 queries across classes 0..4 with near-zero model mass on unseen rare class 5
        for t in range(300):
            k = t % 6
            p_aud = [0.04] * 6
            p_aud[k] = 0.80
            y0 = k if rng.random() >= (0.02 if k % 2 == 0 else 0.50) else (k + 1 + rng.randrange(5)) % 6
            mon.update(0, p_aud, y0)
            y1 = k if rng.random() >= (0.50 if k % 2 == 0 else 0.02) else (k + 1 + rng.randrange(5)) % 6
            mon.update(1, p_aud, y1)
            if k < 5 and (t % 4 == 0):
                p_h2 = [0.04975] * 5 + [0.001]
                p_h2[k] = 0.80
                y2 = k if rng.random() >= 0.02 else (k + 1 + rng.randrange(4)) % 5
                mon.update(2, p_h2, y2)
            for _ in range(4):
                mon.step_tick()

        # BMA automatically separates Senior Chief H2 (generalist) from Specialists H0/H1!
        g_sp = 0.5 * (mon.g_gen[0] + mon.g_gen[1])
        self.assertGreater(mon.g_gen[2] - g_sp, 0.20)
        self.assertGreater(mon.g_gen[2], 0.30)
        self.assertLess(g_sp, 0.20)
        # Unseen rare class 5 on H2 gets dramatically pulled down toward Chief's eta_bar (~0.01) vs flat E018 eta!
        eb2, _ = mon.eb_eta_and_h(2)
        self.assertLess(mon.eta_bar[2], 0.05)
        self.assertLess(eb2[5], mon.eta[2][5] - 0.12)
        # Specialists sharply separate even vs odd!
        eb0, _ = mon.eb_eta_and_h(0)
        eb1, _ = mon.eb_eta_and_h(1)
        even0 = (eb0[0] + eb0[2] + eb0[4]) / 3.0
        odd0 = (eb0[1] + eb0[3] + eb0[5]) / 3.0
        even1 = (eb1[0] + eb1[2] + eb1[4]) / 3.0
        odd1 = (eb1[1] + eb1[3] + eb1[5]) / 3.0
        self.assertGreater(odd0 - even0, 0.25)
        self.assertGreater(even1 - odd1, 0.25)

        # Shift 1: role swap between H0 and H1 -> monitor re-adapts cleanly!
        for t in range(180):
            k = t % 6
            p_aud = [0.04] * 6
            p_aud[k] = 0.80
            y0 = k if rng.random() >= (0.50 if k % 2 == 0 else 0.02) else (k + 1 + rng.randrange(5)) % 6
            mon.update(0, p_aud, y0)
        eb0_after, _ = mon.eb_eta_and_h(0)
        even0_a = (eb0_after[0] + eb0_after[2] + eb0_after[4]) / 3.0
        odd0_a = (eb0_after[1] + eb0_after[3] + eb0_after[5]) / 3.0
        self.assertGreater(even0_a - odd0_a, 0.20)

    def test_csv_summary_exact_roundtrip_on_sandbox_slice(self) -> None:
        sel = _dummy_selection()
        all_rows = []
        for spec in p19.DATASETS:
            sb = _synth_stream(800, spec.n_classes, spec.d_raw, seed=19 + p19.DATASET_IDS[spec.name])
            for m_name in p19.MODEL_NAMES:
                m = build_e019_model(m_name, spec.name, spec.n_classes, spec.d_raw, sel)
                all_rows.extend(run_e019_blocks(m, sb, spec.name, "sandbox", spec.n_classes, 400, 0, m_name))
        csv_txt = format_runs_csv(all_rows)
        parsed = parse_runs_csv(csv_txt)
        sum1, _ = build_summary(parsed, sel)
        sum2, _ = build_summary(parse_runs_csv(format_runs_csv(parsed)), sel)
        self.assertEqual(sum1, sum2)


if __name__ == "__main__":
    unittest.main()
