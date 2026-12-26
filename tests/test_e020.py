"""Unit tests for E020 8 KB 4-Domain Honeypot Spot-Check & Confidence-Gated De-Biased
Self-Auditing for 3-Tier Heterogeneous Human Teams."""

from __future__ import annotations

import math
import random
import unittest

from genesis import protocol20 as p20
from genesis.e020 import (
    build_e020_model,
    build_summary,
    format_runs_csv,
    parse_runs_csv,
)
from genesis.multiclass_bandit_dim import get_e013_split, load_e013_dataset
from genesis.tier3_hp_l2d import (
    MON_MODE_E019_BMA,
    MON_MODE_E020_HP,
    MON_MODE_FLAT,
    MON_MODE_NAIVE,
    MON_MODE_SCALAR,
    MON_MODE_STATIC,
    GatedTier3HPL2D,
    SingleTier3HPL2D,
    Tier3DeBiasedBMAMonitor,
    _choose_tier3_hp_action,
    run_e020_blocks,
    run_e020_stream_cost,
)


def _dummy_selection() -> dict:
    return {
        "protocol": "E020",
        "lin_tier3_hp_pi": {"lr": 1.0, "gamma": 0.99, "eta_i": 0.014, "dev_macro4_cost": 0.40},
        "gated_lin_tier3_hp": {"lr_lin": 1.0, "gamma_lf": 0.95, "eta_i": 0.014, "dev_macro4_cost": 0.39},
        "nl_tier3_hp_shared": {"lr": 1.0, "lam0": 2.0, "eta_i": 0.014, "dev_macro4_cost": 0.38},
        "nl_tier3_hp_per_stream": {
            spec.name: {"lr": 1.0, "lam0": 2.0, "eta_i": 0.014, "dev_cost": 0.38}
            for spec in p20.DATASETS
        },
        "gated_tier3_hp_pi": {"lr_nl": 1.0, "lam0_nl": 2.0, "eta_i": 0.014, "dev_macro4_cost": 0.35},
    }


def _synth_stream(
    n: int, c: int, d: int, seed: int = 20, discrete_frac: float = 0.0,
) -> tuple[tuple[tuple[float, ...], int], ...]:
    rng = random.Random(seed)
    rows = []
    for t in range(n):
        y = t % c
        x = []
        for j in range(d):
            if discrete_frac > 0.0 and j < int(d * discrete_frac):
                x.append(float((y + j) % 3))
            else:
                x.append(rng.gauss(0.9 if (j % c) == y else -0.2, 0.65))
        rows.append((tuple(x), y))
    return tuple(rows)


class TestE020(unittest.TestCase):
    def test_protocol_invariants(self) -> None:
        self.assertEqual(p20.M_HUMANS, 3)
        self.assertEqual(p20.COST_REVIEW_BY_HUMAN, (0.15, 0.15, 0.55))
        self.assertEqual(p20.BUDGET_PER_HUMAN, (0.10, 0.10, 0.05))
        self.assertAlmostEqual(sum(p20.BUDGET_PER_HUMAN), 0.25, places=12)
        self.assertEqual(len(p20.MODEL_NAMES), 21)
        self.assertEqual(len(set(p20.MODEL_NAMES)), 21)
        self.assertEqual(p20.STATE_MAGIC, b"GK")
        self.assertEqual(p20.STATE_VERSION, 1)
        self.assertEqual(p20.STATE_CAP_BYTES, 8192)
        self.assertEqual(p20.HP_PERIOD, 200)
        self.assertEqual(p20.HP_INIT_CD, 50)
        self.assertAlmostEqual(p20.HP_TAU_FIRE, 0.78)
        self.assertAlmostEqual(p20.HP_TAU_RESET, 0.60)
        self.assertAlmostEqual(p20.HP_TOK_FRAC, 0.50)

        # Symmetric 12-config DEV grids across all 4 tuned families
        self.assertEqual(len(p20.LIN_LR_GRID) * len(p20.LIN_GAMMA_GRID) * len(p20.LIN_ETA_GRID), 12)
        self.assertEqual(len(p20.GATED_LIN_LR_GRID) * len(p20.GATED_LIN_GAMMA_FAST_GRID) * len(p20.GATED_LIN_ETA_GRID), 12)
        self.assertEqual(len(p20.NL_LR_GRID) * len(p20.NL_LAM0_GRID) * len(p20.NL_ETA_GRID), 12)
        self.assertEqual(len(p20.MODREP_LR_NL_GRID) * len(p20.MODREP_LAM0_NL_GRID) * len(p20.MODREP_ETA_GRID), 12)

    def test_state_cap_and_exact_8090B_rialto_and_midflight_roundtrip(self) -> None:
        sel = _dummy_selection()
        max_b = 0
        for spec in p20.DATASETS:
            for m_name in p20.MODEL_NAMES:
                m = build_e020_model(m_name, spec.name, spec.n_classes, spec.d_raw, sel)
                sz = m.state_size_bytes()
                self.assertLessEqual(sz, p20.STATE_CAP_BYTES, f"{m_name}/{spec.name} {sz}B > 8192B")
                max_b = max(max_b, sz)
        # Exact +3 B over E019's 8,087 B on rialto -> 8,090 B
        m_ria = build_e020_model("gated_tier3_hp_pi", "rialto", 10, 27, sel)
        self.assertEqual(m_ria.state_size_bytes(), 8090)
        self.assertEqual(max_b, 8090)

        # Mid-flight roundtrip including active pending_z and non-trivial hp_cd
        stream = _synth_stream(140, 10, 27, seed=42, discrete_frac=0.3)
        for cls_name in (
            "lin_tier3_hp_pi",
            "nl_tier3_hp_shared",
            "gated_off",
            "e019_bma_tier3",
            "gated_no_honeypot",
            "gated_tier3_hp_pi",
            "periodic_25_rr",
        ):
            m1 = build_e020_model(cls_name, "rialto", 10, 27, sel)
            m2 = build_e020_model(cls_name, "rialto", 10, 27, sel)
            tokens = list(p20.TOKEN_INIT)
            pend = []
            for t in range(95):
                x, y = stream[t]
                while pend and pend[0][0] <= t:
                    _, xo, yto = pend.pop(0)
                    m1.observe_delayed_human(xo, yto)
                for k in range(3):
                    tokens[k] = min(p20.TOKEN_CAP[k], tokens[k] + p20.BUDGET_PER_HUMAN[k])
                yh = [p20.sample_tier3_label("rialto", "sandbox", t, k, y, 10)[0] for k in range(3)]
                dec, _, _, _, tokens = m1.decide_and_update(x, tokens, y, yh)
                if dec < 0:
                    dm = p20.defer_expert_index(dec)
                    pend.append((t + p20.HUMAN_DELAY, x, yh[dm]))

            blob = m1.serialize_state()
            self.assertEqual(len(blob), m1.state_size_bytes())
            self.assertLessEqual(len(blob), p20.STATE_CAP_BYTES)
            m2.restore_state(blob)
            self.assertEqual(m2.serialize_state(), blob)
            self.assertEqual(m2.hp_cd, m1.hp_cd)

            # Bit-exact rollout from restored state for remaining 45 steps
            m1.restore_state(blob)
            t1, t2 = list(tokens), list(tokens)
            p1, p2 = list(pend), list(pend)
            for t in range(95, 140):
                x, y = stream[t]
                while p1 and p1[0][0] <= t:
                    _, xo, yto = p1.pop(0)
                    m1.observe_delayed_human(xo, yto)
                while p2 and p2[0][0] <= t:
                    _, xo, yto = p2.pop(0)
                    m2.observe_delayed_human(xo, yto)
                for k in range(3):
                    t1[k] = min(p20.TOKEN_CAP[k], t1[k] + p20.BUDGET_PER_HUMAN[k])
                    t2[k] = min(p20.TOKEN_CAP[k], t2[k] + p20.BUDGET_PER_HUMAN[k])
                yh = [p20.sample_tier3_label("rialto", "sandbox", t, k, y, 10)[0] for k in range(3)]
                d1, a1, pc1, w1, t1 = m1.decide_and_update(x, t1, y, yh)
                d2, a2, pc2, w2, t2 = m2.decide_and_update(x, t2, y, yh)
                self.assertEqual((d1, a1, w1, t1, m1.hp_cd, m1.last_was_honeypot),
                                 (d2, a2, w2, t2, m2.hp_cd, m2.last_was_honeypot))
                self.assertEqual(pc1, pc2)
                if d1 < 0:
                    dm = p20.defer_expert_index(d1)
                    p1.append((t + p20.HUMAN_DELAY, x, yh[dm]))
                    p2.append((t + p20.HUMAN_DELAY, x, yh[dm]))

    def test_negative_state_validation(self) -> None:
        m = GatedTier3HPL2D(6, 12)
        blob = bytearray(m.serialize_state())

        # Truncated / oversized
        with self.assertRaises(ValueError):
            m.restore_state(bytes(blob[:-1]))
        with self.assertRaises(ValueError):
            m.restore_state(bytes(blob) + b"\x00")

        # Bad magic
        bad = bytearray(blob)
        bad[0:2] = b"GJ"
        with self.assertRaises(ValueError):
            m.restore_state(bytes(bad))

        # Bad version
        bad = bytearray(blob)
        bad[2] = 2
        with self.assertRaises(ValueError):
            m.restore_state(bytes(bad))

        # Bad flags2 (flip use_honeypot bit)
        bad = bytearray(blob)
        bad[7] ^= 0x80
        with self.assertRaises(ValueError):
            m.restore_state(bytes(bad))

        # Bad rr_byte: reserved bit set, pcur flag flipped, or rr_next >= 5
        for corrupt_byte in (0x80 | 0x10, 0x00, 0x80 | 5):
            bad = bytearray(blob)
            bad[10] = corrupt_byte
            with self.assertRaises(ValueError):
                m.restore_state(bytes(bad))

        # Bad lam_dual (NaN)
        vals = list(m._packer.unpack(bytes(blob)))
        vals[13] = float("nan")
        with self.assertRaises(ValueError):
            m.restore_state(m._packer.pack(*vals))

        # Bad g_gen (> 1.0)
        vals = list(m._packer.unpack(bytes(blob)))
        g_idx = 13 + 3 + m.monitor.num_floats() - 1
        vals[g_idx] = 1.5
        with self.assertRaises(ValueError):
            m.restore_state(m._packer.pack(*vals))

        # Bad hp_cd > HP_PERIOD on SingleTier3HPL2D(use_nl=False)
        m_lin = SingleTier3HPL2D(6, 12, use_nl=False)
        vals2 = list(m_lin._packer.unpack(m_lin.serialize_state()))
        vals2[-1] = p20.HP_PERIOD + 1  # last 3 u8s are hp_cd[0..2]
        with self.assertRaises(ValueError):
            m_lin.restore_state(m_lin._packer.pack(*vals2))

        # Non-zero hp_cd when use_honeypot=False must be rejected
        m_nohp = GatedTier3HPL2D(6, 12, use_honeypot=False, use_ent=False)
        vals3 = list(m_nohp._packer.unpack(m_nohp.serialize_state()))
        vals3[-1] = 10
        with self.assertRaises(ValueError):
            m_nohp.restore_state(m_nohp._packer.pack(*vals3))

        # Bad pending desk_m == 3
        vals4 = list(m_lin._packer.unpack(m_lin.serialize_state()))
        vals4[7] = 1  # n_p = 1
        vals4[-(10 + 3)] = (3 << 4) | 1  # metas starts at -(10 + 3)
        with self.assertRaises(ValueError):
            m_lin.restore_state(m_lin._packer.pack(*vals4))

    def test_gated_off_bit_exact_equivalence(self) -> None:
        stream = _synth_stream(350, 7, 12, seed=77)
        m_off = GatedTier3HPL2D(
            7, 12, gate_enabled=False, lr_lin=p20.MB_LR_LIN_FAST, gamma_lf=p20.MB_GAMMA_LIN_FAST, eta_i=0.014,
        )
        m_lin = SingleTier3HPL2D(
            7, 12, use_nl=False, lr=p20.MB_LR_LIN_FAST, gamma=p20.MB_GAMMA_LIN_FAST,
            lam0=p20.MB_LAM0_LIN_FAST, dim_scaled=True, eta_i=0.014,
        )

        t1, t2 = list(p20.TOKEN_INIT), list(p20.TOKEN_INIT)
        p1, p2 = [], []
        n_hp = 0
        for t, (x, y) in enumerate(stream):
            while p1 and p1[0][0] <= t:
                _, xo, yto = p1.pop(0)
                m_off.observe_delayed_human(xo, yto)
            while p2 and p2[0][0] <= t:
                _, xo, yto = p2.pop(0)
                m_lin.observe_delayed_human(xo, yto)
            for k in range(3):
                t1[k] = min(p20.TOKEN_CAP[k], t1[k] + p20.BUDGET_PER_HUMAN[k])
                t2[k] = min(p20.TOKEN_CAP[k], t2[k] + p20.BUDGET_PER_HUMAN[k])
            yh = [p20.sample_tier3_label("covtype", "sandbox", t, k, y, 7)[0] for k in range(3)]
            d1, a1, pc1, w1, t1 = m_off.decide_and_update(x, t1, y, yh)
            d2, a2, pc2, w2, t2 = m_lin.decide_and_update(x, t2, y, yh)
            self.assertEqual(d1, d2)
            self.assertEqual(a1, a2)
            self.assertEqual(w1, w2)
            self.assertEqual(pc1, pc2)
            self.assertEqual(t1, t2)
            self.assertEqual(m_off.hp_cd, m_lin.hp_cd)
            self.assertEqual(m_off.last_was_honeypot, m_lin.last_was_honeypot)
            if m_off.last_was_honeypot:
                n_hp += 1
            if d1 < 0:
                dm = p20.defer_expert_index(d1)
                p1.append((t + p20.HUMAN_DELAY, x, yh[dm]))
                p2.append((t + p20.HUMAN_DELAY, x, yh[dm]))
        self.assertEqual(m_off.monitor.g_gen, m_lin.monitor.g_gen)
        self.assertEqual(m_off.monitor.eta, m_lin.monitor.eta)
        self.assertEqual(m_off.monitor.eta_bar, m_lin.monitor.eta_bar)

    def test_zero_ulp_continuous_preservation(self) -> None:
        # Pure continuous stream with no discrete integer features: gated_tier3_hp_pi == gated_noent bit-for-bit!
        stream = _synth_stream(260, 6, 16, seed=91, discrete_frac=0.0)
        m_full = GatedTier3HPL2D(6, 16, use_cont=True, use_ent=True)
        m_noent = GatedTier3HPL2D(6, 16, use_cont=True, use_ent=False)
        c_full = run_e020_stream_cost(m_full, stream, "insects", "sandbox", 6)
        c_noent = run_e020_stream_cost(m_noent, stream, "insects", "sandbox", 6)
        self.assertEqual(c_full, c_noent)
        self.assertEqual(m_full.last_w_ent, 0.0)

    def test_causal_non_leakage_including_pcur_auditor(self) -> None:
        # Mutating y_true at step t and future rows t+1..T MUST NOT change decision at step t
        # nor the delayed audit performed at arrival step t BEFORE seeing y_true(t).
        stream_a = list(_synth_stream(120, 6, 10, seed=105, discrete_frac=0.2))
        stream_b = list(stream_a)
        # Corrupt all labels from step 80 onward
        for idx in range(80, 120):
            x, y = stream_b[idx]
            stream_b[idx] = (x, (y + 1) % 6)

        m_a = GatedTier3HPL2D(6, 10)
        m_b = GatedTier3HPL2D(6, 10)
        ta, tb = list(p20.TOKEN_INIT), list(p20.TOKEN_INIT)
        pa, pb = [], []
        for t in range(81):
            xa, ya = stream_a[t]
            xb, yb = stream_b[t]
            while pa and pa[0][0] <= t:
                _, xo, yto = pa.pop(0)
                m_a.observe_delayed_human(xo, yto)
            while pb and pb[0][0] <= t:
                _, xo, yto = pb.pop(0)
                m_b.observe_delayed_human(xo, yto)
            for k in range(3):
                ta[k] = min(p20.TOKEN_CAP[k], ta[k] + p20.BUDGET_PER_HUMAN[k])
                tb[k] = min(p20.TOKEN_CAP[k], tb[k] + p20.BUDGET_PER_HUMAN[k])
            if t == 80:
                # At step 80, delayed arrivals used p_cur strictly BEFORE y_true(80): decisions must be bit-exact!
                self.assertEqual(m_a.decide(xa, ta), m_b.decide(xb, tb))
                self.assertEqual(m_a.monitor.eta, m_b.monitor.eta)
                self.assertEqual(m_a.monitor.eta_bar, m_b.monitor.eta_bar)
                self.assertEqual(m_a.hp_cd, m_b.hp_cd)
                break
            yha = [p20.sample_tier3_label("gasdrift", "sandbox", t, k, ya, 6)[0] for k in range(3)]
            yhb = [p20.sample_tier3_label("gasdrift", "sandbox", t, k, yb, 6)[0] for k in range(3)]
            da, _, _, _, ta = m_a.decide_and_update(xa, ta, ya, yha)
            db, _, _, _, tb = m_b.decide_and_update(xb, tb, yb, yhb)
            if da < 0:
                dm = p20.defer_expert_index(da)
                pa.append((t + p20.HUMAN_DELAY, xa, yha[dm]))
            if db < 0:
                dm = p20.defer_expert_index(db)
                pb.append((t + p20.HUMAN_DELAY, xb, yhb[dm]))

    def test_debiased_confidence_weight_and_bma_discovery(self) -> None:
        mon = Tier3DeBiasedBMAMonitor(3, 6, mode=MON_MODE_E020_HP)
        for _ in range(40):
            mon.observe_reality(1)
        self.assertTrue(mon.is_qualified())

        # Smooth excess-confidence weighting checks
        self.assertAlmostEqual(mon.audit_weight([1.0 / 6.0] * 6), 0.0, places=9)
        self.assertAlmostEqual(mon.audit_weight([0.85, 0.03, 0.03, 0.03, 0.03, 0.03]), 1.0, places=9)
        w_mid = mon.audit_weight([0.50, 0.10, 0.10, 0.10, 0.10, 0.10])
        self.assertGreater(w_mid, 0.1)
        self.assertLess(w_mid, 0.7)

        # Clueless uniform tail disagreements MUST NOT convict Chief H2!
        e2_before = mon.eta_bar[2]
        for _ in range(50):
            mon.update(2, [1.0 / 6.0] * 6, 3)
        self.assertEqual(mon.eta_bar[2], e2_before)

        # Realistic mixed stream: H0 even-spec, H1 odd-spec, H2 universal 2% generalist
        rng = random.Random(2020)
        for step in range(400):
            for _ in range(4):
                mon.step_tick()
            k = step % 6
            p_aud = [0.03] * 6
            p_aud[k] = 0.85
            # H0: specialist on even, weak on odd
            e0 = 0.02 if (k % 2 == 0) else 0.50
            y0 = k if rng.random() > e0 else ((k + 1) % 6)
            mon.update(0, p_aud, y0)
            # H1: specialist on odd, weak on even
            e1 = 0.50 if (k % 2 == 0) else 0.02
            y1 = k if rng.random() > e1 else ((k + 1) % 6)
            mon.update(1, p_aud, y1)
            # H2: sparse high-confidence generalist audits (every 4th step)
            if step % 4 == 0:
                y2 = k if rng.random() > 0.02 else ((k + 1) % 6)
                mon.update(2, p_aud, y2)

        self.assertGreater(mon.g_gen[2], 0.5 * (mon.g_gen[0] + mon.g_gen[1]) + 0.15)
        self.assertLess(mon.eta_bar[2], 0.12)
        e0_vec, _ = mon.eb_eta_and_h(0)
        e1_vec, _ = mon.eb_eta_and_h(1)
        self.assertGreater((e0_vec[1] + e0_vec[3] + e0_vec[5]) / 3.0 - (e0_vec[0] + e0_vec[2] + e0_vec[4]) / 3.0, 0.20)
        self.assertGreater((e1_vec[0] + e1_vec[2] + e1_vec[4]) / 3.0 - (e1_vec[1] + e1_vec[3] + e1_vec[5]) / 3.0, 0.20)

    def test_watchdog_honeypot_reset_fire_priority_and_budget_guard(self) -> None:
        cw = p20.class_miss_weights(6)  # critical classes are 0 and 5 (cw=5.0); routine are 1..4 (cw=1.0)
        p_routine_hi = [0.005, 0.03, 0.90, 0.03, 0.03, 0.005]  # a_star=2 (routine, r_auto=0.14 < 0.15, p=0.90 >= 0.78)
        p_crit_hi = [0.90, 0.03, 0.02, 0.02, 0.025, 0.005]     # a_star=0 (critical, cw=5.0 > 1.5 -> NO HP!)
        eta_zero = [[0.02] * 6 for _ in range(3)]

        # 1. Routine high-confidence fires HP to priority desk 2 when hp_cd == [0, 0, 0] and surplus tokens OK
        dec, a_s, _, is_hp = _choose_tier3_hp_action(
            p_routine_hi, cw, [4.0, 4.0, 2.0], "pi", True, True, [0.0, 0.0, 0.0], 0.21,
            100, 0, eta_zero, True, False, True, [0, 0, 0],
        )
        self.assertTrue(is_hp)
        self.assertEqual(dec, p20.DEFER_H2)
        self.assertEqual(a_s, 2)

        # 2. If H2 lacks tokens (< max(1.0, 0.50*TOKEN_TARGET[2]) = 1.0), falls back cleanly to H1!
        dec2, _, _, is_hp2 = _choose_tier3_hp_action(
            p_routine_hi, cw, [4.0, 4.0, 0.8], "pi", True, True, [0.0, 0.0, 0.0], 0.21,
            100, 0, eta_zero, True, False, True, [0, 0, 0],
        )
        self.assertTrue(is_hp2)
        self.assertEqual(dec2, p20.DEFER_H1)

        # 2b. If H1 also lacks surplus tokens (< 0.50*TOKEN_TARGET[1] = 2.0), falls back to H0!
        dec2b, _, _, is_hp2b = _choose_tier3_hp_action(
            p_routine_hi, cw, [4.0, 1.5, 0.8], "pi", True, True, [0.0, 0.0, 0.0], 0.21,
            100, 0, eta_zero, True, False, True, [0, 0, 0],
        )
        self.assertTrue(is_hp2b)
        self.assertEqual(dec2b, p20.DEFER_H0)

        # 3. Critical class NEVER triggers a honeypot (only routine cw <= 1.5!)
        dec3, _, _, is_hp3 = _choose_tier3_hp_action(
            p_crit_hi, cw, [4.0, 4.0, 2.0], "pi", True, True, [5.0, 5.0, 5.0], 0.21,
            100, 0, eta_zero, True, False, True, [0, 0, 0],
        )
        self.assertFalse(is_hp3)
        self.assertEqual(dec3, 0)

        # 4. Unqualified monitor NEVER fires honeypot
        dec4, _, _, is_hp4 = _choose_tier3_hp_action(
            p_routine_hi, cw, [4.0, 4.0, 2.0], "pi", True, True, [0.0, 0.0, 0.0], 0.21,
            100, 0, eta_zero, True, False, False, [0, 0, 0],
        )
        self.assertFalse(is_hp4)
        self.assertEqual(dec4, 2)

        # 5. Reset-on-confident-review vs NO reset on low-confidence tail escalation
        m = GatedTier3HPL2D(6, 8)
        m.hp_cd = [10, 10, 10]
        # Force an organic review to H2 on a low-confidence sample (p_cal uniform ~ 1/6 < 0.60)
        x0 = (0.0,) * 8
        m.update(x0, p20.DEFER_H2, None, [10.0, 10.0, 5.0], [10.0, 10.0, 4.0])
        # Should NOT have reset to 200; just decremented 10 -> 9!
        self.assertEqual(m.hp_cd[2], 9)

    def test_end_to_end_sandbox_slices_and_zero_diff_csv_summary(self) -> None:
        # Strictly SANDBOX slices only (never touching DEV or TEST!)
        sel = _dummy_selection()
        all_rows = []
        for spec in p20.DATASETS:
            sb = get_e013_split(load_e013_dataset(spec.name), spec.name, "sandbox")[:400]
            for m_name in p20.MODEL_NAMES:
                model = build_e020_model(m_name, spec.name, spec.n_classes, spec.d_raw, sel)
                b_rows = run_e020_blocks(model, sb, spec.name, "sandbox", spec.n_classes, 200, 0, m_name)
                all_rows.extend(b_rows)

        # 4 datasets x 21 models x 2 blocks = 168 rows
        self.assertEqual(len(all_rows), 4 * 21 * 2)

        # Verify zero-diff CSV -> summary roundtrip and all expected headers
        csv_txt = format_runs_csv(all_rows)
        parsed = parse_runs_csv(csv_txt)
        sum1, info1 = build_summary(parsed, sel)
        sum2, info2 = build_summary(parse_runs_csv(format_runs_csv(parsed)), sel)
        self.assertEqual(sum1, sum2)
        self.assertEqual(info1, info2)
        self.assertIn("E020 Summary", sum1)
        self.assertIn("OVERALL VERDICT:", sum1)
        # Confirm honeypot actually fired on gated_tier3_hp_pi and NEVER fired on gated_no_honeypot or e019_bma_tier3
        hp_full = sum(r["n_hp_h01"] + r["n_hp_h2"] for r in parsed if r["model"] == "gated_tier3_hp_pi")
        hp_nohp = sum(r["n_hp_h01"] + r["n_hp_h2"] for r in parsed if r["model"] == "gated_no_honeypot")
        hp_e19 = sum(r["n_hp_h01"] + r["n_hp_h2"] for r in parsed if r["model"] == "e019_bma_tier3")
        hp_ora = sum(r["n_hp_h01"] + r["n_hp_h2"] for r in parsed if r["model"] == "oracle_tier3_router")
        self.assertGreater(hp_full, 0)
        self.assertEqual(hp_nohp, 0)
        self.assertEqual(hp_e19, 0)
        self.assertEqual(hp_ora, 0)


if __name__ == "__main__":
    unittest.main()
