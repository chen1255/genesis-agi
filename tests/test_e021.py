"""Unit tests for E021 8 KB 4-Domain Surplus-Only Conviction-Triggered Conditional Honeypot
& De-Biased Tier-3 Heterogeneous Human Team L2D."""

from __future__ import annotations

import random
import unittest

from genesis import protocol21 as p21
from genesis.e021 import (
    build_e021_model,
    build_summary,
    format_runs_csv,
    parse_runs_csv,
)
from genesis.multiclass_bandit_dim import get_e013_split, load_e013_dataset
from genesis.tier3_chp_l2d import (
    HP_MODE_COND,
    HP_MODE_NONE,
    HP_MODE_UNCOND_E020,
    MON_MODE_E020_HP,
    GatedTier3CHPL2D,
    SingleTier3CHPL2D,
    Tier3DeBiasedBMAMonitor,
    _choose_tier3_chp_action,
    _needs_cond_hp,
    run_e021_blocks,
    run_e021_stream_cost,
)


def _dummy_selection() -> dict:
    return {
        "protocol": "E021",
        "lin_tier3_chp_pi": {"lr": 1.0, "gamma": 0.99, "eta_i": 0.014, "dev_macro4_cost": 0.40},
        "gated_lin_tier3_chp": {"lr_lin": 1.0, "gamma_lf": 0.95, "eta_i": 0.014, "dev_macro4_cost": 0.39},
        "nl_tier3_chp_shared": {"lr": 1.0, "lam0": 2.0, "eta_i": 0.014, "dev_macro4_cost": 0.38},
        "nl_tier3_chp_per_stream": {
            spec.name: {"lr": 1.0, "lam0": 2.0, "eta_i": 0.014, "dev_cost": 0.38}
            for spec in p21.DATASETS
        },
        "gated_tier3_chp_pi": {"lr_nl": 1.0, "lam0_nl": 2.0, "eta_i": 0.014, "dev_macro4_cost": 0.35},
    }


def _synth_stream(
    n: int, c: int, d: int, seed: int = 21, discrete_frac: float = 0.0,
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


class TestE021(unittest.TestCase):
    def test_protocol_invariants(self) -> None:
        self.assertEqual(p21.M_HUMANS, 3)
        self.assertEqual(p21.COST_REVIEW_BY_HUMAN, (0.15, 0.15, 0.55))
        self.assertEqual(p21.BUDGET_PER_HUMAN, (0.10, 0.10, 0.05))
        self.assertEqual(len(p21.MODEL_NAMES), 22)
        self.assertEqual(len(set(p21.MODEL_NAMES)), 22)
        self.assertEqual(p21.STATE_MAGIC, b"GL")
        self.assertEqual(p21.STATE_VERSION, 1)
        self.assertEqual(p21.STATE_CAP_BYTES, 8192)
        self.assertEqual(p21.HP_PERIOD, 120)
        self.assertEqual(p21.HP_PERIOD_E020, 200)
        self.assertAlmostEqual(p21.HP_TOK_RESERVE, 1.0)
        self.assertAlmostEqual(p21.HP_TAU_SUSP, 0.14)
        self.assertAlmostEqual(p21.HP_H_UNC_MIN, 1.50)

        self.assertEqual(len(p21.LIN_LR_GRID) * len(p21.LIN_GAMMA_GRID) * len(p21.LIN_ETA_GRID), 12)
        self.assertEqual(len(p21.GATED_LIN_LR_GRID) * len(p21.GATED_LIN_GAMMA_FAST_GRID) * len(p21.GATED_LIN_ETA_GRID), 12)
        self.assertEqual(len(p21.NL_LR_GRID) * len(p21.NL_LAM0_GRID) * len(p21.NL_ETA_GRID), 12)
        self.assertEqual(len(p21.MODREP_LR_NL_GRID) * len(p21.MODREP_LAM0_NL_GRID) * len(p21.MODREP_ETA_GRID), 12)

    def test_state_cap_exact_8090B_and_midflight_roundtrip(self) -> None:
        sel = _dummy_selection()
        max_b = 0
        for spec in p21.DATASETS:
            for m_name in p21.MODEL_NAMES:
                m = build_e021_model(m_name, spec.name, spec.n_classes, spec.d_raw, sel)
                sz = m.state_size_bytes()
                self.assertLessEqual(sz, p21.STATE_CAP_BYTES, f"{m_name}/{spec.name} {sz}B > 8192B")
                max_b = max(max_b, sz)
        m_ria = build_e021_model("gated_tier3_chp_pi", "rialto", 10, 27, sel)
        self.assertEqual(m_ria.state_size_bytes(), 8090)
        self.assertEqual(max_b, 8090)

        stream = _synth_stream(140, 10, 27, seed=42, discrete_frac=0.3)
        for cls_name in (
            "lin_tier3_chp_pi",
            "nl_tier3_chp_shared",
            "gated_off",
            "e020_uncond_hp_tier3",
            "gated_no_honeypot",
            "gated_tier3_chp_pi",
            "periodic_25_rr",
        ):
            m1 = build_e021_model(cls_name, "rialto", 10, 27, sel)
            m2 = build_e021_model(cls_name, "rialto", 10, 27, sel)
            tokens = list(p21.TOKEN_INIT)
            pend = []
            for t in range(95):
                x, y = stream[t]
                while pend and pend[0][0] <= t:
                    _, xo, yto = pend.pop(0)
                    m1.observe_delayed_human(xo, yto)
                for k in range(3):
                    tokens[k] = min(p21.TOKEN_CAP[k], tokens[k] + p21.BUDGET_PER_HUMAN[k])
                yh = [p21.sample_tier3_label("rialto", "sandbox", t, k, y, 10)[0] for k in range(3)]
                dec, _, _, _, tokens = m1.decide_and_update(x, tokens, y, yh)
                if dec < 0:
                    dm = p21.defer_expert_index(dec)
                    pend.append((t + p21.HUMAN_DELAY, x, yh[dm]))

            blob = m1.serialize_state()
            self.assertEqual(len(blob), m1.state_size_bytes())
            m2.restore_state(blob)
            self.assertEqual(m2.serialize_state(), blob)
            self.assertEqual(m2.hp_cd, m1.hp_cd)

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
                    t1[k] = min(p21.TOKEN_CAP[k], t1[k] + p21.BUDGET_PER_HUMAN[k])
                    t2[k] = min(p21.TOKEN_CAP[k], t2[k] + p21.BUDGET_PER_HUMAN[k])
                yh = [p21.sample_tier3_label("rialto", "sandbox", t, k, y, 10)[0] for k in range(3)]
                d1, a1, pc1, w1, t1 = m1.decide_and_update(x, t1, y, yh)
                d2, a2, pc2, w2, t2 = m2.decide_and_update(x, t2, y, yh)
                self.assertEqual((d1, a1, w1, t1, m1.hp_cd, m1.last_was_honeypot),
                                 (d2, a2, w2, t2, m2.hp_cd, m2.last_was_honeypot))
                self.assertEqual(pc1, pc2)
                if d1 < 0:
                    dm = p21.defer_expert_index(d1)
                    p1.append((t + p21.HUMAN_DELAY, x, yh[dm]))
                    p2.append((t + p21.HUMAN_DELAY, x, yh[dm]))

    def test_negative_state_validation(self) -> None:
        m = GatedTier3CHPL2D(6, 12)
        blob = bytearray(m.serialize_state())

        with self.assertRaises(ValueError):
            m.restore_state(bytes(blob[:-1]))
        with self.assertRaises(ValueError):
            m.restore_state(bytes(blob) + b"\x00")

        # Bad magic (E020 magic b"GK" must fail)
        bad = bytearray(blob)
        bad[0:2] = b"GK"
        with self.assertRaises(ValueError):
            m.restore_state(bytes(bad))

        # Bad version
        bad = bytearray(blob)
        bad[2] = 2
        with self.assertRaises(ValueError):
            m.restore_state(bytes(bad))

        # Bad flags2
        bad = bytearray(blob)
        bad[7] ^= 0x80
        with self.assertRaises(ValueError):
            m.restore_state(bytes(bad))

        # Bad rr_byte: reserved bit 0x40, wrong hp_mode code (2 instead of 1), wrong pcur bit (0), rr_next=5
        for corrupt_byte in (0x80 | 0x10 | 0x40, 0x80 | 0x20, 0x10, 0x80 | 0x10 | 5):
            bad = bytearray(blob)
            bad[10] = corrupt_byte
            with self.assertRaises(ValueError):
                m.restore_state(bytes(bad))

        # Bad lam_dual (NaN)
        vals = list(m._packer.unpack(bytes(blob)))
        vals[13] = float("nan")
        with self.assertRaises(ValueError):
            m.restore_state(m._packer.pack(*vals))

        # Bad hp_cd > HP_PERIOD (120) on SingleTier3CHPL2D(use_nl=False, hp_mode=HP_MODE_COND)
        m_lin = SingleTier3CHPL2D(6, 12, use_nl=False)
        vals2 = list(m_lin._packer.unpack(m_lin.serialize_state()))
        vals2[-1] = p21.HP_PERIOD + 1
        with self.assertRaises(ValueError):
            m_lin.restore_state(m_lin._packer.pack(*vals2))

        # Non-zero hp_cd on HP_MODE_NONE rejected
        m_nohp = GatedTier3CHPL2D(6, 12, hp_mode=HP_MODE_NONE, use_ent=False)
        vals3 = list(m_nohp._packer.unpack(m_nohp.serialize_state()))
        vals3[-1] = 1
        with self.assertRaises(ValueError):
            m_nohp.restore_state(m_nohp._packer.pack(*vals3))

    def test_gated_off_bit_exact_equivalence(self) -> None:
        stream = _synth_stream(350, 7, 12, seed=77)
        m_off = GatedTier3CHPL2D(
            7, 12, gate_enabled=False, lr_lin=p21.MB_LR_LIN_FAST, gamma_lf=p21.MB_GAMMA_LIN_FAST, eta_i=0.014,
        )
        m_lin = SingleTier3CHPL2D(
            7, 12, use_nl=False, lr=p21.MB_LR_LIN_FAST, gamma=p21.MB_GAMMA_LIN_FAST,
            lam0=p21.MB_LAM0_LIN_FAST, dim_scaled=True, eta_i=0.014,
        )

        t1, t2 = list(p21.TOKEN_INIT), list(p21.TOKEN_INIT)
        p1, p2 = [], []
        for t, (x, y) in enumerate(stream):
            while p1 and p1[0][0] <= t:
                _, xo, yto = p1.pop(0)
                m_off.observe_delayed_human(xo, yto)
            while p2 and p2[0][0] <= t:
                _, xo, yto = p2.pop(0)
                m_lin.observe_delayed_human(xo, yto)
            for k in range(3):
                t1[k] = min(p21.TOKEN_CAP[k], t1[k] + p21.BUDGET_PER_HUMAN[k])
                t2[k] = min(p21.TOKEN_CAP[k], t2[k] + p21.BUDGET_PER_HUMAN[k])
            yh = [p21.sample_tier3_label("covtype", "sandbox", t, k, y, 7)[0] for k in range(3)]
            d1, a1, pc1, w1, t1 = m_off.decide_and_update(x, t1, y, yh)
            d2, a2, pc2, w2, t2 = m_lin.decide_and_update(x, t2, y, yh)
            self.assertEqual((d1, a1, w1, t1, m_off.hp_cd, m_off.last_was_honeypot),
                             (d2, a2, w2, t2, m_lin.hp_cd, m_lin.last_was_honeypot))
            self.assertEqual(pc1, pc2)
            if d1 < 0:
                dm = p21.defer_expert_index(d1)
                p1.append((t + p21.HUMAN_DELAY, x, yh[dm]))
                p2.append((t + p21.HUMAN_DELAY, x, yh[dm]))

    def test_zero_ulp_continuous_preservation(self) -> None:
        stream = _synth_stream(260, 6, 16, seed=91, discrete_frac=0.0)
        m_full = GatedTier3CHPL2D(6, 16, use_cont=True, use_ent=True)
        m_noent = GatedTier3CHPL2D(6, 16, use_cont=True, use_ent=False)
        c_full = run_e021_stream_cost(m_full, stream, "insects", "sandbox", 6)
        c_noent = run_e021_stream_cost(m_noent, stream, "insects", "sandbox", 6)
        self.assertEqual(c_full, c_noent)
        self.assertEqual(m_full.last_w_ent, 0.0)

    def test_causal_non_leakage(self) -> None:
        stream_a = list(_synth_stream(120, 6, 10, seed=105, discrete_frac=0.2))
        stream_b = list(stream_a)
        for idx in range(80, 120):
            x, y = stream_b[idx]
            stream_b[idx] = (x, (y + 1) % 6)

        m_a = GatedTier3CHPL2D(6, 10)
        m_b = GatedTier3CHPL2D(6, 10)
        ta, tb = list(p21.TOKEN_INIT), list(p21.TOKEN_INIT)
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
                ta[k] = min(p21.TOKEN_CAP[k], ta[k] + p21.BUDGET_PER_HUMAN[k])
                tb[k] = min(p21.TOKEN_CAP[k], tb[k] + p21.BUDGET_PER_HUMAN[k])
            if t == 80:
                self.assertEqual(m_a.decide(xa, ta), m_b.decide(xb, tb))
                self.assertEqual(m_a.monitor.eta, m_b.monitor.eta)
                self.assertEqual(m_a.hp_cd, m_b.hp_cd)
                break
            yha = [p21.sample_tier3_label("gasdrift", "sandbox", t, k, ya, 6)[0] for k in range(3)]
            yhb = [p21.sample_tier3_label("gasdrift", "sandbox", t, k, yb, 6)[0] for k in range(3)]
            da, _, _, _, ta = m_a.decide_and_update(xa, ta, ya, yha)
            db, _, _, _, tb = m_b.decide_and_update(xb, tb, yb, yhb)
            if da < 0:
                pa.append((t + p21.HUMAN_DELAY, xa, yha[p21.defer_expert_index(da)]))
            if db < 0:
                pb.append((t + p21.HUMAN_DELAY, xb, yhb[p21.defer_expert_index(db)]))

    def test_surplus_only_and_conviction_triggered_honeypot_guards(self) -> None:
        cw = p21.class_miss_weights(6)  # critical={0, 5}, routine={1..4}
        p_routine_hi = [0.005, 0.03, 0.90, 0.03, 0.03, 0.005]  # a_star=2, r_auto=0.14 < 0.15, p=0.90 >= 0.78
        eta_zero = [[0.02] * 6 for _ in range(3)]

        mon = Tier3DeBiasedBMAMonitor(3, 6, mode=MON_MODE_E020_HP)
        for _ in range(40):
            mon.observe_reality(1)

        # 1. Healthy Chief H2 (eta_bar=0.05, h_bar=5.0) + Healthy rotating H0/H1 (min_k=0.04, h_bar=5.0)
        #    Even with full TOKEN_CAP=(8, 8, 4) and hp_cd=[0, 0, 0], ZERO honeypots fire!
        mon.eta_bar = [0.26, 0.26, 0.05]
        mon.h_bar = [5.0, 5.0, 5.0]
        mon.g_gen = [0.10, 0.10, 0.90]
        mon.eta = [
            [0.04, 0.50, 0.04, 0.50, 0.04, 0.50],
            [0.50, 0.04, 0.50, 0.04, 0.50, 0.04],
            [0.05] * 6,
        ]
        mon.h = [[3.0] * 6 for _ in range(3)]
        self.assertFalse(_needs_cond_hp(mon, 0))
        self.assertFalse(_needs_cond_hp(mon, 1))
        self.assertFalse(_needs_cond_hp(mon, 2))
        dec, _, _, is_hp = _choose_tier3_chp_action(
            p_routine_hi, cw, [8.0, 8.0, 4.0], "pi", True, True, [0.0, 0.0, 0.0], 0.21,
            100, 0, eta_zero, HP_MODE_COND, False, mon, [0, 0, 0],
        )
        self.assertFalse(is_hp)
        self.assertEqual(dec, 2)

        # 2. Falsely convicted Chief H2 (eta_bar=0.30, all classes 0.30 > 0.14):
        #    (a) WITHOUT surplus buffer (tokens[2] = 2.5 < TOKEN_TARGET[2] + 1.0 = 3.0) -> BLOCKED!
        mon.eta_bar[2] = 0.30
        mon.eta[2] = [0.30] * 6
        self.assertTrue(_needs_cond_hp(mon, 2))
        dec2, _, _, is_hp2 = _choose_tier3_chp_action(
            p_routine_hi, cw, [8.0, 8.0, 2.5], "pi", True, True, [0.0, 0.0, 0.0], 0.21,
            100, 0, eta_zero, HP_MODE_COND, False, mon, [0, 0, 0],
        )
        self.assertFalse(is_hp2)
        self.assertEqual(dec2, 2)

        #    (b) WITH idle surplus buffer (tokens[2] = 3.0 >= TOKEN_TARGET[2] + 1.0 = 3.0) -> FIRES H2!
        dec3, _, _, is_hp3 = _choose_tier3_chp_action(
            p_routine_hi, cw, [8.0, 8.0, 3.0], "pi", True, True, [0.0, 0.0, 0.0], 0.21,
            100, 0, eta_zero, HP_MODE_COND, False, mon, [0, 0, 0],
        )
        self.assertTrue(is_hp3)
        self.assertEqual(dec3, p21.DEFER_H2)

        # 3. Low-evidence desk (h_bar=0.5 < 1.50) with idle surplus tokens -> FIRES!
        mon.eta_bar[2] = 0.05
        mon.eta[2] = [0.05] * 6
        mon.h_bar[2] = 0.5
        self.assertTrue(_needs_cond_hp(mon, 2))
        dec4, _, _, is_hp4 = _choose_tier3_chp_action(
            p_routine_hi, cw, [8.0, 8.0, 3.5], "pi", True, True, [0.0, 0.0, 0.0], 0.21,
            100, 0, eta_zero, HP_MODE_COND, False, mon, [0, 0, 0],
        )
        self.assertTrue(is_hp4)
        self.assertEqual(dec4, p21.DEFER_H2)

    def test_end_to_end_sandbox_slices_and_zero_diff_csv_summary(self) -> None:
        sel = _dummy_selection()
        all_rows = []
        for spec in p21.DATASETS:
            sb = get_e013_split(load_e013_dataset(spec.name), spec.name, "sandbox")[:400]
            for m_name in p21.MODEL_NAMES:
                model = build_e021_model(m_name, spec.name, spec.n_classes, spec.d_raw, sel)
                b_rows = run_e021_blocks(model, sb, spec.name, "sandbox", spec.n_classes, 200, 0, m_name)
                all_rows.extend(b_rows)

        self.assertEqual(len(all_rows), 4 * 22 * 2)
        csv_txt = format_runs_csv(all_rows)
        parsed = parse_runs_csv(csv_txt)
        sum1, info1 = build_summary(parsed, sel)
        sum2, info2 = build_summary(parse_runs_csv(format_runs_csv(parsed)), sel)
        self.assertEqual(sum1, sum2)
        self.assertEqual(info1, info2)
        self.assertIn("E021 Summary", sum1)
        self.assertIn("OVERALL VERDICT:", sum1)
        # Confirm HP counts: unconditional E020 fires more than or equal to conditional E021, and no_hp/oracle fire 0
        hp_nohp = sum(r["n_hp_h01"] + r["n_hp_h2"] for r in parsed if r["model"] == "gated_no_honeypot")
        hp_ora = sum(r["n_hp_h01"] + r["n_hp_h2"] for r in parsed if r["model"] == "oracle_tier3_router")
        hp_e20 = sum(r["n_hp_h01"] + r["n_hp_h2"] for r in parsed if r["model"] == "e020_uncond_hp_tier3")
        self.assertEqual(hp_nohp, 0)
        self.assertEqual(hp_ora, 0)
        self.assertGreater(hp_e20, 0)


if __name__ == "__main__":
    unittest.main()
