"""Unit tests for E022 8 KB 4-Domain Exact Outlier-Robust Mixture Self-Auditing
for 3-Tier Heterogeneous Human Teams."""

from __future__ import annotations

import math
import random
import struct
import unittest

from genesis import protocol22 as p22
from genesis.e022 import (
    build_e022_model,
    build_summary,
    format_runs_csv,
    parse_runs_csv,
)
from genesis.multiclass_bandit_dim import get_e013_split, load_e013_dataset
from genesis.tier3_rob_l2d import (
    HP_MODE_COND_E021,
    HP_MODE_NONE,
    HP_MODE_UNCOND_E020,
    MON_MODE_E020_HP,
    MON_MODE_E022_ROB,
    GatedTier3RobL2D,
    SingleTier3RobL2D,
    Tier3ExactOutlierMonitor,
    run_e022_blocks,
    run_e022_stream_cost,
)


def _dummy_selection() -> dict:
    return {
        "protocol": "E022",
        "lin_tier3_rob_pi": {"lr": 1.0, "gamma": 0.99, "eta_i": 0.014, "dev_macro4_cost": 0.40},
        "gated_lin_tier3_rob": {"lr_lin": 1.0, "gamma_lf": 0.95, "eta_i": 0.014, "dev_macro4_cost": 0.39},
        "nl_tier3_rob_shared": {"lr": 1.0, "lam0": 2.0, "eta_i": 0.014, "dev_macro4_cost": 0.38},
        "nl_tier3_rob_per_stream": {
            spec.name: {"lr": 1.0, "lam0": 2.0, "eta_i": 0.014, "dev_cost": 0.38}
            for spec in p22.DATASETS
        },
        "gated_tier3_rob_pi": {"lr_nl": 1.0, "lam0_nl": 2.0, "eta_i": 0.014, "dev_macro4_cost": 0.35},
    }


def _synth_stream(
    n: int, c: int, d: int, seed: int = 22, discrete_frac: float = 0.0,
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


class TestE022(unittest.TestCase):
    def test_protocol_invariants(self) -> None:
        self.assertEqual(p22.M_HUMANS, 3)
        self.assertEqual(p22.COST_REVIEW_BY_HUMAN, (0.15, 0.15, 0.55))
        self.assertEqual(p22.BUDGET_PER_HUMAN, (0.10, 0.10, 0.05))
        self.assertEqual(len(p22.MODEL_NAMES), 24)
        self.assertEqual(len(set(p22.MODEL_NAMES)), 24)
        self.assertEqual(p22.STATE_MAGIC, b"GM")
        self.assertEqual(p22.STATE_VERSION, 1)
        self.assertEqual(p22.STATE_CAP_BYTES, 8192)
        self.assertAlmostEqual(p22.MON_EPS_AUDIT, 0.12)
        self.assertAlmostEqual(p22.MON_AUD_WPOW, 1.50)
        self.assertAlmostEqual(p22.MON_AUD_PFULL, 0.80)
        self.assertAlmostEqual(p22.MON_LCB_C, 0.10)
        self.assertAlmostEqual(p22.MON_KAPPA_0, 2.00)

        self.assertEqual(len(p22.LIN_LR_GRID) * len(p22.LIN_GAMMA_GRID) * len(p22.LIN_ETA_GRID), 12)
        self.assertEqual(len(p22.GATED_LIN_LR_GRID) * len(p22.GATED_LIN_GAMMA_FAST_GRID) * len(p22.GATED_LIN_ETA_GRID), 12)
        self.assertEqual(len(p22.NL_LR_GRID) * len(p22.NL_LAM0_GRID) * len(p22.NL_ETA_GRID), 12)
        self.assertEqual(len(p22.MODREP_LR_NL_GRID) * len(p22.MODREP_LAM0_NL_GRID) * len(p22.MODREP_ETA_GRID), 12)

    def test_exact_outlier_mixture_cures_phantom_class_false_conviction(self) -> None:
        """Algebraic proof: 40 errors solely on class 1 cause 0.0 phantom drift on unseen classes 2..6
        in MON_MODE_E022_ROB, while legacy MON_MODE_E020_HP falsely convicts unseen classes to > 0.50."""
        mon_rob = Tier3ExactOutlierMonitor(3, 7, mode=MON_MODE_E022_ROB)
        mon_leg = Tier3ExactOutlierMonitor(3, 7, mode=MON_MODE_E020_HP)
        for _ in range(p22.MON_MIN_AUT + 10):
            mon_rob.observe_reality(1)
            mon_leg.observe_reality(1)

        p_only_01 = [0.05, 0.95, 0.0, 0.0, 0.0, 0.0, 0.0]
        for _ in range(40):
            mon_rob.update(0, p_only_01, 0)
            mon_leg.update(0, p_only_01, 0)

        # Unseen classes 2..6 MUST have exact ZERO drift and ZERO fake precision in E022!
        for k in range(2, 7):
            self.assertEqual(mon_rob.eta[0][k], p22.MON_ETA_INIT)
            self.assertEqual(mon_rob.h[0][k], 0.0)
            # Legacy E018-E021 smoothed-prior bug convicted unseen classes to > 0.50!
            self.assertGreater(mon_leg.eta[0][k], 0.50)
            self.assertGreater(mon_leg.h[0][k], 1.0)

        # Meanwhile observed class 1 IS rightly convicted in both, and class 0 is rightly credited!
        self.assertGreater(mon_rob.eta[0][1], 0.55)
        self.assertLess(mon_rob.eta[0][0], 0.05)

        # Also check exact outlier protection on Chief H2 under overconfident AI tail blunders
        mon_h2_rob = Tier3ExactOutlierMonitor(3, 6, mode=MON_MODE_E022_ROB)
        mon_h2_leg = Tier3ExactOutlierMonitor(3, 6, mode=MON_MODE_E020_HP)
        for _ in range(p22.MON_MIN_AUT + 10):
            mon_h2_rob.observe_reality(1)
            mon_h2_leg.observe_reality(1)
        # 24 confident agreements across all 6 classes + 2 overconfident AI tail blunders
        for i in range(24):
            k = i % 6
            p_vec = [0.02] * 6
            p_vec[k] = 0.90
            mon_h2_rob.update(2, p_vec, k)
            mon_h2_leg.update(2, p_vec, k)
        for _ in range(2):
            mon_h2_rob.update(2, [0.85, 0.03, 0.03, 0.03, 0.03, 0.03], 5)
            mon_h2_leg.update(2, [0.85, 0.03, 0.03, 0.03, 0.03, 0.03], 5)
        eb2_rob, _ = mon_h2_rob.eb_eta_and_h(2)
        eb2_leg, _ = mon_h2_leg.eb_eta_and_h(2)
        self.assertLess(sum(eb2_rob) / 6.0, p22.C3_MAX_CHIEF_ETA_HAT)
        self.assertLess(sum(eb2_rob) / 6.0, sum(eb2_leg) / 6.0)

    def test_state_cap_exact_8087B_and_midflight_roundtrip(self) -> None:
        sel = _dummy_selection()
        max_b = 0
        for spec in p22.DATASETS:
            for m_name in p22.MODEL_NAMES:
                m = build_e022_model(m_name, spec.name, spec.n_classes, spec.d_raw, sel)
                sz = m.state_size_bytes()
                self.assertLessEqual(sz, p22.STATE_CAP_BYTES, f"{m_name}/{spec.name} {sz}B > 8192B")
                max_b = max(max_b, sz)
        # Primary honeypot-free candidate is -3 B smaller than E020/E021 (8087 B vs 8090 B)!
        m_cand = build_e022_model("gated_tier3_rob_pi", "rialto", 10, 27, sel)
        m_e20 = build_e022_model("e020_uncond_hp_tier3", "rialto", 10, 27, sel)
        self.assertEqual(m_cand.state_size_bytes(), 8087)
        self.assertEqual(m_e20.state_size_bytes(), 8090)
        self.assertEqual(max_b, 8090)

        stream = _synth_stream(140, 10, 27, seed=42, discrete_frac=0.3)
        for cls_name in (
            "lin_tier3_rob_pi",
            "nl_tier3_rob_shared",
            "gated_off",
            "e020_uncond_hp_tier3",
            "e021_cond_hp_tier3",
            "gated_legacy_pa_nohp",
            "gated_rob_uncond_hp",
            "gated_tier3_rob_pi",
            "periodic_25_rr",
        ):
            m1 = build_e022_model(cls_name, "rialto", 10, 27, sel)
            m2 = build_e022_model(cls_name, "rialto", 10, 27, sel)
            tokens = list(p22.TOKEN_INIT)
            pend = []
            for t in range(95):
                x, y = stream[t]
                while pend and pend[0][0] <= t:
                    _, xo, yto = pend.pop(0)
                    m1.observe_delayed_human(xo, yto)
                for k in range(3):
                    tokens[k] = min(p22.TOKEN_CAP[k], tokens[k] + p22.BUDGET_PER_HUMAN[k])
                yh = [p22.sample_tier3_label("rialto", "sandbox", t, k, y, 10)[0] for k in range(3)]
                dec, _, _, _, tokens = m1.decide_and_update(x, tokens, y, yh)
                if dec < 0:
                    dm = p22.defer_expert_index(dec)
                    pend.append((t + p22.HUMAN_DELAY, x, yh[dm]))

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
                    t1[k] = min(p22.TOKEN_CAP[k], t1[k] + p22.BUDGET_PER_HUMAN[k])
                    t2[k] = min(p22.TOKEN_CAP[k], t2[k] + p22.BUDGET_PER_HUMAN[k])
                yh = [p22.sample_tier3_label("rialto", "sandbox", t, k, y, 10)[0] for k in range(3)]
                d1, a1, pc1, w1, t1 = m1.decide_and_update(x, t1, y, yh)
                d2, a2, pc2, w2, t2 = m2.decide_and_update(x, t2, y, yh)
                self.assertEqual(
                    (d1, a1, w1, t1, m1.hp_cd, m1.last_was_honeypot),
                    (d2, a2, w2, t2, m2.hp_cd, m2.last_was_honeypot),
                )
                self.assertEqual(pc1, pc2)
                if d1 < 0:
                    dm = p22.defer_expert_index(d1)
                    p1.append((t + p22.HUMAN_DELAY, x, yh[dm]))
                    p2.append((t + p22.HUMAN_DELAY, x, yh[dm]))

    def test_negative_state_validation(self) -> None:
        # 1. Honeypot-free primary model (`hp_mode="none"`, 0 hp_cd bytes)
        m = GatedTier3RobL2D(6, 12)
        blob = bytearray(m.serialize_state())

        with self.assertRaises(ValueError):
            m.restore_state(bytes(blob[:-1]))
        # Bad magic
        bad = bytearray(blob)
        bad[0:2] = b"GL"
        with self.assertRaises(ValueError):
            m.restore_state(bytes(bad))
        # Bad version
        bad = bytearray(blob)
        bad[2] = 99
        with self.assertRaises(ValueError):
            m.restore_state(bytes(bad))
        # Bad model type
        bad = bytearray(blob)
        bad[3] = 1
        with self.assertRaises(ValueError):
            m.restore_state(bytes(bad))
        # Reserved rr_byte bit 0x40
        bad = bytearray(blob)
        bad[10] |= 0x40
        with self.assertRaises(ValueError):
            m.restore_state(bytes(bad))
        # Incompatible hp_mode code in rr_byte
        bad = bytearray(blob)
        bad[10] = (bad[10] & ~0x30) | (2 << 4)
        with self.assertRaises(ValueError):
            m.restore_state(bytes(bad))
        # NaN in lam_dual[0] (starts right after 23-byte header)
        bad = bytearray(blob)
        bad[23:27] = struct.pack("<f", math.nan)
        with self.assertRaises(ValueError):
            m.restore_state(bytes(bad))
        # Negative lam_dual[0]
        bad = bytearray(blob)
        bad[23:27] = struct.pack("<f", -1.0)
        with self.assertRaises(ValueError):
            m.restore_state(bytes(bad))

        # 2. Honeypot comparison model (`hp_mode="cond_e021"`, max hp_cd = 120)
        m_hp = GatedTier3RobL2D(6, 12, use_ent=False, hp_mode=HP_MODE_COND_E021)
        b_hp = bytearray(m_hp.serialize_state())
        b_hp[-1] = 200  # > HP_PERIOD_E021 = 120
        with self.assertRaises(ValueError):
            m_hp.restore_state(bytes(b_hp))

        # 3. SingleTier3RobL2D bad magic & bad hp_mode
        s = SingleTier3RobL2D(6, 12)
        sb = bytearray(s.serialize_state())
        sb[0:2] = b"XX"
        with self.assertRaises(ValueError):
            s.restore_state(bytes(sb))

    def test_causal_non_leakage(self) -> None:
        stream_a = _synth_stream(120, 6, 12, seed=7)
        stream_b = stream_a[:60] + _synth_stream(60, 6, 12, seed=99)

        m_a = GatedTier3RobL2D(6, 12)
        m_b = GatedTier3RobL2D(6, 12)
        t_a, t_b = list(p22.TOKEN_INIT), list(p22.TOKEN_INIT)
        p_a, p_b = [], []

        for t in range(60):
            xa, ya = stream_a[t]
            xb, yb = stream_b[t]
            while p_a and p_a[0][0] <= t:
                _, xo, yto = p_a.pop(0)
                m_a.observe_delayed_human(xo, yto)
            while p_b and p_b[0][0] <= t:
                _, xo, yto = p_b.pop(0)
                m_b.observe_delayed_human(xo, yto)
            for k in range(3):
                t_a[k] = min(p22.TOKEN_CAP[k], t_a[k] + p22.BUDGET_PER_HUMAN[k])
                t_b[k] = min(p22.TOKEN_CAP[k], t_b[k] + p22.BUDGET_PER_HUMAN[k])

            # Read-only decide() must not mutate serialized state
            before = m_a.serialize_state()
            dec_ro = m_a.decide(xa, t_a)
            self.assertEqual(m_a.serialize_state(), before)

            yha = [p22.sample_tier3_label("insects", "sandbox", t, k, ya, 6)[0] for k in range(3)]
            yhb = [p22.sample_tier3_label("insects", "sandbox", t, k, yb, 6)[0] for k in range(3)]
            da, aa, pca, wa, t_a = m_a.decide_and_update(xa, t_a, ya, yha)
            db, ab, pcb, wb, t_b = m_b.decide_and_update(xb, t_b, yb, yhb)
            self.assertEqual((da, aa, wa), dec_ro[:2] + (dec_ro[3],))
            self.assertEqual((da, aa, wa, t_a), (db, ab, wb, t_b))
            self.assertEqual(pca, pcb)
            if da < 0:
                dm = p22.defer_expert_index(da)
                p_a.append((t + p22.HUMAN_DELAY, xa, yha[dm]))
                p_b.append((t + p22.HUMAN_DELAY, xb, yhb[dm]))

    def test_gated_off_bit_exact_equivalence(self) -> None:
        for spec in p22.DATASETS:
            rows = get_e013_split(load_e013_dataset(spec.name), spec.name, "sandbox")[:200]
            g_off = GatedTier3RobL2D(
                spec.n_classes, spec.d_raw, gate_enabled=False,
                lr_lin=p22.MB_LR_LIN_FAST, gamma_lf=p22.MB_GAMMA_LIN_FAST, eta_i=0.014,
            )
            s_lin = SingleTier3RobL2D(
                spec.n_classes, spec.d_raw, use_nl=False,
                lr=p22.MB_LR_LIN_FAST, gamma=p22.MB_GAMMA_LIN_FAST,
                lam0=1.0, dim_scaled=True, eta_i=0.014,
            )
            t1, t2 = list(p22.TOKEN_INIT), list(p22.TOKEN_INIT)
            p1, p2 = [], []
            for idx, (x, y) in enumerate(rows):
                while p1 and p1[0][0] <= idx:
                    _, xo, yto = p1.pop(0)
                    g_off.observe_delayed_human(xo, yto)
                while p2 and p2[0][0] <= idx:
                    _, xo, yto = p2.pop(0)
                    s_lin.observe_delayed_human(xo, yto)
                for m in range(3):
                    t1[m] = min(p22.TOKEN_CAP[m], t1[m] + p22.BUDGET_PER_HUMAN[m])
                    t2[m] = min(p22.TOKEN_CAP[m], t2[m] + p22.BUDGET_PER_HUMAN[m])
                yh = [p22.sample_tier3_label(spec.name, "sandbox", idx, m, y, spec.n_classes)[0] for m in range(3)]
                d1, a1, pc1, w1, t1 = g_off.decide_and_update(x, t1, y, yh)
                d2, a2, pc2, w2, t2 = s_lin.decide_and_update(x, t2, y, yh)
                self.assertEqual((d1, a1, w1, t1), (d2, a2, w2, t2))
                self.assertEqual(pc1, pc2)
                if d1 < 0:
                    dm = p22.defer_expert_index(d1)
                    p1.append((idx + p22.HUMAN_DELAY, x, yh[dm]))
                    p2.append((idx + p22.HUMAN_DELAY, x, yh[dm]))

    def test_zero_ulp_continuous_preservation(self) -> None:
        for ds_name in ("insects", "gasdrift"):
            spec = p22.DATASET_MAP[ds_name]
            rows = get_e013_split(load_e013_dataset(ds_name), ds_name, "sandbox")[:250]
            m_full = GatedTier3RobL2D(spec.n_classes, spec.d_raw, use_ent=True)
            m_noent = GatedTier3RobL2D(spec.n_classes, spec.d_raw, use_ent=False)
            c_full = run_e022_stream_cost(m_full, rows, ds_name, "sandbox", spec.n_classes)
            c_noent = run_e022_stream_cost(m_noent, rows, ds_name, "sandbox", spec.n_classes)
            self.assertEqual(c_full, c_noent)

    def test_honeypot_free_candidate_fires_zero_honeypots(self) -> None:
        spec = p22.DATASET_MAP["insects"]
        rows = get_e013_split(load_e013_dataset("insects"), "insects", "sandbox")[:600]
        sel = _dummy_selection()
        m_cand = build_e022_model("gated_tier3_rob_pi", "insects", spec.n_classes, spec.d_raw, sel)
        blks = run_e022_blocks(m_cand, rows, "insects", "sandbox", spec.n_classes, 200, 0, "gated_tier3_rob_pi")
        self.assertEqual(sum(r["n_hp_h01"] + r["n_hp_h2"] for r in blks), 0)

    def test_end_to_end_sandbox_slices_and_zero_diff_csv_summary(self) -> None:
        sel = _dummy_selection()
        all_rows = []
        for spec in p22.DATASETS:
            rows = get_e013_split(load_e013_dataset(spec.name), spec.name, "sandbox")[:200]
            for m_name in p22.MODEL_NAMES:
                m = build_e022_model(m_name, spec.name, spec.n_classes, spec.d_raw, sel)
                all_rows.extend(run_e022_blocks(m, rows, spec.name, "sandbox", spec.n_classes, 100, 0, m_name))
        csv_txt = format_runs_csv(all_rows)
        parsed = parse_runs_csv(csv_txt)
        self.assertEqual(len(parsed), 4 * 2 * len(p22.MODEL_NAMES))
        s1, v1 = build_summary(parsed, sel)
        s2, v2 = build_summary(parse_runs_csv(format_runs_csv(parsed)), sel)
        self.assertEqual(s1, s2)
        self.assertEqual(v1, v2)
        self.assertIn("OVERALL VERDICT:", s1)


if __name__ == "__main__":
    unittest.main()
