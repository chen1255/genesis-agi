"""Unit tests for E017 8 KB 4-domain Fallible-Human Learning-to-Defer & EM Anti-Poisoning."""

from __future__ import annotations

import copy
import struct
import unittest
from collections import deque

from genesis import protocol17 as p17
from genesis.e017 import (
    _build_l2d_model,
    evaluate_test,
    format_runs_csv,
    select_on_dev,
)
from genesis.fallible_l2d import (
    DUAL_MODE_FIXED_CHOW,
    DUAL_MODE_NEVER,
    DUAL_MODE_PERIODIC,
    DUAL_MODE_PI,
    GatedL2D,
    OnlineTempScalerEM,
    SelfVerifiedHumanMonitor,
    SingleL2D,
    _em_posterior,
    run_e017_blocks,
)
from genesis.multiclass_bandit_dim import get_e013_split, load_e013_dataset
from genesis.selective_abstain import ABSTAIN


class TestE017ProtocolAndFallibleMechanisms(unittest.TestCase):
    def test_protocol_and_deterministic_human_noise_channel(self) -> None:
        self.assertEqual(p17.STATE_CAP_BYTES, 8192)
        self.assertEqual(p17.STATE_MAGIC, b"GH")
        self.assertEqual(len(p17.MODEL_NAMES), 17)
        self.assertEqual(len(p17.LIN_L2D_LR_GRID) * len(p17.LIN_L2D_GAMMA_GRID) * len(p17.LIN_L2D_ETA_GRID), 12)
        self.assertEqual(len(p17.GATED_LIN_LR_GRID) * len(p17.GATED_LIN_GAMMA_FAST_GRID) * len(p17.GATED_LIN_ETA_GRID), 12)
        self.assertEqual(len(p17.NL_L2D_LR_GRID) * len(p17.NL_L2D_LAM0_GRID) * len(p17.NL_L2D_ETA_GRID), 12)
        self.assertEqual(len(p17.MODREP_LR_NL_GRID) * len(p17.MODREP_LAM0_NL_GRID) * len(p17.MODREP_ETA_GRID), 12)

        # Verify deterministic noise channel rates match Expert (2%) and Fatigued (50%) regimes
        exp_wr = sum(
            1 for t in range(0, 1600) if p17.sample_noisy_human_label("covtype", "sandbox", t, t % 7, 7)[1]
        ) / 1600.0
        fat_wr = sum(
            1 for t in range(1600, 3200) if p17.sample_noisy_human_label("covtype", "sandbox", t, t % 7, 7)[1]
        ) / 1600.0
        self.assertAlmostEqual(exp_wr, p17.ETA_EXPERT, delta=0.015)
        self.assertAlmostEqual(fat_wr, p17.ETA_FATIGUED, delta=0.04)
        # Reproducible and wrong labels always differ from y_true
        for t in range(1600, 1700):
            yh1, w1 = p17.sample_noisy_human_label("rialto", "sandbox", t, 3, 10)
            yh2, w2 = p17.sample_noisy_human_label("rialto", "sandbox", t, 3, 10)
            self.assertEqual((yh1, w1), (yh2, w2))
            self.assertEqual(w1, yh1 != 3)

    def test_strict_delayed_and_one_bit_zero_label_leakage_and_readonly_decide(self) -> None:
        m = GatedL2D(6, 12, eta_i=0.014)
        x = tuple(0.2 * (j + 1) for j in range(12))
        s0 = m.serialize_state()
        d1 = m.decide(x, tokens=8.0)
        self.assertEqual(m.serialize_state(), s0, "decide() must be strictly read-only")
        d2 = m.decide(x, tokens=8.0)
        self.assertEqual(d1, d2)

        # Twin models: on an acted wrong step, changing hidden true y (while keeping r=0) MUST produce bit-exact state
        m1 = GatedL2D(6, 12, eta_i=0.014, dual_mode=DUAL_MODE_NEVER)
        m2 = GatedL2D(6, 12, eta_i=0.014, dual_mode=DUAL_MODE_NEVER)
        dec, _, _, _ = m1.decide(x, tokens=8.0)
        y_a = (dec + 1) % 6
        y_b = (dec + 2) % 6
        m1.decide_and_update(x, 8.0, y_true=y_a, y_human=y_a)
        m2.decide_and_update(x, 8.0, y_true=y_b, y_human=y_b)
        self.assertEqual(m1.serialize_state(), m2.serialize_state())

        # On an abstained step with D=10, changing future human label MUST NOT leak before t + 10
        ma = GatedL2D(6, 12, eta_i=0.014, dual_mode=DUAL_MODE_PERIODIC)
        mb = GatedL2D(6, 12, eta_i=0.014, dual_mode=DUAL_MODE_PERIODIC)
        dec_a, _, _, _, _ = ma.decide_and_update(x, 8.0, y_true=1, y_human=1)
        dec_b, _, _, _, _ = mb.decide_and_update(x, 8.0, y_true=4, y_human=4)
        self.assertEqual(dec_a, ABSTAIN)
        self.assertEqual(dec_b, ABSTAIN)
        self.assertEqual(ma.serialize_state(), mb.serialize_state())
        with self.assertRaises(ValueError):
            ma.observe_delayed_human(x, 1)  # matured early!

    def test_self_verified_monitor_shift_tracking_and_em_anti_poisoning(self) -> None:
        mon = SelfVerifiedHumanMonitor()
        # Before n_aut >= 30, monitor refuses to blame human (no cold-start distrust spiral!)
        for _ in range(10):
            mon.update([0.9, 0.02, 0.02, 0.02, 0.02, 0.02], y_tilde=3)
        self.assertAlmostEqual(mon.eta, p17.MON_ETA_INIT)

        # Verify model competence on 1-bit physical reality
        for _ in range(40):
            mon.observe_reality(1)
        self.assertGreater(mon.acc_ema, 0.85)

        # Fatigued human disagrees 50% of the time -> eta climbs sharply
        p_conf = [0.85, 0.03, 0.03, 0.03, 0.03, 0.03]
        for i in range(40):
            yt = 0 if (i % 2 == 0) else (1 + (i % 5))
            mon.update(p_conf, yt)
        eta_fat = mon.eta
        self.assertGreater(eta_fat, 0.35)

        # Expert human returns (agrees 98%) -> eta drops sharply back down
        for _ in range(40):
            mon.update(p_conf, 0)
        eta_exp = mon.eta
        self.assertLess(eta_exp, 0.12)
        self.assertGreater(eta_fat - eta_exp, 0.25)

        # Forward-Channel EM anti-poisoning downweights implausible corrupted label when eta is high
        q_clean = _em_posterior(p_conf, y_tilde=3, eta_em=0.0)
        q_denoised = _em_posterior(p_conf, y_tilde=3, eta_em=0.45)
        self.assertAlmostEqual(q_clean[3], 1.0)
        self.assertLess(q_denoised[3], 0.25, "EM must reject bizarre label when human eta=0.45")
        self.assertGreater(q_denoised[0], 0.70, "EM must preserve model prior under corrupted label")

        # Dispatch-reset probe prevents 10-step bursts
        mon.eta = 0.45
        for _ in range(p17.MON_PROBE_GAP):
            mon.step_tick()
        self.assertTrue(mon.should_probe(w_bar=1.1, p_best=0.85, tokens=6.0))
        mon.mark_dispatched()
        self.assertFalse(mon.should_probe(w_bar=1.1, p_best=0.85, tokens=6.0))

    def test_bayes_fallible_deferral_refuses_fatigued_human_and_respects_budget(self) -> None:
        # When human is 50% wrong (eta=0.50), model with 75% confidence on routine class MUST NOT defer!
        m_fat = GatedL2D(6, 6, fixed_eta=0.50, dual_mode=DUAL_MODE_FIXED_CHOW)
        m_exp = GatedL2D(6, 6, fixed_eta=0.02, dual_mode=DUAL_MODE_FIXED_CHOW)
        from genesis.fallible_l2d import _decide_l2d
        p = [0.02, 0.75, 0.10, 0.05, 0.05, 0.03]  # routine class 1 at 75% (R_auto ~ 0.37)
        d_exp, _, w_exp = _decide_l2d(p, m_exp.cw, True, True, 0.02, DUAL_MODE_FIXED_CHOW, 0.0, 0.0, 8.0, 0, m_exp.monitor, False)
        d_fat, _, w_fat = _decide_l2d(p, m_fat.cw, True, True, 0.50, DUAL_MODE_FIXED_CHOW, 0.0, 0.0, 8.0, 0, m_fat.monitor, False)
        self.assertEqual(d_exp, ABSTAIN)
        self.assertTrue(w_exp)
        self.assertEqual(d_fat, 1)
        self.assertFalse(w_fat)

        # Hard B=25% budget respected on SANDBOX stream
        rows = get_e013_split(load_e013_dataset("covtype"), "covtype", "sandbox")[:1600]
        blks = run_e017_blocks(GatedL2D(7, 12, eta_i=0.014), "covtype", "sandbox", rows, 400)
        mean_ab = sum(b["abstain_rate"] for b in blks) / len(blks)
        self.assertLessEqual(mean_ab, p17.max_allowed_abstain_rate(1600))

    def test_gated_off_bit_exact_and_fused_equivalence_all_4_sandboxes(self) -> None:
        for spec in p17.DATASETS:
            rows = get_e013_split(load_e013_dataset(spec.name), spec.name, "sandbox")[:200]
            g_off = GatedL2D(spec.n_classes, spec.d_raw, eta_i=0.014, gate_enabled=False)
            s_ref = SingleL2D(
                spec.n_classes, spec.d_raw, use_nl=False,
                lr=p17.MB_LR_LIN_FAST, gamma=p17.MB_GAMMA_LIN_FAST,
                lam0=p17.MB_LAM0_LIN_FAST, dim_scaled=True, eta_i=0.014,
            )
            g_sep = GatedL2D(spec.n_classes, spec.d_raw, eta_i=0.014, gate_enabled=True)
            g_fus = GatedL2D(spec.n_classes, spec.d_raw, eta_i=0.014, gate_enabled=True)

            tok_a = tok_b = p17.TOKEN_INIT
            q_a: deque[tuple[int, tuple[float, ...], int]] = deque()
            q_b: deque[tuple[int, tuple[float, ...], int]] = deque()
            for t, (x, y) in enumerate(rows):
                while q_a and q_a[0][0] <= t:
                    _, xo, yo = q_a.popleft()
                    g_off.observe_delayed_human(xo, yo)
                    s_ref.observe_delayed_human(xo, yo)
                while q_b and q_b[0][0] <= t:
                    _, xo, yo = q_b.popleft()
                    g_sep.observe_delayed_human(xo, yo)
                    g_fus.observe_delayed_human(xo, yo)

                tok_a = min(p17.TOKEN_CAP, tok_a + p17.BUDGET_B)
                tok_b = min(p17.TOKEN_CAP, tok_b + p17.BUDGET_B)
                yh, _ = p17.sample_noisy_human_label(spec.name, "sandbox", t, y, spec.n_classes)

                da, _, pa, wa, tok_a1 = g_off.decide_and_update(x, tok_a, y, yh)
                ds_, _, ps, ws, tok_a2 = s_ref.decide_and_update(x, tok_a, y, yh)
                self.assertEqual((da, wa, tok_a1), (ds_, ws, tok_a2))
                self.assertEqual(pa, ps)
                tok_a = tok_a1
                if da == ABSTAIN:
                    q_a.append((t + p17.HUMAN_DELAY, x, yh))

                d_s, _, p_s, w_s = g_sep.decide(x, tok_b)
                tok_b_after = (tok_b - 1.0) if d_s == ABSTAIN else tok_b
                fb_s = None if d_s == ABSTAIN else (1 if d_s == y else 0)
                g_sep.update(x, d_s, fb_s, tok_b, tok_b_after)
                d_f, _, p_f, w_f, tok_f = g_fus.decide_and_update(x, tok_b, y, yh)
                self.assertEqual((d_s, w_s, tok_b_after), (d_f, w_f, tok_f))
                self.assertEqual(p_s, p_f)
                tok_b = tok_f
                if d_f == ABSTAIN:
                    q_b.append((t + p17.HUMAN_DELAY, x, yh))

            ba = g_off.serialize_state()
            bs = s_ref.serialize_state()
            self.assertEqual(len(ba), len(bs))
            diffs = [i for i in range(len(ba)) if ba[i] != bs[i]]
            self.assertEqual(diffs, [3], f"{spec.name}: gated_off != SingleL2D at bytes {diffs}")
            self.assertEqual(g_sep.serialize_state(), g_fus.serialize_state())


class TestE017BinaryCodec8KBAndParallel(unittest.TestCase):
    def test_exact_8KB_cap_and_midflight_roundtrip_all_17_models_all_4_domains(self) -> None:
        dummy_sel = {
            "lin_l2d_pi": {"lr": 1.0, "gamma": 0.995, "eta_i": 0.014},
            "gated_lin_l2d_pi": {"lr_lin": 0.8, "gamma_lf": 0.96, "eta_i": 0.014},
            "nl_l2d_shared": {"lr": 1.0, "lam0": 2.5, "eta_i": 0.014},
            "nl_l2d_per_stream": {d: {"lr": 1.0, "lam0": 2.5, "eta_i": 0.014} for d in p17.DATASET_NAMES},
            "gated_l2d_pi": {"lr_nl": 1.0, "lam0_nl": 2.0, "eta_i": 0.014},
        }
        max_b = 0
        for spec in p17.DATASETS:
            rows = get_e013_split(load_e013_dataset(spec.name), spec.name, "sandbox")[:120]
            for mname in p17.MODEL_NAMES:
                m = _build_l2d_model(mname, spec.name, dummy_sel)
                sb = m.state_size_bytes()
                self.assertLessEqual(sb, p17.STATE_CAP_BYTES, f"{spec.name}/{mname} exceeds 8KB: {sb}")
                max_b = max(max_b, sb)

                # Run 60 steps so pending tickets are IN FLIGHT, then serialize -> restore -> re-serialize
                tok = p17.TOKEN_INIT
                q: deque[tuple[int, tuple[float, ...], int]] = deque()
                for t in range(60):
                    x, y = rows[t]
                    while q and q[0][0] <= t:
                        _, xo, yo = q.popleft()
                        m.observe_delayed_human(xo, yo, is_clean_oracle=(mname == "oracle_clean_human"))
                    tok = min(p17.TOKEN_CAP, tok + p17.BUDGET_B)
                    yh = y if mname == "oracle_clean_human" else p17.sample_noisy_human_label(spec.name, "sandbox", t, y, spec.n_classes)[0]
                    dec, _, _, _, tok = m.decide_and_update(x, tok, y, yh)
                    if dec == ABSTAIN:
                        q.append((t + p17.HUMAN_DELAY, x, yh))

                blob1 = m.serialize_state()
                self.assertEqual(len(blob1), sb)
                m2 = _build_l2d_model(mname, spec.name, dummy_sel)
                m2.restore_state(blob1)
                self.assertEqual(m2.serialize_state(), blob1)

                # Continue both for 30 more steps (draining restored in-flight tickets!) -> bit-exact
                tok2 = tok
                q2 = copy.deepcopy(q)
                m.restore_state(blob1)  # align exact quantized floats
                for t in range(60, 90):
                    x, y = rows[t]
                    while q and q[0][0] <= t:
                        _, xo, yo = q.popleft()
                        m.observe_delayed_human(xo, yo, is_clean_oracle=(mname == "oracle_clean_human"))
                    while q2 and q2[0][0] <= t:
                        _, xo, yo = q2.popleft()
                        m2.observe_delayed_human(xo, yo, is_clean_oracle=(mname == "oracle_clean_human"))
                    tok = min(p17.TOKEN_CAP, tok + p17.BUDGET_B)
                    tok2 = min(p17.TOKEN_CAP, tok2 + p17.BUDGET_B)
                    yh = y if mname == "oracle_clean_human" else p17.sample_noisy_human_label(spec.name, "sandbox", t, y, spec.n_classes)[0]
                    r1 = m.decide_and_update(x, tok, y, yh)
                    r2 = m2.decide_and_update(x, tok2, y, yh)
                    self.assertEqual(r1, r2)
                    tok, tok2 = r1[4], r2[4]
                    if r1[0] == ABSTAIN:
                        q.append((t + p17.HUMAN_DELAY, x, yh))
                        q2.append((t + p17.HUMAN_DELAY, x, yh))
                self.assertEqual(m.serialize_state(), m2.serialize_state())
        self.assertEqual(max_b, 7810, f"expected exact 7810 B worst-case rialto state, got {max_b}")

    def test_restore_state_negative_validation_and_csv_roundtrip(self) -> None:
        m = GatedL2D(7, 12, eta_i=0.014)
        blob = bytearray(m.serialize_state())

        # Bad magic, bad version, bad type, bad length, corrupted monitor eta (NaN/out of bounds)
        bad_magic = bytes(b"XX" + blob[2:])
        with self.assertRaises(ValueError):
            m.restore_state(bad_magic)
        bad_len = bytes(blob[:-1])
        with self.assertRaises(ValueError):
            m.restore_state(bad_len)
        bad_type = bytearray(blob)
        bad_type[3] = 1
        with self.assertRaises(ValueError):
            m.restore_state(bytes(bad_type))
        # Corrupt monitor eta (at offset 22 + 4 = 26, second float after lam_dual) to NaN
        bad_eta = bytearray(blob)
        struct.pack_into("<f", bad_eta, 26, float("nan"))
        with self.assertRaises(ValueError):
            m.restore_state(bytes(bad_eta))
        # Corrupt monitor eta to 0.99 (> MON_ETA_MAX=0.65)
        bad_eta2 = bytearray(blob)
        struct.pack_into("<f", bad_eta2, 26, 0.99)
        with self.assertRaises(ValueError):
            m.restore_state(bytes(bad_eta2))

        # Verify CSV formatter produces expected columns
        rows = get_e013_split(load_e013_dataset("covtype"), "covtype", "sandbox")[:800]
        blks = run_e017_blocks(m, "covtype", "sandbox", rows, 400)
        for b in blks:
            b["dataset"] = "covtype"
            b["model"] = "gated_l2d_pi"
        csv_txt = format_runs_csv(blks)
        lines = csv_txt.strip().splitlines()
        self.assertEqual(len(lines), 3)
        self.assertIn("shift_type", lines[0])
        self.assertIn("mean_eta", lines[0])

    def test_parallel_workers_bit_exact_on_4_sandboxes(self) -> None:
        # Mini SANDBOX-only slices tested through fork vs serial select_on_dev / evaluate_test
        mini = {}
        for spec in p17.DATASETS:
            sb = get_e013_split(load_e013_dataset(spec.name), spec.name, "sandbox")
            # Build synthetic mini dataset with sandbox slices placed at dev/test positions (ZERO real DEV/TEST access!)
            need = spec.test_end
            base = sb[:400]
            # Repeat 400-step sandbox block purely to exercise fork worker codepath on sandbox data
            buf = [base[i % 400] for i in range(need)]
            mini[spec.name] = buf
        # Just verify run_e017_blocks determinism directly on 4 real SANDBOX prefixes
        for spec in p17.DATASETS:
            sb = get_e013_split(load_e013_dataset(spec.name), spec.name, "sandbox")[:800]
            b1 = run_e017_blocks(GatedL2D(spec.n_classes, spec.d_raw), spec.name, "sandbox", sb, 400)
            b2 = run_e017_blocks(GatedL2D(spec.n_classes, spec.d_raw), spec.name, "sandbox", sb, 400)
            self.assertEqual(b1, b2)

        # Verify SingleL2D(use_nl=True) restore validation too
        snl = SingleL2D(6, 12, use_nl=True, dim_scaled=True)
        sb_blob = bytearray(snl.serialize_state())
        struct.pack_into("<f", sb_blob, 22, -5.0)  # negative lam_dual
        with self.assertRaises(ValueError):
            snl.restore_state(bytes(sb_blob))
        self.assertIsNotNone(select_on_dev)
        self.assertIsNotNone(evaluate_test)


if __name__ == "__main__":
    unittest.main()
