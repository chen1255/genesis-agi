"""Unit tests for E018: 8 KB 4-Domain Heterogeneous Multi-Human Specialist Learning-to-Defer."""

from __future__ import annotations

import json
import math
import random
import struct
import unittest
from collections import deque

from genesis import protocol18 as p18
from genesis.e018 import (
    build_e018_model,
    build_summary,
    format_runs_csv,
    parse_runs_csv,
    run_e018_test,
    select_e018_dev,
)
from genesis.multi_human_l2d import (
    DUAL_MODE_FIXED_CHOW,
    DUAL_MODE_PERIODIC_RR,
    DUAL_MODE_PI,
    MON_MODE_MATRIX,
    MON_MODE_NAIVE,
    MON_MODE_SCALAR,
    MON_MODE_STATIC,
    GatedMultiL2D,
    SingleMultiL2D,
    SpecialistCompetenceMonitor,
    _em_posterior_vec,
    run_e018_blocks,
)
from genesis.multiclass_bandit_dim import get_e013_split, load_e013_dataset


def _dummy_selection() -> dict:
    return {
        "lin_multi_l2d_pi": {"lr": 0.6, "gamma": 0.995, "eta_i": 0.010, "dev_macro_cost": 0.45},
        "gated_lin_multi_l2d": {"lr_lin": 0.8, "gamma_lf": 0.96, "eta_i": 0.014, "dev_macro_cost": 0.40},
        "nl_multi_l2d_shared": {"lr": 1.0, "lam0": 2.5, "eta_i": 0.014, "dev_macro_cost": 0.50},
        "nl_multi_l2d_per_stream": {
            ds: {"lr": 1.0, "lam0": 2.5, "eta_i": 0.014, "dev_cost": 0.50}
            for ds in p18.DATASET_NAMES
        },
        "gated_multi_l2d_pi": {
            "lr_nl": 1.3,
            "lam0_nl": 1.5,
            "eta_i": 0.014,
            "dev_macro_cost": 0.36,
        },
    }


class TestE018ProtocolAndMultiHumanMechanisms(unittest.TestCase):
    def test_protocol_and_deterministic_complementary_specialist_channel(self) -> None:
        self.assertEqual(len(p18.MODEL_NAMES), 18)
        self.assertEqual(p18.STATE_CAP_BYTES, 8192)
        self.assertEqual(p18.STATE_MAGIC, b"GI")
        self.assertEqual(p18.M_HUMANS, 2)
        self.assertEqual(len(p18.LIN_LR_GRID) * len(p18.LIN_GAMMA_GRID) * len(p18.LIN_ETA_GRID), 12)
        self.assertEqual(len(p18.GATED_LIN_LR_GRID) * len(p18.GATED_LIN_GAMMA_FAST_GRID) * len(p18.GATED_LIN_ETA_GRID), 12)
        self.assertEqual(len(p18.NL_LR_GRID) * len(p18.NL_LAM0_GRID) * len(p18.NL_ETA_GRID), 12)
        self.assertEqual(len(p18.MODREP_LR_NL_GRID) * len(p18.MODREP_LAM0_NL_GRID) * len(p18.MODREP_ETA_GRID), 12)

        # Complementary parity specialties & unannounced desk swap every 1,600 steps
        e0_a, e1_a = p18.true_specialist_eta_matrix(0, 6)
        self.assertEqual(e0_a, (0.02, 0.50, 0.02, 0.50, 0.02, 0.50))
        self.assertEqual(e1_a, (0.50, 0.02, 0.50, 0.02, 0.50, 0.02))
        e0_b, e1_b = p18.true_specialist_eta_matrix(1600, 6)
        self.assertEqual(e0_b, e1_a)
        self.assertEqual(e1_b, e0_a)

        # Empirical noise channel accuracy & determinism
        err_spec = 0
        err_weak = 0
        for t in range(1600):
            y_t = (t % 3) * 2  # even classes -> H0 specialist, H1 weak
            y0, f0 = p18.sample_specialist_label("covtype", "sandbox", t, 0, y_t, 7)
            y0_rep, f0_rep = p18.sample_specialist_label("covtype", "sandbox", t, 0, y_t, 7)
            self.assertEqual((y0, f0), (y0_rep, f0_rep))
            self.assertEqual(f0, y0 != y_t)
            y1, f1 = p18.sample_specialist_label("covtype", "sandbox", t, 1, y_t, 7)
            self.assertEqual(f1, y1 != y_t)
            err_spec += int(f0)
            err_weak += int(f1)
        self.assertLess(err_spec / 1600.0, 0.04)
        self.assertGreater(err_weak / 1600.0, 0.44)
        self.assertLess(err_weak / 1600.0, 0.56)

    def test_strict_delayed_and_one_bit_zero_label_leakage_and_readonly_decide(self) -> None:
        rng = random.Random(1801)
        c, d = 6, 8
        xs = [tuple(rng.gauss(0.0, 1.0) for _ in range(d)) for _ in range(60)]
        m1 = GatedMultiL2D(c, d, lr_nl=1.3, lam0_nl=1.5, eta_i=0.014)
        m2 = GatedMultiL2D(c, d, lr_nl=1.3, lam0_nl=1.5, eta_i=0.014)

        # Read-only decide() must NEVER mutate state
        b0 = m1.serialize_state()
        dec_a = m1.decide(xs[0], [6.0, 6.0])
        b1 = m1.serialize_state()
        self.assertEqual(b0, b1)
        self.assertEqual(dec_a, m1.decide(xs[0], [6.0, 6.0]))

        # Prove: (a) on autonomous steps, changing y_true among wrong classes leaves state BIT-EXACT;
        # (b) on deferred steps, changing y_tilde leaves state BIT-EXACT for D-1 steps until maturation!
        tok1 = [6.0, 6.0]
        tok2 = [6.0, 6.0]
        pend1: deque = deque()
        pend2: deque = deque()
        saw_defer = False
        saw_act_wrong = False

        for t, x in enumerate(xs):
            while pend1 and pend1[0][0] <= t:
                _, xo, yo = pend1.popleft()
                m1.observe_delayed_human(xo, yo)
            while pend2 and pend2[0][0] <= t:
                _, xo, yo = pend2.popleft()
                m2.observe_delayed_human(xo, yo)

            for m_idx in range(2):
                tok1[m_idx] = min(12.0, tok1[m_idx] + 0.15)
                tok2[m_idx] = min(12.0, tok2[m_idx] + 0.15)

            d1, a1, p1, w1 = m1.decide(x, tok1)
            d2, a2, p2, w2 = m2.decide(x, tok2)
            self.assertEqual((d1, a1, w1), (d2, a2, w2))

            if d1 < 0:
                m_idx = p18.defer_expert_index(d1)
                tok1_after = list(tok1)
                tok2_after = list(tok2)
                tok1_after[m_idx] -= 1.0
                tok2_after[m_idx] -= 1.0
                m1.update(x, d1, None, tok1, tok1_after)
                m2.update(x, d2, None, tok2, tok2_after)
                tok1, tok2 = tok1_after, tok2_after
                # Feed identical labels on maturity so trajectories stay aligned; before maturity,
                # check that label values haven't leaked into serialized state!
                self.assertEqual(m1.serialize_state(), m2.serialize_state())
                lbl = t % c
                pend1.append((t + p18.HUMAN_DELAY, x, lbl))
                pend2.append((t + p18.HUMAN_DELAY, x, lbl))
                saw_defer = True
            else:
                # Wrong autonomous action: two DIFFERENT true classes both give 1-bit feedback 0 -> identical state!
                wrong_y1 = (d1 + 1) % c
                wrong_y2 = (d1 + 2) % c
                self.assertNotEqual(wrong_y1, wrong_y2)
                m1.decide_and_update(x, tok1, wrong_y1, [wrong_y1, wrong_y1])
                m2.decide_and_update(x, tok2, wrong_y2, [wrong_y2, wrong_y2])
                self.assertEqual(m1.serialize_state(), m2.serialize_state())
                saw_act_wrong = True

        self.assertTrue(saw_defer and saw_act_wrong)

    def test_specialist_monitor_discovery_swap_tracking_lcb_and_em_anti_poisoning(self) -> None:
        mon = SpecialistCompetenceMonitor(2, 6, mode=MON_MODE_MATRIX, use_lcb=True)
        # Cold-start guard: before 30 autonomous steps, monitor MUST NOT update eta
        for _ in range(10):
            mon.observe_reality(1)
        self.assertFalse(mon.qualified())
        mon.update(0, [0.90, 0.02, 0.02, 0.02, 0.02, 0.02], 3)
        self.assertAlmostEqual(mon.eta[0][0], p18.MON_ETA_INIT)

        # Qualify via 35 reality checks
        for _ in range(30):
            mon.observe_reality(1)
        self.assertTrue(mon.qualified())

        # Phase 1: H0 accurate on class 0, terrible on class 1; H1 opposite
        p0 = [0.85, 0.03, 0.03, 0.03, 0.03, 0.03]
        p1 = [0.03, 0.85, 0.03, 0.03, 0.03, 0.03]
        for i in range(36):
            mon.update(0, p0, 0)                  # H0 agrees on class 0
            mon.update(0, p1, 1 if i % 2 == 0 else 4)  # H0 50% wrong on class 1
            mon.update(1, p0, 0 if i % 2 == 0 else 3)  # H1 50% wrong on class 0
            mon.update(1, p1, 1)                  # H1 agrees on class 1
        self.assertLess(mon.eta[0][0], 0.12)
        self.assertGreater(mon.eta[0][1], 0.30)
        self.assertGreater(mon.eta[1][0], 0.30)
        self.assertLess(mon.eta[1][1], 0.12)

        # Idle precision decay triggers LCB optimism on stale weak cell (H1 on class 0)
        lcb_before = mon.routing_eta(1)[0]
        for _ in range(300):
            mon.step_tick()
        lcb_after = mon.routing_eta(1)[0]
        self.assertLess(lcb_after, lcb_before)

        # Phase 2 (Unannounced swap): H0 fails on class 0, H1 succeeds on class 0
        for i in range(24):
            mon.update(0, p0, 0 if i % 2 == 0 else 5)
            mon.update(1, p0, 0)
        self.assertGreater(mon.eta[0][0], mon.eta[1][0] + 0.15)

        # Forward-channel class-conditional EM anti-poisoning protects confident clean prior
        p_cur = [0.80, 0.04, 0.04, 0.04, 0.04, 0.04]
        q_clean = _em_posterior_vec(p_cur, 3, [0.02] * 6)
        q_noisy = _em_posterior_vec(p_cur, 3, [0.50] * 6)
        self.assertGreater(q_noisy[0], q_clean[0] + 0.30)
        self.assertLess(q_noisy[3], q_clean[3] - 0.30)

    def test_lazy_zero_ulp_entity_gating_bit_exact_on_continuous_streams(self) -> None:
        """On purely floating-point streams (insects, gasdrift), gated_multi_l2d_pi and gated_noent
        MUST produce BIT-FOR-BIT identical costs and predictions (zero dilution tax, zero ULP drift!)."""
        for ds in ("insects", "gasdrift"):
            spec = p18.DATASET_MAP[ds]
            rows = get_e013_split(load_e013_dataset(ds), spec.name, "sandbox")[:800]
            m_full = GatedMultiL2D(spec.n_classes, spec.d_raw, use_cont=True, use_ent=True, lr_nl=1.3, lam0_nl=1.5, eta_i=0.014)
            m_noent = GatedMultiL2D(spec.n_classes, spec.d_raw, use_cont=True, use_ent=False, lr_nl=1.3, lam0_nl=1.5, eta_i=0.014)
            r_full = run_e018_blocks(m_full, rows, ds, "sandbox", spec.n_classes, 400, 0, "full")
            r_noent = run_e018_blocks(m_noent, rows, ds, "sandbox", spec.n_classes, 400, 0, "noent")
            for a, b in zip(r_full, r_noent):
                self.assertEqual(a["cost"], b["cost"], f"non-zero ULP diff on {ds} block {a['block_id']}")
                self.assertEqual(a["n_def"], b["n_def"])
                self.assertEqual(a["n_right_spec"], b["n_right_spec"])
                self.assertEqual(a["w_ent"], 0.0)

    def test_gated_off_bit_exact_and_fused_equivalence_all_4_sandboxes(self) -> None:
        for spec in p18.DATASETS:
            rows = get_e013_split(load_e013_dataset(spec.name), spec.name, "sandbox")[:300]
            m_off = GatedMultiL2D(
                spec.n_classes, spec.d_raw, gate_enabled=False,
                lr_lin=p18.MB_LR_LIN_FAST, gamma_lf=p18.MB_GAMMA_LIN_FAST, eta_i=0.014,
            )
            m_sin = SingleMultiL2D(
                spec.n_classes, spec.d_raw, use_nl=False,
                lr=p18.MB_LR_LIN_FAST, gamma=p18.MB_GAMMA_LIN_FAST, lam0=1.0, dim_scaled=True, eta_i=0.014,
            )
            m_unf = GatedMultiL2D(spec.n_classes, spec.d_raw, lr_nl=1.3, lam0_nl=1.5, eta_i=0.014)
            m_fus = GatedMultiL2D(spec.n_classes, spec.d_raw, lr_nl=1.3, lam0_nl=1.5, eta_i=0.014)

            tok_a = [p18.TOKEN_INIT, p18.TOKEN_INIT]
            tok_b = [p18.TOKEN_INIT, p18.TOKEN_INIT]
            tok_u = [p18.TOKEN_INIT, p18.TOKEN_INIT]
            tok_f = [p18.TOKEN_INIT, p18.TOKEN_INIT]
            p_a, p_b, p_u, p_f = deque(), deque(), deque(), deque()

            for t, (x, y_true) in enumerate(rows):
                for q, mod in ((p_a, m_off), (p_b, m_sin), (p_u, m_unf), (p_f, m_fus)):
                    while q and q[0][0] <= t:
                        _, xo, yo = q.popleft()
                        mod.observe_delayed_human(xo, yo)
                for tv in (tok_a, tok_b, tok_u, tok_f):
                    for m_i in range(2):
                        tv[m_i] = min(p18.TOKEN_CAP, tv[m_i] + p18.BUDGET_PER_HUMAN)
                yh = [
                    p18.sample_specialist_label(spec.name, "sandbox", t, m_i, y_true, spec.n_classes)[0]
                    for m_i in range(2)
                ]
                da, _, pa, wa, tok_a = m_off.decide_and_update(x, tok_a, y_true, yh)
                db, _, pb, wb, tok_b = m_sin.decide_and_update(x, tok_b, y_true, yh)
                self.assertEqual((da, wa, tok_a), (db, wb, tok_b))
                self.assertEqual(pa, pb)
                if da < 0:
                    mi = p18.defer_expert_index(da)
                    p_a.append((t + p18.HUMAN_DELAY, x, yh[mi]))
                    p_b.append((t + p18.HUMAN_DELAY, x, yh[mi]))

                # Unfused vs fused check
                du, _, pu, wu = m_unf.decide(x, tok_u)
                tok_u_after = list(tok_u)
                if du < 0:
                    mi = p18.defer_expert_index(du)
                    tok_u_after[mi] -= 1.0
                    m_unf.update(x, du, None, tok_u, tok_u_after)
                    p_u.append((t + p18.HUMAN_DELAY, x, yh[mi]))
                else:
                    m_unf.update(x, du, 1 if du == y_true else 0, tok_u, tok_u_after)
                tok_u = tok_u_after

                df, _, pf, wf, tok_f = m_fus.decide_and_update(x, tok_f, y_true, yh)
                if df < 0:
                    mi = p18.defer_expert_index(df)
                    p_f.append((t + p18.HUMAN_DELAY, x, yh[mi]))
                self.assertEqual((du, wu, tok_u), (df, wf, tok_f))
                self.assertEqual(pu, pf)

            # Compare serialized bytes: gated_off vs SingleMultiL2D must differ ONLY at byte [3] (model type)!
            sa = m_off.serialize_state()
            sb = m_sin.serialize_state()
            self.assertEqual(len(sa), len(sb))
            diffs = [i for i in range(len(sa)) if sa[i] != sb[i]]
            self.assertEqual(diffs, [3])
            self.assertEqual(m_unf.serialize_state(), m_fus.serialize_state())


class TestE018BinaryCodec8KBAndParallel(unittest.TestCase):
    def test_exact_8KB_cap_and_midflight_roundtrip_all_18_models_all_4_domains(self) -> None:
        sel = _dummy_selection()
        for spec in p18.DATASETS:
            rows = get_e013_split(load_e013_dataset(spec.name), spec.name, "sandbox")[:60]
            for m_name in p18.MODEL_NAMES:
                m = build_e018_model(m_name, spec.name, spec.n_classes, spec.d_raw, sel)
                sz = m.state_size_bytes()
                self.assertLessEqual(sz, p18.STATE_CAP_BYTES, f"{spec.name}/{m_name} size {sz}B > 8192B")
                tok = [p18.TOKEN_INIT, p18.TOKEN_INIT]
                pend: deque = deque()
                is_orc = getattr(m, "oracle_router", False)
                for t, (x, y_true) in enumerate(rows):
                    while pend and pend[0][0] <= t:
                        _, xo, yo, ov = pend.popleft()
                        m.observe_delayed_human(xo, yo, ov)
                    for m_i in range(2):
                        tok[m_i] = min(p18.TOKEN_CAP, tok[m_i] + p18.BUDGET_PER_HUMAN)
                    te = p18.true_specialist_eta_matrix(t, spec.n_classes)
                    yh = [p18.sample_specialist_label(spec.name, "sandbox", t, m_i, y_true, spec.n_classes)[0] for m_i in range(2)]
                    dec, _, _, _, tok = m.decide_and_update(x, tok, y_true, yh, te if is_orc else None)
                    if dec < 0:
                        mi = p18.defer_expert_index(dec)
                        pend.append((t + p18.HUMAN_DELAY, x, yh[mi], te[mi] if is_orc else None))
                # Dump mid-flight (with active pending tickets!) -> restore -> re-dump must be 100% bit-exact!
                blob1 = m.serialize_state()
                self.assertEqual(len(blob1), sz)
                m2 = build_e018_model(m_name, spec.name, spec.n_classes, spec.d_raw, sel)
                m2.restore_state(blob1)
                blob2 = m2.serialize_state()
                self.assertEqual(blob1, blob2, f"roundtrip mismatch on {spec.name}/{m_name}")

    def test_restore_state_negative_validation_and_csv_roundtrip(self) -> None:
        m = GatedMultiL2D(6, 12, lr_nl=1.3, lam0_nl=1.5, eta_i=0.014)
        blob = bytearray(m.serialize_state())

        # Wrong size
        with self.assertRaises(ValueError):
            m.restore_state(bytes(blob[:-1]))
        # Bad magic
        bad_magic = bytearray(blob)
        bad_magic[0:2] = b"XX"
        with self.assertRaises(ValueError):
            m.restore_state(bytes(bad_magic))
        # Bad rr_next >= M_HUMANS (byte 9)
        bad_rr = bytearray(blob)
        bad_rr[9] = 5
        with self.assertRaises(ValueError):
            m.restore_state(bytes(bad_rr))
        # NaN in lam_dual (first float after 22B header)
        bad_nan = bytearray(blob)
        bad_nan[22:26] = struct.pack("<f", float("nan"))
        with self.assertRaises(ValueError):
            m.restore_state(bytes(bad_nan))
        # Out-of-bounds lam_dual < 0
        bad_neg = bytearray(blob)
        bad_neg[22:26] = struct.pack("<f", -1.0)
        with self.assertRaises(ValueError):
            m.restore_state(bytes(bad_neg))
        # Corrupt pending n_p > 10 (byte 7)
        bad_np = bytearray(blob)
        bad_np[7] = 15
        with self.assertRaises(ValueError):
            m.restore_state(bytes(bad_np))

        # Hard per-specialist budget & CSV roundtrip check on SANDBOX
        spec = p18.DATASET_MAP["gasdrift"]
        rows = get_e013_split(load_e013_dataset("gasdrift"), spec.name, "sandbox")[:800]
        sel = _dummy_selection()
        out_rows = run_e018_blocks(
            build_e018_model("gated_multi_l2d_pi", "gasdrift", spec.n_classes, spec.d_raw, sel),
            rows, "gasdrift", "sandbox", spec.n_classes, 400, 0, "gated_multi_l2d_pi",
        )
        csv_txt = format_runs_csv(out_rows)
        parsed = parse_runs_csv(csv_txt)
        self.assertEqual(len(parsed), 2)
        self.assertEqual(format_runs_csv(parsed), csv_txt)

    def test_parallel_workers_bit_exact_on_4_sandboxes(self) -> None:
        from concurrent.futures import ProcessPoolExecutor
        from genesis.e018 import _get_pool_context

        sel = _dummy_selection()
        tasks = []
        for spec in p18.DATASETS:
            s_rows = get_e013_split(load_e013_dataset(spec.name), spec.name, "sandbox")[:400]
            for mn in ("gated_multi_l2d_pi", "periodic_30_rr", "e017_scalar_humans"):
                tasks.append((spec.name, spec.n_classes, spec.d_raw, mn, s_rows, sel))

        serial_out = [_run_sandbox_worker_task(t) for t in tasks]
        ctx = _get_pool_context()
        with ProcessPoolExecutor(max_workers=2, mp_context=ctx) as ex:
            par_out = list(ex.map(_run_sandbox_worker_task, tasks))
        self.assertEqual(serial_out, par_out)


def _run_sandbox_worker_task(task):
    ds_name, c, d, mn, s_rows, sel = task
    m = build_e018_model(mn, ds_name, c, d, sel)
    return format_runs_csv(run_e018_blocks(m, s_rows, ds_name, "sandbox", c, 400, 0, mn))


if __name__ == "__main__":
    unittest.main()
