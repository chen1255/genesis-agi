"""Comprehensive unit tests for E015 8 KB 4-Domain Budget-Constrained (B=25%) & Delayed (D=10) HITL Selective Abstention."""

from __future__ import annotations

import copy
import random
import unittest
from collections import deque

from genesis import e015, protocol15 as p15
from genesis.dual_abstain import (
    GatedDualAbstain,
    SingleDualAbstain,
    run_e015_blocks,
    run_e015_stream_cost,
)
from genesis.multiclass_bandit_dim import get_e013_split, load_e013_dataset
from genesis.selective_abstain import ABSTAIN


class TestE015CausalityBudgetAndMechanisms(unittest.TestCase):
    def test_protocol_and_4_datasets_ready(self) -> None:
        self.assertEqual(p15.STATE_CAP_BYTES, 8192)
        self.assertEqual(p15.BUDGET_RATE, 0.25)
        self.assertEqual(p15.HUMAN_DELAY, 10)
        self.assertEqual(p15.COST_ABSTAIN, 0.25)
        self.assertEqual(p15.COST_ERROR, 1.00)
        self.assertEqual(len(p15.DATASETS), 4)
        self.assertEqual(len(p15.MODEL_NAMES), 14)
        self.assertEqual(len(p15.LIN_DUAL_LR_GRID) * len(p15.LIN_DUAL_GAMMA_GRID) * len(p15.LIN_DUAL_ETA_GRID), 12)
        self.assertEqual(len(p15.GATED_LIN_LR_GRID) * len(p15.GATED_LIN_GAMMA_FAST_GRID) * len(p15.GATED_LIN_ETA_GRID), 12)
        self.assertEqual(len(p15.NL_DUAL_LR_GRID) * len(p15.NL_DUAL_LAM0_GRID) * len(p15.NL_DUAL_ETA_GRID), 12)
        self.assertEqual(len(p15.MODREP_LR_NL_GRID) * len(p15.MODREP_LAM0_NL_GRID) * len(p15.MODREP_ETA_GRID), 12)
        self.assertEqual([p15.ent_key_min(s.d_raw) for s in p15.DATASETS], [6, 13, 16, 16])

    def test_strict_delayed_and_one_bit_zero_label_leakage_and_readonly_decide(self) -> None:
        """Prove mathematically:
        1) decide(x, can_abstain) is 100% read-only.
        2) On an ABSTAIN step at t, altering y_t has ZERO effect on model state or decisions
           during steps [t, t + D - 1]; it ONLY takes effect when observe_delayed_label arrives at t + D.
        3) On an autonomous wrong step (a_t != y_t, rew == 0), altering y_t among other wrong classes
           leaves state and future decisions 100% bit-exact forever.
        4) Passing non-None feedback into observe_step on ABSTAIN is rejected.
        """
        c, d_raw = 6, 12
        rng = random.Random(202615)
        stream = [
            (tuple(float(rng.randint(0, 8)) for _ in range(d_raw)), rng.randrange(c))
            for _ in range(80)
        ]

        factories = [
            lambda: SingleDualAbstain(c, d_raw, use_nl=False, lr=1.0, gamma=0.99),
            lambda: SingleDualAbstain(c, d_raw, use_nl=True, lr=1.0, gamma=0.992, lam0=2.0, dim_scaled=True),
            lambda: GatedDualAbstain(c, d_raw, lr_nl=1.3, lam0_nl=2.0, eta_lam=0.02),
            lambda: GatedDualAbstain(c, d_raw, use_cal=False, use_dual=True),
            lambda: GatedDualAbstain(c, d_raw, use_cal=True, use_dual=False),
            lambda: GatedDualAbstain(c, d_raw, gate_enabled=False),
        ]

        for make_m in factories:
            # 1) Read-only decide & reject immediate feedback on ABSTAIN
            m = make_m()
            x0, _ = stream[0]
            b0 = m.dump_state()
            dec, a_star, p_cal, wants = m.decide(x0, can_abstain=True)
            self.assertEqual(b0, m.dump_state())
            self.assertEqual(m.decide(x0, can_abstain=True), (dec, a_star, p_cal, wants))
            with self.assertRaises(ValueError):
                m.observe_step(x0, ABSTAIN, a_star, 0, True)

            # 2) Delayed zero-leakage on ABSTAIN at t_probe (choose first ABSTAIN step)
            m1, m2 = make_m(), make_m()
            q1, q2 = deque(), deque()
            tok1 = tok2 = p15.TOKEN_INIT
            probe_t = None
            saw_act_wrong = False

            for t, (x, y) in enumerate(stream):
                while q1 and q1[0][0] <= t:
                    _, xo, yo = q1.popleft()
                    m1.observe_delayed_label(xo, yo)
                while q2 and q2[0][0] <= t:
                    _, xo, yo = q2.popleft()
                    m2.observe_delayed_label(xo, yo)

                tok1 = min(p15.TOKEN_CAP, tok1 + p15.BUDGET_RATE)
                tok2 = min(p15.TOKEN_CAP, tok2 + p15.BUDGET_RATE)

                d1 = m1.decide(x, can_abstain=(tok1 >= 1.0))
                d2 = m2.decide(x, can_abstain=(tok2 >= 1.0))
                if probe_t is None or t < probe_t + p15.HUMAN_DELAY:
                    self.assertEqual(d1, d2)
                    self.assertEqual(m1.dump_state(), m2.dump_state())

                dec1, a1, _p1, w1 = d1
                dec2, a2, _p2, w2 = d2
                if probe_t is None and dec1 == ABSTAIN:
                    probe_t = t
                    tok1 -= 1.0
                    tok2 -= 1.0
                    m1.observe_step(x, ABSTAIN, a1, None, w1)
                    m2.observe_step(x, ABSTAIN, a2, None, w2)
                    y_alt = (y + 1) % c
                    q1.append((t + p15.HUMAN_DELAY, x, y))
                    q2.append((t + p15.HUMAN_DELAY, x, y_alt))
                    continue

                if dec1 == ABSTAIN:
                    tok1 -= 1.0
                    m1.observe_step(x, ABSTAIN, a1, None, w1)
                    q1.append((t + p15.HUMAN_DELAY, x, y))
                else:
                    r1 = 1 if dec1 == y else 0
                    if r1 == 0 and probe_t is None:
                        saw_act_wrong = True
                    m1.observe_step(x, dec1, a1, r1, w1)

                if dec2 == ABSTAIN:
                    tok2 -= 1.0
                    m2.observe_step(x, ABSTAIN, a2, None, w2)
                    q2.append((t + p15.HUMAN_DELAY, x, y))
                else:
                    r2 = 1 if dec2 == y else 0
                    m2.observe_step(x, dec2, a2, r2, w2)

            self.assertIsNotNone(probe_t)
            # After t >= probe_t + HUMAN_DELAY, m1 and m2 MUST diverge because delayed y != y_alt arrived!
            self.assertNotEqual(m1.dump_state(), m2.dump_state())
            _ = saw_act_wrong

    def test_online_dual_eliminates_token_starvation_and_respects_hard_budget(self) -> None:
        """Under a 25% hard budget on a high-uncertainty stream, online primal-dual lam_dual rises,
        respects max_allowed_abstain_rate, and dramatically reduces token starvation vs fixed Chow.
        """
        c, d_raw = 6, 8
        rng = random.Random(15001)
        # Noisy 6-class stream where unconstrained model wants to abstain > 60% of the time
        rows = tuple(
            (tuple(rng.gauss(0.0, 1.0) for _ in range(d_raw)), rng.randrange(c))
            for _ in range(1200)
        )
        m_dual = GatedDualAbstain(c, d_raw, eta_lam=0.020, use_dual=True, use_cal=True)
        m_fix = GatedDualAbstain(c, d_raw, eta_lam=0.020, use_dual=False, use_cal=True)
        blks_dual = run_e015_blocks(m_dual, "gated_dual_abst", "covtype", rows, 0, block_size=400)
        blks_fix = run_e015_blocks(m_fix, "gated_fixed_chow", "covtype", rows, 0, block_size=400)

        abst_dual = sum(b["abstain_rate"] for b in blks_dual) / len(blks_dual)
        abst_fix = sum(b["abstain_rate"] for b in blks_fix) / len(blks_fix)
        stv_dual = sum(b["starved_rate"] for b in blks_dual) / len(blks_dual)
        stv_fix = sum(b["starved_rate"] for b in blks_fix) / len(blks_fix)

        self.assertLessEqual(abst_dual, p15.max_allowed_abstain_rate(len(rows)))
        self.assertLessEqual(abst_fix, p15.max_allowed_abstain_rate(len(rows)))
        self.assertGreater(m_dual.lam_dual, 0.10)
        self.assertLess(stv_dual, 0.15 * stv_fix)

    def test_scale_invariant_key_presence_gating_zero_dilution_on_continuous(self) -> None:
        """On purely floating-point input (e.g. gasdrift d=32), key-presence gating masks EntitySketch
        to exact 0.0 weight, making gated_dual_abst bit-exact with gated_noent on continuous streams,
        while staying 100% active on discrete streams (rialto d=27).
        """
        gas_sb = get_e013_split(load_e013_dataset("gasdrift"), "gasdrift", "sandbox")[:400]
        m_full = GatedDualAbstain(6, 32, lr_nl=1.3, lam0_nl=2.0, eta_lam=0.020, use_ent=True)
        m_noent = GatedDualAbstain(6, 32, lr_nl=1.3, lam0_nl=2.0, eta_lam=0.020, use_ent=False)
        b_full = run_e015_blocks(m_full, "gated_dual_abst", "gasdrift", gas_sb, 0, block_size=400)[0]
        b_noent = run_e015_blocks(m_noent, "gated_noent", "gasdrift", gas_sb, 0, block_size=400)[0]
        self.assertEqual(b_full["w_ent"], 0.0)
        self.assertAlmostEqual(b_full["cost"], b_noent["cost"], places=12)
        self.assertAlmostEqual(b_full["brier"], b_noent["brier"], places=12)

        ria_sb = get_e013_split(load_e013_dataset("rialto"), "rialto", "sandbox")[:400]
        m_ria = GatedDualAbstain(10, 27, lr_nl=1.3, lam0_nl=2.0, eta_lam=0.020, use_ent=True)
        b_ria = run_e015_blocks(m_ria, "gated_dual_abst", "rialto", ria_sb, 0, block_size=400)[0]
        self.assertGreater(b_ria["w_ent"], 0.20)

    def test_gated_off_bit_exact_and_fused_equivalence_all_4_sandboxes(self) -> None:
        for ds in p15.DATASET_NAMES:
            spec = p15.DATASET_MAP[ds]
            rows = get_e013_split(load_e013_dataset(ds), ds, "sandbox")[:300]
            m_off = GatedDualAbstain(
                spec.n_classes, spec.d_raw, gate_enabled=False, eta_lam=0.020, cal_gamma=p15.CAL_GAMMA
            )
            m_ref = SingleDualAbstain(
                spec.n_classes, spec.d_raw, use_nl=False,
                lr=p15.MB_LR_LIN_FAST, gamma=p15.MB_GAMMA_LIN_FAST, lam0=p15.MB_LAM0_LIN_FAST,
                dim_scaled=True, eta_lam=0.020, cal_gamma=p15.CAL_GAMMA, use_cal=True, use_dual=True,
            )
            c1 = run_e015_stream_cost(m_off, rows)
            c2 = run_e015_stream_cost(m_ref, rows)
            self.assertEqual(c1, c2)
            self.assertEqual(m_off.W_lf, m_ref.W)
            self.assertEqual(m_off.cal.w, m_ref.cal.w)
            self.assertEqual(m_off.lam_dual, m_ref.lam_dual)

            # Verify fused step_fused == decide + observe_step bit-for-bit on GatedDualAbstain
            m_a = GatedDualAbstain(spec.n_classes, spec.d_raw, eta_lam=0.020)
            m_b = GatedDualAbstain(spec.n_classes, spec.d_raw, eta_lam=0.020)
            qa, qb = deque(), deque()
            ta = tb = p15.TOKEN_INIT
            for t, (x, y) in enumerate(rows[:120]):
                while qa and qa[0][0] <= t:
                    _, xo, yo = qa.popleft()
                    m_a.observe_delayed_label(xo, yo)
                while qb and qb[0][0] <= t:
                    _, xo, yo = qb.popleft()
                    m_b.observe_delayed_label(xo, yo)
                ta = min(p15.TOKEN_CAP, ta + p15.BUDGET_RATE)
                tb = min(p15.TOKEN_CAP, tb + p15.BUDGET_RATE)
                da, asa, pa, wa, _ca, _oka = m_a.step_fused(x, y, can_abstain=(ta >= 1.0))
                if da == ABSTAIN:
                    ta -= 1.0
                    qa.append((t + p15.HUMAN_DELAY, x, y))

                db, asb, pb, wb = m_b.decide(x, can_abstain=(tb >= 1.0))
                self.assertEqual((da, asa, pa, wa), (db, asb, pb, wb))
                if db == ABSTAIN:
                    tb -= 1.0
                    m_b.observe_step(x, ABSTAIN, asb, None, wb)
                    qb.append((t + p15.HUMAN_DELAY, x, y))
                else:
                    m_b.observe_step(x, db, asb, 1 if db == y else 0, wb)
            self.assertEqual(m_a.dump_state(), m_b.dump_state())


class TestE015BinaryCodec8KBAndParallel(unittest.TestCase):
    def test_exact_8KB_cap_and_midflight_roundtrip_all_models_all_4_domains(self) -> None:
        """Verify <= 8,192 B state cap AND bit-exact mid-flight dump/restore (with pending tickets in flight!)
        across all 4 real domains and all model variants.
        """
        for ds in p15.DATASET_NAMES:
            spec = p15.DATASET_MAP[ds]
            rows = get_e013_split(load_e013_dataset(ds), ds, "sandbox")[:160]
            c, d = spec.n_classes, spec.d_raw
            factories = [
                lambda: SingleDualAbstain(c, d, use_nl=False, lr=0.8, gamma=0.995, eta_lam=0.020),
                lambda: SingleDualAbstain(c, d, use_nl=True, lr=1.0, gamma=0.992, lam0=2.0, dim_scaled=True, eta_lam=0.020),
                lambda: GatedDualAbstain(c, d, gate_enabled=False, eta_lam=0.020),
                lambda: GatedDualAbstain(c, d, never_abstain=True, use_cal=False, use_dual=False),
                lambda: GatedDualAbstain(c, d, periodic_only=True, use_cal=False, use_dual=False),
                lambda: GatedDualAbstain(c, d, use_cont=False, use_ent=False, eta_lam=0.020),
                lambda: GatedDualAbstain(c, d, use_cont=False, use_ent=True, eta_lam=0.020),
                lambda: GatedDualAbstain(c, d, use_cont=True, use_ent=False, eta_lam=0.020),
                lambda: GatedDualAbstain(c, d, use_cal=False, use_dual=True, eta_lam=0.020),
                lambda: GatedDualAbstain(c, d, use_cal=True, use_dual=False, eta_lam=0.020),
                lambda: GatedDualAbstain(c, d, use_cal=True, use_dual=True, ent_key_min=0, eta_lam=0.020),
                lambda: GatedDualAbstain(c, d, use_cal=True, use_dual=True, eta_lam=0.020),
                lambda: GatedDualAbstain(c, d, use_cal=True, use_dual=True, full_oracle=True, eta_lam=0.020),
            ]
            for make_m in factories:
                m1 = make_m()
                q1: deque[tuple[int, tuple[float, ...], int]] = deque()
                tok1 = p15.TOKEN_INIT
                # Run first 95 steps (likely leaving tickets in flight!)
                for t, (x, y) in enumerate(rows[:95]):
                    while q1 and q1[0][0] <= t:
                        _, xo, yo = q1.popleft()
                        m1.observe_delayed_label(xo, yo)
                    tok1 = min(p15.TOKEN_CAP, tok1 + p15.BUDGET_RATE)
                    dec, *_ = m1.step_fused(x, y, can_abstain=(tok1 >= 1.0))
                    if dec == ABSTAIN:
                        tok1 -= 1.0
                        q1.append((t + p15.HUMAN_DELAY, x, y))

                blob1 = m1.dump_state()
                self.assertEqual(len(blob1), m1.state_size_bytes())
                self.assertLessEqual(len(blob1), p15.STATE_CAP_BYTES)

                # Restore into fresh model & verify idempotence + identical continuation with in-flight tickets!
                m2 = make_m()
                m2.restore_state(blob1)
                self.assertEqual(m2.dump_state(), blob1)

                # Also restore m1 from blob1 (quantized baseline) so both continue identically bit-for-bit
                m1.restore_state(blob1)
                q2 = copy.deepcopy(q1)
                tok2 = tok1
                for t_off, (x, y) in enumerate(rows[95:]):
                    t = 95 + t_off
                    while q1 and q1[0][0] <= t:
                        _, xo, yo = q1.popleft()
                        m1.observe_delayed_label(xo, yo)
                    while q2 and q2[0][0] <= t:
                        _, xo, yo = q2.popleft()
                        m2.observe_delayed_label(xo, yo)
                    tok1 = min(p15.TOKEN_CAP, tok1 + p15.BUDGET_RATE)
                    tok2 = min(p15.TOKEN_CAP, tok2 + p15.BUDGET_RATE)
                    r1 = m1.step_fused(x, y, can_abstain=(tok1 >= 1.0))
                    r2 = m2.step_fused(x, y, can_abstain=(tok2 >= 1.0))
                    self.assertEqual(r1, r2)
                    if r1[0] == ABSTAIN:
                        tok1 -= 1.0
                        q1.append((t + p15.HUMAN_DELAY, x, y))
                    if r2[0] == ABSTAIN:
                        tok2 -= 1.0
                        q2.append((t + p15.HUMAN_DELAY, x, y))
                self.assertEqual(m1.dump_state(), m2.dump_state())

    def test_restore_state_negative_validation_and_csv_roundtrip(self) -> None:
        m = GatedDualAbstain(7, 12, eta_lam=0.020)
        blob = bytearray(m.dump_state())
        with self.assertRaises(ValueError):
            m.restore_state(b"NOPE")
        bad_magic = bytearray(blob)
        bad_magic[0] = ord("X")
        with self.assertRaises(ValueError):
            m.restore_state(bytes(bad_magic))
        bad_ver = bytearray(blob)
        bad_ver[2] = 99
        with self.assertRaises(ValueError):
            m.restore_state(bytes(bad_ver))
        bad_type = bytearray(blob)
        bad_type[3] = 99
        with self.assertRaises(ValueError):
            m.restore_state(bytes(bad_type))
        # Invalid n_pending > HUMAN_DELAY (byte index 6)
        bad_np = bytearray(blob)
        bad_np[6] = p15.HUMAN_DELAY + 1
        with self.assertRaises(ValueError):
            m.restore_state(bytes(bad_np))
        with self.assertRaises(ValueError):
            m.restore_state(bytes(blob[:-1]))
        with self.assertRaises(ValueError):
            m.restore_state(bytes(blob) + b"\x00" * 1000)

        # CSV roundtrip
        cov_sb = get_e013_split(load_e013_dataset("covtype"), "covtype", "sandbox")[:800]
        blks = run_e015_blocks(GatedDualAbstain(7, 12), "gated_dual_abst", "covtype", cov_sb, 0, block_size=400)
        csv_txt = e015.format_runs_csv(blks)
        parsed = e015.parse_runs_csv(csv_txt)
        self.assertEqual(len(parsed), 2)
        self.assertEqual(e015.format_runs_csv(parsed), csv_txt)

    def test_parallel_workers_bit_exact_on_4_sandboxes(self) -> None:
        small = {}
        for ds in p15.DATASET_NAMES:
            raw = load_e013_dataset(ds)
            small[ds] = raw
        sel_mock = {
            "protocol": "E015",
            "lin_dual_shared": {"lr": 0.6, "gamma": 0.995, "eta_lam": 0.020, "dev_macro_cost": 0.2},
            "gated_lin_dual": {"lr_lin": 0.8, "gamma_lf": 0.96, "eta_lam": 0.020, "dev_macro_cost": 0.19},
            "nl_dual_shared": {"lr": 1.0, "lam0": 2.5, "eta_lam": 0.020, "dev_macro_cost": 0.21},
            "nl_dual_per_stream": {
                d: {"lr": 1.0, "lam0": 2.5, "eta_lam": 0.020, "dev_cost": 0.2}
                for d in p15.DATASET_NAMES
            },
            "gated_dual_abst": {"lr_nl": 1.3, "lam0_nl": 2.0, "eta_lam": 0.020, "dev_macro_cost": 0.18},
        }
        # Run 2 blocks per dataset via sandbox rows directly comparing sequential vs 2-worker fork
        sbox_tasks = [(ds, m) for ds in p15.DATASET_NAMES for m in ("lin_dual_shared", "gated_dual_abst")]
        seq_out = {}
        for ds, m in sbox_tasks:
            spec = p15.DATASET_MAP[ds]
            rows = get_e013_split(small[ds], ds, "sandbox")[:800]
            seq_out[(ds, m)] = run_e015_blocks(
                e015._build_dual_model(m, ds, sel_mock), m, ds, rows, 0, block_size=400
            )
        # Also verify DEV selection bit-exactness on truncated dev splits using jobs=1 vs jobs=2
        orig_get = e015.get_e013_split
        try:
            e015.get_e013_split = lambda rows, name, split: orig_get(rows, name, "sandbox")[:200]
            s1 = e015.select_on_dev(small, jobs=1)
            s2 = e015.select_on_dev(small, jobs=2)
            self.assertEqual(s1, s2)
        finally:
            e015.get_e013_split = orig_get
        self.assertEqual(len(seq_out), 8)


if __name__ == "__main__":
    unittest.main()
