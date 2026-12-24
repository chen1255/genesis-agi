import struct
import unittest

from genesis import experiment as e1
from genesis import protocol as p2
from genesis import protocol3 as p3
from genesis import protocol4 as p4
from genesis import protocol5a as p5
from genesis import protocol5b as p5b
from genesis.e004 import (
    derive_rng,
    evaluate_seed,
    generate_episode,
    make_weights,
    report,
    run_source,
    run_target,
)
from genesis.transfer import (
    MAX_Q_WEIGHT,
    TAG_GATED,
    TAG_LINEAR,
    TAG_NOCONTEXT,
    TAG_ORACLE,
    GatedMemory,
    NoContext,
    OnlineLinear,
    Oracle,
    dot,
    dump_state,
    estimate_step_ops,
    restore_state,
)


class TestE004(unittest.TestCase):
    def test_all_project_seeds_disjoint(self):
        partitions = [
            set(e1.SEEDS),
            set(p2.DEV),
            set(p2.TEST),
            set(p3.DEV),
            set(p3.TEST),
            set(p4.SANDBOX),
            set(p4.DEV),
            set(p4.TEST),
            set(p5.DEV),
            set(p5.TEST),
            set(p5b.DEV),
            set(p5b.TEST),
        ]
        self.assertEqual(sum(len(s) for s in partitions), len(set().union(*partitions)))

    def test_feature_exposure_symmetry_and_zero_revisit_mean_bonus(self):
        for seed in (9000, 9001, 9002):
            src_w, tgt_w = make_weights(seed)
            self.assertEqual(len(src_w), 4)
            for j in range(p4.DIM):
                self.assertEqual(sum(abs(w[j]) for w in src_w), 4)
            col_sum = tuple(sum(w[j] for w in src_w) for j in range(p4.DIM))
            self.assertTrue(all(abs(v) == 2 for v in col_sum))
            # Zero feature-mean bonus for revisit
            self.assertEqual(dot(tgt_w["revisit"], col_sum), 0.0)
            self.assertEqual(tgt_w["revisit"], src_w[0])
            # Zero S1 shortcut for inverted
            self.assertEqual(dot(tgt_w["inverted"], src_w[0]), 0.0)
            # Unrelated strictly orthogonal to every source task and mean
            for sw in src_w:
                self.assertEqual(dot(tgt_w["unrelated"], sw), 0.0)
            self.assertEqual(dot(tgt_w["unrelated"], col_sum), 0.0)
            # Related positively aligned with mean and distinct from every source task
            self.assertEqual(dot(tgt_w["related"], col_sum), 24.0)
            self.assertNotIn(tgt_w["related"], src_w)
            self.assertNotIn(tgt_w["inverted"], src_w)

    def test_shuffled_preserves_marginals_and_rng_independence(self):
        ep1 = generate_episode(9000)
        ep2 = generate_episode(9000)
        self.assertEqual(ep1, ep2)
        src_w, tgt_w, sx, sy, sy_shuf, tx, ty = ep1
        self.assertEqual(len(sx), 4 * p4.SRC_LEN)
        self.assertEqual(len(sy_shuf), len(sy))
        # Exact marginal preservation
        self.assertEqual(sorted(sy_shuf), sorted(sy))
        self.assertNotEqual(sy_shuf, sy)
        # Independent derived RNG streams produce identical target regardless of shuffle calls
        rng_tgt_direct = derive_rng(9000, "target")
        tx_direct = [
            tuple(rng_tgt_direct.choice((-1, 1)) for _ in range(p4.DIM))
            for _ in range(p4.TGT_LEN)
        ]
        self.assertEqual(tx, tx_direct)

    def test_causal_no_lookahead_and_tie_rule(self):
        x = (1,) * p4.DIM
        for m in (NoContext(), OnlineLinear(0.1, 0.96), GatedMemory()):
            self.assertEqual(m.predict(x), 0)
            before = dump_state(m)
            # predict() must be strictly read-only
            for _ in range(5):
                self.assertEqual(m.predict(x), 0)
            self.assertEqual(dump_state(m), before)
        # Prefix invariance: predictions on step t never depend on steps > t
        _, _, sx, sy, _, tx, ty = generate_episode(9001)
        m_a = GatedMemory()
        m_b = GatedMemory()
        for t in range(80):
            self.assertEqual(m_a.predict(sx[t]), m_b.predict(sx[t]))
            m_a.observe(sx[t], sy[t])
            m_b.observe(sx[t], sy[t])
        # Diverge future on m_b only
        m_b.observe(tx[0], 1 - ty["related"][0])
        m_a.observe(tx[0], ty["related"][0])
        self.assertNotEqual(dump_state(m_a), dump_state(m_b))

    def test_state_isolation(self):
        a, b = GatedMemory(), GatedMemory()
        x = (1, -1) * (p4.DIM // 2)
        a.observe(x, 1)
        self.assertEqual(b.w_fast, [0.0] * p4.DIM)
        self.assertEqual(b.steps, 0)
        c, d = OnlineLinear(0.1, 0.96), OnlineLinear(0.1, 0.96)
        c.observe(x, 1)
        self.assertEqual(d.w, [0.0] * p4.DIM)

    def test_gated_off_ablation_matches_naive_transfer_exactly(self):
        _, _, sx, sy, _, tx, ty = generate_episode(9003)
        lr, dec = 0.08, 0.96
        naive = OnlineLinear(lr=lr, decay=dec)
        off = GatedMemory(lr_fast=lr, decay_fast=dec, gate_enabled=False)
        for x, y in zip(sx, sy):
            self.assertEqual(naive.predict(x), off.predict(x))
            self.assertEqual(estimate_step_ops(naive), estimate_step_ops(off))
            naive.observe(x, y)
            off.observe(x, y)
            self.assertEqual(naive.w, off.w_fast)
        nb = dump_state(naive)
        ob = dump_state(off)
        for sc in p4.SCENARIOS:
            n_t = restore_state(nb, lr=lr, linear_decay=dec)
            o_t = restore_state(
                ob,
                gated_kwargs=dict(lr_fast=lr, decay_fast=dec, gate_enabled=False),
            )
            for x, y in zip(tx, ty[sc]):
                self.assertEqual(n_t.predict(x), o_t.predict(x))
                self.assertFalse(o_t.routed_to_slow())
                n_t.observe(x, y)
                self.assertFalse(o_t.observe(x, y))
                self.assertEqual(n_t.w, o_t.w_fast)

    def test_256_byte_budget_and_lossless_roundtrip_all_models(self):
        _, tgt_w, sx, sy, _, tx, ty = generate_episode(9004)
        gkw = dict(lr_fast=0.10, decay_fast=0.96, l_gate=2.4, tau_fast=4, max_skills=4)
        gkw0 = dict(gkw, max_skills=0)

        cases = [
            (NoContext(), {}),
            (Oracle(tgt_w["related"]), {}),
            (OnlineLinear(lr=0.08, decay=0.96), {"lr": 0.08, "linear_decay": 0.96}),
            (GatedMemory(**gkw0), {"gated_kwargs": gkw0}),
            (GatedMemory(**gkw), {"gated_kwargs": gkw}),
        ]
        for model, rkw in cases:
            for x, y in zip(sx, sy):
                model.observe(x, y)
                blob = dump_state(model)
                self.assertLessEqual(len(blob), p4.STATE_BYTES)
            clone = restore_state(dump_state(model), **rkw)
            self.assertEqual(dump_state(clone), dump_state(model))
            for x, y in zip(tx, ty["revisit"]):
                self.assertEqual(clone.predict(x), model.predict(x))
                clone.observe(x, y)
                model.observe(x, y)
                b_c = dump_state(clone)
                b_m = dump_state(model)
                self.assertEqual(b_c, b_m)
                self.assertLessEqual(len(b_m), p4.STATE_BYTES)

        # Explicitly verify max-skills peak size == 252 <= 256 bytes
        gm_full = GatedMemory(**gkw)
        gm_full.n_skills = p4.GATED_MAX_SKILLS
        self.assertEqual(len(dump_state(gm_full)), 252)
        self.assertLessEqual(len(dump_state(gm_full)), p4.STATE_BYTES)

    def test_restore_state_negative_cases(self):
        valid_vec = b"\x00" * (2 * p4.DIM)
        bad_vec = struct.pack(f">{p4.DIM}h", MAX_Q_WEIGHT + 1, *([0] * (p4.DIM - 1)))
        bad_blobs = [
            "not-bytes",
            b"",
            b"\x01" * (p4.STATE_BYTES + 1),
            b"\x99\x00",
            # NoContext: wrong length, non-finite balance
            struct.pack(">Bf", TAG_NOCONTEXT, 1.0),
            struct.pack(">Bd", TAG_NOCONTEXT, float("nan")),
            struct.pack(">Bd", TAG_NOCONTEXT, float("inf")),
            struct.pack(">Bd", TAG_NOCONTEXT, float("-inf")),
            # Oracle: wrong length, invalid weight value 0 or 2
            struct.pack(">B3b", TAG_ORACLE, 1, 1, 1),
            struct.pack(f">B{p4.DIM}b", TAG_ORACLE, *([1] * (p4.DIM - 1) + [0])),
            struct.pack(f">B{p4.DIM}b", TAG_ORACLE, *([1] * (p4.DIM - 1) + [2])),
            # OnlineLinear: wrong length, out-of-range quantized weight
            struct.pack(">B2h", TAG_LINEAR, 0, 0),
            struct.pack(">B", TAG_LINEAR) + bad_vec,
            # GatedMemory: truncated header, max_skills>4, n_skills>max_skills, bad next_slot,
            # length mismatch, NaN LLR, negative LLR, over-cap LLR, out-of-range weight
            struct.pack(">BB", TAG_GATED, 4),
            struct.pack(">BBBBBBHHH", TAG_GATED, 5, 0, 0, 0, 0, 0, 0, 0)
            + struct.pack(">7d", *([0.0] * 7))
            + valid_vec * 4,
            struct.pack(">BBBBBBHHH", TAG_GATED, 2, 3, 0, 0, 0, 0, 0, 0)
            + struct.pack(">4d", *([0.0] * 4))
            + valid_vec * 7,
            struct.pack(">BBBBBBHHH", TAG_GATED, 0, 0, 1, 0, 0, 0, 0, 0)
            + struct.pack(">2d", 0.0, 0.0)
            + valid_vec * 4,
            struct.pack(">BBBBBBHHH", TAG_GATED, 4, 0, 4, 0, 0, 0, 0, 0)
            + struct.pack(">6d", *([0.0] * 6))
            + valid_vec * 4,
            struct.pack(">BBBBBBHHH", TAG_GATED, 0, 0, 0, 0, 0, 0, 0, 0)
            + struct.pack(">2d", 0.0, 0.0)
            + valid_vec * 3,
            struct.pack(">BBBBBBHHH", TAG_GATED, 0, 0, 0, 0, 0, 0, 0, 0)
            + struct.pack(">2d", float("nan"), 0.0)
            + valid_vec * 4,
            struct.pack(">BBBBBBHHH", TAG_GATED, 0, 0, 0, 0, 0, 0, 0, 0)
            + struct.pack(">2d", -0.1, 0.0)
            + valid_vec * 4,
            struct.pack(">BBBBBBHHH", TAG_GATED, 0, 0, 0, 0, 0, 0, 0, 0)
            + struct.pack(">2d", 99.0, 0.0)
            + valid_vec * 4,
            struct.pack(">BBBBBBHHH", TAG_GATED, 0, 0, 0, 0, 0, 0, 0, 0)
            + struct.pack(">2d", 0.0, 0.0)
            + bad_vec
            + valid_vec * 3,
        ]
        for blob in bad_blobs:
            with self.subTest(blob=blob):
                with self.assertRaises(ValueError):
                    restore_state(blob)

    def test_selection_tie_breaking_and_report_determinism(self):
        # Verify frozen tie-breaking conventions explicitly
        hits_sc = {0.04: 500, 0.08: 500, 0.12: 499}
        self.assertEqual(max(hits_sc, key=lambda lr: (hits_sc[lr], -lr)), 0.04)
        hits_nt = {(0.08, 0.94): 600, (0.08, 0.98): 600, (0.04, 0.98): 600}
        self.assertEqual(
            max(hits_nt, key=lambda pair: (hits_nt[pair], pair[1], -pair[0])),
            (0.04, 0.98),
        )
        hits_gm = {(0.96, 2.0, 3): 700, (0.98, 2.0, 3): 700, (0.98, 2.4, 4): 700}
        self.assertEqual(
            max(hits_gm, key=lambda tr: (hits_gm[tr], tr[0], tr[1], tr[2])),
            (0.98, 2.4, 4),
        )
        # Verify report is order-invariant and deterministic on 2 sandbox seeds
        sel = dict(
            scratch_lr=0.12,
            naive_lr=0.08,
            naive_decay=0.94,
            gated_lr_fast=p4.GATED_LR_FAST,
            gated_decay_fast=0.96,
            gated_l_gate=2.4,
            gated_tau_fast=4,
        )
        seeds = range(9000, 9003)
        recs = [r for s in seeds for r in evaluate_seed(s, sel)]
        rep1 = report(recs, sel, seeds=seeds)
        rep2 = report(recs[::-1], sel, seeds=seeds)
        self.assertEqual(rep1, rep2)
        self.assertIn("W/T/L=", rep1)
        self.assertIn("criteria ", rep1)
        self.assertIn("verdict ", rep1)

    def test_invalid_model_inputs(self):
        with self.assertRaises(ValueError):
            NoContext(decay=0.0)
        with self.assertRaises(ValueError):
            OnlineLinear(lr=0.0)
        with self.assertRaises(ValueError):
            OnlineLinear(decay=1.5)
        with self.assertRaises(ValueError):
            GatedMemory(max_skills=p4.GATED_MAX_SKILLS + 1)
        with self.assertRaises(ValueError):
            GatedMemory(tau_fast=0)
        with self.assertRaises(ValueError):
            GatedMemory(gate_enabled=1)
        m = GatedMemory()
        with self.assertRaises(ValueError):
            m.predict((1, -1))
        with self.assertRaises(ValueError):
            m.observe((1,) * p4.DIM, 2)
        with self.assertRaises(ValueError):
            m.observe((1,) * p4.DIM, True)
