import math
import struct
import unittest

from genesis import experiment as e1
from genesis import protocol as p2
from genesis import protocol3 as p3
from genesis import protocol4 as p4
from genesis import protocol5a as p5
from genesis import protocol5b as p5b
from genesis.bandit import (
    MAT_SIZE,
    MAX_Q_WEIGHT,
    TAG_GATED,
    TAG_LINEAR,
    TAG_NOCONTEXT,
    TAG_ORACLE,
    TAG_RANDOM,
    GatedBandit,
    NoContextBandit,
    OnlineLinearBandit,
    OracleBandit,
    RandomBandit,
    dot,
    dump_state,
    estimate_step_ops,
    mat_dot,
    restore_state,
    sigmoid,
)
from genesis.e005a import (
    derive_rng,
    evaluate_seed,
    generate_episode,
    make_task_matrices,
    report,
    run_source,
    run_target,
)


def _all_binary_contexts(dim):
    out = []
    for mask in range(1 << dim):
        out.append(tuple(1 if (mask >> j) & 1 else -1 for j in range(dim)))
    return out


class TestE005a(unittest.TestCase):
    def test_all_project_seeds_disjoint(self):
        self.assertEqual(set(p5.SANDBOX), set(p4.SANDBOX))
        partitions = [
            set(e1.SEEDS),
            set(p2.DEV),
            set(p2.TEST),
            set(p3.DEV),
            set(p3.TEST),
            set(p4.DEV),
            set(p4.TEST),
            set(p5.SANDBOX),
            set(p5.DEV),
            set(p5.TEST),
            set(p5b.DEV),
            set(p5b.TEST),
        ]
        self.assertEqual(sum(len(s) for s in partitions), len(set().union(*partitions)))

    def test_simplex_symmetry_exposure_and_scenario_geometry(self):
        contexts = _all_binary_contexts(p5.DIM)
        scale = p5.BETA / math.sqrt(p5.DIM)
        oracle_expected = None

        for seed in (9000, 9001, 9002, 9003):
            src_W, tgt_W = make_task_matrices(seed)
            self.assertEqual(len(src_W), 4)

            # Every source & target matrix is an exact regular simplex in R^6
            for W in (*src_W, *tgt_W.values()):
                for a in range(p5.K_ARMS):
                    self.assertEqual(dot(W[a], W[a]), float(p5.DIM))
                    for b in range(a + 1, p5.K_ARMS):
                        self.assertEqual(dot(W[a], W[b]), -2.0)
                for j in range(p5.DIM):
                    self.assertEqual(sum(W[a][j] for a in range(p5.K_ARMS)), 0)

                # Exact 50% per-arm floor and identical Bayes Oracle ceiling
                for a in range(p5.K_ARMS):
                    mean_a = sum(sigmoid(scale * dot(W[a], x)) for x in contexts) / len(contexts)
                    self.assertAlmostEqual(mean_a, 0.5, places=12)
                mean_opt = (
                    sum(max(sigmoid(scale * dot(W[a], x)) for a in range(p5.K_ARMS)) for x in contexts)
                    / len(contexts)
                )
                if oracle_expected is None:
                    oracle_expected = mean_opt
                else:
                    self.assertAlmostEqual(mean_opt, oracle_expected, places=12)

            # Exact 4/4 exposure and uniform |column sum| == 2 across S1..S4
            W_sum = [
                [sum(W[a][j] for W in src_W) for j in range(p5.DIM)]
                for a in range(p5.K_ARMS)
            ]
            for a in range(p5.K_ARMS):
                for j in range(p5.DIM):
                    self.assertEqual(sum(abs(W[a][j]) for W in src_W), 4)
                    self.assertEqual(abs(W_sum[a][j]), 2)

            # Scenario inner-product invariants
            self.assertEqual(tgt_W["revisit"], src_W[0])
            self.assertEqual(mat_dot(tgt_W["revisit"], W_sum), 0.0)
            self.assertEqual([mat_dot(tgt_W["revisit"], W) for W in src_W[1:]], [-8.0, -8.0, -8.0])
            self.assertEqual([mat_dot(tgt_W["related"], W) for W in src_W], [0.0, 16.0, 16.0, 16.0])
            self.assertEqual(mat_dot(tgt_W["related"], W_sum), 48.0)
            self.assertEqual([mat_dot(tgt_W["inverted"], W) for W in src_W], [0.0, -16.0, -16.0, -16.0])
            self.assertEqual(mat_dot(tgt_W["inverted"], W_sum), -48.0)
            self.assertEqual([mat_dot(tgt_W["unrelated"], W) for W in src_W], [0.0, 0.0, 0.0, 0.0])
            self.assertEqual(mat_dot(tgt_W["unrelated"], W_sum), 0.0)
            self.assertNotIn(tgt_W["related"], src_W)
            self.assertNotIn(tgt_W["inverted"], src_W)
            self.assertNotIn(tgt_W["unrelated"], src_W)

        self.assertAlmostEqual(oracle_expected, 0.8760, places=3)

    def test_strict_partial_feedback_and_readonly_choose_action(self):
        _, tgt_W, sx, sr, _, tx, _, tr = generate_episode(9001)
        x0 = (1,) * p5.DIM
        # choose_action is strictly read-only and breaks ties to arm 0
        for m in (
            RandomBandit(),
            NoContextBandit(),
            OnlineLinearBandit(lr=0.25, decay=0.96, c_ucb=0.15),
            GatedBandit(),
        ):
            self.assertEqual(m.choose_action(x0), 0)
            before = dump_state(m)
            for _ in range(5):
                self.assertEqual(m.choose_action(x0), 0)
            self.assertEqual(dump_state(m), before)

        ob = OracleBandit(tgt_W["related"])
        before_ob = dump_state(ob)
        a_ob = ob.choose_action(x0)
        for _ in range(5):
            self.assertEqual(ob.choose_action(x0), a_ob)
        self.assertEqual(dump_state(ob), before_ob)

        # Counterfactual invariance: flipping ALL unchosen arms' rewards must have ZERO effect
        pairs = [
            (RandomBandit(), RandomBandit()),
            (NoContextBandit(), NoContextBandit()),
            (OnlineLinearBandit(0.25, 0.96, 0.15), OnlineLinearBandit(0.25, 0.96, 0.15)),
            (GatedBandit(), GatedBandit()),
        ]
        stream_x = sx[:120] + tx[:40]
        stream_r = sr[:120] + tr["related"][:40]
        for m1, m2 in pairs:
            for x, rs in zip(stream_x, stream_r):
                a1 = m1.choose_action(x)
                a2 = m2.choose_action(x)
                self.assertEqual(a1, a2)
                # Flip every unchosen arm's reward in rs_alt
                rs_alt = tuple(rs[b] if b == a1 else (1 - rs[b]) for b in range(p5.K_ARMS))
                r1 = m1.observe_feedback(x, a1, rs[a1])
                r2 = m2.observe_feedback(x, a2, rs_alt[a2])
                self.assertEqual(r1, r2)
                self.assertEqual(dump_state(m1), dump_state(m2))

    def test_shuffled_preserves_marginals_and_rng_independence(self):
        ep1 = generate_episode(9000)
        ep2 = generate_episode(9000)
        self.assertEqual(ep1, ep2)
        _, _, sx, sr, sr_shuf, tx, _, _ = ep1
        self.assertEqual(len(sx), 4 * p5.SRC_LEN)
        self.assertEqual(len(sr_shuf), len(sr))
        # Per-step arm permutation preserves per-step multiset of rewards & overall mean
        for r_orig, r_perm in zip(sr, sr_shuf):
            self.assertEqual(sorted(r_orig), sorted(r_perm))
        self.assertNotEqual(sr_shuf, sr)
        # Target stream is completely independent of source & shuffle RNGs
        rng_tgt_direct = derive_rng(9000, "target")
        tx_direct = [
            tuple(rng_tgt_direct.choice((-1, 1)) for _ in range(p5.DIM))
            for _ in range(p5.TGT_LEN)
        ]
        self.assertEqual(tx, tx_direct)

    def test_state_isolation(self):
        x = (1, -1, 1, -1, 1, -1)
        r1, r2 = RandomBandit(), RandomBandit()
        r1.observe_feedback(x, 0, 1)
        self.assertEqual(r2.step, 0)

        n1, n2 = NoContextBandit(), NoContextBandit()
        n1.observe_feedback(x, 1, 1)
        self.assertEqual(n2.n, [0.0] * p5.K_ARMS)
        self.assertEqual(n2.r, [0.0] * p5.K_ARMS)

        l1, l2 = OnlineLinearBandit(), OnlineLinearBandit()
        l1.observe_feedback(x, 2, 1)
        self.assertEqual(l2.W, [[0.0] * p5.DIM for _ in range(p5.K_ARMS)])
        self.assertEqual(l2.n, [0.0] * p5.K_ARMS)

        g1, g2 = GatedBandit(), GatedBandit()
        g1.observe_feedback(x, 3, 1)
        self.assertEqual(g2.W_fast, [[0.0] * p5.DIM for _ in range(p5.K_ARMS)])
        self.assertEqual(g2.steps, 0)

    def test_gated_off_ablation_matches_naive_transfer_exactly(self):
        _, _, sx, sr, _, tx, _, tr = generate_episode(9003)
        lr, dec, c_ucb = 0.25, 0.96, 0.15
        naive = OnlineLinearBandit(lr=lr, decay=dec, c_ucb=c_ucb)
        off = GatedBandit(lr_fast=lr, decay_fast=dec, c_ucb=c_ucb, gate_enabled=False)
        for x, rs in zip(sx, sr):
            a_n = naive.choose_action(x)
            a_o = off.choose_action(x)
            self.assertEqual(a_n, a_o)
            self.assertEqual(estimate_step_ops(naive), estimate_step_ops(off))
            naive.observe_feedback(x, a_n, rs[a_n])
            self.assertFalse(off.observe_feedback(x, a_o, rs[a_o]))
            self.assertEqual(naive.W, off.W_fast)
            self.assertEqual(naive.n, off.n_fast)

        nb = dump_state(naive)
        ob = dump_state(off)
        for sc in p5.SCENARIOS:
            n_t = restore_state(nb, lr=lr, decay=dec, c_ucb=c_ucb)
            o_t = restore_state(
                ob,
                gated_kwargs=dict(lr_fast=lr, decay_fast=dec, c_ucb=c_ucb, gate_enabled=False),
            )
            for x, rs in zip(tx, tr[sc]):
                a_n = n_t.choose_action(x)
                a_o = o_t.choose_action(x)
                self.assertEqual(a_n, a_o)
                self.assertFalse(o_t.routed_to_slow())
                self.assertEqual(estimate_step_ops(n_t), estimate_step_ops(o_t))
                n_t.observe_feedback(x, a_n, rs[a_n])
                self.assertFalse(o_t.observe_feedback(x, a_o, rs[a_o]))
                self.assertEqual(n_t.W, o_t.W_fast)
                self.assertEqual(n_t.n, o_t.n_fast)

    def test_multiplicity_correction_and_exploration_reopening(self):
        # Improvement 1: skill bank threshold = l_gate + mult_c * ln(n_skills + 1)
        m = GatedBandit(l_gate=2.0, mult_c=0.6, max_skills=4)
        m.steps = m.warmup_ep
        m.n_skills = 4
        m.W_slow[0][0] = 2.0
        m.skills[0][0][0] = 2.0
        m.llr_fast = 0.0
        sk_thresh = 2.0 + 0.6 * math.log(5)
        mid_llr = 0.5 * (2.0 + sk_thresh)  # >= l_gate but < sk_thresh

        # Mid LLR on skill alone must NOT activate slow routing
        m.llr_mem[0] = 0.0
        m.llr_mem[1] = mid_llr
        self.assertFalse(m.routed_to_slow())
        # Same mid LLR on W_slow DOES activate slow routing
        m.llr_mem[0] = mid_llr
        self.assertTrue(m.routed_to_slow())
        # Crossing sk_thresh on skill activates skill
        m.llr_mem[0] = 0.0
        m.llr_mem[1] = sk_thresh + 0.01
        self.assertTrue(m.routed_to_slow())

        # Improvement 2: shift promotion copies W_shadow -> W_fast AND resets n_fast -> [0,0,0,0]
        m2 = GatedBandit(tau_fast=3, warmup_fast=25)
        m2.W_fast[0] = [1.0] * p5.DIM
        m2.n_fast = [12.0, 5.0, 3.0, 2.0]
        m2.age_fast = 25
        m2.ev_fast = 2
        m2.llr_fast = 1.5
        x = (1,) * p5.DIM
        # Reward 0 contradicts dot(W_fast[0], x) = 6 > 0 -> ev_fast hits 3 -> triggers reset!
        reset = m2.observe_feedback(x, 0, 0)
        self.assertTrue(reset)
        self.assertEqual(m2.n_fast, [0.0] * p5.K_ARMS)
        self.assertEqual(m2.ev_fast, 0)
        self.assertEqual(m2.age_fast, 0)
        self.assertEqual(m2.llr_fast, 0.0)
        self.assertEqual(m2.W_shadow, [[0.0] * p5.DIM for _ in range(p5.K_ARMS)])
        # Promoted W_fast retained the shadow negative update on arm 0
        self.assertLess(m2.W_fast[0][0], 0.0)

    def test_512_byte_budget_and_lossless_roundtrip_all_models(self):
        _, tgt_W, sx, sr, _, tx, _, tr = generate_episode(9004)
        gkw = dict(lr_fast=0.32, decay_fast=0.97, c_ucb=0.15, l_gate=2.0, tau_fast=3, max_skills=4)
        gkw0 = dict(gkw, max_skills=0)

        cases = [
            (RandomBandit(), {}, 3),
            (NoContextBandit(), {}, 65),
            (OracleBandit(tgt_W["revisit"]), {}, 25),
            (OnlineLinearBandit(lr=0.25, decay=0.96, c_ucb=0.15), {"lr": 0.25, "decay": 0.96, "c_ucb": 0.15}, 81),
            (GatedBandit(**gkw0), {"gated_kwargs": gkw0}, 252),
            (GatedBandit(**gkw), {"gated_kwargs": gkw}, None),
        ]
        for model, rkw, exact_bytes in cases:
            for x, rs in zip(sx, sr):
                a = model.choose_action(x)
                model.observe_feedback(x, a, rs[a])
                blob = dump_state(model)
                self.assertLessEqual(len(blob), p5.STATE_BYTES)
                if exact_bytes is not None:
                    self.assertEqual(len(blob), exact_bytes)
            clone = restore_state(dump_state(model), **rkw)
            self.assertEqual(dump_state(clone), dump_state(model))
            for x, rs in zip(tx, tr["revisit"]):
                a_c = clone.choose_action(x)
                a_m = model.choose_action(x)
                self.assertEqual(a_c, a_m)
                clone.observe_feedback(x, a_c, rs[a_c])
                model.observe_feedback(x, a_m, rs[a_m])
                b_c = dump_state(clone)
                b_m = dump_state(model)
                self.assertEqual(b_c, b_m)
                self.assertLessEqual(len(b_m), p5.STATE_BYTES)

        # Explicitly verify max-skills peak size == 476 <= 512 bytes
        gm_full = GatedBandit(**gkw)
        gm_full.n_skills = p5.GATED_MAX_SKILLS
        full_blob = dump_state(gm_full)
        self.assertEqual(len(full_blob), 476)
        self.assertLessEqual(len(full_blob), p5.STATE_BYTES)
        self.assertEqual(dump_state(restore_state(full_blob, gated_kwargs=gkw)), full_blob)

    def test_restore_state_and_dump_state_negative_cases(self):
        valid_mat = b"\x00" * (2 * MAT_SIZE)
        bad_mat = struct.pack(f">{MAT_SIZE}h", MAX_Q_WEIGHT + 1, *([0] * (MAT_SIZE - 1)))
        bad_mat_neg = struct.pack(f">{MAT_SIZE}h", -(MAX_Q_WEIGHT + 1), *([0] * (MAT_SIZE - 1)))
        valid_n = struct.pack(f">{p5.K_ARMS}d", 0.0, 0.0, 0.0, 0.0)
        bad_blobs = [
            "not-bytes",
            b"",
            b"\x01" * (p5.STATE_BYTES + 1),
            b"\x99\x00",
            # RandomBandit: wrong length
            struct.pack(">BB", TAG_RANDOM, 0),
            struct.pack(">BI", TAG_RANDOM, 0),
            # NoContextBandit: wrong length, NaN/Inf, negative n, negative r, r > n
            struct.pack(">B4d", TAG_NOCONTEXT, 0.0, 0.0, 0.0, 0.0),
            struct.pack(">B8d", TAG_NOCONTEXT, float("nan"), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            struct.pack(">B8d", TAG_NOCONTEXT, float("inf"), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            struct.pack(">B8d", TAG_NOCONTEXT, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            struct.pack(">B8d", TAG_NOCONTEXT, 1.0, 0.0, 0.0, 0.0, -0.1, 0.0, 0.0, 0.0),
            struct.pack(">B8d", TAG_NOCONTEXT, 1.0, 0.0, 0.0, 0.0, 1.5, 0.0, 0.0, 0.0),
            # OracleBandit: wrong length, invalid entries 0 / 2
            struct.pack(">B4b", TAG_ORACLE, 1, 1, 1, 1),
            struct.pack(f">B{MAT_SIZE}b", TAG_ORACLE, *([1] * (MAT_SIZE - 1) + [0])),
            struct.pack(f">B{MAT_SIZE}b", TAG_ORACLE, *([1] * (MAT_SIZE - 1) + [2])),
            # OnlineLinearBandit: wrong length, negative/NaN n, out-of-range weight
            struct.pack(">B4d", TAG_LINEAR, 0.0, 0.0, 0.0, 0.0),
            struct.pack(">B4d", TAG_LINEAR, -0.1, 0.0, 0.0, 0.0) + valid_mat,
            struct.pack(">B4d", TAG_LINEAR, float("nan"), 0.0, 0.0, 0.0) + valid_mat,
            struct.pack(">B", TAG_LINEAR) + valid_n + bad_mat,
            struct.pack(">B", TAG_LINEAR) + valid_n + bad_mat_neg,
            # GatedBandit: truncated header, max_skills>4, n_skills>max_skills, bad next_slot,
            # length mismatch, negative/NaN n_fast, NaN/negative/over-cap LLR, out-of-range weight
            struct.pack(">BB", TAG_GATED, 4),
            struct.pack(">BBBBBBHHH", TAG_GATED, 5, 0, 0, 0, 0, 0, 0, 0)
            + valid_n
            + struct.pack(">7d", *([0.0] * 7))
            + valid_mat * 4,
            struct.pack(">BBBBBBHHH", TAG_GATED, 2, 3, 0, 0, 0, 0, 0, 0)
            + valid_n
            + struct.pack(">4d", *([0.0] * 4))
            + valid_mat * 7,
            struct.pack(">BBBBBBHHH", TAG_GATED, 0, 0, 1, 0, 0, 0, 0, 0)
            + valid_n
            + struct.pack(">2d", 0.0, 0.0)
            + valid_mat * 4,
            struct.pack(">BBBBBBHHH", TAG_GATED, 4, 0, 4, 0, 0, 0, 0, 0)
            + valid_n
            + struct.pack(">6d", *([0.0] * 6))
            + valid_mat * 4,
            struct.pack(">BBBBBBHHH", TAG_GATED, 0, 0, 0, 0, 0, 0, 0, 0)
            + valid_n
            + struct.pack(">2d", 0.0, 0.0)
            + valid_mat * 3,
            struct.pack(">BBBBBBHHH", TAG_GATED, 0, 0, 0, 0, 0, 0, 0, 0)
            + struct.pack(">4d", -1.0, 0.0, 0.0, 0.0)
            + struct.pack(">2d", 0.0, 0.0)
            + valid_mat * 4,
            struct.pack(">BBBBBBHHH", TAG_GATED, 0, 0, 0, 0, 0, 0, 0, 0)
            + struct.pack(">4d", float("inf"), 0.0, 0.0, 0.0)
            + struct.pack(">2d", 0.0, 0.0)
            + valid_mat * 4,
            struct.pack(">BBBBBBHHH", TAG_GATED, 0, 0, 0, 0, 0, 0, 0, 0)
            + valid_n
            + struct.pack(">2d", float("nan"), 0.0)
            + valid_mat * 4,
            struct.pack(">BBBBBBHHH", TAG_GATED, 0, 0, 0, 0, 0, 0, 0, 0)
            + valid_n
            + struct.pack(">2d", -0.1, 0.0)
            + valid_mat * 4,
            struct.pack(">BBBBBBHHH", TAG_GATED, 0, 0, 0, 0, 0, 0, 0, 0)
            + valid_n
            + struct.pack(">2d", 99.0, 0.0)
            + valid_mat * 4,
            struct.pack(">BBBBBBHHH", TAG_GATED, 0, 0, 0, 0, 0, 0, 0, 0)
            + valid_n
            + struct.pack(">2d", 0.0, 0.0)
            + bad_mat
            + valid_mat * 3,
        ]
        for blob in bad_blobs:
            with self.subTest(blob=blob):
                with self.assertRaises(ValueError):
                    restore_state(blob)

        # dump_state rejects corrupted in-memory models cleanly
        rb = RandomBandit()
        rb.step = 70000
        with self.assertRaises(ValueError):
            dump_state(rb)

        nc = NoContextBandit()
        nc.n[0] = 1.0
        nc.r[0] = 2.0
        with self.assertRaises(ValueError):
            dump_state(nc)

        ol = OnlineLinearBandit()
        ol.n[0] = -1.0
        with self.assertRaises(ValueError):
            dump_state(ol)

        gm = GatedBandit()
        gm.ev_fast = 256
        with self.assertRaises(ValueError):
            dump_state(gm)

        gm2 = GatedBandit()
        gm2.llr_fast = 999.0
        with self.assertRaises(ValueError):
            dump_state(gm2)

        with self.assertRaises(TypeError):
            dump_state(object())

    def test_selection_tie_breaking_and_report_determinism(self):
        # Verify frozen DEV tie-breaking rules explicitly
        sc_reg = {(0.25, 0.15): 500.0, (0.15, 0.30): 500.0, (0.15, 0.15): 500.0}
        self.assertEqual(
            min(sc_reg, key=lambda pair: (sc_reg[pair], pair[0], pair[1])),
            (0.15, 0.15),
        )
        nt_reg = {(0.25, 0.94, 0.15): 600.0, (0.25, 0.98, 0.30): 600.0, (0.15, 0.98, 0.15): 600.0}
        self.assertEqual(
            min(nt_reg, key=lambda trp: (nt_reg[trp], -trp[1], trp[0], trp[2])),
            (0.15, 0.98, 0.15),
        )
        gm_reg = {(0.95, 2.0, 3): 550.0, (0.985, 2.0, 3): 550.0, (0.985, 2.4, 4): 550.0}
        self.assertEqual(
            min(gm_reg, key=lambda trp: (gm_reg[trp], -trp[0], -trp[1], -trp[2])),
            (0.985, 2.4, 4),
        )

        # Order invariance and completeness check on sandbox seeds 9000..9002
        sel = dict(
            scratch_lr=0.25,
            scratch_ucb=0.15,
            naive_lr=0.25,
            naive_decay=0.96,
            naive_ucb=0.15,
            gated_lr_fast=p5.GATED_LR_FAST,
            gated_ucb=p5.GATED_UCB,
            gated_decay_fast=0.985,
            gated_l_gate=2.0,
            gated_tau_fast=3,
        )
        seeds = range(9000, 9003)
        recs = [r for s in seeds for r in evaluate_seed(s, sel)]
        rep1 = report(recs, sel, seeds=seeds)
        rep2 = report(recs[::-1], sel, seeds=seeds)
        self.assertEqual(rep1, rep2)
        self.assertIn("W/T/L=", rep1)
        self.assertIn("criteria ", rep1)
        self.assertIn("verdict ", rep1)
        with self.assertRaises(ValueError):
            report(recs[:-1], sel, seeds=seeds)

    def test_invalid_model_inputs(self):
        with self.assertRaises(ValueError):
            NoContextBandit(decay=0.0)
        with self.assertRaises(ValueError):
            NoContextBandit(c_ucb=-0.1)
        with self.assertRaises(ValueError):
            OnlineLinearBandit(lr=0.0)
        with self.assertRaises(ValueError):
            OnlineLinearBandit(decay=1.5)
        with self.assertRaises(ValueError):
            OnlineLinearBandit(c_ucb=float("nan"))
        with self.assertRaises(ValueError):
            GatedBandit(max_skills=p5.GATED_MAX_SKILLS + 1)
        with self.assertRaises(ValueError):
            GatedBandit(tau_fast=0)
        with self.assertRaises(ValueError):
            GatedBandit(gate_enabled=1)
        with self.assertRaises(ValueError):
            OracleBandit(((1, 1, 1, 1, 1, 1),))

        m = GatedBandit()
        with self.assertRaises(ValueError):
            m.choose_action((1, -1))
        with self.assertRaises(ValueError):
            m.choose_action((1, 1, 1, 1, 1, 0))
        with self.assertRaises(ValueError):
            m.choose_action((True, 1, 1, 1, 1, 1))
        with self.assertRaises(ValueError):
            m.observe_feedback((1,) * p5.DIM, 4, 1)
        with self.assertRaises(ValueError):
            m.observe_feedback((1,) * p5.DIM, True, 1)
        with self.assertRaises(ValueError):
            m.observe_feedback((1,) * p5.DIM, 0, 2)
        with self.assertRaises(ValueError):
            m.observe_feedback((1,) * p5.DIM, 0, True)
