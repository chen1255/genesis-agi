import math
import struct
import unittest
from collections import deque

from genesis import experiment as e1
from genesis import protocol as p2
from genesis import protocol3 as p3
from genesis import protocol4 as p4
from genesis import protocol5a as p5a
from genesis import protocol5b as p5b
from genesis.e005b import (
    derive_rng,
    eval_probe,
    evaluate_seed,
    generate_episode,
    make_env_spec,
    report,
    run,
    run_source,
    run_target,
)
from genesis.world import (
    MAX_Q_VAL,
    MF_SIZE,
    SIMP_BYTES,
    TAB_SIZE,
    TAG_GATED,
    TAG_MODEL_FREE,
    TAG_ORACLE,
    TAG_RANDOM,
    TAG_TABULAR,
    ZA_SIZE,
    GatedWorld,
    ModelFreeQ,
    OracleWorld,
    RandomWorld,
    TabularWorld,
    dump_state,
    estimate_step_ops,
    move_from_transition,
    regime_to_probs,
    restore_state,
)


def _shortest_safe_path(start, goal, hazards):
    q = deque([(start, 0)])
    vis = {start}
    while q:
        s, d = q.popleft()
        if s == goal:
            return d
        for m in (1, 2, 3, 4):
            ns = p5b.NEXT_STATE[s][m]
            if ns not in vis and ns not in hazards:
                vis.add(ns)
                q.append((ns, d + 1))
    return None


class TestE005b(unittest.TestCase):
    def test_all_project_seeds_disjoint(self):
        self.assertEqual(set(p5b.SANDBOX), set(p5a.SANDBOX))
        self.assertEqual(set(p5b.SANDBOX), set(p4.SANDBOX))
        partitions = [
            set(e1.SEEDS),
            set(p2.DEV),
            set(p2.TEST),
            set(p3.DEV),
            set(p3.TEST),
            set(p4.DEV),
            set(p4.TEST),
            set(p5a.DEV),
            set(p5a.TEST),
            set(p5b.DEV),
            set(p5b.TEST),
            set(p5b.SANDBOX),
        ]
        self.assertEqual(sum(len(s) for s in partitions), len(set().union(*partitions)))

    def test_grid_symmetry_and_physics_invariants(self):
        self.assertEqual([p5b.ZONE_OF.count(z) for z in range(p5b.N_ZONES)], [6, 6, 6])
        for s in range(p5b.N_STATES):
            self.assertEqual(len(set(p5b.NEXT_STATE[s])), p5b.N_MOVES)

        def ag(A, B):
            return sum(a == b for ra, rb in zip(A, B) for a, b in zip(ra, rb))

        for seed in (9000, 9001, 9002, 9003):
            start, goal, hazards, src_regs, tgt_regs = make_env_spec(seed)
            self.assertNotIn(goal, hazards)
            self.assertNotIn(start, hazards)
            self.assertEqual(len(hazards), 4)
            self.assertEqual(_shortest_safe_path(start, goal, hazards), 4)
            for s in range(p5b.N_STATES):
                if s not in hazards:
                    self.assertIsNotNone(_shortest_safe_path(s, goal, hazards))

            self.assertEqual(tgt_regs["revisit"], src_regs[0])
            for name, exp_ag, exp_slot in (
                ("related", [0, 8, 8, 8], 2),
                ("unrelated", [0, 4, 4, 4], 1),
                ("inverted", [0, 0, 0, 0], 0),
                ("revisit", [12, 0, 0, 0], 1),
            ):
                T = tgt_regs[name]
                self.assertEqual([ag(T, S) for S in src_regs], exp_ag)
                slots = [
                    sum(S[z][a] == T[z][a] for S in src_regs)
                    for z in range(p5b.N_ZONES)
                    for a in range(p5b.N_ACTIONS)
                ]
                self.assertEqual(slots, [exp_slot] * ZA_SIZE)
                if name != "revisit":
                    self.assertNotIn(T, src_regs)

        # Verify Oracle rollout TV error is identically 0.0 and NLL matches entropy
        _, _, _, _, tgt_regs, _, _, _, probe = generate_episode(9000)
        for sc in p5b.SCENARIOS:
            om = OracleWorld(tgt_regs[sc])
            P_t = regime_to_probs(tgt_regs[sc])
            nll, tv = eval_probe(om, P_t, probe[sc])
            self.assertEqual(tv, 0.0)
            self.assertGreater(nll, 0.4)
            self.assertLess(nll, 1.3)

    def test_causal_readonly_predict_next_and_choose_action(self):
        start, goal, hazards, _, tgt_regs, _, _, _, probe = generate_episode(9001)
        models = [
            RandomWorld(),
            ModelFreeQ(lr=0.25, c_exp=0.20),
            TabularWorld(decay=0.95, c_exp=0.20),
            GatedWorld(),
            OracleWorld(tgt_regs["related"]),
        ]
        for m in models:
            before = dump_state(m)
            dist = m.predict_next(start, 0)
            self.assertEqual(len(dist), p5b.N_STATES)
            self.assertAlmostEqual(sum(dist), 1.0, places=9)
            self.assertTrue(all(p >= 0.0 for p in dist))
            a0 = m.choose_action(start, goal, hazards)
            for _ in range(4):
                self.assertEqual(m.choose_action(start, goal, hazards), a0)
            # eval_probe must also be strictly read-only
            eval_probe(m, regime_to_probs(tgt_regs["related"]), probe["related"])
            self.assertEqual(dump_state(m), before)

        # Fresh tie-breaking strictly picks action 0
        for m in (RandomWorld(), ModelFreeQ(), TabularWorld(), GatedWorld()):
            self.assertEqual(m.choose_action(start, goal, hazards), 0)

    def test_shuffled_and_probe_rng_independence(self):
        ep1 = generate_episode(9000)
        ep2 = generate_episode(9000)
        self.assertEqual(ep1, ep2)
        _, _, _, _, _, src_u, src_shuf, tgt_u, _ = ep1
        self.assertEqual(len(src_u), 4 * p5b.SRC_LEN)
        self.assertEqual(len(src_shuf), len(src_u))
        for perm in src_shuf:
            self.assertEqual(sorted(perm), [0, 1, 2, 3])
        self.assertTrue(any(perm != (0, 1, 2, 3) for perm in src_shuf))
        # Target stream strictly independent of source/shuffle
        rng_tgt = derive_rng(9000, "target")
        self.assertEqual(tgt_u, tuple(rng_tgt.random() for _ in range(p5b.TGT_LEN)))

    def test_state_isolation(self):
        ns = p5b.NEXT_STATE[0][1]
        for cls in (RandomWorld, ModelFreeQ, TabularWorld, GatedWorld):
            a, b = cls(), cls()
            a.update((0, 0, -0.02, ns), goal=9)
            self.assertNotEqual(dump_state(a), dump_state(b))
            self.assertEqual(dump_state(b), dump_state(cls()))

    def test_gated_off_ablation_matches_decay_table_exactly(self):
        start, goal, hazards, src_regs, tgt_regs, src_u, _, tgt_u, probe = generate_episode(9003)
        dec, c_exp = 0.93, 0.20
        tab = TabularWorld(decay=dec, alpha=p5b.ALPHA_SMOOTH, c_exp=c_exp)
        off = GatedWorld(decay_fast=dec, alpha=p5b.ALPHA_SMOOTH, c_exp=c_exp, gate_enabled=False)

        tb, tpk = run_source(tab, start, goal, hazards, src_regs, src_u)
        ob, opk = run_source(off, start, goal, hazards, src_regs, src_u)
        self.assertEqual(tab.C, off.fast)

        for sc in p5b.SCENARIOS:
            t_m = restore_state(tb, decay=dec, alpha=p5b.ALPHA_SMOOTH, c_exp=c_exp)
            o_m = restore_state(
                ob,
                gated_kwargs=dict(decay_fast=dec, alpha=p5b.ALPHA_SMOOTH, c_exp=c_exp, gate_enabled=False),
            )
            res_t = run_target(t_m, start, goal, hazards, tgt_regs[sc], tgt_u, probe_trajs=probe[sc], src_peak=tpk)
            res_o = run_target(o_m, start, goal, hazards, tgt_regs[sc], tgt_u, probe_trajs=probe[sc], src_peak=opk)
            # Metrics nll40, tv40, ret40, nll120, tv120, ret120 and ops_total must match bit-for-bit
            self.assertEqual(res_t[:6], res_o[:6])
            self.assertEqual(res_t[9], res_o[9])
            self.assertEqual(res_o[7], 0)  # resets == 0
            self.assertEqual(res_o[8], 0)  # slow_steps == 0
            self.assertEqual(t_m.C, o_m.fast)

    def test_modular_zone_reset_coordinated_trigger_and_skill_protection(self):
        # 1. Single-zone modular reset wipes ONLY zone 2, preserving zones 0 and 1
        m = GatedWorld(tau_fast=4, tau_global=6, warmup_zone=6, decay_fast=1.0)
        for z in range(p5b.N_ZONES):
            m.fast[z][0][1] = 10.0  # predicts move 1 (N)
            m.age_zone[z] = 10
        m.ev_zone = [0, 0, 3]
        # Pick a state in zone 2: (0, 2) -> state 2, ZONE_OF[2] == 2
        s_z2 = 2
        self.assertEqual(p5b.ZONE_OF[s_z2], 2)
        ns_wrong = p5b.NEXT_STATE[s_z2][2]  # move 2 (S) != 1 -> ev_zone[2] hits 4
        reset = m.update((s_z2, 0, -0.02, ns_wrong), goal=9)
        self.assertTrue(reset)
        self.assertEqual(m.ev_zone[2], 0)
        self.assertEqual(m.fast[0][0][1], 10.0)  # zone 0 intact!
        self.assertEqual(m.fast[1][0][1], 10.0)  # zone 1 intact!
        self.assertEqual(m.fast[2][0][1], 0.0)   # stale move 1 wiped in zone 2!
        self.assertEqual(m.fast[2][0][2], 1.0)   # shadow move 2 promoted in zone 2!

        # 2. Coordinated global trigger resets all zones with ev>=2, leaves ev<2 intact
        m2 = GatedWorld(tau_fast=4, tau_global=6, warmup_zone=6, decay_fast=1.0)
        for z in range(p5b.N_ZONES):
            m2.fast[z][0][1] = 10.0
            m2.age_zone[z] = 10
        m2.ev_zone = [3, 2, 0]
        s_z0 = 0
        self.assertEqual(p5b.ZONE_OF[s_z0], 0)
        reset2 = m2.update((s_z0, 0, -0.02, p5b.NEXT_STATE[s_z0][2]), goal=9)
        self.assertTrue(reset2)
        self.assertEqual(m2.ev_zone, [0, 0, 0])
        self.assertEqual(m2.fast[0][0][1], 0.0)   # reset
        self.assertEqual(m2.fast[1][0][1], 0.0)   # reset
        self.assertEqual(m2.fast[2][0][1], 10.0)  # intact (ev was 0 < 2)!

        # 3. Multiplicity correction: skill requires l_gate + mult_c * ln(n_skills + 1)
        m3 = GatedWorld(l_gate=2.2, mult_c=0.8, max_skills=4)
        m3.steps = m3.warmup_ep
        m3.n_skills = 4
        m3.llr_fast = 0.0
        sk_thresh = 2.2 + 0.8 * math.log(5)
        mid = 0.5 * (2.2 + sk_thresh)
        m3.llr_mem[0] = 0.0
        m3.llr_mem[1] = mid
        self.assertFalse(m3.routed_to_slow())
        m3.llr_mem[0] = mid
        self.assertTrue(m3.routed_to_slow())
        m3.llr_mem[0] = 0.0
        m3.llr_mem[1] = sk_thresh + 0.01
        self.assertTrue(m3.routed_to_slow())

        # 4. Active skill eviction protection skips slot 0 when llr_mem[1] >= 0.5 * l_gate
        m4 = GatedWorld(l_gate=2.2, max_skills=4)
        m4.n_skills = 4
        m4.next_slot = 0
        # Make each slot distinct so dedup won't merge
        for k in range(4):
            for z in range(p5b.N_ZONES):
                for a in range(p5b.N_ACTIONS):
                    row = [0.0] * p5b.N_MOVES
                    row[k + 1] = 1.0
                    m4.skills[k][z][a] = row
        # Set ep to stay (move 0), distinct from all 4 slots (TV = 1.0)
        for z in range(p5b.N_ZONES):
            for a in range(p5b.N_ACTIONS):
                m4.ep[z][a] = [20, 0, 0, 0, 0]
        m4.llr_mem[1] = 2.5  # slot 0 is actively matching!
        saved_slot0 = [list(r) for zz in m4.skills[0] for r in zz]
        m4._save_skill()
        after_slot0 = [list(r) for zz in m4.skills[0] for r in zz]
        self.assertEqual(saved_slot0, after_slot0)  # slot 0 protected!
        self.assertGreater(m4.skills[1][0][0][0], 0.8)  # evicted slot 1 instead!

    def test_640_byte_budget_and_lossless_roundtrip_all_models(self):
        start, goal, hazards, src_regs, tgt_regs, src_u, _, tgt_u, _ = generate_episode(9004)
        gkw = dict(decay_fast=0.995, alpha=p5b.ALPHA_SMOOTH, c_exp=0.20, l_gate=2.2, max_skills=4)
        gkw0 = dict(gkw, max_skills=0)

        cases = [
            (RandomWorld(), {}, 3),
            (OracleWorld(tgt_regs["revisit"]), {}, 13),
            (TabularWorld(decay=0.93, c_exp=0.20), {"decay": 0.93, "c_exp": 0.20}, 121),
            (ModelFreeQ(lr=0.25, c_exp=0.20), {"mf_lr": 0.25, "mf_cexp": 0.20}, 289),
            (GatedWorld(**gkw0), {"gated_kwargs": gkw0}, 322),
            (GatedWorld(**gkw), {"gated_kwargs": gkw}, None),
        ]
        for model, rkw, exact_bytes in cases:
            blob, peak = run_source(model, start, goal, hazards, src_regs, src_u)
            self.assertLessEqual(peak, p5b.STATE_BYTES)
            if exact_bytes is not None:
                self.assertEqual(len(blob), exact_bytes)
            clone = restore_state(blob, **rkw)
            self.assertEqual(dump_state(clone), blob)
            # Step both identically on revisit target phase
            P_t = regime_to_probs(tgt_regs["revisit"])
            s = start
            for t in range(40):
                a_c = clone.choose_action(s, goal, hazards)
                a_m = model.choose_action(s, goal, hazards)
                self.assertEqual(a_c, a_m)
                m_idx = 0
                acc = 0.0
                pr = P_t[p5b.ZONE_OF[s]][a_m]
                for mm in range(p5b.N_MOVES):
                    acc += pr[mm]
                    if tgt_u[t] < acc or mm == p5b.N_MOVES - 1:
                        m_idx = mm
                        break
                ns = p5b.NEXT_STATE[s][m_idx]
                r = p5b.GOAL_REW if ns == goal else (p5b.HAZ_REW if ns in hazards else p5b.STEP_COST)
                clone.update((s, a_c, r, ns), goal=goal)
                model.update((s, a_m, r, ns), goal=goal)
                bc = dump_state(clone)
                bm = dump_state(model)
                self.assertEqual(bc, bm)
                self.assertLessEqual(len(bm), p5b.STATE_BYTES)
                s = start if ns == goal else ns

        # Explicitly verify max-skills peak size == 546 <= 640 bytes
        gw_full = GatedWorld(**gkw)
        gw_full.n_skills = p5b.GATED_MAX_SKILLS
        full_blob = dump_state(gw_full)
        self.assertEqual(len(full_blob), 546)
        self.assertLessEqual(len(full_blob), p5b.STATE_BYTES)
        self.assertEqual(dump_state(restore_state(full_blob, gated_kwargs=gkw)), full_blob)

    def test_restore_state_and_dump_state_negative_cases(self):
        valid_60h = b"\x00" * (2 * TAB_SIZE)
        valid_60b = b"\x00" * TAB_SIZE
        valid_simp = bytes([51] * SIMP_BYTES)
        bad_simp = bytes([100, 100, 100, 0] + [51] * (SIMP_BYTES - 4))  # sum 300 > 255
        hdr0 = struct.pack(">BBBBBBBBHHHHH", TAG_GATED, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
        llr0 = struct.pack(">2d", 0.0, 0.0)

        bad_blobs = [
            "not-bytes",
            b"",
            b"\x01" * (p5b.STATE_BYTES + 1),
            b"\x99\x00",
            # RandomWorld wrong length
            struct.pack(">BB", TAG_RANDOM, 0),
            struct.pack(">BI", TAG_RANDOM, 0),
            # ModelFreeQ wrong length & out-of-range Q
            struct.pack(">B2h", TAG_MODEL_FREE, 0, 0),
            struct.pack(f">B{MF_SIZE}h{MF_SIZE}H", TAG_MODEL_FREE, MAX_Q_VAL + 1, *([0] * (2 * MF_SIZE - 1))),
            struct.pack(f">B{MF_SIZE}h{MF_SIZE}H", TAG_MODEL_FREE, -(MAX_Q_VAL + 1), *([0] * (2 * MF_SIZE - 1))),
            # OracleWorld wrong length & invalid directions 0 / 5
            struct.pack(">B3B", TAG_ORACLE, 1, 2, 3),
            struct.pack(f">B{ZA_SIZE}B", TAG_ORACLE, *([1] * (ZA_SIZE - 1) + [0])),
            struct.pack(f">B{ZA_SIZE}B", TAG_ORACLE, *([1] * (ZA_SIZE - 1) + [5])),
            # TabularWorld wrong length
            struct.pack(">B2H", TAG_TABULAR, 0, 0),
            # GatedWorld: truncated header, max_skills>4, n_skills>max_skills, bad next_slot,
            # length mismatch, NaN/negative/over-cap LLR, corrupted simplex row > 255
            struct.pack(">BB", TAG_GATED, 4),
            struct.pack(">BBBBBBBBHHHHH", TAG_GATED, 5, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
            + struct.pack(">7d", *([0.0] * 7)) + valid_60h + valid_60b + valid_60b + valid_simp,
            struct.pack(">BBBBBBBBHHHHH", TAG_GATED, 2, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
            + struct.pack(">4d", *([0.0] * 4)) + valid_60h + valid_60b + valid_60b + valid_simp * 4,
            struct.pack(">BBBBBBBBHHHHH", TAG_GATED, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0)
            + llr0 + valid_60h + valid_60b + valid_60b + valid_simp,
            struct.pack(">BBBBBBBBHHHHH", TAG_GATED, 4, 0, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0)
            + struct.pack(">6d", *([0.0] * 6)) + valid_60h + valid_60b + valid_60b + valid_simp,
            hdr0 + llr0 + valid_60h + valid_60b,
            hdr0 + struct.pack(">2d", float("nan"), 0.0) + valid_60h + valid_60b + valid_60b + valid_simp,
            hdr0 + struct.pack(">2d", -0.1, 0.0) + valid_60h + valid_60b + valid_60b + valid_simp,
            hdr0 + struct.pack(">2d", 99.0, 0.0) + valid_60h + valid_60b + valid_60b + valid_simp,
            hdr0 + llr0 + valid_60h + valid_60b + valid_60b + bad_simp,
        ]
        for blob in bad_blobs:
            with self.subTest(blob=blob):
                with self.assertRaises(ValueError):
                    restore_state(blob)

        # Corrupted in-memory models cleanly rejected by dump_state
        rw = RandomWorld()
        rw.step = 70000
        with self.assertRaises(ValueError):
            dump_state(rw)

        mf = ModelFreeQ()
        mf.Q[0][0] = float("inf")
        with self.assertRaises(ValueError):
            dump_state(mf)

        tw = TabularWorld()
        tw.C[0][0][0] = -1.0
        with self.assertRaises(ValueError):
            dump_state(tw)

        gw = GatedWorld()
        gw.ev_zone[0] = 300
        with self.assertRaises(ValueError):
            dump_state(gw)

        gw2 = GatedWorld()
        gw2.llr_fast = 999.0
        with self.assertRaises(ValueError):
            dump_state(gw2)

        with self.assertRaises(TypeError):
            dump_state(object())

    def test_selection_tie_breaking_and_report_determinism(self):
        # Verify frozen DEV tie-breaking rules
        mf_r = {(0.40, 0.20): 10.0, (0.25, 0.40): 10.0, (0.25, 0.20): 10.0}
        self.assertEqual(max(mf_r, key=lambda p: (mf_r[p], -p[0], -p[1])), (0.25, 0.20))
        sc_r = {0.15: 10.0, 0.25: 10.0}
        self.assertEqual(max(sc_r, key=lambda c: (sc_r[c], -c)), 0.15)
        dc_r = {(0.93, 0.20): 10.0, (0.97, 0.35): 10.0, (0.97, 0.20): 10.0}
        self.assertEqual(max(dc_r, key=lambda p: (dc_r[p], p[0], -p[1])), (0.97, 0.20))
        gw_r = {(0.99, 2.2, 0.20): 10.0, (0.995, 2.6, 0.35): 10.0, (0.995, 2.6, 0.20): 10.0}
        self.assertEqual(max(gw_r, key=lambda t: (gw_r[t], t[0], t[1], -t[2])), (0.995, 2.6, 0.20))

        # Order invariance, completeness, and parallel worker determinism on sandbox seeds 9000..9003
        sel = dict(
            mf_lr=0.25,
            mf_cexp=0.20,
            scratch_cexp=0.25,
            decay=0.93,
            decay_cexp=0.20,
            gated_decay_fast=0.995,
            gated_l_gate=2.2,
            gated_cexp=0.20,
        )
        seeds = range(9000, 9004)
        recs1 = list(run(sel, seeds=seeds, workers=1))
        recs2 = list(run(sel, seeds=seeds, workers=2))
        self.assertEqual(recs1, recs2)
        rep1 = report(recs1, sel, seeds=seeds)
        rep2 = report(recs1[::-1], sel, seeds=seeds)
        self.assertEqual(rep1, rep2)
        self.assertIn("W/T/L=", rep1)
        self.assertIn("criteria ", rep1)
        self.assertIn("verdict ", rep1)
        with self.assertRaises(ValueError):
            report(recs1[:-1], sel, seeds=seeds)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            ModelFreeQ(lr=0.0)
        with self.assertRaises(ValueError):
            TabularWorld(decay=0.0)
        with self.assertRaises(ValueError):
            TabularWorld(alpha=0.0)
        with self.assertRaises(ValueError):
            GatedWorld(max_skills=p5b.GATED_MAX_SKILLS + 1)
        with self.assertRaises(ValueError):
            GatedWorld(gate_enabled=1)
        with self.assertRaises(ValueError):
            OracleWorld(((1, 2, 3, 4),))
        with self.assertRaises(ValueError):
            OracleWorld(((0, 2, 3, 4), (1, 2, 3, 4), (1, 2, 3, 4)))

        # Unreachable 2-step jump rejected
        with self.assertRaises(ValueError):
            move_from_transition(0, 9)

        m = GatedWorld()
        with self.assertRaises(ValueError):
            m.choose_action(18, 9, frozenset({1}))
        with self.assertRaises(ValueError):
            m.choose_action(0, 9, frozenset({9}))  # goal in hazards
        with self.assertRaises(ValueError):
            m.update((0, 0, -0.02, 9), goal=9)  # unreachable transition
        with self.assertRaises(ValueError):
            m.update((0, 4, -0.02, 0), goal=9)  # invalid action
        with self.assertRaises(ValueError):
            m.update((0, 0, float("nan"), 0), goal=9)  # non-finite reward
        with self.assertRaises(ValueError):
            m.update((0, 0, True, 0), goal=9)  # bool reward
