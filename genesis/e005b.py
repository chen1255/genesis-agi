"""Reproducible E005b dynamic world model DEV selection, TEST evaluation, --check, and --bench."""
import argparse
import csv
import hashlib
import io
import json
import math
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean, stdev

from genesis import protocol5b as p5b
from genesis.world import (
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

OUT = Path("results/e005b")
MODELS = (
    "random",
    "model_free",
    "scratch",
    "shuffled",
    "static_table",
    "decay_table",
    "gated_nosk",
    "gated_world",
    "oracle",
)
HEADER = (
    "seed scenario model nll40 tv40 ret40 nll120 tv120 ret120 peak_B resets slow_steps ops_total".split()
)
DEFAULT_WORKERS = min(4, os.cpu_count() or 1)


def derive_rng(seed, tag):
    """Derive an independent deterministic 64-bit RNG stream for (seed, tag)."""
    digest = hashlib.sha256(f"e005b:{seed}:{tag}".encode("ascii")).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def make_env_spec(seed):
    """Build per-seed toroidally shifted grid layout and action/zone-permuted physics regimes."""
    rng = derive_rng(seed, "task")
    dr0 = rng.randrange(p5b.ROWS)
    dc0 = rng.randrange(p5b.COLS)

    def shift(rc):
        r, c = rc
        return ((r + dr0) % p5b.ROWS) * p5b.COLS + ((c + dc0) % p5b.COLS)

    start = shift(p5b.CANON_START)
    goal = shift(p5b.CANON_GOAL)
    hazards = frozenset(shift(rc) for rc in p5b.CANON_HAZARDS)

    a_perm = list(range(p5b.N_ACTIONS))
    rng.shuffle(a_perm)
    z_perm = list(range(p5b.N_ZONES))
    rng.shuffle(z_perm)

    def build_regime(canon_reg):
        out = [[0] * p5b.N_ACTIONS for _ in range(p5b.N_ZONES)]
        for z in range(p5b.N_ZONES):
            dst_z = z_perm[z]
            for a in range(p5b.N_ACTIONS):
                dst_a = a_perm[a]
                out[dst_z][dst_a] = canon_reg[z][a]
        return tuple(tuple(row) for row in out)

    src_regs = tuple(build_regime(r) for r in p5b.SRC_CANON)
    tgt_regs = {sc: build_regime(c) for sc, c in p5b.TGT_CANON.items()}
    return start, goal, hazards, src_regs, tgt_regs


def sample_move(u, probs):
    acc = 0.0
    for m in range(p5b.N_MOVES - 1):
        acc += probs[m]
        if u < acc:
            return m
    return p5b.N_MOVES - 1


def generate_episode(seed):
    """Generate independent source, shuffled-action, target, and unseen probe streams."""
    start, goal, hazards, src_regs, tgt_regs = make_env_spec(seed)
    n_src = len(src_regs) * p5b.SRC_LEN

    rng_src = derive_rng(seed, "source")
    src_u = tuple(rng_src.random() for _ in range(n_src))

    rng_shuf = derive_rng(seed, "shuffle")
    src_shuf_aperm = []
    for _ in range(n_src):
        p = list(range(p5b.N_ACTIONS))
        rng_shuf.shuffle(p)
        src_shuf_aperm.append(tuple(p))
    src_shuf_aperm = tuple(src_shuf_aperm)

    rng_tgt = derive_rng(seed, "target")
    tgt_u = tuple(rng_tgt.random() for _ in range(p5b.TGT_LEN))

    rng_probe = derive_rng(seed, "probe")
    probe_starts = [rng_probe.randrange(p5b.N_STATES) for _ in range(p5b.N_PROBE)]
    probe_acts = [
        tuple(rng_probe.randrange(p5b.N_ACTIONS) for _ in range(p5b.ROLLOUT_H))
        for _ in range(p5b.N_PROBE)
    ]
    probe_us = [
        tuple(rng_probe.random() for _ in range(p5b.ROLLOUT_H))
        for _ in range(p5b.N_PROBE)
    ]
    probe_trajs = {}
    for sc in p5b.SCENARIOS:
        P_true = regime_to_probs(tgt_regs[sc])
        trajs = []
        for s0, acts, us in zip(probe_starts, probe_acts, probe_us):
            s = s0
            states = [s]
            for a, u in zip(acts, us):
                m = sample_move(u, P_true[p5b.ZONE_OF[s]][a])
                s = p5b.NEXT_STATE[s][m]
                states.append(s)
            trajs.append((s0, acts, tuple(states)))
        probe_trajs[sc] = tuple(trajs)

    return (
        start,
        goal,
        hazards,
        src_regs,
        tgt_regs,
        src_u,
        src_shuf_aperm,
        tgt_u,
        probe_trajs,
    )


def _check_budget(model):
    blob = dump_state(model)
    size = len(blob)
    if size > p5b.STATE_BYTES:
        raise RuntimeError(f"state budget exceeded: {size} > {p5b.STATE_BYTES}")
    return blob, size


def eval_probe(model, true_P, trajs):
    """Evaluate 1-step NLL on unseen probe transitions and H=5 open-loop rollout TV error."""
    P_mod = model.transition_table()
    nll_sum = 0.0
    n_trans = 0
    tv_sum = 0.0
    n_roll = 0
    zone_of = p5b.ZONE_OF
    next_state = p5b.NEXT_STATE
    log = math.log

    for s0, acts, states in trajs:
        for k, a in enumerate(acts):
            s = states[k]
            ns = states[k + 1]
            m = move_from_transition(s, ns)
            p_pred = P_mod[zone_of[s]][a][m]
            nll_sum -= log(p_pred if p_pred > 1e-9 else 1e-9)
            n_trans += 1

        b_m = [0.0] * 18
        b_t = [0.0] * 18
        b_m[s0] = 1.0
        b_t[s0] = 1.0
        for a in acts:
            nb_m = [0.0] * 18
            nb_t = [0.0] * 18
            for s in range(18):
                bm = b_m[s]
                bt = b_t[s]
                if bm > 0.0 or bt > 0.0:
                    n0, n1, n2, n3, n4 = next_state[s]
                    z = zone_of[s]
                    if bm > 0.0:
                        pm = P_mod[z][a]
                        nb_m[n0] += bm * pm[0]
                        nb_m[n1] += bm * pm[1]
                        nb_m[n2] += bm * pm[2]
                        nb_m[n3] += bm * pm[3]
                        nb_m[n4] += bm * pm[4]
                    if bt > 0.0:
                        pt = true_P[z][a]
                        nb_t[n0] += bt * pt[0]
                        nb_t[n1] += bt * pt[1]
                        nb_t[n2] += bt * pt[2]
                        nb_t[n3] += bt * pt[3]
                        nb_t[n4] += bt * pt[4]
            b_m, b_t = nb_m, nb_t
            diff_sum = 0.0
            for s in range(18):
                d = b_m[s] - b_t[s]
                diff_sum += d if d >= 0.0 else -d
            tv_sum += 0.5 * diff_sum
            n_roll += 1

    return nll_sum / n_trans, tv_sum / n_roll


def _step_env(state, eff_action, reg_P, u, start, goal, hazards):
    m = sample_move(u, reg_P[p5b.ZONE_OF[state]][eff_action])
    ns = p5b.NEXT_STATE[state][m]
    if ns == goal:
        return ns, p5b.GOAL_REW, start
    if ns in hazards:
        return ns, p5b.HAZ_REW, ns
    return ns, p5b.STEP_COST, ns


def run_source(model, start, goal, hazards, src_regs, src_u, shuf_aperms=None):
    """Run hidden-boundary 4-regime source phase enforcing 640-byte state cap at every step."""
    src_P = tuple(regime_to_probs(reg) for reg in src_regs)
    s = start
    peak = 0
    blob = b""
    idx = 0
    for P in src_P:
        for _ in range(p5b.SRC_LEN):
            a = model.choose_action(s, goal, hazards)
            eff_a = shuf_aperms[idx][a] if shuf_aperms is not None else a
            ns, r, next_s = _step_env(s, eff_a, P, src_u[idx], start, goal, hazards)
            model.update((s, a, r, ns), goal=goal)
            blob, size = _check_budget(model)
            if size > peak:
                peak = size
            s = next_s
            idx += 1
    return blob, peak


def run_target(model, start, goal, hazards, tgt_reg, tgt_u, probe_trajs=None, src_peak=0, steps=None):
    """Run target phase, enforcing 640-byte cap every step and evaluating unseen probe at t=40 and t=120."""
    P_t = regime_to_probs(tgt_reg)
    n_steps = p5b.TGT_LEN if steps is None else steps
    s = start
    ret40 = 0.0
    ret_all = 0.0
    peak = src_peak
    resets = 0
    slow_steps = 0
    ops_total = 0
    nll40 = tv40 = nll120 = tv120 = 0.0

    for t in range(n_steps):
        ops_total += estimate_step_ops(model)
        if isinstance(model, GatedWorld) and model.routed_to_slow():
            slow_steps += 1
        a = model.choose_action(s, goal, hazards)
        ns, r, next_s = _step_env(s, a, P_t, tgt_u[t], start, goal, hazards)
        if model.update((s, a, r, ns), goal=goal):
            resets += 1
        _, size = _check_budget(model)
        if size > peak:
            peak = size
        ret_all += r
        if t < p5b.EARLY:
            ret40 += r
        s = next_s
        if probe_trajs is not None and t + 1 == p5b.EARLY:
            nll40, tv40 = eval_probe(model, P_t, probe_trajs)

    if probe_trajs is not None and n_steps >= p5b.TGT_LEN:
        nll120, tv120 = eval_probe(model, P_t, probe_trajs)

    return nll40, tv40, ret40, nll120, tv120, ret_all, peak, resets, slow_steps, ops_total


def _eval_dev_task(task):
    kind, params = task
    episodes = [generate_episode(seed) for seed in p5b.DEV]
    total = 0.0
    if kind == "mf":
        lr, c = params
        for start, goal, hazards, src_regs, tgt_regs, src_u, _, tgt_u, _ in episodes:
            base = ModelFreeQ(lr=lr, c_exp=c)
            blob, _ = run_source(base, start, goal, hazards, src_regs, src_u)
            for sc in p5b.SCENARIOS:
                m = restore_state(blob, mf_lr=lr, mf_cexp=c)
                _, _, r40, *_ = run_target(m, start, goal, hazards, tgt_regs[sc], tgt_u, steps=p5b.EARLY)
                total += r40
    elif kind == "scratch":
        (c,) = params
        for start, goal, hazards, _, tgt_regs, _, _, tgt_u, _ in episodes:
            for sc in p5b.SCENARIOS:
                m = TabularWorld(decay=1.0, alpha=p5b.ALPHA_SMOOTH, c_exp=c)
                _, _, r40, *_ = run_target(m, start, goal, hazards, tgt_regs[sc], tgt_u, steps=p5b.EARLY)
                total += r40
    elif kind == "decay":
        dec, c = params
        for start, goal, hazards, src_regs, tgt_regs, src_u, _, tgt_u, _ in episodes:
            base = TabularWorld(decay=dec, alpha=p5b.ALPHA_SMOOTH, c_exp=c)
            blob, _ = run_source(base, start, goal, hazards, src_regs, src_u)
            for sc in p5b.SCENARIOS:
                m = restore_state(blob, decay=dec, alpha=p5b.ALPHA_SMOOTH, c_exp=c)
                _, _, r40, *_ = run_target(m, start, goal, hazards, tgt_regs[sc], tgt_u, steps=p5b.EARLY)
                total += r40
    elif kind == "gated":
        df, lg, c = params
        gkw = dict(
            decay_fast=df,
            alpha=p5b.ALPHA_SMOOTH,
            c_exp=c,
            l_gate=lg,
            max_skills=p5b.GATED_MAX_SKILLS,
        )
        for start, goal, hazards, src_regs, tgt_regs, src_u, _, tgt_u, _ in episodes:
            base = GatedWorld(**gkw)
            blob, _ = run_source(base, start, goal, hazards, src_regs, src_u)
            for sc in p5b.SCENARIOS:
                m = restore_state(blob, gated_kwargs=gkw)
                _, _, r40, *_ = run_target(m, start, goal, hazards, tgt_regs[sc], tgt_u, steps=p5b.EARLY)
                total += r40
    else:
        raise ValueError(f"unknown dev task: {kind}")
    return kind, params, round(total, 6)


def select(workers=DEFAULT_WORKERS):
    """DEV hyperparameter selection strictly on p5b.DEV (8000-8049), maximizing 4-scenario ret40."""
    tasks = (
        [("mf", (lr, c)) for lr in p5b.MF_LR_GRID for c in p5b.MF_CEXP_GRID]
        + [("scratch", (c,)) for c in p5b.SCRATCH_CEXP_GRID]
        + [("decay", (dec, c)) for dec in p5b.DECAY_GRID for c in p5b.DECAY_CEXP_GRID]
        + [
            ("gated", (df, lg, c))
            for df in p5b.GATED_DECAY_GRID
            for lg in p5b.GATED_LGATE_GRID
            for c in p5b.GATED_CEXP_GRID
        ]
    )
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(_eval_dev_task, tasks))
    else:
        results = [_eval_dev_task(t) for t in tasks]

    mf_ret = {}
    scratch_ret = {}
    decay_ret = {}
    gated_ret = {}
    for kind, params, val in results:
        if kind == "mf":
            mf_ret[params] = val
        elif kind == "scratch":
            scratch_ret[params[0]] = val
        elif kind == "decay":
            decay_ret[params] = val
        elif kind == "gated":
            gated_ret[params] = val

    mf_lr, mf_cexp = max(mf_ret, key=lambda pair: (mf_ret[pair], -pair[0], -pair[1]))
    scratch_cexp = max(scratch_ret, key=lambda c: (scratch_ret[c], -c))
    decay_val, decay_cexp = max(
        decay_ret, key=lambda pair: (decay_ret[pair], pair[0], -pair[1])
    )
    gated_decay, gated_lgate, gated_cexp = max(
        gated_ret, key=lambda trp: (gated_ret[trp], trp[0], trp[1], -trp[2])
    )

    return {
        "dev_seeds": [p5b.DEV.start, p5b.DEV.stop - 1],
        "mf_ret40": {f"{lr},{c}": v for (lr, c), v in mf_ret.items()},
        "mf_lr": mf_lr,
        "mf_cexp": mf_cexp,
        "scratch_ret40": {f"{c}": v for c, v in scratch_ret.items()},
        "scratch_cexp": scratch_cexp,
        "decay_ret40": {f"{dec},{c}": v for (dec, c), v in decay_ret.items()},
        "decay": decay_val,
        "decay_cexp": decay_cexp,
        "gated_ret40": {f"{df},{lg},{c}": v for (df, lg, c), v in gated_ret.items()},
        "gated_decay_fast": gated_decay,
        "gated_l_gate": gated_lgate,
        "gated_cexp": gated_cexp,
    }


def _eval_seed_arg(arg):
    seed, sel = arg
    return evaluate_seed(seed, sel)


def evaluate_seed(seed, sel):
    """Evaluate all 9 models across all 4 target scenarios for a single seed."""
    start, goal, hazards, src_regs, tgt_regs, src_u, src_shuf, tgt_u, probe_trajs = (
        generate_episode(seed)
    )
    mf_lr, mf_c = sel["mf_lr"], sel["mf_cexp"]
    sc_c = sel["scratch_cexp"]
    dec, dec_c = sel["decay"], sel["decay_cexp"]
    gkw = dict(
        decay_fast=sel["gated_decay_fast"],
        alpha=p5b.ALPHA_SMOOTH,
        c_exp=sel["gated_cexp"],
        l_gate=sel["gated_l_gate"],
        max_skills=p5b.GATED_MAX_SKILLS,
    )
    gkw_nosk = dict(gkw, max_skills=0)

    rnd_blob, rnd_pk = run_source(RandomWorld(), start, goal, hazards, src_regs, src_u)
    mf_blob, mf_pk = run_source(ModelFreeQ(lr=mf_lr, c_exp=mf_c), start, goal, hazards, src_regs, src_u)
    sh_blob, sh_pk = run_source(
        TabularWorld(decay=dec, alpha=p5b.ALPHA_SMOOTH, c_exp=dec_c),
        start,
        goal,
        hazards,
        src_regs,
        src_u,
        shuf_aperms=src_shuf,
    )
    st_blob, st_pk = run_source(
        TabularWorld(decay=1.0, alpha=p5b.ALPHA_SMOOTH, c_exp=sc_c),
        start,
        goal,
        hazards,
        src_regs,
        src_u,
    )
    dc_blob, dc_pk = run_source(
        TabularWorld(decay=dec, alpha=p5b.ALPHA_SMOOTH, c_exp=dec_c),
        start,
        goal,
        hazards,
        src_regs,
        src_u,
    )
    gn_blob, gn_pk = run_source(GatedWorld(**gkw_nosk), start, goal, hazards, src_regs, src_u)
    gw_blob, gw_pk = run_source(GatedWorld(**gkw), start, goal, hazards, src_regs, src_u)

    rows = []
    for sc in p5b.SCENARIOS:
        target_models = (
            ("random", restore_state(rnd_blob), rnd_pk),
            ("model_free", restore_state(mf_blob, mf_lr=mf_lr, mf_cexp=mf_c), mf_pk),
            ("scratch", TabularWorld(decay=1.0, alpha=p5b.ALPHA_SMOOTH, c_exp=sc_c), 0),
            ("shuffled", restore_state(sh_blob, decay=dec, alpha=p5b.ALPHA_SMOOTH, c_exp=dec_c), sh_pk),
            ("static_table", restore_state(st_blob, decay=1.0, alpha=p5b.ALPHA_SMOOTH, c_exp=sc_c), st_pk),
            ("decay_table", restore_state(dc_blob, decay=dec, alpha=p5b.ALPHA_SMOOTH, c_exp=dec_c), dc_pk),
            ("gated_nosk", restore_state(gn_blob, gated_kwargs=gkw_nosk), gn_pk),
            ("gated_world", restore_state(gw_blob, gated_kwargs=gkw), gw_pk),
            ("oracle", OracleWorld(tgt_regs[sc]), 0),
        )
        for name, model, spk in target_models:
            n40, tv40, r40, n120, tv120, r120, pk, rst, slw, ops = run_target(
                model,
                start,
                goal,
                hazards,
                tgt_regs[sc],
                tgt_u,
                probe_trajs=probe_trajs[sc],
                src_peak=spk,
            )
            rows.append(
                (
                    seed,
                    sc,
                    name,
                    f"{n40:.6f}",
                    f"{tv40:.6f}",
                    f"{r40:.6f}",
                    f"{n120:.6f}",
                    f"{tv120:.6f}",
                    f"{r120:.6f}",
                    pk,
                    rst,
                    slw,
                    ops,
                )
            )
    return rows


def run(sel, seeds=p5b.TEST, workers=DEFAULT_WORKERS):
    seed_list = list(seeds)
    if workers > 1 and len(seed_list) >= 4:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for rows in ex.map(_eval_seed_arg, [(s, sel) for s in seed_list], chunksize=4):
                yield from rows
    else:
        for seed in seed_list:
            yield from evaluate_seed(seed, sel)


def _paired_stats(diffs, lower_is_better=False):
    wins = ties = losses = 0
    for d in diffs:
        if lower_is_better:
            if d < -1e-9:
                wins += 1
            elif d > 1e-9:
                losses += 1
            else:
                ties += 1
        else:
            if d > 1e-9:
                wins += 1
            elif d < -1e-9:
                losses += 1
            else:
                ties += 1
    m = mean(diffs)
    ci = 1.96 * stdev(diffs) / (len(diffs) ** 0.5)
    return m, m - ci, m + ci, wins, ties, losses


def report(records, sel, seeds=p5b.TEST):
    table = {(int(r[0]), r[1], r[2]): r for r in records}
    expected = len(seeds) * len(p5b.SCENARIOS) * len(MODELS)
    if len(table) != expected:
        raise ValueError(f"incomplete evaluation: {len(table)} != {expected}")

    refs = ("scratch", "shuffled", "static_table", "decay_table", "gated_nosk", "oracle")
    lines = [
        "scenario model nll40 tv40 ret40 nll120 tv120 ret120 peak_B mean_resets mean_slow mean_ops"
    ]
    paired_ret = {}
    for sc in p5b.SCENARIOS:
        for name in MODELS:
            rows = [table[s, sc, name] for s in seeds]
            n40 = mean(float(r[3]) for r in rows)
            tv40 = mean(float(r[4]) for r in rows)
            r40 = mean(float(r[5]) for r in rows)
            n120 = mean(float(r[6]) for r in rows)
            tv120 = mean(float(r[7]) for r in rows)
            r120 = mean(float(r[8]) for r in rows)
            pk = max(int(r[9]) for r in rows)
            rs = mean(int(r[10]) for r in rows)
            sl = mean(int(r[11]) for r in rows)
            ops = mean(int(r[12]) for r in rows) / p5b.TGT_LEN
            lines.append(
                f"{sc} {name} {n40:.4f} {tv40:.4f} {r40:+.3f} {n120:.4f} {tv120:.4f} {r120:+.3f} "
                f"{pk} {rs:.2f} {sl:.2f} {ops:.1f}"
            )
        for ref in refs:
            d_ret = [float(table[s, sc, "gated_world"][5]) - float(table[s, sc, ref][5]) for s in seeds]
            m, lo, hi, w, t, l = _paired_stats(d_ret, lower_is_better=False)
            paired_ret[sc, ref] = (m, lo, hi, w, t, l)
            lines.append(
                f"{sc} gated_vs_{ref}_ret40 {m:+.4f} [{lo:+.4f},{hi:+.4f}] W/T/L={w}/{t}/{l}"
            )
            if ref in ("scratch", "decay_table", "gated_nosk"):
                d_nll = [float(table[s, sc, "gated_world"][3]) - float(table[s, sc, ref][3]) for s in seeds]
                mn, lon, hin, wn, tn, ln = _paired_stats(d_nll, lower_is_better=True)
                lines.append(
                    f"{sc} gated_vs_{ref}_nll40 {mn:+.4f} [{lon:+.4f},{hin:+.4f}] W/T/L={wn}/{tn}/{ln}"
                )
                d_tv = [float(table[s, sc, "gated_world"][4]) - float(table[s, sc, ref][4]) for s in seeds]
                mt, lot, hit, wt, tt, lt = _paired_stats(d_tv, lower_is_better=True)
                lines.append(
                    f"{sc} gated_vs_{ref}_tv40 {mt:+.4f} [{lot:+.4f},{hit:+.4f}] W/T/L={wt}/{tt}/{lt}"
                )

    for name in MODELS:
        rows = [table[s, sc, name] for s in seeds for sc in p5b.SCENARIOS]
        n40 = mean(float(r[3]) for r in rows)
        tv40 = mean(float(r[4]) for r in rows)
        r40 = mean(float(r[5]) for r in rows)
        n120 = mean(float(r[6]) for r in rows)
        tv120 = mean(float(r[7]) for r in rows)
        r120 = mean(float(r[8]) for r in rows)
        pk = max(int(r[9]) for r in rows)
        rs = mean(int(r[10]) for r in rows)
        sl = mean(int(r[11]) for r in rows)
        ops = mean(int(r[12]) for r in rows) / p5b.TGT_LEN
        lines.append(
            f"macro {name} {n40:.4f} {tv40:.4f} {r40:+.3f} {n120:.4f} {tv120:.4f} {r120:+.3f} "
            f"{pk} {rs:.2f} {sl:.2f} {ops:.1f}"
        )

    macro_paired = {}
    for ref in ("scratch", "shuffled", "static_table", "decay_table", "gated_nosk"):
        for col, tag, lib in (
            (3, "nll40", True),
            (4, "tv40", True),
            (5, "ret40", False),
            (8, "ret120", False),
        ):
            diffs = [
                mean(
                    float(table[s, sc, "gated_world"][col]) - float(table[s, sc, ref][col])
                    for sc in p5b.SCENARIOS
                )
                for s in seeds
            ]
            m, lo, hi, w, t, l = _paired_stats(diffs, lower_is_better=lib)
            macro_paired[tag, ref] = (m, lo, hi, w, t, l)
            lines.append(
                f"macro gated_vs_{ref}_{tag} {m:+.4f} [{lo:+.4f},{hi:+.4f}] W/T/L={w}/{t}/{l}"
            )

    c1a = paired_ret["related", "scratch"][1] > 0.0
    c1b = paired_ret["related", "shuffled"][1] > 0.0
    c1 = c1a and c1b
    c2 = paired_ret["inverted", "decay_table"][1] > 0.0
    c3 = paired_ret["revisit", "decay_table"][1] > 0.0
    c4a = macro_paired["nll40", "decay_table"][2] < 0.0
    c4b = macro_paired["tv40", "decay_table"][2] < 0.0
    c4 = c4a and c4b
    verdict = "PASS" if (c1 and c2 and c3 and c4) else "FAIL"

    lines.append(
        f"criteria C1_rel_ret={'PASS' if c1 else 'FAIL'}"
        f"(scr={paired_ret['related', 'scratch'][1]:+.4f},shf={paired_ret['related', 'shuffled'][1]:+.4f}) "
        f"C2_inv_ret={'PASS' if c2 else 'FAIL'}({paired_ret['inverted', 'decay_table'][1]:+.4f}) "
        f"C3_rev_ret={'PASS' if c3 else 'FAIL'}({paired_ret['revisit', 'decay_table'][1]:+.4f}) "
        f"C4_wm_qual={'PASS' if c4 else 'FAIL'}"
        f"(nll={macro_paired['nll40', 'decay_table'][2]:+.4f},tv={macro_paired['tv40', 'decay_table'][2]:+.4f})"
    )
    lines.append(
        f"verdict {verdict} mf=({sel['mf_lr']},{sel['mf_cexp']}) "
        f"scratch=({sel['scratch_cexp']}) "
        f"decay=({sel['decay']},{sel['decay_cexp']}) "
        f"gated=({sel['gated_decay_fast']},{sel['gated_l_gate']},{sel['gated_cexp']})"
    )
    return "\n".join(lines)


def build_outputs():
    sel = select()
    selection_text = json.dumps(sel, indent=2) + "\n"
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(HEADER)
    writer.writerows(run(sel))
    csv_text = buf.getvalue()
    rows = list(csv.reader(io.StringIO(csv_text)))[1:]
    summary_text = report(rows, sel) + "\n"
    return sel, {
        "selection.json": selection_text,
        "runs.csv": csv_text,
        "summary.txt": summary_text,
    }


def check_outputs(out_dir=OUT):
    """Verify archived E005b outputs byte-for-byte without writing any files."""
    out_dir = Path(out_dir)
    _, expected = build_outputs()
    mismatches = []
    for name, content in expected.items():
        path = out_dir / name
        if not path.is_file():
            mismatches.append(f"missing {path}")
        elif path.read_bytes() != content.encode("utf-8"):
            mismatches.append(f"mismatch {path}")
    return mismatches


def benchmark_compute(sel_path=OUT / "selection.json"):
    """Measure pure target-phase wall-clock us/step on 20 sandbox seeds (9000-9019)."""
    if Path(sel_path).is_file():
        sel = json.loads(Path(sel_path).read_text(encoding="utf-8"))
    else:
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
    bench_seeds = range(p5b.SANDBOX.start, p5b.SANDBOX.start + 20)
    episodes = [generate_episode(s) for s in bench_seeds]
    gkw = dict(
        decay_fast=sel["gated_decay_fast"],
        alpha=p5b.ALPHA_SMOOTH,
        c_exp=sel["gated_cexp"],
        l_gate=sel["gated_l_gate"],
        max_skills=p5b.GATED_MAX_SKILLS,
    )
    gkw_nosk = dict(gkw, max_skills=0)

    print("model us_per_step ops_per_step (measured on 20 sandbox seeds, 4-scenario target phase)")
    for name in MODELS:
        prewarmed = []
        for start, goal, hazards, src_regs, tgt_regs, src_u, src_shuf, tgt_u, _ in episodes:
            if name in ("scratch", "oracle"):
                prewarmed.append((None, start, goal, hazards, tgt_regs, tgt_u))
            else:
                if name == "random":
                    m = RandomWorld()
                elif name == "model_free":
                    m = ModelFreeQ(lr=sel["mf_lr"], c_exp=sel["mf_cexp"])
                elif name == "static_table":
                    m = TabularWorld(decay=1.0, alpha=p5b.ALPHA_SMOOTH, c_exp=sel["scratch_cexp"])
                elif name in ("shuffled", "decay_table"):
                    m = TabularWorld(decay=sel["decay"], alpha=p5b.ALPHA_SMOOTH, c_exp=sel["decay_cexp"])
                elif name == "gated_nosk":
                    m = GatedWorld(**gkw_nosk)
                else:
                    m = GatedWorld(**gkw)
                blob, _ = run_source(
                    m,
                    start,
                    goal,
                    hazards,
                    src_regs,
                    src_u,
                    shuf_aperms=(src_shuf if name == "shuffled" else None),
                )
                prewarmed.append((blob, start, goal, hazards, tgt_regs, tgt_u))

        def clone_for(blob, reg):
            if name == "scratch":
                return TabularWorld(decay=1.0, alpha=p5b.ALPHA_SMOOTH, c_exp=sel["scratch_cexp"])
            if name == "oracle":
                return OracleWorld(reg)
            if name == "model_free":
                return restore_state(blob, mf_lr=sel["mf_lr"], mf_cexp=sel["mf_cexp"])
            if name == "static_table":
                return restore_state(blob, decay=1.0, alpha=p5b.ALPHA_SMOOTH, c_exp=sel["scratch_cexp"])
            if name in ("shuffled", "decay_table"):
                return restore_state(blob, decay=sel["decay"], alpha=p5b.ALPHA_SMOOTH, c_exp=sel["decay_cexp"])
            if name == "gated_nosk":
                return restore_state(blob, gated_kwargs=gkw_nosk)
            if name == "gated_world":
                return restore_state(blob, gated_kwargs=gkw)
            return restore_state(blob)

        runs = [
            (clone_for(blob, tgt_regs[sc]), start, goal, hazards, regime_to_probs(tgt_regs[sc]), tgt_u)
            for blob, start, goal, hazards, tgt_regs, tgt_u in prewarmed
            for sc in p5b.SCENARIOS
        ]
        t0 = time.perf_counter()
        tgt_steps = 0
        for m, start, goal, hazards, P_t, tgt_u in runs:
            s = start
            for t in range(p5b.TGT_LEN):
                a = m.choose_action(s, goal, hazards)
                ns, r, next_s = _step_env(s, a, P_t, tgt_u[t], start, goal, hazards)
                m.update((s, a, r, ns), goal=goal)
                s = next_s
                tgt_steps += 1
        dt = time.perf_counter() - t0

        ops_sum = 0
        for blob, start, goal, hazards, tgt_regs, tgt_u in prewarmed:
            for sc in p5b.SCENARIOS:
                m = clone_for(blob, tgt_regs[sc])
                P_t = regime_to_probs(tgt_regs[sc])
                s = start
                for t in range(p5b.TGT_LEN):
                    ops_sum += estimate_step_ops(m)
                    a = m.choose_action(s, goal, hazards)
                    ns, r, next_s = _step_env(s, a, P_t, tgt_u[t], start, goal, hazards)
                    m.update((s, a, r, ns), goal=goal)
                    s = next_s

        us = (dt / tgt_steps) * 1e6
        print(f"{name:15s} {us:8.2f} {ops_sum / tgt_steps:8.1f}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="E005b reproducible dynamic world model evaluation.")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Read-only check against archived CSV/selection/summary without overwriting files.",
    )
    parser.add_argument(
        "--bench",
        action="store_true",
        help="Measure empirical wall-clock us/step on sandbox seeds 9000-9019.",
    )
    parser.add_argument("--out", type=Path, default=OUT, help="Output directory.")
    args = parser.parse_args(argv)

    if args.bench:
        benchmark_compute(args.out / "selection.json")
        return

    if args.check:
        mismatches = check_outputs(args.out)
        if mismatches:
            for msg in mismatches:
                print(f"E005b CHECK FAILED: {msg}", flush=True)
            raise SystemExit(1)
        print(f"E005b CHECK OK: {args.out} matches byte-for-byte.", flush=True)
        return

    args.out.mkdir(parents=True, exist_ok=True)
    sel, outputs = build_outputs()
    print(
        "Development selection:",
        f"mf=({sel['mf_lr']},{sel['mf_cexp']})",
        f"scratch=({sel['scratch_cexp']})",
        f"decay=({sel['decay']},{sel['decay_cexp']})",
        f"gated=({sel['gated_decay_fast']},{sel['gated_l_gate']},{sel['gated_cexp']})",
        flush=True,
    )
    for name, content in outputs.items():
        (args.out / name).write_text(content, encoding="utf-8")
    print(outputs["summary.txt"], end="")


if __name__ == "__main__":
    main()
