"""Reproducible E005a partial-feedback contextual bandit DEV selection, TEST evaluation, --check, and --bench."""
import argparse
import csv
import hashlib
import io
import json
import math
import random
import time
from pathlib import Path
from statistics import mean, stdev

from genesis import protocol5a as p5
from genesis.bandit import (
    GatedBandit,
    NoContextBandit,
    OnlineLinearBandit,
    OracleBandit,
    RandomBandit,
    dot,
    dump_state,
    estimate_step_ops,
    restore_state,
    sigmoid,
)

OUT = Path("results/e005a")
MODELS = (
    "random",
    "nocontext",
    "scratch",
    "shuffled",
    "naive_transfer",
    "gated_nosk",
    "gated_memory",
    "oracle",
)
HEADER = (
    "seed scenario model reg15 reg40 reg120 rew40 rew120 peak_B resets slow_steps ops_total".split()
)


def derive_rng(seed, tag):
    """Derive an independent deterministic 64-bit RNG stream for (seed, tag)."""
    digest = hashlib.sha256(f"e005a:{seed}:{tag}".encode("ascii")).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def make_task_matrices(seed):
    """Build per-seed feature/arm-permuted regular-simplex source and target reward matrices."""
    rng = derive_rng(seed, "task")
    f_perm = list(range(p5.DIM))
    rng.shuffle(f_perm)
    a_perm = list(range(p5.K_ARMS))
    rng.shuffle(a_perm)
    f_signs = [1 if seed % 2 == 0 else -1] + [
        rng.choice((-1, 1)) for _ in range(p5.DIM - 1)
    ]

    def build_from_canonical(canon_W):
        out = [[0] * p5.DIM for _ in range(p5.K_ARMS)]
        for a in range(p5.K_ARMS):
            dst_a = a_perm[a]
            for j in range(p5.DIM):
                dst_j = f_perm[j]
                out[dst_a][dst_j] = f_signs[j] * canon_W[a][j]
        return tuple(tuple(row) for row in out)

    def from_mask(m):
        return tuple(
            tuple(p5.ARM_BASE[a][j] * m[j] for j in range(p5.DIM))
            for a in range(p5.K_ARMS)
        )

    src_W = tuple(build_from_canonical(from_mask(m)) for m in p5.SRC_MASKS)
    unrel_canon = tuple(
        tuple(p5.ARM_BASE[a][p5.UNREL_PERM[j]] * p5.UNREL_SIGNS[j] for j in range(p5.DIM))
        for a in range(p5.K_ARMS)
    )
    tgt_W = {
        "related": build_from_canonical(from_mask((1,) * p5.DIM)),
        "unrelated": build_from_canonical(unrel_canon),
        "inverted": build_from_canonical(from_mask((-1,) * p5.DIM)),
        "revisit": src_W[0],
    }
    return src_W, tgt_W


def generate_episode(seed):
    """Generate paired source, independently arm-shuffled source, and 4 target bandit scenarios."""
    src_W, tgt_W = make_task_matrices(seed)
    scale = p5.BETA / math.sqrt(p5.DIM)

    rng_src = derive_rng(seed, "source")
    src_x = []
    src_r = []
    for W in src_W:
        for _ in range(p5.SRC_LEN):
            x = tuple(rng_src.choice((-1, 1)) for _ in range(p5.DIM))
            ps = tuple(sigmoid(scale * dot(W[a], x)) for a in range(p5.K_ARMS))
            rs = tuple(int(rng_src.random() < ps[a]) for a in range(p5.K_ARMS))
            src_x.append(x)
            src_r.append(rs)

    rng_shuf = derive_rng(seed, "shuffle")
    src_shuf_r = []
    for rs in src_r:
        perm = list(range(p5.K_ARMS))
        rng_shuf.shuffle(perm)
        src_shuf_r.append(tuple(rs[perm[a]] for a in range(p5.K_ARMS)))

    rng_tgt = derive_rng(seed, "target")
    tgt_x = [
        tuple(rng_tgt.choice((-1, 1)) for _ in range(p5.DIM))
        for _ in range(p5.TGT_LEN)
    ]
    tgt_u = [
        tuple(rng_tgt.random() for _ in range(p5.K_ARMS))
        for _ in range(p5.TGT_LEN)
    ]
    tgt_p = {}
    tgt_r = {}
    for sc in p5.SCENARIOS:
        W = tgt_W[sc]
        ps_list = []
        rs_list = []
        for x, us in zip(tgt_x, tgt_u):
            ps = tuple(sigmoid(scale * dot(W[a], x)) for a in range(p5.K_ARMS))
            rs = tuple(int(us[a] < ps[a]) for a in range(p5.K_ARMS))
            ps_list.append(ps)
            rs_list.append(rs)
        tgt_p[sc] = ps_list
        tgt_r[sc] = rs_list

    return src_W, tgt_W, src_x, src_r, src_shuf_r, tgt_x, tgt_p, tgt_r


def _check_budget(model):
    blob = dump_state(model)
    size = len(blob)
    if size > p5.STATE_BYTES:
        raise RuntimeError(f"state budget exceeded: {size} > {p5.STATE_BYTES}")
    return blob, size


def run_source(model, src_x, src_r):
    """Run source phase under strict partial feedback (ONLY chosen arm's reward observed)."""
    peak = 0
    blob = b""
    for x, rs in zip(src_x, src_r):
        a = model.choose_action(x)
        model.observe_feedback(x, a, rs[a])
        blob, size = _check_budget(model)
        if size > peak:
            peak = size
    return blob, peak


def run_target(model, tgt_x, tgt_p, tgt_r, src_peak=0):
    """Evaluate model on target phase under strict partial feedback + 512-byte per-step cap."""
    regrets = []
    rewards = []
    peak = src_peak
    resets = 0
    slow_steps = 0
    ops_total = 0
    for x, ps, rs in zip(tgt_x, tgt_p, tgt_r):
        ops_total += estimate_step_ops(model)
        if isinstance(model, GatedBandit) and model.routed_to_slow():
            slow_steps += 1
        a = model.choose_action(x)
        r = rs[a]
        regrets.append(max(ps) - ps[a])
        rewards.append(r)
        if model.observe_feedback(x, a, r):
            resets += 1
        _, size = _check_budget(model)
        if size > peak:
            peak = size
    return (
        sum(regrets[:15]),
        sum(regrets[: p5.EARLY]),
        sum(regrets),
        sum(rewards[: p5.EARLY]),
        sum(rewards),
        peak,
        resets,
        slow_steps,
        ops_total,
    )


def select():
    """DEV hyperparameter selection strictly on p5.DEV (6000-6049), minimizing 4-scenario early40 regret."""
    episodes = [generate_episode(seed) for seed in p5.DEV]

    # 1. scratch: (lr, c_ucb)
    scratch_reg = {}
    for lr in p5.SCRATCH_LR_GRID:
        for c in p5.SCRATCH_UCB_GRID:
            total = 0.0
            for _, _, _, _, _, tx, tp, tr in episodes:
                for sc in p5.SCENARIOS:
                    m = OnlineLinearBandit(lr=lr, decay=1.0, c_ucb=c)
                    _, r40, _, _, _, _, _, _, _ = run_target(
                        m, tx[: p5.EARLY], tp[sc][: p5.EARLY], tr[sc][: p5.EARLY]
                    )
                    total += r40
            scratch_reg[(lr, c)] = round(total, 6)
    scratch_lr, scratch_ucb = min(
        scratch_reg, key=lambda pair: (scratch_reg[pair], pair[0], pair[1])
    )

    # 2. naive_transfer: (lr, decay, c_ucb)
    naive_reg = {}
    for lr in p5.NAIVE_LR_GRID:
        for dec in p5.NAIVE_DECAY_GRID:
            for c in p5.NAIVE_UCB_GRID:
                total = 0.0
                for _, _, sx, sr, _, tx, tp, tr in episodes:
                    base = OnlineLinearBandit(lr=lr, decay=dec, c_ucb=c)
                    blob, _ = run_source(base, sx, sr)
                    for sc in p5.SCENARIOS:
                        m = restore_state(blob, lr=lr, decay=dec, c_ucb=c)
                        _, r40, _, _, _, _, _, _, _ = run_target(
                            m, tx[: p5.EARLY], tp[sc][: p5.EARLY], tr[sc][: p5.EARLY]
                        )
                        total += r40
                naive_reg[(lr, dec, c)] = round(total, 6)
    naive_lr, naive_decay, naive_ucb = min(
        naive_reg, key=lambda trp: (naive_reg[trp], -trp[1], trp[0], trp[2])
    )

    # 3. gated_memory: (decay_fast, l_gate, tau_fast)
    gated_reg = {}
    for dec_f in p5.GATED_DECAY_GRID:
        for lg in p5.GATED_LGATE_GRID:
            for tf in p5.GATED_TAU_GRID:
                gkw = dict(
                    lr_fast=p5.GATED_LR_FAST,
                    decay_fast=dec_f,
                    c_ucb=p5.GATED_UCB,
                    l_gate=lg,
                    tau_fast=tf,
                    max_skills=p5.GATED_MAX_SKILLS,
                )
                total = 0.0
                for _, _, sx, sr, _, tx, tp, tr in episodes:
                    base = GatedBandit(**gkw)
                    blob, _ = run_source(base, sx, sr)
                    for sc in p5.SCENARIOS:
                        m = restore_state(blob, gated_kwargs=gkw)
                        _, r40, _, _, _, _, _, _, _ = run_target(
                            m, tx[: p5.EARLY], tp[sc][: p5.EARLY], tr[sc][: p5.EARLY]
                        )
                        total += r40
                gated_reg[(dec_f, lg, tf)] = round(total, 6)
    gated_decay, gated_lgate, gated_tau = min(
        gated_reg, key=lambda trp: (gated_reg[trp], -trp[0], -trp[1], -trp[2])
    )

    return {
        "dev_seeds": [p5.DEV.start, p5.DEV.stop - 1],
        "scratch_reg40": {f"{lr},{c}": v for (lr, c), v in scratch_reg.items()},
        "scratch_lr": scratch_lr,
        "scratch_ucb": scratch_ucb,
        "naive_reg40": {
            f"{lr},{dec},{c}": v for (lr, dec, c), v in naive_reg.items()
        },
        "naive_lr": naive_lr,
        "naive_decay": naive_decay,
        "naive_ucb": naive_ucb,
        "gated_reg40": {
            f"{df},{lg},{tf}": v for (df, lg, tf), v in gated_reg.items()
        },
        "gated_lr_fast": p5.GATED_LR_FAST,
        "gated_ucb": p5.GATED_UCB,
        "gated_decay_fast": gated_decay,
        "gated_l_gate": gated_lgate,
        "gated_tau_fast": gated_tau,
    }


def evaluate_seed(seed, sel):
    """Evaluate all 8 models across all 4 target scenarios for a single seed."""
    _, tgt_W, sx, sr, sr_shuf, tx, tp, tr = generate_episode(seed)

    lr_s, c_s = sel["scratch_lr"], sel["scratch_ucb"]
    lr_n, dec_n, c_n = sel["naive_lr"], sel["naive_decay"], sel["naive_ucb"]
    gkw = dict(
        lr_fast=sel["gated_lr_fast"],
        decay_fast=sel["gated_decay_fast"],
        c_ucb=sel["gated_ucb"],
        l_gate=sel["gated_l_gate"],
        tau_fast=sel["gated_tau_fast"],
        max_skills=p5.GATED_MAX_SKILLS,
    )
    gkw_nosk = dict(gkw, max_skills=0)

    rnd_blob, rnd_pk = run_source(RandomBandit(), sx, sr)
    nc_blob, nc_pk = run_source(NoContextBandit(), sx, sr)
    sh_blob, sh_pk = run_source(
        OnlineLinearBandit(lr=lr_n, decay=dec_n, c_ucb=c_n), sx, sr_shuf
    )
    nt_blob, nt_pk = run_source(
        OnlineLinearBandit(lr=lr_n, decay=dec_n, c_ucb=c_n), sx, sr
    )
    gn_blob, gn_pk = run_source(GatedBandit(**gkw_nosk), sx, sr)
    gm_blob, gm_pk = run_source(GatedBandit(**gkw), sx, sr)

    rows = []
    for sc in p5.SCENARIOS:
        target_models = (
            ("random", restore_state(rnd_blob), rnd_pk),
            ("nocontext", restore_state(nc_blob), nc_pk),
            ("scratch", OnlineLinearBandit(lr=lr_s, decay=1.0, c_ucb=c_s), 0),
            (
                "shuffled",
                restore_state(sh_blob, lr=lr_n, decay=dec_n, c_ucb=c_n),
                sh_pk,
            ),
            (
                "naive_transfer",
                restore_state(nt_blob, lr=lr_n, decay=dec_n, c_ucb=c_n),
                nt_pk,
            ),
            ("gated_nosk", restore_state(gn_blob, gated_kwargs=gkw_nosk), gn_pk),
            ("gated_memory", restore_state(gm_blob, gated_kwargs=gkw), gm_pk),
            ("oracle", OracleBandit(tgt_W[sc]), 0),
        )
        for name, model, spk in target_models:
            r15, r40, r120, w40, w120, pk, rst, slw, ops = run_target(
                model, tx, tp[sc], tr[sc], src_peak=spk
            )
            rows.append(
                (
                    seed,
                    sc,
                    name,
                    f"{r15:.6f}",
                    f"{r40:.6f}",
                    f"{r120:.6f}",
                    w40,
                    w120,
                    pk,
                    rst,
                    slw,
                    ops,
                )
            )
    return rows


def run(sel, seeds=p5.TEST):
    for seed in seeds:
        yield from evaluate_seed(seed, sel)


def _paired_regret_stats(table, scenario, target, ref, col=4, seeds=p5.TEST):
    """Paired regret difference (target - ref): negative means target has LOWER regret (better!)."""
    diffs = []
    wins = ties = losses = 0
    for s in seeds:
        a = float(table[s, scenario, target][col])
        b = float(table[s, scenario, ref][col])
        diff = a - b
        if diff < -1e-9:
            wins += 1
        elif diff > 1e-9:
            losses += 1
        else:
            ties += 1
        diffs.append(diff)
    d = mean(diffs)
    ci = 1.96 * stdev(diffs) / (len(diffs) ** 0.5)
    return d, d - ci, d + ci, wins, ties, losses


def report(records, sel, seeds=p5.TEST):
    table = {(int(r[0]), r[1], r[2]): r for r in records}
    expected = len(seeds) * len(p5.SCENARIOS) * len(MODELS)
    if len(table) != expected:
        raise ValueError(f"incomplete evaluation: {len(table)} != {expected}")

    refs = ("scratch", "shuffled", "naive_transfer", "gated_nosk", "oracle")
    lines = [
        "scenario model reg15 reg40 reg120 rew40% rew120% peak_B mean_resets mean_slow mean_ops"
    ]
    paired = {}
    for sc in p5.SCENARIOS:
        for name in MODELS:
            rows = [table[s, sc, name] for s in seeds]
            r15 = mean(float(r[3]) for r in rows)
            r40 = mean(float(r[4]) for r in rows)
            r120 = mean(float(r[5]) for r in rows)
            w40 = mean(int(r[6]) for r in rows) * 100.0 / p5.EARLY
            w120 = mean(int(r[7]) for r in rows) * 100.0 / p5.TGT_LEN
            pk = max(int(r[8]) for r in rows)
            rs = mean(int(r[9]) for r in rows)
            sl = mean(int(r[10]) for r in rows)
            ops = mean(int(r[11]) for r in rows) / p5.TGT_LEN
            lines.append(
                f"{sc} {name} {r15:.3f} {r40:.3f} {r120:.3f} {w40:.3f} {w120:.3f} "
                f"{pk} {rs:.2f} {sl:.2f} {ops:.1f}"
            )
        for ref in refs:
            d, lo, hi, w, t, l = _paired_regret_stats(
                table, sc, "gated_memory", ref, col=4, seeds=seeds
            )
            paired[sc, ref] = (d, lo, hi, w, t, l)
            lines.append(
                f"{sc} gated_vs_{ref}_reg40 {d:+.4f} [{lo:+.4f},{hi:+.4f}] W/T/L={w}/{t}/{l}"
            )

    for name in MODELS:
        rows = [table[s, sc, name] for s in seeds for sc in p5.SCENARIOS]
        r15 = mean(float(r[3]) for r in rows)
        r40 = mean(float(r[4]) for r in rows)
        r120 = mean(float(r[5]) for r in rows)
        w40 = mean(int(r[6]) for r in rows) * 100.0 / p5.EARLY
        w120 = mean(int(r[7]) for r in rows) * 100.0 / p5.TGT_LEN
        pk = max(int(r[8]) for r in rows)
        rs = mean(int(r[9]) for r in rows)
        sl = mean(int(r[10]) for r in rows)
        ops = mean(int(r[11]) for r in rows) / p5.TGT_LEN
        lines.append(
            f"macro {name} {r15:.3f} {r40:.3f} {r120:.3f} {w40:.3f} {w120:.3f} "
            f"{pk} {rs:.2f} {sl:.2f} {ops:.1f}"
        )

    c1 = paired["related", "scratch"][2] < 0.0
    c2 = paired["related", "shuffled"][2] < 0.0
    c3 = paired["inverted", "naive_transfer"][2] < 0.0
    c4 = paired["revisit", "naive_transfer"][2] < 0.0
    verdict = "PASS" if (c1 and c2 and c3 and c4) else "FAIL"
    lines.append(
        f"criteria C1_rel_vs_scratch={'PASS' if c1 else 'FAIL'}({paired['related', 'scratch'][2]:+.4f}) "
        f"C2_rel_vs_shuffled={'PASS' if c2 else 'FAIL'}({paired['related', 'shuffled'][2]:+.4f}) "
        f"C3_inv_vs_naive={'PASS' if c3 else 'FAIL'}({paired['inverted', 'naive_transfer'][2]:+.4f}) "
        f"C4_rev_vs_naive={'PASS' if c4 else 'FAIL'}({paired['revisit', 'naive_transfer'][2]:+.4f})"
    )
    lines.append(
        f"verdict {verdict} scratch=({sel['scratch_lr']},{sel['scratch_ucb']}) "
        f"naive=({sel['naive_lr']},{sel['naive_decay']},{sel['naive_ucb']}) "
        f"gated=({sel['gated_lr_fast']},{sel['gated_decay_fast']},{sel['gated_l_gate']},{sel['gated_tau_fast']})"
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
    """Verify archived E005a outputs byte-for-byte without writing any files."""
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
    """Measure empirical wall-clock us/step on 20 sandbox seeds (9000-9019)."""
    if Path(sel_path).is_file():
        sel = json.loads(Path(sel_path).read_text(encoding="utf-8"))
    else:
        sel = dict(
            scratch_lr=0.25,
            scratch_ucb=0.15,
            naive_lr=0.35,
            naive_decay=0.94,
            naive_ucb=0.15,
            gated_lr_fast=p5.GATED_LR_FAST,
            gated_ucb=p5.GATED_UCB,
            gated_decay_fast=0.97,
            gated_l_gate=2.0,
            gated_tau_fast=3,
        )
    bench_seeds = range(p5.SANDBOX.start, p5.SANDBOX.start + 20)
    episodes = [generate_episode(s) for s in bench_seeds]
    gkw = dict(
        lr_fast=sel["gated_lr_fast"],
        decay_fast=sel["gated_decay_fast"],
        c_ucb=sel["gated_ucb"],
        l_gate=sel["gated_l_gate"],
        tau_fast=sel["gated_tau_fast"],
        max_skills=p5.GATED_MAX_SKILLS,
    )
    gkw_nosk = dict(gkw, max_skills=0)

    factories = {
        "random": lambda W: RandomBandit(),
        "nocontext": lambda W: NoContextBandit(),
        "scratch": lambda W: OnlineLinearBandit(
            lr=sel["scratch_lr"], decay=1.0, c_ucb=sel["scratch_ucb"]
        ),
        "shuffled": lambda W: OnlineLinearBandit(
            lr=sel["naive_lr"], decay=sel["naive_decay"], c_ucb=sel["naive_ucb"]
        ),
        "naive_transfer": lambda W: OnlineLinearBandit(
            lr=sel["naive_lr"], decay=sel["naive_decay"], c_ucb=sel["naive_ucb"]
        ),
        "gated_nosk": lambda W: GatedBandit(**gkw_nosk),
        "gated_memory": lambda W: GatedBandit(**gkw),
        "oracle": lambda W: OracleBandit(W),
    }
    print("model us_per_step ops_per_step (measured on 20 sandbox seeds, 4-scenario target phase)")
    for name, make in factories.items():
        # Pre-warm source states once per seed
        prewarmed = []
        for _, tgt_W, sx, sr, sr_shuf, tx, _, tr in episodes:
            if name in ("scratch", "oracle"):
                prewarmed.append((None, tgt_W, tx, tr))
            else:
                m = make(tgt_W["related"])
                src_rews = sr_shuf if name == "shuffled" else sr
                for x, rs in zip(sx, src_rews):
                    a = m.choose_action(x)
                    m.observe_feedback(x, a, rs[a])
                prewarmed.append((dump_state(m), tgt_W, tx, tr))

        def clone_for(blob, W_sc):
            if name == "scratch":
                return OnlineLinearBandit(
                    lr=sel["scratch_lr"], decay=1.0, c_ucb=sel["scratch_ucb"]
                )
            if name == "oracle":
                return OracleBandit(W_sc)
            if name in ("shuffled", "naive_transfer"):
                return restore_state(
                    blob, lr=sel["naive_lr"], decay=sel["naive_decay"], c_ucb=sel["naive_ucb"]
                )
            if name == "gated_nosk":
                return restore_state(blob, gated_kwargs=gkw_nosk)
            if name == "gated_memory":
                return restore_state(blob, gated_kwargs=gkw)
            return restore_state(blob)

        # Measure pure target-phase choose_action + observe_feedback wall-clock time
        models_and_streams = [
            (clone_for(blob, tgt_W[sc]), tx, tr[sc])
            for blob, tgt_W, tx, tr in prewarmed
            for sc in p5.SCENARIOS
        ]
        t0 = time.perf_counter()
        tgt_steps = 0
        for m, tx, tr_sc in models_and_streams:
            for x, rs in zip(tx, tr_sc):
                a = m.choose_action(x)
                m.observe_feedback(x, a, rs[a])
                tgt_steps += 1
        dt = time.perf_counter() - t0

        # Compute deterministic ops/step separately so timing is uncontaminated
        ops_sum = 0
        for blob, tgt_W, tx, tr in prewarmed:
            for sc in p5.SCENARIOS:
                m = clone_for(blob, tgt_W[sc])
                for x, rs in zip(tx, tr[sc]):
                    ops_sum += estimate_step_ops(m)
                    a = m.choose_action(x)
                    m.observe_feedback(x, a, rs[a])

        us = (dt / tgt_steps) * 1e6
        print(f"{name:15s} {us:8.2f} {ops_sum / tgt_steps:8.1f}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="E005a reproducible partial-feedback evaluation.")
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
                print(f"E005a CHECK FAILED: {msg}", flush=True)
            raise SystemExit(1)
        print(f"E005a CHECK OK: {args.out} matches byte-for-byte.", flush=True)
        return

    args.out.mkdir(parents=True, exist_ok=True)
    sel, outputs = build_outputs()
    print(
        "Development selection:",
        f"scratch=({sel['scratch_lr']},{sel['scratch_ucb']})",
        f"naive=({sel['naive_lr']},{sel['naive_decay']},{sel['naive_ucb']})",
        f"gated=({sel['gated_lr_fast']},{sel['gated_decay_fast']},{sel['gated_l_gate']},{sel['gated_tau_fast']})",
        flush=True,
    )
    for name, content in outputs.items():
        (args.out / name).write_text(content, encoding="utf-8")
    print(outputs["summary.txt"], end="")


if __name__ == "__main__":
    main()
