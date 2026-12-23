"""Reproducible E004 development selection, held-out evaluation, read-only --check, and --bench."""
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

from genesis import protocol4 as p4
from genesis.transfer import (
    GatedMemory,
    NoContext,
    OnlineLinear,
    Oracle,
    dot,
    dump_state,
    estimate_step_ops,
    restore_state,
    sigmoid,
)

OUT = Path("results/e004")
MODELS = (
    "nocontext",
    "scratch",
    "shuffled",
    "naive_transfer",
    "gated_nosk",
    "gated_memory",
    "oracle",
)
HEADER = "seed scenario model early40 full120 peak_B resets slow_steps ops_total".split()


def derive_rng(seed, tag):
    """Derive an independent deterministic 64-bit RNG stream for (seed, tag)."""
    digest = hashlib.sha256(f"e004:{seed}:{tag}".encode("ascii")).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def make_weights(seed):
    """Build per-seed coordinate-permuted, parity-balanced source and target weights."""
    rng = derive_rng(seed, "task")
    perm = list(range(p4.DIM))
    rng.shuffle(perm)
    signs = [1 if seed % 2 == 0 else -1] + [
        rng.choice((-1, 1)) for _ in range(p4.DIM - 1)
    ]

    def apply(tmpl):
        w = [0] * p4.DIM
        for i, p_idx in enumerate(perm):
            w[p_idx] = signs[i] * tmpl[i]
        return tuple(w)

    src_w = tuple(apply(t) for t in p4.SRC_TEMPLATES)
    tgt_w = {name: apply(t) for name, t in p4.TGT_TEMPLATES.items()}
    return src_w, tgt_w


def generate_episode(seed):
    """Generate paired source, whole-source shuffled labels, and 4 target scenarios for seed."""
    src_w, tgt_w = make_weights(seed)
    scale = p4.BETA / math.sqrt(p4.DIM)

    rng_src = derive_rng(seed, "source")
    src_x = []
    src_y = []
    for w in src_w:
        for _ in range(p4.SRC_LEN):
            x = tuple(rng_src.choice((-1, 1)) for _ in range(p4.DIM))
            y = int(rng_src.random() < sigmoid(scale * dot(w, x)))
            src_x.append(x)
            src_y.append(y)

    rng_shuf = derive_rng(seed, "shuffle")
    src_y_shuf = list(src_y)
    rng_shuf.shuffle(src_y_shuf)

    rng_tgt = derive_rng(seed, "target")
    tgt_x = [
        tuple(rng_tgt.choice((-1, 1)) for _ in range(p4.DIM))
        for _ in range(p4.TGT_LEN)
    ]
    tgt_u = [rng_tgt.random() for _ in range(p4.TGT_LEN)]
    tgt_y = {
        sc: [
            int(u < sigmoid(scale * dot(tgt_w[sc], x)))
            for x, u in zip(tgt_x, tgt_u)
        ]
        for sc in p4.SCENARIOS
    }
    return src_w, tgt_w, src_x, src_y, src_y_shuf, tgt_x, tgt_y


def _check_budget(model):
    blob = dump_state(model)
    size = len(blob)
    if size > p4.STATE_BYTES:
        raise RuntimeError(f"state budget exceeded: {size} > {p4.STATE_BYTES}")
    return blob, size


def run_source(model, src_x, src_y):
    """Run source phase with per-step 256-byte state verification and return (state_blob, peak_B)."""
    peak = 0
    blob = b""
    for x, y in zip(src_x, src_y):
        model.predict(x)
        model.observe(x, y)
        blob, size = _check_budget(model)
        if size > peak:
            peak = size
    return blob, peak


def run_target(model, tgt_x, tgt_y, src_peak=0):
    """Evaluate model on target phase with per-step 256-byte verification."""
    hits = []
    peak = src_peak
    resets = 0
    slow_steps = 0
    ops_total = 0
    for x, y in zip(tgt_x, tgt_y):
        ops_total += estimate_step_ops(model)
        if isinstance(model, GatedMemory) and model.routed_to_slow():
            slow_steps += 1
        hits.append(int(model.predict(x) == y))
        if model.observe(x, y):
            resets += 1
        _, size = _check_budget(model)
        if size > peak:
            peak = size
    return (
        sum(hits[: p4.EARLY]),
        sum(hits),
        peak,
        resets,
        slow_steps,
        ops_total,
    )


def select():
    """DEV hyperparameter selection strictly on p4.DEV (4000-4049)."""
    episodes = [generate_episode(seed) for seed in p4.DEV]

    # 1. scratch: lr in SCRATCH_LR_GRID
    scratch_hits = {}
    for lr in p4.SCRATCH_LR_GRID:
        total = 0
        for _, _, _, _, _, tx, ty in episodes:
            for sc in p4.SCENARIOS:
                m = OnlineLinear(lr=lr, decay=1.0)
                early, _, _, _, _, _ = run_target(m, tx[: p4.EARLY], ty[sc][: p4.EARLY])
                total += early
        scratch_hits[lr] = total
    scratch_lr = max(p4.SCRATCH_LR_GRID, key=lambda lr: (scratch_hits[lr], -lr))

    # 2. naive_transfer: (lr, decay) in NAIVE_LR_GRID x NAIVE_DECAY_GRID
    naive_hits = {}
    for lr in p4.NAIVE_LR_GRID:
        for dec in p4.NAIVE_DECAY_GRID:
            total = 0
            for _, _, sx, sy, _, tx, ty in episodes:
                base = OnlineLinear(lr=lr, decay=dec)
                blob, _ = run_source(base, sx, sy)
                for sc in p4.SCENARIOS:
                    m = restore_state(blob, lr=lr, linear_decay=dec)
                    early, _, _, _, _, _ = run_target(
                        m, tx[: p4.EARLY], ty[sc][: p4.EARLY]
                    )
                    total += early
            naive_hits[(lr, dec)] = total
    naive_lr, naive_decay = max(
        naive_hits, key=lambda pair: (naive_hits[pair], pair[1], -pair[0])
    )

    # 3. gated_memory: (decay_fast, l_gate, tau_fast)
    gated_hits = {}
    for dec_f in p4.GATED_DECAY_GRID:
        for lg in p4.GATED_LGATE_GRID:
            for tf in p4.GATED_TAU_GRID:
                gkw = dict(
                    lr_fast=p4.GATED_LR_FAST,
                    decay_fast=dec_f,
                    l_gate=lg,
                    tau_fast=tf,
                    max_skills=p4.GATED_MAX_SKILLS,
                )
                total = 0
                for _, _, sx, sy, _, tx, ty in episodes:
                    base = GatedMemory(**gkw)
                    blob, _ = run_source(base, sx, sy)
                    for sc in p4.SCENARIOS:
                        m = restore_state(blob, gated_kwargs=gkw)
                        early, _, _, _, _, _ = run_target(
                            m, tx[: p4.EARLY], ty[sc][: p4.EARLY]
                        )
                        total += early
                gated_hits[(dec_f, lg, tf)] = total
    gated_decay, gated_lgate, gated_tau = max(
        gated_hits, key=lambda tr: (gated_hits[tr], tr[0], tr[1], tr[2])
    )

    return {
        "dev_seeds": [p4.DEV.start, p4.DEV.stop - 1],
        "scratch_hits": {str(k): v for k, v in scratch_hits.items()},
        "scratch_lr": scratch_lr,
        "naive_hits": {f"{lr},{dec}": v for (lr, dec), v in naive_hits.items()},
        "naive_lr": naive_lr,
        "naive_decay": naive_decay,
        "gated_hits": {
            f"{df},{lg},{tf}": v for (df, lg, tf), v in gated_hits.items()
        },
        "gated_lr_fast": p4.GATED_LR_FAST,
        "gated_decay_fast": gated_decay,
        "gated_l_gate": gated_lgate,
        "gated_tau_fast": gated_tau,
    }


def evaluate_seed(seed, sel):
    """Evaluate all 7 models across all 4 target scenarios for a single seed."""
    _, tgt_w, sx, sy, sy_shuf, tx, ty = generate_episode(seed)

    lr_s = sel["scratch_lr"]
    lr_n = sel["naive_lr"]
    dec_n = sel["naive_decay"]
    gkw = dict(
        lr_fast=sel["gated_lr_fast"],
        decay_fast=sel["gated_decay_fast"],
        l_gate=sel["gated_l_gate"],
        tau_fast=sel["gated_tau_fast"],
        max_skills=p4.GATED_MAX_SKILLS,
    )
    gkw_nosk = dict(gkw, max_skills=0)

    # Source phase (paired across all 4 target scenarios)
    nc_blob, nc_peak = run_source(NoContext(), sx, sy)
    sh_blob, sh_peak = run_source(OnlineLinear(lr=lr_n, decay=dec_n), sx, sy_shuf)
    nt_blob, nt_peak = run_source(OnlineLinear(lr=lr_n, decay=dec_n), sx, sy)
    gn_blob, gn_peak = run_source(GatedMemory(**gkw_nosk), sx, sy)
    gm_blob, gm_peak = run_source(GatedMemory(**gkw), sx, sy)

    rows = []
    for sc in p4.SCENARIOS:
        target_models = (
            ("nocontext", restore_state(nc_blob), nc_peak),
            ("scratch", OnlineLinear(lr=lr_s, decay=1.0), 0),
            ("shuffled", restore_state(sh_blob, lr=lr_n, linear_decay=dec_n), sh_peak),
            ("naive_transfer", restore_state(nt_blob, lr=lr_n, linear_decay=dec_n), nt_peak),
            ("gated_nosk", restore_state(gn_blob, gated_kwargs=gkw_nosk), gn_peak),
            ("gated_memory", restore_state(gm_blob, gated_kwargs=gkw), gm_peak),
            ("oracle", Oracle(tgt_w[sc]), 0),
        )
        for name, model, spk in target_models:
            stats = run_target(model, tx, ty[sc], src_peak=spk)
            rows.append((seed, sc, name, *stats))
    return rows


def run(sel, seeds=p4.TEST):
    for seed in seeds:
        yield from evaluate_seed(seed, sel)


def _paired_stats(table, scenario, target, ref, col=3, denom=p4.EARLY, seeds=p4.TEST):
    diffs = []
    wins = ties = losses = 0
    for s in seeds:
        a = int(table[s, scenario, target][col])
        b = int(table[s, scenario, ref][col])
        if a > b:
            wins += 1
        elif a < b:
            losses += 1
        else:
            ties += 1
        diffs.append((a - b) * 100.0 / denom)
    d = mean(diffs)
    ci = 1.96 * stdev(diffs) / (len(diffs) ** 0.5)
    return d, d - ci, d + ci, wins, ties, losses


def report(records, sel, seeds=p4.TEST):
    table = {(int(r[0]), r[1], r[2]): r for r in records}
    expected = len(seeds) * len(p4.SCENARIOS) * len(MODELS)
    if len(table) != expected:
        raise ValueError(f"incomplete evaluation: {len(table)} != {expected}")

    refs = ("scratch", "shuffled", "naive_transfer", "gated_nosk", "oracle")
    lines = [
        "scenario model early40% full120% peak_B mean_resets mean_slow mean_ops"
    ]
    paired = {}
    for sc in p4.SCENARIOS:
        for name in MODELS:
            rows = [table[s, sc, name] for s in seeds]
            e40 = mean(int(r[3]) for r in rows) * 100.0 / p4.EARLY
            f120 = mean(int(r[4]) for r in rows) * 100.0 / p4.TGT_LEN
            pk = max(int(r[5]) for r in rows)
            rs = mean(int(r[6]) for r in rows)
            sl = mean(int(r[7]) for r in rows)
            ops = mean(int(r[8]) for r in rows) / p4.TGT_LEN
            lines.append(
                f"{sc} {name} {e40:.3f} {f120:.3f} {pk} {rs:.2f} {sl:.2f} {ops:.1f}"
            )
        for ref in refs:
            d, lo, hi, w, t, l = _paired_stats(
                table, sc, "gated_memory", ref, col=3, denom=p4.EARLY, seeds=seeds
            )
            paired[sc, ref] = (d, lo, hi, w, t, l)
            lines.append(
                f"{sc} gated_vs_{ref}_pp {d:+.4f} [{lo:+.4f},{hi:+.4f}] W/T/L={w}/{t}/{l}"
            )

    # 4-scenario macro averages
    for name in MODELS:
        rows = [table[s, sc, name] for s in seeds for sc in p4.SCENARIOS]
        e40 = mean(int(r[3]) for r in rows) * 100.0 / p4.EARLY
        f120 = mean(int(r[4]) for r in rows) * 100.0 / p4.TGT_LEN
        pk = max(int(r[5]) for r in rows)
        rs = mean(int(r[6]) for r in rows)
        sl = mean(int(r[7]) for r in rows)
        ops = mean(int(r[8]) for r in rows) / p4.TGT_LEN
        lines.append(
            f"macro {name} {e40:.3f} {f120:.3f} {pk} {rs:.2f} {sl:.2f} {ops:.1f}"
        )

    c1 = paired["related", "scratch"][1] > 0.0
    c2 = paired["related", "shuffled"][1] > 0.0
    c3 = paired["inverted", "naive_transfer"][1] > 0.0
    c4 = paired["revisit", "naive_transfer"][1] > 0.0
    verdict = "PASS" if (c1 and c2 and c3 and c4) else "FAIL"
    lines.append(
        f"criteria C1_rel_vs_scratch={'PASS' if c1 else 'FAIL'}({paired['related', 'scratch'][1]:+.4f}) "
        f"C2_rel_vs_shuffled={'PASS' if c2 else 'FAIL'}({paired['related', 'shuffled'][1]:+.4f}) "
        f"C3_inv_vs_naive={'PASS' if c3 else 'FAIL'}({paired['inverted', 'naive_transfer'][1]:+.4f}) "
        f"C4_rev_vs_naive={'PASS' if c4 else 'FAIL'}({paired['revisit', 'naive_transfer'][1]:+.4f})"
    )
    lines.append(
        f"verdict {verdict} scratch_lr={sel['scratch_lr']} "
        f"naive=({sel['naive_lr']},{sel['naive_decay']}) "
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
    """Verify archived E004 outputs byte-for-byte without writing any files."""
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
    """Measure empirical wall-clock microseconds/step on sandbox seeds 9000-9019."""
    if Path(sel_path).is_file():
        sel = json.loads(Path(sel_path).read_text(encoding="utf-8"))
    else:
        sel = dict(
            scratch_lr=0.12,
            naive_lr=0.08,
            naive_decay=0.94,
            gated_lr_fast=p4.GATED_LR_FAST,
            gated_decay_fast=0.96,
            gated_l_gate=2.4,
            gated_tau_fast=4,
        )
    bench_seeds = range(p4.SANDBOX.start, p4.SANDBOX.start + 20)
    episodes = [generate_episode(s) for s in bench_seeds]
    gkw = dict(
        lr_fast=sel["gated_lr_fast"],
        decay_fast=sel["gated_decay_fast"],
        l_gate=sel["gated_l_gate"],
        tau_fast=sel["gated_tau_fast"],
        max_skills=p4.GATED_MAX_SKILLS,
    )
    gkw_nosk = dict(gkw, max_skills=0)

    factories = {
        "nocontext": lambda w: NoContext(),
        "scratch": lambda w: OnlineLinear(lr=sel["scratch_lr"], decay=1.0),
        "shuffled": lambda w: OnlineLinear(lr=sel["naive_lr"], decay=sel["naive_decay"]),
        "naive_transfer": lambda w: OnlineLinear(lr=sel["naive_lr"], decay=sel["naive_decay"]),
        "gated_nosk": lambda w: GatedMemory(**gkw_nosk),
        "gated_memory": lambda w: GatedMemory(**gkw),
        "oracle": lambda w: Oracle(w),
    }
    print("model us_per_step ops_per_step (measured on 20 sandbox seeds, target phase)")
    for name, make in factories.items():
        steps = 0
        ops_sum = 0
        t0 = time.perf_counter()
        for _, tgt_w, sx, sy, sy_shuf, tx, ty in episodes:
            m = make(tgt_w["related"])
            if name not in ("scratch", "oracle"):
                src_labels = sy_shuf if name == "shuffled" else sy
                for x, y in zip(sx, src_labels):
                    m.predict(x)
                    m.observe(x, y)
            for x, y in zip(tx, ty["related"]):
                ops_sum += estimate_step_ops(m)
                m.predict(x)
                m.observe(x, y)
                steps += 1
        dt = time.perf_counter() - t0
        # Normalize by total predict+observe calls actually executed
        total_calls = steps if name in ("scratch", "oracle") else steps + len(episodes) * len(episodes[0][2])
        us = (dt / total_calls) * 1e6
        print(f"{name:15s} {us:8.2f} {ops_sum / steps:8.1f}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="E004 reproducible evaluation.")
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
                print(f"E004 CHECK FAILED: {msg}", flush=True)
            raise SystemExit(1)
        print(f"E004 CHECK OK: {args.out} matches byte-for-byte.", flush=True)
        return

    args.out.mkdir(parents=True, exist_ok=True)
    sel, outputs = build_outputs()
    print(
        "Development selection:",
        f"scratch_lr={sel['scratch_lr']}",
        f"naive=({sel['naive_lr']},{sel['naive_decay']})",
        f"gated=({sel['gated_lr_fast']},{sel['gated_decay_fast']},{sel['gated_l_gate']},{sel['gated_tau_fast']})",
        flush=True,
    )
    for name, content in outputs.items():
        (args.out / name).write_text(content, encoding="utf-8")
    print(outputs["summary.txt"], end="")


if __name__ == "__main__":
    main()
