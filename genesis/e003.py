"""Reproducible E003 development selection, held-out evaluation, and reporting."""
import argparse
import csv
import io
import json
from pathlib import Path
from statistics import mean, stdev

from genesis import protocol as p
from genesis import protocol3 as p3
from genesis.adaptive import ADWIN, WARMUP, EvidenceReset, dump_state
from genesis.e002 import recovery, stream
from genesis.memory import AdaptiveMemory, Discounted
from genesis.model import Frequency

OUT = Path("results/e003")
HEADER = (
    "seed scenario model a b total first40 second40 delay peak_B resets flips".split()
)


def _score_stream(model, data):
    hits = []
    for bit in data:
        hits.append(int(model.predict() == bit))
        model.observe(bit)
        size = len(dump_state(model))
        if size > p3.STATE_BYTES:
            raise RuntimeError(f"state budget exceeded: {size} > {p3.STATE_BYTES}")
    return hits


def select():
    fixed_hits = dict.fromkeys(p.WINDOWS, 0)
    stable_51 = 0
    stable_hits = dict.fromkeys(p3.THRESHOLDS, 0)
    abrupt40_hits = dict.fromkeys(p3.THRESHOLDS, 0)

    for seed in p3.DEV:
        for scenario in p.SCENARIOS:
            data, a, _ = stream(seed, scenario)
            for w in p.WINDOWS:
                h = _score_stream(Frequency(w), data)
                total = sum(h)
                fixed_hits[w] += total
                if scenario == "stable" and w == p3.LIMIT:
                    stable_51 += total
            if scenario in ("stable", "abrupt"):
                for k in p3.THRESHOLDS:
                    model = EvidenceReset(
                        limit=p3.LIMIT, threshold=k, warmup=WARMUP, retain=k
                    )
                    h = _score_stream(model, data)
                    if scenario == "stable":
                        stable_hits[k] += sum(h)
                    else:
                        abrupt40_hits[k] += sum(h[a : a + p.EARLY])

    fixed_winner = max(p.WINDOWS, key=lambda w: (fixed_hits[w], w))
    stable_steps = len(p3.DEV) * p.LENGTH
    max_drop_hits = p3.MAX_COST * stable_steps / 100.0
    qualified = [
        k for k in p3.THRESHOLDS if (stable_51 - stable_hits[k]) <= max_drop_hits
    ]
    if qualified:
        threshold_winner = max(qualified, key=lambda k: (abrupt40_hits[k], k))
    else:
        threshold_winner = max(p3.THRESHOLDS, key=lambda k: (stable_hits[k], k))

    return {
        "fixed_hits": {str(k): v for k, v in fixed_hits.items()},
        "fixed_winner": fixed_winner,
        "stable_51": stable_51,
        "stable_hits": {str(k): v for k, v in stable_hits.items()},
        "abrupt40_hits": {str(k): v for k, v in abrupt40_hits.items()},
        "qualified": qualified,
        "threshold_winner": threshold_winner,
    }


def models(threshold):
    return {
        "5": Frequency(5),
        "21": Frequency(21),
        "51": Frequency(p3.LIMIT),
        "decay": Discounted(),
        "v1": AdaptiveMemory(),
        "adwin": ADWIN(p3.DELTA),
        "v2": EvidenceReset(
            limit=p3.LIMIT, threshold=threshold, warmup=WARMUP, retain=threshold
        ),
        "t1": EvidenceReset(limit=p3.LIMIT, threshold=1, warmup=WARMUP, retain=1),
        "t1_keep": EvidenceReset(
            limit=p3.LIMIT, threshold=1, warmup=WARMUP, retain=threshold
        ),
    }


def evaluate(model, data, a, b, scenario):
    hits = []
    peak = resets = flips = 0
    last_pred = None
    last_win = None
    for bit in data:
        if isinstance(model, AdaptiveMemory):
            cur_win = model.active()
            resets += int(last_win is not None and last_win != cur_win)
            last_win = cur_win
        pred = model.predict()
        flips += int(last_pred is not None and last_pred != pred)
        last_pred = pred
        hits.append(int(pred == bit))
        triggered = model.observe(bit)
        if isinstance(model, (EvidenceReset, ADWIN)) and triggered:
            resets += 1
        size = len(dump_state(model))
        if size > p3.STATE_BYTES:
            raise RuntimeError(f"state budget exceeded: {size} > {p3.STATE_BYTES}")
        if size > peak:
            peak = size
    start = b if scenario == "return" else a
    delay = recovery(hits[start:]) if scenario in ("abrupt", "return") else ""
    return (
        sum(hits),
        sum(hits[a : a + p.EARLY]),
        sum(hits[b : b + p.EARLY]),
        delay,
        peak,
        resets,
        flips,
    )


def run(threshold):
    for seed in p3.TEST:
        for scenario in p.SCENARIOS:
            data, a, b = stream(seed, scenario)
            for name, model in models(threshold).items():
                yield (
                    seed,
                    scenario,
                    name,
                    a,
                    b,
                    *evaluate(model, data, a, b, scenario),
                )


def _paired_ci(table, scenario, col, denom, target, ref):
    diffs = [
        (int(table[s, scenario, target][col]) - int(table[s, scenario, ref][col]))
        * 100.0
        / denom
        for s in p3.TEST
    ]
    d = mean(diffs)
    ci = 1.96 * stdev(diffs) / (len(diffs) ** 0.5)
    return d, d - ci, d + ci


def report(records, fixed_winner, threshold):
    names = list(models(threshold))
    table = {(int(r[0]), r[1], r[2]): r for r in records}
    if len(table) != len(p3.TEST) * len(p.SCENARIOS) * len(names):
        raise ValueError("incomplete evaluation")

    refs = []
    for ref in (str(fixed_winner), "21", "v1", "adwin", "t1", "t1_keep"):
        if ref not in refs:
            refs.append(ref)

    lines = [
        "scenario model total% first40% second40% delay censored peak_B mean_resets mean_flips"
    ]
    summary_stats = {}
    for scenario in p.SCENARIOS:
        for name in names:
            rows = [table[s, scenario, name] for s in p3.TEST]
            rates = [
                mean(int(r[i]) for r in rows) * 100.0 / n
                for i, n in [(5, p.LENGTH), (6, p.EARLY), (7, p.EARLY)]
            ]
            delays = [int(r[8]) for r in rows if r[8] != ""]
            delay = f"{mean(delays):.2f} {delays.count(121)}" if delays else "- -"
            lines.append(
                f"{scenario} {name} "
                + " ".join(f"{v:.3f}" for v in rates)
                + f" {delay} {max(int(r[9]) for r in rows)} "
                + f"{mean(int(r[10]) for r in rows):.2f} "
                + f"{mean(int(r[11]) for r in rows):.2f}"
            )
        col = {"stable": 5, "return": 7}.get(scenario, 6)
        denom = p.LENGTH if col == 5 else p.EARLY
        for ref in refs:
            d, lo, hi = _paired_ci(table, scenario, col, denom, "v2", ref)
            summary_stats[scenario, ref] = (d, lo, hi)
            lines.append(f"{scenario} v2_vs_{ref}_pp {d:+.4f} [{lo:+.4f},{hi:+.4f}]")

    abrupt_d, abrupt_lo, _ = summary_stats["abrupt", str(fixed_winner)]
    stable_d, _, _ = summary_stats["stable", str(fixed_winner)]
    passed = abrupt_lo > 0.0 and (-stable_d) <= p3.MAX_COST
    verdict = "PASS" if passed else "FAIL"
    lines.append(
        f"verdict {verdict} fixed_winner={fixed_winner} threshold={threshold} "
        f"abrupt_lo={abrupt_lo:+.4f} stable_loss={-stable_d:+.4f}"
    )
    return "\n".join(lines)


def build_outputs():
    sel = select()
    selection_text = json.dumps(sel, indent=2) + "\n"
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(HEADER)
    writer.writerows(run(sel["threshold_winner"]))
    csv_text = buf.getvalue()
    rows = list(csv.reader(io.StringIO(csv_text)))[1:]
    summary_text = (
        report(rows, sel["fixed_winner"], sel["threshold_winner"]) + "\n"
    )
    return sel, {
        "selection.json": selection_text,
        "runs.csv": csv_text,
        "summary.txt": summary_text,
    }


def check_outputs(out_dir=OUT):
    """Verify archived E003 outputs byte-for-byte without writing any files."""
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


def main(argv=None):
    parser = argparse.ArgumentParser(description="E003 reproducible evaluation.")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Read-only check against archived CSV/selection/summary without overwriting files.",
    )
    parser.add_argument("--out", type=Path, default=OUT, help="Output directory.")
    args = parser.parse_args(argv)

    if args.check:
        mismatches = check_outputs(args.out)
        if mismatches:
            for msg in mismatches:
                print(f"E003 CHECK FAILED: {msg}", flush=True)
            raise SystemExit(1)
        print(f"E003 CHECK OK: {args.out} matches byte-for-byte.", flush=True)
        return

    args.out.mkdir(parents=True, exist_ok=True)
    sel, outputs = build_outputs()
    print(
        "Development selection:",
        f"fixed={sel['fixed_winner']}",
        f"threshold={sel['threshold_winner']}",
        f"qualified={sel['qualified']}",
        flush=True,
    )
    for name, content in outputs.items():
        (args.out / name).write_text(content, encoding="utf-8")
    print(outputs["summary.txt"], end="")


if __name__ == "__main__":
    main()
