"""Reproducible E002 development, evaluation and reporting."""
import argparse
import csv
import io
import json
import random
from pathlib import Path
from statistics import mean, stdev

from genesis import protocol as p
from genesis.memory import AdaptiveMemory, Discounted
from genesis.model import Frequency

OUT = Path("results/e002")
HEADER = "seed scenario model a b total first40 second40 delay peak_B changes".split()


def stream(seed, scenario):
    if scenario not in p.SCENARIOS:
        raise ValueError("unknown scenario")
    rng = random.Random(seed)
    a, b = rng.randint(*p.FIRST), rng.randint(*p.SECOND)
    data = []
    for t in range(p.LENGTH):
        flip = 0
        if scenario == "gradual":
            flip = min(1, max(0, (t - a + 1) / p.RAMP))
        elif scenario == "abrupt" or (scenario == "return" and t < b):
            flip = int(t >= a)
        prob = p.MAJORITY - flip * (2 * p.MAJORITY - 1)
        data.append(seed % 2 ^ int(rng.random() >= prob))
    return data, a, b


def select():
    totals = dict.fromkeys(p.WINDOWS, 0)
    for seed in p.DEV:
        for scenario in p.SCENARIOS:
            data, _, _ = stream(seed, scenario)
            for w in p.WINDOWS:
                model = Frequency(w)
                for bit in data:
                    totals[w] += int(model.predict() == bit)
                    model.observe(bit)
    return totals, max(p.WINDOWS, key=lambda w: (totals[w], w))


def recovery(hits):
    for end in range(40, 121):
        if sum(hits[end-40:end]) >= 24:
            return end
    return 121


def models(winner):
    return {"all": Frequency(), **{str(w): Frequency(w) for w in p.WINDOWS},
            "decay": Discounted(), "locked": AdaptiveMemory(winner),
            "adaptive": AdaptiveMemory()}


def evaluate(model, data, a, b, scenario):
    hits = []
    peak = changes = 0
    last = None
    for bit in data:
        if isinstance(model, AdaptiveMemory):
            current = model.active()
            changes += int(last is not None and last != current)
            last = current
        hits.append(int(model.predict() == bit))
        model.observe(bit)
        # All fields are ASCII. Convert Frequency's deque to a JSON array.
        peak = max(peak, len(json.dumps(vars(model), default=list, separators=(",", ":"))))
    start = b if scenario == "return" else a
    delay = recovery(hits[start:]) if scenario in ("abrupt", "return") else ""
    return (sum(hits), sum(hits[a:a+p.EARLY]), sum(hits[b:b+p.EARLY]),
            delay, peak, changes)


def run(winner):
    for seed in p.TEST:
        for scenario in p.SCENARIOS:
            data, a, b = stream(seed, scenario)
            for name, model in models(winner).items():
                yield (seed, scenario, name, a, b, *evaluate(model, data, a, b, scenario))


def report(records, winner):
    table = {(int(r[0]), r[1], r[2]): r for r in records}
    if len(table) != len(p.TEST) * len(p.SCENARIOS) * len(models(winner)):
        raise ValueError("incomplete evaluation")
    for seed in p.TEST:
        for scenario in p.SCENARIOS:
            if table[seed, scenario, "locked"][5:9] != table[seed, scenario, str(winner)][5:9]:
                raise ValueError("locked model disagrees with reference")
    lines = ["scenario model total% first40% second40% delay censored peak_B mean_changes"]
    for scenario in p.SCENARIOS:
        for name in models(winner):
            rows = [table[s, scenario, name] for s in p.TEST]
            rates = [mean(int(r[i]) for r in rows)*100/n
                     for i, n in [(5, p.LENGTH), (6, p.EARLY), (7, p.EARLY)]]
            delays = [int(r[8]) for r in rows if r[8] != ""]
            delay = f"{mean(delays):.2f} {delays.count(121)}" if delays else "- -"
            lines.append(f"{scenario} {name} " + " ".join(f"{v:.3f}" for v in rates)
                         + f" {delay} {max(int(r[9]) for r in rows)} "
                         + f"{mean(int(r[10]) for r in rows):.2f}")
        i = {"stable": 5, "return": 7}.get(scenario, 6)
        n = p.LENGTH if i == 5 else p.EARLY
        diffs = [(int(table[s, scenario, "adaptive"][i]) -
                  int(table[s, scenario, "locked"][i]))*100/n for s in p.TEST]
        d = mean(diffs)
        ci = 1.96 * stdev(diffs) / len(diffs)**0.5
        lines.append(f"{scenario} paired_pp {d:+.4f} [{d-ci:+.4f},{d+ci:+.4f}]")
    return "\n".join(lines)


def build_outputs():
    totals, winner = select()
    selection_text = json.dumps(dict(hits=totals, winner=winner)) + "\n"
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(HEADER)
    writer.writerows(run(winner))
    csv_text = buf.getvalue()
    rows = list(csv.reader(io.StringIO(csv_text)))[1:]
    summary_text = report(rows, winner) + "\n"
    return totals, winner, {
        "selection.json": selection_text,
        "runs.csv": csv_text,
        "summary.txt": summary_text,
    }


def check_outputs(out_dir=OUT):
    """Verify archived E002 outputs byte-for-byte without writing any files."""
    out_dir = Path(out_dir)
    _, _, expected = build_outputs()
    mismatches = []
    for name, content in expected.items():
        path = out_dir / name
        if not path.is_file():
            mismatches.append(f"missing {path}")
        elif path.read_bytes() != content.encode("utf-8"):
            mismatches.append(f"mismatch {path}")
    return mismatches


def main(argv=None):
    parser = argparse.ArgumentParser(description="E002 reproducible evaluation.")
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
                print(f"E002 CHECK FAILED: {msg}", flush=True)
            raise SystemExit(1)
        print(f"E002 CHECK OK: {args.out} matches byte-for-byte.", flush=True)
        return

    args.out.mkdir(parents=True, exist_ok=True)
    totals, winner, outputs = build_outputs()
    print("Development hits and selected window:", totals, winner, flush=True)
    for name, content in outputs.items():
        (args.out / name).write_text(content, encoding="utf-8")
    print(outputs["summary.txt"], end="")


if __name__ == "__main__":
    main()
