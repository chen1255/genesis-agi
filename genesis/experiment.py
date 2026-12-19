"""Run with python -m genesis.experiment. Standard library only."""
import csv
import random
from statistics import mean, stdev

from genesis.model import Constant, Frequency

SEEDS = range(100)
HALF = 200
EARLY = 40
WINDOW = 21
METHODS = {"fixed": Constant, "all": Frequency, "recent": lambda: Frequency(WINDOW)}


def stream(seed, switch):
    rng = random.Random(seed)
    # Counterbalance the initial majority across seeds.
    for t in range(2 * HALF):
        majority = (seed % 2) ^ int(switch and t >= HALF)
        yield majority if rng.random() < 0.65 else 1 - majority


def score(model, observations):
    hits = []
    for bit in observations:
        guess = model.predict()
        hits.append(int(guess == bit))
        model.observe(bit)
    return hits


def rows():
    for seed in SEEDS:
        for condition in ("stable", "switch"):
            data = tuple(stream(seed, condition == "switch"))
            for name, factory in METHODS.items():
                hits = score(factory(), data)
                yield dict(seed=seed, condition=condition, method=name,
                           first=sum(hits[:HALF]), early=sum(hits[HALF:HALF+EARLY]),
                           second=sum(hits[HALF:]), total=sum(hits))


def report(data):
    lines = ["condition metric fixed% all% recent% paired_delta_pp approx95%"]
    for condition in ("stable", "switch"):
        for metric, length in (("early", EARLY), ("second", HALF), ("total", 2*HALF)):
            scores = {(r["method"], r["seed"]): 100*r[metric]/length
                      for r in data if r["condition"] == condition}
            averages = [mean(scores[m, s] for s in SEEDS) for m in METHODS]
            diffs = [scores["recent", s] - scores["all", s] for s in SEEDS]
            d = mean(diffs)
            margin = 1.96 * stdev(diffs) / len(diffs)**0.5
            lines.append(f"{condition} {metric} " +
                         " ".join(f"{v:.3f}" for v in averages) +
                         f" {d:+.3f} [{d-margin:+.2f},{d+margin:+.2f}]")
    return "\n".join(lines)


if __name__ == "__main__":
    data = list(rows())
    with open("results/runs.csv", "w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=list(data[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(data)
    print(report(data))
