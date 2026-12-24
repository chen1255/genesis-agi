"""Reproducible E007 delayed partial-feedback & budgeted active querying evaluation, --check, and --bench."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import time
from collections import deque
from pathlib import Path
from statistics import mean, stdev

from genesis import protocol7 as p7
from genesis.active_stream import (
    DelayedMajorityModel,
    DelayedPersistenceModel,
    DetActiveDiagNewton,
    DetActiveGatedStream,
    estimate_active_ops,
    run_delayed_stream_blocks,
)
from genesis.realstream import GatedStream, get_split, load_dataset, logloss

OUT = Path("results/e007")
HEADER = (
    "dataset block_id start_row end_row model acc logloss brier queries query_rate "
    "peak_B shadow_promos archives w_fast w_slow w_skills mean_bald ops_total"
).split()


def _eval_delayed_dev(model, rows: tuple[tuple[tuple[float, ...], int], ...], delay: int) -> tuple[float, float, float]:
    """Fast cold-started DEV evaluation under exact token-bucket & delay rules."""
    n = len(rows)
    tokens = p7.TOKEN_INIT
    budget = p7.LABEL_BUDGET
    burst = p7.TOKEN_BURST
    queue: deque[tuple[int, tuple[float, ...], int, bool]] = deque()
    correct = 0
    tot_ll = 0.0
    q_cnt = 0
    for t, (x, y) in enumerate(rows):
        while queue and queue[0][0] <= t:
            _due, xo, yo, isp = queue.popleft()
            model.observe_labeled(xo, yo, isp)
        p = model.predict_proba(x)
        if (1 if p >= 0.5 else 0) == y:
            correct += 1
        tot_ll += logloss(p, y)
        if t > 0:
            tokens = min(burst, tokens + budget)
        want, is_probe, _ = model.propose_query(t, x, tokens)
        granted = want and (tokens >= 1.0)
        if granted:
            tokens -= 1.0
            q_cnt += 1
            queue.append((t + delay, x, y, is_probe))
        model.after_query(is_probe, granted)
        model.observe_unlabeled(x)
    return correct / n, tot_ll / n, q_cnt / n


def select_on_dev(
    datasets: dict[str, tuple[tuple[tuple[float, ...], int], ...]],
) -> dict[str, object]:
    """Symmetric 24-config DEV selection strictly on DEV splits (elec[5760:11520), weather[3159:6159))."""
    dev_splits = {name: get_split(datasets[name], name, "dev") for name in p7.DATASET_NAMES}

    # 1. online_periodic_shared (24 configs)
    per_grid: list[dict[str, object]] = []
    for lr in p7.ONLINE_LR_GRID:
        for gamma in p7.ONLINE_GAMMA_GRID:
            res: dict[str, tuple[float, float, float]] = {}
            for name in p7.DATASET_NAMES:
                spec = p7.DATASET_MAP[name]
                res[name] = _eval_delayed_dev(
                    DetActiveDiagNewton(spec.d_raw, lr=lr, gamma=gamma, policy="periodic"),
                    dev_splits[name],
                    p7.DELAYS[name],
                )
            per_grid.append(
                {
                    "lr": lr,
                    "gamma": gamma,
                    "elec_ll": res["elec"][1],
                    "weather_ll": res["weather"][1],
                    "macro_ll": 0.5 * (res["elec"][1] + res["weather"][1]),
                }
            )
    best_per = min(per_grid, key=lambda r: (r["macro_ll"], r["lr"], -r["gamma"]))

    # 2. online_uncert_shared & online_uncert_per_stream (24 configs)
    unc_grid: list[dict[str, object]] = []
    for lr in p7.ONLINE_LR_GRID:
        for gamma in p7.ONLINE_GAMMA_GRID:
            res = {}
            for name in p7.DATASET_NAMES:
                spec = p7.DATASET_MAP[name]
                res[name] = _eval_delayed_dev(
                    DetActiveDiagNewton(spec.d_raw, lr=lr, gamma=gamma, policy="uncert"),
                    dev_splits[name],
                    p7.DELAYS[name],
                )
            unc_grid.append(
                {
                    "lr": lr,
                    "gamma": gamma,
                    "elec_ll": res["elec"][1],
                    "weather_ll": res["weather"][1],
                    "elec_acc": res["elec"][0],
                    "weather_acc": res["weather"][0],
                    "macro_ll": 0.5 * (res["elec"][1] + res["weather"][1]),
                }
            )
    best_unc_shared = min(unc_grid, key=lambda r: (r["macro_ll"], r["lr"], -r["gamma"]))
    best_unc_per = {
        name: min(unc_grid, key=lambda r: (r[f"{name}_ll"], r["lr"], -r["gamma"]))
        for name in p7.DATASET_NAMES
    }

    # 3. unified gated_active (symmetric 24 configs)
    ga_grid: list[dict[str, object]] = []
    for lr_fast in p7.GATED_LR_FAST_GRID:
        for gamma_fast in p7.GATED_GAMMA_FAST_GRID:
            for gamma_slow in p7.GATED_GAMMA_SLOW_GRID:
                for w_bald in p7.GATED_W_BALD_GRID:
                    res = {}
                    for name in p7.DATASET_NAMES:
                        spec = p7.DATASET_MAP[name]
                        res[name] = _eval_delayed_dev(
                            DetActiveGatedStream(
                                spec.d_raw,
                                lr_fast=lr_fast,
                                gamma_fast=gamma_fast,
                                gamma_slow=gamma_slow,
                                w_bald=w_bald,
                                policy="bald",
                            ),
                            dev_splits[name],
                            p7.DELAYS[name],
                        )
                    ga_grid.append(
                        {
                            "lr_fast": lr_fast,
                            "gamma_fast": gamma_fast,
                            "gamma_slow": gamma_slow,
                            "w_bald": w_bald,
                            "elec_ll": res["elec"][1],
                            "weather_ll": res["weather"][1],
                            "elec_q": res["elec"][2],
                            "weather_q": res["weather"][2],
                            "macro_ll": 0.5 * (res["elec"][1] + res["weather"][1]),
                        }
                    )
    best_ga = min(
        ga_grid,
        key=lambda r: (
            r["macro_ll"],
            r["w_bald"],
            -r["gamma_slow"],
            -r["gamma_fast"],
            r["lr_fast"],
        ),
    )

    return {
        "protocol": "E007",
        "budget": p7.LABEL_BUDGET,
        "burst": p7.TOKEN_BURST,
        "probe_period": p7.PROBE_PERIOD,
        "delays": dict(p7.DELAYS),
        "grid_sizes": {
            "online_periodic": len(per_grid),
            "online_uncert": len(unc_grid),
            "gated_active": len(ga_grid),
        },
        "online_periodic_shared": {
            "lr": best_per["lr"],
            "gamma": best_per["gamma"],
            "dev_elec_ll": round(float(best_per["elec_ll"]), 6),
            "dev_weather_ll": round(float(best_per["weather_ll"]), 6),
            "dev_macro_ll": round(float(best_per["macro_ll"]), 6),
        },
        "online_uncert_shared": {
            "lr": best_unc_shared["lr"],
            "gamma": best_unc_shared["gamma"],
            "dev_elec_ll": round(float(best_unc_shared["elec_ll"]), 6),
            "dev_weather_ll": round(float(best_unc_shared["weather_ll"]), 6),
            "dev_macro_ll": round(float(best_unc_shared["macro_ll"]), 6),
        },
        "online_uncert_per_stream": {
            name: {
                "lr": best_unc_per[name]["lr"],
                "gamma": best_unc_per[name]["gamma"],
                "dev_ll": round(float(best_unc_per[name][f"{name}_ll"]), 6),
                "dev_acc": round(float(best_unc_per[name][f"{name}_acc"]), 6),
            }
            for name in p7.DATASET_NAMES
        },
        "gated_active": {
            "lr_fast": best_ga["lr_fast"],
            "gamma_fast": best_ga["gamma_fast"],
            "gamma_slow": best_ga["gamma_slow"],
            "w_bald": best_ga["w_bald"],
            "dev_elec_ll": round(float(best_ga["elec_ll"]), 6),
            "dev_weather_ll": round(float(best_ga["weather_ll"]), 6),
            "dev_macro_ll": round(float(best_ga["macro_ll"]), 6),
        },
    }


def _build_budgeted_model(model_name: str, dataset_name: str, selection: dict[str, object]):
    d_raw = p7.DATASET_MAP[dataset_name].d_raw
    if model_name == "majority_20":
        return DelayedMajorityModel(d_raw)
    if model_name == "persistence_20":
        return DelayedPersistenceModel(d_raw)
    if model_name == "online_periodic_shared":
        cfg = selection["online_periodic_shared"]
        return DetActiveDiagNewton(d_raw, lr=float(cfg["lr"]), gamma=float(cfg["gamma"]), policy="periodic")
    if model_name == "online_uncert_shared":
        cfg = selection["online_uncert_shared"]
        return DetActiveDiagNewton(d_raw, lr=float(cfg["lr"]), gamma=float(cfg["gamma"]), policy="uncert")
    if model_name == "online_uncert_per_stream":
        cfg = selection["online_uncert_per_stream"][dataset_name]
        return DetActiveDiagNewton(d_raw, lr=float(cfg["lr"]), gamma=float(cfg["gamma"]), policy="uncert")
    ga = selection["gated_active"]
    if model_name == "gated_off":
        return DetActiveGatedStream(
            d_raw,
            lr_fast=float(ga["lr_fast"]),
            gamma_fast=float(ga["gamma_fast"]),
            gamma_slow=float(ga["gamma_slow"]),
            w_bald=float(ga["w_bald"]),
            policy="bald",
            gate_enabled=False,
        )
    if model_name == "gated_passive":
        return DetActiveGatedStream(
            d_raw,
            lr_fast=float(ga["lr_fast"]),
            gamma_fast=float(ga["gamma_fast"]),
            gamma_slow=float(ga["gamma_slow"]),
            w_bald=float(ga["w_bald"]),
            policy="periodic",
            gate_enabled=True,
        )
    if model_name == "gated_uncert":
        return DetActiveGatedStream(
            d_raw,
            lr_fast=float(ga["lr_fast"]),
            gamma_fast=float(ga["gamma_fast"]),
            gamma_slow=float(ga["gamma_slow"]),
            w_bald=0.0,
            policy="uncert",
            gate_enabled=True,
        )
    if model_name == "gated_nosk":
        return DetActiveGatedStream(
            d_raw,
            lr_fast=float(ga["lr_fast"]),
            gamma_fast=float(ga["gamma_fast"]),
            gamma_slow=float(ga["gamma_slow"]),
            w_bald=float(ga["w_bald"]),
            policy="bald",
            gate_enabled=True,
            max_skills=0,
        )
    if model_name == "gated_active":
        return DetActiveGatedStream(
            d_raw,
            lr_fast=float(ga["lr_fast"]),
            gamma_fast=float(ga["gamma_fast"]),
            gamma_slow=float(ga["gamma_slow"]),
            w_bald=float(ga["w_bald"]),
            policy="bald",
            gate_enabled=True,
            max_skills=p7.GATED_MAX_SKILLS,
        )
    raise ValueError(f"unknown budgeted model: {model_name!r}")


def _eval_oracle_full_100(
    dataset_name: str,
    rows: tuple[tuple[tuple[float, ...], int], ...],
    start_row_offset: int,
    block_size: int,
) -> list[dict[str, object]]:
    """Reference ceiling: E006 GatedStream with 100% immediate labels (delay=0)."""
    spec = p7.DATASET_MAP[dataset_name]
    cfg = p7.ORACLE_FULL_100_CFG
    m = GatedStream(
        spec.d_raw,
        lr_fast=cfg["lr_fast"],
        gamma_fast=cfg["gamma_fast"],
        gamma_slow=cfg["gamma_slow"],
        alpha_share=cfg["alpha_share"],
    )
    n_blks = len(rows) // block_size
    out: list[dict[str, object]] = []
    prev_promos = 0
    prev_arch = 0
    for bi in range(n_blks):
        b_start = bi * block_size
        b_end = b_start + block_size
        correct = 0
        tot_ll = 0.0
        tot_brier = 0.0
        peak_b = 0
        sum_wf = 0.0
        sum_ws = 0.0
        sum_wk = 0.0
        ops_total = 0
        for t in range(b_start, b_end):
            x, y = rows[t]
            p = m.predict_proba(x)
            if (1 if p >= 0.5 else 0) == y:
                correct += 1
            tot_ll += logloss(p, y)
            d = p - float(y)
            tot_brier += d * d
            n_sk = len(m.skills)
            sh = m.shadow_active
            ops_total += estimate_active_ops("oracle_full_100", spec.d_raw, n_sk, True, sh)
            m.observe(x, y)
            sum_wf += m.last_w_fast
            sum_ws += m.last_w_slow
            sum_wk += m.last_w_skills
            sz = len(m.dump_state())
            if sz > peak_b:
                peak_b = sz
        cur_p = m.n_shadow_promos
        cur_a = m.n_archives
        out.append(
            {
                "dataset": dataset_name,
                "block_id": bi,
                "start_row": start_row_offset + b_start,
                "end_row": start_row_offset + b_end,
                "model": "oracle_full_100",
                "acc": correct / block_size,
                "logloss": tot_ll / block_size,
                "brier": tot_brier / block_size,
                "queries": block_size,
                "query_rate": 1.0,
                "peak_B": peak_b,
                "shadow_promos": cur_p - prev_promos,
                "archives": cur_a - prev_arch,
                "w_fast": sum_wf / block_size,
                "w_slow": sum_ws / block_size,
                "w_skills": sum_wk / block_size,
                "mean_bald": 0.0,
                "ops_total": ops_total,
            }
        )
        prev_promos = cur_p
        prev_arch = cur_a
    return out


def evaluate_test(
    datasets: dict[str, tuple[tuple[tuple[float, ...], int], ...]],
    selection: dict[str, object],
    check_state_every_step: bool = True,
) -> list[dict[str, object]]:
    out_rows: list[dict[str, object]] = []
    for spec in p7.DATASETS:
        ds = spec.name
        test_rows = get_split(datasets[ds], ds, "test")
        delay = p7.DELAYS[ds]
        for mname in p7.BUDGETED_MODELS:
            model = _build_budgeted_model(mname, ds, selection)
            out_rows.extend(
                run_delayed_stream_blocks(
                    model=model,
                    model_name=mname,
                    dataset_name=ds,
                    rows=test_rows,
                    start_row_offset=spec.test_start,
                    block_size=spec.block_size,
                    delay=delay,
                    budget=p7.LABEL_BUDGET,
                    burst=p7.TOKEN_BURST,
                    check_state_every_step=check_state_every_step,
                )
            )
        out_rows.extend(_eval_oracle_full_100(ds, test_rows, spec.test_start, spec.block_size))
    return out_rows


def format_runs_csv(rows: list[dict[str, object]]) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(HEADER)
    for r in rows:
        writer.writerow(
            [
                r["dataset"],
                int(r["block_id"]),
                int(r["start_row"]),
                int(r["end_row"]),
                r["model"],
                f"{float(r['acc']):.8f}",
                f"{float(r['logloss']):.8f}",
                f"{float(r['brier']):.8f}",
                int(r["queries"]),
                f"{float(r['query_rate']):.8f}",
                int(r["peak_B"]),
                int(r["shadow_promos"]),
                int(r["archives"]),
                f"{float(r['w_fast']):.8f}",
                f"{float(r['w_slow']):.8f}",
                f"{float(r['w_skills']):.8f}",
                f"{float(r['mean_bald']):.8f}",
                int(r["ops_total"]),
            ]
        )
    return buf.getvalue()


def parse_runs_csv(csv_text: str) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for r in csv.DictReader(io.StringIO(csv_text)):
        rows.append(
            {
                "dataset": r["dataset"],
                "block_id": int(r["block_id"]),
                "start_row": int(r["start_row"]),
                "end_row": int(r["end_row"]),
                "model": r["model"],
                "acc": float(r["acc"]),
                "logloss": float(r["logloss"]),
                "brier": float(r["brier"]),
                "queries": int(r["queries"]),
                "query_rate": float(r["query_rate"]),
                "peak_B": int(r["peak_B"]),
                "shadow_promos": int(r["shadow_promos"]),
                "archives": int(r["archives"]),
                "w_fast": float(r["w_fast"]),
                "w_slow": float(r["w_slow"]),
                "w_skills": float(r["w_skills"]),
                "mean_bald": float(r["mean_bald"]),
                "ops_total": int(r["ops_total"]),
            }
        )
    return rows


def paired_block_stats(
    vals_a: list[float],
    vals_b: list[float],
    lower_is_better: bool = True,
) -> tuple[float, float, float, float, int, int, int]:
    assert len(vals_a) == len(vals_b) and len(vals_a) >= 2
    diffs = [a - b for a, b in zip(vals_a, vals_b)]
    mu = mean(diffs)
    se = stdev(diffs) / math.sqrt(len(diffs))
    lo = mu - p7.CI_Z * se
    hi = mu + p7.CI_Z * se
    wins = ties = losses = 0
    for d in diffs:
        if abs(d) <= 1e-12:
            ties += 1
        elif (d < 0.0) if lower_is_better else (d > 0.0):
            wins += 1
        else:
            losses += 1
    return mu, se, lo, hi, wins, ties, losses


def build_summary(rows: list[dict[str, object]], selection: dict[str, object]) -> tuple[str, dict[str, object]]:
    by_dm: dict[tuple[str, str], list[dict[str, object]]] = {}
    for r in rows:
        by_dm.setdefault((str(r["dataset"]), str(r["model"])), []).append(r)
    for k in by_dm:
        by_dm[k].sort(key=lambda r: int(r["block_id"]))

    lines: list[str] = []
    lines.append("E007 Real-World Delayed Partial-Feedback & Active Querying Summary")
    lines.append("==================================================================")
    lines.append(
        f"Budget: {p7.LABEL_BUDGET*100:.0f}% (burst={p7.TOKEN_BURST:.0f}, probe=1/{p7.PROBE_PERIOD}) | "
        f"Delays: elec={p7.DELAYS['elec']} (6h), weather={p7.DELAYS['weather']} (7d) | State cap: {p7.STATE_CAP_BYTES} B"
    )
    op = selection["online_periodic_shared"]
    ou = selection["online_uncert_shared"]
    oup = selection["online_uncert_per_stream"]
    ga = selection["gated_active"]
    lines.append(
        f"DEV online_periodic_shared   : lr={op['lr']} gamma={op['gamma']} (DEV macro={op['dev_macro_ll']:.6f})"
    )
    lines.append(
        f"DEV online_uncert_shared     : lr={ou['lr']} gamma={ou['gamma']} (DEV macro={ou['dev_macro_ll']:.6f})"
    )
    lines.append(
        f"DEV online_uncert_per_stream : elec(lr={oup['elec']['lr']}, g={oup['elec']['gamma']}) | "
        f"weather(lr={oup['weather']['lr']}, g={oup['weather']['gamma']})"
    )
    lines.append(
        f"DEV gated_active (unified)   : lr_fast={ga['lr_fast']} gamma_fast={ga['gamma_fast']} "
        f"gamma_slow={ga['gamma_slow']} w_bald={ga['w_bald']} (DEV macro={ga['dev_macro_ll']:.6f})"
    )
    lines.append("")

    agg_ll: dict[tuple[str, str], float] = {}
    agg_acc: dict[tuple[str, str], float] = {}
    agg_br: dict[tuple[str, str], float] = {}
    agg_q: dict[tuple[str, str], float] = {}
    agg_pk: dict[tuple[str, str], int] = {}
    agg_ops: dict[tuple[str, str], float] = {}

    for spec in p7.DATASETS:
        ds = spec.name
        n_steps = spec.test_blocks * spec.block_size
        lines.append(
            f"--- HELD-OUT TEST: {ds.upper()} ({spec.test_blocks}x{spec.block_size}={n_steps} steps, delay={p7.DELAYS[ds]}) ---"
        )
        lines.append(
            f"{'model':26s} {'logloss':>9s} {'acc(%)':>8s} {'brier':>8s} {'q(%)':>6s} {'peakB':>6s} "
            f"{'ops/st':>7s} {'pr/ar':>7s} {'w_f/w_s/w_k':>17s}"
        )
        for m in p7.MODEL_NAMES:
            blks = by_dm[(ds, m)]
            m_ll = mean(float(r["logloss"]) for r in blks)
            m_ac = mean(float(r["acc"]) for r in blks)
            m_br = mean(float(r["brier"]) for r in blks)
            m_q = sum(int(r["queries"]) for r in blks) / n_steps
            pk = max(int(r["peak_B"]) for r in blks)
            ops = sum(int(r["ops_total"]) for r in blks) / n_steps
            pr = sum(int(r["shadow_promos"]) for r in blks)
            ar = sum(int(r["archives"]) for r in blks)
            wf = mean(float(r["w_fast"]) for r in blks)
            ws = mean(float(r["w_slow"]) for r in blks)
            wk = mean(float(r["w_skills"]) for r in blks)
            agg_ll[(ds, m)] = m_ll
            agg_acc[(ds, m)] = m_ac
            agg_br[(ds, m)] = m_br
            agg_q[(ds, m)] = m_q
            agg_pk[(ds, m)] = pk
            agg_ops[(ds, m)] = ops
            lines.append(
                f"{m:26s} {m_ll:9.5f} {m_ac*100:8.3f} {m_br:8.5f} {m_q*100:6.2f} {pk:6d} "
                f"{ops:7.1f} {pr:3d}/{ar:<3d} {wf:5.2f}/{ws:5.2f}/{wk:5.2f}"
            )
        lines.append("")

    lines.append("--- MACRO AVERAGE ACROSS BOTH REAL STREAMS (0.5*elec + 0.5*weather) ---")
    lines.append(f"{'model':26s} {'macro_ll':>9s} {'macro_acc(%)':>12s} {'macro_brier':>11s} {'avg_q(%)':>8s} {'max_B':>6s} {'avg_ops':>8s}")
    for m in p7.MODEL_NAMES:
        mll = 0.5 * (agg_ll[("elec", m)] + agg_ll[("weather", m)])
        mac = 0.5 * (agg_acc[("elec", m)] + agg_acc[("weather", m)])
        mbr = 0.5 * (agg_br[("elec", m)] + agg_br[("weather", m)])
        mq = 0.5 * (agg_q[("elec", m)] + agg_q[("weather", m)])
        pk = max(agg_pk[("elec", m)], agg_pk[("weather", m)])
        ops = 0.5 * (agg_ops[("elec", m)] + agg_ops[("weather", m)])
        lines.append(f"{m:26s} {mll:9.5f} {mac*100:12.3f} {mbr:11.5f} {mq*100:8.2f} {pk:6d} {ops:8.1f}")
    lines.append("")

    lines.append("--- PAIRED BLOCK COMPARISONS (gated_active - baseline; negative dLL / positive dAcc favors gated_active) ---")
    targets = (
        "online_periodic_shared",
        "online_uncert_shared",
        "online_uncert_per_stream",
        "gated_passive",
        "gated_uncert",
        "gated_nosk",
        "gated_off",
        "oracle_full_100",
    )
    p_ll: dict[tuple[str, str], tuple[float, float, float, float, int, int, int]] = {}
    p_macro: dict[str, tuple[float, float, float, float]] = {}
    for target in targets:
        for ds in p7.DATASET_NAMES:
            ga_ll = [float(r["logloss"]) for r in by_dm[(ds, "gated_active")]]
            tg_ll = [float(r["logloss"]) for r in by_dm[(ds, target)]]
            st_ll = paired_block_stats(ga_ll, tg_ll, lower_is_better=True)
            p_ll[(ds, target)] = st_ll

            ga_ac = [float(r["acc"]) for r in by_dm[(ds, "gated_active")]]
            tg_ac = [float(r["acc"]) for r in by_dm[(ds, target)]]
            st_ac = paired_block_stats(ga_ac, tg_ac, lower_is_better=False)

            mu, _se, lo, hi, w, t, l = st_ll
            mua, _sea, loa, hia, wa, ta, la = st_ac
            lines.append(
                f"  vs {target:24s} [{ds:7s}] "
                f"dLL={mu:+.5f} [{lo:+.5f},{hi:+.5f}] W/T/L={w:2d}/{t:2d}/{l:2d} | "
                f"dAcc={mua*100:+.3f}pp [{loa*100:+.3f},{hia*100:+.3f}] W/T/L={wa:2d}/{ta:2d}/{la:2d}"
            )
        mue, see = p_ll[("elec", target)][:2]
        muw, sew = p_ll[("weather", target)][:2]
        mmu = 0.5 * (mue + muw)
        mse = 0.5 * math.sqrt(see * see + sew * sew)
        mlo = mmu - p7.CI_Z * mse
        mhi = mmu + p7.CI_Z * mse
        p_macro[target] = (mmu, mse, mlo, mhi)
        lines.append(f"  vs {target:24s} [MACRO  ] dLL={mmu:+.5f} [{mlo:+.5f},{mhi:+.5f}]")
    lines.append("")

    # Pre-registered C0 + C1..C4 evaluation
    c0_ok = True
    c0_fails: list[str] = []
    for spec in p7.DATASETS:
        ds = spec.name
        n_steps = spec.test_blocks * spec.block_size
        tot_q = sum(int(r["queries"]) for r in by_dm[(ds, "gated_active")])
        if tot_q > int(math.floor(p7.LABEL_BUDGET * n_steps + 1e-9)) + 1:
            c0_ok = False
            c0_fails.append(f"{ds}:budget")
        for anc in ("majority_20", "persistence_20"):
            if not (agg_ll[(ds, "gated_active")] < agg_ll[(ds, anc)] and agg_acc[(ds, "gated_active")] > agg_acc[(ds, anc)]):
                c0_ok = False
                c0_fails.append(f"{ds}:{anc}")

    c1_m = p_macro["online_periodic_shared"]
    c1_e = p_ll[("elec", "online_periodic_shared")][0]
    c1_w = p_ll[("weather", "online_periodic_shared")][0]
    c1_ok = (c1_m[3] < 0.0) and (c1_e < 0.0) and (c1_w < 0.0)

    c2_m = p_macro["online_uncert_shared"]
    c2_e = p_ll[("elec", "online_uncert_shared")][0]
    c2_w = p_ll[("weather", "online_uncert_shared")][0]
    c2_ok = (c2_m[3] < 0.0) and (c2_e <= p7.MAX_STREAM_REGRESSION) and (c2_w <= p7.MAX_STREAM_REGRESSION)

    c3_m = p_macro["gated_passive"]
    c3_e = p_ll[("elec", "gated_passive")][0]
    c3_w = p_ll[("weather", "gated_passive")][0]
    c3_ok = (c3_m[3] < 0.0) and (c3_e <= p7.MAX_STREAM_REGRESSION) and (c3_w <= p7.MAX_STREAM_REGRESSION)

    c4_m = p_macro["gated_nosk"]
    c4_e = p_ll[("elec", "gated_nosk")][0]
    c4_w = p_ll[("weather", "gated_nosk")][0]
    c4_ok = (c4_m[3] < 0.0) and (c4_e <= p7.MAX_STREAM_REGRESSION) and (c4_w <= p7.MAX_STREAM_REGRESSION)

    verdict = "PASS" if (c0_ok and c1_ok and c2_ok and c3_ok and c4_ok) else "FAIL"

    lines.append("--- PRE-REGISTERED CRITERIA EVALUATION ---")
    lines.append(f"C0 Anchor & budget sanity: {'PASS' if c0_ok else 'FAIL (' + ','.join(c0_fails) + ')'}")
    lines.append(
        f"C1 vs online_periodic_shared (macro CI hi<0, both<0): "
        f"macro={c1_m[0]:+.5f} [{c1_m[2]:+.5f},{c1_m[3]:+.5f}], elec={c1_e:+.5f}, weather={c1_w:+.5f} -> {'PASS' if c1_ok else 'FAIL'}"
    )
    lines.append(
        f"C2 vs online_uncert_shared (macro CI hi<0, each<=+0.002): "
        f"macro={c2_m[0]:+.5f} [{c2_m[2]:+.5f},{c2_m[3]:+.5f}], elec={c2_e:+.5f}, weather={c2_w:+.5f} -> {'PASS' if c2_ok else 'FAIL'}"
    )
    lines.append(
        f"C3 active vs gated_passive (macro CI hi<0, each<=+0.002): "
        f"macro={c3_m[0]:+.5f} [{c3_m[2]:+.5f},{c3_m[3]:+.5f}], elec={c3_e:+.5f}, weather={c3_w:+.5f} -> {'PASS' if c3_ok else 'FAIL'}"
    )
    lines.append(
        f"C4 episodic skills vs gated_nosk (macro CI hi<0, each<=+0.002): "
        f"macro={c4_m[0]:+.5f} [{c4_m[2]:+.5f},{c4_m[3]:+.5f}], elec={c4_e:+.5f}, weather={c4_w:+.5f} -> {'PASS' if c4_ok else 'FAIL'}"
    )
    lines.append(f"OVERALL VERDICT: {verdict}")

    meta = {
        "c0_ok": c0_ok,
        "c1_ok": c1_ok,
        "c2_ok": c2_ok,
        "c3_ok": c3_ok,
        "c4_ok": c4_ok,
        "verdict": verdict,
    }
    return "\n".join(lines) + "\n", meta


def run_benchmark(datasets: dict[str, tuple[tuple[tuple[float, ...], int], ...]], selection: dict[str, object]) -> None:
    print("E007 Per-Step Compute Benchmark (SANDBOX prefixes: elec 5760 + weather 3159 = 8919 steps, B=20% delayed)")
    sb = {name: get_split(datasets[name], name, "sandbox") for name in p7.DATASET_NAMES}
    total_steps = sum(len(v) for v in sb.values())
    for mname in p7.BUDGETED_MODELS:
        t0 = time.perf_counter()
        peak_b = 0
        for name in p7.DATASET_NAMES:
            m = _build_budgeted_model(mname, name, selection)
            _eval_delayed_dev(m, sb[name], p7.DELAYS[name])
            peak_b = max(peak_b, len(m.dump_state()))
        dt = time.perf_counter() - t0
        print(f"  {mname:26s}  {dt * 1e6 / total_steps:6.2f} us/step  peak_B={peak_b:3d} B")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="E007 delayed partial-feedback active querying experiment")
    parser.add_argument("--out", type=Path, default=OUT, help="Output directory")
    parser.add_argument("--check", action="store_true", help="Read-only reproducibility check")
    parser.add_argument("--bench", action="store_true", help="Benchmark latency on SANDBOX splits")
    args = parser.parse_args(argv)

    datasets = {name: load_dataset(name) for name in p7.DATASET_NAMES}
    selection = select_on_dev(datasets)

    if args.bench:
        run_benchmark(datasets, selection)
        return 0

    rows = evaluate_test(datasets, selection, check_state_every_step=True)
    sel_text = json.dumps(selection, indent=2, sort_keys=True) + "\n"
    csv_text = format_runs_csv(rows)
    sum_text, _meta = build_summary(parse_runs_csv(csv_text), selection)

    if args.check:
        for fname, content in (
            ("selection.json", sel_text),
            ("runs.csv", csv_text),
            ("summary.txt", sum_text),
        ):
            fpath = args.out / fname
            if not fpath.exists():
                raise SystemExit(f"missing archived file: {fpath}")
            disk = fpath.read_text(encoding="utf-8")
            if disk != content:
                h_d = hashlib.sha256(disk.encode("utf-8")).hexdigest()[:16]
                h_n = hashlib.sha256(content.encode("utf-8")).hexdigest()[:16]
                raise SystemExit(f"E007 --check mismatch for {fpath}: disk={h_d} != recomputed={h_n}")
        print(f"E007 --check OK: all 3 archived files in {args.out} match byte-for-byte.")
        return 0

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "selection.json").write_text(sel_text, encoding="utf-8")
    (args.out / "runs.csv").write_text(csv_text, encoding="utf-8")
    (args.out / "summary.txt").write_text(sum_text, encoding="utf-8")
    print(sum_text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
