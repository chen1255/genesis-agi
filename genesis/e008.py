"""Reproducible E008 3-stream decoupled active learning DEV selection, TEST evaluation, --check, and --bench."""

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

from genesis import protocol8 as p8
from genesis.decoupled_stream import (
    CalibratedActiveDiagNewton,
    DecoupledCalibratedGated,
    E008MajorityModel,
    E008PersistenceModel,
    estimate_e008_ops,
    get_e008_split,
    load_e008_dataset,
    run_e008_blocks,
)
from genesis.realstream import GatedStream, logloss

OUT = Path("results/e008")
HEADER = (
    "dataset block_id start_row end_row model acc logloss brier queries query_rate "
    "peak_B shadow_promos archives w_fast w_slow w_skills a_cal b_cal ops_total"
).split()


def _eval_delayed_dev(model, rows: tuple[tuple[tuple[float, ...], int], ...], delay: int) -> tuple[float, float, float]:
    n = len(rows)
    tokens = p8.TOKEN_INIT
    budget = p8.LABEL_BUDGET
    burst = p8.TOKEN_BURST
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
        want, isp, _ = model.propose_query(t, x, tokens)
        granted = want and (tokens >= 1.0)
        if granted:
            tokens -= 1.0
            q_cnt += 1
            queue.append((t + delay, x, y, isp))
        model.after_query(isp, granted)
        model.observe_unlabeled(x)
    return correct / n, tot_ll / n, q_cnt / n


def select_on_dev(
    datasets: dict[str, tuple[tuple[tuple[float, ...], int], ...]],
) -> dict[str, object]:
    """Symmetric 24-config DEV selection across all 3 real streams (elec, weather, airlines)."""
    dev_splits = {name: get_e008_split(datasets[name], name, "dev") for name in p8.DATASET_NAMES}

    def eval_online_grid(policy: str, use_cal: bool) -> list[dict[str, object]]:
        res_list: list[dict[str, object]] = []
        for lr in p8.ONLINE_LR_GRID:
            for gamma in p8.ONLINE_GAMMA_GRID:
                per_ll: dict[str, float] = {}
                per_acc: dict[str, float] = {}
                for name in p8.DATASET_NAMES:
                    spec = p8.DATASET_MAP[name]
                    acc, ll, _ = _eval_delayed_dev(
                        CalibratedActiveDiagNewton(spec.d_raw, lr=lr, gamma=gamma, policy=policy, use_cal=use_cal),
                        dev_splits[name],
                        p8.DELAYS[name],
                    )
                    per_ll[name] = ll
                    per_acc[name] = acc
                macro3 = sum(per_ll[n] for n in p8.DATASET_NAMES) / 3.0
                res_list.append(
                    {
                        "lr": lr,
                        "gamma": gamma,
                        "elec_ll": per_ll["elec"],
                        "weather_ll": per_ll["weather"],
                        "airlines_ll": per_ll["airlines"],
                        "elec_acc": per_acc["elec"],
                        "weather_acc": per_acc["weather"],
                        "airlines_acc": per_acc["airlines"],
                        "macro_ll": macro3,
                    }
                )
        return res_list

    per_grid = eval_online_grid("periodic", False)
    best_per_sh = min(per_grid, key=lambda r: (r["macro_ll"], r["lr"], -r["gamma"]))
    best_per_ps = {
        name: min(per_grid, key=lambda r: (r[f"{name}_ll"], r["lr"], -r["gamma"]))
        for name in p8.DATASET_NAMES
    }

    unc_grid = eval_online_grid("uncert", False)
    best_unc_sh = min(unc_grid, key=lambda r: (r["macro_ll"], r["lr"], -r["gamma"]))

    cal_unc_grid = eval_online_grid("uncert", True)
    best_cal_unc_sh = min(cal_unc_grid, key=lambda r: (r["macro_ll"], r["lr"], -r["gamma"]))

    # Symmetric 24-config grid for unified gated_decoupled
    gd_grid: list[dict[str, object]] = []
    for lr_fast in p8.GATED_LR_FAST_GRID:
        for gamma_fast in p8.GATED_GAMMA_FAST_GRID:
            for gamma_slow in p8.GATED_GAMMA_SLOW_GRID:
                for w_bald in p8.GATED_W_BALD_GRID:
                    per_ll = {}
                    for name in p8.DATASET_NAMES:
                        spec = p8.DATASET_MAP[name]
                        _, ll, _ = _eval_delayed_dev(
                            DecoupledCalibratedGated(
                                spec.d_raw,
                                lr_fast=lr_fast,
                                gamma_fast=gamma_fast,
                                gamma_slow=gamma_slow,
                                w_bald=w_bald,
                                policy="decoupled",
                                use_cal=True,
                            ),
                            dev_splits[name],
                            p8.DELAYS[name],
                        )
                        per_ll[name] = ll
                    macro3 = sum(per_ll[n] for n in p8.DATASET_NAMES) / 3.0
                    gd_grid.append(
                        {
                            "lr_fast": lr_fast,
                            "gamma_fast": gamma_fast,
                            "gamma_slow": gamma_slow,
                            "w_bald": w_bald,
                            "elec_ll": per_ll["elec"],
                            "weather_ll": per_ll["weather"],
                            "airlines_ll": per_ll["airlines"],
                            "macro_ll": macro3,
                        }
                    )
    best_gd = min(
        gd_grid,
        key=lambda r: (r["macro_ll"], r["w_bald"], -r["gamma_slow"], -r["gamma_fast"], r["lr_fast"]),
    )

    return {
        "protocol": "E008",
        "budget": p8.LABEL_BUDGET,
        "burst": p8.TOKEN_BURST,
        "probe_period": p8.PROBE_PERIOD,
        "delays": dict(p8.DELAYS),
        "grid_sizes": {
            "online_periodic": len(per_grid),
            "online_uncert": len(unc_grid),
            "online_cal_uncert": len(cal_unc_grid),
            "gated_decoupled": len(gd_grid),
        },
        "online_periodic_shared": {
            "lr": best_per_sh["lr"],
            "gamma": best_per_sh["gamma"],
            "dev_macro_ll": round(float(best_per_sh["macro_ll"]), 6),
        },
        "online_periodic_per_stream": {
            name: {
                "lr": best_per_ps[name]["lr"],
                "gamma": best_per_ps[name]["gamma"],
                "dev_ll": round(float(best_per_ps[name][f"{name}_ll"]), 6),
            }
            for name in p8.DATASET_NAMES
        },
        "online_uncert_shared": {
            "lr": best_unc_sh["lr"],
            "gamma": best_unc_sh["gamma"],
            "dev_macro_ll": round(float(best_unc_sh["macro_ll"]), 6),
        },
        "online_cal_uncert_shared": {
            "lr": best_cal_unc_sh["lr"],
            "gamma": best_cal_unc_sh["gamma"],
            "dev_macro_ll": round(float(best_cal_unc_sh["macro_ll"]), 6),
        },
        "gated_decoupled": {
            "lr_fast": best_gd["lr_fast"],
            "gamma_fast": best_gd["gamma_fast"],
            "gamma_slow": best_gd["gamma_slow"],
            "w_bald": best_gd["w_bald"],
            "dev_elec_ll": round(float(best_gd["elec_ll"]), 6),
            "dev_weather_ll": round(float(best_gd["weather_ll"]), 6),
            "dev_airlines_ll": round(float(best_gd["airlines_ll"]), 6),
            "dev_macro_ll": round(float(best_gd["macro_ll"]), 6),
        },
    }


def _build_budgeted_model(model_name: str, dataset_name: str, selection: dict[str, object]):
    d_raw = p8.DATASET_MAP[dataset_name].d_raw
    if model_name == "majority_20":
        return E008MajorityModel(d_raw)
    if model_name == "persistence_20":
        return E008PersistenceModel(d_raw)
    if model_name == "online_periodic_shared":
        c = selection["online_periodic_shared"]
        return CalibratedActiveDiagNewton(d_raw, lr=float(c["lr"]), gamma=float(c["gamma"]), policy="periodic", use_cal=False)
    if model_name == "online_periodic_per_stream":
        c = selection["online_periodic_per_stream"][dataset_name]
        return CalibratedActiveDiagNewton(d_raw, lr=float(c["lr"]), gamma=float(c["gamma"]), policy="periodic", use_cal=False)
    if model_name == "online_uncert_shared":
        c = selection["online_uncert_shared"]
        return CalibratedActiveDiagNewton(d_raw, lr=float(c["lr"]), gamma=float(c["gamma"]), policy="uncert", use_cal=False)
    if model_name == "online_cal_uncert_shared":
        c = selection["online_cal_uncert_shared"]
        return CalibratedActiveDiagNewton(d_raw, lr=float(c["lr"]), gamma=float(c["gamma"]), policy="uncert", use_cal=True)

    gd = selection["gated_decoupled"]
    base_kw = dict(
        lr_fast=float(gd["lr_fast"]),
        gamma_fast=float(gd["gamma_fast"]),
        gamma_slow=float(gd["gamma_slow"]),
        w_bald=float(gd["w_bald"]),
    )
    if model_name == "gated_off":
        return DecoupledCalibratedGated(d_raw, policy="decoupled", use_cal=False, gate_enabled=False, **base_kw)
    if model_name == "gated_nocal":
        return DecoupledCalibratedGated(d_raw, policy="decoupled", use_cal=False, gate_enabled=True, **base_kw)
    if model_name == "gated_passive":
        return DecoupledCalibratedGated(d_raw, policy="periodic", use_cal=True, gate_enabled=True, **base_kw)
    if model_name == "gated_uncert":
        kw = dict(base_kw)
        kw["w_bald"] = 0.0
        return DecoupledCalibratedGated(d_raw, policy="uncert", use_cal=True, gate_enabled=True, **kw)
    if model_name == "gated_nosk":
        return DecoupledCalibratedGated(d_raw, policy="decoupled", use_cal=True, gate_enabled=True, max_skills=0, **base_kw)
    if model_name == "gated_decoupled":
        return DecoupledCalibratedGated(d_raw, policy="decoupled", use_cal=True, gate_enabled=True, max_skills=p8.GATED_MAX_SKILLS, **base_kw)
    raise ValueError(f"unknown model: {model_name!r}")


def _eval_oracle_full_100(
    dataset_name: str,
    rows: tuple[tuple[tuple[float, ...], int], ...],
    start_row_offset: int,
    block_size: int,
) -> list[dict[str, object]]:
    spec = p8.DATASET_MAP[dataset_name]
    cfg = p8.ORACLE_FULL_100_CFG
    m = GatedStream(
        spec.d_raw,
        lr_fast=cfg["lr_fast"],
        gamma_fast=cfg["gamma_fast"],
        gamma_slow=cfg["gamma_slow"],
        alpha_share=cfg["alpha_share"],
    )
    n_blks = len(rows) // block_size
    out: list[dict[str, object]] = []
    prev_p = prev_a = 0
    for bi in range(n_blks):
        b_start = bi * block_size
        b_end = b_start + block_size
        correct = 0
        tot_ll = tot_brier = sum_wf = sum_ws = sum_wk = 0.0
        peak_b = ops_total = 0
        for t in range(b_start, b_end):
            x, y = rows[t]
            p = m.predict_proba(x)
            if (1 if p >= 0.5 else 0) == y:
                correct += 1
            tot_ll += logloss(p, y)
            d = p - float(y)
            tot_brier += d * d
            ops_total += estimate_e008_ops("oracle_full_100", spec.d_raw, len(m.skills), True, True, m.shadow_active)
            m.observe(x, y)
            sum_wf += m.last_w_fast
            sum_ws += m.last_w_slow
            sum_wk += m.last_w_skills
            sz = len(m.dump_state())
            if sz > peak_b:
                peak_b = sz
        cur_p, cur_a = m.n_shadow_promos, m.n_archives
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
                "shadow_promos": cur_p - prev_p,
                "archives": cur_a - prev_a,
                "w_fast": sum_wf / block_size,
                "w_slow": sum_ws / block_size,
                "w_skills": sum_wk / block_size,
                "a_cal": 1.0,
                "b_cal": 0.0,
                "ops_total": ops_total,
            }
        )
        prev_p, prev_a = cur_p, cur_a
    return out


def evaluate_test(
    datasets: dict[str, tuple[tuple[tuple[float, ...], int], ...]],
    selection: dict[str, object],
    check_state_every_step: bool = True,
) -> list[dict[str, object]]:
    out_rows: list[dict[str, object]] = []
    for spec in p8.DATASETS:
        ds = spec.name
        test_rows = get_e008_split(datasets[ds], ds, "test")
        delay = p8.DELAYS[ds]
        for mname in p8.BUDGETED_MODELS:
            model = _build_budgeted_model(mname, ds, selection)
            out_rows.extend(
                run_e008_blocks(
                    model=model,
                    model_name=mname,
                    dataset_name=ds,
                    rows=test_rows,
                    start_row_offset=spec.test_start,
                    block_size=spec.block_size,
                    delay=delay,
                    budget=p8.LABEL_BUDGET,
                    burst=p8.TOKEN_BURST,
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
                f"{float(r['a_cal']):.6f}",
                f"{float(r['b_cal']):.6f}",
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
                "a_cal": float(r["a_cal"]),
                "b_cal": float(r["b_cal"]),
                "ops_total": int(r["ops_total"]),
            }
        )
    return rows


def paired_block_stats(
    vals_a: list[float],
    vals_b: list[float],
    lower_is_better: bool = True,
) -> tuple[float, float, float, float, int, int, int]:
    diffs = [a - b for a, b in zip(vals_a, vals_b)]
    mu = mean(diffs)
    se = stdev(diffs) / math.sqrt(len(diffs))
    lo = mu - p8.CI_Z * se
    hi = mu + p8.CI_Z * se
    w = t = l = 0
    for d in diffs:
        if abs(d) <= 1e-12:
            t += 1
        elif (d < 0.0) if lower_is_better else (d > 0.0):
            w += 1
        else:
            l += 1
    return mu, se, lo, hi, w, t, l


def build_summary(rows: list[dict[str, object]], selection: dict[str, object]) -> tuple[str, dict[str, object]]:
    by_dm: dict[tuple[str, str], list[dict[str, object]]] = {}
    for r in rows:
        by_dm.setdefault((str(r["dataset"]), str(r["model"])), []).append(r)
    for k in by_dm:
        by_dm[k].sort(key=lambda r: int(r["block_id"]))

    lines: list[str] = []
    lines.append("E008 Three-Stream Decoupled Unbiased-Probe Active Learning Summary")
    lines.append("==================================================================")
    lines.append(
        f"Budget: {p8.LABEL_BUDGET*100:.0f}% (10% unbiased probe + 10% active, burst={p8.TOKEN_BURST:.0f}) | "
        f"Delays: elec={p8.DELAYS['elec']}, weather={p8.DELAYS['weather']}, airlines={p8.DELAYS['airlines']} | Cap: {p8.STATE_CAP_BYTES} B"
    )
    op = selection["online_periodic_shared"]
    ou = selection["online_uncert_shared"]
    oc = selection["online_cal_uncert_shared"]
    gd = selection["gated_decoupled"]
    lines.append(f"DEV online_periodic_shared   : lr={op['lr']} gamma={op['gamma']} (macro3={op['dev_macro_ll']:.6f})")
    lines.append(f"DEV online_uncert_shared     : lr={ou['lr']} gamma={ou['gamma']} (macro3={ou['dev_macro_ll']:.6f})")
    lines.append(f"DEV online_cal_uncert_shared : lr={oc['lr']} gamma={oc['gamma']} (macro3={oc['dev_macro_ll']:.6f})")
    lines.append(
        f"DEV gated_decoupled (unified): lr_fast={gd['lr_fast']} gamma_fast={gd['gamma_fast']} "
        f"gamma_slow={gd['gamma_slow']} w_bald={gd['w_bald']} (macro3={gd['dev_macro_ll']:.6f})"
    )
    lines.append("")

    agg_ll: dict[tuple[str, str], float] = {}
    agg_acc: dict[tuple[str, str], float] = {}
    agg_br: dict[tuple[str, str], float] = {}
    agg_q: dict[tuple[str, str], float] = {}
    agg_pk: dict[tuple[str, str], int] = {}
    agg_ops: dict[tuple[str, str], float] = {}

    for spec in p8.DATASETS:
        ds = spec.name
        n_steps = spec.test_blocks * spec.block_size
        lines.append(
            f"--- HELD-OUT TEST: {ds.upper()} ({spec.test_blocks}x{spec.block_size}={n_steps} steps, delay={p8.DELAYS[ds]}) ---"
        )
        lines.append(
            f"{'model':26s} {'logloss':>9s} {'acc(%)':>8s} {'brier':>8s} {'q(%)':>6s} {'peakB':>6s} "
            f"{'ops/st':>7s} {'(a,b)_end':>13s} {'w_f/w_s/w_k':>17s}"
        )
        for m in p8.MODEL_NAMES:
            blks = by_dm[(ds, m)]
            m_ll = mean(float(r["logloss"]) for r in blks)
            m_ac = mean(float(r["acc"]) for r in blks)
            m_br = mean(float(r["brier"]) for r in blks)
            m_q = sum(int(r["queries"]) for r in blks) / n_steps
            pk = max(int(r["peak_B"]) for r in blks)
            ops = sum(int(r["ops_total"]) for r in blks) / n_steps
            wf = mean(float(r["w_fast"]) for r in blks)
            ws = mean(float(r["w_slow"]) for r in blks)
            wk = mean(float(r["w_skills"]) for r in blks)
            ac_end = float(blks[-1]["a_cal"])
            bc_end = float(blks[-1]["b_cal"])
            agg_ll[(ds, m)] = m_ll
            agg_acc[(ds, m)] = m_ac
            agg_br[(ds, m)] = m_br
            agg_q[(ds, m)] = m_q
            agg_pk[(ds, m)] = pk
            agg_ops[(ds, m)] = ops
            lines.append(
                f"{m:26s} {m_ll:9.5f} {m_ac*100:8.3f} {m_br:8.5f} {m_q*100:6.2f} {pk:6d} "
                f"{ops:7.1f} ({ac_end:4.2f},{bc_end:+5.2f}) {wf:5.2f}/{ws:5.2f}/{wk:5.2f}"
            )
        lines.append("")

    lines.append("--- MACRO-3 AVERAGE ACROSS ALL 3 REAL DOMAINS (elec + weather + airlines) ---")
    lines.append(f"{'model':26s} {'macro3_ll':>9s} {'macro3_acc%':>11s} {'macro3_br':>10s} {'avg_q(%)':>8s} {'max_B':>6s} {'avg_ops':>8s}")
    for m in p8.MODEL_NAMES:
        mll = sum(agg_ll[(d, m)] for d in p8.DATASET_NAMES) / 3.0
        mac = sum(agg_acc[(d, m)] for d in p8.DATASET_NAMES) / 3.0
        mbr = sum(agg_br[(d, m)] for d in p8.DATASET_NAMES) / 3.0
        mq = sum(agg_q[(d, m)] for d in p8.DATASET_NAMES) / 3.0
        pk = max(agg_pk[(d, m)] for d in p8.DATASET_NAMES)
        ops = sum(agg_ops[(d, m)] for d in p8.DATASET_NAMES) / 3.0
        lines.append(f"{m:26s} {mll:9.5f} {mac*100:11.3f} {mbr:10.5f} {mq*100:8.2f} {pk:6d} {ops:8.1f}")
    lines.append("")

    lines.append("--- PAIRED BLOCK COMPARISONS (gated_decoupled - baseline; negative dLL / positive dAcc favors gated_decoupled) ---")
    targets = (
        "online_periodic_shared",
        "online_uncert_shared",
        "online_cal_uncert_shared",
        "online_periodic_per_stream",
        "gated_nocal",
        "gated_passive",
        "gated_uncert",
        "gated_nosk",
        "gated_off",
        "oracle_full_100",
    )
    p_ll: dict[tuple[str, str], tuple[float, float, float, float, int, int, int]] = {}
    p_m3: dict[str, tuple[float, float, float, float]] = {}
    for target in targets:
        for ds in p8.DATASET_NAMES:
            gd_ll = [float(r["logloss"]) for r in by_dm[(ds, "gated_decoupled")]]
            tg_ll = [float(r["logloss"]) for r in by_dm[(ds, target)]]
            st_ll = paired_block_stats(gd_ll, tg_ll, lower_is_better=True)
            p_ll[(ds, target)] = st_ll

            gd_ac = [float(r["acc"]) for r in by_dm[(ds, "gated_decoupled")]]
            tg_ac = [float(r["acc"]) for r in by_dm[(ds, target)]]
            st_ac = paired_block_stats(gd_ac, tg_ac, lower_is_better=False)

            mu, _se, lo, hi, w, t, l = st_ll
            mua, _sea, loa, hia, wa, ta, la = st_ac
            lines.append(
                f"  vs {target:26s} [{ds:8s}] "
                f"dLL={mu:+.5f} [{lo:+.5f},{hi:+.5f}] W/T/L={w:2d}/{t:2d}/{l:2d} | "
                f"dAcc={mua*100:+.3f}pp [{loa*100:+.3f},{hia*100:+.3f}] W/T/L={wa:2d}/{ta:2d}/{la:2d}"
            )
        mus = [p_ll[(ds, target)][0] for ds in p8.DATASET_NAMES]
        ses = [p_ll[(ds, target)][1] for ds in p8.DATASET_NAMES]
        mmu = sum(mus) / 3.0
        mse = math.sqrt(sum(s * s for s in ses)) / 3.0
        mlo = mmu - p8.CI_Z * mse
        mhi = mmu + p8.CI_Z * mse
        p_m3[target] = (mmu, mse, mlo, mhi)
        lines.append(f"  vs {target:26s} [MACRO-3 ] dLL={mmu:+.5f} [{mlo:+.5f},{mhi:+.5f}]")
    lines.append("")

    # Pre-registered C0 + C1..C4 evaluation
    c0_ok = True
    c0_fails: list[str] = []
    for spec in p8.DATASETS:
        ds = spec.name
        n_steps = spec.test_blocks * spec.block_size
        tot_q = sum(int(r["queries"]) for r in by_dm[(ds, "gated_decoupled")])
        if tot_q > int(math.floor(p8.LABEL_BUDGET * n_steps + 1e-9)) + 1:
            c0_ok = False
            c0_fails.append(f"{ds}:budget")
        for anc in ("majority_20", "persistence_20"):
            if not (agg_ll[(ds, "gated_decoupled")] < agg_ll[(ds, anc)] and agg_acc[(ds, "gated_decoupled")] > agg_acc[(ds, anc)]):
                c0_ok = False
                c0_fails.append(f"{ds}:{anc}")

    c1_m = p_m3["online_periodic_shared"]
    c1_s = {ds: p_ll[(ds, "online_periodic_shared")][0] for ds in p8.DATASET_NAMES}
    c1_ok = (c1_m[3] < 0.0) and all(v <= p8.C1_MAX_STREAM_REGRESSION for v in c1_s.values())

    c2_u = p_m3["online_uncert_shared"]
    c2_c = p_m3["online_cal_uncert_shared"]
    c2_ok = (c2_u[3] < 0.0) and (c2_c[0] <= 0.0)

    c3_m = p_m3["gated_nocal"]
    c3_ok = c3_m[3] < 0.0

    c4_m = p_m3["gated_nosk"]
    c4_s = {ds: p_ll[(ds, "gated_nosk")][0] for ds in p8.DATASET_NAMES}
    c4_ok = (c4_m[3] < 0.0) and all(v <= p8.C4_MAX_STREAM_REGRESSION for v in c4_s.values())

    verdict = "PASS" if (c0_ok and c1_ok and c2_ok and c3_ok and c4_ok) else "FAIL"

    lines.append("--- PRE-REGISTERED CRITERIA EVALUATION ---")
    lines.append(f"C0 Anchor & budget sanity (3 streams): {'PASS' if c0_ok else 'FAIL (' + ','.join(c0_fails) + ')'}")
    lines.append(
        f"C1 vs online_periodic_shared (macro3 CI hi<0, each<=+0.005): "
        f"macro3={c1_m[0]:+.5f} [{c1_m[2]:+.5f},{c1_m[3]:+.5f}] "
        f"(e={c1_s['elec']:+.5f}, w={c1_s['weather']:+.5f}, a={c1_s['airlines']:+.5f}) -> {'PASS' if c1_ok else 'FAIL'}"
    )
    lines.append(
        f"C2 vs online_uncert & online_cal_uncert (unc CI hi<0, cal<=0): "
        f"vs_unc={c2_u[0]:+.5f} [{c2_u[2]:+.5f},{c2_u[3]:+.5f}], "
        f"vs_cal={c2_c[0]:+.5f} [{c2_c[2]:+.5f},{c2_c[3]:+.5f}] -> {'PASS' if c2_ok else 'FAIL'}"
    )
    lines.append(
        f"C3 Platt calibrator vs gated_nocal (macro3 CI hi<0): "
        f"macro3={c3_m[0]:+.5f} [{c3_m[2]:+.5f},{c3_m[3]:+.5f}] -> {'PASS' if c3_ok else 'FAIL'}"
    )
    lines.append(
        f"C4 episodic skills vs gated_nosk (macro3 CI hi<0, each<=+0.002): "
        f"macro3={c4_m[0]:+.5f} [{c4_m[2]:+.5f},{c4_m[3]:+.5f}] "
        f"(e={c4_s['elec']:+.5f}, w={c4_s['weather']:+.5f}, a={c4_s['airlines']:+.5f}) -> {'PASS' if c4_ok else 'FAIL'}"
    )
    lines.append(f"OVERALL VERDICT: {verdict}")

    meta = {"c0_ok": c0_ok, "c1_ok": c1_ok, "c2_ok": c2_ok, "c3_ok": c3_ok, "c4_ok": c4_ok, "verdict": verdict}
    return "\n".join(lines) + "\n", meta


def run_benchmark(datasets: dict[str, tuple[tuple[tuple[float, ...], int], ...]], selection: dict[str, object]) -> None:
    print("E008 Per-Step Compute Benchmark (3 SANDBOX prefixes: 14,919 steps, B=20% delayed)")
    sb = {name: get_e008_split(datasets[name], name, "sandbox") for name in p8.DATASET_NAMES}
    total_steps = sum(len(v) for v in sb.values())
    for mname in p8.BUDGETED_MODELS:
        t0 = time.perf_counter()
        peak_b = 0
        for name in p8.DATASET_NAMES:
            m = _build_budgeted_model(mname, name, selection)
            _eval_delayed_dev(m, sb[name], p8.DELAYS[name])
            peak_b = max(peak_b, len(m.dump_state()))
        dt = time.perf_counter() - t0
        print(f"  {mname:26s}  {dt * 1e6 / total_steps:6.2f} us/step  peak_B={peak_b:3d} B")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="E008 3-stream decoupled active learning experiment")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--bench", action="store_true")
    args = parser.parse_args(argv)

    datasets = {name: load_e008_dataset(name) for name in p8.DATASET_NAMES}
    selection = select_on_dev(datasets)

    if args.bench:
        run_benchmark(datasets, selection)
        return 0

    rows = evaluate_test(datasets, selection, check_state_every_step=True)
    sel_text = json.dumps(selection, indent=2, sort_keys=True) + "\n"
    csv_text = format_runs_csv(rows)
    sum_text, _meta = build_summary(parse_runs_csv(csv_text), selection)

    if args.check:
        for fname, content in (("selection.json", sel_text), ("runs.csv", csv_text), ("summary.txt", sum_text)):
            fpath = args.out / fname
            if not fpath.exists():
                raise SystemExit(f"missing archived file: {fpath}")
            disk = fpath.read_text(encoding="utf-8")
            if disk != content:
                raise SystemExit(
                    f"E008 --check mismatch for {fpath}: "
                    f"{hashlib.sha256(disk.encode()).hexdigest()[:16]} != {hashlib.sha256(content.encode()).hexdigest()[:16]}"
                )
        print(f"E008 --check OK: all 3 archived files in {args.out} match byte-for-byte.")
        return 0

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "selection.json").write_text(sel_text, encoding="utf-8")
    (args.out / "runs.csv").write_text(csv_text, encoding="utf-8")
    (args.out / "summary.txt").write_text(sum_text, encoding="utf-8")
    print(sum_text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
