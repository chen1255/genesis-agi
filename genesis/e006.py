"""Reproducible E006 real-world streaming DEV selection, TEST evaluation, --check, and --bench."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import time
from pathlib import Path
from statistics import mean, stdev

from genesis import protocol6 as p6
from genesis.realstream import (
    CausalNormalizer,
    DiagNewtonOnline,
    GatedStream,
    MajorityModel,
    NoContextDiscountModel,
    PersistenceMarkov1Model,
    clip_prob,
    estimate_step_ops,
    fit_batch_logistic,
    get_split,
    load_dataset,
    logloss,
    sigmoid,
)

OUT = Path("results/e006")
HEADER = (
    "dataset block_id start_row end_row model acc logloss brier peak_B "
    "shadow_promos archives w_fast w_slow w_skills ops_total"
).split()


def _eval_stream_dev(model, rows: tuple[tuple[tuple[float, ...], int], ...]) -> tuple[float, float]:
    """Evaluate a cold-started online model on DEV prequentially (returns acc, mean_logloss)."""
    correct = 0
    tot_ll = 0.0
    for x, y in rows:
        p = model.predict_proba(x)
        if (1 if p >= 0.5 else 0) == y:
            correct += 1
        tot_ll += logloss(p, y)
        model.observe(x, y)
    n = len(rows)
    return correct / n, tot_ll / n


def select_on_dev(
    datasets: dict[str, tuple[tuple[tuple[float, ...], int], ...]],
) -> dict[str, object]:
    """Select online_linear (shared & per-stream) and gated_stream strictly on DEV splits."""
    dev_splits = {name: get_split(datasets[name], name, "dev") for name in p6.DATASET_NAMES}

    # 1. Symmetric 24-config grid for DiagNewtonOnline
    ol_grid_results: list[dict[str, object]] = []
    for lr in p6.ONLINE_LINEAR_LR_GRID:
        for gamma in p6.ONLINE_LINEAR_GAMMA_GRID:
            per_ll: dict[str, float] = {}
            per_acc: dict[str, float] = {}
            for name in p6.DATASET_NAMES:
                spec = p6.DATASET_MAP[name]
                acc, ll = _eval_stream_dev(
                    DiagNewtonOnline(spec.d_raw, lr=lr, gamma=gamma),
                    dev_splits[name],
                )
                per_ll[name] = ll
                per_acc[name] = acc
            macro_ll = 0.5 * (per_ll["elec"] + per_ll["weather"])
            ol_grid_results.append(
                {
                    "lr": lr,
                    "gamma": gamma,
                    "elec_ll": per_ll["elec"],
                    "weather_ll": per_ll["weather"],
                    "elec_acc": per_acc["elec"],
                    "weather_acc": per_acc["weather"],
                    "macro_ll": macro_ll,
                }
            )

    best_ol_shared = min(
        ol_grid_results,
        key=lambda r: (r["macro_ll"], r["lr"], -r["gamma"]),
    )
    best_ol_per: dict[str, dict[str, object]] = {}
    for name in p6.DATASET_NAMES:
        key_ll = f"{name}_ll"
        best_ol_per[name] = min(
            ol_grid_results,
            key=lambda r: (r[key_ll], r["lr"], -r["gamma"]),
        )

    # 2. Symmetric 24-config grid for unified GatedStream
    gs_grid_results: list[dict[str, object]] = []
    for lr_fast in p6.GATED_LR_FAST_GRID:
        for gamma_fast in p6.GATED_GAMMA_FAST_GRID:
            for gamma_slow in p6.GATED_GAMMA_SLOW_GRID:
                for alpha_share in p6.GATED_ALPHA_SHARE_GRID:
                    per_ll = {}
                    per_acc = {}
                    for name in p6.DATASET_NAMES:
                        spec = p6.DATASET_MAP[name]
                        acc, ll = _eval_stream_dev(
                            GatedStream(
                                spec.d_raw,
                                lr_fast=lr_fast,
                                gamma_fast=gamma_fast,
                                gamma_slow=gamma_slow,
                                alpha_share=alpha_share,
                            ),
                            dev_splits[name],
                        )
                        per_ll[name] = ll
                        per_acc[name] = acc
                    macro_ll = 0.5 * (per_ll["elec"] + per_ll["weather"])
                    gs_grid_results.append(
                        {
                            "lr_fast": lr_fast,
                            "gamma_fast": gamma_fast,
                            "gamma_slow": gamma_slow,
                            "alpha_share": alpha_share,
                            "elec_ll": per_ll["elec"],
                            "weather_ll": per_ll["weather"],
                            "elec_acc": per_acc["elec"],
                            "weather_acc": per_acc["weather"],
                            "macro_ll": macro_ll,
                        }
                    )

    best_gs = min(
        gs_grid_results,
        key=lambda r: (
            r["macro_ll"],
            r["alpha_share"],
            -r["gamma_slow"],
            -r["gamma_fast"],
            r["lr_fast"],
        ),
    )

    return {
        "protocol": "E006",
        "splits": {
            spec.name: {
                "dev": [spec.dev_start, spec.dev_end],
                "test": [spec.test_start, spec.test_end],
                "block_size": spec.block_size,
                "gz_sha256": spec.gz_sha256,
                "raw_sha256": spec.raw_sha256,
            }
            for spec in p6.DATASETS
        },
        "grid_sizes": {
            "online_linear": len(ol_grid_results),
            "gated_stream": len(gs_grid_results),
        },
        "online_linear_shared": {
            "lr": best_ol_shared["lr"],
            "gamma": best_ol_shared["gamma"],
            "dev_elec_ll": round(float(best_ol_shared["elec_ll"]), 6),
            "dev_weather_ll": round(float(best_ol_shared["weather_ll"]), 6),
            "dev_macro_ll": round(float(best_ol_shared["macro_ll"]), 6),
        },
        "online_linear_per_stream": {
            name: {
                "lr": best_ol_per[name]["lr"],
                "gamma": best_ol_per[name]["gamma"],
                "dev_ll": round(float(best_ol_per[name][f"{name}_ll"]), 6),
                "dev_acc": round(float(best_ol_per[name][f"{name}_acc"]), 6),
            }
            for name in p6.DATASET_NAMES
        },
        "gated_stream": {
            "lr_fast": best_gs["lr_fast"],
            "gamma_fast": best_gs["gamma_fast"],
            "gamma_slow": best_gs["gamma_slow"],
            "alpha_share": best_gs["alpha_share"],
            "dev_elec_ll": round(float(best_gs["elec_ll"]), 6),
            "dev_weather_ll": round(float(best_gs["weather_ll"]), 6),
            "dev_macro_ll": round(float(best_gs["macro_ll"]), 6),
        },
    }


def _build_online_model(model_name: str, dataset_name: str, selection: dict[str, object]):
    spec = p6.DATASET_MAP[dataset_name]
    d_raw = spec.d_raw
    if model_name == "majority":
        return MajorityModel(d_raw)
    if model_name == "persistence":
        return PersistenceMarkov1Model(d_raw)
    if model_name == "nocontext":
        return NoContextDiscountModel(d_raw, gamma=p6.NOCONTEXT_GAMMA)
    if model_name == "static_linear":
        return DiagNewtonOnline(d_raw, lr=p6.STATIC_LINEAR_LR, gamma=p6.STATIC_LINEAR_GAMMA)
    if model_name == "online_linear_shared":
        cfg = selection["online_linear_shared"]
        return DiagNewtonOnline(d_raw, lr=float(cfg["lr"]), gamma=float(cfg["gamma"]))
    if model_name == "online_linear_per_stream":
        cfg = selection["online_linear_per_stream"][dataset_name]
        return DiagNewtonOnline(d_raw, lr=float(cfg["lr"]), gamma=float(cfg["gamma"]))
    gs = selection["gated_stream"]
    if model_name == "gated_off":
        return GatedStream(
            d_raw,
            lr_fast=float(gs["lr_fast"]),
            gamma_fast=float(gs["gamma_fast"]),
            gamma_slow=float(gs["gamma_slow"]),
            alpha_share=float(gs["alpha_share"]),
            gate_enabled=False,
        )
    if model_name == "gated_nosk":
        return GatedStream(
            d_raw,
            lr_fast=float(gs["lr_fast"]),
            gamma_fast=float(gs["gamma_fast"]),
            gamma_slow=float(gs["gamma_slow"]),
            alpha_share=float(gs["alpha_share"]),
            gate_enabled=True,
            max_skills=0,
        )
    if model_name == "gated_stream":
        return GatedStream(
            d_raw,
            lr_fast=float(gs["lr_fast"]),
            gamma_fast=float(gs["gamma_fast"]),
            gamma_slow=float(gs["gamma_slow"]),
            alpha_share=float(gs["alpha_share"]),
            gate_enabled=True,
            max_skills=p6.GATED_MAX_SKILLS,
        )
    raise ValueError(f"unknown online model: {model_name!r}")


def evaluate_test(
    datasets: dict[str, tuple[tuple[tuple[float, ...], int], ...]],
    selection: dict[str, object],
    check_state_every_step: bool = True,
) -> list[dict[str, object]]:
    """Run cold-started held-out TEST evaluation for all 11 models on elec & weather."""
    out_rows: list[dict[str, object]] = []

    for spec in p6.DATASETS:
        name = spec.name
        test_rows = get_split(datasets[name], name, "test")
        n_test = len(test_rows)
        blk = spec.block_size
        n_blks = spec.test_blocks
        assert n_test == n_blks * blk

        # Precompute causal standardized features once for hindsight oracles
        norm = CausalNormalizer(spec.d_raw, alpha_norm=p6.ALPHA_NORM, clip_z=p6.CLIP_Z)
        phis: list[list[float]] = []
        ys: list[int] = []
        for x, y in test_rows:
            phis.append(norm.features(x))
            ys.append(y)
            norm.update(x)

        # Online stateful models
        for model_name in p6.STATEFUL_ONLINE_MODELS:
            model = _build_online_model(model_name, name, selection)
            is_gated = isinstance(model, GatedStream)
            prev_promos = 0
            prev_archives = 0
            for bi in range(n_blks):
                b_start = bi * blk
                b_end = b_start + blk
                correct = 0
                tot_ll = 0.0
                tot_brier = 0.0
                peak_b = 0
                sum_wf = 0.0
                sum_ws = 0.0
                sum_wk = 0.0
                ops_total = 0
                for idx in range(b_start, b_end):
                    x, y = test_rows[idx]
                    p = model.predict_proba(x)
                    if (1 if p >= 0.5 else 0) == y:
                        correct += 1
                    tot_ll += logloss(p, y)
                    diff_y = p - float(y)
                    tot_brier += diff_y * diff_y

                    n_sk_pre = len(model.skills) if (is_gated and model.gate_enabled) else 0
                    sh_pre = model.shadow_active if (is_gated and model.gate_enabled) else False
                    ops_total += estimate_step_ops(model_name, spec.d_raw, n_sk_pre, sh_pre)

                    model.observe(x, y)

                    if is_gated:
                        sum_wf += model.last_w_fast
                        sum_ws += model.last_w_slow
                        sum_wk += model.last_w_skills
                    else:
                        sum_wf += 1.0

                    if check_state_every_step:
                        sz = len(model.dump_state())
                        if sz > p6.STATE_CAP_BYTES:
                            raise AssertionError(
                                f"{model_name} on {name} step {idx} exceeded cap: {sz}B > {p6.STATE_CAP_BYTES}B"
                            )
                        if sz > peak_b:
                            peak_b = sz
                if not check_state_every_step:
                    peak_b = len(model.dump_state())

                cur_promos = model.n_shadow_promos if is_gated else 0
                cur_archives = model.n_archives if is_gated else 0
                out_rows.append(
                    {
                        "dataset": name,
                        "block_id": bi,
                        "start_row": spec.test_start + b_start,
                        "end_row": spec.test_start + b_end,
                        "model": model_name,
                        "acc": correct / blk,
                        "logloss": tot_ll / blk,
                        "brier": tot_brier / blk,
                        "peak_B": peak_b,
                        "shadow_promos": cur_promos - prev_promos,
                        "archives": cur_archives - prev_archives,
                        "w_fast": sum_wf / blk,
                        "w_slow": sum_ws / blk,
                        "w_skills": sum_wk / blk,
                        "ops_total": ops_total,
                    }
                )
                prev_promos = cur_promos
                prev_archives = cur_archives

        # Hindsight oracle ceilings: oracle_static & oracle_block
        w_static = fit_batch_logistic(phis, ys, l2=p6.ORACLE_STATIC_L2)
        for bi in range(n_blks):
            b_start = bi * blk
            b_end = b_start + blk
            correct = 0
            tot_ll = 0.0
            tot_brier = 0.0
            for idx in range(b_start, b_end):
                phi = phis[idx]
                y = ys[idx]
                p = clip_prob(sigmoid(sum(wi * pi for wi, pi in zip(w_static, phi))))
                if (1 if p >= 0.5 else 0) == y:
                    correct += 1
                tot_ll += logloss(p, y)
                d = p - float(y)
                tot_brier += d * d
            out_rows.append(
                {
                    "dataset": name,
                    "block_id": bi,
                    "start_row": spec.test_start + b_start,
                    "end_row": spec.test_start + b_end,
                    "model": "oracle_static",
                    "acc": correct / blk,
                    "logloss": tot_ll / blk,
                    "brier": tot_brier / blk,
                    "peak_B": 0,
                    "shadow_promos": 0,
                    "archives": 0,
                    "w_fast": 0.0,
                    "w_slow": 1.0,
                    "w_skills": 0.0,
                    "ops_total": blk * estimate_step_ops("oracle_static", spec.d_raw),
                }
            )

        for bi in range(n_blks):
            b_start = bi * blk
            b_end = b_start + blk
            w_blk = fit_batch_logistic(
                phis[b_start:b_end],
                ys[b_start:b_end],
                l2=p6.ORACLE_BLOCK_L2,
            )
            correct = 0
            tot_ll = 0.0
            tot_brier = 0.0
            for idx in range(b_start, b_end):
                phi = phis[idx]
                y = ys[idx]
                p = clip_prob(sigmoid(sum(wi * pi for wi, pi in zip(w_blk, phi))))
                if (1 if p >= 0.5 else 0) == y:
                    correct += 1
                tot_ll += logloss(p, y)
                d = p - float(y)
                tot_brier += d * d
            out_rows.append(
                {
                    "dataset": name,
                    "block_id": bi,
                    "start_row": spec.test_start + b_start,
                    "end_row": spec.test_start + b_end,
                    "model": "oracle_block",
                    "acc": correct / blk,
                    "logloss": tot_ll / blk,
                    "brier": tot_brier / blk,
                    "peak_B": 0,
                    "shadow_promos": 0,
                    "archives": 0,
                    "w_fast": 0.0,
                    "w_slow": 1.0,
                    "w_skills": 0.0,
                    "ops_total": blk * estimate_step_ops("oracle_block", spec.d_raw),
                }
            )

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
                int(r["peak_B"]),
                int(r["shadow_promos"]),
                int(r["archives"]),
                f"{float(r['w_fast']):.8f}",
                f"{float(r['w_slow']):.8f}",
                f"{float(r['w_skills']):.8f}",
                int(r["ops_total"]),
            ]
        )
    return buf.getvalue()


def parse_runs_csv(csv_text: str) -> list[dict[str, object]]:
    """Parse runs.csv text back into typed row dicts for exact CSV->summary auditability."""
    reader = csv.DictReader(io.StringIO(csv_text))
    rows: list[dict[str, object]] = []
    for r in reader:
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
                "peak_B": int(r["peak_B"]),
                "shadow_promos": int(r["shadow_promos"]),
                "archives": int(r["archives"]),
                "w_fast": float(r["w_fast"]),
                "w_slow": float(r["w_slow"]),
                "w_skills": float(r["w_skills"]),
                "ops_total": int(r["ops_total"]),
            }
        )
    return rows


def paired_block_stats(
    vals_a: list[float],
    vals_b: list[float],
    lower_is_better: bool = True,
) -> tuple[float, float, float, float, int, int, int]:
    """Compute paired mean(a - b), SE, 95% CI [lo, hi], and W/T/L counts for a vs b."""
    assert len(vals_a) == len(vals_b) and len(vals_a) >= 2
    diffs = [a - b for a, b in zip(vals_a, vals_b)]
    m = len(diffs)
    mu = mean(diffs)
    se = stdev(diffs) / math.sqrt(m)
    lo = mu - p6.CI_Z * se
    hi = mu + p6.CI_Z * se
    wins = 0
    ties = 0
    losses = 0
    eps = 1e-12
    for d in diffs:
        if abs(d) <= eps:
            ties += 1
        elif (d < 0.0) if lower_is_better else (d > 0.0):
            wins += 1
        else:
            losses += 1
    return mu, se, lo, hi, wins, ties, losses


def build_summary(rows: list[dict[str, object]], selection: dict[str, object]) -> tuple[str, dict[str, object]]:
    """Compute exact summary report and pre-registered C0 + C1..C4 verdict purely from runs rows."""
    by_ds_model: dict[tuple[str, str], list[dict[str, object]]] = {}
    for r in rows:
        key = (str(r["dataset"]), str(r["model"]))
        by_ds_model.setdefault(key, []).append(r)
    for k in by_ds_model:
        by_ds_model[k].sort(key=lambda r: int(r["block_id"]))

    lines: list[str] = []
    lines.append("E006 Real-World Streaming Benchmark Summary (Non-Synthetic Exit)")
    lines.append("================================================================")
    lines.append(
        f"State cap: {p6.STATE_CAP_BYTES} B | Datasets: elec (88x384=33792 TEST), weather (60x200=12000 TEST)"
    )
    ol_sh = selection["online_linear_shared"]
    ol_pe = selection["online_linear_per_stream"]
    gs = selection["gated_stream"]
    lines.append(
        f"DEV selected online_linear_shared    : lr={ol_sh['lr']} gamma={ol_sh['gamma']} "
        f"(DEV macro_ll={ol_sh['dev_macro_ll']:.6f}: elec={ol_sh['dev_elec_ll']:.6f}, weather={ol_sh['dev_weather_ll']:.6f})"
    )
    lines.append(
        f"DEV selected online_linear_per_stream: "
        f"elec(lr={ol_pe['elec']['lr']}, gamma={ol_pe['elec']['gamma']}, dev_ll={ol_pe['elec']['dev_ll']:.6f}) | "
        f"weather(lr={ol_pe['weather']['lr']}, gamma={ol_pe['weather']['gamma']}, dev_ll={ol_pe['weather']['dev_ll']:.6f})"
    )
    lines.append(
        f"DEV selected gated_stream (unified)  : lr_fast={gs['lr_fast']} gamma_fast={gs['gamma_fast']} "
        f"gamma_slow={gs['gamma_slow']} alpha_share={gs['alpha_share']} "
        f"(DEV macro_ll={gs['dev_macro_ll']:.6f}: elec={gs['dev_elec_ll']:.6f}, weather={gs['dev_weather_ll']:.6f})"
    )
    lines.append("")

    # Per-dataset tables
    agg_ll: dict[tuple[str, str], float] = {}
    agg_acc: dict[tuple[str, str], float] = {}
    agg_brier: dict[tuple[str, str], float] = {}
    agg_peak_b: dict[tuple[str, str], int] = {}
    agg_ops: dict[tuple[str, str], float] = {}

    for spec in p6.DATASETS:
        ds = spec.name
        lines.append(f"--- HELD-OUT TEST: {ds.upper()} ({spec.test_blocks} blocks x {spec.block_size} = {spec.test_blocks * spec.block_size} steps) ---")
        lines.append(
            f"{'model':26s} {'logloss':>9s} {'acc(%)':>8s} {'brier':>8s} {'peakB':>6s} "
            f"{'ops/st':>7s} {'promos':>6s} {'arch':>5s} {'w_f/w_s/w_k':>17s}"
        )
        for m in p6.MODEL_NAMES:
            blks = by_ds_model[(ds, m)]
            m_ll = mean(float(r["logloss"]) for r in blks)
            m_acc = mean(float(r["acc"]) for r in blks)
            m_br = mean(float(r["brier"]) for r in blks)
            pk_b = max(int(r["peak_B"]) for r in blks)
            promos = sum(int(r["shadow_promos"]) for r in blks)
            arch = sum(int(r["archives"]) for r in blks)
            ops_step = sum(int(r["ops_total"]) for r in blks) / (len(blks) * spec.block_size)
            wf = mean(float(r["w_fast"]) for r in blks)
            ws = mean(float(r["w_slow"]) for r in blks)
            wk = mean(float(r["w_skills"]) for r in blks)
            agg_ll[(ds, m)] = m_ll
            agg_acc[(ds, m)] = m_acc
            agg_brier[(ds, m)] = m_br
            agg_peak_b[(ds, m)] = pk_b
            agg_ops[(ds, m)] = ops_step
            lines.append(
                f"{m:26s} {m_ll:9.5f} {m_acc*100:8.3f} {m_br:8.5f} {pk_b:6d} "
                f"{ops_step:7.1f} {promos:6d} {arch:5d} {wf:5.2f}/{ws:5.2f}/{wk:5.2f}"
            )
        lines.append("")

    # Macro table across elec & weather
    lines.append("--- MACRO AVERAGE ACROSS BOTH REAL STREAMS (equal weight: 0.5*elec + 0.5*weather) ---")
    lines.append(f"{'model':26s} {'macro_ll':>9s} {'macro_acc(%)':>12s} {'macro_brier':>11s} {'max_peakB':>9s} {'avg_ops/st':>10s}")
    macro_ll: dict[str, float] = {}
    macro_acc: dict[str, float] = {}
    for m in p6.MODEL_NAMES:
        mll = 0.5 * (agg_ll[("elec", m)] + agg_ll[("weather", m)])
        macc = 0.5 * (agg_acc[("elec", m)] + agg_acc[("weather", m)])
        mbr = 0.5 * (agg_brier[("elec", m)] + agg_brier[("weather", m)])
        pk = max(agg_peak_b[("elec", m)], agg_peak_b[("weather", m)])
        ops = 0.5 * (agg_ops[("elec", m)] + agg_ops[("weather", m)])
        macro_ll[m] = mll
        macro_acc[m] = macc
        lines.append(f"{m:26s} {mll:9.5f} {macc*100:12.3f} {mbr:11.5f} {pk:9d} {ops:10.1f}")
    lines.append("")

    # Paired comparisons for gated_stream vs key anchors
    lines.append("--- PAIRED BLOCK COMPARISONS (gated_stream - baseline; negative dLL / positive dAcc favors gated_stream) ---")
    compare_targets = (
        "online_linear_shared",
        "online_linear_per_stream",
        "gated_nosk",
        "gated_off",
        "static_linear",
        "persistence",
        "oracle_static",
        "oracle_block",
    )
    pair_stats_ll: dict[tuple[str, str], tuple[float, float, float, float, int, int, int]] = {}
    pair_stats_acc: dict[tuple[str, str], tuple[float, float, float, float, int, int, int]] = {}
    for target in compare_targets:
        for ds in p6.DATASET_NAMES:
            gs_ll = [float(r["logloss"]) for r in by_ds_model[(ds, "gated_stream")]]
            tg_ll = [float(r["logloss"]) for r in by_ds_model[(ds, target)]]
            st_ll = paired_block_stats(gs_ll, tg_ll, lower_is_better=True)
            pair_stats_ll[(ds, target)] = st_ll

            gs_ac = [float(r["acc"]) for r in by_ds_model[(ds, "gated_stream")]]
            tg_ac = [float(r["acc"]) for r in by_ds_model[(ds, target)]]
            st_ac = paired_block_stats(gs_ac, tg_ac, lower_is_better=False)
            pair_stats_acc[(ds, target)] = st_ac

            mu, _se, lo, hi, w, t, l = st_ll
            mu_a, _sea, lo_a, hi_a, wa, ta, la = st_ac
            lines.append(
                f"  vs {target:24s} [{ds:7s}] "
                f"dLL={mu:+.5f} [{lo:+.5f},{hi:+.5f}] W/T/L={w:2d}/{t:2d}/{l:2d} | "
                f"dAcc={mu_a*100:+.3f}pp [{lo_a*100:+.3f},{hi_a*100:+.3f}] W/T/L={wa:2d}/{ta:2d}/{la:2d}"
            )
        # Independent 2-stream macro paired CI
        mu_e, se_e = pair_stats_ll[("elec", target)][:2]
        mu_w, se_w = pair_stats_ll[("weather", target)][:2]
        m_mu = 0.5 * (mu_e + mu_w)
        m_se = 0.5 * math.sqrt(se_e * se_e + se_w * se_w)
        lines.append(
            f"  vs {target:24s} [MACRO  ] "
            f"dLL={m_mu:+.5f} [{m_mu - p6.CI_Z*m_se:+.5f},{m_mu + p6.CI_Z*m_se:+.5f}]"
        )
    lines.append("")

    # Pre-registered C0 + C1..C4 criteria evaluation
    anchors_c0 = ("majority", "persistence", "nocontext", "static_linear")
    c0_ok = True
    c0_fails: list[str] = []
    for ds in p6.DATASET_NAMES:
        for anc in anchors_c0:
            if not (agg_ll[(ds, "gated_stream")] < agg_ll[(ds, anc)] and agg_acc[(ds, "gated_stream")] > agg_acc[(ds, anc)]):
                c0_ok = False
                c0_fails.append(f"{ds}:{anc}")

    c1_mu, _c1_se, c1_lo, c1_hi, c1_w, c1_t, c1_l = pair_stats_ll[("elec", "online_linear_shared")]
    c1_ok = c1_hi < 0.0

    c2_mu, _c2_se, c2_lo, c2_hi, c2_w, c2_t, c2_l = pair_stats_ll[("weather", "online_linear_shared")]
    c2_ok = c2_hi < 0.0

    c3_e_mu = pair_stats_ll[("elec", "online_linear_per_stream")][0]
    c3_w_mu = pair_stats_ll[("weather", "online_linear_per_stream")][0]
    c3_macro_mu = 0.5 * (c3_e_mu + c3_w_mu)
    c3_ok = (
        c3_macro_mu <= 0.0
        and c3_e_mu <= p6.C3_PER_STREAM_MAX_REGRESSION
        and c3_w_mu <= p6.C3_PER_STREAM_MAX_REGRESSION
    )

    c4_e_mu, c4_e_se = pair_stats_ll[("elec", "gated_nosk")][:2]
    c4_w_mu, c4_w_se = pair_stats_ll[("weather", "gated_nosk")][:2]
    c4_macro_mu = 0.5 * (c4_e_mu + c4_w_mu)
    c4_macro_se = 0.5 * math.sqrt(c4_e_se * c4_e_se + c4_w_se * c4_w_se)
    c4_macro_lo = c4_macro_mu - p6.CI_Z * c4_macro_se
    c4_macro_hi = c4_macro_mu + p6.CI_Z * c4_macro_se
    c4_ok = (
        c4_macro_hi < 0.0
        and c4_e_mu <= p6.C4_PER_STREAM_MAX_REGRESSION
        and c4_w_mu <= p6.C4_PER_STREAM_MAX_REGRESSION
    )

    overall_pass = c0_ok and c1_ok and c2_ok and c3_ok and c4_ok
    verdict = "PASS" if overall_pass else "FAIL"

    lines.append("--- PRE-REGISTERED CRITERIA EVALUATION ---")
    lines.append(
        f"C0 Anchor sanity (beats majority/persistence/nocontext/static_linear on LL & Acc on both streams): "
        f"{'PASS' if c0_ok else 'FAIL (' + ','.join(c0_fails) + ')'}"
    )
    lines.append(
        f"C1 elec vs online_linear_shared (95% CI hi < 0): "
        f"dLL={c1_mu:+.5f} [{c1_lo:+.5f},{c1_hi:+.5f}] W/T/L={c1_w}/{c1_t}/{c1_l} -> {'PASS' if c1_ok else 'FAIL'}"
    )
    lines.append(
        f"C2 weather vs online_linear_shared (95% CI hi < 0): "
        f"dLL={c2_mu:+.5f} [{c2_lo:+.5f},{c2_hi:+.5f}] W/T/L={c2_w}/{c2_t}/{c2_l} -> {'PASS' if c2_ok else 'FAIL'}"
    )
    lines.append(
        f"C3 parity vs online_linear_per_stream (macro <= 0, each <= +0.005): "
        f"macro={c3_macro_mu:+.5f}, elec={c3_e_mu:+.5f}, weather={c3_w_mu:+.5f} -> {'PASS' if c3_ok else 'FAIL'}"
    )
    lines.append(
        f"C4 episodic skill bank vs gated_nosk (macro CI hi < 0, each <= +0.002): "
        f"macro={c4_macro_mu:+.5f} [{c4_macro_lo:+.5f},{c4_macro_hi:+.5f}], "
        f"elec={c4_e_mu:+.5f}, weather={c4_w_mu:+.5f} -> {'PASS' if c4_ok else 'FAIL'}"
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
    """Measure per-step wall-clock latency (us/step) and ops/step on SANDBOX prefixes."""
    print("E006 Per-Step Compute Benchmark (SANDBOX prefixes: elec 5760 + weather 3159 = 8919 steps)")
    sb_splits = {name: get_split(datasets[name], name, "sandbox") for name in p6.DATASET_NAMES}
    total_steps = sum(len(v) for v in sb_splits.values())
    for model_name in p6.STATEFUL_ONLINE_MODELS:
        t0 = time.perf_counter()
        ops_sum = 0
        peak_b = 0
        for name in p6.DATASET_NAMES:
            spec = p6.DATASET_MAP[name]
            model = _build_online_model(model_name, name, selection)
            is_gated = isinstance(model, GatedStream)
            for x, y in sb_splits[name]:
                _ = model.predict_proba(x)
                n_sk = len(model.skills) if (is_gated and model.gate_enabled) else 0
                sh = model.shadow_active if (is_gated and model.gate_enabled) else False
                ops_sum += estimate_step_ops(model_name, spec.d_raw, n_sk, sh)
                model.observe(x, y)
            peak_b = max(peak_b, len(model.dump_state()))
        dt = time.perf_counter() - t0
        us_step = dt * 1e6 / total_steps
        print(
            f"  {model_name:26s}  {us_step:6.2f} us/step  {ops_sum / total_steps:6.1f} ops/step  peak_B={peak_b:3d} B"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="E006 real-world streaming experiment")
    parser.add_argument("--out", type=Path, default=OUT, help="Output directory")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Read-only reproducibility check against archived files",
    )
    parser.add_argument(
        "--bench",
        action="store_true",
        help="Benchmark wall-clock us/step on SANDBOX splits (no output writes)",
    )
    args = parser.parse_args(argv)

    datasets = {name: load_dataset(name) for name in p6.DATASET_NAMES}
    selection = select_on_dev(datasets)

    if args.bench:
        run_benchmark(datasets, selection)
        return 0

    rows = evaluate_test(datasets, selection, check_state_every_step=True)
    sel_text = json.dumps(selection, indent=2, sort_keys=True) + "\n"
    csv_text = format_runs_csv(rows)
    sum_text, _meta = build_summary(parse_runs_csv(csv_text), selection)

    if args.check:
        expected = {
            "selection.json": sel_text,
            "runs.csv": csv_text,
            "summary.txt": sum_text,
        }
        for fname, content in expected.items():
            fpath = args.out / fname
            if not fpath.exists():
                raise SystemExit(f"missing archived file: {fpath}")
            disk = fpath.read_text(encoding="utf-8")
            if disk != content:
                h_disk = hashlib.sha256(disk.encode("utf-8")).hexdigest()
                h_new = hashlib.sha256(content.encode("utf-8")).hexdigest()
                raise SystemExit(
                    f"E006 --check mismatch for {fpath}: disk={h_disk[:16]} != recomputed={h_new[:16]}"
                )
        print(f"E006 --check OK: all 3 archived files in {args.out} match byte-for-byte.")
        return 0

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "selection.json").write_text(sel_text, encoding="utf-8")
    (args.out / "runs.csv").write_text(csv_text, encoding="utf-8")
    (args.out / "summary.txt").write_text(sum_text, encoding="utf-8")
    print(sum_text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
