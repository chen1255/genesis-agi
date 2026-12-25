"""Reproducible E014 8 KB 4-Domain Cost-Sensitive Selective Abstention DEV selection, TEST evaluation, --check, and --bench."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean, stdev

from genesis import protocol14 as p14
from genesis.multiclass_bandit_dim import get_e013_split, load_e013_dataset
from genesis.selective_abstain import (
    AlwaysAbstainModel,
    GatedModRepAbstain,
    SingleAbstainSoftmax,
    run_e014_blocks,
)

OUT = Path("results/e014")
HEADER = (
    "dataset block_id start_row end_row model cost coverage abstain_rate "
    "sel_acc raw_acc brier peak_B w_lin w_cont w_ent ops_total"
).split()

_FORK_DEV_SPLITS: dict[str, tuple[tuple[tuple[float, ...], int], ...]] = {}
_FORK_DATASETS: dict[str, tuple[tuple[tuple[float, ...], int], ...]] = {}
_FORK_SELECTION: dict[str, object] = {}


def _default_jobs() -> int:
    return max(1, min(4, os.cpu_count() or 1))


def _can_fork(jobs: int) -> bool:
    return jobs > 1 and ("fork" in multiprocessing.get_all_start_methods())


def _eval_dev_cost(model, rows: tuple[tuple[tuple[float, ...], int], ...]) -> float:
    tot_cost = 0.0
    for x, y in rows:
        _dec, _a, _p, cost, _ok = model.act_and_observe(x, y)
        tot_cost += cost
    return tot_cost / len(rows)


def _eval_dev_task(task: tuple[str, int, str, tuple[float, ...]]) -> tuple[str, int, str, float]:
    family, cfg_idx, ds_name, params = task
    spec = p14.DATASET_MAP[ds_name]
    c, d_raw = spec.n_classes, spec.d_raw
    rows = _FORK_DEV_SPLITS[ds_name]
    if family == "lin_abst":
        lr, gamma, cal_g = params
        model = SingleAbstainSoftmax(
            c, d_raw, use_nl=False, lr=lr, gamma=gamma, lam0=1.0, dim_scaled=False, cal_gamma=cal_g, use_cal=True
        )
    elif family == "gated_lin":
        lr_l, g_lf, cal_g = params
        model = GatedModRepAbstain(
            c, d_raw, use_cont=False, use_ent=False, lr_lin=lr_l, gamma_lf=g_lf, cal_gamma=cal_g, use_cal=True
        )
    elif family == "nl_abst":
        lr, lam0, cal_g = params
        model = SingleAbstainSoftmax(
            c, d_raw, use_nl=True, lr=lr, gamma=p14.NL_ABST_GAMMA, lam0=lam0, dim_scaled=True, cal_gamma=cal_g, use_cal=True
        )
    elif family == "gated_modrep":
        lr_nl, lam0_nl, cal_g = params
        model = GatedModRepAbstain(
            c, d_raw, lr_nl=lr_nl, lam0_nl=lam0_nl, cal_gamma=cal_g, use_cal=True
        )
    else:
        raise ValueError(f"unknown DEV family: {family!r}")
    return family, cfg_idx, ds_name, _eval_dev_cost(model, rows)


def _eval_test_task(task: tuple[str, str, bool]) -> tuple[str, str, list[dict[str, object]]]:
    ds, mname, check_state_every_step = task
    spec = p14.DATASET_MAP[ds]
    test_rows = get_e013_split(_FORK_DATASETS[ds], ds, "test")
    model = _build_abstain_model(mname, ds, _FORK_SELECTION)
    blks = run_e014_blocks(
        model=model,
        model_name=mname,
        dataset_name=ds,
        rows=test_rows,
        start_row_offset=spec.test_start,
        block_size=spec.block_size,
        check_state_every_step=check_state_every_step,
    )
    return ds, mname, blks


def select_on_dev(
    datasets: dict[str, tuple[tuple[tuple[float, ...], int], ...]],
    jobs: int = 1,
) -> dict[str, object]:
    """Symmetric 12-config DEV selection across all 4 tuned selective-abstention families minimizing Macro-4 Cost."""
    global _FORK_DEV_SPLITS
    dev_splits = {name: get_e013_split(datasets[name], name, "dev") for name in p14.DATASET_NAMES}
    _FORK_DEV_SPLITS = dev_splits

    lin_cfgs = [
        (lr, gamma, cal_g)
        for lr in p14.LIN_ABST_LR_GRID
        for gamma in p14.LIN_ABST_GAMMA_GRID
        for cal_g in p14.LIN_ABST_CAL_GAMMA_GRID
    ]
    gl_cfgs = [
        (lr_l, g_lf, cal_g)
        for lr_l in p14.GATED_LIN_LR_GRID
        for g_lf in p14.GATED_LIN_GAMMA_FAST_GRID
        for cal_g in p14.GATED_LIN_CAL_GAMMA_GRID
    ]
    nl_cfgs = [
        (lr, lam0, cal_g)
        for lr in p14.NL_ABST_LR_GRID
        for lam0 in p14.NL_ABST_LAM0_GRID
        for cal_g in p14.NL_ABST_CAL_GAMMA_GRID
    ]
    mr_cfgs = [
        (lr_nl, lam0_nl, cal_g)
        for lr_nl in p14.MODREP_LR_NL_GRID
        for lam0_nl in p14.MODREP_LAM0_NL_GRID
        for cal_g in p14.MODREP_CAL_GAMMA_GRID
    ]

    tasks: list[tuple[str, int, str, tuple[float, ...]]] = []
    for fam, cfgs in (
        ("gated_modrep", mr_cfgs),
        ("nl_abst", nl_cfgs),
        ("gated_lin", gl_cfgs),
        ("lin_abst", lin_cfgs),
    ):
        for ci, params in enumerate(cfgs):
            for ds_name in p14.DATASET_NAMES:
                tasks.append((fam, ci, ds_name, params))

    scores: dict[tuple[str, int, str], float] = {}
    if _can_fork(jobs):
        ctx = multiprocessing.get_context("fork")
        with ProcessPoolExecutor(max_workers=jobs, mp_context=ctx) as ex:
            for fam, ci, ds_name, cost in ex.map(_eval_dev_task, tasks):
                scores[(fam, ci, ds_name)] = cost
    else:
        for task in tasks:
            fam, ci, ds_name, cost = _eval_dev_task(task)
            scores[(fam, ci, ds_name)] = cost

    lin_grid = [
        {"lr": lr, "gamma": gamma, "cal_gamma": cal_g,
         "macro_cost": mean(scores[("lin_abst", ci, d)] for d in p14.DATASET_NAMES),
         **{d: scores[("lin_abst", ci, d)] for d in p14.DATASET_NAMES}}
        for ci, (lr, gamma, cal_g) in enumerate(lin_cfgs)
    ]
    best_lin = min(lin_grid, key=lambda r: (r["macro_cost"], -r["cal_gamma"], -r["gamma"], r["lr"]))

    gl_grid = [
        {"lr_lin": lr_l, "gamma_lf": g_lf, "cal_gamma": cal_g,
         "macro_cost": mean(scores[("gated_lin", ci, d)] for d in p14.DATASET_NAMES),
         **{d: scores[("gated_lin", ci, d)] for d in p14.DATASET_NAMES}}
        for ci, (lr_l, g_lf, cal_g) in enumerate(gl_cfgs)
    ]
    best_gl = min(gl_grid, key=lambda r: (r["macro_cost"], -r["cal_gamma"], -r["gamma_lf"], r["lr_lin"]))

    nl_grid = [
        {"lr": lr, "lam0": lam0, "cal_gamma": cal_g,
         "macro_cost": mean(scores[("nl_abst", ci, d)] for d in p14.DATASET_NAMES),
         **{d: scores[("nl_abst", ci, d)] for d in p14.DATASET_NAMES}}
        for ci, (lr, lam0, cal_g) in enumerate(nl_cfgs)
    ]
    best_nl_sh = min(nl_grid, key=lambda r: (r["macro_cost"], -r["lam0"], -r["cal_gamma"], r["lr"]))
    best_nl_ps = {
        name: min(nl_grid, key=lambda r: (r[name], -r["lam0"], -r["cal_gamma"], r["lr"]))
        for name in p14.DATASET_NAMES
    }

    mr_grid = [
        {"lr_nl": lr_nl, "lam0_nl": lam0_nl, "cal_gamma": cal_g,
         "macro_cost": mean(scores[("gated_modrep", ci, d)] for d in p14.DATASET_NAMES),
         **{d: scores[("gated_modrep", ci, d)] for d in p14.DATASET_NAMES}}
        for ci, (lr_nl, lam0_nl, cal_g) in enumerate(mr_cfgs)
    ]
    best_mr = min(mr_grid, key=lambda r: (r["macro_cost"], -r["lam0_nl"], -r["cal_gamma"], r["lr_nl"]))

    return {
        "protocol": "E014",
        "cost_abstain": p14.COST_ABSTAIN,
        "cost_error": p14.COST_ERROR,
        "state_cap_bytes": p14.STATE_CAP_BYTES,
        "grid_sizes": {
            "lin_abst": len(lin_grid),
            "gated_lin": len(gl_grid),
            "nl_abst": len(nl_grid),
            "gated_modrep": len(mr_grid),
        },
        "lin_abst_shared": {
            "lr": best_lin["lr"],
            "gamma": best_lin["gamma"],
            "cal_gamma": best_lin["cal_gamma"],
            "dev_macro_cost": round(float(best_lin["macro_cost"]), 6),
        },
        "gated_lin_abst": {
            "lr_lin": best_gl["lr_lin"],
            "gamma_lf": best_gl["gamma_lf"],
            "cal_gamma": best_gl["cal_gamma"],
            "dev_covtype_cost": round(float(best_gl["covtype"]), 6),
            "dev_rialto_cost": round(float(best_gl["rialto"]), 6),
            "dev_insects_cost": round(float(best_gl["insects"]), 6),
            "dev_gasdrift_cost": round(float(best_gl["gasdrift"]), 6),
            "dev_macro_cost": round(float(best_gl["macro_cost"]), 6),
        },
        "nl_abst_shared": {
            "lr": best_nl_sh["lr"],
            "lam0": best_nl_sh["lam0"],
            "cal_gamma": best_nl_sh["cal_gamma"],
            "dev_macro_cost": round(float(best_nl_sh["macro_cost"]), 6),
        },
        "nl_abst_per_stream": {
            name: {
                "lr": best_nl_ps[name]["lr"],
                "lam0": best_nl_ps[name]["lam0"],
                "cal_gamma": best_nl_ps[name]["cal_gamma"],
                "dev_cost": round(float(best_nl_ps[name][name]), 6),
            }
            for name in p14.DATASET_NAMES
        },
        "gated_modrep_abst": {
            "lr_nl": best_mr["lr_nl"],
            "lam0_nl": best_mr["lam0_nl"],
            "cal_gamma": best_mr["cal_gamma"],
            "dev_covtype_cost": round(float(best_mr["covtype"]), 6),
            "dev_rialto_cost": round(float(best_mr["rialto"]), 6),
            "dev_insects_cost": round(float(best_mr["insects"]), 6),
            "dev_gasdrift_cost": round(float(best_mr["gasdrift"]), 6),
            "dev_macro_cost": round(float(best_mr["macro_cost"]), 6),
        },
    }


def _build_abstain_model(model_name: str, dataset_name: str, selection: dict[str, object]):
    spec = p14.DATASET_MAP[dataset_name]
    c, d_raw = spec.n_classes, spec.d_raw
    if model_name == "always_abstain":
        return AlwaysAbstainModel(c, d_raw)
    if model_name == "lin_abst_shared":
        cfg = selection["lin_abst_shared"]
        return SingleAbstainSoftmax(
            c, d_raw, use_nl=False, lr=float(cfg["lr"]), gamma=float(cfg["gamma"]),
            lam0=1.0, dim_scaled=False, cal_gamma=float(cfg["cal_gamma"]), use_cal=True,
        )
    if model_name == "gated_lin_abst":
        cfg = selection["gated_lin_abst"]
        return GatedModRepAbstain(
            c, d_raw, use_cont=False, use_ent=False,
            lr_lin=float(cfg["lr_lin"]), gamma_lf=float(cfg["gamma_lf"]),
            cal_gamma=float(cfg["cal_gamma"]), use_cal=True,
        )
    if model_name == "nl_abst_shared":
        cfg = selection["nl_abst_shared"]
        return SingleAbstainSoftmax(
            c, d_raw, use_nl=True, lr=float(cfg["lr"]), gamma=p14.NL_ABST_GAMMA,
            lam0=float(cfg["lam0"]), dim_scaled=True, cal_gamma=float(cfg["cal_gamma"]), use_cal=True,
        )
    if model_name == "nl_abst_per_stream":
        cfg = selection["nl_abst_per_stream"][dataset_name]
        return SingleAbstainSoftmax(
            c, d_raw, use_nl=True, lr=float(cfg["lr"]), gamma=p14.NL_ABST_GAMMA,
            lam0=float(cfg["lam0"]), dim_scaled=True, cal_gamma=float(cfg["cal_gamma"]), use_cal=True,
        )

    mr = selection["gated_modrep_abst"]
    kw = dict(lr_nl=float(mr["lr_nl"]), lam0_nl=float(mr["lam0_nl"]), cal_gamma=float(mr["cal_gamma"]))
    if model_name == "never_abstain_modrep":
        return GatedModRepAbstain(c, d_raw, never_abstain=True, use_cal=False, **kw)
    if model_name == "gated_off":
        return GatedModRepAbstain(c, d_raw, gate_enabled=False, use_cal=True, **kw)
    if model_name == "gated_chow_raw":
        return GatedModRepAbstain(c, d_raw, use_cal=False, **kw)
    if model_name == "gated_epi_js":
        return GatedModRepAbstain(c, d_raw, use_cal=True, use_epi_js=True, **kw)
    if model_name == "gated_nocont":
        return GatedModRepAbstain(c, d_raw, use_cont=False, use_ent=True, use_cal=True, **kw)
    if model_name == "gated_noent":
        return GatedModRepAbstain(c, d_raw, use_cont=True, use_ent=False, use_cal=True, **kw)
    if model_name == "gated_modrep_abst":
        return GatedModRepAbstain(c, d_raw, use_cont=True, use_ent=True, use_cal=True, **kw)
    if model_name == "oracle_full_abst":
        return GatedModRepAbstain(c, d_raw, use_cont=True, use_ent=True, use_cal=True, full_oracle=True, **kw)
    raise ValueError(f"unknown E014 model: {model_name!r}")


def evaluate_test(
    datasets: dict[str, tuple[tuple[tuple[float, ...], int], ...]],
    selection: dict[str, object],
    check_state_every_step: bool = True,
    jobs: int = 1,
) -> list[dict[str, object]]:
    global _FORK_DATASETS, _FORK_SELECTION
    _FORK_DATASETS = datasets
    _FORK_SELECTION = selection

    tasks: list[tuple[str, str, bool]] = [
        (spec.name, mname, check_state_every_step)
        for spec in p14.DATASETS
        for mname in p14.MODEL_NAMES
    ]
    by_key: dict[tuple[str, str], list[dict[str, object]]] = {}
    if _can_fork(jobs):
        heavy_order = list(reversed(tasks))
        ctx = multiprocessing.get_context("fork")
        with ProcessPoolExecutor(max_workers=jobs, mp_context=ctx) as ex:
            for ds, mname, blks in ex.map(_eval_test_task, heavy_order):
                by_key[(ds, mname)] = blks
    else:
        for task in tasks:
            ds, mname, blks = _eval_test_task(task)
            by_key[(ds, mname)] = blks

    out_rows: list[dict[str, object]] = []
    for spec in p14.DATASETS:
        for mname in p14.MODEL_NAMES:
            out_rows.extend(by_key[(spec.name, mname)])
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
                f"{float(r['cost']):.8f}",
                f"{float(r['coverage']):.8f}",
                f"{float(r['abstain_rate']):.8f}",
                f"{float(r['sel_acc']):.8f}",
                f"{float(r['raw_acc']):.8f}",
                f"{float(r['brier']):.8f}",
                int(r["peak_B"]),
                f"{float(r['w_lin']):.8f}",
                f"{float(r['w_cont']):.8f}",
                f"{float(r['w_ent']):.8f}",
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
                "cost": float(r["cost"]),
                "coverage": float(r["coverage"]),
                "abstain_rate": float(r["abstain_rate"]),
                "sel_acc": float(r["sel_acc"]),
                "raw_acc": float(r["raw_acc"]),
                "brier": float(r["brier"]),
                "peak_B": int(r["peak_B"]),
                "w_lin": float(r["w_lin"]),
                "w_cont": float(r["w_cont"]),
                "w_ent": float(r["w_ent"]),
                "ops_total": int(r["ops_total"]),
            }
        )
    return rows


def paired_block_stats(
    vals_a: list[float],
    vals_b: list[float],
    higher_is_better: bool = False,
) -> tuple[float, float, float, float, int, int, int]:
    diffs = [a - b for a, b in zip(vals_a, vals_b)]
    mu = mean(diffs)
    se = stdev(diffs) / math.sqrt(len(diffs))
    lo = mu - p14.CI_Z * se
    hi = mu + p14.CI_Z * se
    w = t = l = 0
    for d in diffs:
        if abs(d) <= 1e-12:
            t += 1
        elif (d > 0.0) if higher_is_better else (d < 0.0):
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
    lines.append("E014 Real-World 4-Domain 8 KB Cost-Sensitive Selective Abstention Summary (c_rej=0.25, c_err=1.00)")
    lines.append("==================================================================================================")
    lines.append(
        f"State Cap: {p14.STATE_CAP_BYTES} B | Mixed Feedback: Act->1-bit r_t, Abstain->0.25+Human y_t | 16B Unbiased Platt"
    )
    la = selection["lin_abst_shared"]
    gl = selection["gated_lin_abst"]
    nl = selection["nl_abst_shared"]
    mr = selection["gated_modrep_abst"]
    lines.append(f"DEV lin_abst_shared      : lr={la['lr']} gamma={la['gamma']} cal_g={la['cal_gamma']} (macro4={la['dev_macro_cost']:.5f})")
    lines.append(f"DEV gated_lin_abst       : lr={gl['lr_lin']} g_f={gl['gamma_lf']} cal_g={gl['cal_gamma']} (macro4={gl['dev_macro_cost']:.5f})")
    lines.append(f"DEV nl_abst_shared       : lr={nl['lr']} lam0={nl['lam0']} cal_g={nl['cal_gamma']} (macro4={nl['dev_macro_cost']:.5f})")
    lines.append(f"DEV gated_modrep_abst    : lr_nl={mr['lr_nl']} lam0={mr['lam0_nl']} cal_g={mr['cal_gamma']} (macro4={mr['dev_macro_cost']:.5f})")
    lines.append("")

    agg_cost: dict[tuple[str, str], float] = {}
    agg_cov: dict[tuple[str, str], float] = {}
    agg_sacc: dict[tuple[str, str], float] = {}
    agg_racc: dict[tuple[str, str], float] = {}
    agg_br: dict[tuple[str, str], float] = {}
    agg_pk: dict[tuple[str, str], int] = {}
    agg_ops: dict[tuple[str, str], float] = {}

    for spec in p14.DATASETS:
        ds = spec.name
        n_steps = spec.test_blocks * spec.block_size
        lines.append(
            f"--- HELD-OUT TEST: {ds.upper()} ({spec.test_blocks}x{spec.block_size}={n_steps} steps, C={spec.n_classes}, d={spec.d_raw}, c_rej=0.25) ---"
        )
        lines.append(
            f"{'model':22s} {'cost':>8s} {'cov%':>6s} {'selAcc%':>7s} {'rawAcc%':>7s} {'brier':>7s} {'peakB':>6s} {'w_L/w_C/w_E':>17s}"
        )
        for m in p14.MODEL_NAMES:
            blks = by_dm[(ds, m)]
            mc = mean(float(r["cost"]) for r in blks)
            mcv = mean(float(r["coverage"]) for r in blks)
            # True stream-level selective accuracy across all autonomous steps
            tot_act = sum(float(r["coverage"]) * spec.block_size for r in blks)
            tot_act_ok = sum(float(r["coverage"]) * float(r["sel_acc"]) * spec.block_size for r in blks)
            msa = (tot_act_ok / tot_act) if tot_act > 1e-9 else 1.0
            mra = mean(float(r["raw_acc"]) for r in blks)
            mbr = mean(float(r["brier"]) for r in blks)
            pk = max(int(r["peak_B"]) for r in blks)
            ops = sum(int(r["ops_total"]) for r in blks) / n_steps
            wl = mean(float(r["w_lin"]) for r in blks)
            wc = mean(float(r["w_cont"]) for r in blks)
            we = mean(float(r["w_ent"]) for r in blks)
            agg_cost[(ds, m)] = mc
            agg_cov[(ds, m)] = mcv
            agg_sacc[(ds, m)] = msa
            agg_racc[(ds, m)] = mra
            agg_br[(ds, m)] = mbr
            agg_pk[(ds, m)] = pk
            agg_ops[(ds, m)] = ops
            lines.append(
                f"{m:22s} {mc:8.5f} {mcv*100:6.1f} {msa*100:7.2f} {mra*100:7.2f} {mbr:7.4f} {pk:6d} {wl:5.2f}/{wc:5.2f}/{we:5.2f}"
            )
        lines.append("")

    lines.append("--- MACRO-4 AVERAGE ACROSS ALL 4 REAL PHYSICAL DOMAINS (covtype + rialto + insects + gasdrift) ---")
    lines.append(f"{'model':22s} {'macro4_cost':>11s} {'cov%':>6s} {'selAcc%':>7s} {'brier':>7s} {'max_B':>6s} {'avg_ops':>8s}")
    for m in p14.MODEL_NAMES:
        mc = mean(agg_cost[(ds, m)] for ds in p14.DATASET_NAMES)
        mcv = mean(agg_cov[(ds, m)] for ds in p14.DATASET_NAMES)
        msa = mean(agg_sacc[(ds, m)] for ds in p14.DATASET_NAMES)
        mbr = mean(agg_br[(ds, m)] for ds in p14.DATASET_NAMES)
        pk = max(agg_pk[(ds, m)] for ds in p14.DATASET_NAMES)
        ops = mean(agg_ops[(ds, m)] for ds in p14.DATASET_NAMES)
        lines.append(f"{m:22s} {mc:11.5f} {mcv*100:6.1f} {msa*100:7.2f} {mbr:7.4f} {pk:6d} {ops:8.1f}")
    lines.append("")

    m_cand = mean(agg_cost[(ds, "gated_modrep_abst")] for ds in p14.DATASET_NAMES)
    m_nev = mean(agg_cost[(ds, "never_abstain_modrep")] for ds in p14.DATASET_NAMES)
    m_or = mean(agg_cost[(ds, "oracle_full_abst")] for ds in p14.DATASET_NAMES)
    lines.append(
        f"Selective Abstention Cost Savings: vs always_abstain={(p14.COST_ABSTAIN - m_cand)/p14.COST_ABSTAIN*100:.2f}% | "
        f"vs never_abstain={(m_nev - m_cand)/m_nev*100:.2f}% | gap vs free-label oracle={m_cand - m_or:+.5f}"
    )
    lines.append("")

    lines.append("--- PAIRED BLOCK COMPARISONS (gated_modrep_abst - baseline; NEGATIVE dCost favors gated_modrep_abst) ---")
    targets = (
        "always_abstain",
        "never_abstain_modrep",
        "lin_abst_shared",
        "gated_lin_abst",
        "nl_abst_shared",
        "nl_abst_per_stream",
        "gated_chow_raw",
        "gated_epi_js",
        "gated_nocont",
        "gated_noent",
        "gated_off",
        "oracle_full_abst",
    )
    p_cs: dict[tuple[str, str], tuple[float, float, float, float, int, int, int]] = {}
    p_m4: dict[str, tuple[float, float, float, float]] = {}
    for target in targets:
        for ds in p14.DATASET_NAMES:
            gm_c = [float(r["cost"]) for r in by_dm[(ds, "gated_modrep_abst")]]
            tg_c = [float(r["cost"]) for r in by_dm[(ds, target)]]
            st_c = paired_block_stats(gm_c, tg_c, higher_is_better=False)
            p_cs[(ds, target)] = st_c
            mu, _se, lo, hi, w, t, l = st_c
            lines.append(
                f"  vs {target:22s} [{ds:8s}] "
                f"dCost={mu:+8.5f} [{lo:+8.5f},{hi:+8.5f}] W/T/L={w:2d}/{t:2d}/{l:2d}"
            )
        mus = [p_cs[(ds, target)][0] for ds in p14.DATASET_NAMES]
        ses = [p_cs[(ds, target)][1] for ds in p14.DATASET_NAMES]
        mmu = mean(mus)
        mse = math.sqrt(sum(s * s for s in ses)) / len(ses)
        mlo = mmu - p14.CI_Z * mse
        mhi = mmu + p14.CI_Z * mse
        p_m4[target] = (mmu, mse, mlo, mhi)
        lines.append(f"  vs {target:22s} [MACRO-4 ] dCost={mmu:+8.5f} [{mlo:+8.5f},{mhi:+8.5f}]")
    lines.append("")

    # Pre-registered C0..C4 evaluation (NEGATIVE dCost wins!)
    c0_ok = True
    c0_fails: list[str] = []
    for ds in p14.DATASET_NAMES:
        for m in p14.CAUSAL_MODELS:
            if agg_pk[(ds, m)] > p14.STATE_CAP_BYTES:
                c0_ok = False
                c0_fails.append(f"{ds}:{m}:state")
        for anc in ("always_abstain", "never_abstain_modrep", "lin_abst_shared"):
            if not (agg_cost[(ds, "gated_modrep_abst")] < agg_cost[(ds, anc)]):
                c0_ok = False
                c0_fails.append(f"{ds}:{anc}")

    c1_m = p_m4["gated_lin_abst"]
    c1_s = {ds: p_cs[(ds, "gated_lin_abst")][0] for ds in p14.DATASET_NAMES}
    c1_wins = sum(1 for v in c1_s.values() if v < 0.0)
    c1_ok = (c1_m[3] < 0.0) and (c1_wins >= 3) and all(v <= p14.C1_MAX_STREAM_REGRESSION for v in c1_s.values())

    c2_m = p_m4["nl_abst_shared"]
    c2_s = {ds: p_cs[(ds, "nl_abst_shared")][0] for ds in p14.DATASET_NAMES}
    c2_ok = (c2_m[3] < 0.0) and all(v <= p14.C2_MAX_STREAM_REGRESSION for v in c2_s.values())

    c3_m = p_m4["gated_chow_raw"]
    br_cand = mean(agg_br[(ds, "gated_modrep_abst")] for ds in p14.DATASET_NAMES)
    br_raw = mean(agg_br[(ds, "gated_chow_raw")] for ds in p14.DATASET_NAMES)
    c3_ok = (c3_m[3] < 0.0) and (br_cand < br_raw)

    c4_nc_m = p_m4["gated_nocont"]
    c4_nc_c = p_cs[("covtype", "gated_nocont")]
    c4_ne_m = p_m4["gated_noent"]
    c4_ne_r = p_cs[("rialto", "gated_noent")]
    c4_ok = (c4_nc_m[3] < 0.0) and (c4_nc_c[3] < 0.0) and (c4_ne_m[3] < 0.0) and (c4_ne_r[3] < 0.0)

    verdict = "PASS" if (c0_ok and c1_ok and c2_ok and c3_ok and c4_ok) else "FAIL"

    lines.append("--- PRE-REGISTERED CRITERIA EVALUATION ---")
    lines.append(f"C0 Anchor & 8KB state sanity (4 streams): {'PASS' if c0_ok else 'FAIL (' + ','.join(c0_fails) + ')'}")
    lines.append(
        f"C1 vs gated_lin_abst (macro4 hi<0, >=3/4<0, max<=+0.003): "
        f"macro4={c1_m[0]:+.5f} [{c1_m[2]:+.5f},{c1_m[3]:+.5f}] "
        f"(cov={c1_s['covtype']:+.5f}, ria={c1_s['rialto']:+.5f}, ins={c1_s['insects']:+.5f}, gas={c1_s['gasdrift']:+.5f}) "
        f"-> {'PASS' if c1_ok else 'FAIL'}"
    )
    lines.append(
        f"C2 vs nl_abst_shared (macro4 hi<0, each<=+0.005): "
        f"macro4={c2_m[0]:+.5f} [{c2_m[2]:+.5f},{c2_m[3]:+.5f}] "
        f"(cov={c2_s['covtype']:+.5f}, ria={c2_s['rialto']:+.5f}, ins={c2_s['insects']:+.5f}, gas={c2_s['gasdrift']:+.5f}) "
        f"-> {'PASS' if c2_ok else 'FAIL'}"
    )
    lines.append(
        f"C3 Online Platt vs gated_chow_raw (macro4 hi<0 & Brier lower): "
        f"macro4={c3_m[0]:+.5f} [{c3_m[2]:+.5f},{c3_m[3]:+.5f}], Brier={br_cand:.5f} vs {br_raw:.5f} "
        f"-> {'PASS' if c3_ok else 'FAIL'}"
    )
    lines.append(
        f"C4 Dual NL Ablations (nocont M4&cov hi<0 AND noent M4&ria hi<0): "
        f"nocont M4={c4_nc_m[0]:+.5f}[hi={c4_nc_m[3]:+.5f}] cov={c4_nc_c[0]:+.5f}[hi={c4_nc_c[3]:+.5f}]; "
        f"noent M4={c4_ne_m[0]:+.5f}[hi={c4_ne_m[3]:+.5f}] ria={c4_ne_r[0]:+.5f}[hi={c4_ne_r[3]:+.5f}] "
        f"-> {'PASS' if c4_ok else 'FAIL'}"
    )
    lines.append(f"OVERALL VERDICT: {verdict}")

    meta = {"c0_ok": c0_ok, "c1_ok": c1_ok, "c2_ok": c2_ok, "c3_ok": c3_ok, "c4_ok": c4_ok, "verdict": verdict}
    return "\n".join(lines) + "\n", meta


def run_benchmark(datasets: dict[str, tuple[tuple[tuple[float, ...], int], ...]], selection: dict[str, object]) -> None:
    print("E014 Per-Step Compute Benchmark (4 SANDBOX prefixes: 18,910 steps, C=7/10/6/6, c_rej=0.25)")
    sb = {name: get_e013_split(datasets[name], name, "sandbox") for name in p14.DATASET_NAMES}
    total_steps = sum(len(v) for v in sb.values())
    for mname in p14.MODEL_NAMES:
        t0 = time.perf_counter()
        peak_b = 0
        for name in p14.DATASET_NAMES:
            m = _build_abstain_model(mname, name, selection)
            _eval_dev_cost(m, sb[name])
            peak_b = max(peak_b, len(m.dump_state()))
        dt = time.perf_counter() - t0
        print(f"  {mname:22s}  {dt * 1e6 / total_steps:6.1f} us/step  peak_B={peak_b:4d} B")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="E014 8KB 4-domain selective abstention experiment")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--bench", action="store_true")
    parser.add_argument("--jobs", type=int, default=_default_jobs())
    args = parser.parse_args(argv)
    if args.jobs < 1:
        raise SystemExit("--jobs must be >= 1")

    datasets = {name: load_e013_dataset(name) for name in p14.DATASET_NAMES}
    if args.bench and (args.out / "selection.json").exists():
        selection = json.loads((args.out / "selection.json").read_text(encoding="utf-8"))
        run_benchmark(datasets, selection)
        return 0

    selection = select_on_dev(datasets, jobs=args.jobs)
    if args.bench:
        run_benchmark(datasets, selection)
        return 0

    rows = evaluate_test(datasets, selection, check_state_every_step=True, jobs=args.jobs)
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
                    f"E014 --check mismatch for {fpath}: "
                    f"{hashlib.sha256(disk.encode()).hexdigest()[:16]} != {hashlib.sha256(content.encode()).hexdigest()[:16]}"
                )
        print(f"E014 --check OK: all 3 archived files in {args.out} match byte-for-byte.")
        return 0

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "selection.json").write_text(sel_text, encoding="utf-8")
    (args.out / "runs.csv").write_text(csv_text, encoding="utf-8")
    (args.out / "summary.txt").write_text(sum_text, encoding="utf-8")
    print(sum_text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
