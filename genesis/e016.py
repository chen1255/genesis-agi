"""Reproducible E016 8 KB 4-Domain Asymmetric Critical-Risk (5x) & Unknown Dynamic SLA (30% <-> 10%) HITL runner."""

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

from genesis import protocol16 as p16
from genesis.multiclass_bandit_dim import get_e013_split, load_e013_dataset
from genesis.risk_pi_abstain import (
    DUAL_MODE_FIXED_B,
    DUAL_MODE_FIXED_CHOW,
    DUAL_MODE_NEVER,
    DUAL_MODE_PERIODIC,
    DUAL_MODE_PI,
    GatedRiskPI,
    SingleRiskPI,
    run_e016_blocks,
    run_e016_stream_cost,
)

OUT = Path("results/e016")
HEADER = (
    "dataset block_id start_row end_row sla_high model cost coverage abstain_rate starved_rate "
    "sel_acc n_crit_tot n_crit_miss mll mean_lam peak_B w_lin w_cont w_ent ops_total"
).split()

_FORK_DEV_SPLITS: dict[str, tuple[tuple[tuple[float, ...], int], ...]] = {}
_FORK_DATASETS: dict[str, tuple[tuple[tuple[float, ...], int], ...]] = {}
_FORK_SELECTION: dict[str, object] = {}


def _default_jobs() -> int:
    return max(1, min(4, os.cpu_count() or 1))


def _can_fork(jobs: int) -> bool:
    return jobs > 1 and ("fork" in multiprocessing.get_all_start_methods())


def _eval_dev_task(task: tuple[str, int, str, tuple[float, ...]]) -> tuple[str, int, str, float]:
    family, cfg_idx, ds_name, params = task
    spec = p16.DATASET_MAP[ds_name]
    c, d_raw = spec.n_classes, spec.d_raw
    rows = _FORK_DEV_SPLITS[ds_name]
    if family == "lin_risk":
        lr, gamma, eta = params
        model = SingleRiskPI(
            c, d_raw, use_nl=False, lr=lr, gamma=gamma, lam0=1.0, dim_scaled=False,
            eta_i=eta, use_temp=True, risk_aware=True, dual_mode=DUAL_MODE_PI,
        )
    elif family == "gated_lin":
        lr_l, g_lf, eta = params
        model = GatedRiskPI(
            c, d_raw, use_cont=False, use_ent=False, lr_lin=lr_l, gamma_lf=g_lf,
            eta_i=eta, use_temp=True, risk_aware=True, dual_mode=DUAL_MODE_PI,
        )
    elif family == "nl_risk":
        lr, lam0, eta = params
        model = SingleRiskPI(
            c, d_raw, use_nl=True, lr=lr, gamma=p16.NL_RISK_GAMMA, lam0=lam0, dim_scaled=True,
            eta_i=eta, use_temp=True, risk_aware=True, dual_mode=DUAL_MODE_PI,
        )
    elif family == "gated_risk":
        lr_nl, lam0_nl, eta = params
        model = GatedRiskPI(
            c, d_raw, lr_nl=lr_nl, lam0_nl=lam0_nl, eta_i=eta,
            use_temp=True, risk_aware=True, dual_mode=DUAL_MODE_PI,
        )
    else:
        raise ValueError(f"unknown E016 DEV family: {family!r}")
    return family, cfg_idx, ds_name, run_e016_stream_cost(model, rows)


def _eval_test_task(task: tuple[str, str, bool]) -> tuple[str, str, list[dict[str, object]]]:
    ds, mname, check_state_every_step = task
    spec = p16.DATASET_MAP[ds]
    test_rows = get_e013_split(_FORK_DATASETS[ds], ds, "test")
    model = _build_risk_model(mname, ds, _FORK_SELECTION)
    blks = run_e016_blocks(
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
    """Symmetric 12-config DEV selection across all 4 tuned families under 5x risk & 30% <-> 10% SLA + D=10."""
    global _FORK_DEV_SPLITS
    dev_splits = {name: get_e013_split(datasets[name], name, "dev") for name in p16.DATASET_NAMES}
    _FORK_DEV_SPLITS = dev_splits

    lin_cfgs = [
        (lr, gamma, eta)
        for lr in p16.LIN_RISK_LR_GRID
        for gamma in p16.LIN_RISK_GAMMA_GRID
        for eta in p16.LIN_RISK_ETA_GRID
    ]
    gl_cfgs = [
        (lr_l, g_lf, eta)
        for lr_l in p16.GATED_LIN_LR_GRID
        for g_lf in p16.GATED_LIN_GAMMA_FAST_GRID
        for eta in p16.GATED_LIN_ETA_GRID
    ]
    nl_cfgs = [
        (lr, lam0, eta)
        for lr in p16.NL_RISK_LR_GRID
        for lam0 in p16.NL_RISK_LAM0_GRID
        for eta in p16.NL_RISK_ETA_GRID
    ]
    mr_cfgs = [
        (lr_nl, lam0_nl, eta)
        for lr_nl in p16.MODREP_LR_NL_GRID
        for lam0_nl in p16.MODREP_LAM0_NL_GRID
        for eta in p16.MODREP_ETA_GRID
    ]

    tasks: list[tuple[str, int, str, tuple[float, ...]]] = []
    for fam, cfgs in (
        ("gated_risk", mr_cfgs),
        ("nl_risk", nl_cfgs),
        ("gated_lin", gl_cfgs),
        ("lin_risk", lin_cfgs),
    ):
        for ci, params in enumerate(cfgs):
            for ds_name in p16.DATASET_NAMES:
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
        {"lr": lr, "gamma": gamma, "eta_i": eta,
         "macro_cost": mean(scores[("lin_risk", ci, d)] for d in p16.DATASET_NAMES),
         **{d: scores[("lin_risk", ci, d)] for d in p16.DATASET_NAMES}}
        for ci, (lr, gamma, eta) in enumerate(lin_cfgs)
    ]
    best_lin = min(lin_grid, key=lambda r: (r["macro_cost"], r["eta_i"], -r["gamma"], r["lr"]))

    gl_grid = [
        {"lr_lin": lr_l, "gamma_lf": g_lf, "eta_i": eta,
         "macro_cost": mean(scores[("gated_lin", ci, d)] for d in p16.DATASET_NAMES),
         **{d: scores[("gated_lin", ci, d)] for d in p16.DATASET_NAMES}}
        for ci, (lr_l, g_lf, eta) in enumerate(gl_cfgs)
    ]
    best_gl = min(gl_grid, key=lambda r: (r["macro_cost"], r["eta_i"], -r["gamma_lf"], r["lr_lin"]))

    nl_grid = [
        {"lr": lr, "lam0": lam0, "eta_i": eta,
         "macro_cost": mean(scores[("nl_risk", ci, d)] for d in p16.DATASET_NAMES),
         **{d: scores[("nl_risk", ci, d)] for d in p16.DATASET_NAMES}}
        for ci, (lr, lam0, eta) in enumerate(nl_cfgs)
    ]
    best_nl_sh = min(nl_grid, key=lambda r: (r["macro_cost"], -r["lam0"], r["eta_i"], r["lr"]))
    best_nl_ps = {
        name: min(nl_grid, key=lambda r: (r[name], -r["lam0"], r["eta_i"], r["lr"]))
        for name in p16.DATASET_NAMES
    }

    mr_grid = [
        {"lr_nl": lr_nl, "lam0_nl": lam0_nl, "eta_i": eta,
         "macro_cost": mean(scores[("gated_risk", ci, d)] for d in p16.DATASET_NAMES),
         **{d: scores[("gated_risk", ci, d)] for d in p16.DATASET_NAMES}}
        for ci, (lr_nl, lam0_nl, eta) in enumerate(mr_cfgs)
    ]
    best_mr = min(mr_grid, key=lambda r: (r["macro_cost"], -r["lam0_nl"], r["eta_i"], r["lr_nl"]))

    return {
        "protocol": "E016",
        "cost_abstain": p16.COST_ABSTAIN,
        "cost_routine": p16.COST_ROUTINE,
        "cost_critical": p16.COST_CRITICAL,
        "sla_period": p16.SLA_PERIOD,
        "budget_high": p16.BUDGET_HIGH,
        "budget_low": p16.BUDGET_LOW,
        "token_init": p16.TOKEN_INIT,
        "token_cap": p16.TOKEN_CAP,
        "human_delay": p16.HUMAN_DELAY,
        "state_cap_bytes": p16.STATE_CAP_BYTES,
        "grid_sizes": {
            "lin_risk": len(lin_grid),
            "gated_lin": len(gl_grid),
            "nl_risk": len(nl_grid),
            "gated_risk": len(mr_grid),
        },
        "lin_risk_pi": {
            "lr": best_lin["lr"],
            "gamma": best_lin["gamma"],
            "eta_i": best_lin["eta_i"],
            "dev_macro_cost": round(float(best_lin["macro_cost"]), 6),
        },
        "gated_lin_risk_pi": {
            "lr_lin": best_gl["lr_lin"],
            "gamma_lf": best_gl["gamma_lf"],
            "eta_i": best_gl["eta_i"],
            "dev_covtype_cost": round(float(best_gl["covtype"]), 6),
            "dev_rialto_cost": round(float(best_gl["rialto"]), 6),
            "dev_insects_cost": round(float(best_gl["insects"]), 6),
            "dev_gasdrift_cost": round(float(best_gl["gasdrift"]), 6),
            "dev_macro_cost": round(float(best_gl["macro_cost"]), 6),
        },
        "nl_risk_pi_shared": {
            "lr": best_nl_sh["lr"],
            "lam0": best_nl_sh["lam0"],
            "eta_i": best_nl_sh["eta_i"],
            "dev_macro_cost": round(float(best_nl_sh["macro_cost"]), 6),
        },
        "nl_risk_pi_per_stream": {
            name: {
                "lr": best_nl_ps[name]["lr"],
                "lam0": best_nl_ps[name]["lam0"],
                "eta_i": best_nl_ps[name]["eta_i"],
                "dev_cost": round(float(best_nl_ps[name][name]), 6),
            }
            for name in p16.DATASET_NAMES
        },
        "gated_risk_pi": {
            "lr_nl": best_mr["lr_nl"],
            "lam0_nl": best_mr["lam0_nl"],
            "eta_i": best_mr["eta_i"],
            "dev_covtype_cost": round(float(best_mr["covtype"]), 6),
            "dev_rialto_cost": round(float(best_mr["rialto"]), 6),
            "dev_insects_cost": round(float(best_mr["insects"]), 6),
            "dev_gasdrift_cost": round(float(best_mr["gasdrift"]), 6),
            "dev_macro_cost": round(float(best_mr["macro_cost"]), 6),
        },
    }


def _build_risk_model(model_name: str, dataset_name: str, selection: dict[str, object]):
    spec = p16.DATASET_MAP[dataset_name]
    c, d_raw = spec.n_classes, spec.d_raw
    if model_name == "lin_risk_pi":
        cfg = selection["lin_risk_pi"]
        return SingleRiskPI(
            c, d_raw, use_nl=False, lr=float(cfg["lr"]), gamma=float(cfg["gamma"]),
            lam0=1.0, dim_scaled=False, eta_i=float(cfg["eta_i"]),
            use_temp=True, risk_aware=True, dual_mode=DUAL_MODE_PI,
        )
    if model_name == "gated_lin_risk_pi":
        cfg = selection["gated_lin_risk_pi"]
        return GatedRiskPI(
            c, d_raw, use_cont=False, use_ent=False,
            lr_lin=float(cfg["lr_lin"]), gamma_lf=float(cfg["gamma_lf"]),
            eta_i=float(cfg["eta_i"]), use_temp=True, risk_aware=True, dual_mode=DUAL_MODE_PI,
        )
    if model_name == "nl_risk_pi_shared":
        cfg = selection["nl_risk_pi_shared"]
        return SingleRiskPI(
            c, d_raw, use_nl=True, lr=float(cfg["lr"]), gamma=p16.NL_RISK_GAMMA,
            lam0=float(cfg["lam0"]), dim_scaled=True, eta_i=float(cfg["eta_i"]),
            use_temp=True, risk_aware=True, dual_mode=DUAL_MODE_PI,
        )
    if model_name == "nl_risk_pi_per_stream":
        cfg = selection["nl_risk_pi_per_stream"][dataset_name]
        return SingleRiskPI(
            c, d_raw, use_nl=True, lr=float(cfg["lr"]), gamma=p16.NL_RISK_GAMMA,
            lam0=float(cfg["lam0"]), dim_scaled=True, eta_i=float(cfg["eta_i"]),
            use_temp=True, risk_aware=True, dual_mode=DUAL_MODE_PI,
        )

    mr = selection["gated_risk_pi"]
    kw = dict(lr_nl=float(mr["lr_nl"]), lam0_nl=float(mr["lam0_nl"]), eta_i=float(mr["eta_i"]))
    if model_name == "never_abstain_argmax":
        return GatedRiskPI(c, d_raw, use_temp=False, risk_aware=False, dual_mode=DUAL_MODE_NEVER, **kw)
    if model_name == "periodic_20_argmax":
        return GatedRiskPI(c, d_raw, use_temp=False, risk_aware=False, dual_mode=DUAL_MODE_PERIODIC, **kw)
    if model_name == "gated_off":
        return GatedRiskPI(c, d_raw, gate_enabled=False, use_temp=True, risk_aware=True, dual_mode=DUAL_MODE_PI, **kw)
    if model_name == "gated_risk_blind_pi":
        return GatedRiskPI(c, d_raw, use_temp=True, risk_aware=False, dual_mode=DUAL_MODE_PI, **kw)
    if model_name == "gated_fixed_chow":
        return GatedRiskPI(c, d_raw, use_temp=True, risk_aware=True, dual_mode=DUAL_MODE_FIXED_CHOW, **kw)
    if model_name == "gated_fixed_b_dual":
        return GatedRiskPI(c, d_raw, use_temp=True, risk_aware=True, dual_mode=DUAL_MODE_FIXED_B, **kw)
    if model_name == "gated_uncal_risk_pi":
        return GatedRiskPI(c, d_raw, use_temp=False, risk_aware=True, dual_mode=DUAL_MODE_PI, **kw)
    if model_name == "gated_nocont":
        return GatedRiskPI(c, d_raw, use_cont=False, use_ent=True, use_temp=True, risk_aware=True, dual_mode=DUAL_MODE_PI, **kw)
    if model_name == "gated_noent":
        return GatedRiskPI(c, d_raw, use_cont=True, use_ent=False, use_temp=True, risk_aware=True, dual_mode=DUAL_MODE_PI, **kw)
    if model_name == "gated_risk_pi":
        return GatedRiskPI(c, d_raw, use_cont=True, use_ent=True, use_temp=True, risk_aware=True, dual_mode=DUAL_MODE_PI, **kw)
    if model_name == "oracle_full_risk_pi":
        return GatedRiskPI(c, d_raw, use_cont=True, use_ent=True, use_temp=True, risk_aware=True, dual_mode=DUAL_MODE_PI, full_oracle=True, **kw)
    raise ValueError(f"unknown E016 model: {model_name!r}")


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
        for spec in p16.DATASETS
        for mname in p16.MODEL_NAMES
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
    for spec in p16.DATASETS:
        for mname in p16.MODEL_NAMES:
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
                int(r["sla_high"]),
                r["model"],
                f"{float(r['cost']):.8f}",
                f"{float(r['coverage']):.8f}",
                f"{float(r['abstain_rate']):.8f}",
                f"{float(r['starved_rate']):.8f}",
                f"{float(r['sel_acc']):.8f}",
                int(r["n_crit_tot"]),
                int(r["n_crit_miss"]),
                f"{float(r['mll']):.8f}",
                f"{float(r['mean_lam']):.8f}",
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
                "sla_high": int(r["sla_high"]),
                "model": r["model"],
                "cost": float(r["cost"]),
                "coverage": float(r["coverage"]),
                "abstain_rate": float(r["abstain_rate"]),
                "starved_rate": float(r["starved_rate"]),
                "sel_acc": float(r["sel_acc"]),
                "n_crit_tot": int(r["n_crit_tot"]),
                "n_crit_miss": int(r["n_crit_miss"]),
                "mll": float(r["mll"]),
                "mean_lam": float(r["mean_lam"]),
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
) -> tuple[float, float, float, float, int, int, int]:
    diffs = [a - b for a, b in zip(vals_a, vals_b)]
    mu = mean(diffs)
    se = stdev(diffs) / math.sqrt(len(diffs))
    lo = mu - p16.CI_Z * se
    hi = mu + p16.CI_Z * se
    w = t = l = 0
    for d in diffs:
        if abs(d) <= 1e-12:
            t += 1
        elif d < 0.0:
            w += 1
        else:
            l += 1
    return mu, se, lo, hi, w, t, l


def macro4_paired_stats(
    by_ds_model: dict[tuple[str, str], list[dict[str, object]]],
    model_a: str,
    model_b: str,
    metric: str = "cost",
) -> tuple[float, float, float, float]:
    mus: list[float] = []
    ses: list[float] = []
    for ds in p16.DATASET_NAMES:
        va = [float(r[metric]) for r in by_ds_model[(ds, model_a)]]
        vb = [float(r[metric]) for r in by_ds_model[(ds, model_b)]]
        mu, se, _, _, _, _, _ = paired_block_stats(va, vb)
        mus.append(mu)
        ses.append(se)
    m_mu = mean(mus)
    m_se = math.sqrt(sum(s * s for s in ses)) / len(ses)
    return m_mu, m_se, m_mu - p16.CI_Z * m_se, m_mu + p16.CI_Z * m_se


def build_summary(
    rows: list[dict[str, object]],
    selection: dict[str, object],
) -> tuple[str, dict[str, object]]:
    by_dm: dict[tuple[str, str], list[dict[str, object]]] = {}
    for r in rows:
        by_dm.setdefault((str(r["dataset"]), str(r["model"])), []).append(r)
    for lst in by_dm.values():
        lst.sort(key=lambda r: int(r["block_id"]))

    lines: list[str] = []
    lines.append(
        "E016 Real-World 4-Domain 8 KB Asymmetric Critical-Risk (5x) & Unknown Dynamic SLA (30%<->10%) HITL Summary"
    )
    lines.append("=" * 108)
    lines.append(
        "State Cap: 8192 B | SLA: B_t in {30%,10%} /1600st (unobserved) | Delay: D=10 | c_crit=5.0, c_rout=1.0, c_rej=0.25"
    )
    ld = selection["lin_risk_pi"]
    gl = selection["gated_lin_risk_pi"]
    nl = selection["nl_risk_pi_shared"]
    mr = selection["gated_risk_pi"]
    lines.append(
        f"DEV lin_risk_pi          : lr={ld['lr']} gamma={ld['gamma']} eta_i={ld['eta_i']} (macro4={ld['dev_macro_cost']:.5f})"
    )
    lines.append(
        f"DEV gated_lin_risk_pi    : lr={gl['lr_lin']} g_f={gl['gamma_lf']} eta_i={gl['eta_i']} (macro4={gl['dev_macro_cost']:.5f})"
    )
    lines.append(
        f"DEV nl_risk_pi_shared    : lr={nl['lr']} lam0={nl['lam0']} eta_i={nl['eta_i']} (macro4={nl['dev_macro_cost']:.5f})"
    )
    lines.append(
        f"DEV gated_risk_pi        : lr_nl={mr['lr_nl']} lam0={mr['lam0_nl']} eta_i={mr['eta_i']} (macro4={mr['dev_macro_cost']:.5f})"
    )

    per_ds_cost: dict[tuple[str, str], float] = {}
    per_ds_abst: dict[tuple[str, str], float] = {}
    per_ds_stv: dict[tuple[str, str], float] = {}
    per_ds_cm: dict[tuple[str, str], float] = {}
    per_ds_mll: dict[tuple[str, str], float] = {}
    per_ds_peak: dict[tuple[str, str], int] = {}
    per_ds_ops: dict[tuple[str, str], float] = {}

    for spec in p16.DATASETS:
        ds = spec.name
        n_test = spec.test_end - spec.test_start
        n_blk = n_test // spec.block_size
        lines.append("")
        lines.append(
            f"--- HELD-OUT TEST: {ds.upper()} ({n_blk}x{spec.block_size}={n_test} steps, "
            f"C={spec.n_classes}, d={spec.d_raw}, crit={{0,{spec.n_classes - 1}}}, SLA 30%<->10%) ---"
        )
        lines.append(
            f"{'model':22s} {'cost':>8s} {'abst%':>6s} {'stv%':>5s} {'cMiss%':>6s} {'mLL':>6s} "
            f"{'lam':>5s} {'peakB':>6s} {'w_L/w_C/w_E':>17s}"
        )
        for m in p16.MODEL_NAMES:
            blks = by_dm[(ds, m)]
            cost_m = mean(float(r["cost"]) for r in blks)
            abst_m = mean(float(r["abstain_rate"]) for r in blks)
            stv_m = mean(float(r["starved_rate"]) for r in blks)
            c_tot = sum(int(r["n_crit_tot"]) for r in blks)
            c_miss = sum(int(r["n_crit_miss"]) for r in blks)
            cm_m = (c_miss / c_tot) if c_tot > 0 else 0.0
            mll_m = mean(float(r["mll"]) for r in blks)
            lam_m = mean(float(r["mean_lam"]) for r in blks)
            peak_b = max(int(r["peak_B"]) for r in blks)
            wl = mean(float(r["w_lin"]) for r in blks)
            wc = mean(float(r["w_cont"]) for r in blks)
            we = mean(float(r["w_ent"]) for r in blks)
            ops_step = mean(int(r["ops_total"]) / spec.block_size for r in blks)

            per_ds_cost[(ds, m)] = cost_m
            per_ds_abst[(ds, m)] = abst_m
            per_ds_stv[(ds, m)] = stv_m
            per_ds_cm[(ds, m)] = cm_m
            per_ds_mll[(ds, m)] = mll_m
            per_ds_peak[(ds, m)] = peak_b
            per_ds_ops[(ds, m)] = ops_step

            lines.append(
                f"{m:22s} {cost_m:8.5f} {100.0 * abst_m:6.2f} {100.0 * stv_m:5.1f} {100.0 * cm_m:6.2f} "
                f"{mll_m:6.3f} {lam_m:5.2f} {peak_b:6d} {wl:5.2f}/{wc:5.2f}/{we:5.2f}"
            )

    lines.append("")
    lines.append("--- MACRO-4 AVERAGE ACROSS ALL 4 REAL PHYSICAL DOMAINS (covtype + rialto + insects + gasdrift) ---")
    lines.append(
        f"{'model':22s} {'macro4_cost':>11s} {'abst%':>6s} {'stv%':>5s} {'cMiss%':>6s} {'mLL':>6s} {'max_B':>6s} {'avg_ops':>8s}"
    )
    macro_cost: dict[str, float] = {}
    macro_stv: dict[str, float] = {}
    macro_cm: dict[str, float] = {}
    for m in p16.MODEL_NAMES:
        mc = mean(per_ds_cost[(d, m)] for d in p16.DATASET_NAMES)
        ma = mean(per_ds_abst[(d, m)] for d in p16.DATASET_NAMES)
        ms = mean(per_ds_stv[(d, m)] for d in p16.DATASET_NAMES)
        mcm = mean(per_ds_cm[(d, m)] for d in p16.DATASET_NAMES)
        mml = mean(per_ds_mll[(d, m)] for d in p16.DATASET_NAMES)
        mp = max(per_ds_peak[(d, m)] for d in p16.DATASET_NAMES)
        mo = mean(per_ds_ops[(d, m)] for d in p16.DATASET_NAMES)
        macro_cost[m] = mc
        macro_stv[m] = ms
        macro_cm[m] = mcm
        lines.append(
            f"{m:22s} {mc:11.5f} {100.0 * ma:6.2f} {100.0 * ms:5.1f} {100.0 * mcm:6.2f} {mml:6.3f} {mp:6d} {mo:8.1f}"
        )

    cand = "gated_risk_pi"
    save_never = 100.0 * (macro_cost["never_abstain_argmax"] - macro_cost[cand]) / macro_cost["never_abstain_argmax"]
    save_per = 100.0 * (macro_cost["periodic_20_argmax"] - macro_cost[cand]) / macro_cost["periodic_20_argmax"]
    gap_orc = macro_cost[cand] - macro_cost["oracle_full_risk_pi"]
    lines.append("")
    lines.append(
        f"Asymmetric Risk (5x, 30%<->10% SLA) Savings: vs never_abstain={save_never:.2f}% | "
        f"vs periodic_20={save_per:.2f}% | critMiss={100.0 * macro_cm[cand]:.2f}% vs blind={100.0 * macro_cm['gated_risk_blind_pi']:.2f}% | "
        f"gap vs oracle={gap_orc:+.5f}"
    )

    lines.append("")
    lines.append("--- PAIRED BLOCK COMPARISONS (gated_risk_pi - baseline; NEGATIVE dCost favors gated_risk_pi) ---")
    cmp_targets = (
        "never_abstain_argmax",
        "periodic_20_argmax",
        "lin_risk_pi",
        "gated_lin_risk_pi",
        "nl_risk_pi_shared",
        "nl_risk_pi_per_stream",
        "gated_risk_blind_pi",
        "gated_fixed_chow",
        "gated_fixed_b_dual",
        "gated_uncal_risk_pi",
        "gated_nocont",
        "gated_noent",
        "gated_off",
        "oracle_full_risk_pi",
    )
    pair_res: dict[tuple[str, str], tuple[float, float, float]] = {}
    for target in cmp_targets:
        for ds in p16.DATASET_NAMES:
            va = [float(r["cost"]) for r in by_dm[(ds, cand)]]
            vb = [float(r["cost"]) for r in by_dm[(ds, target)]]
            mu, _se, lo, hi, w, t, l = paired_block_stats(va, vb)
            pair_res[(target, ds)] = (mu, lo, hi)
            lines.append(f"  vs {target:22s} [{ds:8s}] dCost={mu:+.5f} [{lo:+.5f},{hi:+.5f}] W/T/L={w:2d}/{t:2d}/{l:2d}")
        m_mu, _m_se, m_lo, m_hi = macro4_paired_stats(by_dm, cand, target)
        pair_res[(target, "macro4")] = (m_mu, m_lo, m_hi)
        lines.append(f"  vs {target:22s} [MACRO-4 ] dCost={m_mu:+.5f} [{m_lo:+.5f},{m_hi:+.5f}]")

    # Pre-registered C0-C4 evaluation
    causal_models = [m for m in p16.MODEL_NAMES if m != "oracle_full_risk_pi"]
    max_causal_b = max(per_ds_peak[(d, m)] for d in p16.DATASET_NAMES for m in causal_models)
    budget_ok = all(
        per_ds_abst[(spec.name, m)] <= p16.max_allowed_abstain_rate(spec.test_end - spec.test_start)
        for spec in p16.DATASETS
        for m in p16.MODEL_NAMES
    )
    c0_ok = (
        max_causal_b <= p16.STATE_CAP_BYTES
        and budget_ok
        and all(
            per_ds_cost[(d, cand)] < per_ds_cost[(d, anc)]
            for d in p16.DATASET_NAMES
            for anc in ("never_abstain_argmax", "periodic_20_argmax", "lin_risk_pi")
        )
    )

    c1_lin_m4 = pair_res[("gated_lin_risk_pi", "macro4")]
    c1_lin_ds = [pair_res[("gated_lin_risk_pi", d)][0] for d in p16.DATASET_NAMES]
    c1_nl_m4 = pair_res[("nl_risk_pi_shared", "macro4")]
    c1_nl_ds = [pair_res[("nl_risk_pi_shared", d)][0] for d in p16.DATASET_NAMES]
    c1_ok = (
        (c1_lin_m4[2] < 0.0)
        and (sum(1 for v in c1_lin_ds if v < 0.0) >= 3)
        and (max(c1_lin_ds) <= p16.C1_LIN_MAX_STREAM_REGRESSION)
        and (c1_nl_m4[2] < 0.0)
        and (max(c1_nl_ds) <= p16.C1_NL_MAX_STREAM_REGRESSION)
    )

    c2_m4 = pair_res[("gated_risk_blind_pi", "macro4")]
    c2_ok = (c2_m4[2] < 0.0) and (macro_cm[cand] < macro_cm["gated_risk_blind_pi"])

    c3_fc_m4 = pair_res[("gated_fixed_chow", "macro4")]
    c3_fb_m4 = pair_res[("gated_fixed_b_dual", "macro4")]
    c3_ok = (
        (c3_fc_m4[2] < 0.0)
        and (macro_stv[cand] < macro_stv["gated_fixed_chow"])
        and (c3_fb_m4[2] < 0.0)
        and (macro_stv[cand] < macro_stv["gated_fixed_b_dual"])
    )

    c4_nc_m4 = pair_res[("gated_nocont", "macro4")]
    c4_nc_cov = pair_res[("gated_nocont", "covtype")]
    c4_ne_m4 = pair_res[("gated_noent", "macro4")]
    c4_ne_ria = pair_res[("gated_noent", "rialto")]
    c4_ok = (c4_nc_m4[2] < 0.0) and (c4_nc_cov[2] < 0.0) and (c4_ne_m4[2] < 0.0) and (c4_ne_ria[2] < 0.0)

    overall = "PASS" if (c0_ok and c1_ok and c2_ok and c3_ok and c4_ok) else "FAIL"

    lines.append("")
    lines.append("--- PRE-REGISTERED CRITERIA EVALUATION ---")
    lines.append(
        f"C0 8KB cap ({max_causal_b}B), hard dynamic SLA ({'OK' if budget_ok else 'FAIL'}) & 3 anchors (4 streams): "
        f"{'PASS' if c0_ok else 'FAIL'}"
    )
    lines.append(
        f"C1 vs gated_lin_risk_pi & nl_risk_pi_shared: "
        f"lin M4={c1_lin_m4[0]:+.5f}[hi={c1_lin_m4[2]:+.5f}] ({c1_lin_ds[0]:+.4f}/{c1_lin_ds[1]:+.4f}/{c1_lin_ds[2]:+.4f}/{c1_lin_ds[3]:+.4f}); "
        f"nl M4={c1_nl_m4[0]:+.5f}[hi={c1_nl_m4[2]:+.5f}] -> {'PASS' if c1_ok else 'FAIL'}"
    )
    lines.append(
        f"C2 Bayes Asymmetric Risk vs gated_risk_blind_pi (M4 hi<0 & critMiss lower): "
        f"M4={c2_m4[0]:+.5f} [{c2_m4[1]:+.5f},{c2_m4[2]:+.5f}], "
        f"cMiss={100.0 * macro_cm[cand]:.2f}% vs {100.0 * macro_cm['gated_risk_blind_pi']:.2f}% -> {'PASS' if c2_ok else 'FAIL'}"
    )
    lines.append(
        f"C3 Budget-Blind PI Dual vs fixed_chow & E015 fixed_b_dual: "
        f"vs fixed_chow M4={c3_fc_m4[0]:+.5f}[hi={c3_fc_m4[2]:+.5f}] (stv {100.0 * macro_stv[cand]:.2f}% vs {100.0 * macro_stv['gated_fixed_chow']:.2f}%); "
        f"vs fixed_b M4={c3_fb_m4[0]:+.5f}[hi={c3_fb_m4[2]:+.5f}] (stv vs {100.0 * macro_stv['gated_fixed_b_dual']:.2f}%) -> {'PASS' if c3_ok else 'FAIL'}"
    )
    lines.append(
        f"C4 Dual NL Ablations (nocont M4&cov hi<0 AND noent M4&ria hi<0): "
        f"nocont M4={c4_nc_m4[0]:+.5f}[hi={c4_nc_m4[2]:+.5f}] cov={c4_nc_cov[0]:+.5f}[hi={c4_nc_cov[2]:+.5f}]; "
        f"noent M4={c4_ne_m4[0]:+.5f}[hi={c4_ne_m4[2]:+.5f}] ria={c4_ne_ria[0]:+.5f}[hi={c4_ne_ria[2]:+.5f}] -> {'PASS' if c4_ok else 'FAIL'}"
    )
    lines.append(f"OVERALL VERDICT: {overall}")

    return "\n".join(lines) + "\n", {
        "c0_ok": c0_ok,
        "c1_ok": c1_ok,
        "c2_ok": c2_ok,
        "c3_ok": c3_ok,
        "c4_ok": c4_ok,
        "verdict": overall,
    }


def run_e016(
    out_dir: Path = OUT,
    check_only: bool = False,
    jobs: int | None = None,
) -> dict[str, object]:
    n_jobs = _default_jobs() if jobs is None else max(1, int(jobs))
    datasets = {name: load_e013_dataset(name) for name in p16.DATASET_NAMES}
    selection = select_on_dev(datasets, jobs=n_jobs)
    rows = evaluate_test(datasets, selection, check_state_every_step=True, jobs=n_jobs)
    sel_txt = json.dumps(selection, indent=2, sort_keys=True) + "\n"
    csv_txt = format_runs_csv(rows)
    sum_txt, verdict = build_summary(rows, selection)

    if check_only:
        for fname, expected in (
            ("selection.json", sel_txt),
            ("runs.csv", csv_txt),
            ("summary.txt", sum_txt),
        ):
            p = out_dir / fname
            if not p.exists():
                raise FileNotFoundError(f"missing archived E016 file: {p}")
            actual = p.read_text(encoding="utf-8")
            if actual != expected:
                raise AssertionError(
                    f"E016 --check mismatch in {p}: "
                    f"actual sha256={hashlib.sha256(actual.encode()).hexdigest()} != "
                    f"expected sha256={hashlib.sha256(expected.encode()).hexdigest()}"
                )
        print(f"E016 --check OK: all 3 archived files in {out_dir} match byte-for-byte.")
        return verdict

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "selection.json").write_text(sel_txt, encoding="utf-8")
    (out_dir / "runs.csv").write_text(csv_txt, encoding="utf-8")
    (out_dir / "summary.txt").write_text(sum_txt, encoding="utf-8")
    print(sum_txt)
    return verdict


def run_benchmark(out_dir: Path = OUT) -> None:
    sel_path = out_dir / "selection.json"
    if not sel_path.exists():
        raise FileNotFoundError(f"missing {sel_path} for --bench")
    selection = json.loads(sel_path.read_text(encoding="utf-8"))
    sandboxes = {name: get_e013_split(load_e013_dataset(name), name, "sandbox") for name in p16.DATASET_NAMES}
    total_steps = sum(len(v) for v in sandboxes.values())
    print(f"E016 Per-Step Compute Benchmark (4 SANDBOX prefixes: {total_steps:,} steps, 5x crit, 30%<->10% SLA, D=10)")
    for mname in p16.MODEL_NAMES:
        t0 = time.perf_counter()
        max_b = 0
        for name in p16.DATASET_NAMES:
            model = _build_risk_model(mname, name, selection)
            run_e016_stream_cost(model, sandboxes[name])
            max_b = max(max_b, model.state_size_bytes())
        dt = time.perf_counter() - t0
        us = (dt * 1e6) / total_steps
        print(f"  {mname:22s} {us:7.1f} us/step  peak_B={max_b:4d} B")


def main() -> None:
    ap = argparse.ArgumentParser(description="E016 8 KB asymmetric critical-risk & dynamic SLA HITL runner.")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--check", action="store_true", help="Read-only reproducibility check against archived results/e016.")
    ap.add_argument("--bench", action="store_true", help="Benchmark per-step compute latency on SANDBOX prefixes.")
    ap.add_argument("--jobs", type=int, default=None, help="Worker processes (fork; bit-exact with --jobs 1).")
    args = ap.parse_args()
    if args.bench:
        run_benchmark(args.out)
    else:
        run_e016(out_dir=args.out, check_only=args.check, jobs=args.jobs)


if __name__ == "__main__":
    main()
