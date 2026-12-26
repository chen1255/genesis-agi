"""Reproducible E018 8 KB 4-Domain Heterogeneous Multi-Human Specialist L2D & Competence Discovery runner."""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean, stdev
from typing import Any

from genesis import protocol18 as p18
from genesis.multi_human_l2d import (
    DUAL_MODE_FIXED_CHOW,
    DUAL_MODE_NEVER,
    DUAL_MODE_PERIODIC_RR,
    DUAL_MODE_PI,
    MON_MODE_MATRIX,
    MON_MODE_NAIVE,
    MON_MODE_SCALAR,
    MON_MODE_STATIC,
    GatedMultiL2D,
    SingleMultiL2D,
    run_e018_blocks,
    run_e018_stream_cost,
)
from genesis.multiclass_bandit_dim import get_e013_split, load_e013_dataset

OUT = Path("results/e018")
HEADER = (
    "dataset block_id start_row end_row swapped late_half model cost def_h0_rate def_h1_rate "
    "n_def n_right_spec starved_rate eta_spec_hat eta_weak_hat n_crit_tot n_crit_miss "
    "peak_B w_lin w_cont w_ent"
).split()

_FORK_DEV_SPLITS: dict[str, tuple[tuple[tuple[float, ...], int], ...]] = {}
_FORK_DATASETS: dict[str, tuple[tuple[tuple[float, ...], int], ...]] = {}
_FORK_SELECTION: dict[str, Any] = {}


def _get_pool_context():
    if hasattr(os, "fork"):
        try:
            return multiprocessing.get_context("fork")
        except ValueError:
            pass
    return multiprocessing.get_context("spawn")


def _default_workers() -> int:
    return max(1, min(4, os.cpu_count() or 1))


def build_e018_model(
    model_name: str,
    ds_name: str,
    n_classes: int,
    d_raw: int,
    selection: dict[str, Any],
) -> SingleMultiL2D | GatedMultiL2D:
    gm_cfg = selection["gated_multi_l2d_pi"]
    lr_nl = float(gm_cfg["lr_nl"])
    lam0_nl = float(gm_cfg["lam0_nl"])
    eta_i = float(gm_cfg["eta_i"])

    if model_name == "never_abstain_argmax":
        return GatedMultiL2D(
            n_classes, d_raw, dual_mode=DUAL_MODE_NEVER, risk_aware=False, use_temp=False,
            lr_nl=lr_nl, lam0_nl=lam0_nl, eta_i=0.0,
        )
    if model_name == "periodic_30_rr":
        return GatedMultiL2D(
            n_classes, d_raw, dual_mode=DUAL_MODE_PERIODIC_RR, risk_aware=False, use_temp=False,
            lr_nl=lr_nl, lam0_nl=lam0_nl, eta_i=0.0,
        )
    if model_name == "lin_multi_l2d_pi":
        lc = selection["lin_multi_l2d_pi"]
        return SingleMultiL2D(
            n_classes, d_raw, use_nl=False, lr=float(lc["lr"]), gamma=float(lc["gamma"]),
            lam0=1.0, dim_scaled=False, eta_i=float(lc["eta_i"]),
        )
    if model_name == "gated_lin_multi_l2d":
        gl = selection["gated_lin_multi_l2d"]
        return GatedMultiL2D(
            n_classes, d_raw, gate_enabled=True, use_cont=False, use_ent=False,
            lr_lin=float(gl["lr_lin"]), gamma_lf=float(gl["gamma_lf"]), eta_i=float(gl["eta_i"]),
        )
    if model_name == "nl_multi_l2d_shared":
        nc = selection["nl_multi_l2d_shared"]
        return SingleMultiL2D(
            n_classes, d_raw, use_nl=True, lr=float(nc["lr"]), gamma=p18.NL_L2D_GAMMA,
            lam0=float(nc["lam0"]), dim_scaled=True, eta_i=float(nc["eta_i"]),
        )
    if model_name == "nl_multi_l2d_per_stream":
        nc = selection["nl_multi_l2d_per_stream"][ds_name]
        return SingleMultiL2D(
            n_classes, d_raw, use_nl=True, lr=float(nc["lr"]), gamma=p18.NL_L2D_GAMMA,
            lam0=float(nc["lam0"]), dim_scaled=True, eta_i=float(nc["eta_i"]),
        )
    if model_name == "gated_off":
        return GatedMultiL2D(
            n_classes, d_raw, gate_enabled=False, lr_lin=p18.MB_LR_LIN_FAST,
            gamma_lf=p18.MB_GAMMA_LIN_FAST, eta_i=eta_i,
        )
    if model_name == "e016_naive_humans":
        return GatedMultiL2D(
            n_classes, d_raw, mon_mode=MON_MODE_NAIVE, use_lcb=False,
            use_defer_eta=False, use_denoise_em=False,
            lr_nl=lr_nl, lam0_nl=lam0_nl, eta_i=eta_i,
        )
    if model_name == "e017_scalar_humans":
        return GatedMultiL2D(
            n_classes, d_raw, mon_mode=MON_MODE_SCALAR, use_lcb=False,
            lr_nl=lr_nl, lam0_nl=lam0_nl, eta_i=eta_i,
        )
    if model_name == "gated_static_comp":
        return GatedMultiL2D(
            n_classes, d_raw, mon_mode=MON_MODE_STATIC, use_lcb=False,
            lr_nl=lr_nl, lam0_nl=lam0_nl, eta_i=eta_i,
        )
    if model_name == "gated_no_lcb":
        return GatedMultiL2D(
            n_classes, d_raw, mon_mode=MON_MODE_MATRIX, use_lcb=False,
            lr_nl=lr_nl, lam0_nl=lam0_nl, eta_i=eta_i,
        )
    if model_name == "gated_defer_only":
        return GatedMultiL2D(
            n_classes, d_raw, mon_mode=MON_MODE_MATRIX, use_lcb=True,
            use_defer_eta=True, use_denoise_em=False,
            lr_nl=lr_nl, lam0_nl=lam0_nl, eta_i=eta_i,
        )
    if model_name == "gated_denoise_only":
        return GatedMultiL2D(
            n_classes, d_raw, mon_mode=MON_MODE_MATRIX, use_lcb=False,
            use_defer_eta=False, use_denoise_em=True,
            lr_nl=lr_nl, lam0_nl=lam0_nl, eta_i=eta_i,
        )
    if model_name == "gated_fixed_chow":
        return GatedMultiL2D(
            n_classes, d_raw, dual_mode=DUAL_MODE_FIXED_CHOW,
            lr_nl=lr_nl, lam0_nl=lam0_nl, eta_i=0.0,
        )
    if model_name == "gated_nocont":
        return GatedMultiL2D(
            n_classes, d_raw, use_cont=False, use_ent=True,
            lr_nl=lr_nl, lam0_nl=lam0_nl, eta_i=eta_i,
        )
    if model_name == "gated_noent":
        return GatedMultiL2D(
            n_classes, d_raw, use_cont=True, use_ent=False,
            lr_nl=lr_nl, lam0_nl=lam0_nl, eta_i=eta_i,
        )
    if model_name == "gated_multi_l2d_pi":
        return GatedMultiL2D(
            n_classes, d_raw, mon_mode=MON_MODE_MATRIX, use_lcb=True,
            lr_nl=lr_nl, lam0_nl=lam0_nl, eta_i=eta_i,
        )
    if model_name == "oracle_specialist_router":
        return GatedMultiL2D(
            n_classes, d_raw, mon_mode=MON_MODE_NAIVE, use_lcb=False,
            oracle_router=True, lr_nl=lr_nl, lam0_nl=lam0_nl, eta_i=eta_i,
        )
    raise ValueError(f"unknown E018 model: {model_name!r}")


def _eval_dev_task(task: tuple[Any, ...]) -> tuple[Any, ...]:
    family, cfg = task
    dev_splits = _FORK_DEV_SPLITS
    if not dev_splits:
        dev_splits = {
            spec.name: get_e013_split(load_e013_dataset(spec.name), spec.name, "dev")
            for spec in p18.DATASETS
        }
    per_ds: dict[str, float] = {}
    for spec in p18.DATASETS:
        rows = dev_splits[spec.name]
        if family == "lin":
            lr, gm, ei = cfg
            m = SingleMultiL2D(spec.n_classes, spec.d_raw, use_nl=False, lr=lr, gamma=gm, lam0=1.0, dim_scaled=False, eta_i=ei)
        elif family == "gated_lin":
            lr, gf, ei = cfg
            m = GatedMultiL2D(spec.n_classes, spec.d_raw, use_cont=False, use_ent=False, lr_lin=lr, gamma_lf=gf, eta_i=ei)
        elif family == "nl":
            lr, l0, ei = cfg
            m = SingleMultiL2D(spec.n_classes, spec.d_raw, use_nl=True, lr=lr, gamma=p18.NL_L2D_GAMMA, lam0=l0, dim_scaled=True, eta_i=ei)
        elif family == "modrep":
            lr_nl, l0_nl, ei = cfg
            m = GatedMultiL2D(spec.n_classes, spec.d_raw, lr_nl=lr_nl, lam0_nl=l0_nl, eta_i=ei)
        else:
            raise ValueError(f"unknown DEV family: {family!r}")
        per_ds[spec.name] = run_e018_stream_cost(m, rows, spec.name, "dev", spec.n_classes)
    macro4 = sum(per_ds.values()) / len(p18.DATASETS)
    return family, cfg, per_ds, macro4


def select_e018_dev(
    datasets: dict[str, tuple[tuple[tuple[float, ...], int], ...]],
    workers: int = 1,
) -> dict[str, Any]:
    """Symmetric 12-config DEV selection minimizing Macro-4 total multi-human cost."""
    dev_splits = {spec.name: get_e013_split(datasets[spec.name], spec.name, "dev") for spec in p18.DATASETS}
    tasks: list[tuple[str, tuple[float, float, float]]] = []
    for lr in p18.LIN_LR_GRID:
        for gm in p18.LIN_GAMMA_GRID:
            for ei in p18.LIN_ETA_GRID:
                tasks.append(("lin", (lr, gm, ei)))
    for lr in p18.GATED_LIN_LR_GRID:
        for gf in p18.GATED_LIN_GAMMA_FAST_GRID:
            for ei in p18.GATED_LIN_ETA_GRID:
                tasks.append(("gated_lin", (lr, gf, ei)))
    for lr in p18.NL_LR_GRID:
        for l0 in p18.NL_LAM0_GRID:
            for ei in p18.NL_ETA_GRID:
                tasks.append(("nl", (lr, l0, ei)))
    for lr_nl in p18.MODREP_LR_NL_GRID:
        for l0_nl in p18.MODREP_LAM0_NL_GRID:
            for ei in p18.MODREP_ETA_GRID:
                tasks.append(("modrep", (lr_nl, l0_nl, ei)))

    global _FORK_DEV_SPLITS
    _FORK_DEV_SPLITS = dev_splits
    try:
        if workers > 1:
            ctx = _get_pool_context()
            with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
                results = list(ex.map(_eval_dev_task, tasks))
        else:
            results = [_eval_dev_task(t) for t in tasks]
    finally:
        _FORK_DEV_SPLITS = {}

    by_fam: dict[str, list[tuple[tuple[float, float, float], dict[str, float], float]]] = {
        "lin": [], "gated_lin": [], "nl": [], "modrep": []
    }
    for fam, cfg, per_ds, macro4 in results:
        by_fam[fam].append((cfg, per_ds, macro4))

    best_lin = min(by_fam["lin"], key=lambda it: (it[2], it[0]))
    best_gl = min(by_fam["gated_lin"], key=lambda it: (it[2], it[0]))
    best_nl_sh = min(by_fam["nl"], key=lambda it: (it[2], it[0]))
    best_nl_ps: dict[str, dict[str, float]] = {}
    for ds in p18.DATASET_NAMES:
        b = min(by_fam["nl"], key=lambda it: (it[1][ds], it[0]))
        best_nl_ps[ds] = {
            "lr": b[0][0],
            "lam0": b[0][1],
            "eta_i": b[0][2],
            "dev_cost": round(b[1][ds], 6),
        }
    best_mr = min(by_fam["modrep"], key=lambda it: (it[2], it[0]))

    return {
        "protocol": "E018",
        "state_cap_bytes": p18.STATE_CAP_BYTES,
        "m_humans": p18.M_HUMANS,
        "eta_spec": p18.ETA_SPEC,
        "eta_weak": p18.ETA_WEAK,
        "shift_period": p18.SHIFT_PERIOD,
        "budget_per_human": p18.BUDGET_PER_HUMAN,
        "token_init": p18.TOKEN_INIT,
        "token_cap": p18.TOKEN_CAP,
        "human_delay": p18.HUMAN_DELAY,
        "cost_critical": p18.COST_CRITICAL,
        "cost_routine": p18.COST_ROUTINE,
        "cost_review": p18.COST_REVIEW,
        "grid_sizes": {"lin": 12, "gated_lin": 12, "nl": 12, "modrep": 12},
        "lin_multi_l2d_pi": {
            "lr": best_lin[0][0],
            "gamma": best_lin[0][1],
            "eta_i": best_lin[0][2],
            "dev_macro_cost": round(best_lin[2], 6),
        },
        "gated_lin_multi_l2d": {
            "lr_lin": best_gl[0][0],
            "gamma_lf": best_gl[0][1],
            "eta_i": best_gl[0][2],
            "dev_macro_cost": round(best_gl[2], 6),
        },
        "nl_multi_l2d_shared": {
            "lr": best_nl_sh[0][0],
            "lam0": best_nl_sh[0][1],
            "eta_i": best_nl_sh[0][2],
            "dev_macro_cost": round(best_nl_sh[2], 6),
        },
        "nl_multi_l2d_per_stream": best_nl_ps,
        "gated_multi_l2d_pi": {
            "lr_nl": best_mr[0][0],
            "lam0_nl": best_mr[0][1],
            "eta_i": best_mr[0][2],
            "dev_macro_cost": round(best_mr[2], 6),
            "dev_covtype_cost": round(best_mr[1]["covtype"], 6),
            "dev_rialto_cost": round(best_mr[1]["rialto"], 6),
            "dev_insects_cost": round(best_mr[1]["insects"], 6),
            "dev_gasdrift_cost": round(best_mr[1]["gasdrift"], 6),
        },
    }


def _eval_test_task(task: tuple[str, str]) -> tuple[str, str, list[dict[str, Any]]]:
    ds_name, model_name = task
    spec = p18.DATASET_MAP[ds_name]
    all_rows = _FORK_DATASETS.get(ds_name)
    if all_rows is None:
        all_rows = load_e013_dataset(ds_name)
    test_rows = get_e013_split(all_rows, spec.name, "test")
    model = build_e018_model(model_name, ds_name, spec.n_classes, spec.d_raw, _FORK_SELECTION)
    rows = run_e018_blocks(
        model, test_rows, ds_name, "test", spec.n_classes, spec.block_size, spec.test_start, model_name
    )
    return ds_name, model_name, rows


def run_e018_test(
    datasets: dict[str, tuple[tuple[tuple[float, ...], int], ...]],
    selection: dict[str, Any],
    workers: int = 1,
) -> list[dict[str, Any]]:
    tasks = [(ds, m) for ds in p18.DATASET_NAMES for m in p18.MODEL_NAMES]
    global _FORK_DATASETS, _FORK_SELECTION
    _FORK_DATASETS = datasets
    _FORK_SELECTION = selection
    try:
        if workers > 1:
            ctx = _get_pool_context()
            with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
                results = list(ex.map(_eval_test_task, tasks))
        else:
            results = [_eval_test_task(t) for t in tasks]
    finally:
        _FORK_DATASETS = {}
        _FORK_SELECTION = {}

    by_dm = {(ds, m): rows for ds, m, rows in results}
    ordered: list[dict[str, Any]] = []
    for ds in p18.DATASET_NAMES:
        for m in p18.MODEL_NAMES:
            ordered.extend(by_dm[(ds, m)])
    return ordered


def format_selection_json(selection: dict[str, Any]) -> str:
    return json.dumps(selection, indent=2, sort_keys=True) + "\n"


def format_runs_csv(rows: list[dict[str, Any]]) -> str:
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
                int(r["swapped"]),
                int(r["late_half"]),
                r["model"],
                f"{float(r['cost']):.8f}",
                f"{float(r['def_h0_rate']):.6f}",
                f"{float(r['def_h1_rate']):.6f}",
                int(r["n_def"]),
                int(r["n_right_spec"]),
                f"{float(r['starved_rate']):.6f}",
                f"{float(r['eta_spec_hat']):.6f}",
                f"{float(r['eta_weak_hat']):.6f}",
                int(r["n_crit_tot"]),
                int(r["n_crit_miss"]),
                int(r["peak_B"]),
                f"{float(r['w_lin']):.4f}",
                f"{float(r['w_cont']):.4f}",
                f"{float(r['w_ent']):.4f}",
            ]
        )
    return buf.getvalue()


def parse_runs_csv(text: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    reader = csv.DictReader(io.StringIO(text))
    for r in reader:
        rows.append(
            {
                "dataset": r["dataset"],
                "block_id": int(r["block_id"]),
                "start_row": int(r["start_row"]),
                "end_row": int(r["end_row"]),
                "swapped": int(r["swapped"]),
                "late_half": int(r["late_half"]),
                "model": r["model"],
                "cost": float(r["cost"]),
                "def_h0_rate": float(r["def_h0_rate"]),
                "def_h1_rate": float(r["def_h1_rate"]),
                "n_def": int(r["n_def"]),
                "n_right_spec": int(r["n_right_spec"]),
                "starved_rate": float(r["starved_rate"]),
                "eta_spec_hat": float(r["eta_spec_hat"]),
                "eta_weak_hat": float(r["eta_weak_hat"]),
                "n_crit_tot": int(r["n_crit_tot"]),
                "n_crit_miss": int(r["n_crit_miss"]),
                "peak_B": int(r["peak_B"]),
                "w_lin": float(r["w_lin"]),
                "w_cont": float(r["w_cont"]),
                "w_ent": float(r["w_ent"]),
            }
        )
    return rows


def paired_block_stats(va: list[float], vb: list[float]) -> tuple[float, float, float, float, int, int, int]:
    diffs = [a - b for a, b in zip(va, vb)]
    n = len(diffs)
    mu = mean(diffs)
    se = (stdev(diffs) / math.sqrt(n)) if n > 1 else 0.0
    lo = mu - p18.CI_Z * se
    hi = mu + p18.CI_Z * se
    w = sum(1 for d in diffs if d < -1e-12)
    t = sum(1 for d in diffs if abs(d) <= 1e-12)
    l = n - w - t
    return mu, se, lo, hi, w, t, l


def macro4_paired_stats(
    by_dm: dict[tuple[str, str], list[dict[str, Any]]],
    cand: str,
    target: str,
) -> tuple[float, float, float, float]:
    mus: list[float] = []
    var_sum = 0.0
    for ds in p18.DATASET_NAMES:
        va = [float(r["cost"]) for r in by_dm[(ds, cand)]]
        vb = [float(r["cost"]) for r in by_dm[(ds, target)]]
        mu, se, _, _, _, _, _ = paired_block_stats(va, vb)
        mus.append(mu)
        var_sum += se * se
    m_mu = mean(mus)
    m_se = math.sqrt(var_sum) / len(p18.DATASET_NAMES)
    return m_mu, m_se, m_mu - p18.CI_Z * m_se, m_mu + p18.CI_Z * m_se


def build_summary(
    rows: list[dict[str, Any]],
    selection: dict[str, Any],
) -> tuple[str, dict[str, Any]]:
    by_dm: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in rows:
        by_dm.setdefault((r["dataset"], r["model"]), []).append(r)
    for k in by_dm:
        by_dm[k].sort(key=lambda r: int(r["block_id"]))

    lines: list[str] = [
        "E018 Real-World 4-Domain 8 KB Heterogeneous Multi-Human Specialist Learning-to-Defer & Competence Discovery",
        "==========================================================================================================",
        (
            f"State Cap: {p18.STATE_CAP_BYTES} B | M={p18.M_HUMANS} Complementary Specialists "
            f"(eta_spec={int(100*p18.ETA_SPEC)}% / eta_weak={int(100*p18.ETA_WEAK)}%, swap/{p18.SHIFT_PERIOD}st) | "
            f"B_m={int(100*p18.BUDGET_PER_HUMAN)}% each, D={p18.HUMAN_DELAY} | "
            f"c_crit={p18.COST_CRITICAL}, c_rout={p18.COST_ROUTINE}, c_rev={p18.COST_REVIEW}"
        ),
    ]
    sl = selection["lin_multi_l2d_pi"]
    sgl = selection["gated_lin_multi_l2d"]
    snl = selection["nl_multi_l2d_shared"]
    smr = selection["gated_multi_l2d_pi"]
    lines.append(f"DEV lin_multi_l2d_pi     : lr={sl['lr']} gamma={sl['gamma']} eta_i={sl['eta_i']} (macro4={sl['dev_macro_cost']:.5f})")
    lines.append(f"DEV gated_lin_multi_l2d  : lr={sgl['lr_lin']} g_f={sgl['gamma_lf']} eta_i={sgl['eta_i']} (macro4={sgl['dev_macro_cost']:.5f})")
    lines.append(f"DEV nl_multi_l2d_shared  : lr={snl['lr']} lam0={snl['lam0']} eta_i={snl['eta_i']} (macro4={snl['dev_macro_cost']:.5f})")
    lines.append(f"DEV gated_multi_l2d_pi   : lr_nl={smr['lr_nl']} lam0={smr['lam0_nl']} eta_i={smr['eta_i']} (macro4={smr['dev_macro_cost']:.5f})")

    per_ds_cost: dict[tuple[str, str], float] = {}
    per_ds_h0: dict[tuple[str, str], float] = {}
    per_ds_h1: dict[tuple[str, str], float] = {}
    per_ds_right: dict[tuple[str, str], float] = {}
    per_ds_stv: dict[tuple[str, str], float] = {}
    per_ds_cmiss: dict[tuple[str, str], float] = {}
    per_ds_l_es: dict[tuple[str, str], float] = {}
    per_ds_l_ew: dict[tuple[str, str], float] = {}
    per_ds_peak: dict[tuple[str, str], int] = {}

    for spec in p18.DATASETS:
        ds = spec.name
        crit_s = ",".join(str(k) for k in p18.critical_classes(spec.n_classes))
        lines.append("")
        lines.append(
            f"--- HELD-OUT TEST: {ds.upper()} ({spec.test_blocks}x{spec.block_size}="
            f"{spec.test_blocks*spec.block_size} steps, C={spec.n_classes}, d={spec.d_raw}, "
            f"crit={{{crit_s}}}, M=2 swap/{p18.SHIFT_PERIOD}st) ---"
        )
        lines.append(
            f"{'model':24s} {'cost':>8s} {'def%':>5s} {'rght%':>6s} {'lSpec':>5s} {'lWeak':>5s} "
            f"{'stv%':>5s} {'cMiss%':>6s} {'peakB':>6s} {'w_L/w_C/w_E':>15s}"
        )
        for m in p18.MODEL_NAMES:
            rs = by_dm[(ds, m)]
            mc = mean(float(r["cost"]) for r in rs)
            h0 = mean(float(r["def_h0_rate"]) for r in rs)
            h1 = mean(float(r["def_h1_rate"]) for r in rs)
            tot_d = sum(int(r["n_def"]) for r in rs)
            tot_r = sum(int(r["n_right_spec"]) for r in rs)
            r_pct = (100.0 * tot_r / tot_d) if tot_d > 0 else 0.0
            stv = mean(float(r["starved_rate"]) for r in rs)
            ct = sum(int(r["n_crit_tot"]) for r in rs)
            cm = sum(int(r["n_crit_miss"]) for r in rs)
            cm_r = (cm / ct) if ct > 0 else 0.0
            late_rs = [r for r in rs if int(r["late_half"]) == 1]
            les = mean(float(r["eta_spec_hat"]) for r in late_rs)
            lew = mean(float(r["eta_weak_hat"]) for r in late_rs)
            pk = max(int(r["peak_B"]) for r in rs)
            wl = mean(float(r["w_lin"]) for r in rs)
            wc = mean(float(r["w_cont"]) for r in rs)
            we = mean(float(r["w_ent"]) for r in rs)

            per_ds_cost[(ds, m)] = mc
            per_ds_h0[(ds, m)] = h0
            per_ds_h1[(ds, m)] = h1
            per_ds_right[(ds, m)] = r_pct
            per_ds_stv[(ds, m)] = stv
            per_ds_cmiss[(ds, m)] = cm_r
            per_ds_l_es[(ds, m)] = les
            per_ds_l_ew[(ds, m)] = lew
            per_ds_peak[(ds, m)] = pk

            lines.append(
                f"{m:24s} {mc:8.5f} {100.0*(h0+h1):5.1f} {r_pct:6.1f} {les:5.2f} {lew:5.2f} "
                f"{100.0*stv:5.1f} {100.0*cm_r:6.2f} {pk:6d}  {wl:4.2f}/{wc:4.2f}/{we:4.2f}"
            )

    lines.append("")
    lines.append("--- MACRO-4 AVERAGE ACROSS ALL 4 REAL PHYSICAL DOMAINS (covtype + rialto + insects + gasdrift) ---")
    lines.append(
        f"{'model':24s} {'macro4_cost':>11s} {'def%':>5s} {'rght%':>6s} {'lSpec':>5s} {'lWeak':>5s} "
        f"{'sep':>6s} {'stv%':>5s} {'cMiss%':>6s} {'max_B':>6s}"
    )
    macro_cost: dict[str, float] = {}
    macro_right: dict[str, float] = {}
    macro_stv: dict[str, float] = {}
    macro_les: dict[str, float] = {}
    macro_lew: dict[str, float] = {}
    for m in p18.MODEL_NAMES:
        mc = mean(per_ds_cost[(d, m)] for d in p18.DATASET_NAMES)
        df = mean(per_ds_h0[(d, m)] + per_ds_h1[(d, m)] for d in p18.DATASET_NAMES)
        rt = mean(per_ds_right[(d, m)] for d in p18.DATASET_NAMES)
        les = mean(per_ds_l_es[(d, m)] for d in p18.DATASET_NAMES)
        lew = mean(per_ds_l_ew[(d, m)] for d in p18.DATASET_NAMES)
        ms = mean(per_ds_stv[(d, m)] for d in p18.DATASET_NAMES)
        mcm = mean(per_ds_cmiss[(d, m)] for d in p18.DATASET_NAMES)
        mp = max(per_ds_peak[(d, m)] for d in p18.DATASET_NAMES)
        macro_cost[m] = mc
        macro_right[m] = rt
        macro_stv[m] = ms
        macro_les[m] = les
        macro_lew[m] = lew
        lines.append(
            f"{m:24s} {mc:11.5f} {100.0*df:5.1f} {rt:6.1f} {les:5.2f} {lew:5.2f} "
            f"{lew - les:+6.2f} {100.0*ms:5.1f} {100.0*mcm:6.2f} {mp:6d}"
        )

    cand = "gated_multi_l2d_pi"
    save_never = 100.0 * (macro_cost["never_abstain_argmax"] - macro_cost[cand]) / macro_cost["never_abstain_argmax"]
    save_per = 100.0 * (macro_cost["periodic_30_rr"] - macro_cost[cand]) / macro_cost["periodic_30_rr"]
    save_e16 = 100.0 * (macro_cost["e016_naive_humans"] - macro_cost[cand]) / macro_cost["e016_naive_humans"]
    save_e17 = 100.0 * (macro_cost["e017_scalar_humans"] - macro_cost[cand]) / macro_cost["e017_scalar_humans"]
    lines.append("")
    lines.append(
        f"Multi-Human Specialist L2D Savings: vs never={save_never:.2f}% | vs periodic_30_rr={save_per:.2f}% | "
        f"vs E016 naive={save_e16:.2f}% | vs E017 scalar={save_e17:.2f}% | "
        f"right-spec={macro_right[cand]:.1f}% (vs E017 {macro_right['e017_scalar_humans']:.1f}%)"
    )

    lines.append("")
    lines.append("--- PAIRED BLOCK COMPARISONS (gated_multi_l2d_pi - baseline; NEGATIVE dCost favors gated_multi_l2d_pi) ---")
    cmp_targets = (
        "never_abstain_argmax",
        "periodic_30_rr",
        "lin_multi_l2d_pi",
        "gated_lin_multi_l2d",
        "nl_multi_l2d_shared",
        "nl_multi_l2d_per_stream",
        "e016_naive_humans",
        "e017_scalar_humans",
        "gated_static_comp",
        "gated_no_lcb",
        "gated_defer_only",
        "gated_denoise_only",
        "gated_fixed_chow",
        "gated_nocont",
        "gated_noent",
        "gated_off",
        "oracle_specialist_router",
    )
    pair_res: dict[tuple[str, str], tuple[float, float, float]] = {}
    for target in cmp_targets:
        for ds in p18.DATASET_NAMES:
            va = [float(r["cost"]) for r in by_dm[(ds, cand)]]
            vb = [float(r["cost"]) for r in by_dm[(ds, target)]]
            mu, _se, lo, hi, w, t, l = paired_block_stats(va, vb)
            pair_res[(target, ds)] = (mu, lo, hi)
            lines.append(f"  vs {target:24s} [{ds:8s}] dCost={mu:+.5f} [{lo:+.5f},{hi:+.5f}] W/T/L={w:2d}/{t:2d}/{l:2d}")
        m_mu, _m_se, m_lo, m_hi = macro4_paired_stats(by_dm, cand, target)
        pair_res[(target, "macro4")] = (m_mu, m_lo, m_hi)
        lines.append(f"  vs {target:24s} [MACRO-4 ] dCost={m_mu:+.5f} [{m_lo:+.5f},{m_hi:+.5f}]")

    # Pre-registered C0-C4 evaluation
    causal_models = [m for m in p18.MODEL_NAMES if m != "oracle_specialist_router"]
    max_causal_b = max(per_ds_peak[(d, m)] for d in p18.DATASET_NAMES for m in causal_models)
    budget_ok = all(
        per_ds_h0[(spec.name, m)] <= p18.max_allowed_per_human_rate(spec.test_end - spec.test_start)
        and per_ds_h1[(spec.name, m)] <= p18.max_allowed_per_human_rate(spec.test_end - spec.test_start)
        for spec in p18.DATASETS
        for m in p18.MODEL_NAMES
    )
    c0_ok = (
        max_causal_b <= p18.STATE_CAP_BYTES
        and budget_ok
        and all(
            per_ds_cost[(d, cand)] < per_ds_cost[(d, anc)]
            for d in p18.DATASET_NAMES
            for anc in ("never_abstain_argmax", "periodic_30_rr", "lin_multi_l2d_pi")
        )
    )

    c1_lin_m4 = pair_res[("gated_lin_multi_l2d", "macro4")]
    c1_lin_ds = [pair_res[("gated_lin_multi_l2d", d)][0] for d in p18.DATASET_NAMES]
    c1_nl_m4 = pair_res[("nl_multi_l2d_shared", "macro4")]
    c1_nl_ds = [pair_res[("nl_multi_l2d_shared", d)][0] for d in p18.DATASET_NAMES]
    c1_ok = (
        (c1_lin_m4[2] < 0.0)
        and (sum(1 for v in c1_lin_ds if v < 0.0) >= 3)
        and (max(c1_lin_ds) <= p18.C1_LIN_MAX_STREAM_REGRESSION)
        and (c1_nl_m4[2] < 0.0)
        and (max(c1_nl_ds) <= p18.C1_NL_MAX_STREAM_REGRESSION)
    )

    c2_e16_m4 = pair_res[("e016_naive_humans", "macro4")]
    c2_e16_ds = [pair_res[("e016_naive_humans", d)][0] for d in p18.DATASET_NAMES]
    c2_e17_m4 = pair_res[("e017_scalar_humans", "macro4")]
    c2_e17_ds = [pair_res[("e017_scalar_humans", d)][0] for d in p18.DATASET_NAMES]
    c2_def_m4 = pair_res[("gated_defer_only", "macro4")]
    c2_den_m4 = pair_res[("gated_denoise_only", "macro4")]
    c2_ok = (
        (c2_e16_m4[2] < 0.0)
        and (sum(1 for v in c2_e16_ds if v < 0.0) >= 3)
        and (c2_e17_m4[2] < 0.0)
        and (sum(1 for v in c2_e17_ds if v < 0.0) >= 3)
        and (c2_def_m4[2] < 0.0)
        and (c2_den_m4[2] < 0.0)
    )

    c3_st_m4 = pair_res[("gated_static_comp", "macro4")]
    c3_fc_m4 = pair_res[("gated_fixed_chow", "macro4")]
    c3_lcb_m4 = pair_res[("gated_no_lcb", "macro4")]
    comp_sep = macro_lew[cand] - macro_les[cand]
    rt_gain = macro_right[cand] - macro_right["e017_scalar_humans"]
    c3_ok = (
        (c3_st_m4[2] < 0.0)
        and (c3_fc_m4[2] < 0.0)
        and (macro_stv[cand] < macro_stv["gated_fixed_chow"])
        and (comp_sep >= p18.C3_MIN_COMP_SEPARATION)
        and (rt_gain >= p18.C3_MIN_ROUTING_GAIN_PP)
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
        f"C0 8KB cap ({max_causal_b}B), hard B_m=15% ({'OK' if budget_ok else 'FAIL'}) & 3 anchors (4 streams): "
        f"{'PASS' if c0_ok else 'FAIL'}"
    )
    lines.append(
        f"C1 vs gated_lin_multi_l2d & nl_multi_l2d_shared: "
        f"lin M4={c1_lin_m4[0]:+.5f}[hi={c1_lin_m4[2]:+.5f}] ({c1_lin_ds[0]:+.4f}/{c1_lin_ds[1]:+.4f}/{c1_lin_ds[2]:+.4f}/{c1_lin_ds[3]:+.4f}); "
        f"nl M4={c1_nl_m4[0]:+.5f}[hi={c1_nl_m4[2]:+.5f}] -> {'PASS' if c1_ok else 'FAIL'}"
    )
    lines.append(
        f"C2 Specialist Discovery & EM: vs E016={c2_e16_m4[0]:+.5f}[hi={c2_e16_m4[2]:+.5f}]; "
        f"vs E017_scalar={c2_e17_m4[0]:+.5f}[hi={c2_e17_m4[2]:+.5f}]; "
        f"vs defer_only={c2_def_m4[0]:+.5f}[hi={c2_def_m4[2]:+.5f}]; "
        f"vs denoise_only={c2_den_m4[0]:+.5f}[hi={c2_den_m4[2]:+.5f}] -> {'PASS' if c2_ok else 'FAIL'}"
    )
    lines.append(
        f"C3 Non-Stationary Swap, PI Dual & Routing: vs static={c3_st_m4[0]:+.5f}[hi={c3_st_m4[2]:+.5f}]; "
        f"vs fixed_chow={c3_fc_m4[0]:+.5f}[hi={c3_fc_m4[2]:+.5f}] (stv {100.0*macro_stv[cand]:.2f}% vs {100.0*macro_stv['gated_fixed_chow']:.2f}%); "
        f"late_sep={comp_sep:+.3f}; right_gain={rt_gain:+.1f}pp (audit vs no_lcb={c3_lcb_m4[0]:+.5f}[{c3_lcb_m4[1]:+.5f},{c3_lcb_m4[2]:+.5f}]) "
        f"-> {'PASS' if c3_ok else 'FAIL'}"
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


def run_benchmark(selection: dict[str, Any]) -> None:
    """Measure per-step CPU latency (us/step) on the 4 SANDBOX prefixes (18,910 steps total)."""
    sandboxes = {
        spec.name: get_e013_split(load_e013_dataset(spec.name), spec.name, "sandbox")
        for spec in p18.DATASETS
    }
    total_steps = sum(len(v) for v in sandboxes.values())
    print(f"E018 Per-Step Compute Benchmark (4 SANDBOX prefixes: {total_steps:,} steps, M=2 swap/1600st, B_m=15%, D=10)")
    for m_name in p18.MODEL_NAMES:
        peak_b = 0
        t0 = time.perf_counter()
        for spec in p18.DATASETS:
            m = build_e018_model(m_name, spec.name, spec.n_classes, spec.d_raw, selection)
            peak_b = max(peak_b, m.state_size_bytes())
            run_e018_stream_cost(m, sandboxes[spec.name], spec.name, "sandbox", spec.n_classes)
        dt = time.perf_counter() - t0
        us_per_step = (dt * 1e6) / total_steps
        print(f"  {m_name:24s} {us_per_step:6.1f} us/step  peak_B={peak_b:4d} B")


def main() -> None:
    parser = argparse.ArgumentParser(description="E018 8KB 4-domain heterogeneous multi-human specialist L2D runner")
    parser.add_argument("--out", type=Path, default=OUT, help="Output directory")
    parser.add_argument("--check", action="store_true", help="Read-only byte-for-byte verification of archived results")
    parser.add_argument("--bench", action="store_true", help="Run solo CPU latency benchmark on SANDBOX prefixes")
    parser.add_argument("--workers", type=int, default=_default_workers(), help="Parallel worker processes")
    args = parser.parse_args()

    if args.bench:
        sel_path = args.out / "selection.json"
        if not sel_path.exists():
            raise SystemExit(f"missing {sel_path} for --bench")
        run_benchmark(json.loads(sel_path.read_text(encoding="utf-8")))
        return

    datasets = {spec.name: load_e013_dataset(spec.name) for spec in p18.DATASETS}
    selection = select_e018_dev(datasets, workers=args.workers)
    rows = run_e018_test(datasets, selection, workers=args.workers)
    sel_txt = format_selection_json(selection)
    csv_txt = format_runs_csv(rows)
    # Build summary from CSV-parsed rows so CSV -> summary recomputation is 100% byte-for-byte exact!
    sum_txt, verdict_info = build_summary(parse_runs_csv(csv_txt), selection)

    if args.check:
        expected = {
            "selection.json": sel_txt,
            "runs.csv": csv_txt,
            "summary.txt": sum_txt,
        }
        for fname, text in expected.items():
            p = args.out / fname
            if not p.exists():
                raise SystemExit(f"E018 --check FAILED: missing {p}")
            actual = p.read_text(encoding="utf-8")
            if actual != text:
                raise SystemExit(f"E018 --check FAILED: {p} differs from recomputed output")
        print(f"E018 --check OK: all 3 archived files in {args.out} match byte-for-byte.")
        return

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "selection.json").write_text(sel_txt, encoding="utf-8")
    (args.out / "runs.csv").write_text(csv_txt, encoding="utf-8")
    (args.out / "summary.txt").write_text(sum_txt, encoding="utf-8")
    print(sum_txt, end="")
    print(f"\nSaved E018 results to {args.out} (verdict={verdict_info['verdict']}).")


if __name__ == "__main__":
    main()
