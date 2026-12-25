"""Reproducible E013 8 KB 4-Domain Real-World Multi-Class Contextual Bandit DEV selection, TEST evaluation, --check, and --bench."""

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

from genesis import protocol13 as p13
from genesis.multiclass_bandit_dim import (
    GatedModRepBanditDim,
    NonContextualBanditUCB13,
    SingleBanditSoftmaxDim,
    get_e013_split,
    load_e013_dataset,
    run_e013_blocks,
)

OUT = Path("results/e013")
HEADER = (
    "dataset block_id start_row end_row model reward regret mll brier peak_B "
    "w_lin w_cont w_ent eps_eff ph_act ops_total"
).split()

_FORK_DEV_SPLITS: dict[str, tuple[tuple[tuple[float, ...], int], ...]] = {}
_FORK_DATASETS: dict[str, tuple[tuple[tuple[float, ...], int], ...]] = {}
_FORK_SELECTION: dict[str, object] = {}


def _default_jobs() -> int:
    return max(1, min(4, os.cpu_count() or 1))


def _can_fork(jobs: int) -> bool:
    return jobs > 1 and ("fork" in multiprocessing.get_all_start_methods())


def _eval_dev_bandit(model, rows: tuple[tuple[tuple[float, ...], int], ...]) -> float:
    tot_rew = 0
    for x, y in rows:
        _arm, rew, _q = model.act_and_observe_bandit(x, y)
        tot_rew += rew
    return tot_rew / len(rows)


def _eval_dev_task(task: tuple[str, int, str, tuple[float, ...]]) -> tuple[str, int, str, float]:
    family, cfg_idx, ds_name, params = task
    spec = p13.DATASET_MAP[ds_name]
    c, d_raw = spec.n_classes, spec.d_raw
    rows = _FORK_DEV_SPLITS[ds_name]
    if family == "lin_eps":
        lr, gamma, eps = params
        model = SingleBanditSoftmaxDim(
            c, d_raw, use_nl=False, lr=lr, gamma=gamma, lam0=1.0, dim_scaled=False, c_ucb=0.0, eps=eps
        )
    elif family == "lin_ucb":
        lr, gamma, c_ucb = params
        model = SingleBanditSoftmaxDim(
            c, d_raw, use_nl=False, lr=lr, gamma=gamma, lam0=1.0, dim_scaled=False, c_ucb=c_ucb
        )
    elif family == "gated_lin":
        lr_l, g_lf, c_ucb, eps_drift = params
        model = GatedModRepBanditDim(
            c, d_raw, use_cont=False, use_ent=False,
            lr_lin=lr_l, gamma_lf=g_lf, c_ucb=c_ucb, eps_drift=eps_drift,
        )
    elif family == "nl_ucb":
        lr, lam0, c_ucb = params
        model = SingleBanditSoftmaxDim(
            c, d_raw, use_nl=True, lr=lr, gamma=p13.NL_UCB_GAMMA, lam0=lam0, dim_scaled=True, c_ucb=c_ucb
        )
    elif family == "gated_modrep":
        lr_nl, lam0_nl, c_ucb, eps_drift = params
        model = GatedModRepBanditDim(
            c, d_raw, lr_nl=lr_nl, lam0_nl=lam0_nl, c_ucb=c_ucb, eps_drift=eps_drift
        )
    else:
        raise ValueError(f"unknown DEV family: {family!r}")
    return family, cfg_idx, ds_name, _eval_dev_bandit(model, rows)


def _eval_test_task(task: tuple[str, str, bool]) -> tuple[str, str, list[dict[str, object]]]:
    ds, mname, check_state_every_step = task
    spec = p13.DATASET_MAP[ds]
    test_rows = get_e013_split(_FORK_DATASETS[ds], ds, "test")
    model = _build_bandit_model(mname, ds, _FORK_SELECTION)
    blks = run_e013_blocks(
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
    """Symmetric 12-config DEV selection across all 5 tuned contextual bandit families maximizing Macro-4 reward."""
    global _FORK_DEV_SPLITS
    dev_splits = {name: get_e013_split(datasets[name], name, "dev") for name in p13.DATASET_NAMES}
    _FORK_DEV_SPLITS = dev_splits

    eps_cfgs = [
        (lr, gamma, eps)
        for lr in p13.LIN_EPS_LR_GRID
        for gamma in p13.LIN_EPS_GAMMA_GRID
        for eps in p13.LIN_EPS_EPS_GRID
    ]
    lin_cfgs = [
        (lr, gamma, c_ucb)
        for lr in p13.LIN_UCB_LR_GRID
        for gamma in p13.LIN_UCB_GAMMA_GRID
        for c_ucb in p13.LIN_UCB_C_GRID
    ]
    gl_cfgs = [
        (lr_l, g_lf, c_ucb, eps_d)
        for lr_l in p13.GATED_LIN_LR_GRID
        for g_lf in p13.GATED_LIN_GAMMA_FAST_GRID
        for (c_ucb, eps_d) in p13.GATED_LIN_EXPLORE_GRID
    ]
    nl_cfgs = [
        (lr, lam0, c_ucb)
        for lr in p13.NL_UCB_LR_GRID
        for lam0 in p13.NL_UCB_LAM0_GRID
        for c_ucb in p13.NL_UCB_C_GRID
    ]
    mr_cfgs = [
        (lr_nl, lam0_nl, c_ucb, eps_d)
        for lr_nl in p13.MODREP_LR_NL_GRID
        for lam0_nl in p13.MODREP_LAM0_NL_GRID
        for (c_ucb, eps_d) in p13.MODREP_EXPLORE_GRID
    ]

    tasks: list[tuple[str, int, str, tuple[float, ...]]] = []
    for fam, cfgs in (
        ("gated_modrep", mr_cfgs),
        ("nl_ucb", nl_cfgs),
        ("gated_lin", gl_cfgs),
        ("lin_ucb", lin_cfgs),
        ("lin_eps", eps_cfgs),
    ):
        for ci, params in enumerate(cfgs):
            for ds_name in p13.DATASET_NAMES:
                tasks.append((fam, ci, ds_name, params))

    scores: dict[tuple[str, int, str], float] = {}
    if _can_fork(jobs):
        ctx = multiprocessing.get_context("fork")
        with ProcessPoolExecutor(max_workers=jobs, mp_context=ctx) as ex:
            for fam, ci, ds_name, rew in ex.map(_eval_dev_task, tasks):
                scores[(fam, ci, ds_name)] = rew
    else:
        for task in tasks:
            fam, ci, ds_name, rew = _eval_dev_task(task)
            scores[(fam, ci, ds_name)] = rew

    eps_grid = [
        {"lr": lr, "gamma": gamma, "eps": eps, "macro_rew": mean(scores[("lin_eps", ci, d)] for d in p13.DATASET_NAMES),
         **{d: scores[("lin_eps", ci, d)] for d in p13.DATASET_NAMES}}
        for ci, (lr, gamma, eps) in enumerate(eps_cfgs)
    ]
    best_eps = max(eps_grid, key=lambda r: (r["macro_rew"], -r["eps"], r["gamma"], -r["lr"]))

    lin_grid = [
        {"lr": lr, "gamma": gamma, "c_ucb": c_ucb, "macro_rew": mean(scores[("lin_ucb", ci, d)] for d in p13.DATASET_NAMES),
         **{d: scores[("lin_ucb", ci, d)] for d in p13.DATASET_NAMES}}
        for ci, (lr, gamma, c_ucb) in enumerate(lin_cfgs)
    ]
    best_lin = max(lin_grid, key=lambda r: (r["macro_rew"], -r["c_ucb"], r["gamma"], -r["lr"]))

    gl_grid = [
        {"lr_lin": lr_l, "gamma_lf": g_lf, "c_ucb": c_ucb, "eps_drift": eps_d,
         "macro_rew": mean(scores[("gated_lin", ci, d)] for d in p13.DATASET_NAMES),
         **{d: scores[("gated_lin", ci, d)] for d in p13.DATASET_NAMES}}
        for ci, (lr_l, g_lf, c_ucb, eps_d) in enumerate(gl_cfgs)
    ]
    best_gl = max(gl_grid, key=lambda r: (r["macro_rew"], -r["eps_drift"], -r["c_ucb"], r["gamma_lf"], -r["lr_lin"]))

    nl_grid = [
        {"lr": lr, "lam0": lam0, "c_ucb": c_ucb, "macro_rew": mean(scores[("nl_ucb", ci, d)] for d in p13.DATASET_NAMES),
         **{d: scores[("nl_ucb", ci, d)] for d in p13.DATASET_NAMES}}
        for ci, (lr, lam0, c_ucb) in enumerate(nl_cfgs)
    ]
    best_nl_sh = max(nl_grid, key=lambda r: (r["macro_rew"], r["lam0"], -r["c_ucb"], -r["lr"]))
    best_nl_ps = {
        name: max(nl_grid, key=lambda r: (r[name], r["lam0"], -r["c_ucb"], -r["lr"]))
        for name in p13.DATASET_NAMES
    }

    mr_grid = [
        {"lr_nl": lr_nl, "lam0_nl": lam0_nl, "c_ucb": c_ucb, "eps_drift": eps_d,
         "macro_rew": mean(scores[("gated_modrep", ci, d)] for d in p13.DATASET_NAMES),
         **{d: scores[("gated_modrep", ci, d)] for d in p13.DATASET_NAMES}}
        for ci, (lr_nl, lam0_nl, c_ucb, eps_d) in enumerate(mr_cfgs)
    ]
    best_mr = max(mr_grid, key=lambda r: (r["macro_rew"], r["lam0_nl"], -r["eps_drift"], -r["c_ucb"], -r["lr_nl"]))

    return {
        "protocol": "E013",
        "state_cap_bytes": p13.STATE_CAP_BYTES,
        "grid_sizes": {
            "lin_eps": len(eps_grid),
            "lin_ucb": len(lin_grid),
            "gated_lin": len(gl_grid),
            "nl_ucb": len(nl_grid),
            "gated_modrep": len(mr_grid),
        },
        "lin_eps_shared": {
            "lr": best_eps["lr"],
            "gamma": best_eps["gamma"],
            "eps": best_eps["eps"],
            "dev_macro_rew": round(float(best_eps["macro_rew"]), 6),
        },
        "lin_ucb_shared": {
            "lr": best_lin["lr"],
            "gamma": best_lin["gamma"],
            "c_ucb": best_lin["c_ucb"],
            "dev_macro_rew": round(float(best_lin["macro_rew"]), 6),
        },
        "gated_lin_bandit": {
            "lr_lin": best_gl["lr_lin"],
            "gamma_lf": best_gl["gamma_lf"],
            "c_ucb": best_gl["c_ucb"],
            "eps_drift": best_gl["eps_drift"],
            "dev_covtype_rew": round(float(best_gl["covtype"]), 6),
            "dev_rialto_rew": round(float(best_gl["rialto"]), 6),
            "dev_insects_rew": round(float(best_gl["insects"]), 6),
            "dev_gasdrift_rew": round(float(best_gl["gasdrift"]), 6),
            "dev_macro_rew": round(float(best_gl["macro_rew"]), 6),
        },
        "nl_ucb_shared": {
            "lr": best_nl_sh["lr"],
            "lam0": best_nl_sh["lam0"],
            "c_ucb": best_nl_sh["c_ucb"],
            "dev_macro_rew": round(float(best_nl_sh["macro_rew"]), 6),
        },
        "nl_ucb_per_stream": {
            name: {
                "lr": best_nl_ps[name]["lr"],
                "lam0": best_nl_ps[name]["lam0"],
                "c_ucb": best_nl_ps[name]["c_ucb"],
                "dev_rew": round(float(best_nl_ps[name][name]), 6),
            }
            for name in p13.DATASET_NAMES
        },
        "gated_modrep_dim": {
            "lr_nl": best_mr["lr_nl"],
            "lam0_nl": best_mr["lam0_nl"],
            "c_ucb": best_mr["c_ucb"],
            "eps_drift": best_mr["eps_drift"],
            "dev_covtype_rew": round(float(best_mr["covtype"]), 6),
            "dev_rialto_rew": round(float(best_mr["rialto"]), 6),
            "dev_insects_rew": round(float(best_mr["insects"]), 6),
            "dev_gasdrift_rew": round(float(best_mr["gasdrift"]), 6),
            "dev_macro_rew": round(float(best_mr["macro_rew"]), 6),
        },
    }


def _build_bandit_model(model_name: str, dataset_name: str, selection: dict[str, object]):
    spec = p13.DATASET_MAP[dataset_name]
    c, d_raw = spec.n_classes, spec.d_raw
    if model_name == "noncontextual_ucb":
        return NonContextualBanditUCB13(c, d_raw)
    if model_name == "lin_eps_shared":
        cfg = selection["lin_eps_shared"]
        return SingleBanditSoftmaxDim(
            c, d_raw, use_nl=False, lr=float(cfg["lr"]), gamma=float(cfg["gamma"]),
            lam0=1.0, dim_scaled=False, c_ucb=0.0, eps=float(cfg["eps"]),
        )
    if model_name == "lin_ucb_shared":
        cfg = selection["lin_ucb_shared"]
        return SingleBanditSoftmaxDim(
            c, d_raw, use_nl=False, lr=float(cfg["lr"]), gamma=float(cfg["gamma"]),
            lam0=1.0, dim_scaled=False, c_ucb=float(cfg["c_ucb"]),
        )
    if model_name == "gated_lin_bandit":
        cfg = selection["gated_lin_bandit"]
        return GatedModRepBanditDim(
            c, d_raw, use_cont=False, use_ent=False,
            lr_lin=float(cfg["lr_lin"]), gamma_lf=float(cfg["gamma_lf"]),
            c_ucb=float(cfg["c_ucb"]), eps_drift=float(cfg["eps_drift"]),
        )
    if model_name == "nl_ucb_shared":
        cfg = selection["nl_ucb_shared"]
        return SingleBanditSoftmaxDim(
            c, d_raw, use_nl=True, lr=float(cfg["lr"]), gamma=p13.NL_UCB_GAMMA,
            lam0=float(cfg["lam0"]), dim_scaled=True, c_ucb=float(cfg["c_ucb"]),
        )
    if model_name == "nl_ucb_per_stream":
        cfg = selection["nl_ucb_per_stream"][dataset_name]
        return SingleBanditSoftmaxDim(
            c, d_raw, use_nl=True, lr=float(cfg["lr"]), gamma=p13.NL_UCB_GAMMA,
            lam0=float(cfg["lam0"]), dim_scaled=True, c_ucb=float(cfg["c_ucb"]),
        )

    mr = selection["gated_modrep_dim"]
    kw = dict(
        lr_nl=float(mr["lr_nl"]),
        lam0_nl=float(mr["lam0_nl"]),
        c_ucb=float(mr["c_ucb"]),
        eps_drift=float(mr["eps_drift"]),
    )
    if model_name == "gated_off":
        return GatedModRepBanditDim(c, d_raw, gate_enabled=False, **kw)
    if model_name == "gated_greedy":
        return GatedModRepBanditDim(
            c, d_raw, lr_nl=float(mr["lr_nl"]), lam0_nl=float(mr["lam0_nl"]), c_ucb=0.0, eps_drift=0.0
        )
    if model_name == "gated_no_eps":
        return GatedModRepBanditDim(
            c, d_raw, lr_nl=float(mr["lr_nl"]), lam0_nl=float(mr["lam0_nl"]), c_ucb=float(mr["c_ucb"]), eps_drift=0.0
        )
    if model_name == "gated_int_sketch":
        return GatedModRepBanditDim(c, d_raw, use_cont=True, use_ent=True, univ_sketch=False, **kw)
    if model_name == "gated_nocont":
        return GatedModRepBanditDim(c, d_raw, use_cont=False, use_ent=True, univ_sketch=True, **kw)
    if model_name == "gated_noent":
        return GatedModRepBanditDim(c, d_raw, use_cont=True, use_ent=False, **kw)
    if model_name == "gated_modrep_dim":
        return GatedModRepBanditDim(c, d_raw, use_cont=True, use_ent=True, univ_sketch=True, **kw)
    if model_name == "full_feedback_modrep":
        return GatedModRepBanditDim(c, d_raw, use_cont=True, use_ent=True, univ_sketch=True, full_feedback=True, **kw)
    raise ValueError(f"unknown E013 model: {model_name!r}")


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
        for spec in p13.DATASETS
        for mname in p13.MODEL_NAMES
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
    for spec in p13.DATASETS:
        for mname in p13.MODEL_NAMES:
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
                f"{float(r['reward']):.8f}",
                f"{float(r['regret']):.8f}",
                f"{float(r['mll']):.8f}",
                f"{float(r['brier']):.8f}",
                int(r["peak_B"]),
                f"{float(r['w_lin']):.8f}",
                f"{float(r['w_cont']):.8f}",
                f"{float(r['w_ent']):.8f}",
                f"{float(r['eps_eff']):.8f}",
                f"{float(r['ph_act']):.8f}",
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
                "reward": float(r["reward"]),
                "regret": float(r["regret"]),
                "mll": float(r["mll"]),
                "brier": float(r["brier"]),
                "peak_B": int(r["peak_B"]),
                "w_lin": float(r["w_lin"]),
                "w_cont": float(r["w_cont"]),
                "w_ent": float(r["w_ent"]),
                "eps_eff": float(r["eps_eff"]),
                "ph_act": float(r["ph_act"]),
                "ops_total": int(r["ops_total"]),
            }
        )
    return rows


def paired_block_stats(
    vals_a: list[float],
    vals_b: list[float],
    higher_is_better: bool = True,
) -> tuple[float, float, float, float, int, int, int]:
    diffs = [a - b for a, b in zip(vals_a, vals_b)]
    mu = mean(diffs)
    se = stdev(diffs) / math.sqrt(len(diffs))
    lo = mu - p13.CI_Z * se
    hi = mu + p13.CI_Z * se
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
    lines.append("E013 Real-World 4-Domain 8 KB Multi-Class Contextual Bandit Summary (1-Bit Feedback)")
    lines.append("====================================================================================")
    lines.append(
        f"State Cap: {p13.STATE_CAP_BYTES} B | Streams: covtype(C=7) + rialto(C=10) + insects(C=6) + unseen GASDRIFT(C=6)"
    )
    ep = selection["lin_eps_shared"]
    lu = selection["lin_ucb_shared"]
    gl = selection["gated_lin_bandit"]
    nl = selection["nl_ucb_shared"]
    mr = selection["gated_modrep_dim"]
    lines.append(f"DEV lin_eps_shared       : lr={ep['lr']} gamma={ep['gamma']} eps={ep['eps']} (macro4={ep['dev_macro_rew']*100:.2f}%)")
    lines.append(f"DEV lin_ucb_shared       : lr={lu['lr']} gamma={lu['gamma']} c={lu['c_ucb']} (macro4={lu['dev_macro_rew']*100:.2f}%)")
    lines.append(
        f"DEV gated_lin_bandit     : lr={gl['lr_lin']} g_f={gl['gamma_lf']} c={gl['c_ucb']} eps_d={gl['eps_drift']} "
        f"(macro4={gl['dev_macro_rew']*100:.2f}%)"
    )
    lines.append(f"DEV nl_ucb_shared        : lr={nl['lr']} lam0={nl['lam0']} c={nl['c_ucb']} (macro4={nl['dev_macro_rew']*100:.2f}%)")
    lines.append(
        f"DEV gated_modrep_dim     : lr_nl={mr['lr_nl']} lam0={mr['lam0_nl']} c={mr['c_ucb']} eps_d={mr['eps_drift']} "
        f"(macro4={mr['dev_macro_rew']*100:.2f}%)"
    )
    lines.append("")

    agg_rew: dict[tuple[str, str], float] = {}
    agg_reg: dict[tuple[str, str], float] = {}
    agg_mll: dict[tuple[str, str], float] = {}
    agg_pk: dict[tuple[str, str], int] = {}
    agg_ops: dict[tuple[str, str], float] = {}

    for spec in p13.DATASETS:
        ds = spec.name
        n_steps = spec.test_blocks * spec.block_size
        lines.append(
            f"--- HELD-OUT TEST: {ds.upper()} ({spec.test_blocks}x{spec.block_size}={n_steps} steps, C={spec.n_classes}, d={spec.d_raw}, 1-bit feedback) ---"
        )
        lines.append(
            f"{'model':22s} {'reward(%)':>9s} {'regret':>8s} {'mLL':>8s} {'peakB':>6s} "
            f"{'eps%':>6s} {'ph%':>5s} {'w_L/w_C/w_E':>17s}"
        )
        for m in p13.MODEL_NAMES:
            blks = by_dm[(ds, m)]
            m_rw = mean(float(r["reward"]) for r in blks)
            m_rg = mean(float(r["regret"]) for r in blks)
            m_ll = mean(float(r["mll"]) for r in blks)
            pk = max(int(r["peak_B"]) for r in blks)
            ops = sum(int(r["ops_total"]) for r in blks) / n_steps
            wl = mean(float(r["w_lin"]) for r in blks)
            wc = mean(float(r["w_cont"]) for r in blks)
            we = mean(float(r["w_ent"]) for r in blks)
            ee = mean(float(r["eps_eff"]) for r in blks)
            pa = mean(float(r["ph_act"]) for r in blks)
            agg_rew[(ds, m)] = m_rw
            agg_reg[(ds, m)] = m_rg
            agg_mll[(ds, m)] = m_ll
            agg_pk[(ds, m)] = pk
            agg_ops[(ds, m)] = ops
            lines.append(
                f"{m:22s} {m_rw*100:9.3f} {m_rg:8.5f} {m_ll:8.5f} {pk:6d} "
                f"{ee*100:6.2f} {pa*100:5.1f} {wl:5.2f}/{wc:5.2f}/{we:5.2f}"
            )
        lines.append("")

    lines.append("--- MACRO-4 AVERAGE ACROSS ALL 4 REAL MULTI-CLASS DOMAINS (covtype + rialto + insects + gasdrift) ---")
    lines.append(f"{'model':22s} {'macro4_rew%':>11s} {'macro4_reg':>10s} {'macro4_mLL':>10s} {'max_B':>6s} {'avg_ops':>8s}")
    for m in p13.MODEL_NAMES:
        mrw = mean(agg_rew[(ds, m)] for ds in p13.DATASET_NAMES)
        mrg = mean(agg_reg[(ds, m)] for ds in p13.DATASET_NAMES)
        mll = mean(agg_mll[(ds, m)] for ds in p13.DATASET_NAMES)
        pk = max(agg_pk[(ds, m)] for ds in p13.DATASET_NAMES)
        ops = mean(agg_ops[(ds, m)] for ds in p13.DATASET_NAMES)
        lines.append(f"{m:22s} {mrw*100:11.3f} {mrg:10.5f} {mll:10.5f} {pk:6d} {ops:8.1f}")
    lines.append("")

    recs = {ds: agg_rew[(ds, "gated_modrep_dim")] / max(1e-9, agg_rew[(ds, "full_feedback_modrep")]) for ds in p13.DATASET_NAMES}
    lines.append(
        f"1-Bit Partial-Feedback Recovery vs Full-Label Ceiling: "
        f"covtype={recs['covtype']*100:.2f}% | rialto={recs['rialto']*100:.2f}% | "
        f"insects={recs['insects']*100:.2f}% | gasdrift={recs['gasdrift']*100:.2f}% | "
        f"macro4={mean(recs.values())*100:.2f}%"
    )
    lines.append("")

    lines.append("--- PAIRED BLOCK COMPARISONS (gated_modrep_dim - baseline; positive dRew favors gated_modrep_dim) ---")
    targets = (
        "noncontextual_ucb",
        "lin_eps_shared",
        "lin_ucb_shared",
        "gated_lin_bandit",
        "nl_ucb_shared",
        "nl_ucb_per_stream",
        "gated_greedy",
        "gated_no_eps",
        "gated_int_sketch",
        "gated_nocont",
        "gated_noent",
        "gated_off",
        "full_feedback_modrep",
    )
    p_rw: dict[tuple[str, str], tuple[float, float, float, float, int, int, int]] = {}
    p_m4: dict[str, tuple[float, float, float, float]] = {}
    for target in targets:
        for ds in p13.DATASET_NAMES:
            gm_r = [float(r["reward"]) for r in by_dm[(ds, "gated_modrep_dim")]]
            tg_r = [float(r["reward"]) for r in by_dm[(ds, target)]]
            st_r = paired_block_stats(gm_r, tg_r, higher_is_better=True)
            p_rw[(ds, target)] = st_r
            mu, _se, lo, hi, w, t, l = st_r
            lines.append(
                f"  vs {target:22s} [{ds:8s}] "
                f"dRew={mu*100:+7.3f}pp [{lo*100:+7.3f},{hi*100:+7.3f}] W/T/L={w:2d}/{t:2d}/{l:2d}"
            )
        mus = [p_rw[(ds, target)][0] for ds in p13.DATASET_NAMES]
        ses = [p_rw[(ds, target)][1] for ds in p13.DATASET_NAMES]
        mmu = mean(mus)
        mse = math.sqrt(sum(s * s for s in ses)) / len(ses)
        mlo = mmu - p13.CI_Z * mse
        mhi = mmu + p13.CI_Z * mse
        p_m4[target] = (mmu, mse, mlo, mhi)
        lines.append(f"  vs {target:22s} [MACRO-4 ] dRew={mmu*100:+7.3f}pp [{mlo*100:+7.3f},{mhi*100:+7.3f}]")
    lines.append("")

    # Pre-registered C0 + C1..C4 evaluation
    c0_ok = True
    c0_fails: list[str] = []
    for ds in p13.DATASET_NAMES:
        for m in p13.BANDIT_MODELS:
            if agg_pk[(ds, m)] > p13.STATE_CAP_BYTES:
                c0_ok = False
                c0_fails.append(f"{ds}:{m}:state")
        for anc in ("noncontextual_ucb", "lin_eps_shared", "lin_ucb_shared"):
            if not (agg_rew[(ds, "gated_modrep_dim")] > agg_rew[(ds, anc)]):
                c0_ok = False
                c0_fails.append(f"{ds}:{anc}")

    c1_m = p_m4["gated_lin_bandit"]
    c1_s = {ds: p_rw[(ds, "gated_lin_bandit")][0] for ds in p13.DATASET_NAMES}
    c1_pos = sum(1 for v in c1_s.values() if v > 0.0)
    c1_ok = (
        (c1_m[2] > 0.0)
        and (c1_pos >= 3)
        and (c1_s["gasdrift"] > 0.0)
        and all(v >= -p13.C1_MAX_STREAM_REGRESSION for v in c1_s.values())
    )

    c2_m = p_m4["nl_ucb_shared"]
    c2_s = {ds: p_rw[(ds, "nl_ucb_shared")][0] for ds in p13.DATASET_NAMES}
    c2_ok = (c2_m[2] > 0.0) and all(v >= -p13.C2_MAX_STREAM_REGRESSION for v in c2_s.values())

    c3_m = p_m4["gated_nocont"]
    c3_c = p_rw[("covtype", "gated_nocont")]
    c3_ok = (c3_m[2] > 0.0) and (c3_c[2] > 0.0)

    c4_m = p_m4["gated_noent"]
    c4_r = p_rw[("rialto", "gated_noent")]
    c4_ok = (c4_m[2] > 0.0) and (c4_r[0] > 0.0)

    verdict = "PASS" if (c0_ok and c1_ok and c2_ok and c3_ok and c4_ok) else "FAIL"

    lines.append("--- PRE-REGISTERED CRITERIA EVALUATION ---")
    lines.append(f"C0 Anchor & 8KB state sanity (4 streams): {'PASS' if c0_ok else 'FAIL (' + ','.join(c0_fails) + ')'}")
    lines.append(
        f"C1 vs gated_lin_bandit (macro4 lo>0, >=3/4>0, gas>0, min>=-0.5pp): "
        f"macro4={c1_m[0]*100:+.3f}pp [{c1_m[2]*100:+.3f},{c1_m[3]*100:+.3f}] "
        f"(cov={c1_s['covtype']*100:+.3f}, ria={c1_s['rialto']*100:+.3f}, ins={c1_s['insects']*100:+.3f}, gas={c1_s['gasdrift']*100:+.3f}) "
        f"-> {'PASS' if c1_ok else 'FAIL'}"
    )
    lines.append(
        f"C2 vs nl_ucb_shared (macro4 lo>0, each>=-1.0pp): "
        f"macro4={c2_m[0]*100:+.3f}pp [{c2_m[2]*100:+.3f},{c2_m[3]*100:+.3f}] "
        f"(cov={c2_s['covtype']*100:+.3f}, ria={c2_s['rialto']*100:+.3f}, ins={c2_s['insects']*100:+.3f}, gas={c2_s['gasdrift']*100:+.3f}) "
        f"-> {'PASS' if c2_ok else 'FAIL'}"
    )
    lines.append(
        f"C3 Quad+RFF12 vs gated_nocont (macro4 & covtype lo>0): "
        f"macro4={c3_m[0]*100:+.3f}pp [{c3_m[2]*100:+.3f},{c3_m[3]*100:+.3f}], "
        f"covtype={c3_c[0]*100:+.3f}pp [{c3_c[2]*100:+.3f},{c3_c[3]*100:+.3f}] -> {'PASS' if c3_ok else 'FAIL'}"
    )
    lines.append(
        f"C4 UniversalPosOnly vs gated_noent (macro4 lo>0 & rialto>0): "
        f"macro4={c4_m[0]*100:+.3f}pp [{c4_m[2]*100:+.3f},{c4_m[3]*100:+.3f}], "
        f"rialto={c4_r[0]*100:+.3f}pp [{c4_r[2]*100:+.3f},{c4_r[3]*100:+.3f}] -> {'PASS' if c4_ok else 'FAIL'}"
    )
    lines.append(f"OVERALL VERDICT: {verdict}")

    meta = {"c0_ok": c0_ok, "c1_ok": c1_ok, "c2_ok": c2_ok, "c3_ok": c3_ok, "c4_ok": c4_ok, "verdict": verdict}
    return "\n".join(lines) + "\n", meta


def run_benchmark(datasets: dict[str, tuple[tuple[tuple[float, ...], int], ...]], selection: dict[str, object]) -> None:
    print("E013 Per-Step Compute Benchmark (4 SANDBOX prefixes: 18,910 steps, C=7/10/6/6, 1-bit feedback)")
    sb = {name: get_e013_split(datasets[name], name, "sandbox") for name in p13.DATASET_NAMES}
    total_steps = sum(len(v) for v in sb.values())
    for mname in p13.MODEL_NAMES:
        t0 = time.perf_counter()
        peak_b = 0
        for name in p13.DATASET_NAMES:
            m = _build_bandit_model(mname, name, selection)
            _eval_dev_bandit(m, sb[name])
            peak_b = max(peak_b, len(m.dump_state()))
        dt = time.perf_counter() - t0
        print(f"  {mname:22s}  {dt * 1e6 / total_steps:6.1f} us/step  peak_B={peak_b:4d} B")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="E013 8KB 4-domain real-world multi-class contextual bandit experiment")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--bench", action="store_true")
    parser.add_argument("--jobs", type=int, default=_default_jobs())
    args = parser.parse_args(argv)
    if args.jobs < 1:
        raise SystemExit("--jobs must be >= 1")

    datasets = {name: load_e013_dataset(name) for name in p13.DATASET_NAMES}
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
                    f"E013 --check mismatch for {fpath}: "
                    f"{hashlib.sha256(disk.encode()).hexdigest()[:16]} != {hashlib.sha256(content.encode()).hexdigest()[:16]}"
                )
        print(f"E013 --check OK: all 3 archived files in {args.out} match byte-for-byte.")
        return 0

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "selection.json").write_text(sel_text, encoding="utf-8")
    (args.out / "runs.csv").write_text(csv_text, encoding="utf-8")
    (args.out / "summary.txt").write_text(sum_text, encoding="utf-8")
    print(sum_text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
