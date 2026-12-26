"""Reproducible E022 8 KB 4-Domain Exact Outlier-Robust Mixture Self-Auditing Tier-3 L2D runner."""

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

from genesis import protocol22 as p22
from genesis.multiclass_bandit_dim import get_e013_split, load_e013_dataset
from genesis.tier3_rob_l2d import (
    DUAL_MODE_FIXED_CHOW,
    DUAL_MODE_NEVER,
    DUAL_MODE_PERIODIC_RR,
    HP_MODE_COND_E021,
    HP_MODE_NONE,
    HP_MODE_UNCOND_E020,
    MON_MODE_E019_BMA,
    MON_MODE_E020_HP,
    MON_MODE_E022_ROB,
    MON_MODE_FLAT,
    MON_MODE_NAIVE,
    MON_MODE_SCALAR,
    MON_MODE_STATIC,
    GatedTier3RobL2D,
    SingleTier3RobL2D,
    run_e022_blocks,
    run_e022_stream_cost,
)

OUT = Path("results/e022")
HEADER = (
    "dataset block_id start_row end_row swapped late_half model cost "
    "def_h0_rate def_h1_rate def_h2_rate n_def_spec n_right_spec n_def_h2 "
    "n_hp_h01 n_hp_h2 starved_rate eta_spec_hat eta_weak_hat eta_chief_hat "
    "g_spec g_chief n_crit_tot n_crit_miss peak_B w_lin w_cont w_ent"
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


def build_e022_model(
    model_name: str,
    ds_name: str,
    n_classes: int,
    d_raw: int,
    selection: dict[str, Any],
) -> SingleTier3RobL2D | GatedTier3RobL2D:
    gm_cfg = selection["gated_tier3_rob_pi"]
    lr_nl = float(gm_cfg["lr_nl"])
    lam0_nl = float(gm_cfg["lam0_nl"])
    eta_i = float(gm_cfg["eta_i"])

    if model_name == "never_abstain_argmax":
        return GatedTier3RobL2D(
            n_classes, d_raw, dual_mode=DUAL_MODE_NEVER, risk_aware=False, use_temp=False,
            hp_mode=HP_MODE_NONE, lr_nl=lr_nl, lam0_nl=lam0_nl, eta_i=0.0,
        )
    if model_name == "periodic_25_rr":
        return GatedTier3RobL2D(
            n_classes, d_raw, dual_mode=DUAL_MODE_PERIODIC_RR, risk_aware=False, use_temp=False,
            hp_mode=HP_MODE_NONE, lr_nl=lr_nl, lam0_nl=lam0_nl, eta_i=0.0,
        )
    if model_name == "lin_tier3_rob_pi":
        lc = selection["lin_tier3_rob_pi"]
        return SingleTier3RobL2D(
            n_classes, d_raw, use_nl=False, lr=float(lc["lr"]), gamma=float(lc["gamma"]),
            lam0=1.0, dim_scaled=False, eta_i=float(lc["eta_i"]),
        )
    if model_name == "gated_lin_tier3_rob":
        gl = selection["gated_lin_tier3_rob"]
        return GatedTier3RobL2D(
            n_classes, d_raw, gate_enabled=True, use_cont=False, use_ent=False,
            lr_lin=float(gl["lr_lin"]), gamma_lf=float(gl["gamma_lf"]), eta_i=float(gl["eta_i"]),
        )
    if model_name == "nl_tier3_rob_shared":
        nc = selection["nl_tier3_rob_shared"]
        return SingleTier3RobL2D(
            n_classes, d_raw, use_nl=True, lr=float(nc["lr"]), gamma=p22.NL_L2D_GAMMA,
            lam0=float(nc["lam0"]), dim_scaled=True, eta_i=float(nc["eta_i"]),
        )
    if model_name == "nl_tier3_rob_per_stream":
        nc = selection["nl_tier3_rob_per_stream"][ds_name]
        return SingleTier3RobL2D(
            n_classes, d_raw, use_nl=True, lr=float(nc["lr"]), gamma=p22.NL_L2D_GAMMA,
            lam0=float(nc["lam0"]), dim_scaled=True, eta_i=float(nc["eta_i"]),
        )
    if model_name == "gated_off":
        return GatedTier3RobL2D(
            n_classes, d_raw, gate_enabled=False, lr_lin=p22.MB_LR_LIN_FAST,
            gamma_lf=p22.MB_GAMMA_LIN_FAST, eta_i=eta_i,
        )
    if model_name == "e016_naive_tier3":
        return GatedTier3RobL2D(
            n_classes, d_raw, mon_mode=MON_MODE_NAIVE, use_lcb=False,
            use_defer_eta=False, use_denoise_em=False,
            use_pcur_auditor=False, hp_mode=HP_MODE_NONE,
            lr_nl=lr_nl, lam0_nl=lam0_nl, eta_i=eta_i,
        )
    if model_name == "e017_scalar_tier3":
        return GatedTier3RobL2D(
            n_classes, d_raw, mon_mode=MON_MODE_SCALAR, use_lcb=False,
            use_pcur_auditor=False, hp_mode=HP_MODE_NONE,
            lr_nl=lr_nl, lam0_nl=lam0_nl, eta_i=eta_i,
        )
    if model_name == "e018_flat_tier3":
        return GatedTier3RobL2D(
            n_classes, d_raw, mon_mode=MON_MODE_FLAT, use_lcb=True,
            use_pcur_auditor=False, hp_mode=HP_MODE_NONE,
            lr_nl=lr_nl, lam0_nl=lam0_nl, eta_i=eta_i,
        )
    if model_name == "e019_bma_tier3":
        return GatedTier3RobL2D(
            n_classes, d_raw, mon_mode=MON_MODE_E019_BMA, use_lcb=True,
            use_pcur_auditor=False, hp_mode=HP_MODE_NONE,
            lr_nl=lr_nl, lam0_nl=lam0_nl, eta_i=eta_i,
        )
    if model_name == "e020_uncond_hp_tier3":
        return GatedTier3RobL2D(
            n_classes, d_raw, mon_mode=MON_MODE_E020_HP, use_lcb=True,
            use_pcur_auditor=True, hp_mode=HP_MODE_UNCOND_E020,
            lr_nl=lr_nl, lam0_nl=lam0_nl, eta_i=eta_i,
        )
    if model_name == "e021_cond_hp_tier3":
        return GatedTier3RobL2D(
            n_classes, d_raw, mon_mode=MON_MODE_E020_HP, use_lcb=True,
            use_pcur_auditor=True, hp_mode=HP_MODE_COND_E021,
            lr_nl=lr_nl, lam0_nl=lam0_nl, eta_i=eta_i,
        )
    if model_name == "gated_legacy_pa_nohp":
        return GatedTier3RobL2D(
            n_classes, d_raw, mon_mode=MON_MODE_E020_HP, use_lcb=True,
            use_pcur_auditor=True, hp_mode=HP_MODE_NONE,
            lr_nl=lr_nl, lam0_nl=lam0_nl, eta_i=eta_i,
        )
    if model_name == "gated_rob_uncond_hp":
        return GatedTier3RobL2D(
            n_classes, d_raw, mon_mode=MON_MODE_E022_ROB, use_lcb=True,
            use_pcur_auditor=True, hp_mode=HP_MODE_UNCOND_E020,
            lr_nl=lr_nl, lam0_nl=lam0_nl, eta_i=eta_i,
        )
    if model_name == "gated_static_comp":
        return GatedTier3RobL2D(
            n_classes, d_raw, mon_mode=MON_MODE_STATIC, use_lcb=False,
            use_pcur_auditor=True, hp_mode=HP_MODE_NONE,
            lr_nl=lr_nl, lam0_nl=lam0_nl, eta_i=eta_i,
        )
    if model_name == "gated_no_chief":
        return GatedTier3RobL2D(
            n_classes, d_raw, mon_mode=MON_MODE_E022_ROB, allow_chief=False,
            hp_mode=HP_MODE_NONE, lr_nl=lr_nl, lam0_nl=lam0_nl, eta_i=eta_i,
        )
    if model_name == "gated_defer_only":
        return GatedTier3RobL2D(
            n_classes, d_raw, mon_mode=MON_MODE_E022_ROB, use_lcb=True,
            use_defer_eta=True, use_denoise_em=False, hp_mode=HP_MODE_NONE,
            lr_nl=lr_nl, lam0_nl=lam0_nl, eta_i=eta_i,
        )
    if model_name == "gated_denoise_only":
        return GatedTier3RobL2D(
            n_classes, d_raw, mon_mode=MON_MODE_E022_ROB, use_lcb=False,
            use_defer_eta=False, use_denoise_em=True, hp_mode=HP_MODE_NONE,
            lr_nl=lr_nl, lam0_nl=lam0_nl, eta_i=eta_i,
        )
    if model_name == "gated_fixed_chow":
        return GatedTier3RobL2D(
            n_classes, d_raw, dual_mode=DUAL_MODE_FIXED_CHOW,
            mon_mode=MON_MODE_E022_ROB, hp_mode=HP_MODE_NONE,
            lr_nl=lr_nl, lam0_nl=lam0_nl, eta_i=0.0,
        )
    if model_name == "gated_nocont":
        return GatedTier3RobL2D(
            n_classes, d_raw, use_cont=False, use_ent=True,
            mon_mode=MON_MODE_E022_ROB, hp_mode=HP_MODE_NONE,
            lr_nl=lr_nl, lam0_nl=lam0_nl, eta_i=eta_i,
        )
    if model_name == "gated_noent":
        return GatedTier3RobL2D(
            n_classes, d_raw, use_cont=True, use_ent=False,
            mon_mode=MON_MODE_E022_ROB, hp_mode=HP_MODE_NONE,
            lr_nl=lr_nl, lam0_nl=lam0_nl, eta_i=eta_i,
        )
    if model_name == "gated_tier3_rob_pi":
        return GatedTier3RobL2D(
            n_classes, d_raw, mon_mode=MON_MODE_E022_ROB, hp_mode=HP_MODE_NONE,
            lr_nl=lr_nl, lam0_nl=lam0_nl, eta_i=eta_i,
        )
    if model_name == "oracle_tier3_router":
        return GatedTier3RobL2D(
            n_classes, d_raw, oracle_router=True, hp_mode=HP_MODE_NONE,
            lr_nl=lr_nl, lam0_nl=lam0_nl, eta_i=eta_i,
        )
    raise ValueError(f"unknown E022 model: {model_name}")


def _eval_dev_task(task: tuple[str, tuple[float, ...]]) -> tuple[str, tuple[float, ...], dict[str, float]]:
    family, params = task
    per_ds: dict[str, float] = {}
    for spec in p22.DATASETS:
        rows = _FORK_DEV_SPLITS[spec.name]
        if family == "lin":
            lr, gamma, eta_i = params
            m = SingleTier3RobL2D(
                spec.n_classes, spec.d_raw, use_nl=False, lr=lr, gamma=gamma,
                lam0=1.0, dim_scaled=False, eta_i=eta_i,
            )
        elif family == "gated_lin":
            lr_l, g_lf, eta_i = params
            m = GatedTier3RobL2D(
                spec.n_classes, spec.d_raw, gate_enabled=True, use_cont=False, use_ent=False,
                lr_lin=lr_l, gamma_lf=g_lf, eta_i=eta_i,
            )
        elif family == "nl":
            lr, lam0, eta_i = params
            m = SingleTier3RobL2D(
                spec.n_classes, spec.d_raw, use_nl=True, lr=lr, gamma=p22.NL_L2D_GAMMA,
                lam0=lam0, dim_scaled=True, eta_i=eta_i,
            )
        elif family == "gated":
            lr_nl, lam0_nl, eta_i = params
            m = GatedTier3RobL2D(
                spec.n_classes, spec.d_raw, lr_nl=lr_nl, lam0_nl=lam0_nl, eta_i=eta_i,
            )
        else:
            raise ValueError(f"unknown family: {family}")
        per_ds[spec.name] = run_e022_stream_cost(m, rows, spec.name, "dev", spec.n_classes)
    return family, params, per_ds


def select_e022_dev(
    datasets: dict[str, tuple[tuple[tuple[float, ...], int], ...]],
    workers: int = 1,
) -> dict[str, Any]:
    """One-shot symmetric 12-config DEV selection across all 4 tuned families."""
    global _FORK_DEV_SPLITS
    _FORK_DEV_SPLITS = {
        spec.name: get_e013_split(datasets[spec.name], spec.name, "dev")
        for spec in p22.DATASETS
    }

    tasks: list[tuple[str, tuple[float, ...]]] = []
    for lr in p22.LIN_LR_GRID:
        for gamma in p22.LIN_GAMMA_GRID:
            for eta_i in p22.LIN_ETA_GRID:
                tasks.append(("lin", (lr, gamma, eta_i)))
    for lr_l in p22.GATED_LIN_LR_GRID:
        for g_lf in p22.GATED_LIN_GAMMA_FAST_GRID:
            for eta_i in p22.GATED_LIN_ETA_GRID:
                tasks.append(("gated_lin", (lr_l, g_lf, eta_i)))
    for lr in p22.NL_LR_GRID:
        for lam0 in p22.NL_LAM0_GRID:
            for eta_i in p22.NL_ETA_GRID:
                tasks.append(("nl", (lr, lam0, eta_i)))
    for lr_nl in p22.MODREP_LR_NL_GRID:
        for lam0_nl in p22.MODREP_LAM0_NL_GRID:
            for eta_i in p22.MODREP_ETA_GRID:
                tasks.append(("gated", (lr_nl, lam0_nl, eta_i)))

    if workers > 1 and hasattr(os, "fork"):
        ctx = _get_pool_context()
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
            results = list(ex.map(_eval_dev_task, tasks))
    else:
        results = [_eval_dev_task(t) for t in tasks]

    by_fam: dict[str, list[tuple[tuple[float, ...], dict[str, float]]]] = {
        "lin": [],
        "gated_lin": [],
        "nl": [],
        "gated": [],
    }
    for fam, params, per_ds in results:
        by_fam[fam].append((params, per_ds))

    def _pick_best(
        entries: list[tuple[tuple[float, ...], dict[str, float]]],
    ) -> tuple[tuple[float, ...], dict[str, float], float]:
        best_p, best_d, best_m4 = entries[0][0], entries[0][1], mean(entries[0][1].values())
        for params, per_ds in entries[1:]:
            m4 = mean(per_ds.values())
            if m4 < best_m4 - 1e-12:
                best_p, best_d, best_m4 = params, per_ds, m4
        return best_p, best_d, best_m4

    lp, ld, lm4 = _pick_best(by_fam["lin"])
    glp, gld, glm4 = _pick_best(by_fam["gated_lin"])
    np_, nd, nm4 = _pick_best(by_fam["nl"])
    gp, gd, gm4 = _pick_best(by_fam["gated"])

    nl_per_stream: dict[str, dict[str, Any]] = {}
    for spec in p22.DATASETS:
        ds = spec.name
        bp, bc = by_fam["nl"][0][0], by_fam["nl"][0][1][ds]
        for params, per_ds in by_fam["nl"][1:]:
            if per_ds[ds] < bc - 1e-12:
                bp, bc = params, per_ds[ds]
        nl_per_stream[ds] = {
            "lr": bp[0],
            "lam0": bp[1],
            "eta_i": bp[2],
            "dev_cost": round(bc, 6),
        }

    return {
        "protocol": "E022",
        "state_cap_bytes": p22.STATE_CAP_BYTES,
        "m_humans": p22.M_HUMANS,
        "cost_review_by_human": list(p22.COST_REVIEW_BY_HUMAN),
        "budget_per_human": list(p22.BUDGET_PER_HUMAN),
        "shift_period": p22.SHIFT_PERIOD,
        "human_delay": p22.HUMAN_DELAY,
        "mon_eps_audit": p22.MON_EPS_AUDIT,
        "mon_aud_wpow": p22.MON_AUD_WPOW,
        "mon_aud_pfull": p22.MON_AUD_PFULL,
        "mon_lcb_c": p22.MON_LCB_C,
        "mon_kappa_0": p22.MON_KAPPA_0,
        "lin_tier3_rob_pi": {
            "lr": lp[0],
            "gamma": lp[1],
            "eta_i": lp[2],
            "dev_macro4_cost": round(lm4, 6),
            "dev_per_dataset": {k: round(v, 6) for k, v in ld.items()},
        },
        "gated_lin_tier3_rob": {
            "lr_lin": glp[0],
            "gamma_lf": glp[1],
            "eta_i": glp[2],
            "dev_macro4_cost": round(glm4, 6),
            "dev_per_dataset": {k: round(v, 6) for k, v in gld.items()},
        },
        "nl_tier3_rob_shared": {
            "lr": np_[0],
            "lam0": np_[1],
            "eta_i": np_[2],
            "dev_macro4_cost": round(nm4, 6),
            "dev_per_dataset": {k: round(v, 6) for k, v in nd.items()},
        },
        "nl_tier3_rob_per_stream": nl_per_stream,
        "gated_tier3_rob_pi": {
            "lr_nl": gp[0],
            "lam0_nl": gp[1],
            "eta_i": gp[2],
            "dev_macro4_cost": round(gm4, 6),
            "dev_per_dataset": {k: round(v, 6) for k, v in gd.items()},
        },
    }


def _eval_test_task(task: tuple[str, str]) -> list[dict[str, Any]]:
    ds_name, model_name = task
    spec = p22.DATASET_MAP[ds_name]
    rows = get_e013_split(_FORK_DATASETS[ds_name], ds_name, "test")
    model = build_e022_model(model_name, ds_name, spec.n_classes, spec.d_raw, _FORK_SELECTION)
    return run_e022_blocks(
        model, rows, ds_name, "test", spec.n_classes, spec.block_size, spec.test_start, model_name,
    )


def run_e022_test(
    datasets: dict[str, tuple[tuple[tuple[float, ...], int], ...]],
    selection: dict[str, Any],
    workers: int = 1,
) -> list[dict[str, Any]]:
    global _FORK_DATASETS, _FORK_SELECTION
    _FORK_DATASETS = datasets
    _FORK_SELECTION = selection

    tasks = [(spec.name, m) for spec in p22.DATASETS for m in p22.MODEL_NAMES]
    if workers > 1 and hasattr(os, "fork"):
        ctx = _get_pool_context()
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
            chunks = list(ex.map(_eval_test_task, tasks))
    else:
        chunks = [_eval_test_task(t) for t in tasks]

    out: list[dict[str, Any]] = []
    for ch in chunks:
        out.extend(ch)
    return out


def format_selection_json(selection: dict[str, Any]) -> str:
    return json.dumps(selection, indent=2, sort_keys=True) + "\n"


def format_runs_csv(rows: list[dict[str, Any]]) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(HEADER)
    for r in rows:
        w.writerow(
            [
                r["dataset"],
                r["block_id"],
                r["start_row"],
                r["end_row"],
                r["swapped"],
                r["late_half"],
                r["model"],
                f"{float(r['cost']):.8f}",
                f"{float(r['def_h0_rate']):.6f}",
                f"{float(r['def_h1_rate']):.6f}",
                f"{float(r['def_h2_rate']):.6f}",
                int(r["n_def_spec"]),
                int(r["n_right_spec"]),
                int(r["n_def_h2"]),
                int(r["n_hp_h01"]),
                int(r["n_hp_h2"]),
                f"{float(r['starved_rate']):.6f}",
                f"{float(r['eta_spec_hat']):.6f}",
                f"{float(r['eta_weak_hat']):.6f}",
                f"{float(r['eta_chief_hat']):.6f}",
                f"{float(r['g_spec']):.6f}",
                f"{float(r['g_chief']):.6f}",
                int(r["n_crit_tot"]),
                int(r["n_crit_miss"]),
                int(r["peak_B"]),
                f"{float(r['w_lin']):.6f}",
                f"{float(r['w_cont']):.6f}",
                f"{float(r['w_ent']):.6f}",
            ]
        )
    return buf.getvalue()


def parse_runs_csv(text: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for r in csv.DictReader(io.StringIO(text)):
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
                "def_h2_rate": float(r["def_h2_rate"]),
                "n_def_spec": int(r["n_def_spec"]),
                "n_right_spec": int(r["n_right_spec"]),
                "n_def_h2": int(r["n_def_h2"]),
                "n_hp_h01": int(r["n_hp_h01"]),
                "n_hp_h2": int(r["n_hp_h2"]),
                "starved_rate": float(r["starved_rate"]),
                "eta_spec_hat": float(r["eta_spec_hat"]),
                "eta_weak_hat": float(r["eta_weak_hat"]),
                "eta_chief_hat": float(r["eta_chief_hat"]),
                "g_spec": float(r["g_spec"]),
                "g_chief": float(r["g_chief"]),
                "n_crit_tot": int(r["n_crit_tot"]),
                "n_crit_miss": int(r["n_crit_miss"]),
                "peak_B": int(r["peak_B"]),
                "w_lin": float(r["w_lin"]),
                "w_cont": float(r["w_cont"]),
                "w_ent": float(r["w_ent"]),
            }
        )
    return rows


def paired_block_stats(a: list[float], b: list[float]) -> tuple[float, float, float, float, int, int, int]:
    """Paired block dCost = a - b (NEGATIVE favors a)."""
    diffs = [x - y for x, y in zip(a, b)]
    n = len(diffs)
    mu = mean(diffs)
    se = (stdev(diffs) / math.sqrt(n)) if n > 1 else 0.0
    lo = mu - p22.CI_Z * se
    hi = mu + p22.CI_Z * se
    wins = sum(1 for d in diffs if d < -1e-12)
    ties = sum(1 for d in diffs if abs(d) <= 1e-12)
    losses = sum(1 for d in diffs if d > 1e-12)
    return mu, se, lo, hi, wins, ties, losses


def macro4_paired_stats(
    by_dm: dict[tuple[str, str], list[dict[str, Any]]],
    cand: str,
    ref: str,
) -> tuple[float, float, float, float]:
    """Unweighted Macro-4 average of per-stream paired block mean differences & pooled SE."""
    mus: list[float] = []
    ses_sq: list[float] = []
    for ds in p22.DATASET_NAMES:
        va = [float(r["cost"]) for r in by_dm[(ds, cand)]]
        vb = [float(r["cost"]) for r in by_dm[(ds, ref)]]
        mu, se, _, _, _, _, _ = paired_block_stats(va, vb)
        mus.append(mu)
        ses_sq.append(se * se)
    m_mu = mean(mus)
    m_se = math.sqrt(sum(ses_sq)) / len(p22.DATASET_NAMES)
    return m_mu, m_se, m_mu - p22.CI_Z * m_se, m_mu + p22.CI_Z * m_se


def build_summary(rows: list[dict[str, Any]], selection: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    by_dm: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in rows:
        by_dm.setdefault((r["dataset"], r["model"]), []).append(r)
    for k in by_dm:
        by_dm[k].sort(key=lambda x: int(x["block_id"]))

    lines: list[str] = []
    lines.append(
        "E022 Summary — 8 KB 4-Domain Exact Outlier-Robust Mixture Self-Auditing for 3-Tier Human Teams"
    )
    lines.append(
        f"Team: M={p22.M_HUMANS} (H0/H1 c=0.15 B=10% swap/{p22.SHIFT_PERIOD}st; H2 Chief c=0.55 B=5% eta=2%) | "
        f"ExactRobMix eps_a={p22.MON_EPS_AUDIT:.2f} (0% HP, -3B) | D={p22.HUMAN_DELAY} | Cap={p22.STATE_CAP_BYTES} B"
    )
    lines.append("DEV selection (symmetric 12-config grids, Macro-4 mean total cost):")
    for fam in ("lin_tier3_rob_pi", "gated_lin_tier3_rob", "nl_tier3_rob_shared", "gated_tier3_rob_pi"):
        cfg = selection[fam]
        ks = ", ".join(f"{k}={v}" for k, v in sorted(cfg.items()) if k not in ("dev_per_dataset",))
        lines.append(f"  {fam:24s}: {ks}")

    per_ds_cost: dict[tuple[str, str], float] = {}
    per_ds_h0: dict[tuple[str, str], float] = {}
    per_ds_h1: dict[tuple[str, str], float] = {}
    per_ds_h2: dict[tuple[str, str], float] = {}
    per_ds_hp01: dict[tuple[str, str], float] = {}
    per_ds_hp2: dict[tuple[str, str], float] = {}
    per_ds_spec_rt: dict[tuple[str, str], float] = {}
    per_ds_all_rt: dict[tuple[str, str], float] = {}
    per_ds_stv: dict[tuple[str, str], float] = {}
    per_ds_cmiss: dict[tuple[str, str], float] = {}
    per_ds_l_es: dict[tuple[str, str], float] = {}
    per_ds_l_ew: dict[tuple[str, str], float] = {}
    per_ds_e_ch: dict[tuple[str, str], float] = {}
    per_ds_g_sp: dict[tuple[str, str], float] = {}
    per_ds_g_ch: dict[tuple[str, str], float] = {}
    per_ds_peak: dict[tuple[str, str], int] = {}
    per_ds_steps: dict[tuple[str, str], int] = {}

    for spec in p22.DATASETS:
        ds = spec.name
        crit_s = ",".join(str(k) for k in p22.critical_classes(spec.n_classes))
        n_b = len(by_dm[(ds, p22.MODEL_NAMES[0])])
        n_st = sum(int(r["end_row"]) - int(r["start_row"]) for r in by_dm[(ds, p22.MODEL_NAMES[0])])
        lines.append("")
        lines.append(
            f"--- HELD-OUT TEST: {ds.upper()} ({n_b}x{n_st // max(1, n_b)}="
            f"{n_st} steps, C={spec.n_classes}, d={spec.d_raw}, "
            f"crit={{{crit_s}}}, M=3 Tier-3 swap/{p22.SHIFT_PERIOD}st) ---"
        )
        lines.append(
            f"{'model':24s} {'cost':>8s} {'h01%':>5s} {'h2%':>4s} {'hp2%':>4s} {'spRt%':>5s} "
            f"{'lSp':>4s} {'lWk':>4s} {'h2η':>4s} {'g01':>4s} {'g2':>4s} {'stv%':>5s} {'cMiss%':>6s} {'peakB':>6s}"
        )
        for m in p22.MODEL_NAMES:
            rs = by_dm[(ds, m)]
            mc = mean(float(r["cost"]) for r in rs)
            h0 = mean(float(r["def_h0_rate"]) for r in rs)
            h1 = mean(float(r["def_h1_rate"]) for r in rs)
            h2 = mean(float(r["def_h2_rate"]) for r in rs)
            n_tot_m = sum(int(r["end_row"]) - int(r["start_row"]) for r in rs)
            hp01 = sum(int(r["n_hp_h01"]) for r in rs) / max(1, n_tot_m)
            hp2 = sum(int(r["n_hp_h2"]) for r in rs) / max(1, n_tot_m)
            tot_ds = sum(int(r["n_def_spec"]) for r in rs)
            tot_rs = sum(int(r["n_right_spec"]) for r in rs)
            tot_h2 = sum(int(r["n_def_h2"]) for r in rs)
            sp_rt = (100.0 * tot_rs / tot_ds) if tot_ds > 0 else 0.0
            all_d = tot_ds + tot_h2
            all_rt = (100.0 * (tot_rs + tot_h2) / all_d) if all_d > 0 else 0.0
            stv = mean(float(r["starved_rate"]) for r in rs)
            ct = sum(int(r["n_crit_tot"]) for r in rs)
            cm = sum(int(r["n_crit_miss"]) for r in rs)
            cm_r = (cm / ct) if ct > 0 else 0.0
            late_rs = [r for r in rs if int(r["late_half"]) == 1] or rs
            les = mean(float(r["eta_spec_hat"]) for r in late_rs)
            lew = mean(float(r["eta_weak_hat"]) for r in late_rs)
            ech = mean(float(r["eta_chief_hat"]) for r in late_rs)
            gsp = mean(float(r["g_spec"]) for r in late_rs)
            gch = mean(float(r["g_chief"]) for r in late_rs)
            pk = max(int(r["peak_B"]) for r in rs)

            per_ds_cost[(ds, m)] = mc
            per_ds_h0[(ds, m)] = h0
            per_ds_h1[(ds, m)] = h1
            per_ds_h2[(ds, m)] = h2
            per_ds_hp01[(ds, m)] = hp01
            per_ds_hp2[(ds, m)] = hp2
            per_ds_spec_rt[(ds, m)] = sp_rt
            per_ds_all_rt[(ds, m)] = all_rt
            per_ds_stv[(ds, m)] = stv
            per_ds_cmiss[(ds, m)] = cm_r
            per_ds_l_es[(ds, m)] = les
            per_ds_l_ew[(ds, m)] = lew
            per_ds_e_ch[(ds, m)] = ech
            per_ds_g_sp[(ds, m)] = gsp
            per_ds_g_ch[(ds, m)] = gch
            per_ds_peak[(ds, m)] = pk
            per_ds_steps[(ds, m)] = n_tot_m

            lines.append(
                f"{m:24s} {mc:8.5f} {100.0*(h0+h1):5.1f} {100.0*h2:4.1f} {100.0*hp2:4.2f} {sp_rt:5.1f} "
                f"{les:4.2f} {lew:4.2f} {ech:4.2f} {gsp:4.2f} {gch:4.2f} {100.0*stv:5.1f} {100.0*cm_r:6.2f} {pk:6d}"
            )

    lines.append("")
    lines.append("--- MACRO-4 AVERAGE ACROSS ALL 4 REAL PHYSICAL DOMAINS (covtype + rialto + insects + gasdrift) ---")
    lines.append(
        f"{'model':24s} {'macro4_cost':>11s} {'h01%':>5s} {'h2%':>4s} {'hp%':>5s} {'spRt%':>5s} {'rt%':>5s} "
        f"{'sep':>6s} {'gGap':>6s} {'h2η':>4s} {'stv%':>5s} {'cMiss%':>6s} {'max_B':>6s}"
    )
    macro_cost: dict[str, float] = {}
    macro_h2: dict[str, float] = {}
    macro_hp01: dict[str, float] = {}
    macro_hp2: dict[str, float] = {}
    macro_spec_rt: dict[str, float] = {}
    macro_all_rt: dict[str, float] = {}
    macro_stv: dict[str, float] = {}
    macro_les: dict[str, float] = {}
    macro_lew: dict[str, float] = {}
    macro_ech: dict[str, float] = {}
    macro_gsp: dict[str, float] = {}
    macro_gch: dict[str, float] = {}
    for m in p22.MODEL_NAMES:
        mc = mean(per_ds_cost[(d, m)] for d in p22.DATASET_NAMES)
        h01 = mean(per_ds_h0[(d, m)] + per_ds_h1[(d, m)] for d in p22.DATASET_NAMES)
        h2 = mean(per_ds_h2[(d, m)] for d in p22.DATASET_NAMES)
        hp01 = mean(per_ds_hp01[(d, m)] for d in p22.DATASET_NAMES)
        hp2 = mean(per_ds_hp2[(d, m)] for d in p22.DATASET_NAMES)
        srt = mean(per_ds_spec_rt[(d, m)] for d in p22.DATASET_NAMES)
        art = mean(per_ds_all_rt[(d, m)] for d in p22.DATASET_NAMES)
        les = mean(per_ds_l_es[(d, m)] for d in p22.DATASET_NAMES)
        lew = mean(per_ds_l_ew[(d, m)] for d in p22.DATASET_NAMES)
        ech = mean(per_ds_e_ch[(d, m)] for d in p22.DATASET_NAMES)
        gsp = mean(per_ds_g_sp[(d, m)] for d in p22.DATASET_NAMES)
        gch = mean(per_ds_g_ch[(d, m)] for d in p22.DATASET_NAMES)
        ms = mean(per_ds_stv[(d, m)] for d in p22.DATASET_NAMES)
        mcm = mean(per_ds_cmiss[(d, m)] for d in p22.DATASET_NAMES)
        mp = max(per_ds_peak[(d, m)] for d in p22.DATASET_NAMES)

        macro_cost[m] = mc
        macro_h2[m] = h2
        macro_hp01[m] = hp01
        macro_hp2[m] = hp2
        macro_spec_rt[m] = srt
        macro_all_rt[m] = art
        macro_stv[m] = ms
        macro_les[m] = les
        macro_lew[m] = lew
        macro_ech[m] = ech
        macro_gsp[m] = gsp
        macro_gch[m] = gch

        lines.append(
            f"{m:24s} {mc:11.5f} {100.0*h01:5.1f} {100.0*h2:4.1f} {100.0*(hp01+hp2):5.2f} {srt:5.1f} {art:5.1f} "
            f"{lew - les:+6.2f} {gch - gsp:+6.2f} {ech:4.2f} {100.0*ms:5.1f} {100.0*mcm:6.2f} {mp:6d}"
        )

    cand = "gated_tier3_rob_pi"
    save_never = 100.0 * (macro_cost["never_abstain_argmax"] - macro_cost[cand]) / macro_cost["never_abstain_argmax"]
    save_per = 100.0 * (macro_cost["periodic_25_rr"] - macro_cost[cand]) / macro_cost["periodic_25_rr"]
    save_e16 = 100.0 * (macro_cost["e016_naive_tier3"] - macro_cost[cand]) / macro_cost["e016_naive_tier3"]
    save_e17 = 100.0 * (macro_cost["e017_scalar_tier3"] - macro_cost[cand]) / macro_cost["e017_scalar_tier3"]
    save_e18 = 100.0 * (macro_cost["e018_flat_tier3"] - macro_cost[cand]) / macro_cost["e018_flat_tier3"]
    save_e19 = 100.0 * (macro_cost["e019_bma_tier3"] - macro_cost[cand]) / macro_cost["e019_bma_tier3"]
    save_e20 = 100.0 * (macro_cost["e020_uncond_hp_tier3"] - macro_cost[cand]) / macro_cost["e020_uncond_hp_tier3"]
    save_e21 = 100.0 * (macro_cost["e021_cond_hp_tier3"] - macro_cost[cand]) / macro_cost["e021_cond_hp_tier3"]
    lines.append("")
    lines.append(
        f"E022 ExactRobMix Savings: vs never={save_never:.2f}% | vs periodic_25_rr={save_per:.2f}% | "
        f"vs E016={save_e16:.2f}% | vs E017={save_e17:.2f}% | vs E018={save_e18:.2f}% | vs E019={save_e19:.2f}% | "
        f"vs E020={save_e20:.2f}% | vs E021={save_e21:.2f}% | HP tax: 0.00%"
    )

    lines.append("")
    lines.append("--- PAIRED BLOCK COMPARISONS (gated_tier3_rob_pi - baseline; NEGATIVE dCost favors gated_tier3_rob_pi) ---")
    cmp_targets = (
        "never_abstain_argmax",
        "periodic_25_rr",
        "lin_tier3_rob_pi",
        "gated_lin_tier3_rob",
        "nl_tier3_rob_shared",
        "nl_tier3_rob_per_stream",
        "e016_naive_tier3",
        "e017_scalar_tier3",
        "e018_flat_tier3",
        "e019_bma_tier3",
        "e020_uncond_hp_tier3",
        "e021_cond_hp_tier3",
        "gated_legacy_pa_nohp",
        "gated_rob_uncond_hp",
        "gated_static_comp",
        "gated_no_chief",
        "gated_defer_only",
        "gated_denoise_only",
        "gated_fixed_chow",
        "gated_nocont",
        "gated_noent",
        "gated_off",
        "oracle_tier3_router",
    )
    pair_res: dict[tuple[str, str], tuple[float, float, float]] = {}
    for target in cmp_targets:
        for ds in p22.DATASET_NAMES:
            va = [float(r["cost"]) for r in by_dm[(ds, cand)]]
            vb = [float(r["cost"]) for r in by_dm[(ds, target)]]
            mu, _se, lo, hi, w, t, l = paired_block_stats(va, vb)
            pair_res[(target, ds)] = (mu, lo, hi)
            lines.append(f"  vs {target:24s} [{ds:8s}] dCost={mu:+.5f} [{lo:+.5f},{hi:+.5f}] W/T/L={w:2d}/{t:2d}/{l:2d}")
        m_mu, _m_se, m_lo, m_hi = macro4_paired_stats(by_dm, cand, target)
        pair_res[(target, "macro4")] = (m_mu, m_lo, m_hi)
        lines.append(f"  vs {target:24s} [MACRO-4 ] dCost={m_mu:+.5f} [{m_lo:+.5f},{m_hi:+.5f}]")

    # Pre-registered C0-C4 evaluation (exact match to docs/E022-plan.md Section 4)
    causal_models = [m for m in p22.MODEL_NAMES if m != "oracle_tier3_router"]
    max_causal_b = max(per_ds_peak[(d, m)] for d in p22.DATASET_NAMES for m in causal_models)
    cand_peak_b = max(per_ds_peak[(d, cand)] for d in p22.DATASET_NAMES)
    budget_ok = all(
        per_ds_h0[(spec.name, m)] <= p22.max_allowed_per_human_rate(0, per_ds_steps[(spec.name, m)])
        and per_ds_h1[(spec.name, m)] <= p22.max_allowed_per_human_rate(1, per_ds_steps[(spec.name, m)])
        and per_ds_h2[(spec.name, m)] <= p22.max_allowed_per_human_rate(2, per_ds_steps[(spec.name, m)])
        for spec in p22.DATASETS
        for m in p22.MODEL_NAMES
    )
    lin_all_ds_ok = all(pair_res[("lin_tier3_rob_pi", d)][2] < 0.0 for d in p22.DATASET_NAMES)
    c0_ok = (
        max_causal_b <= p22.STATE_CAP_BYTES
        and budget_ok
        and lin_all_ds_ok
        and all(pair_res[(anc, "macro4")][2] < 0.0 for anc in ("never_abstain_argmax", "periodic_25_rr", "lin_tier3_rob_pi"))
    )

    c1_lin_m4 = pair_res[("gated_lin_tier3_rob", "macro4")]
    c1_lin_ds = [pair_res[("gated_lin_tier3_rob", d)][0] for d in p22.DATASET_NAMES]
    c1_nl_m4 = pair_res[("nl_tier3_rob_shared", "macro4")]
    c1_nl_ds = [pair_res[("nl_tier3_rob_shared", d)][0] for d in p22.DATASET_NAMES]
    c1_ok = (
        (c1_lin_m4[2] < 0.0)
        and (max(c1_lin_ds) <= p22.C1_LIN_MAX_STREAM_REGRESSION)
        and (c1_nl_m4[2] < 0.0)
        and (max(c1_nl_ds) <= p22.C1_NL_MAX_STREAM_REGRESSION)
    )

    c2_e16_m4 = pair_res[("e016_naive_tier3", "macro4")]
    c2_e17_m4 = pair_res[("e017_scalar_tier3", "macro4")]
    c2_e18_m4 = pair_res[("e018_flat_tier3", "macro4")]
    c2_e19_m4 = pair_res[("e019_bma_tier3", "macro4")]
    c2_nc_m4 = pair_res[("gated_no_chief", "macro4")]
    c2_def_m4 = pair_res[("gated_defer_only", "macro4")]
    c2_den_m4 = pair_res[("gated_denoise_only", "macro4")]
    c2_e20_m4 = pair_res[("e020_uncond_hp_tier3", "macro4")]
    c2_e21_m4 = pair_res[("e021_cond_hp_tier3", "macro4")]
    c2_leg_m4 = pair_res[("gated_legacy_pa_nohp", "macro4")]
    c2_rhp_m4 = pair_res[("gated_rob_uncond_hp", "macro4")]
    c2_ok = (
        (c2_e16_m4[2] < 0.0)
        and (c2_e17_m4[2] < 0.0)
        and (c2_e18_m4[2] < 0.0)
        and (c2_e19_m4[2] < 0.0)
        and (c2_nc_m4[2] < 0.0)
        and (c2_def_m4[2] < 0.0)
        and (c2_den_m4[2] < 0.0)
    )

    c3_st_m4 = pair_res[("gated_static_comp", "macro4")]
    c3_fc_m4 = pair_res[("gated_fixed_chow", "macro4")]
    chief_eta = macro_ech[cand]
    chief_util_pct = 100.0 * macro_h2[cand]
    comp_sep = macro_lew[cand] - macro_les[cand]
    gen_gap = macro_gch[cand] - macro_gsp[cand]
    sp_rt_gain = macro_spec_rt[cand] - macro_spec_rt["e017_scalar_tier3"]
    c3_ok = (
        (c3_st_m4[2] < 0.0)
        and (c3_fc_m4[2] < 0.0)
        and (chief_eta <= p22.C3_MAX_CHIEF_ETA_HAT)
        and (chief_util_pct >= p22.C3_MIN_CHIEF_UTIL_PCT)
        and (comp_sep >= p22.C3_MIN_COMP_SEPARATION)
        and (gen_gap >= p22.C3_MIN_GEN_SPEC_GAP)
        and (sp_rt_gain >= p22.C3_MIN_SPEC_ROUTING_GAIN_PP)
    )

    c4_nc_m4 = pair_res[("gated_nocont", "macro4")]
    c4_nc_cov = pair_res[("gated_nocont", "covtype")]
    c4_ne_m4 = pair_res[("gated_noent", "macro4")]
    c4_ne_ria = pair_res[("gated_noent", "rialto")]
    c4_ne_ins = pair_res[("gated_noent", "insects")][0]
    c4_ne_gas = pair_res[("gated_noent", "gasdrift")][0]
    c4_ok = (
        (c4_nc_m4[2] < 0.0)
        and (c4_nc_cov[0] < 0.0)
        and (c4_ne_m4[2] < 0.0)
        and (c4_ne_ria[0] < 0.0)
        and (c4_ne_ins <= 1e-5)
        and (c4_ne_gas <= 1e-5)
    )

    overall = "PASS" if (c0_ok and c1_ok and c2_ok and c3_ok and c4_ok) else "FAIL"

    lines.append("")
    lines.append("--- PRE-REGISTERED CRITERIA EVALUATION ---")
    lines.append(
        f"C0 8KB cap (cand={cand_peak_b}B, max_causal={max_causal_b}B), hard B=(10/10/5)% ({'OK' if budget_ok else 'FAIL'}) "
        f"& 3 anchors M4 CI<0 (lin 4/4={lin_all_ds_ok}): {'PASS' if c0_ok else 'FAIL'}"
    )
    lines.append(
        f"C1 vs gated_lin_tier3_rob & nl_tier3_rob_shared: "
        f"lin M4={c1_lin_m4[0]:+.5f}[hi={c1_lin_m4[2]:+.5f}] ({c1_lin_ds[0]:+.4f}/{c1_lin_ds[1]:+.4f}/{c1_lin_ds[2]:+.4f}/{c1_lin_ds[3]:+.4f}); "
        f"nl M4={c1_nl_m4[0]:+.5f}[hi={c1_nl_m4[2]:+.5f}] ({c1_nl_ds[0]:+.4f}/{c1_nl_ds[1]:+.4f}/{c1_nl_ds[2]:+.4f}/{c1_nl_ds[3]:+.4f}) -> {'PASS' if c1_ok else 'FAIL'}"
    )
    lines.append(
        f"C2 Multi-Gen Dominance (7 CIs<0): vs E016={c2_e16_m4[0]:+.5f}[hi={c2_e16_m4[2]:+.5f}]; "
        f"vs E017={c2_e17_m4[0]:+.5f}[hi={c2_e17_m4[2]:+.5f}]; "
        f"vs E018={c2_e18_m4[0]:+.5f}[hi={c2_e18_m4[2]:+.5f}]; "
        f"vs E019={c2_e19_m4[0]:+.5f}[hi={c2_e19_m4[2]:+.5f}]; "
        f"vs no_chief={c2_nc_m4[0]:+.5f}[hi={c2_nc_m4[2]:+.5f}]; "
        f"vs defer_only={c2_def_m4[0]:+.5f}[hi={c2_def_m4[2]:+.5f}]; "
        f"vs denoise_only={c2_den_m4[0]:+.5f}[hi={c2_den_m4[2]:+.5f}] "
        f"(diag vs E020={c2_e20_m4[0]:+.5f}[{c2_e20_m4[1]:+.5f},{c2_e20_m4[2]:+.5f}]; "
        f"vs E021={c2_e21_m4[0]:+.5f}[{c2_e21_m4[1]:+.5f},{c2_e21_m4[2]:+.5f}]; "
        f"vs legacy_pa={c2_leg_m4[0]:+.5f}[{c2_leg_m4[1]:+.5f},{c2_leg_m4[2]:+.5f}]; "
        f"vs rob_hp={c2_rhp_m4[0]:+.5f}[{c2_rhp_m4[1]:+.5f},{c2_rhp_m4[2]:+.5f}]) -> {'PASS' if c2_ok else 'FAIL'}"
    )
    lines.append(
        f"C3 Honeypot-Free De-Biased Chief, Dynamic Swap, BMA & PI Control: vs static={c3_st_m4[0]:+.5f}[hi={c3_st_m4[2]:+.5f}]; "
        f"vs fixed_chow={c3_fc_m4[0]:+.5f}[hi={c3_fc_m4[2]:+.5f}] (stv {100.0*macro_stv[cand]:.2f}% vs {100.0*macro_stv['gated_fixed_chow']:.2f}%); "
        f"h2_eta={chief_eta:.3f}<=0.15; h2_util={chief_util_pct:.2f}%>=2.5%; "
        f"late_sep={comp_sep:+.3f}; g_gap={gen_gap:+.3f}; spec_rt_gain={sp_rt_gain:+.1f}pp -> {'PASS' if c3_ok else 'FAIL'}"
    )
    lines.append(
        f"C4 Modular NL Ablations & Zero-ULP Continuous: "
        f"nocont M4={c4_nc_m4[0]:+.5f}[hi={c4_nc_m4[2]:+.5f}] cov={c4_nc_cov[0]:+.5f}; "
        f"noent M4={c4_ne_m4[0]:+.5f}[hi={c4_ne_m4[2]:+.5f}] ria={c4_ne_ria[0]:+.5f} "
        f"ins={c4_ne_ins:+.5f} gas={c4_ne_gas:+.5f} -> {'PASS' if c4_ok else 'FAIL'}"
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
        for spec in p22.DATASETS
    }
    total_steps = sum(len(v) for v in sandboxes.values())
    print(f"E022 Per-Step Compute Benchmark (4 SANDBOX prefixes: {total_steps:,} steps, M=3 ExactRobMix B=25%, D=10)")
    for m_name in p22.MODEL_NAMES:
        peak_b = 0
        t0 = time.perf_counter()
        for spec in p22.DATASETS:
            m = build_e022_model(m_name, spec.name, spec.n_classes, spec.d_raw, selection)
            peak_b = max(peak_b, m.state_size_bytes())
            run_e022_stream_cost(m, sandboxes[spec.name], spec.name, "sandbox", spec.n_classes)
        dt = time.perf_counter() - t0
        us_per_step = (dt * 1e6) / total_steps
        print(f"  {m_name:24s} {us_per_step:6.1f} us/step  peak_B={peak_b:4d} B")


def main() -> None:
    parser = argparse.ArgumentParser(description="E022 8KB 4-domain exact outlier-robust mixture Tier-3 L2D runner")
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

    datasets = {spec.name: load_e013_dataset(spec.name) for spec in p22.DATASETS}
    selection = select_e022_dev(datasets, workers=args.workers)
    rows = run_e022_test(datasets, selection, workers=args.workers)
    sel_txt = format_selection_json(selection)
    csv_txt = format_runs_csv(rows)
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
                raise SystemExit(f"E022 --check FAILED: missing {p}")
            actual = p.read_text(encoding="utf-8")
            if actual != text:
                raise SystemExit(f"E022 --check FAILED: {p} differs from recomputed output")
        print(f"E022 --check OK: all 3 archived files in {args.out} match byte-for-byte.")
        return

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "selection.json").write_text(sel_txt, encoding="utf-8")
    (args.out / "runs.csv").write_text(csv_txt, encoding="utf-8")
    (args.out / "summary.txt").write_text(sum_txt, encoding="utf-8")
    print(sum_txt, end="")
    print(f"\nSaved E022 results to {args.out} (verdict={verdict_info['verdict']}).")


if __name__ == "__main__":
    main()
