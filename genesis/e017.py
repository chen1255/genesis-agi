"""Reproducible E017 8 KB 4-Domain Fallible-Human Learning-to-Defer & EM Anti-Poisoning runner."""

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

from genesis import protocol17 as p17
from genesis.fallible_l2d import (
    DUAL_MODE_FIXED_CHOW,
    DUAL_MODE_NEVER,
    DUAL_MODE_PERIODIC,
    DUAL_MODE_PI,
    GatedL2D,
    SingleL2D,
    run_e017_blocks,
    run_e017_stream_cost,
)
from genesis.multiclass_bandit_dim import get_e013_split, load_e013_dataset

OUT = Path("results/e017")
CSV_FIELDS = (
    "dataset",
    "model",
    "block_id",
    "shift_type",
    "cost",
    "abstain_rate",
    "starved_rate",
    "hum_err_rate",
    "n_crit_tot",
    "n_crit_miss",
    "mll",
    "mean_eta",
    "mean_lam",
    "peak_B",
    "w_lin",
    "w_cont",
    "w_ent",
    "ops_total",
)

_POOL_DEV: dict[str, list[tuple[tuple[float, ...], int]]] = {}
_POOL_TEST: dict[str, list[tuple[tuple[float, ...], int]]] = {}


def _default_jobs() -> int:
    return max(1, min(4, os.cpu_count() or 1))


def _eval_lin_dev(cfg: tuple[float, float, float]) -> tuple[tuple[float, float, float], float]:
    lr, gamma, eta_i = cfg
    costs: list[float] = []
    for spec in p17.DATASETS:
        m = SingleL2D(spec.n_classes, spec.d_raw, use_nl=False, lr=lr, gamma=gamma, lam0=1.0, eta_i=eta_i)
        costs.append(run_e017_stream_cost(m, spec.name, "dev", _POOL_DEV[spec.name]))
    return cfg, mean(costs)


def _eval_gated_lin_dev(cfg: tuple[float, float, float]) -> tuple[tuple[float, float, float], float, dict[str, float]]:
    lr_l, g_lf, eta_i = cfg
    per_ds: dict[str, float] = {}
    for spec in p17.DATASETS:
        m = GatedL2D(
            spec.n_classes, spec.d_raw,
            lr_lin=lr_l, gamma_lf=g_lf, eta_i=eta_i,
            use_cont=False, use_ent=False,
        )
        per_ds[spec.name] = run_e017_stream_cost(m, spec.name, "dev", _POOL_DEV[spec.name])
    return cfg, mean(per_ds.values()), per_ds


def _eval_nl_dev(cfg: tuple[float, float, float]) -> tuple[tuple[float, float, float], float, dict[str, float]]:
    lr, lam0, eta_i = cfg
    per_ds: dict[str, float] = {}
    for spec in p17.DATASETS:
        m = SingleL2D(
            spec.n_classes, spec.d_raw,
            use_nl=True, lr=lr, gamma=p17.NL_L2D_GAMMA, lam0=lam0, dim_scaled=True, eta_i=eta_i,
        )
        per_ds[spec.name] = run_e017_stream_cost(m, spec.name, "dev", _POOL_DEV[spec.name])
    return cfg, mean(per_ds.values()), per_ds


def _eval_modrep_dev(cfg: tuple[float, float, float]) -> tuple[tuple[float, float, float], float, dict[str, float]]:
    lr_nl, lam0_nl, eta_i = cfg
    per_ds: dict[str, float] = {}
    for spec in p17.DATASETS:
        m = GatedL2D(spec.n_classes, spec.d_raw, lr_nl=lr_nl, lam0_nl=lam0_nl, eta_i=eta_i)
        per_ds[spec.name] = run_e017_stream_cost(m, spec.name, "dev", _POOL_DEV[spec.name])
    return cfg, mean(per_ds.values()), per_ds


def select_on_dev(
    datasets: dict[str, list[tuple[tuple[float, ...], int]]],
    jobs: int | None = None,
) -> dict[str, object]:
    """Symmetric 12-config DEV selection for all 4 tuned model families (macro-4 true cost)."""
    global _POOL_DEV
    _POOL_DEV = {name: get_e013_split(datasets[name], name, "dev") for name in p17.DATASET_NAMES}
    n_jobs = _default_jobs() if jobs is None else max(1, int(jobs))

    lin_cfgs = [
        (lr, g, e)
        for lr in p17.LIN_L2D_LR_GRID
        for g in p17.LIN_L2D_GAMMA_GRID
        for e in p17.LIN_L2D_ETA_GRID
    ]
    gl_cfgs = [
        (lr, g, e)
        for lr in p17.GATED_LIN_LR_GRID
        for g in p17.GATED_LIN_GAMMA_FAST_GRID
        for e in p17.GATED_LIN_ETA_GRID
    ]
    nl_cfgs = [
        (lr, lam, e)
        for lr in p17.NL_L2D_LR_GRID
        for lam in p17.NL_L2D_LAM0_GRID
        for e in p17.NL_L2D_ETA_GRID
    ]
    mr_cfgs = [
        (lr, lam, e)
        for lr in p17.MODREP_LR_NL_GRID
        for lam in p17.MODREP_LAM0_NL_GRID
        for e in p17.MODREP_ETA_GRID
    ]

    if n_jobs > 1:
        ctx = multiprocessing.get_context("fork")
        with ProcessPoolExecutor(max_workers=n_jobs, mp_context=ctx) as ex:
            lin_res = list(ex.map(_eval_lin_dev, lin_cfgs))
            gl_res = list(ex.map(_eval_gated_lin_dev, gl_cfgs))
            nl_res = list(ex.map(_eval_nl_dev, nl_cfgs))
            mr_res = list(ex.map(_eval_modrep_dev, mr_cfgs))
    else:
        lin_res = [_eval_lin_dev(c) for c in lin_cfgs]
        gl_res = [_eval_gated_lin_dev(c) for c in gl_cfgs]
        nl_res = [_eval_nl_dev(c) for c in nl_cfgs]
        mr_res = [_eval_modrep_dev(c) for c in mr_cfgs]

    best_lin = min(lin_res, key=lambda x: (x[1], x[0]))
    best_gl = min(gl_res, key=lambda x: (x[1], x[0]))
    best_nl_sh = min(nl_res, key=lambda x: (x[1], x[0]))
    best_nl_ps: dict[str, dict[str, object]] = {}
    for ds in p17.DATASET_NAMES:
        b = min(nl_res, key=lambda x: (x[2][ds], x[0]))
        best_nl_ps[ds] = {
            "lr": b[0][0],
            "lam0": b[0][1],
            "eta_i": b[0][2],
            "dev_cost": round(b[2][ds], 6),
        }
    best_mr = min(mr_res, key=lambda x: (x[1], x[0]))

    return {
        "protocol": "E017",
        "state_cap_bytes": p17.STATE_CAP_BYTES,
        "cost_review": p17.COST_REVIEW,
        "cost_routine": p17.COST_ROUTINE,
        "cost_critical": p17.COST_CRITICAL,
        "shift_period": p17.SHIFT_PERIOD,
        "eta_expert": p17.ETA_EXPERT,
        "eta_fatigued": p17.ETA_FATIGUED,
        "budget_b": p17.BUDGET_B,
        "token_init": p17.TOKEN_INIT,
        "token_cap": p17.TOKEN_CAP,
        "human_delay": p17.HUMAN_DELAY,
        "grid_sizes": {
            "lin_l2d": len(lin_cfgs),
            "gated_lin_l2d": len(gl_cfgs),
            "nl_l2d": len(nl_cfgs),
            "gated_l2d": len(mr_cfgs),
        },
        "lin_l2d_pi": {
            "lr": best_lin[0][0],
            "gamma": best_lin[0][1],
            "eta_i": best_lin[0][2],
            "dev_macro_cost": round(best_lin[1], 6),
        },
        "gated_lin_l2d_pi": {
            "lr_lin": best_gl[0][0],
            "gamma_lf": best_gl[0][1],
            "eta_i": best_gl[0][2],
            "dev_macro_cost": round(best_gl[1], 6),
            "dev_covtype_cost": round(best_gl[2]["covtype"], 6),
            "dev_rialto_cost": round(best_gl[2]["rialto"], 6),
            "dev_insects_cost": round(best_gl[2]["insects"], 6),
            "dev_gasdrift_cost": round(best_gl[2]["gasdrift"], 6),
        },
        "nl_l2d_shared": {
            "lr": best_nl_sh[0][0],
            "lam0": best_nl_sh[0][1],
            "eta_i": best_nl_sh[0][2],
            "dev_macro_cost": round(best_nl_sh[1], 6),
        },
        "nl_l2d_per_stream": best_nl_ps,
        "gated_l2d_pi": {
            "lr_nl": best_mr[0][0],
            "lam0_nl": best_mr[0][1],
            "eta_i": best_mr[0][2],
            "dev_macro_cost": round(best_mr[1], 6),
            "dev_covtype_cost": round(best_mr[2]["covtype"], 6),
            "dev_rialto_cost": round(best_mr[2]["rialto"], 6),
            "dev_insects_cost": round(best_mr[2]["insects"], 6),
            "dev_gasdrift_cost": round(best_mr[2]["gasdrift"], 6),
        },
    }


def _build_l2d_model(
    model_name: str,
    ds_name: str,
    selection: dict[str, object],
) -> SingleL2D | GatedL2D:
    spec = p17.DATASET_MAP[ds_name]
    c, d = spec.n_classes, spec.d_raw
    ld = selection["lin_l2d_pi"]
    gl = selection["gated_lin_l2d_pi"]
    nl_sh = selection["nl_l2d_shared"]
    nl_ps = selection["nl_l2d_per_stream"][ds_name]
    mr = selection["gated_l2d_pi"]
    lr_nl, lam0_nl, eta_i = float(mr["lr_nl"]), float(mr["lam0_nl"]), float(mr["eta_i"])

    if model_name == "never_abstain_argmax":
        return GatedL2D(
            c, d, lr_nl=lr_nl, lam0_nl=lam0_nl, eta_i=0.0,
            use_temp=False, risk_aware=False, use_defer_eta=False, use_denoise_em=False,
            dual_mode=DUAL_MODE_NEVER,
        )
    if model_name == "periodic_25_argmax":
        return GatedL2D(
            c, d, lr_nl=lr_nl, lam0_nl=lam0_nl, eta_i=0.0,
            use_temp=False, risk_aware=False, use_defer_eta=False, use_denoise_em=False,
            dual_mode=DUAL_MODE_PERIODIC,
        )
    if model_name == "lin_l2d_pi":
        return SingleL2D(
            c, d, use_nl=False, lr=float(ld["lr"]), gamma=float(ld["gamma"]), lam0=1.0, eta_i=float(ld["eta_i"])
        )
    if model_name == "gated_lin_l2d_pi":
        return GatedL2D(
            c, d, lr_lin=float(gl["lr_lin"]), gamma_lf=float(gl["gamma_lf"]), eta_i=float(gl["eta_i"]),
            use_cont=False, use_ent=False,
        )
    if model_name == "nl_l2d_shared":
        return SingleL2D(
            c, d, use_nl=True, lr=float(nl_sh["lr"]), gamma=p17.NL_L2D_GAMMA,
            lam0=float(nl_sh["lam0"]), dim_scaled=True, eta_i=float(nl_sh["eta_i"]),
        )
    if model_name == "nl_l2d_per_stream":
        return SingleL2D(
            c, d, use_nl=True, lr=float(nl_ps["lr"]), gamma=p17.NL_L2D_GAMMA,
            lam0=float(nl_ps["lam0"]), dim_scaled=True, eta_i=float(nl_ps["eta_i"]),
        )
    if model_name == "gated_off":
        return GatedL2D(c, d, lr_nl=lr_nl, lam0_nl=lam0_nl, eta_i=eta_i, gate_enabled=False)
    if model_name == "e016_naive_human":
        return GatedL2D(
            c, d, lr_nl=lr_nl, lam0_nl=lam0_nl, eta_i=eta_i,
            use_defer_eta=False, use_denoise_em=False, fixed_eta=0.0,
        )
    if model_name == "gated_defer_only":
        return GatedL2D(c, d, lr_nl=lr_nl, lam0_nl=lam0_nl, eta_i=eta_i, use_defer_eta=True, use_denoise_em=False)
    if model_name == "gated_denoise_only":
        return GatedL2D(c, d, lr_nl=lr_nl, lam0_nl=lam0_nl, eta_i=eta_i, use_defer_eta=False, use_denoise_em=True)
    if model_name == "gated_fixed_eta":
        return GatedL2D(c, d, lr_nl=lr_nl, lam0_nl=lam0_nl, eta_i=eta_i, fixed_eta=p17.ETA_MEAN)
    if model_name == "gated_fixed_chow":
        return GatedL2D(c, d, lr_nl=lr_nl, lam0_nl=lam0_nl, eta_i=0.0, dual_mode=DUAL_MODE_FIXED_CHOW)
    if model_name == "gated_uncal_l2d":
        return GatedL2D(c, d, lr_nl=lr_nl, lam0_nl=lam0_nl, eta_i=eta_i, use_temp=False)
    if model_name == "gated_nocont":
        return GatedL2D(c, d, lr_nl=lr_nl, lam0_nl=lam0_nl, eta_i=eta_i, use_cont=False)
    if model_name == "gated_noent":
        return GatedL2D(c, d, lr_nl=lr_nl, lam0_nl=lam0_nl, eta_i=eta_i, use_ent=False)
    if model_name == "gated_l2d_pi":
        return GatedL2D(c, d, lr_nl=lr_nl, lam0_nl=lam0_nl, eta_i=eta_i)
    if model_name == "oracle_clean_human":
        return GatedL2D(c, d, lr_nl=lr_nl, lam0_nl=lam0_nl, eta_i=eta_i, fixed_eta=0.0, clean_oracle=True)
    raise ValueError(f"unknown E017 model {model_name!r}")


def _eval_test_pair(
    task: tuple[str, str, dict[str, object], bool],
) -> list[dict[str, object]]:
    ds_name, model_name, selection, check_state = task
    spec = p17.DATASET_MAP[ds_name]
    model = _build_l2d_model(model_name, ds_name, selection)
    blks = run_e017_blocks(
        model,
        ds_name,
        "test",
        _POOL_TEST[ds_name],
        spec.block_size,
        check_state_every_step=check_state,
        clean_oracle=(model_name == "oracle_clean_human"),
    )
    out: list[dict[str, object]] = []
    for b in blks:
        rec = dict(b)
        rec["dataset"] = ds_name
        rec["model"] = model_name
        out.append(rec)
    return out


def evaluate_test(
    datasets: dict[str, list[tuple[tuple[float, ...], int]]],
    selection: dict[str, object],
    check_state_every_step: bool = True,
    jobs: int | None = None,
) -> list[dict[str, object]]:
    global _POOL_TEST
    _POOL_TEST = {name: get_e013_split(datasets[name], name, "test") for name in p17.DATASET_NAMES}
    n_jobs = _default_jobs() if jobs is None else max(1, int(jobs))
    tasks = [
        (ds, m, selection, check_state_every_step)
        for ds in p17.DATASET_NAMES
        for m in p17.MODEL_NAMES
    ]
    if n_jobs > 1:
        ctx = multiprocessing.get_context("fork")
        with ProcessPoolExecutor(max_workers=n_jobs, mp_context=ctx) as ex:
            chunks = list(ex.map(_eval_test_pair, tasks))
    else:
        chunks = [_eval_test_pair(t) for t in tasks]
    rows: list[dict[str, object]] = []
    for ch in chunks:
        rows.extend(ch)
    return rows


def format_runs_csv(rows: list[dict[str, object]]) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=CSV_FIELDS, lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow(
            {
                "dataset": r["dataset"],
                "model": r["model"],
                "block_id": int(r["block_id"]),
                "shift_type": int(r["shift_type"]),
                "cost": f"{float(r['cost']):.6f}",
                "abstain_rate": f"{float(r['abstain_rate']):.6f}",
                "starved_rate": f"{float(r['starved_rate']):.6f}",
                "hum_err_rate": f"{float(r['hum_err_rate']):.6f}",
                "n_crit_tot": int(r["n_crit_tot"]),
                "n_crit_miss": int(r["n_crit_miss"]),
                "mll": f"{float(r['mll']):.6f}",
                "mean_eta": f"{float(r['mean_eta']):.6f}",
                "mean_lam": f"{float(r['mean_lam']):.6f}",
                "peak_B": int(r["peak_B"]),
                "w_lin": f"{float(r['w_lin']):.6f}",
                "w_cont": f"{float(r['w_cont']):.6f}",
                "w_ent": f"{float(r['w_ent']):.6f}",
                "ops_total": int(r["ops_total"]),
            }
        )
    return buf.getvalue()


def paired_block_stats(a: list[float], b: list[float]) -> tuple[float, float, float, float, int, int, int]:
    """Paired stats for (a - b); NEGATIVE favors a (lower true cost)."""
    if len(a) != len(b) or len(a) < 2:
        raise ValueError("paired lists must share length >= 2")
    diffs = [x - y for x, y in zip(a, b)]
    mu = mean(diffs)
    se = stdev(diffs) / math.sqrt(len(diffs))
    lo = mu - p17.CI_Z * se
    hi = mu + p17.CI_Z * se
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
    for ds in p17.DATASET_NAMES:
        va = [float(r[metric]) for r in by_ds_model[(ds, model_a)]]
        vb = [float(r[metric]) for r in by_ds_model[(ds, model_b)]]
        mu, se, _, _, _, _, _ = paired_block_stats(va, vb)
        mus.append(mu)
        ses.append(se)
    m_mu = mean(mus)
    m_se = math.sqrt(sum(s * s for s in ses)) / len(ses)
    return m_mu, m_se, m_mu - p17.CI_Z * m_se, m_mu + p17.CI_Z * m_se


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
        "E017 Real-World 4-Domain 8 KB Fallible-Human Learning-to-Defer (eta: 2%<->50%) & EM Anti-Poisoning Summary"
    )
    lines.append("=" * 110)
    lines.append(
        "State Cap: 8192 B | Human Noise: eta in {2%,50%} /1600st (unobserved) | B=25%, D=10 | c_crit=5.0, c_rout=1.0, c_rev=0.15"
    )
    ld = selection["lin_l2d_pi"]
    gl = selection["gated_lin_l2d_pi"]
    nl = selection["nl_l2d_shared"]
    mr = selection["gated_l2d_pi"]
    lines.append(
        f"DEV lin_l2d_pi           : lr={ld['lr']} gamma={ld['gamma']} eta_i={ld['eta_i']} (macro4={ld['dev_macro_cost']:.5f})"
    )
    lines.append(
        f"DEV gated_lin_l2d_pi     : lr={gl['lr_lin']} g_f={gl['gamma_lf']} eta_i={gl['eta_i']} (macro4={gl['dev_macro_cost']:.5f})"
    )
    lines.append(
        f"DEV nl_l2d_shared        : lr={nl['lr']} lam0={nl['lam0']} eta_i={nl['eta_i']} (macro4={nl['dev_macro_cost']:.5f})"
    )
    lines.append(
        f"DEV gated_l2d_pi         : lr_nl={mr['lr_nl']} lam0={mr['lam0_nl']} eta_i={mr['eta_i']} (macro4={mr['dev_macro_cost']:.5f})"
    )

    per_ds_cost: dict[tuple[str, str], float] = {}
    per_ds_abst: dict[tuple[str, str], float] = {}
    per_ds_stv: dict[tuple[str, str], float] = {}
    per_ds_cm: dict[tuple[str, str], float] = {}
    per_ds_mll: dict[tuple[str, str], float] = {}
    per_ds_peak: dict[tuple[str, str], int] = {}
    per_ds_ops: dict[tuple[str, str], float] = {}
    per_ds_cexp: dict[tuple[str, str], float] = {}
    per_ds_cfat: dict[tuple[str, str], float] = {}
    per_ds_abe: dict[tuple[str, str], float] = {}
    per_ds_abf: dict[tuple[str, str], float] = {}
    per_ds_ee: dict[tuple[str, str], float] = {}
    per_ds_ef: dict[tuple[str, str], float] = {}

    for spec in p17.DATASETS:
        ds = spec.name
        n_test = spec.test_end - spec.test_start
        n_blk = n_test // spec.block_size
        lines.append("")
        lines.append(
            f"--- HELD-OUT TEST: {ds.upper()} ({n_blk}x{spec.block_size}={n_test} steps, "
            f"C={spec.n_classes}, d={spec.d_raw}, crit={{0,{spec.n_classes - 1}}}, eta 2%<->50%) ---"
        )
        lines.append(
            f"{'model':22s} {'cost':>8s} {'abE%':>5s} {'abF%':>5s} {'etaE':>5s} {'etaF':>5s} "
            f"{'stv%':>5s} {'cMiss%':>6s} {'peakB':>6s} {'w_L/w_C/w_E':>17s}"
        )
        for m in p17.MODEL_NAMES:
            blks = by_dm[(ds, m)]
            exp_b = [r for r in blks if int(r["shift_type"]) == 0]
            fat_b = [r for r in blks if int(r["shift_type"]) == 1]
            cost_m = mean(float(r["cost"]) for r in blks)
            abst_m = mean(float(r["abstain_rate"]) for r in blks)
            stv_m = mean(float(r["starved_rate"]) for r in blks)
            c_tot = sum(int(r["n_crit_tot"]) for r in blks)
            c_miss = sum(int(r["n_crit_miss"]) for r in blks)
            cm_m = (c_miss / c_tot) if c_tot > 0 else 0.0
            mll_m = mean(float(r["mll"]) for r in blks)
            peak_b = max(int(r["peak_B"]) for r in blks)
            wl = mean(float(r["w_lin"]) for r in blks)
            wc = mean(float(r["w_cont"]) for r in blks)
            we = mean(float(r["w_ent"]) for r in blks)
            ops_step = mean(int(r["ops_total"]) / spec.block_size for r in blks)

            ce = mean(float(r["cost"]) for r in exp_b)
            cf = mean(float(r["cost"]) for r in fat_b)
            abe = mean(float(r["abstain_rate"]) for r in exp_b)
            abf = mean(float(r["abstain_rate"]) for r in fat_b)
            ee = mean(float(r["mean_eta"]) for r in exp_b)
            ef = mean(float(r["mean_eta"]) for r in fat_b)

            per_ds_cost[(ds, m)] = cost_m
            per_ds_abst[(ds, m)] = abst_m
            per_ds_stv[(ds, m)] = stv_m
            per_ds_cm[(ds, m)] = cm_m
            per_ds_mll[(ds, m)] = mll_m
            per_ds_peak[(ds, m)] = peak_b
            per_ds_ops[(ds, m)] = ops_step
            per_ds_cexp[(ds, m)] = ce
            per_ds_cfat[(ds, m)] = cf
            per_ds_abe[(ds, m)] = abe
            per_ds_abf[(ds, m)] = abf
            per_ds_ee[(ds, m)] = ee
            per_ds_ef[(ds, m)] = ef

            lines.append(
                f"{m:22s} {cost_m:8.5f} {100.0 * abe:5.1f} {100.0 * abf:5.1f} {ee:5.2f} {ef:5.2f} "
                f"{100.0 * stv_m:5.1f} {100.0 * cm_m:6.2f} {peak_b:6d} {wl:5.2f}/{wc:5.2f}/{we:5.2f}"
            )

    lines.append("")
    lines.append("--- MACRO-4 AVERAGE ACROSS ALL 4 REAL PHYSICAL DOMAINS (covtype + rialto + insects + gasdrift) ---")
    lines.append(
        f"{'model':22s} {'macro4_cost':>11s} {'cExp':>6s} {'cFat':>6s} {'abE%':>5s} {'abF%':>5s} "
        f"{'etaE':>5s} {'etaF':>5s} {'stv%':>5s} {'cMiss%':>6s} {'max_B':>6s}"
    )
    macro_cost: dict[str, float] = {}
    macro_stv: dict[str, float] = {}
    macro_abe: dict[str, float] = {}
    macro_abf: dict[str, float] = {}
    macro_ee: dict[str, float] = {}
    macro_ef: dict[str, float] = {}
    for m in p17.MODEL_NAMES:
        mc = mean(per_ds_cost[(d, m)] for d in p17.DATASET_NAMES)
        ce = mean(per_ds_cexp[(d, m)] for d in p17.DATASET_NAMES)
        cf = mean(per_ds_cfat[(d, m)] for d in p17.DATASET_NAMES)
        abe = mean(per_ds_abe[(d, m)] for d in p17.DATASET_NAMES)
        abf = mean(per_ds_abf[(d, m)] for d in p17.DATASET_NAMES)
        ee = mean(per_ds_ee[(d, m)] for d in p17.DATASET_NAMES)
        ef = mean(per_ds_ef[(d, m)] for d in p17.DATASET_NAMES)
        ms = mean(per_ds_stv[(d, m)] for d in p17.DATASET_NAMES)
        mcm = mean(per_ds_cm[(d, m)] for d in p17.DATASET_NAMES)
        mp = max(per_ds_peak[(d, m)] for d in p17.DATASET_NAMES)
        macro_cost[m] = mc
        macro_stv[m] = ms
        macro_abe[m] = abe
        macro_abf[m] = abf
        macro_ee[m] = ee
        macro_ef[m] = ef
        lines.append(
            f"{m:22s} {mc:11.5f} {ce:6.3f} {cf:6.3f} {100.0 * abe:5.1f} {100.0 * abf:5.1f} "
            f"{ee:5.2f} {ef:5.2f} {100.0 * ms:5.1f} {100.0 * mcm:6.2f} {mp:6d}"
        )

    cand = "gated_l2d_pi"
    save_never = 100.0 * (macro_cost["never_abstain_argmax"] - macro_cost[cand]) / macro_cost["never_abstain_argmax"]
    save_per = 100.0 * (macro_cost["periodic_25_argmax"] - macro_cost[cand]) / macro_cost["periodic_25_argmax"]
    save_e16 = 100.0 * (macro_cost["e016_naive_human"] - macro_cost[cand]) / macro_cost["e016_naive_human"]
    lines.append("")
    lines.append(
        f"Fallible-Human L2D (2%<->50%) Savings: vs never_abstain={save_never:.2f}% | "
        f"vs periodic_25={save_per:.2f}% | vs E016 naive_human={save_e16:.2f}% | "
        f"tracked eta: Expert={macro_ee[cand]:.2f} vs Fatigued={macro_ef[cand]:.2f}"
    )

    lines.append("")
    lines.append("--- PAIRED BLOCK COMPARISONS (gated_l2d_pi - baseline; NEGATIVE dCost favors gated_l2d_pi) ---")
    cmp_targets = (
        "never_abstain_argmax",
        "periodic_25_argmax",
        "lin_l2d_pi",
        "gated_lin_l2d_pi",
        "nl_l2d_shared",
        "nl_l2d_per_stream",
        "e016_naive_human",
        "gated_defer_only",
        "gated_denoise_only",
        "gated_fixed_eta",
        "gated_fixed_chow",
        "gated_uncal_l2d",
        "gated_nocont",
        "gated_noent",
        "gated_off",
        "oracle_clean_human",
    )
    pair_res: dict[tuple[str, str], tuple[float, float, float]] = {}
    for target in cmp_targets:
        for ds in p17.DATASET_NAMES:
            va = [float(r["cost"]) for r in by_dm[(ds, cand)]]
            vb = [float(r["cost"]) for r in by_dm[(ds, target)]]
            mu, _se, lo, hi, w, t, l = paired_block_stats(va, vb)
            pair_res[(target, ds)] = (mu, lo, hi)
            lines.append(f"  vs {target:22s} [{ds:8s}] dCost={mu:+.5f} [{lo:+.5f},{hi:+.5f}] W/T/L={w:2d}/{t:2d}/{l:2d}")
        m_mu, _m_se, m_lo, m_hi = macro4_paired_stats(by_dm, cand, target)
        pair_res[(target, "macro4")] = (m_mu, m_lo, m_hi)
        lines.append(f"  vs {target:22s} [MACRO-4 ] dCost={m_mu:+.5f} [{m_lo:+.5f},{m_hi:+.5f}]")

    # Pre-registered C0-C4 evaluation
    causal_models = [m for m in p17.MODEL_NAMES if m != "oracle_clean_human"]
    max_causal_b = max(per_ds_peak[(d, m)] for d in p17.DATASET_NAMES for m in causal_models)
    budget_ok = all(
        per_ds_abst[(spec.name, m)] <= p17.max_allowed_abstain_rate(spec.test_end - spec.test_start)
        for spec in p17.DATASETS
        for m in p17.MODEL_NAMES
    )
    c0_ok = (
        max_causal_b <= p17.STATE_CAP_BYTES
        and budget_ok
        and all(
            per_ds_cost[(d, cand)] < per_ds_cost[(d, anc)]
            for d in p17.DATASET_NAMES
            for anc in ("never_abstain_argmax", "periodic_25_argmax", "lin_l2d_pi")
        )
    )

    c1_lin_m4 = pair_res[("gated_lin_l2d_pi", "macro4")]
    c1_lin_ds = [pair_res[("gated_lin_l2d_pi", d)][0] for d in p17.DATASET_NAMES]
    c1_nl_m4 = pair_res[("nl_l2d_shared", "macro4")]
    c1_nl_ds = [pair_res[("nl_l2d_shared", d)][0] for d in p17.DATASET_NAMES]
    c1_ok = (
        (c1_lin_m4[2] < 0.0)
        and (sum(1 for v in c1_lin_ds if v < 0.0) >= 3)
        and (max(c1_lin_ds) <= p17.C1_LIN_MAX_STREAM_REGRESSION)
        and (c1_nl_m4[2] < 0.0)
        and (max(c1_nl_ds) <= p17.C1_NL_MAX_STREAM_REGRESSION)
    )

    c2_e16_m4 = pair_res[("e016_naive_human", "macro4")]
    c2_e16_ds = [pair_res[("e016_naive_human", d)][0] for d in p17.DATASET_NAMES]
    c2_def_m4 = pair_res[("gated_defer_only", "macro4")]
    c2_den_m4 = pair_res[("gated_denoise_only", "macro4")]
    c2_ok = (
        (c2_e16_m4[2] < 0.0)
        and (sum(1 for v in c2_e16_ds if v < 0.0) >= 3)
        and (c2_def_m4[2] < 0.0)
        and (c2_den_m4[2] < 0.0)
    )

    c3_fc_m4 = pair_res[("gated_fixed_chow", "macro4")]
    c3_fe_m4 = pair_res[("gated_fixed_eta", "macro4")]
    eta_sep = macro_ef[cand] - macro_ee[cand]
    c3_ok = (
        (c3_fc_m4[2] < 0.0)
        and (macro_stv[cand] < macro_stv["gated_fixed_chow"])
        and (eta_sep >= p17.C3_MIN_ETA_SEPARATION)
        and (macro_abf[cand] < macro_abe[cand])
        and (c3_fe_m4[0] < 0.0)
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
        f"C0 8KB cap ({max_causal_b}B), hard B=25% ({'OK' if budget_ok else 'FAIL'}) & 3 anchors (4 streams): "
        f"{'PASS' if c0_ok else 'FAIL'}"
    )
    lines.append(
        f"C1 vs gated_lin_l2d_pi & nl_l2d_shared: "
        f"lin M4={c1_lin_m4[0]:+.5f}[hi={c1_lin_m4[2]:+.5f}] ({c1_lin_ds[0]:+.4f}/{c1_lin_ds[1]:+.4f}/{c1_lin_ds[2]:+.4f}/{c1_lin_ds[3]:+.4f}); "
        f"nl M4={c1_nl_m4[0]:+.5f}[hi={c1_nl_m4[2]:+.5f}] -> {'PASS' if c1_ok else 'FAIL'}"
    )
    lines.append(
        f"C2 Fallible L2D & EM Anti-Poisoning: vs E016 naive={c2_e16_m4[0]:+.5f}[hi={c2_e16_m4[2]:+.5f}]; "
        f"vs defer_only={c2_def_m4[0]:+.5f}[hi={c2_def_m4[2]:+.5f}]; "
        f"vs denoise_only={c2_den_m4[0]:+.5f}[hi={c2_den_m4[2]:+.5f}] -> {'PASS' if c2_ok else 'FAIL'}"
    )
    lines.append(
        f"C3 Online Shift Tracking & PI Dual: vs fixed_chow={c3_fc_m4[0]:+.5f}[hi={c3_fc_m4[2]:+.5f}] "
        f"(stv {100.0 * macro_stv[cand]:.2f}% vs {100.0 * macro_stv['gated_fixed_chow']:.2f}%); "
        f"eta_sep={eta_sep:+.3f} (ab {100.0 * macro_abe[cand]:.1f}%->{100.0 * macro_abf[cand]:.1f}%); "
        f"vs fixed_eta={c3_fe_m4[0]:+.5f}[{c3_fe_m4[1]:+.5f},{c3_fe_m4[2]:+.5f}] -> {'PASS' if c3_ok else 'FAIL'}"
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


def run_e017(
    out_dir: Path = OUT,
    check_only: bool = False,
    jobs: int | None = None,
) -> dict[str, object]:
    n_jobs = _default_jobs() if jobs is None else max(1, int(jobs))
    datasets = {name: load_e013_dataset(name) for name in p17.DATASET_NAMES}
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
                raise FileNotFoundError(f"missing archived E017 file: {p}")
            actual = p.read_text(encoding="utf-8")
            if actual != expected:
                raise AssertionError(
                    f"E017 --check mismatch in {p}: "
                    f"actual sha256={hashlib.sha256(actual.encode()).hexdigest()} != "
                    f"expected sha256={hashlib.sha256(expected.encode()).hexdigest()}"
                )
        print(f"E017 --check OK: all 3 archived files in {out_dir} match byte-for-byte.")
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
    sandboxes = {name: get_e013_split(load_e013_dataset(name), name, "sandbox") for name in p17.DATASET_NAMES}
    total_steps = sum(len(v) for v in sandboxes.values())
    print(f"E017 Per-Step Compute Benchmark (4 SANDBOX prefixes: {total_steps:,} steps, eta 2%<->50%, 5x crit, B=25%, D=10)")
    for mname in p17.MODEL_NAMES:
        t0 = time.perf_counter()
        max_b = 0
        for name in p17.DATASET_NAMES:
            model = _build_l2d_model(mname, name, selection)
            run_e017_stream_cost(
                model, name, "sandbox", sandboxes[name], clean_oracle=(mname == "oracle_clean_human")
            )
            max_b = max(max_b, model.state_size_bytes())
        dt = time.perf_counter() - t0
        us = (dt * 1e6) / total_steps
        print(f"  {mname:22s} {us:7.1f} us/step  peak_B={max_b:4d} B")


def main() -> None:
    ap = argparse.ArgumentParser(description="E017 8 KB fallible-human Learning-to-Defer & EM anti-poisoning runner.")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--check", action="store_true", help="Read-only reproducibility check against archived results/e017.")
    ap.add_argument("--bench", action="store_true", help="Benchmark per-step compute latency on SANDBOX prefixes.")
    ap.add_argument("--jobs", type=int, default=None, help="Worker processes (fork; bit-exact with --jobs 1).")
    args = ap.parse_args()
    if args.bench:
        run_benchmark(args.out)
    else:
        run_e017(out_dir=args.out, check_only=args.check, jobs=args.jobs)


if __name__ == "__main__":
    main()
