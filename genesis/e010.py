"""Reproducible E010 8 KB Real-World Multi-Class DEV selection, TEST evaluation, --check, and --bench."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import time
from operator import mul
from pathlib import Path
from statistics import mean, stdev

from genesis import protocol6 as p6
from genesis import protocol10 as p10
from genesis.multiclass_stream import (
    MultiClassGatedModRep,
    MultiClassMajorityModel,
    MultiClassOnlineJointNL,
    MultiClassPersistenceModel,
    SoftmaxDiagNewton,
    fit_batch_softmax,
    get_e010_split,
    load_e010_dataset,
    mc_brier,
    mc_logloss,
    run_e010_blocks,
    softmax_clip,
)

OUT = Path("results/e010")
HEADER = (
    "dataset block_id start_row end_row model acc logloss brier peak_B "
    "shadow_promos archives w_lin w_skills w_cont w_ent ops_total"
).split()


def _eval_dev_mc(model, rows: tuple[tuple[tuple[float, ...], int], ...], n_classes: int) -> tuple[float, float]:
    n = len(rows)
    cor = 0
    tot_ll = 0.0
    for x, y in rows:
        probs = model.predict_and_observe(x, y)
        if max(range(n_classes), key=lambda k: probs[k]) == y:
            cor += 1
        tot_ll += mc_logloss(probs, y)
    return cor / n, tot_ll / n


def select_on_dev(
    datasets: dict[str, tuple[tuple[tuple[float, ...], int], ...]],
) -> dict[str, object]:
    """Symmetric 12-config DEV selection across covtype (C=7) and rialto (C=10)."""
    dev_splits = {name: get_e010_split(datasets[name], name, "dev") for name in p10.DATASET_NAMES}

    # 1. online_linear_shared (12 configs)
    lin_grid: list[dict[str, object]] = []
    for lr in p10.LINEAR_LR_GRID:
        for gamma in p10.LINEAR_GAMMA_GRID:
            per = {}
            for name in p10.DATASET_NAMES:
                spec = p10.DATASET_MAP[name]
                _, ll = _eval_dev_mc(
                    SoftmaxDiagNewton(spec.n_classes, spec.d_raw, lr=lr, gamma=gamma),
                    dev_splits[name],
                    spec.n_classes,
                )
                per[name] = ll
            lin_grid.append({"lr": lr, "gamma": gamma, "macro_ll": 0.5 * (per["covtype"] + per["rialto"]), **per})
    best_lin = min(lin_grid, key=lambda r: (r["macro_ll"], r["lr"], -r["gamma"]))

    # 2. gated_linear (12 configs: multi-class linear fast/slow + CUSUM shadow + K=2 skills)
    gl_grid: list[dict[str, object]] = []
    for lr_l in p10.GATED_LIN_LR_GRID:
        for g_lf in p10.GATED_LIN_GAMMA_FAST_GRID:
            for g_ls in p10.GATED_LIN_GAMMA_SLOW_GRID:
                per = {}
                for name in p10.DATASET_NAMES:
                    spec = p10.DATASET_MAP[name]
                    _, ll = _eval_dev_mc(
                        MultiClassGatedModRep(
                            spec.n_classes,
                            spec.d_raw,
                            use_cont=False,
                            use_ent=False,
                            lr_lin=lr_l,
                            gamma_lf=g_lf,
                            gamma_ls=g_ls,
                        ),
                        dev_splits[name],
                        spec.n_classes,
                    )
                    per[name] = ll
                gl_grid.append(
                    {
                        "lr_lin": lr_l,
                        "gamma_lf": g_lf,
                        "gamma_ls": g_ls,
                        "macro_ll": 0.5 * (per["covtype"] + per["rialto"]),
                        **per,
                    }
                )
    best_gl = min(gl_grid, key=lambda r: (r["macro_ll"], -r["gamma_ls"], -r["gamma_lf"], r["lr_lin"]))

    # 3. online_nl_shared & online_nl_per_stream (12 configs)
    nl_grid: list[dict[str, object]] = []
    for lr in p10.ONLINE_NL_LR_GRID:
        for gamma in p10.ONLINE_NL_GAMMA_GRID:
            for lam in p10.ONLINE_NL_LAM_GRID:
                per = {}
                for name in p10.DATASET_NAMES:
                    spec = p10.DATASET_MAP[name]
                    _, ll = _eval_dev_mc(
                        MultiClassOnlineJointNL(spec.n_classes, spec.d_raw, lr=lr, gamma=gamma, lam_nl=lam),
                        dev_splits[name],
                        spec.n_classes,
                    )
                    per[name] = ll
                nl_grid.append(
                    {
                        "lr": lr,
                        "gamma": gamma,
                        "lam_nl": lam,
                        "macro_ll": 0.5 * (per["covtype"] + per["rialto"]),
                        **per,
                    }
                )
    best_nl_sh = min(nl_grid, key=lambda r: (r["macro_ll"], -r["lam_nl"], -r["gamma"], r["lr"]))
    best_nl_ps = {
        name: min(nl_grid, key=lambda r: (r[name], -r["lam_nl"], -r["gamma"], r["lr"]))
        for name in p10.DATASET_NAMES
    }

    # 4. gated_modrep (unified single config across both multi-class domains, 12 configs)
    mr_grid: list[dict[str, object]] = []
    for lr_nl in p10.MODREP_LR_NL_GRID:
        for g_cs in p10.MODREP_GAMMA_CS_GRID:
            for lam_nl in p10.MODREP_LAM_NL_GRID:
                per = {}
                for name in p10.DATASET_NAMES:
                    spec = p10.DATASET_MAP[name]
                    _, ll = _eval_dev_mc(
                        MultiClassGatedModRep(
                            spec.n_classes,
                            spec.d_raw,
                            lr_nl=lr_nl,
                            gamma_cs=g_cs,
                            lam_nl=lam_nl,
                        ),
                        dev_splits[name],
                        spec.n_classes,
                    )
                    per[name] = ll
                mr_grid.append(
                    {
                        "lr_nl": lr_nl,
                        "gamma_cs": g_cs,
                        "lam_nl": lam_nl,
                        "macro_ll": 0.5 * (per["covtype"] + per["rialto"]),
                        **per,
                    }
                )
    best_mr = min(mr_grid, key=lambda r: (r["macro_ll"], -r["lam_nl"], -r["gamma_cs"], r["lr_nl"]))

    return {
        "protocol": "E010",
        "state_cap_bytes": p10.STATE_CAP_BYTES,
        "grid_sizes": {
            "online_linear": len(lin_grid),
            "gated_linear": len(gl_grid),
            "online_nl": len(nl_grid),
            "gated_modrep": len(mr_grid),
        },
        "online_linear_shared": {
            "lr": best_lin["lr"],
            "gamma": best_lin["gamma"],
            "dev_macro_ll": round(float(best_lin["macro_ll"]), 6),
        },
        "gated_linear": {
            "lr_lin": best_gl["lr_lin"],
            "gamma_lf": best_gl["gamma_lf"],
            "gamma_ls": best_gl["gamma_ls"],
            "dev_covtype_ll": round(float(best_gl["covtype"]), 6),
            "dev_rialto_ll": round(float(best_gl["rialto"]), 6),
            "dev_macro_ll": round(float(best_gl["macro_ll"]), 6),
        },
        "online_nl_shared": {
            "lr": best_nl_sh["lr"],
            "gamma": best_nl_sh["gamma"],
            "lam_nl": best_nl_sh["lam_nl"],
            "dev_macro_ll": round(float(best_nl_sh["macro_ll"]), 6),
        },
        "online_nl_per_stream": {
            name: {
                "lr": best_nl_ps[name]["lr"],
                "gamma": best_nl_ps[name]["gamma"],
                "lam_nl": best_nl_ps[name]["lam_nl"],
                "dev_ll": round(float(best_nl_ps[name][name]), 6),
            }
            for name in p10.DATASET_NAMES
        },
        "gated_modrep": {
            "lr_nl": best_mr["lr_nl"],
            "gamma_cs": best_mr["gamma_cs"],
            "lam_nl": best_mr["lam_nl"],
            "dev_covtype_ll": round(float(best_mr["covtype"]), 6),
            "dev_rialto_ll": round(float(best_mr["rialto"]), 6),
            "dev_macro_ll": round(float(best_mr["macro_ll"]), 6),
        },
    }


def _build_online_model(model_name: str, dataset_name: str, selection: dict[str, object]):
    spec = p10.DATASET_MAP[dataset_name]
    c, d_raw = spec.n_classes, spec.d_raw
    if model_name == "majority":
        return MultiClassMajorityModel(c, d_raw)
    if model_name == "persistence":
        return MultiClassPersistenceModel(c, d_raw)
    if model_name == "online_linear_shared":
        cfg = selection["online_linear_shared"]
        return SoftmaxDiagNewton(c, d_raw, lr=float(cfg["lr"]), gamma=float(cfg["gamma"]))
    if model_name == "gated_linear":
        cfg = selection["gated_linear"]
        return MultiClassGatedModRep(
            c,
            d_raw,
            use_cont=False,
            use_ent=False,
            lr_lin=float(cfg["lr_lin"]),
            gamma_lf=float(cfg["gamma_lf"]),
            gamma_ls=float(cfg["gamma_ls"]),
        )
    if model_name == "online_nl_shared":
        cfg = selection["online_nl_shared"]
        return MultiClassOnlineJointNL(c, d_raw, lr=float(cfg["lr"]), gamma=float(cfg["gamma"]), lam_nl=float(cfg["lam_nl"]))
    if model_name == "online_nl_per_stream":
        cfg = selection["online_nl_per_stream"][dataset_name]
        return MultiClassOnlineJointNL(c, d_raw, lr=float(cfg["lr"]), gamma=float(cfg["gamma"]), lam_nl=float(cfg["lam_nl"]))

    mr = selection["gated_modrep"]
    kw = dict(lr_nl=float(mr["lr_nl"]), gamma_cs=float(mr["gamma_cs"]), lam_nl=float(mr["lam_nl"]))
    if model_name == "gated_off":
        return MultiClassGatedModRep(c, d_raw, gate_enabled=False, **kw)
    if model_name == "gated_nocont":
        return MultiClassGatedModRep(c, d_raw, use_cont=False, use_ent=True, **kw)
    if model_name == "gated_noent":
        return MultiClassGatedModRep(c, d_raw, use_cont=True, use_ent=False, **kw)
    if model_name == "gated_nosk":
        return MultiClassGatedModRep(c, d_raw, use_cont=True, use_ent=True, max_skills=0, **kw)
    if model_name == "gated_modrep":
        return MultiClassGatedModRep(c, d_raw, use_cont=True, use_ent=True, max_skills=p10.MC_MAX_SKILLS, **kw)
    raise ValueError(f"unknown E010 model: {model_name!r}")


def _eval_oracle_linear_block(
    dataset_name: str,
    rows: tuple[tuple[tuple[float, ...], int], ...],
    start_row_offset: int,
    block_size: int,
) -> list[dict[str, object]]:
    spec = p10.DATASET_MAP[dataset_name]
    c, d = spec.n_classes, spec.d_raw
    n_blks = len(rows) // block_size
    out: list[dict[str, object]] = []
    for bi in range(n_blks):
        b_start = bi * block_size
        b_end = b_start + block_size
        blk = rows[b_start:b_end]
        mu = [sum(r[0][j] for r in blk) / block_size for j in range(d)]
        sd = [math.sqrt(sum((r[0][j] - mu[j]) ** 2 for r in blk) / block_size + p6.NORM_VAR_EPS) for j in range(d)]
        phis = [
            [1.0] + [max(-p6.CLIP_Z, min(p6.CLIP_Z, (r[0][j] - mu[j]) / sd[j])) for j in range(d)]
            for r in blk
        ]
        ys = [r[1] for r in blk]
        W_opt = fit_batch_softmax(phis, ys, c, l2=p10.ORACLE_BLOCK_L2, iters=p10.ORACLE_BLOCK_ITERS)
        correct = 0
        tot_ll = 0.0
        tot_brier = 0.0
        for phi, y in zip(phis, ys):
            probs = softmax_clip([sum(map(mul, wk, phi)) for wk in W_opt])
            if max(range(c), key=lambda k: probs[k]) == y:
                correct += 1
            tot_ll += mc_logloss(probs, y)
            tot_brier += mc_brier(probs, y)
        out.append(
            {
                "dataset": dataset_name,
                "block_id": bi,
                "start_row": start_row_offset + b_start,
                "end_row": start_row_offset + b_end,
                "model": "oracle_linear_block",
                "acc": correct / block_size,
                "logloss": tot_ll / block_size,
                "brier": tot_brier / block_size,
                "peak_B": 0,
                "shadow_promos": 0,
                "archives": 0,
                "w_lin": 1.0,
                "w_skills": 0.0,
                "w_cont": 0.0,
                "w_ent": 0.0,
                "ops_total": 0,
            }
        )
    return out


def evaluate_test(
    datasets: dict[str, tuple[tuple[tuple[float, ...], int], ...]],
    selection: dict[str, object],
    check_state_every_step: bool = True,
) -> list[dict[str, object]]:
    out_rows: list[dict[str, object]] = []
    for spec in p10.DATASETS:
        ds = spec.name
        test_rows = get_e010_split(datasets[ds], ds, "test")
        for mname in p10.ONLINE_MODELS:
            model = _build_online_model(mname, ds, selection)
            out_rows.extend(
                run_e010_blocks(
                    model=model,
                    model_name=mname,
                    dataset_name=ds,
                    rows=test_rows,
                    start_row_offset=spec.test_start,
                    block_size=spec.block_size,
                    check_state_every_step=check_state_every_step,
                )
            )
        out_rows.extend(_eval_oracle_linear_block(ds, test_rows, spec.test_start, spec.block_size))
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
                f"{float(r['w_lin']):.8f}",
                f"{float(r['w_skills']):.8f}",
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
                "acc": float(r["acc"]),
                "logloss": float(r["logloss"]),
                "brier": float(r["brier"]),
                "peak_B": int(r["peak_B"]),
                "shadow_promos": int(r["shadow_promos"]),
                "archives": int(r["archives"]),
                "w_lin": float(r["w_lin"]),
                "w_skills": float(r["w_skills"]),
                "w_cont": float(r["w_cont"]),
                "w_ent": float(r["w_ent"]),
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
    lo = mu - p10.CI_Z * se
    hi = mu + p10.CI_Z * se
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
    lines.append("E010 Real-World Multi-Class 8 KB Modular Gated Streaming Summary")
    lines.append("================================================================")
    lines.append(
        f"State Cap: {p10.STATE_CAP_BYTES} B | Streams: covtype(C=7,d=12) + rialto(C=10,d=27) | RFF12 + EntitySketch(M={p10.ENTITY_BUCKETS}) + K={p10.MC_MAX_SKILLS}"
    )
    ol = selection["online_linear_shared"]
    gl = selection["gated_linear"]
    on = selection["online_nl_shared"]
    mr = selection["gated_modrep"]
    lines.append(f"DEV online_linear_shared : lr={ol['lr']} gamma={ol['gamma']} (macro2={ol['dev_macro_ll']:.6f})")
    lines.append(
        f"DEV gated_linear (MC)    : lr={gl['lr_lin']} g_f={gl['gamma_lf']} g_s={gl['gamma_ls']} (macro2={gl['dev_macro_ll']:.6f})"
    )
    lines.append(
        f"DEV online_nl_shared     : lr={on['lr']} gamma={on['gamma']} lam={on['lam_nl']} (macro2={on['dev_macro_ll']:.6f})"
    )
    lines.append(
        f"DEV gated_modrep (unif.) : lr_nl={mr['lr_nl']} g_cs={mr['gamma_cs']} lam_nl={mr['lam_nl']} (macro2={mr['dev_macro_ll']:.6f})"
    )
    lines.append("")

    agg_ll: dict[tuple[str, str], float] = {}
    agg_acc: dict[tuple[str, str], float] = {}
    agg_br: dict[tuple[str, str], float] = {}
    agg_pk: dict[tuple[str, str], int] = {}
    agg_ops: dict[tuple[str, str], float] = {}

    for spec in p10.DATASETS:
        ds = spec.name
        n_steps = spec.test_blocks * spec.block_size
        lines.append(
            f"--- HELD-OUT TEST: {ds.upper()} ({spec.test_blocks}x{spec.block_size}={n_steps} steps, C={spec.n_classes}, d={spec.d_raw}) ---"
        )
        lines.append(
            f"{'model':22s} {'logloss':>9s} {'acc(%)':>8s} {'brier':>8s} {'peakB':>6s} "
            f"{'ops/st':>7s} {'w_L/w_Sk/w_C/w_E':>23s}"
        )
        for m in p10.MODEL_NAMES:
            blks = by_dm[(ds, m)]
            m_ll = mean(float(r["logloss"]) for r in blks)
            m_ac = mean(float(r["acc"]) for r in blks)
            m_br = mean(float(r["brier"]) for r in blks)
            pk = max(int(r["peak_B"]) for r in blks)
            ops = sum(int(r["ops_total"]) for r in blks) / n_steps
            wl = mean(float(r["w_lin"]) for r in blks)
            wsk = mean(float(r["w_skills"]) for r in blks)
            wc = mean(float(r["w_cont"]) for r in blks)
            we = mean(float(r["w_ent"]) for r in blks)
            agg_ll[(ds, m)] = m_ll
            agg_acc[(ds, m)] = m_ac
            agg_br[(ds, m)] = m_br
            agg_pk[(ds, m)] = pk
            agg_ops[(ds, m)] = ops
            lines.append(
                f"{m:22s} {m_ll:9.5f} {m_ac*100:8.3f} {m_br:8.5f} {pk:6d} "
                f"{ops:7.1f} {wl:5.2f}/{wsk:5.2f}/{wc:5.2f}/{we:5.2f}"
            )
        lines.append("")

    lines.append("--- MACRO-2 AVERAGE ACROSS BOTH REAL MULTI-CLASS DOMAINS (covtype + rialto) ---")
    lines.append(f"{'model':22s} {'macro2_ll':>9s} {'macro2_acc%':>11s} {'macro2_br':>10s} {'max_B':>6s} {'avg_ops':>8s}")
    for m in p10.MODEL_NAMES:
        mll = 0.5 * (agg_ll[("covtype", m)] + agg_ll[("rialto", m)])
        mac = 0.5 * (agg_acc[("covtype", m)] + agg_acc[("rialto", m)])
        mbr = 0.5 * (agg_br[("covtype", m)] + agg_br[("rialto", m)])
        pk = max(agg_pk[("covtype", m)], agg_pk[("rialto", m)])
        ops = 0.5 * (agg_ops[("covtype", m)] + agg_ops[("rialto", m)])
        lines.append(f"{m:22s} {mll:9.5f} {mac*100:11.3f} {mbr:10.5f} {pk:6d} {ops:8.1f}")
    lines.append("")

    lines.append("--- PAIRED BLOCK COMPARISONS (gated_modrep - baseline; negative dLL / positive dAcc favors gated_modrep) ---")
    targets = (
        "online_linear_shared",
        "gated_linear",
        "online_nl_shared",
        "online_nl_per_stream",
        "gated_nocont",
        "gated_noent",
        "gated_nosk",
        "gated_off",
        "oracle_linear_block",
    )
    p_ll: dict[tuple[str, str], tuple[float, float, float, float, int, int, int]] = {}
    p_m2: dict[str, tuple[float, float, float, float]] = {}
    for target in targets:
        for ds in p10.DATASET_NAMES:
            gm_ll = [float(r["logloss"]) for r in by_dm[(ds, "gated_modrep")]]
            tg_ll = [float(r["logloss"]) for r in by_dm[(ds, target)]]
            st_ll = paired_block_stats(gm_ll, tg_ll, lower_is_better=True)
            p_ll[(ds, target)] = st_ll

            gm_ac = [float(r["acc"]) for r in by_dm[(ds, "gated_modrep")]]
            tg_ac = [float(r["acc"]) for r in by_dm[(ds, target)]]
            st_ac = paired_block_stats(gm_ac, tg_ac, lower_is_better=False)

            mu, _se, lo, hi, w, t, l = st_ll
            mua, _sea, loa, hia, wa, ta, la = st_ac
            lines.append(
                f"  vs {target:22s} [{ds:7s}] "
                f"dLL={mu:+.5f} [{lo:+.5f},{hi:+.5f}] W/T/L={w:2d}/{t:2d}/{l:2d} | "
                f"dAcc={mua*100:+.3f}pp [{loa*100:+.3f},{hia*100:+.3f}] W/T/L={wa:2d}/{ta:2d}/{la:2d}"
            )
        mus = [p_ll[(ds, target)][0] for ds in p10.DATASET_NAMES]
        ses = [p_ll[(ds, target)][1] for ds in p10.DATASET_NAMES]
        mmu = 0.5 * (mus[0] + mus[1])
        mse = 0.5 * math.sqrt(ses[0] * ses[0] + ses[1] * ses[1])
        mlo = mmu - p10.CI_Z * mse
        mhi = mmu + p10.CI_Z * mse
        p_m2[target] = (mmu, mse, mlo, mhi)
        lines.append(f"  vs {target:22s} [MACRO-2] dLL={mmu:+.5f} [{mlo:+.5f},{mhi:+.5f}]")
    lines.append("")

    # Pre-registered C0 + C1..C4 evaluation
    c0_ok = True
    c0_fails: list[str] = []
    for ds in p10.DATASET_NAMES:
        for m in p10.ONLINE_MODELS:
            if agg_pk[(ds, m)] > p10.STATE_CAP_BYTES:
                c0_ok = False
                c0_fails.append(f"{ds}:{m}:state")
        for anc in ("majority", "persistence", "online_linear_shared"):
            if not (agg_ll[(ds, "gated_modrep")] < agg_ll[(ds, anc)] and agg_acc[(ds, "gated_modrep")] > agg_acc[(ds, anc)]):
                c0_ok = False
                c0_fails.append(f"{ds}:{anc}")

    c1_m = p_m2["gated_linear"]
    c1_c = p_ll[("covtype", "gated_linear")][0]
    c1_r = p_ll[("rialto", "gated_linear")][0]
    c1_ok = (c1_m[3] < 0.0) and (c1_c < 0.0) and (c1_r < 0.0)

    c2_m = p_m2["online_nl_shared"]
    c2_c = p_ll[("covtype", "online_nl_shared")][0]
    c2_r = p_ll[("rialto", "online_nl_shared")][0]
    c2_ok = (c2_m[3] < 0.0) and (c2_c <= p10.C2_MAX_STREAM_REGRESSION) and (c2_r <= p10.C2_MAX_STREAM_REGRESSION)

    c3_m = p_m2["gated_nocont"]
    c3_c = p_ll[("covtype", "gated_nocont")]
    c3_ok = (c3_m[3] < 0.0) and (c3_c[3] < 0.0)

    c4_m = p_m2["gated_noent"]
    c4_r = p_ll[("rialto", "gated_noent")]
    c4_ok = (c4_m[3] < 0.0) and (c4_r[3] < 0.0)

    verdict = "PASS" if (c0_ok and c1_ok and c2_ok and c3_ok and c4_ok) else "FAIL"

    lines.append("--- PRE-REGISTERED CRITERIA EVALUATION ---")
    lines.append(f"C0 Anchor & 8KB state sanity (2 streams): {'PASS' if c0_ok else 'FAIL (' + ','.join(c0_fails) + ')'}")
    lines.append(
        f"C1 vs gated_linear (macro2 CI hi<0, both<0): "
        f"macro2={c1_m[0]:+.5f} [{c1_m[2]:+.5f},{c1_m[3]:+.5f}] (cov={c1_c:+.5f}, ria={c1_r:+.5f}) -> {'PASS' if c1_ok else 'FAIL'}"
    )
    lines.append(
        f"C2 vs online_nl_shared (macro2 CI hi<0, each<=+0.005): "
        f"macro2={c2_m[0]:+.5f} [{c2_m[2]:+.5f},{c2_m[3]:+.5f}] (cov={c2_c:+.5f}, ria={c2_r:+.5f}) -> {'PASS' if c2_ok else 'FAIL'}"
    )
    lines.append(
        f"C3 RFF12 vs gated_nocont (macro2 & covtype CI hi<0): "
        f"macro2={c3_m[0]:+.5f} [{c3_m[2]:+.5f},{c3_m[3]:+.5f}], "
        f"covtype={c3_c[0]:+.5f} [{c3_c[2]:+.5f},{c3_c[3]:+.5f}] -> {'PASS' if c3_ok else 'FAIL'}"
    )
    lines.append(
        f"C4 EntitySketch vs gated_noent (macro2 & rialto CI hi<0): "
        f"macro2={c4_m[0]:+.5f} [{c4_m[2]:+.5f},{c4_m[3]:+.5f}], "
        f"rialto={c4_r[0]:+.5f} [{c4_r[2]:+.5f},{c4_r[3]:+.5f}] -> {'PASS' if c4_ok else 'FAIL'}"
    )
    lines.append(f"OVERALL VERDICT: {verdict}")

    meta = {"c0_ok": c0_ok, "c1_ok": c1_ok, "c2_ok": c2_ok, "c3_ok": c3_ok, "c4_ok": c4_ok, "verdict": verdict}
    return "\n".join(lines) + "\n", meta


def run_benchmark(datasets: dict[str, tuple[tuple[tuple[float, ...], int], ...]], selection: dict[str, object]) -> None:
    print("E010 Per-Step Compute Benchmark (2 SANDBOX prefixes: 11,000 steps, C=7 & C=10)")
    sb = {name: get_e010_split(datasets[name], name, "sandbox") for name in p10.DATASET_NAMES}
    total_steps = sum(len(v) for v in sb.values())
    for mname in p10.ONLINE_MODELS:
        t0 = time.perf_counter()
        peak_b = 0
        for name in p10.DATASET_NAMES:
            spec = p10.DATASET_MAP[name]
            m = _build_online_model(mname, name, selection)
            _eval_dev_mc(m, sb[name], spec.n_classes)
            peak_b = max(peak_b, len(m.dump_state()))
        dt = time.perf_counter() - t0
        print(f"  {mname:22s}  {dt * 1e6 / total_steps:6.1f} us/step  peak_B={peak_b:4d} B")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="E010 8KB real-world multi-class modular gating experiment")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--bench", action="store_true")
    args = parser.parse_args(argv)

    datasets = {name: load_e010_dataset(name) for name in p10.DATASET_NAMES}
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
                    f"E010 --check mismatch for {fpath}: "
                    f"{hashlib.sha256(disk.encode()).hexdigest()[:16]} != {hashlib.sha256(content.encode()).hexdigest()[:16]}"
                )
        print(f"E010 --check OK: all 3 archived files in {args.out} match byte-for-byte.")
        return 0

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "selection.json").write_text(sel_text, encoding="utf-8")
    (args.out / "runs.csv").write_text(csv_text, encoding="utf-8")
    (args.out / "summary.txt").write_text(sum_text, encoding="utf-8")
    print(sum_text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
