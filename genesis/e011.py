"""Reproducible E011 6 KB Real-World Multi-Class Contextual Bandit DEV selection, TEST evaluation, --check, and --bench."""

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

from genesis import protocol11 as p11
from genesis.multiclass_bandit import (
    GatedModRepBandit,
    NonContextualBanditUCB,
    SingleBanditSoftmax,
    run_e011_blocks,
)
from genesis.multiclass_stream import get_e010_split, load_e010_dataset

OUT = Path("results/e011")
HEADER = (
    "dataset block_id start_row end_row model reward regret mll brier peak_B "
    "w_lin w_cont w_ent ops_total"
).split()


def _eval_dev_bandit(model, rows: tuple[tuple[tuple[float, ...], int], ...]) -> float:
    tot_rew = 0
    for x, y in rows:
        _arm, rew, _q = model.act_and_observe_bandit(x, y)
        tot_rew += rew
    return tot_rew / len(rows)


def select_on_dev(
    datasets: dict[str, tuple[tuple[tuple[float, ...], int], ...]],
) -> dict[str, object]:
    """Symmetric 12-config DEV selection across all 5 tuned contextual bandit families maximizing Macro-2 reward."""
    dev_splits = {name: get_e010_split(datasets[name], name, "dev") for name in p11.DATASET_NAMES}

    # 1. lin_eps_shared (12 configs)
    eps_grid: list[dict[str, object]] = []
    for lr in p11.LIN_EPS_LR_GRID:
        for gamma in p11.LIN_EPS_GAMMA_GRID:
            for eps in p11.LIN_EPS_EPS_GRID:
                per = {}
                for name in p11.DATASET_NAMES:
                    spec = p11.DATASET_MAP[name]
                    per[name] = _eval_dev_bandit(
                        SingleBanditSoftmax(
                            spec.n_classes, spec.d_raw, use_nl=False, lr=lr, gamma=gamma, lam=p11.NEWTON_LAM_LIN, c_ucb=0.0, eps=eps
                        ),
                        dev_splits[name],
                    )
                eps_grid.append({"lr": lr, "gamma": gamma, "eps": eps, "macro_rew": 0.5 * (per["covtype"] + per["rialto"]), **per})
    best_eps = max(eps_grid, key=lambda r: (r["macro_rew"], -r["eps"], r["gamma"], -r["lr"]))

    # 2. lin_ucb_shared (12 configs)
    lin_grid: list[dict[str, object]] = []
    for lr in p11.LIN_UCB_LR_GRID:
        for gamma in p11.LIN_UCB_GAMMA_GRID:
            for c_ucb in p11.LIN_UCB_C_GRID:
                per = {}
                for name in p11.DATASET_NAMES:
                    spec = p11.DATASET_MAP[name]
                    per[name] = _eval_dev_bandit(
                        SingleBanditSoftmax(
                            spec.n_classes, spec.d_raw, use_nl=False, lr=lr, gamma=gamma, lam=p11.NEWTON_LAM_LIN, c_ucb=c_ucb
                        ),
                        dev_splits[name],
                    )
                lin_grid.append({"lr": lr, "gamma": gamma, "c_ucb": c_ucb, "macro_rew": 0.5 * (per["covtype"] + per["rialto"]), **per})
    best_lin = max(lin_grid, key=lambda r: (r["macro_rew"], -r["c_ucb"], r["gamma"], -r["lr"]))

    # 3. gated_lin_bandit (12 configs)
    gl_grid: list[dict[str, object]] = []
    for lr_l in p11.GATED_LIN_LR_GRID:
        for g_lf in p11.GATED_LIN_GAMMA_FAST_GRID:
            for c_ucb in p11.GATED_LIN_C_GRID:
                per = {}
                for name in p11.DATASET_NAMES:
                    spec = p11.DATASET_MAP[name]
                    per[name] = _eval_dev_bandit(
                        GatedModRepBandit(
                            spec.n_classes, spec.d_raw, use_cont=False, use_ent=False, lr_lin=lr_l, gamma_lf=g_lf, c_ucb=c_ucb
                        ),
                        dev_splits[name],
                    )
                gl_grid.append({"lr_lin": lr_l, "gamma_lf": g_lf, "c_ucb": c_ucb, "macro_rew": 0.5 * (per["covtype"] + per["rialto"]), **per})
    best_gl = max(gl_grid, key=lambda r: (r["macro_rew"], -r["c_ucb"], r["gamma_lf"], -r["lr_lin"]))

    # 4. nl_ucb_shared & nl_ucb_per_stream (12 configs)
    nl_grid: list[dict[str, object]] = []
    for lr in p11.NL_UCB_LR_GRID:
        for lam_nl in p11.NL_UCB_LAM_GRID:
            for c_ucb in p11.NL_UCB_C_GRID:
                per = {}
                for name in p11.DATASET_NAMES:
                    spec = p11.DATASET_MAP[name]
                    per[name] = _eval_dev_bandit(
                        SingleBanditSoftmax(
                            spec.n_classes, spec.d_raw, use_nl=True, lr=lr, gamma=p11.NL_UCB_GAMMA, lam=lam_nl, c_ucb=c_ucb
                        ),
                        dev_splits[name],
                    )
                nl_grid.append({"lr": lr, "lam_nl": lam_nl, "c_ucb": c_ucb, "macro_rew": 0.5 * (per["covtype"] + per["rialto"]), **per})
    best_nl_sh = max(nl_grid, key=lambda r: (r["macro_rew"], r["lam_nl"], -r["c_ucb"], -r["lr"]))
    best_nl_ps = {
        name: max(nl_grid, key=lambda r: (r[name], r["lam_nl"], -r["c_ucb"], -r["lr"]))
        for name in p11.DATASET_NAMES
    }

    # 5. gated_modrep_bandit (unified single config across both domains, 12 configs)
    mr_grid: list[dict[str, object]] = []
    for lr_nl in p11.MODREP_LR_NL_GRID:
        for lam_nl in p11.MODREP_LAM_NL_GRID:
            for c_ucb in p11.MODREP_C_GRID:
                per = {}
                for name in p11.DATASET_NAMES:
                    spec = p11.DATASET_MAP[name]
                    per[name] = _eval_dev_bandit(
                        GatedModRepBandit(spec.n_classes, spec.d_raw, lr_nl=lr_nl, lam_nl=lam_nl, c_ucb=c_ucb),
                        dev_splits[name],
                    )
                mr_grid.append({"lr_nl": lr_nl, "lam_nl": lam_nl, "c_ucb": c_ucb, "macro_rew": 0.5 * (per["covtype"] + per["rialto"]), **per})
    best_mr = max(mr_grid, key=lambda r: (r["macro_rew"], r["lam_nl"], -r["c_ucb"], -r["lr_nl"]))

    return {
        "protocol": "E011",
        "state_cap_bytes": p11.STATE_CAP_BYTES,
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
            "dev_covtype_rew": round(float(best_gl["covtype"]), 6),
            "dev_rialto_rew": round(float(best_gl["rialto"]), 6),
            "dev_macro_rew": round(float(best_gl["macro_rew"]), 6),
        },
        "nl_ucb_shared": {
            "lr": best_nl_sh["lr"],
            "lam_nl": best_nl_sh["lam_nl"],
            "c_ucb": best_nl_sh["c_ucb"],
            "dev_macro_rew": round(float(best_nl_sh["macro_rew"]), 6),
        },
        "nl_ucb_per_stream": {
            name: {
                "lr": best_nl_ps[name]["lr"],
                "lam_nl": best_nl_ps[name]["lam_nl"],
                "c_ucb": best_nl_ps[name]["c_ucb"],
                "dev_rew": round(float(best_nl_ps[name][name]), 6),
            }
            for name in p11.DATASET_NAMES
        },
        "gated_modrep_bandit": {
            "lr_nl": best_mr["lr_nl"],
            "lam_nl": best_mr["lam_nl"],
            "c_ucb": best_mr["c_ucb"],
            "dev_covtype_rew": round(float(best_mr["covtype"]), 6),
            "dev_rialto_rew": round(float(best_mr["rialto"]), 6),
            "dev_macro_rew": round(float(best_mr["macro_rew"]), 6),
        },
    }


def _build_bandit_model(model_name: str, dataset_name: str, selection: dict[str, object]):
    spec = p11.DATASET_MAP[dataset_name]
    c, d_raw = spec.n_classes, spec.d_raw
    if model_name == "noncontextual_ucb":
        return NonContextualBanditUCB(c, d_raw)
    if model_name == "lin_eps_shared":
        cfg = selection["lin_eps_shared"]
        return SingleBanditSoftmax(
            c, d_raw, use_nl=False, lr=float(cfg["lr"]), gamma=float(cfg["gamma"]),
            lam=p11.NEWTON_LAM_LIN, c_ucb=0.0, eps=float(cfg["eps"]),
        )
    if model_name == "lin_ucb_shared":
        cfg = selection["lin_ucb_shared"]
        return SingleBanditSoftmax(
            c, d_raw, use_nl=False, lr=float(cfg["lr"]), gamma=float(cfg["gamma"]),
            lam=p11.NEWTON_LAM_LIN, c_ucb=float(cfg["c_ucb"]),
        )
    if model_name == "gated_lin_bandit":
        cfg = selection["gated_lin_bandit"]
        return GatedModRepBandit(
            c, d_raw, use_cont=False, use_ent=False,
            lr_lin=float(cfg["lr_lin"]), gamma_lf=float(cfg["gamma_lf"]), c_ucb=float(cfg["c_ucb"]),
        )
    if model_name == "nl_ucb_shared":
        cfg = selection["nl_ucb_shared"]
        return SingleBanditSoftmax(
            c, d_raw, use_nl=True, lr=float(cfg["lr"]), gamma=p11.NL_UCB_GAMMA,
            lam=float(cfg["lam_nl"]), c_ucb=float(cfg["c_ucb"]),
        )
    if model_name == "nl_ucb_per_stream":
        cfg = selection["nl_ucb_per_stream"][dataset_name]
        return SingleBanditSoftmax(
            c, d_raw, use_nl=True, lr=float(cfg["lr"]), gamma=p11.NL_UCB_GAMMA,
            lam=float(cfg["lam_nl"]), c_ucb=float(cfg["c_ucb"]),
        )

    mr = selection["gated_modrep_bandit"]
    kw = dict(lr_nl=float(mr["lr_nl"]), lam_nl=float(mr["lam_nl"]), c_ucb=float(mr["c_ucb"]))
    if model_name == "gated_off":
        return GatedModRepBandit(c, d_raw, gate_enabled=False, **kw)
    if model_name == "gated_greedy":
        return GatedModRepBandit(c, d_raw, lr_nl=float(mr["lr_nl"]), lam_nl=float(mr["lam_nl"]), c_ucb=0.0)
    if model_name == "gated_nocont":
        return GatedModRepBandit(c, d_raw, use_cont=False, use_ent=True, **kw)
    if model_name == "gated_noent":
        return GatedModRepBandit(c, d_raw, use_cont=True, use_ent=False, **kw)
    if model_name == "gated_modrep_bandit":
        return GatedModRepBandit(c, d_raw, use_cont=True, use_ent=True, **kw)
    if model_name == "full_feedback_modrep":
        return GatedModRepBandit(c, d_raw, use_cont=True, use_ent=True, full_feedback=True, **kw)
    raise ValueError(f"unknown E011 model: {model_name!r}")


def evaluate_test(
    datasets: dict[str, tuple[tuple[tuple[float, ...], int], ...]],
    selection: dict[str, object],
    check_state_every_step: bool = True,
) -> list[dict[str, object]]:
    out_rows: list[dict[str, object]] = []
    for spec in p11.DATASETS:
        ds = spec.name
        test_rows = get_e010_split(datasets[ds], ds, "test")
        for mname in p11.MODEL_NAMES:
            model = _build_bandit_model(mname, ds, selection)
            out_rows.extend(
                run_e011_blocks(
                    model=model,
                    model_name=mname,
                    dataset_name=ds,
                    rows=test_rows,
                    start_row_offset=spec.test_start,
                    block_size=spec.block_size,
                    check_state_every_step=check_state_every_step,
                )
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
                f"{float(r['reward']):.8f}",
                f"{float(r['regret']):.8f}",
                f"{float(r['mll']):.8f}",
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
                "reward": float(r["reward"]),
                "regret": float(r["regret"]),
                "mll": float(r["mll"]),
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
    higher_is_better: bool = True,
) -> tuple[float, float, float, float, int, int, int]:
    diffs = [a - b for a, b in zip(vals_a, vals_b)]
    mu = mean(diffs)
    se = stdev(diffs) / math.sqrt(len(diffs))
    lo = mu - p11.CI_Z * se
    hi = mu + p11.CI_Z * se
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
    lines.append("E011 Real-World Multi-Class 6 KB Contextual Bandit Summary (1-Bit Partial Feedback)")
    lines.append("===================================================================================")
    lines.append(
        f"State Cap: {p11.STATE_CAP_BYTES} B | Streams: covtype(C=7,d=12) + rialto(C=10,d=27) | RFF12 + BanditEntitySketchEM(M={p11.ENTITY_BUCKETS})"
    )
    ep = selection["lin_eps_shared"]
    lu = selection["lin_ucb_shared"]
    gl = selection["gated_lin_bandit"]
    nl = selection["nl_ucb_shared"]
    mr = selection["gated_modrep_bandit"]
    lines.append(f"DEV lin_eps_shared       : lr={ep['lr']} gamma={ep['gamma']} eps={ep['eps']} (macro2={ep['dev_macro_rew']*100:.2f}%)")
    lines.append(f"DEV lin_ucb_shared       : lr={lu['lr']} gamma={lu['gamma']} c={lu['c_ucb']} (macro2={lu['dev_macro_rew']*100:.2f}%)")
    lines.append(f"DEV gated_lin_bandit     : lr={gl['lr_lin']} g_f={gl['gamma_lf']} c={gl['c_ucb']} (macro2={gl['dev_macro_rew']*100:.2f}%)")
    lines.append(f"DEV nl_ucb_shared        : lr={nl['lr']} lam={nl['lam_nl']} c={nl['c_ucb']} (macro2={nl['dev_macro_rew']*100:.2f}%)")
    lines.append(f"DEV gated_modrep_bandit  : lr_nl={mr['lr_nl']} lam={mr['lam_nl']} c={mr['c_ucb']} (macro2={mr['dev_macro_rew']*100:.2f}%)")
    lines.append("")

    agg_rew: dict[tuple[str, str], float] = {}
    agg_reg: dict[tuple[str, str], float] = {}
    agg_mll: dict[tuple[str, str], float] = {}
    agg_br: dict[tuple[str, str], float] = {}
    agg_pk: dict[tuple[str, str], int] = {}
    agg_ops: dict[tuple[str, str], float] = {}

    for spec in p11.DATASETS:
        ds = spec.name
        n_steps = spec.test_blocks * spec.block_size
        lines.append(
            f"--- HELD-OUT TEST: {ds.upper()} ({spec.test_blocks}x{spec.block_size}={n_steps} steps, C={spec.n_classes}, d={spec.d_raw}, 1-bit feedback) ---"
        )
        lines.append(
            f"{'model':22s} {'reward(%)':>9s} {'regret':>8s} {'mLL':>8s} {'brier':>8s} "
            f"{'peakB':>6s} {'ops/st':>7s} {'w_L/w_C/w_E':>17s}"
        )
        for m in p11.MODEL_NAMES:
            blks = by_dm[(ds, m)]
            m_rw = mean(float(r["reward"]) for r in blks)
            m_rg = mean(float(r["regret"]) for r in blks)
            m_ll = mean(float(r["mll"]) for r in blks)
            m_br = mean(float(r["brier"]) for r in blks)
            pk = max(int(r["peak_B"]) for r in blks)
            ops = sum(int(r["ops_total"]) for r in blks) / n_steps
            wl = mean(float(r["w_lin"]) for r in blks)
            wc = mean(float(r["w_cont"]) for r in blks)
            we = mean(float(r["w_ent"]) for r in blks)
            agg_rew[(ds, m)] = m_rw
            agg_reg[(ds, m)] = m_rg
            agg_mll[(ds, m)] = m_ll
            agg_br[(ds, m)] = m_br
            agg_pk[(ds, m)] = pk
            agg_ops[(ds, m)] = ops
            lines.append(
                f"{m:22s} {m_rw*100:9.3f} {m_rg:8.5f} {m_ll:8.5f} {m_br:8.5f} "
                f"{pk:6d} {ops:7.1f} {wl:5.2f}/{wc:5.2f}/{we:5.2f}"
            )
        lines.append("")

    lines.append("--- MACRO-2 AVERAGE ACROSS BOTH REAL MULTI-CLASS BANDIT DOMAINS (covtype + rialto) ---")
    lines.append(f"{'model':22s} {'macro2_rew%':>11s} {'macro2_reg':>10s} {'macro2_mLL':>10s} {'max_B':>6s} {'avg_ops':>8s}")
    for m in p11.MODEL_NAMES:
        mrw = 0.5 * (agg_rew[("covtype", m)] + agg_rew[("rialto", m)])
        mrg = 0.5 * (agg_reg[("covtype", m)] + agg_reg[("rialto", m)])
        mll = 0.5 * (agg_mll[("covtype", m)] + agg_mll[("rialto", m)])
        pk = max(agg_pk[("covtype", m)], agg_pk[("rialto", m)])
        ops = 0.5 * (agg_ops[("covtype", m)] + agg_ops[("rialto", m)])
        lines.append(f"{m:22s} {mrw*100:11.3f} {mrg:10.5f} {mll:10.5f} {pk:6d} {ops:8.1f}")
    lines.append("")

    # Full-feedback recovery ratio
    rec_c = agg_rew[("covtype", "gated_modrep_bandit")] / max(1e-9, agg_rew[("covtype", "full_feedback_modrep")])
    rec_r = agg_rew[("rialto", "gated_modrep_bandit")] / max(1e-9, agg_rew[("rialto", "full_feedback_modrep")])
    lines.append(
        f"1-Bit Partial-Feedback Recovery vs Full-Label Ceiling: covtype={rec_c*100:.2f}% | rialto={rec_r*100:.2f}% | macro2={0.5*(rec_c+rec_r)*100:.2f}%"
    )
    lines.append("")

    lines.append("--- PAIRED BLOCK COMPARISONS (gated_modrep_bandit - baseline; positive dRew favors gated_modrep_bandit) ---")
    targets = (
        "noncontextual_ucb",
        "lin_eps_shared",
        "lin_ucb_shared",
        "gated_lin_bandit",
        "nl_ucb_shared",
        "nl_ucb_per_stream",
        "gated_greedy",
        "gated_nocont",
        "gated_noent",
        "gated_off",
        "full_feedback_modrep",
    )
    p_rw: dict[tuple[str, str], tuple[float, float, float, float, int, int, int]] = {}
    p_m2: dict[str, tuple[float, float, float, float]] = {}
    for target in targets:
        for ds in p11.DATASET_NAMES:
            gm_r = [float(r["reward"]) for r in by_dm[(ds, "gated_modrep_bandit")]]
            tg_r = [float(r["reward"]) for r in by_dm[(ds, target)]]
            st_r = paired_block_stats(gm_r, tg_r, higher_is_better=True)
            p_rw[(ds, target)] = st_r
            mu, _se, lo, hi, w, t, l = st_r
            lines.append(
                f"  vs {target:22s} [{ds:7s}] "
                f"dRew={mu*100:+7.3f}pp [{lo*100:+7.3f},{hi*100:+7.3f}] W/T/L={w:2d}/{t:2d}/{l:2d}"
            )
        mus = [p_rw[(ds, target)][0] for ds in p11.DATASET_NAMES]
        ses = [p_rw[(ds, target)][1] for ds in p11.DATASET_NAMES]
        mmu = 0.5 * (mus[0] + mus[1])
        mse = 0.5 * math.sqrt(ses[0] * ses[0] + ses[1] * ses[1])
        mlo = mmu - p11.CI_Z * mse
        mhi = mmu + p11.CI_Z * mse
        p_m2[target] = (mmu, mse, mlo, mhi)
        lines.append(f"  vs {target:22s} [MACRO-2] dRew={mmu*100:+7.3f}pp [{mlo*100:+7.3f},{mhi*100:+7.3f}]")
    lines.append("")

    # Pre-registered C0 + C1..C4 evaluation
    c0_ok = True
    c0_fails: list[str] = []
    for ds in p11.DATASET_NAMES:
        for m in p11.BANDIT_MODELS:
            if agg_pk[(ds, m)] > p11.STATE_CAP_BYTES:
                c0_ok = False
                c0_fails.append(f"{ds}:{m}:state")
        for anc in ("noncontextual_ucb", "lin_eps_shared", "lin_ucb_shared"):
            if not (agg_rew[(ds, "gated_modrep_bandit")] > agg_rew[(ds, anc)]):
                c0_ok = False
                c0_fails.append(f"{ds}:{anc}")

    c1_m = p_m2["gated_lin_bandit"]
    c1_c = p_rw[("covtype", "gated_lin_bandit")][0]
    c1_r = p_rw[("rialto", "gated_lin_bandit")][0]
    c1_ok = (c1_m[2] > 0.0) and (c1_c > 0.0) and (c1_r > 0.0)

    c2_m = p_m2["nl_ucb_shared"]
    c2_c = p_rw[("covtype", "nl_ucb_shared")][0]
    c2_r = p_rw[("rialto", "nl_ucb_shared")][0]
    c2_ok = (c2_m[2] > 0.0) and (c2_c >= -p11.C2_MAX_STREAM_REGRESSION) and (c2_r >= -p11.C2_MAX_STREAM_REGRESSION)

    c3_m = p_m2["gated_nocont"]
    c3_c = p_rw[("covtype", "gated_nocont")]
    c3_ok = (c3_m[2] > 0.0) and (c3_c[2] > 0.0)

    c4_m = p_m2["gated_noent"]
    c4_r = p_rw[("rialto", "gated_noent")]
    c4_ok = (c4_m[2] > 0.0) and (c4_r[2] > 0.0)

    verdict = "PASS" if (c0_ok and c1_ok and c2_ok and c3_ok and c4_ok) else "FAIL"

    lines.append("--- PRE-REGISTERED CRITERIA EVALUATION ---")
    lines.append(f"C0 Anchor & 6KB state sanity (2 streams): {'PASS' if c0_ok else 'FAIL (' + ','.join(c0_fails) + ')'}")
    lines.append(
        f"C1 vs gated_lin_bandit (macro2 CI lo>0, both>0): "
        f"macro2={c1_m[0]*100:+.3f}pp [{c1_m[2]*100:+.3f},{c1_m[3]*100:+.3f}] (cov={c1_c*100:+.3f}pp, ria={c1_r*100:+.3f}pp) -> {'PASS' if c1_ok else 'FAIL'}"
    )
    lines.append(
        f"C2 vs nl_ucb_shared (macro2 CI lo>0, each>=-1.0pp): "
        f"macro2={c2_m[0]*100:+.3f}pp [{c2_m[2]*100:+.3f},{c2_m[3]*100:+.3f}] (cov={c2_c*100:+.3f}pp, ria={c2_r*100:+.3f}pp) -> {'PASS' if c2_ok else 'FAIL'}"
    )
    lines.append(
        f"C3 RFF12 vs gated_nocont (macro2 & covtype CI lo>0): "
        f"macro2={c3_m[0]*100:+.3f}pp [{c3_m[2]*100:+.3f},{c3_m[3]*100:+.3f}], "
        f"covtype={c3_c[0]*100:+.3f}pp [{c3_c[2]*100:+.3f},{c3_c[3]*100:+.3f}] -> {'PASS' if c3_ok else 'FAIL'}"
    )
    lines.append(
        f"C4 EntitySketch vs gated_noent (macro2 & rialto CI lo>0): "
        f"macro2={c4_m[0]*100:+.3f}pp [{c4_m[2]*100:+.3f},{c4_m[3]*100:+.3f}], "
        f"rialto={c4_r[0]*100:+.3f}pp [{c4_r[2]*100:+.3f},{c4_r[3]*100:+.3f}] -> {'PASS' if c4_ok else 'FAIL'}"
    )
    lines.append(f"OVERALL VERDICT: {verdict}")

    meta = {"c0_ok": c0_ok, "c1_ok": c1_ok, "c2_ok": c2_ok, "c3_ok": c3_ok, "c4_ok": c4_ok, "verdict": verdict}
    return "\n".join(lines) + "\n", meta


def run_benchmark(datasets: dict[str, tuple[tuple[tuple[float, ...], int], ...]], selection: dict[str, object]) -> None:
    print("E011 Per-Step Compute Benchmark (2 SANDBOX prefixes: 11,000 steps, C=7 & C=10, 1-bit feedback)")
    sb = {name: get_e010_split(datasets[name], name, "sandbox") for name in p11.DATASET_NAMES}
    total_steps = sum(len(v) for v in sb.values())
    for mname in p11.MODEL_NAMES:
        t0 = time.perf_counter()
        peak_b = 0
        for name in p11.DATASET_NAMES:
            m = _build_bandit_model(mname, name, selection)
            _eval_dev_bandit(m, sb[name])
            peak_b = max(peak_b, len(m.dump_state()))
        dt = time.perf_counter() - t0
        print(f"  {mname:22s}  {dt * 1e6 / total_steps:6.1f} us/step  peak_B={peak_b:4d} B")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="E011 6KB real-world multi-class contextual bandit experiment")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--bench", action="store_true")
    args = parser.parse_args(argv)

    datasets = {name: load_e010_dataset(name) for name in p11.DATASET_NAMES}
    if args.bench and (args.out / "selection.json").exists():
        selection = json.loads((args.out / "selection.json").read_text(encoding="utf-8"))
        run_benchmark(datasets, selection)
        return 0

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
                    f"E011 --check mismatch for {fpath}: "
                    f"{hashlib.sha256(disk.encode()).hexdigest()[:16]} != {hashlib.sha256(content.encode()).hexdigest()[:16]}"
                )
        print(f"E011 --check OK: all 3 archived files in {args.out} match byte-for-byte.")
        return 0

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "selection.json").write_text(sel_text, encoding="utf-8")
    (args.out / "runs.csv").write_text(csv_text, encoding="utf-8")
    (args.out / "summary.txt").write_text(sum_text, encoding="utf-8")
    print(sum_text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
