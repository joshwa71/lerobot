#!/usr/bin/env python
"""Routing geometry, support density, write exposure, and task-type/suite breakdowns for sequential runs.

Re-implements the Entry 6 routing/exposure/split diagnostics in one reusable script:
  routing  Pairwise weighted IoU of read distributions, support density (slots read by >= k tasks),
           total write exposure per earlier task (union of all later tasks' updates), and correlations
           with loss drift and triangle success change.
  splits   Breakdown of specialist, diagonal, final-row success, relative loss, and loss drift by
           task type (one-step vs two-step) and source suite (libero_90 vs libero_ext), plus paired
           one-row and diagonal->final McNemar tests (valid on runs after the 3 Dec 2026 pairing fix).

Examples:
  python scripts/vla_analysis/ext_routing_summary.py routing --mem outputs/analysis/ext20/memory \
      --order '[26,59,...]' --first_n 10
  python scripts/vla_analysis/ext_routing_summary.py splits --mem outputs/analysis/mix20 \
      --order '[113,57,...]' --ds_to_env '{"113":0,...}' \
      --meta scripts/libero_tasks/coverage_split_s0.json --spec outputs/analysis/mix20_spec
"""

import argparse
import glob
import json
import os
import re
from math import comb, sqrt
from statistics import mean

import numpy as np
from ext_veto import boundary, load


def short(mod):
    return ("V" if "text_model" in mod else "E") + mod.rsplit(".", 1)[-1]


def load_tri_full(tri_dir):
    """{row: {env: {seed: (pc, [bool, ...])}}} from tri/s<seed>/b<row>.json or tri/b<row>.json."""
    rows = {}
    paths = glob.glob(os.path.join(tri_dir, "s*", "b*.json")) + glob.glob(os.path.join(tri_dir, "b*.json"))
    for f in paths:
        m = re.search(r"b(\d+)\.json$", f)
        if not m:
            continue
        row = int(m.group(1))
        with open(f) as fh:
            d = json.load(fh)
        for env, by_seed in d["results"].items():
            for seed, r in by_seed.items():
                rows.setdefault(row, {}).setdefault(int(env), {})[int(seed)] = (
                    float(r["pc"]),
                    [bool(x) for x in r.get("successes", [])],
                )
    return rows


def mcnemar_exact(xs, ys):
    """Exact two-sided McNemar test on paired boolean outcomes; returns (gained, lost, p)."""
    gained = sum(y and not x for x, y in zip(xs, ys, strict=True))
    lost = sum(x and not y for x, y in zip(xs, ys, strict=True))
    n = gained + lost
    if n == 0:
        return gained, lost, 1.0
    p = min(1.0, 2 * sum(comb(n, k) for k in range(min(gained, lost) + 1)) / (2**n))
    return gained, lost, p


def load_drift(mem_dir):
    """{dataset_task: drift_pct} from state/sequential_state_latest.pt."""
    sp = os.path.join(mem_dir, "state", "sequential_state_latest.pt")
    if not os.path.exists(sp):
        return {}
    import torch

    s = torch.load(sp, map_location="cpu", weights_only=False)
    base = {int(k): float(v) for k, v in (s.get("loss_baseline") or {}).items()}
    hist = s.get("loss_eval_history") or []
    if not hist:
        return {}
    latest = {int(k): float(v) for k, v in hist[-1]["per_task"].items()}
    return {t: 100.0 * (latest[t] - base[t]) / base[t] for t in latest if t in base and base[t] > 0}


def weighted_iou_stats(reads_list, mods, k_limit=None):
    """Mean pairwise weighted IoU over tasks [:k_limit] for all / VLM / expert."""
    rs = reads_list[:k_limit] if k_limit else reads_list
    n = len(rs)
    groups = {
        "all": mods,
        "VLM": [m for m in mods if "text_model" in m],
        "expert": [m for m in mods if "lm_expert" in m],
    }
    norm = [{m: r[m] / max(r[m].sum(), 1e-12) for m in mods} for r in rs]
    per_site = {}
    for m in mods:
        vals = []
        for i in range(n):
            pi = norm[i][m]
            for j in range(i + 1, n):
                pj = norm[j][m]
                num = np.minimum(pi, pj).sum()
                den = np.maximum(pi, pj).sum()
                vals.append(float(num / den) if den > 0 else 0.0)
        per_site[m] = mean(vals) if vals else float("nan")
    return {g: mean(per_site[m] for m in ms) for g, ms in groups.items()}, per_site


def exposure_stats(reads_list, upds_list, mods, k_limit=None):
    """Per-earlier-task read mass on union of all later tasks' updates (within [:k_limit])."""
    n = k_limit if k_limit else len(reads_list)
    groups = {
        "all": mods,
        "VLM": [m for m in mods if "text_model" in m],
        "expert": [m for m in mods if "lm_expert" in m],
    }
    per_task = {}
    for i in range(n - 1):
        rec = {}
        for g, ms in groups.items():
            tot_vals, core_vals, mid_vals, tail_vals = [], [], [], []
            for m in ms:
                r = reads_list[i][m]
                rtot = r.sum()
                later_written = np.logical_or.reduce([upds_list[j][m] > 0 for j in range(i + 1, n)])
                b = boundary(r)
                u = r / max(b, 1e-12)
                tot_vals.append(float(r[later_written].sum() / rtot))
                core_vals.append(float(r[later_written & (u >= 1.0)].sum() / rtot))
                mid_vals.append(float(r[later_written & (u >= 0.25) & (u < 1.0)].sum() / rtot))
                tail_vals.append(float(r[later_written & (u < 0.25)].sum() / rtot))
            rec[g] = {
                "total": 100.0 * mean(tot_vals),
                "core": 100.0 * mean(core_vals),
                "mid": 100.0 * mean(mid_vals),
                "tail": 100.0 * mean(tail_vals),
            }
        per_task[i] = rec
    return per_task


def cmd_routing(a):
    order = json.loads(a.order)
    ds_to_env = {int(k): int(v) for k, v in json.loads(a.ds_to_env).items()} if a.ds_to_env else None
    env_of = (lambda t: ds_to_env[t]) if ds_to_env else (lambda t: t)
    k = len(order)
    data = [load(a.mem, t, a.n_slots) for t in order]
    reads_list = [d[0] for d in data]
    upds_list = [d[1] for d in data]
    mods = list(reads_list[0])
    vlm_mods = [m for m in mods if "text_model" in m]
    exp_mods = [m for m in mods if "lm_expert" in m]

    print(f"## Routing geometry and write exposure ({a.mem}, K = {k})\n")
    wiou_all, wiou_site = weighted_iou_stats(reads_list, mods)
    print(
        f"- Weighted IoU (all {k} tasks): all {wiou_all['all']:.4f}, VLM {wiou_all['VLM']:.4f}, "
        f"expert {wiou_all['expert']:.4f}"
    )
    if a.first_n and a.first_n < k:
        wiou_sub, _ = weighted_iou_stats(reads_list, mods, k_limit=a.first_n)
        print(
            f"- Weighted IoU (first {a.first_n} tasks): all {wiou_sub['all']:.4f}, VLM {wiou_sub['VLM']:.4f}, "
            f"expert {wiou_sub['expert']:.4f}"
        )

    # Support density: how many tasks read each slot
    ks_thresh = sorted({1, max(2, k // 4), max(2, k // 2), max(2, (3 * k) // 4), k})
    print("\n### Support density (slots read by >= m tasks, out of 65,536)\n")
    print("| site | " + " | ".join(f">= {m} tasks" for m in ks_thresh) + " | mean wIoU |")
    print("|---" * (len(ks_thresh) + 2) + "|")
    counts_by_mod = {}
    for m in mods:
        n_tasks_reading = np.sum([r[m] > 0 for r in reads_list], axis=0)
        counts_by_mod[m] = {th: int((n_tasks_reading >= th).sum()) for th in ks_thresh}
        print(
            f"| {short(m)} | "
            + " | ".join(f"{counts_by_mod[m][th]:,}" for th in ks_thresh)
            + f" | {wiou_site[m]:.4f} |"
        )
    hi_th = max(2, (3 * k) // 4)
    exp_hi = [counts_by_mod[m][hi_th] for m in exp_mods]
    vlm_hi = [counts_by_mod[m][hi_th] for m in vlm_mods]
    print(
        f"\n- Slots read by >= {hi_th} of {k} tasks: expert {min(exp_hi):,}–{max(exp_hi):,}, "
        f"VLM {min(vlm_hi):,}–{max(vlm_hi):,}."
    )

    # Write exposure
    exp_full = exposure_stats(reads_list, upds_list, mods)
    mean_exp = {
        g: {b: mean(exp_full[i][g][b] for i in range(k - 1)) for b in ("total", "core", "mid", "tail")}
        for g in ("all", "VLM", "expert")
    }
    print(f"\n### Total write exposure (earlier tasks 1..{k - 1} on union of all later updates)\n")
    for g in ("all", "VLM", "expert"):
        e = mean_exp[g]
        print(
            f"- {g:6s}: total {e['total']:.1f}% (core {e['core']:.1f}%, mid {e['mid']:.1f}%, tail {e['tail']:.1f}%)"
        )
    if a.first_n and a.first_n < k:
        exp_sub = exposure_stats(reads_list, upds_list, mods, k_limit=a.first_n)
        sub_tot = mean(exp_sub[i]["all"]["total"] for i in range(a.first_n - 1))
        print(f"- First {a.first_n} tasks only (all sites): total {sub_tot:.1f}%")

    # Correlations with loss drift and success change (if available)
    tri_dir = os.path.join(a.mem, "tri")
    rows = load_tri_full(tri_dir) if os.path.isdir(tri_dir) else {}
    drift = load_drift(a.mem)
    if rows and k in rows:
        def cell_pc(r, t):
            by_s = rows.get(r, {}).get(env_of(t))
            return mean(v[0] for v in by_s.values()) if by_s else None

        expos, succ_chg, drifts = [], [], []
        for i in range(k - 1):
            t = order[i]
            dg = cell_pc(i + 1, t)
            fn = cell_pc(k, t)
            if dg is not None and fn is not None:
                expos.append(exp_full[i]["all"]["total"])
                succ_chg.append(fn - dg)
                drifts.append(drift.get(t, np.nan))
        if len(expos) > 2:
            expos, succ_chg, drifts = np.array(expos), np.array(succ_chg), np.array(drifts)
            r_es = float(np.corrcoef(expos, succ_chg)[0, 1])
            print(f"\n### Correlations across the {len(expos)} earlier tasks\n")
            print(f"- r(write exposure, success change): {r_es:+.2f}")
            valid = ~np.isnan(drifts)
            if valid.sum() > 2:
                r_ed = float(np.corrcoef(expos[valid], drifts[valid])[0, 1])
                r_ds = float(np.corrcoef(drifts[valid], succ_chg[valid])[0, 1])
                print(f"- r(write exposure, loss drift):     {r_ed:+.2f}")
                print(f"- r(loss drift, success change):     {r_ds:+.2f}")


def cmd_splits(a):
    order = json.loads(a.order)
    ds_to_env = {int(k): int(v) for k, v in json.loads(a.ds_to_env).items()} if a.ds_to_env else None
    env_of = (lambda t: ds_to_env[t]) if ds_to_env else (lambda t: t)
    k = len(order)
    with open(a.meta) as f:
        meta_raw = json.load(f)
    meta_list = meta_raw["order"][:k]
    if len(meta_list) != k:
        raise ValueError(f"meta order has {len(meta_list)} entries, expected {k}")

    rows = load_tri_full(os.path.join(a.mem, "tri"))
    drift = load_drift(a.mem)
    spec = {}
    if a.spec:
        for f in glob.glob(os.path.join(a.spec, "t*", "eval.json")):
            with open(f) as fh:
                d = json.load(fh)
            for env, by_seed in d["results"].items():
                spec[int(env)] = mean(float(r["pc"]) for r in by_seed.values())

    def cell_pc(r, t):
        by_s = rows.get(r, {}).get(env_of(t))
        return mean(v[0] for v in by_s.values()) if by_s else None

    def paired_outcomes(r1, r2, t):
        m1 = rows.get(r1, {}).get(env_of(t), {})
        m2 = rows.get(r2, {}).get(env_of(t), {})
        xs, ys = [], []
        for s in sorted(set(m1) & set(m2)):
            s1, s2 = m1[s][1], m2[s][1]
            if len(s1) == len(s2) and len(s1) > 0:
                xs.extend(s1)
                ys.extend(s2)
        return xs, ys

    tasks = []
    for i, t in enumerate(order):
        m = meta_list[i]
        dg = cell_pc(i + 1, t)
        fn = cell_pc(k, t)
        tasks.append(
            {
                "pos": i + 1,
                "ds": t,
                "env": env_of(t),
                "suite": m["suite"],
                "two_step": bool(m["two_step"]),
                "name": m["name"],
                "lang": m.get("dataset_task") or m.get("language"),
                "diag": dg,
                "final": fn,
                "spec": spec.get(env_of(t)),
                "drift": drift.get(t),
            }
        )

    def summarize_group(label, grp, earlier_only=True):
        sub = [x for x in grp if (x["pos"] < k if earlier_only else True) and x["diag"] is not None]
        if not sub:
            return None
        dg = mean(x["diag"] for x in sub)
        fn = mean(x["final"] for x in sub if x["final"] is not None)
        rel = 100.0 * (fn - dg) / dg if dg > 0 else float("nan")
        sp_vals = [x["spec"] for x in sub if x["spec"] is not None]
        sp_s = f"{mean(sp_vals):.1f}" if sp_vals else "--"
        dr_vals = [x["drift"] for x in sub if x["drift"] is not None]
        dr_s = f"{mean(dr_vals):+.1f}%" if dr_vals else "--"
        return f"| {label} | {len(sub)} | {sp_s} | {dg:.1f} | {fn:.1f} | {fn - dg:+.1f} | {rel:+.0f}% | {dr_s} |"

    print(f"## Breakdown by task type and suite (earlier tasks 1..{k - 1})\n")
    print("| Group | n | Specialist | Just trained | Final | Change | Relative | Loss drift |")
    print("|---|---|---|---|---|---|---|---|")
    for label, pred in (
        ("All earlier", lambda x: True),
        ("One-step", lambda x: not x["two_step"]),
        ("Two-step", lambda x: x["two_step"]),
        ("libero_90", lambda x: x["suite"] == "libero_90"),
        ("libero_ext", lambda x: x["suite"] == "libero_ext"),
        ("libero_90 one-step", lambda x: x["suite"] == "libero_90" and not x["two_step"]),
        ("libero_90 two-step", lambda x: x["suite"] == "libero_90" and x["two_step"]),
        ("libero_ext one-step", lambda x: x["suite"] == "libero_ext" and not x["two_step"]),
        ("libero_ext two-step", lambda x: x["suite"] == "libero_ext" and x["two_step"]),
    ):
        line = summarize_group(label, [x for x in tasks if pred(x)], earlier_only=True)
        if line:
            print(line)

    print(f"\n## Acquisition breakdown (all {k} tasks)\n")
    print("| Group | n | Specialist | Just trained | Final | Change | Relative | Loss drift |")
    print("|---|---|---|---|---|---|---|---|")
    for label, pred in (
        ("All", lambda x: True),
        ("One-step", lambda x: not x["two_step"]),
        ("Two-step", lambda x: x["two_step"]),
        ("libero_90", lambda x: x["suite"] == "libero_90"),
        ("libero_ext", lambda x: x["suite"] == "libero_ext"),
    ):
        line = summarize_group(label, [x for x in tasks if pred(x)], earlier_only=False)
        if line:
            print(line)

    # Diagonal -> final paired McNemar per earlier task
    print("\n## Per-task diagonal -> final (paired across seeds)\n")
    print("| pos | env (ds) | suite | type | spec | diag | final | diff | +gained/-lost | McNemar p | task |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for x in tasks:
        if x["pos"] == k or x["diag"] is None or x["final"] is None:
            continue
        xs, ys = paired_outcomes(x["pos"], k, x["ds"])
        g, l, p = mcnemar_exact(xs, ys) if xs else (0, 0, float("nan"))
        sp = f"{x['spec']:.0f}" if x["spec"] is not None else "--"
        tp = "2-step" if x["two_step"] else "1-step"
        print(
            f"| {x['pos']} | {x['env']} ({x['ds']}) | {x['suite']} | {tp} | {sp} | "
            f"{x['diag']:.0f} | {x['final']:.0f} | {x['final'] - x['diag']:+.0f} | +{g}/-{l} | {p:.3f} | {x['lang']} |"
        )

    # One-row drops across all (victim, writer) pairs
    one_row = []
    for i in range(k):
        for j in range(i + 1, k):
            b = cell_pc(j, order[i])
            af = cell_pc(j + 1, order[i])
            if b is None or af is None:
                continue
            xs, ys = paired_outcomes(j, j + 1, order[i])
            g, l, p = mcnemar_exact(xs, ys) if xs else (0, 0, float("nan"))
            one_row.append((af - b, p, g, l, b, af, tasks[i], tasks[j]))

    print(f"\n## One-row changes by victim/writer category ({len(one_row)} pairs)\n")
    print("| Victim \\ Writer | One-step writer | Two-step writer | libero_90 writer | libero_ext writer | All writers |")
    print("|---|---|---|---|---|---|")

    def fmt_cell(vals):
        if not vals:
            return "--"
        arr = np.array(vals, dtype=float)
        se = arr.std(ddof=1) / sqrt(len(arr)) if len(arr) > 1 else 0.0
        return f"{arr.mean():+.1f} (se {se:.1f}, n={len(arr)})"

    for vlab, vpred in (
        ("One-step", lambda v: not v["two_step"]),
        ("Two-step", lambda v: v["two_step"]),
        ("libero_90", lambda v: v["suite"] == "libero_90"),
        ("libero_ext", lambda v: v["suite"] == "libero_ext"),
    ):
        cols = []
        for wpred in (
            lambda w: not w["two_step"],
            lambda w: w["two_step"],
            lambda w: w["suite"] == "libero_90",
            lambda w: w["suite"] == "libero_ext",
            lambda w: True,
        ):
            vals = [x[0] for x in one_row if vpred(x[6]) and wpred(x[7])]
            cols.append(fmt_cell(vals))
        print(f"| {vlab} | " + " | ".join(cols) + " |")

    print(f"\n## Top {a.top} largest one-row drops (paired across seeds)\n")
    print("| victim (pos, suite, type) | writer (pos, suite, type) | before -> after | diff | +gained/-lost | McNemar p |")
    print("|---|---|---|---|---|---|")
    for diff, p, g, l, b, af, v, w in sorted(one_row, key=lambda x: x[0])[: a.top]:
        vt = "2s" if v["two_step"] else "1s"
        wt = "2s" if w["two_step"] else "1s"
        print(
            f"| e{v['env']}/ds{v['ds']} (k={v['pos']}, {v['suite']}, {vt}) | "
            f"e{w['env']}/ds{w['ds']} (k={w['pos']}, {w['suite']}, {wt}) | "
            f"{b:.0f} -> {af:.0f} | {diff:+.0f} | +{g}/-{l} | {p:.4f} |"
        )


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, fn in (("routing", cmd_routing), ("splits", cmd_splits)):
        s = sub.add_parser(name)
        s.add_argument("--mem", required=True)
        s.add_argument("--order", required=True)
        s.add_argument("--ds_to_env", default=None)
        s.add_argument("--n_slots", type=int, default=65536)
        if name == "routing":
            s.add_argument("--first_n", type=int, default=10)
        else:
            s.add_argument("--meta", required=True)
            s.add_argument("--spec", default=None)
            s.add_argument("--top", type=int, default=15)
        s.set_defaults(fn=fn)
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
