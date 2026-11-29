#!/usr/bin/env python
"""Protection statistics and loss drift of a sequential memory run (research_log2 Entry 5's pre-registered reads).

Reads local copies of a run's small outputs (rsync from runs/<NAME>/seq/ on the cluster):
  <mem>/memory_by_task/memory_usage_task_<t>.json   per site (memory module), per slot: reads during task t's training
  <mem>/state/sequential_state_latest.pt            the final boundary's loss_baseline, loss_eval_history and
                                                    protect_usefulness (the u(s) store)

Sites that share one value table have one protection store (the run max-merges their u vectors), so everything is
per table: a task's core on a table is the union of its core-50 sets (the fewest slots, hottest first, carrying half
the read mass; with protect_u_norm=corefrac exactly the slots it sets to u = 1) at the table's sites. The tables are
read off the final store (sites with identical u vectors). Then, for task K in the training order:
  - omega_K: the share of task K's read mass at a site outside the union of tasks 1..K-1's cores on its table;
  - protected fraction: the share of a table inside that union (what the write rule protects while K trains);
  - pairwise overlap m(i, j), i < j: the share of task j's read mass at a site inside task i's core on its table.
    With independent pairs, omega_K = prod_i (1 - m(i, K)) ~ (1 - mean m)^(K-1).
Means over sites (omega, m) or tables (protected fraction), for the VLM and expert towers and both.

Loss: the just-trained flow-matching MSE of each task (loss_baseline) against its position K, and its drift to the
final boundary (final / just-trained - 1) against the number of tasks trained after it.

  python scripts/vla_analysis/ext_memory_stats.py --mem outputs/analysis/ext20/memory --order '[26,59,...]'
"""

import argparse
import json
import os
from statistics import mean

import numpy as np


def load_reads(path, task, n_slots):
    """{site: np.array(n_slots) of read counts} for one task."""
    with open(path) as f:
        d = json.load(f)["per_module"]
    out = {}
    for mod, by_task in d.items():
        r = np.zeros(n_slots, dtype=np.float64)
        for slot, st in by_task[f"task_{task}"].items():
            r[int(slot.rsplit("_", 1)[-1])] = st.get("total_accesses", 0)
        out[mod] = r
    return out


def core50(r):
    """Boolean mask of the core-50 set (ties at the boundary count included, as the corefrac store's u = 1 does)."""
    tot = r.sum()
    if tot <= 0:
        return np.zeros_like(r, dtype=bool)
    s = np.sort(r)[::-1]
    k = min(int(np.searchsorted(np.cumsum(s), 0.5 * tot)), s.size - 1)
    return r >= s[k]


def short(m):
    return ("V" if "text_model" in m else "E") + m.rsplit(".", 1)[-1]


def fmt(x, w=6, p=3):
    return f"{x:{w}.{p}f}" if x is not None else " " * (w - 2) + "--"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mem", required=True)
    ap.add_argument("--order", required=True)
    ap.add_argument("--n_slots", type=int, default=65536)
    a = ap.parse_args()
    order = json.loads(a.order)
    K = len(order)
    reads = [
        load_reads(os.path.join(a.mem, "memory_by_task", f"memory_usage_task_{t}.json"), t, a.n_slots)
        for t in order
    ]
    mods = list(reads[0])
    groups = {
        "VLM": [m for m in mods if "text_model" in m],
        "expert": [m for m in mods if "lm_expert" in m],
        "all": mods,
    }
    state, store = {}, {}
    sp = os.path.join(a.mem, "state", "sequential_state_latest.pt")
    if os.path.exists(sp):
        import torch

        state = torch.load(sp, map_location="cpu", weights_only=False)
        store = {m: v.numpy() for m, v in (state.get("protect_usefulness") or {}).items()}
    tables = []
    for m in mods:
        for tb in tables:
            if m in store and tb[0] in store and np.array_equal(store[m], store[tb[0]]):
                tb.append(m)
                break
        else:
            tables.append([m])
    table_of = {m: i for i, tb in enumerate(tables) for m in tb}
    cores = [[np.logical_or.reduce([core50(r[m]) for m in tb]) for tb in tables] for r in reads]

    omega = {g: [] for g in groups}
    prot = {g: [] for g in groups}
    for k in range(K):
        unions = [np.zeros(a.n_slots, dtype=bool) for _ in tables]
        for i in range(k):
            for ti in range(len(tables)):
                unions[ti] |= cores[i][ti]
        for g, ms in groups.items():
            omega[g].append(
                mean(float(reads[k][m][~unions[table_of[m]]].sum() / reads[k][m].sum()) for m in ms)
            )
            prot[g].append(mean(float(unions[ti].mean()) for ti in sorted({table_of[m] for m in ms})))
    pair = {g: np.full((K, K), np.nan) for g in groups}
    for g, ms in groups.items():
        for j in range(K):
            for i in range(j):
                pair[g][i, j] = mean(
                    float(reads[j][m][cores[i][table_of[m]]].sum() / reads[j][m].sum()) for m in ms
                )
    mbar = {g: float(np.nanmean(pair[g])) for g in groups}
    pred = {g: [float(np.prod([1 - pair[g][i, k] for i in range(k)])) for k in range(K)] for g in groups}
    core_size = {
        g: mean(float(cores[t][ti].mean()) for t in range(K) for ti in sorted({table_of[m] for m in ms}))
        for g, ms in groups.items()
    }

    print("## Memory protection statistics\n")
    print(
        "Value tables (sites sharing one store): "
        + ", ".join("+".join(short(m) for m in tb) for tb in tables)
        + "."
    )
    print(
        f"Mean core size per task (share of a {a.n_slots}-slot table): "
        + ", ".join(f"{g} {100 * core_size[g]:.2f}%" for g in groups)
        + ". Mean pairwise overlap m: "
        + ", ".join(f"{g} {mbar[g]:.3f}" for g in groups)
        + ".\n"
    )
    print(
        "| K | task | omega_K VLM | omega_K expert | omega_K all | pairwise prediction (all) | (1-m)^(K-1) (all) "
        "| protected VLM | protected expert |"
    )
    print("|---|---|---|---|---|---|---|---|---|")
    for k in range(K):
        print(
            f"| {k + 1} | {order[k]} | {fmt(omega['VLM'][k])} | {fmt(omega['expert'][k])} | {fmt(omega['all'][k])} | "
            f"{fmt(pred['all'][k])} | {fmt((1 - mbar['all']) ** k)} | {fmt(prot['VLM'][k])} | {fmt(prot['expert'][k])} |"
        )
    if store:
        allu = [np.logical_or.reduce([cores[i][ti] for i in range(K)]) for ti in range(len(tables))]
        print(
            "\nCheck against the run's own store after the last boundary (share of a table at u = 1 / union of all "
            "cores computed here): "
            + ", ".join(
                f"{'+'.join(short(m) for m in tb)} {float((store[tb[0]] >= 1.0).mean()):.4f}/{float(allu[ti].mean()):.4f}"
                for ti, tb in enumerate(tables)
                if tb[0] in store
            )
        )

    base = {int(k): float(v) for k, v in (state.get("loss_baseline") or {}).items()}
    hist = state.get("loss_eval_history") or []
    if base and hist:
        final = {int(k): float(v) for k, v in hist[-1]["per_task"].items()}
        print("\n## Loss: just-trained MSE by position, and drift to the final boundary\n")
        print("| K | task | just-trained MSE | final MSE | drift % | tasks after |")
        print("|---|---|---|---|---|---|")
        drifts = []
        for k, e in enumerate(order):
            if e in base and e in final:
                dr = 100 * (final[e] - base[e]) / base[e]
                drifts.append((K - 1 - k, dr))
                print(f"| {k + 1} | {e} | {base[e]:.4f} | {final[e]:.4f} | {dr:+.1f} | {K - 1 - k} |")
        prior = [(n, d) for n, d in drifts if n > 0]
        x = np.array([n for n, _ in prior], dtype=float)
        y = np.array([d for _, d in prior])
        slope = float(np.polyfit(x, y, 1)[0]) if len(x) > 1 else float("nan")
        b = [base[e] for e in order if e in base]
        bslope = float(np.polyfit(np.arange(1, len(b) + 1), b, 1)[0]) if len(b) > 1 else float("nan")
        h = len(b) // 2
        print(
            f"\n- drift over the {len(prior)} earlier tasks: mean {y.mean():+.1f}%, median {float(np.median(y)):+.1f}%; "
            f"slope {slope:+.2f} points per task trained after"
        )
        print(
            f"- just-trained MSE: first {h} tasks {mean(b[:h]):.4f}, last {len(b) - h} {mean(b[h:]):.4f}; "
            f"slope {bslope:+.5f} per position"
        )


if __name__ == "__main__":
    main()
