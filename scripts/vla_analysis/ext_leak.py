#!/usr/bin/env python
"""The protection leak of a sequential memory run, against the retention triangle (research_log2 Entries 5-6).

In rank mode the update set is the top tfidf_top_t read slots per site by TF-IDF x (1 - u)^beta, so a batch that
reads fewer unprotected slots than tfidf_top_t fills the set with protected (u = 1, score 0) slots. For each task j
(after the first), the leak is the share of its update events (memory_by_task/memory_usage_task_<t>.json) on slots
inside the union of the cores of tasks 1..j-1 on the same value table (core and table as in ext_memory_stats.py,
which reproduces the run's own store). Each row j of the triangle (tri/s<seed>/b<row>.json) gives the mean change of
tasks 1..j-1 from row j-1 to row j (paired seeds), set against task j's leak.

  python scripts/vla_analysis/ext_leak.py --mem outputs/analysis/ext20/memory --order '[26,59,...]' \
      [--prior_mem outputs/analysis/ext20/memory --first_task 16]

--prior_mem/--first_task: for a run resumed from another run's boundary (cell_s2_ext20v6_rand1_hv15), whose
memory_by_task/ holds only tasks first_task..K: the earlier tasks' reads (their cores) come from --prior_mem, and the
triangle rows before first_task are read from --prior_mem's tri/ as well.
"""

import argparse
import glob
import json
import os
import re
from statistics import mean

import numpy as np
import torch
from ext_memory_stats import core50


def load(path, task, n_slots):
    with open(path) as f:
        d = json.load(f)["per_module"]
    r, u = {}, {}
    for mod, by_task in d.items():
        a, b = np.zeros(n_slots), np.zeros(n_slots)
        for slot, st in by_task[f"task_{task}"].items():
            s = int(slot.rsplit("_", 1)[-1])
            a[s], b[s] = st.get("total_accesses", 0), st.get("total_updates", 0)
        r[mod], u[mod] = a, b
    return r, u


def load_rows(mem):
    rows = {}
    for f in glob.glob(os.path.join(mem, "tri", "s*", "b*.json")):
        r = int(re.search(r"b(\d+)\.json$", f).group(1))
        with open(f) as fh:
            d = json.load(fh)
        for env, by_seed in d["results"].items():
            for seed, v in by_seed.items():
                rows.setdefault(r, {}).setdefault(int(env), {})[int(seed)] = float(v["pc"])
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mem", required=True)
    ap.add_argument("--order", required=True)
    ap.add_argument("--prior_mem", default=None)
    ap.add_argument(
        "--first_task", type=int, default=1, help="1-based position of the first task trained in --mem"
    )
    ap.add_argument("--n_slots", type=int, default=65536)
    a = ap.parse_args()
    order = json.loads(a.order)
    n = len(order)
    src = [a.mem if k + 1 >= a.first_task else a.prior_mem for k in range(n)]
    data = [
        load(os.path.join(src[k], "memory_by_task", f"memory_usage_task_{t}.json"), t, a.n_slots)
        for k, t in enumerate(order)
    ]
    mods = list(data[0][0])
    st = torch.load(
        os.path.join(a.mem, "state", "sequential_state_latest.pt"), map_location="cpu", weights_only=False
    )
    store = {m: v.numpy() for m, v in st["protect_usefulness"].items()}
    tables = []
    for m in mods:
        for tb in tables:
            if np.array_equal(store[m], store[tb[0]]):
                tb.append(m)
                break
        else:
            tables.append([m])
    tab = {m: i for i, tb in enumerate(tables) for m in tb}
    cores = [[np.logical_or.reduce([core50(data[k][0][m]) for m in tb]) for tb in tables] for k in range(n)]

    rows = load_rows(a.mem)
    if a.prior_mem:
        for r, v in load_rows(a.prior_mem).items():
            if r < a.first_task:
                rows.setdefault(r, v)

    print("## Protection leak and the retention triangle\n")
    print(
        "| row | task | leak (share of its update events on u = 1 slots) | mean change of earlier tasks | worst |"
    )
    print("|---|---|---|---|---|")
    xs, ys = [], []
    for j in range(max(1, a.first_task - 1), n):
        ev = sum(data[j][1][m].sum() for m in mods)
        inn = sum(
            data[j][1][m][np.logical_or.reduce([cores[i][tab[m]] for i in range(j)])].sum() for m in mods
        )
        leak = 100 * inn / ev
        ch = []
        for i in range(j):
            p, q = rows.get(j, {}).get(order[i], {}), rows.get(j + 1, {}).get(order[i], {})
            sd = sorted(set(p) & set(q))
            if sd:
                ch.append(mean(q[s] - p[s] for s in sd))
        if ch:
            xs.append(leak)
            ys.append(mean(ch))
            print(f"| {j + 1} | {order[j]} | {leak:.2f}% | {mean(ch):+.1f} | {min(ch):+.0f} |")
        else:
            print(f"| {j + 1} | {order[j]} | {leak:.2f}% | -- | -- |")
    if len(xs) > 2:
        x, y = np.array(xs), np.array(ys)
        print(
            f"\nCorrelation of leak with the row's mean change: {np.corrcoef(x, y)[0, 1]:+.2f} ({len(x)} rows). "
            f"Rows with leak > 1%: {y[x > 1].mean():+.1f} per row ({(x > 1).sum()} rows); others "
            f"{y[x <= 1].mean():+.1f} ({(x <= 1).sum()} rows)."
        )


if __name__ == "__main__":
    main()
