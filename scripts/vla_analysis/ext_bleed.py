#!/usr/bin/env python
"""Write bleed between the tasks of a sequential memory run, against the retention triangle's drops.

B(i, j), i < j: the share of task i's read mass at a site on slots that task j updated, weighted by how often task
j updated them (update events / max, so a slot updated once counts little), mean over sites. Read from
memory_by_task/memory_usage_task_<t>.json (reads and updates during each task's training). Printed beside the drop
in task i's success from row j-1 to row j of the triangle (tri/s<seed>/b<row>.json, mean over seeds), to see
whether the large one-task drops sit on the largest bleed.

  python scripts/vla_analysis/ext_bleed.py --mem outputs/analysis/ext20/memory --order '[26,59,...]'
"""

import argparse
import glob
import json
import os
import re
from statistics import mean

import numpy as np


def load(path, task, n_slots):
    with open(path) as f:
        d = json.load(f)["per_module"]
    reads, upds = {}, {}
    for mod, by_task in d.items():
        r = np.zeros(n_slots)
        u = np.zeros(n_slots)
        for slot, st in by_task[f"task_{task}"].items():
            s = int(slot.rsplit("_", 1)[-1])
            r[s] = st.get("total_accesses", 0)
            u[s] = st.get("total_updates", 0)
        reads[mod], upds[mod] = r, u
    return reads, upds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mem", required=True)
    ap.add_argument("--order", required=True)
    ap.add_argument("--ds_to_env", default=None, help="JSON dict mapping dataset task_index -> LIBERO env id")
    ap.add_argument("--n_slots", type=int, default=65536)
    ap.add_argument("--top", type=int, default=12)
    a = ap.parse_args()
    order = json.loads(a.order)
    ds_to_env = {int(k): int(v) for k, v in json.loads(a.ds_to_env).items()} if a.ds_to_env else None
    env_of = (lambda t: ds_to_env[t]) if ds_to_env else (lambda t: t)
    label_of = (lambda t: f"{env_of(t)}/ds{t}") if ds_to_env else (lambda t: f"{t}")
    n = len(order)
    data = [
        load(os.path.join(a.mem, "memory_by_task", f"memory_usage_task_{t}.json"), t, a.n_slots)
        for t in order
    ]
    mods = list(data[0][0])
    bleed = np.full((n, n), np.nan)
    for i in range(n):
        ri = data[i][0]
        for j in range(i + 1, n):
            uj = data[j][1]
            vals = []
            for m in mods:
                w = uj[m] / uj[m].max() if uj[m].max() > 0 else uj[m]
                vals.append(float((ri[m] * w).sum() / ri[m].sum()))
            bleed[i, j] = mean(vals)

    rows = {}
    for f in glob.glob(os.path.join(a.mem, "tri", "s*", "b*.json")):
        r = int(re.search(r"b(\d+)\.json$", f).group(1))
        with open(f) as fh:
            d = json.load(fh)
        for env, by_seed in d["results"].items():
            for seed, v in by_seed.items():
                rows.setdefault(r, {}).setdefault(int(env), {})[int(seed)] = float(v["pc"])

    def cell(r, t):
        v = rows.get(r, {}).get(env_of(t))
        return mean(v.values()) if v else None

    pairs = []
    for i in range(n):
        for j in range(i + 1, n):
            before, after = cell(j, order[i]), cell(j + 1, order[i])
            if before is None or after is None:
                continue
            pairs.append((bleed[i, j], after - before, i, j))
    if not pairs:
        print("no triangle rows")
        return
    b = np.array([p[0] for p in pairs])
    dlt = np.array([p[1] for p in pairs])
    print("## Write bleed against one-task success drops\n")
    print(
        f"{len(pairs)} (earlier task i, later task j) pairs with both rows. Bleed: mean {b.mean():.3f}, median "
        f"{np.median(b):.3f}, max {b.max():.3f}. Correlation of bleed with the success change at row j: "
        f"{np.corrcoef(b, dlt)[0, 1]:+.2f}.\n"
    )
    print("Largest drops:\n")
    print(
        "| earlier task (k) | later task (k) | success before -> after | bleed | bleed rank among i's later tasks |"
    )
    print("|---|---|---|---|---|")
    for bl, d, i, j in sorted(pairs, key=lambda p: p[1])[: a.top]:
        later = [bleed[i, jj] for jj in range(i + 1, n) if not np.isnan(bleed[i, jj])]
        rank = 1 + sum(x > bl for x in later)
        print(
            f"| {label_of(order[i])} ({i + 1}) | {label_of(order[j])} ({j + 1}) | {cell(j, order[i]):.0f} -> {cell(j + 1, order[i]):.0f} | "
            f"{bl:.3f} | {rank} of {len(later)} |"
        )
    print("\nLargest bleed:\n")
    print("| earlier task (k) | later task (k) | bleed | success change at that row |")
    print("|---|---|---|---|")
    for bl, d, i, j in sorted(pairs, key=lambda p: -p[0])[: a.top]:
        print(f"| {label_of(order[i])} ({i + 1}) | {label_of(order[j])} ({j + 1}) | {bl:.3f} | {d:+.0f} |")


if __name__ == "__main__":
    main()
