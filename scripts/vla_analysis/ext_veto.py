#!/usr/bin/env python
"""Hard-veto thresholds and write exposure of a sequential memory run (research_log2 Entry 6).

With protect_u_norm=corefrac, task t's usefulness of slot s is u_t(s) = min(1, count_t(s) / b_t), where b_t is the read
count at task t's core-50 boundary, and the store keeps the max over earlier tasks. --protect_hard_u=tau therefore
removes from candidacy {s : count_t(s) >= tau * b_t for some earlier task t} (tau = 1: the core-50 sets).

scan      For each tau, from one run's per-task reads (memory_by_task/), with value tables merged as in
          ext_memory_stats.py:
            covered   the share of a task's own read mass inside its own veto set (tau = 1: ~0.5);
            locked K  the share of a table vetoed while task K trains (union over tasks 1..K-1);
            left      the share of task A's read mass on slots task B updated (in this run) that the tau veto would
                      still leave writable (outside the union of the veto sets of the tasks before B).
exposure  Task A's read mass (from --reads) on slots that task B updated in each run of --runs, split by A's own
          usefulness band: core (u = 1), mid (tau <= u < 1) and tail (u < tau). The per-site shares are averaged
          over sites, as in ext_bleed.py.

  python scripts/vla_analysis/ext_veto.py scan --mem outputs/analysis/ext20/memory \
      --order '[26,59,...]' --pair 3,11 [--taus 1,0.5,0.25,0.1,0.05]
  python scripts/vla_analysis/ext_veto.py exposure --reads outputs/analysis/ext20/memory --pair 3,11 \
      --runs original=outputs/analysis/ext20/memory veto_u1=outputs/analysis/ext20/hv15 [--tau 0.25]
"""

import argparse
import json
import os

import numpy as np
import torch


def load(mem, task, n_slots):
    """({site: read counts}, {site: update counts}) of one task, from <mem>/memory_by_task/."""
    with open(os.path.join(mem, "memory_by_task", f"memory_usage_task_{task}.json")) as f:
        d = json.load(f)["per_module"]
    reads, updates = {}, {}
    for mod, by_task in d.items():
        r, u = np.zeros(n_slots), np.zeros(n_slots)
        for slot, st in by_task[f"task_{task}"].items():
            i = int(slot.rsplit("_", 1)[-1])
            r[i], u[i] = st.get("total_accesses", 0), st.get("total_updates", 0)
        reads[mod], updates[mod] = r, u
    return reads, updates


def boundary(r):
    """Read count at the core-50 boundary (the corefrac normaliser b_t)."""
    s = np.sort(r)[::-1]
    k = min(int(np.searchsorted(np.cumsum(s), 0.5 * r.sum())), s.size - 1)
    return s[k]


def value_tables(mem, mods):
    """Sites grouped by value table: sites with identical protection stores share a table."""
    store = torch.load(
        os.path.join(mem, "state", "sequential_state_latest.pt"), map_location="cpu", weights_only=False
    )["protect_usefulness"]
    store = {m: v.numpy() for m, v in store.items()}
    tables = []
    for m in mods:
        for tb in tables:
            if np.array_equal(store[m], store[tb[0]]):
                tb.append(m)
                break
        else:
            tables.append([m])
    return tables


def scan(a):
    order = json.loads(a.order)
    data = {t: load(a.mem, t, a.n_slots) for t in order}
    mods = list(data[order[0]][0])
    tables = value_tables(a.mem, mods)
    table_of = {m: i for i, tb in enumerate(tables) for m in tb}
    ta, tb_ = (int(x) for x in a.pair.split(",")) if a.pair else (None, None)
    ks = [int(k) for k in a.ks.split(",")]
    print(
        f"| tau | covered | locked at K = {' / '.join(map(str, ks))} |"
        + (f" task {ta}'s reads on task {tb_}'s writes left writable |" if ta is not None else "")
    )
    print("|---|---|---|" + ("---|" if ta is not None else ""))
    for tau in (float(x) for x in a.taus.split(",")):
        veto = {
            t: [
                np.logical_or.reduce([data[t][0][m] >= tau * boundary(data[t][0][m]) for m in tb])
                for tb in tables
            ]
            for t in order
        }
        cov = np.mean(
            [
                np.mean([data[t][0][m][veto[t][table_of[m]]].sum() / data[t][0][m].sum() for m in mods])
                for t in order
            ]
        )

        def union(k, veto=veto):  # veto sets of the first k tasks, per table
            return [np.logical_or.reduce([veto[order[i]][ti] for i in range(k)]) for ti in range(len(tables))]

        locked = [np.mean([x.mean() for x in union(K - 1)]) for K in ks]
        line = f"| {tau:.2f} | {cov:.2f} | {' / '.join(f'{x:.2f}' for x in locked)} |"
        if ta is not None:
            un = union(order.index(tb_))
            ra, ub = data[ta][0], data[tb_][1]
            left = np.mean([ra[m][(ub[m] > 0) & ~un[table_of[m]]].sum() / ra[m].sum() for m in mods])
            line += f" {left:.3f} |"
        print(line)


def exposure(a):
    ta, tb_ = (int(x) for x in a.pair.split(","))
    ra, _ = load(a.reads, ta, a.n_slots)
    print(
        f"Task {ta}'s read mass on slots task {tb_} updated, by task {ta}'s band (core u = 1 / mid {a.tau} <= u < 1 / "
        f"tail u < {a.tau}); mean over sites"
    )
    print(f"| run | core | mid | tail | total | slots task {tb_} updated per site |")
    print("|---|---|---|---|---|---|")
    for spec in a.runs:
        name, mem = spec.split("=", 1)
        _, ub = load(mem, tb_, a.n_slots)
        sh = {"core": [], "mid": [], "tail": []}
        nup = []
        for m, r in ra.items():
            b, tot, hit = boundary(r), r.sum(), ub[m] > 0
            core = r >= b
            mid = (r >= a.tau * b) & ~core
            for k, mask in (("core", core), ("mid", mid), ("tail", ~core & ~mid)):
                sh[k].append(r[hit & mask].sum() / tot)
            nup.append(int(hit.sum()))
        c, md, t = (np.mean(sh[k]) for k in ("core", "mid", "tail"))
        print(f"| {name} | {c:.3f} | {md:.3f} | {t:.3f} | {c + md + t:.3f} | {np.mean(nup):.0f} |")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n_slots", type=int, default=65536)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("scan")
    s.add_argument("--mem", required=True)
    s.add_argument("--order", required=True)
    s.add_argument("--pair", default=None, help="A,B: task A's reads on task B's writes")
    s.add_argument("--taus", default="1,0.5,0.25,0.1,0.05")
    s.add_argument("--ks", default="10,16,20")
    e = sub.add_parser("exposure")
    e.add_argument("--reads", required=True, help="run whose memory_by_task/ holds task A's reads")
    e.add_argument("--pair", required=True, help="A,B")
    e.add_argument("--runs", nargs="+", required=True, help="name=path, each with task B in memory_by_task/")
    e.add_argument("--tau", type=float, default=0.25)
    a = p.parse_args()
    scan(a) if a.cmd == "scan" else exposure(a)


if __name__ == "__main__":
    main()
