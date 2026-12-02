#!/usr/bin/env python
"""Success of value-swap rollouts (ext_value_swap.py), and where a writer's updates fall in a victim's reads.

success   Per run: successes, first-grasp misses and exact two-sided McNemar tests against the reference runs. Runs are
          paired by episode (pinned layouts). A miss: after the first close command the fingers end up less than --width
          apart (a held 3 cm object leaves ~0.029 m; the threshold was chosen on task 3's rollouts).
exposure  Share of a victim task's reads on slots the writer updated, by tower and by the victim's usefulness band
          (core u >= 1, mid 0.25 <= u < 1, tail u < 0.25), mean over sites.

  python scripts/vla_analysis/ext_swap_report.py success --ref before=<dir> --ref after=<dir> [--run name=<dir> ...]
  python scripts/vla_analysis/ext_swap_report.py exposure --mem outputs/analysis/ext20/memory --pair 3,11 [--pair ...]
"""

import argparse
import json
import os
from math import comb, sqrt

import numpy as np
from ext_veto import boundary, load


def episodes(run_dir, width):
    out = []
    with open(os.path.join(run_dir, "index.json")) as f:
        index = json.load(f)["episodes"]
    for e in index:
        with np.load(os.path.join(run_dir, f"ep{e['ep']:03d}.npz")) as d:
            closing = np.where(d["actions"][:, 6] > 0)[0]
            miss = False
            if len(closing):
                i = max(int(np.searchsorted(d["call_steps"], closing[0])) - 1, 0)
                j = min(i + 2, len(d["states"]) - 1)
                miss = float(np.abs(d["states"][j, 7:9]).sum()) < width
        out.append((bool(e["success"]), miss))
    return out


def mcnemar(x, y):
    a = sum(p and not q for p, q in zip(x, y, strict=False))
    c = sum(q and not p for p, q in zip(x, y, strict=False))
    n = a + c
    p = min(1.0, 2 * sum(comb(n, k) for k in range(min(a, c) + 1)) / 2**n) if n else 1.0
    return a, c, p


def success(a):
    specs = [s.split("=", 1) for s in (a.ref + (a.run or []))]
    data = {name: episodes(d, a.width) for name, d in specs}
    refs = [s.split("=", 1)[0] for s in a.ref]
    for name, eps in data.items():
        s, m = [x[0] for x in eps], [x[1] for x in eps]
        p = sum(s) / len(s)
        line = f"{name:34s} {sum(s):3d}/{len(s)} ({100 * p:.0f}% +-{100 * sqrt(p * (1 - p) / len(s)):.0f}) miss {sum(m)}"
        for r in refs:
            if r == name:
                continue
            n = min(len(eps), len(data[r]))
            x, y, pv = mcnemar(s[:n], [v[0] for v in data[r][:n]])
            line += f" | vs {r}: +{x}/-{y} p={pv:.3f}"
        print(line)


def exposure(a):
    for pair in a.pair:
        victim, writer = (int(x) for x in pair.split(","))
        reads, _ = load(a.mem, victim, a.n_slots)
        _, upd = load(a.mem, writer, a.n_slots)
        parts = []
        for tower, key in (("expert", "lm_expert"), ("VLM", "text_model")):
            acc = []
            for m in (m for m in reads if key in m):
                r, w = reads[m], upd[m] > 0
                u = r / boundary(r)
                acc.append([r[w & c].sum() / r.sum() for c in (u >= 1, (u >= 0.25) & (u < 1), u < 0.25)])
            core, mid, tail = 100 * np.mean(acc, 0)
            parts.append(f"{tower} core {core:.1f}% mid {mid:.1f}% tail {tail:.1f}%")
        print(f"task {victim}'s reads on slots task {writer} updated: " + "; ".join(parts))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("success")
    s.add_argument("--ref", action="append", required=True, help="name=dir, a reference run (repeatable)")
    s.add_argument("--run", action="append", help="name=dir (repeatable)")
    s.add_argument("--width", type=float, default=0.02)
    s.set_defaults(fn=success)
    e = sub.add_parser("exposure")
    e.add_argument("--mem", required=True)
    e.add_argument("--pair", action="append", required=True, help="victim,writer (repeatable)")
    e.add_argument("--n_slots", type=int, default=65536)
    e.set_defaults(fn=exposure)
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
