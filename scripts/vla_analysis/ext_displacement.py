#!/usr/bin/env python
"""How far memory value slots moved between two checkpoints, weighted by victim tasks' reads (pi05's e53_drift "delivered
damage", with the shared tables resolved). Prints per value table the share of slots moved and the mean movement of the
moved ones (absolute, and relative to the slot's size), then per victim the read-mass-weighted |dv| / |v| by band of the
victim's own read mass: core (0-50%), shoulder (50-90%), tail (90-100%), and over all of its reads.

  python scripts/vla_analysis/ext_displacement.py --before <pretrained_model> --after <pretrained_model> \\
      --mem outputs/analysis/ext20/memory --victims 3,47,5
"""

import argparse
import os

import numpy as np
import torch
from ext_value_swap import TABLES
from ext_veto import load
from safetensors import safe_open


def tables(path):
    out = {}
    with safe_open(os.path.join(path, "model.safetensors"), framework="pt") as f:
        for n, (k, _) in TABLES.items():
            out[n] = (f.get_tensor(k + "down").flatten(1), f.get_tensor(k + "up").flatten(1))
    return out


def movement(before, after):
    """{table: (|dv| per slot, |v| per slot before)}."""
    a, b = tables(before), tables(after)
    out = {}
    for n, (d0, u0) in a.items():
        d1, u1 = b[n]
        dv = torch.sqrt(((d1 - d0) ** 2).sum(1) + ((u1 - u0) ** 2).sum(1)).numpy()
        v = torch.sqrt((d0**2).sum(1) + (u0**2).sum(1)).numpy()
        out[n] = (dv, v)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--before", required=True)
    p.add_argument("--after", required=True)
    p.add_argument("--mem", required=True)
    p.add_argument("--victims", required=True, help="comma list of task ids")
    a = p.parse_args()
    mv = movement(a.before, a.after)
    for n, (dv, v) in mv.items():
        m = dv > 0
        print(
            f"{n:6s} moved {100 * m.mean():.1f}%  mean |dv| {dv[m].mean():.3f}  relative {np.mean(dv[m] / np.maximum(v[m], 1e-9)):.2f}"
        )
    for t in (int(x) for x in a.victims.split(",")):
        reads, _ = load(a.mem, t, 65536)
        acc = {k: [] for k in ("core", "shoulder", "tail", "all")}
        for n, (_, sites) in TABLES.items():
            dv, v = mv[n]
            rel = dv / np.maximum(v, 1e-9)
            for s in sites:
                r = reads[s]
                o = np.argsort(-r, kind="stable")
                c = np.cumsum(r[o]) / r.sum()
                for band, lo, hi in (("core", -1, 0.5), ("shoulder", 0.5, 0.9), ("tail", 0.9, 1.01)):
                    k = o[(c > lo) & (c <= hi)]
                    acc[band].append((rel[k] * r[k]).sum() / max(r[k].sum(), 1e-9))
                acc["all"].append((rel * r).sum() / r.sum())
        print(f"task {t}: " + "  ".join(f"{k} {100 * np.mean(x):.1f}%" for k, x in acc.items()))


if __name__ == "__main__":
    main()
