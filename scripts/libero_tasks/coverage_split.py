#!/usr/bin/env python
"""Split libero_90 + libero_ext (150 tasks) into a pretraining set and a sequential set with full coverage.

Every primitive, subject, target and arena that a sequential task's goal uses must appear in at least --cover
pretraining tasks; distractors do not count. Read from each task's BDDL goal:
  primitive  the goal predicate (On, In, Open, Close, TurnOn, TurnOff, Lifted);
  subject    the object moved, or the fixture opened / turned on (first argument, by object category);
  target     the receiver (second argument); a placement relative to a table region ("in front of the plate") counts as
             its reference object, and the dining-set mat as the dining set;
  arena      the BDDL problem class (kitchen, living-room or study tabletop, plain tabletop, coffee table, floor).
Tasks sharing an instruction string go to the same side, so the pretraining data can be filtered by instruction. The
sequential set keeps --two_step two-step tasks. Among the splits that satisfy this, one is drawn at random (a random
objective in a MILP, --seed), and the sequential tasks are put in a random order.

  python scripts/libero_tasks/coverage_split.py --seed 0 --out scripts/libero_tasks/coverage_split_s0.json
"""

import argparse
import collections
import glob
import json
import os
import re

import numpy as np
import yaml
from scipy.optimize import Bounds, LinearConstraint, milp

TABLES = {"kitchen_table", "living_room_table", "study_table", "main_table", "coffee_table", "table", "floor"}
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def parse(path):
    with open(path) as f:
        t = f.read()
    arena = re.search(r"\(problem\s+(\S+)\)", t).group(1)
    lang = re.search(r"\(:language\s+(.*?)\)", t).group(1).strip().lower()
    cat = {}
    for block in ("fixtures", "objects"):
        m = re.search(r"\(:" + block + r"(.*?)\n\s*\)", t, re.S)
        for line in (m.group(1) if m else "").splitlines():
            if " - " in line:
                names, c = line.strip().split(" - ")
                for n in names.split():
                    cat[n] = c.strip().rstrip(")")
    atoms = re.findall(r"\((\w+)\s+([^\s()]+)(?:\s+([^\s()]+))?\)", t[t.index("(:goal") :])

    def resolve(tok):
        name = max((n for n in cat if tok == n or tok.startswith(n + "_")), key=len)
        if cat[name] not in TABLES:
            return cat[name]
        region = re.sub(r"_?\d+", "", tok[len(name) :].strip("_")).replace("_region", "")
        if region == "dining_set_group_mat":
            return "dining_set_group"
        return re.sub(r"_(front|behind|left|right|back)$", "", region) or "table"

    el = {("arena", arena)}
    for pred, a, b in atoms:
        el |= {("primitive", pred.lower()), ("subject", resolve(a))}
        if b:
            el.add(("target", resolve(b)))
    return {"lang": lang, "arena": arena, "elements": el, "n_steps": len(atoms)}


def load():
    with open(os.path.expanduser("~/.libero/config.yaml")) as f:
        bddl_root = yaml.safe_load(f)["bddl_files"]
    tasks = []
    for p in sorted(glob.glob(os.path.join(bddl_root, "libero_90", "*.bddl"))):
        d = parse(p)
        d.update(suite="libero_90", name=os.path.basename(p)[:-5], two_step=d["n_steps"] > 1)
        tasks.append(d)
    with open(os.path.join(REPO, "src/lerobot/envs/libero_ext/suite.json")) as f:
        suite = json.load(f)["tasks"]
    for i, s in enumerate(suite):
        d = parse(os.path.join(REPO, "src/lerobot/envs/libero_ext/files", s["bddl_file"]))
        d.update(suite="libero_ext", name=s["name"], task_index=i, two_step=s["kind"] == 2)
        tasks.append(d)
    return tasks


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n_seq", type=int, default=60)
    ap.add_argument(
        "--two_step", type=int, default=30, help="two-step tasks in the sequence (-1: any number)"
    )
    ap.add_argument(
        "--seq_ext", type=int, default=-1, help="libero_ext tasks in the sequence (-1: any number)"
    )
    ap.add_argument("--cover", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    tasks = load()
    n = len(tasks)
    prov = collections.defaultdict(list)
    for i, d in enumerate(tasks):
        for e in d["elements"]:
            prov[e].append(i)
    rows, lo, hi = [], [], []

    def add(row, low, high=np.inf):
        rows.append(row)
        lo.append(low)
        hi.append(high)

    add(np.ones(n), a.n_seq, a.n_seq)
    if a.seq_ext >= 0:
        add(np.array([float(d["suite"] == "libero_ext") for d in tasks]), a.seq_ext, a.seq_ext)
    if a.two_step >= 0:
        add(np.array([float(d["two_step"]) for d in tasks]), a.two_step, a.two_step)
    for i, d in enumerate(tasks):  # x_i = 1: sequential. Each of its elements in >= cover pretraining tasks
        for e in d["elements"]:
            others = [u for u in prov[e] if u != i]
            row = np.zeros(n)
            row[others] = -1.0
            row[i] = -a.cover
            add(row, -len(others))
    by_lang = collections.defaultdict(list)
    for i, d in enumerate(tasks):
        by_lang[d["lang"]].append(i)
    for group in by_lang.values():
        for j in group[1:]:
            row = np.zeros(n)
            row[group[0]], row[j] = 1.0, -1.0
            add(row, 0, 0)
    rng = np.random.default_rng(a.seed)
    res = milp(
        c=-rng.random(n),
        constraints=LinearConstraint(np.array(rows), lo, hi),
        integrality=np.ones(n),
        bounds=Bounds(0, 1),
    )
    if res.x is None:
        raise SystemExit(f"no split satisfies the constraints ({res.message})")
    seq = [i for i in range(n) if res.x[i] > 0.5]
    pre = [i for i in range(n) if res.x[i] <= 0.5]
    cover = collections.Counter(e for i in pre for e in tasks[i]["elements"])
    worst = min(cover[e] for i in seq for e in tasks[i]["elements"])
    assert worst >= a.cover
    order = [seq[k] for k in rng.permutation(len(seq))]

    def entry(i):
        d = tasks[i]
        out = {"suite": d["suite"], "name": d["name"], "language": d["lang"], "two_step": d["two_step"]}
        if "task_index" in d:
            out["task_index"] = d["task_index"]
        return out

    summary = {
        "pretrain": dict(collections.Counter(tasks[i]["suite"] for i in pre)),
        "sequence": dict(collections.Counter(tasks[i]["suite"] for i in seq)),
        "sequence_two_step": sum(tasks[i]["two_step"] for i in seq),
        "min_cover": worst,
        "arenas_sequence": dict(collections.Counter(tasks[i]["arena"] for i in seq)),
    }
    with open(a.out, "w") as f:
        json.dump(
            {
                "args": vars(a),
                "summary": summary,
                "pretrain": [entry(i) for i in pre],
                "order": [entry(i) for i in order],
            },
            f,
            indent=1,
        )
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
