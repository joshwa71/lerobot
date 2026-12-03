#!/usr/bin/env python
"""Split libero_90 + libero_ext into a pretraining set and a sequential set with full coverage.

Every primitive, subject, target and arena that a sequential task's goal uses must appear in at least --cover
pretraining tasks; distractors do not count. Read from each task's BDDL goal:
  primitive  the goal predicate (On, In, Open, Close, TurnOn, TurnOff, Lifted);
  subject    the object moved, or the fixture opened / turned on (first argument, by object category);
  target     the receiver (second argument); a placement relative to a table region ("in front of the plate") counts as
             its reference object, and the dining-set mat as the dining set;
  arena      the BDDL problem class (kitchen, living-room or study tabletop, plain tabletop, coffee table, floor).
Only tasks with demonstrations are used, each under its instruction in its dataset: the libero_90 dataset
(jesbu1/libero_90_lerobot) has no episodes of LIVING_ROOM_SCENE2 "pick up the butter and put it in the basket", and
words four tasks as their file names do. It also pools the episodes of task files that share an instruction (12
instructions, 2-3 files each) with no scene label, so tasks sharing a dataset instruction go to the same side, and only
to pretraining: a sequential task must be one env with its own episodes. The sequential set keeps --two_step two-step
tasks and --seq_ext libero_ext tasks. Among the splits that satisfy this, one is drawn at random (a random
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


def dataset_tasks(path):
    import pandas as pd

    return {str(s).strip().lower(): str(s) for s in pd.read_parquet(path).index}


def load(l90_tasks, ext_tasks):
    """Tasks with demonstrations, each with "dataset_task": its instruction in its dataset."""
    l90, ext = dataset_tasks(l90_tasks), dataset_tasks(ext_tasks)
    with open(os.path.expanduser("~/.libero/config.yaml")) as f:
        bddl_root = yaml.safe_load(f)["bddl_files"]
    tasks = []
    for p in sorted(glob.glob(os.path.join(bddl_root, "libero_90", "*.bddl"))):
        d = parse(p)
        name = os.path.basename(p)[:-5]
        by_file = re.sub(r"^[A-Z_]+SCENE\d+_", "", name).replace("_", " ").lower()
        ds = l90.get(d["lang"]) or l90.get(by_file)
        if ds is None:
            continue
        d.update(suite="libero_90", name=name, two_step=d["n_steps"] > 1, dataset_task=ds)
        tasks.append(d)
    with open(os.path.join(REPO, "src/lerobot/envs/libero_ext/suite.json")) as f:
        suite = json.load(f)["tasks"]
    for i, s in enumerate(suite):
        d = parse(os.path.join(REPO, "src/lerobot/envs/libero_ext/files", s["bddl_file"]))
        d.update(
            suite="libero_ext",
            name=s["name"],
            task_index=i,
            two_step=s["kind"] == 2,
            dataset_task=ext[d["lang"]],
        )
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
    ap.add_argument("--l90_tasks", default=os.path.join(REPO, "outputs/libero_90/meta/tasks.parquet"))
    ap.add_argument("--ext_tasks", default=os.path.join(REPO, "outputs/libero_ext_v6/meta/tasks.parquet"))
    a = ap.parse_args()
    tasks = load(a.l90_tasks, a.ext_tasks)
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
    by_task = collections.defaultdict(list)
    for i, d in enumerate(tasks):
        by_task[d["dataset_task"]].append(i)
    shared = np.zeros(n)
    for group in by_task.values():
        if len(group) > 1:
            shared[group] = 1.0
    add(shared, 0, 0)  # tasks sharing a dataset instruction stay in pretraining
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
        out = {
            "suite": d["suite"],
            "name": d["name"],
            "language": d["lang"],
            "dataset_task": d["dataset_task"],
            "two_step": d["two_step"],
        }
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
