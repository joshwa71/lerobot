#!/usr/bin/env python
"""Write a fused LIBERO suite (src/lerobot/envs/libero_ext/suites/<name>.json) for the sequential part of a coverage
split: its tasks in the split's order (env id = position), from libero_90 and libero_ext, each under the instruction
its dataset uses (build_libero_mix.py), so training and evaluation see the same instruction. Episodes are limited to
--max-steps (libero_10's and libero_ext's 520; libero_90's own is 400).

    python scripts/libero_tasks/make_mix_suite.py --split scripts/libero_tasks/coverage_split_s0.json --name libero_mix_s0
"""

import argparse
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", type=Path, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--max-steps", type=int, default=520)
    a = ap.parse_args()
    split = json.loads(a.split.read_text())
    # the dataset's instruction: libero_90's file-name wordings are renamed to the BDDL wording (build_libero_mix.py)
    rename = {
        e["dataset_task"]: e["language"]
        for e in split["pretrain"] + split["order"]
        if e["suite"] == "libero_90" and e["dataset_task"].lower() != e["language"]
    }
    ext = {
        t["name"]: t
        for t in json.loads((REPO / "src/lerobot/envs/libero_ext/suite.json").read_text())["tasks"]
    }
    tasks = []
    for e in split["order"]:
        if e["suite"] == "libero_90":
            files = {"bddl_file": e["name"] + ".bddl", "init_file": e["name"] + ".pruned_init"}
        else:
            files = {"bddl_file": ext[e["name"]]["bddl_file"], "init_file": ext[e["name"]]["init_file"]}
        language = rename.get(e["dataset_task"], e["dataset_task"])
        tasks.append({"name": e["name"], "suite": e["suite"], "language": language, **files})
    out = REPO / "src/lerobot/envs/libero_ext/suites" / f"{a.name}.json"
    spec = {"name": a.name, "split": str(a.split), "max_steps": a.max_steps, "tasks": tasks}
    out.write_text(json.dumps(spec, indent=1) + "\n")
    print(f"{out}: {len(tasks)} tasks")


if __name__ == "__main__":
    main()
