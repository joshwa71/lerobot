#!/usr/bin/env python3
"""Score held-out routing audits (memory_by_task/) on the seq40 collision buckets.

Given one or more run directories containing `memory_by_task/memory_usage_task_<ds>.json`,
computes per-tower (VLM, Expert, All) and per-site routing metrics over the first 40 tasks
of `coverage_split_s0.json`:
  1. Capacity health per site: mean core50, min core50, min-task effnum (1 / sum p^2).
  2. Pairwise weighted read IoU (wIoU) across all 780 task pairs split by:
     - exact same scene (n = 15; libero_90 n = 12, libero_ext n = 3)
     - different scene, same libero_90 arena (KITCHEN / LIVING_ROOM / STUDY, n = 76)
     - all remaining non-same-arena background pairs (n = 689)
  3. Individual VLM and Expert wIoU on the top seq40 colliding task pairs.

Usage:
  python scripts/vla_analysis/probe_collision_routing.py outputs/analysis/seq40 [other_audit_dir ...]
"""

import argparse
import json
import os
import re
from pathlib import Path

import numpy as np

SEQ40_DS_IDS = [
    113, 57, 116, 62, 77, 52, 25, 106, 41, 132,
    127, 22, 63, 67, 12, 74, 43, 59, 81, 10,
    58, 102, 83, 78, 124, 76, 72, 100, 1, 122,
    9, 51, 98, 94, 34, 70, 66, 48, 93, 104,
]

VLM_SITES = [("V5", 5), ("V7", 7), ("V9", 9), ("V11", 11), ("V13", 13)]
EXP_SITES = [("E4", 4), ("E6", 6), ("E8", 8), ("E10", 10), ("E12", 12), ("E14", 14)]

KEY_PAIRS = [
    (16, 17, "LIVING_ROOM_SCENE4 mirror bowls (-94)"),
    (6, 34, "KITCHEN_SCENE2 middle vs stack front bowl (-67)"),
    (30, 36, "STUDY_SCENE4 middle vs left book (-67)"),
    (12, 26, "KITCHEN_SCENE1<-10 open vs close top drawer (-58)"),
    (19, 28, "LIVING_ROOM_SCENE5<-6 yw-mug/right vs white-mug (-43)"),
    (28, 31, "LIVING_ROOM_SCENE6<-5 white-mug vs red-mug/right (-36)"),
    (8, 28, "LIVING_ROOM_SCENE6 red-mug vs white-mug (-31)"),
    (8, 31, "LIVING_ROOM_SCENE6<-5 red-mug/plate vs red-mug/right (-29)"),
    (14, 26, "KITCHEN_SCENE10 butter-in-top vs close-top+bowl (-27)"),
    (8, 19, "LIVING_ROOM_SCENE6<-5 red-mug vs yw-mug/right (-25)"),
    (11, 37, "KITCHEN_SCENE4 wine vs bowl in bottom drawer (-25)"),
    (19, 31, "LIVING_ROOM_SCENE5 compatible right-plate (+25)"),
]


def get_scene(item: dict) -> str:
    name = item["name"]
    if item["suite"] == "libero_ext":
        return re.match(r"^(S\d+)_", name).group(1)
    return re.match(r"^([A-Z_]+_SCENE\d+)_", name).group(1)


def get_arena(item: dict) -> str:
    if item["suite"] == "libero_ext":
        return "libero_ext"
    return re.match(r"^([A-Z_]+)_SCENE\d+_", item["name"]).group(1)


def load_site_profile(mem_dir: Path, ds_id: int, tower: str, layer: int, n_slots: int) -> np.ndarray:
    path = mem_dir / "memory_by_task" / f"memory_usage_task_{ds_id}.json"
    if not path.is_file():
        path = mem_dir / f"memory_usage_task_{ds_id}.json"
    data = json.loads(path.read_text())
    prefix = (
        f"model.vlm_with_expert.vlm.model.text_model.layers.{layer}"
        if tower == "vlm"
        else f"model.vlm_with_expert.lm_expert.layers.{layer}"
    )
    node = data["per_module"][prefix]
    slots = node[next(iter(node))]
    arr = np.zeros(n_slots, dtype=np.float64)
    for sk, st in slots.items():
        val = st.get("total_accesses", 0.0)
        if val:
            arr[int(sk.rsplit("_", 1)[1])] = float(val)
    total = arr.sum()
    return arr / total if total > 0 else arr


def wiou(p: np.ndarray, q: np.ndarray) -> float:
    denom = np.maximum(p, q).sum()
    return float(np.minimum(p, q).sum() / denom) if denom > 0 else 0.0


def score_run(run_dir: Path, order: list[dict], n_slots: int) -> None:
    print(f"\n{'=' * 78}\nRUN: {run_dir}\n{'=' * 78}")
    all_sites = [("vlm", name, li) for name, li in VLM_SITES] + [
        ("expert", name, li) for name, li in EXP_SITES
    ]
    profiles: dict[tuple[str, int], list[np.ndarray]] = {}
    print(f"\n1) Per-site capacity over 40 tasks (bank = {n_slots}):")
    print(f"  {'Site':6s} | {'mean core50':>11s} | {'min core50':>10s} | {'mean effnum':>11s} | {'min effnum':>10s}")
    for tower, sname, li in all_sites:
        t_profs = [load_site_profile(run_dir, ds_id, tower, li, n_slots) for ds_id in SEQ40_DS_IDS]
        profiles[(tower, li)] = t_profs
        c50s, effs = [], []
        for p in t_profs:
            s = np.sort(p)[::-1]
            c50s.append(int(np.searchsorted(np.cumsum(s), 0.5)) + 1)
            effs.append(float(1.0 / max((p ** 2).sum(), 1e-12)))
        print(f"  {sname:6s} | {np.mean(c50s):11.0f} | {min(c50s):10d} | {np.mean(effs):11.0f} | {min(effs):10.0f}")

    scenes = [get_scene(it) for it in order]
    arenas = [get_arena(it) for it in order]

    pair_ious: dict[tuple[int, int], tuple[float, float, float]] = {}
    for i in range(40):
        for j in range(i + 1, 40):
            v_iou = float(np.mean([wiou(profiles[("vlm", li)][i], profiles[("vlm", li)][j]) for _, li in VLM_SITES]))
            e_iou = float(np.mean([wiou(profiles[("expert", li)][i], profiles[("expert", li)][j]) for _, li in EXP_SITES]))
            a_iou = (len(VLM_SITES) * v_iou + len(EXP_SITES) * e_iou) / (len(VLM_SITES) + len(EXP_SITES))
            pair_ious[(i, j)] = (v_iou, e_iou, a_iou)

    buckets = [
        ("All 780 pairs", lambda i, j: True),
        ("Exact same scene (all)", lambda i, j: scenes[i] == scenes[j]),
        ("  Exact same scene (libero_90)", lambda i, j: scenes[i] == scenes[j] and order[i]["suite"] == "libero_90"),
        ("  Exact same scene (libero_ext)", lambda i, j: scenes[i] == scenes[j] and order[i]["suite"] == "libero_ext"),
        ("Diff scene, same l90 arena", lambda i, j: scenes[i] != scenes[j] and arenas[i] == arenas[j] and order[i]["suite"] == "libero_90"),
        ("Non-same-arena background", lambda i, j: scenes[i] != scenes[j] and not (arenas[i] == arenas[j] and order[i]["suite"] == "libero_90")),
    ]
    print("\n2) Pairwise weighted read IoU by scene relationship:")
    print(f"  {'Bucket':34s} | {'n':>4s} | {'VLM wIoU':>9s} | {'Exp wIoU':>9s} | {'All wIoU':>9s}")
    for bname, pred in buckets:
        vals = [v for (i, j), v in pair_ious.items() if pred(i, j)]
        vm = float(np.mean([x[0] for x in vals]))
        em = float(np.mean([x[1] for x in vals]))
        am = float(np.mean([x[2] for x in vals]))
        print(f"  {bname:34s} | {len(vals):4d} | {vm:9.4f} | {em:9.4f} | {am:9.4f}")

    print("\n3) Key seq40 colliding pairs (and compatible control):")
    print(f"  {'Pair':10s} | {'VLM wIoU':>9s} | {'Exp wIoU':>9s} | {'All wIoU':>9s} | Description")
    for i, j, desc in KEY_PAIRS:
        v_iou, e_iou, a_iou = pair_ious[(min(i, j), max(i, j))]
        print(f"  e{i:02d}..e{j:02d}   | {v_iou:9.4f} | {e_iou:9.4f} | {a_iou:9.4f} | {desc}")


def main() -> None:
    repo = Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="Run or audit directories containing memory_by_task/")
    ap.add_argument("--split", default=str(repo / "scripts/libero_tasks/coverage_split_s0.json"))
    ap.add_argument("--n-slots", type=int, default=65536)
    args = ap.parse_args()

    order = json.loads(Path(args.split).read_text())["order"][:40]
    for r in args.runs:
        score_run(Path(r), order, args.n_slots)


if __name__ == "__main__":
    main()
