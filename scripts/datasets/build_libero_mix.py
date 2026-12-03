"""Build the pretraining or the sequential dataset of a libero_90 + libero_ext split (scripts/libero_tasks/coverage_split.py).

Both parts keep the same full task table: libero_90's 73 instructions in their source order (task_index 0-72), then
libero_ext's 60 (73-132), with the libero_90 instructions that the source words as their file names renamed to the
env's wording (so a sequential task is trained and evaluated under one instruction). A part holds the episodes of its
tasks only; every other entry of the table is empty vocabulary, as in libero_10. Built by copying the episodes
(libero_common.subset_keep_task_table) and merging the two subsets (lerobot's aggregate_datasets); then stats with
quantiles are recomputed over the result.

    python scripts/datasets/build_libero_mix.py --split scripts/libero_tasks/coverage_split_s0.json --part pretrain \
        --l90 outputs/libero_90 --ext outputs/libero_ext_v6 --out outputs/libero_mix_s0_pre --repo-id libero_mix_s0_pre

--stage all (default) does everything. On a cluster node with little scratch, run --stage subset --source libero_90, then
the same for libero_ext (deleting each source copy after its subset), then --stage merge: the merge and the checks
read only the sources' task tables (meta/), so --l90 / --ext may then point at copies of just their meta/ directory.
"""

import argparse
import collections
import json
import logging
import shutil
from pathlib import Path

import pandas as pd
from libero_common import add_quantile_stats, subset_keep_task_table, write_build_info

from lerobot.datasets.aggregate import aggregate_datasets
from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata


def rename_tasks(root: Path, mapping: dict[str, str]) -> None:
    """Rename task strings in place (task table and episode metadata); task indices are unchanged."""
    tasks = pd.read_parquet(root / "meta/tasks.parquet")
    tasks.index = pd.Index([mapping.get(t, t) for t in tasks.index], name=tasks.index.name)
    tasks.to_parquet(root / "meta/tasks.parquet")
    for f in (root / "meta/episodes").glob("*/*.parquet"):
        ep = pd.read_parquet(f)
        ep["tasks"] = [[mapping.get(t, t) for t in ts] for ts in ep["tasks"]]
        ep.to_parquet(f, index=False)


def drop_feature_fps(root: Path) -> None:
    """libero_90's converter stored fps in every feature, libero_ext does not; aggregation needs equal features."""
    p = root / "meta/info.json"
    info = json.loads(p.read_text())
    for v in info["features"].values():
        v.pop("fps", None)
    p.write_text(json.dumps(info, indent=4))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", type=Path, required=True)
    p.add_argument("--part", choices=["pretrain", "sequence"], required=True)
    p.add_argument("--l90", type=Path, required=True, help="the libero_90 dataset")
    p.add_argument("--ext", type=Path, required=True, help="the libero_ext_v6 dataset")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--repo-id", required=True)
    p.add_argument("--work", type=Path, help="scratch dir for the two subsets (default <out>.work)")
    p.add_argument("--max-episodes-per-task", type=int, help="smoke tests only")
    p.add_argument("--only-tasks", type=int, help="smoke tests only: the first N tasks of each source")
    p.add_argument("--stats-workers", type=int, default=4)
    p.add_argument("--stage", choices=["all", "subset", "merge"], default="all")
    p.add_argument("--source", choices=["libero_90", "libero_ext"], help="--stage subset: which source")
    a = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True)

    split = json.loads(a.split.read_text())
    part = split["pretrain"] if a.part == "pretrain" else split["order"]
    rename = {
        e["dataset_task"]: e["language"]
        for e in split["pretrain"] + split["order"]
        if e["suite"] == "libero_90" and e["dataset_task"].lower() != e["language"]
    }
    work = a.work or a.out.with_name(a.out.name + ".work")
    if a.stage == "all" and work.exists():
        shutil.rmtree(work)
    sources = (("libero_90", a.l90), ("libero_ext", a.ext))
    if a.stage in ("all", "subset"):
        for suite, root in sources:
            if a.stage == "all" or suite == a.source:
                make_subset(a, part, rename, suite, root, work)
        if a.stage == "subset":
            return
    merge(a, part, rename, work)


def wanted(a, part, suite):
    want = sorted({e["dataset_task"] for e in part if e["suite"] == suite})
    return want[: a.only_tasks] if a.only_tasks else want


def make_subset(a, part, rename, suite, root, work):
    sub = work / suite
    if sub.exists():
        shutil.rmtree(sub)
    want = wanted(a, part, suite)
    meta = LeRobotDatasetMetadata(root.name, root=root)
    eps = meta.episodes.select_columns(["episode_index", "tasks"]).to_pandas()
    by_task = collections.defaultdict(list)
    for ep, ts in zip(eps["episode_index"], eps["tasks"], strict=True):
        assert len(ts) == 1, (suite, ep, ts)
        if ts[0] in want:
            by_task[ts[0]].append(int(ep))
    missing = [t for t in want if t not in by_task]
    assert not missing, f"{suite}: no episodes for {missing}"
    keep = []
    for t in want:
        keep += by_task[t][: a.max_episodes_per_task] if a.max_episodes_per_task else by_task[t]
    subset_keep_task_table(meta, keep, sub, f"{a.repo_id}_{suite}")
    if suite == "libero_90":
        drop_feature_fps(sub)
        rename_tasks(sub, rename)
    logging.info(f"{suite}: {len(want)} tasks, {len(keep)} episodes")


def merge(a, part, rename, work):
    subs = [work / "libero_90", work / "libero_ext"]
    expected = {}
    for suite, sub in zip(("libero_90", "libero_ext"), subs, strict=True):
        want = {rename.get(t, t) for t in wanted(a, part, suite)}
        got = collections.Counter(
            t for ts in LeRobotDatasetMetadata(sub.name, root=sub).episodes["tasks"] for t in ts
        )
        assert set(got) == want, (suite, set(got) ^ want)
        expected.update(got)
    if a.out.exists():
        shutil.rmtree(a.out)
    aggregate_datasets(
        repo_ids=[f"{a.repo_id}_{s.name}" for s in subs], aggr_repo_id=a.repo_id, roots=subs, aggr_root=a.out
    )
    shutil.rmtree(work)

    # Validation: the full task table in order, and exactly the expected episodes per task.
    out = LeRobotDatasetMetadata(a.repo_id, root=a.out)
    table = list(out.tasks.sort_values("task_index").index)
    src_table = [rename.get(t, t) for t in LeRobotDatasetMetadata("l90", root=a.l90).tasks.index] + list(
        LeRobotDatasetMetadata("ext", root=a.ext).tasks.index
    )
    assert table == src_table, "task table differs from libero_90's then libero_ext's"
    got = collections.Counter(t for ts in out.episodes["tasks"] for t in ts)
    assert dict(got) == expected, (dict(got), expected)
    logging.info(f"{a.repo_id}: {out.total_episodes} episodes, {out.total_frames} frames, {len(got)} tasks")

    add_quantile_stats(a.out, a.repo_id, workers=a.stats_workers)
    write_build_info(
        a.out,
        source={"libero_90": str(a.l90), "libero_ext": str(a.ext)},
        script="scripts/datasets/build_libero_mix.py",
        split=str(a.split),
        part=a.part,
        renamed_tasks=rename,
        tasks=len(got),
        episodes=out.total_episodes,
        frames=out.total_frames,
        smoke={"max_episodes_per_task": a.max_episodes_per_task, "only_tasks": a.only_tasks},
    )


if __name__ == "__main__":
    main()
