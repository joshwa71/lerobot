#!/usr/bin/env python
"""Action chunks of SmolVLA memory checkpoints on demo and rollout states (research_log2 Entry 6).

One checkpoint per call, loaded whole (so shared value tables load correctly); the same frames and denoise noise are used
for every checkpoint, so chunks are paired across checkpoints. Every mode writes the normalised predicted chunks.

demo      Chunk error on --n random demo frames of each --tasks task, clean and under --conds (state:<sigma in std>,
          image:<sigma>): pi05's probe_conversion / probe_jitter. Prints and saves the per-task means.
offsets   Chunks on demo frames at fixed frame offsets of every demo of --tasks (default 0,5,10,20,40,80,160).
rollouts  Chunks on the states visited in rollouts harvested by probe_rollout_harvest.py / ext_value_swap.py with
          SWAP_IMAGES=1, every policy call up to 14 and every fourth one after, plus random demo frames of --tasks.
report    Compares two or more saved files of one mode: D = mean squared difference of the first 10 actions from the
          reference checkpoint's, by demo offset (offsets) or policy call (rollouts).

  python scripts/vla_analysis/ext_action_probe.py offsets --ckpt b15=<pretrained_model dir> --tasks 3,22 --out start.npz
  python scripts/vla_analysis/ext_action_probe.py report --ref start_b15.npz --other start_b16.npz [--tasks 3]
"""

import argparse
import json
import os

import numpy as np
import torch
from probe_offtrail_score import _rebuild_env_obs
from torch.utils.data import default_collate

from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.envs.configs import LiberoEnv
from lerobot.envs.factory import make_env_pre_post_processors
from lerobot.envs.utils import preprocess_observation
from lerobot.policies import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

RENAME = {
    "observation.images.image": "observation.images.camera1",
    "observation.images.image2": "observation.images.camera2",
}
CAMS = ("observation.images.image", "observation.images.image2")
BS = 16


class Probe:
    def __init__(self, path, root=None, repo="libero_ext_v6", k=2):
        self.k = k
        self.cfg = PreTrainedConfig.from_pretrained(path)
        self.cfg.pretrained_path, self.cfg.device = path, "cuda"
        self.policy = SmolVLAPolicy.from_pretrained(path, config=self.cfg).to("cuda").eval()
        self.pre, _ = make_pre_post_processors(
            policy_cfg=self.cfg,
            pretrained_path=path,
            preprocessor_overrides={
                "device_processor": {"device": "cuda"},
                "rename_observations_processor": {"rename_map": RENAME},
            },
        )
        self.ds, self.table, self.std = None, None, None
        if root:
            with open(os.path.join(root, "meta", "info.json")) as f:
                fps = json.load(f)["fps"]
            self.ds = LeRobotDataset(
                repo, root=root, delta_timestamps={"action": [i / fps for i in range(self.cfg.chunk_size)]}
            )
            cols = self.ds.hf_dataset.with_format(None).select_columns(
                ["task_index", "episode_index", "frame_index"]
            )
            self.table = cols.to_pandas().reset_index(names="row")  # never index the image columns
            self.std = torch.as_tensor(
                np.array(self.ds.meta.stats["observation.state"]["std"]), dtype=torch.float32
            )

    def chunks(self, batch, n, seed):
        out = []
        for s in range(self.k):
            g = torch.Generator("cuda").manual_seed(seed + s)
            noise = torch.randn(
                n, self.cfg.chunk_size, self.policy.config.max_action_dim, device="cuda", generator=g
            )
            self.policy.reset()
            with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, enabled=bool(self.cfg.use_amp)):
                out.append(self.policy.predict_action_chunk(dict(batch), noise=noise).float().cpu()[..., :7])
        return torch.stack(out, 1).numpy()

    def frames(self, rows, seed, cond=("clean", 0.0)):
        """Predicted (n, k, T, 7) and demo (n, T, 7) normalised chunks of the dataset rows."""
        preds, gts = [], []
        for j in range(0, len(rows), BS):
            raw = default_collate([self.ds[int(i)] for i in rows[j : j + BS]])
            n, g = raw["action"].shape[0], torch.Generator().manual_seed(1_000_000 * (j + 1))
            if cond[0] == "state":
                s = raw["observation.state"]
                raw["observation.state"] = s + torch.randn(s.shape, generator=g) * self.std * cond[1]
            elif cond[0] == "image":
                for c in CAMS:
                    im = raw[c].float()
                    raw[c] = (im + cond[1] * torch.randn(im.shape, generator=g)).clamp(0, 1)
            b = self.pre(raw)
            gts.append(b["action"][..., :7].float().cpu().numpy())
            preds.append(self.chunks(b, n, seed + 13 * j))
        return np.concatenate(preds), np.concatenate(gts)


def parse_ckpt(s):
    name, path = s.split("=", 1)
    return name, path


def demo(a):
    name, path = parse_ckpt(a.ckpt)
    p = Probe(path, a.root, repo=a.repo, k=a.seeds)
    rows = {}
    rng = np.random.default_rng(0)
    for t in a.tasks:
        pool = p.table.row[p.table.task_index == t].to_numpy()
        rows[t] = rng.choice(pool, min(a.n, len(pool)), replace=False)
    recs = []
    for t in a.tasks:
        for cond in a.conds:
            pr, gt = p.frames(rows[t], 50_000 * (t + 1), cond)
            e = (pr[:, 0] - gt) ** 2
            recs.append(
                {
                    "ckpt": name,
                    "task": t,
                    "cond": cond[0],
                    "sigma": cond[1],
                    "mse": float(e.mean()),
                    "first10": float(e[:, :10].mean()),
                    "grip10": float(e[:, :10, 6].mean()),
                }
            )
            print(recs[-1], flush=True)
    with open(a.out, "w") as f:
        json.dump(recs, f)


def offsets(a):
    _, path = parse_ckpt(a.ckpt)
    p = Probe(path, a.root, repo=a.repo, k=a.seeds)
    want = []
    for t in a.tasks:
        for e, g in p.table[p.table.task_index == t].groupby("episode_index"):
            m = dict(zip(g.frame_index, g.row, strict=True))
            want += [(t, e, o, m[o]) for o in a.offsets if o in m]
    pr, gt = p.frames([w[3] for w in want], 55_000)
    np.savez_compressed(
        a.out, meta=np.array([w[:3] for w in want]), chunks=pr[:, :, :10].astype(np.float32), gt=gt[:, :10]
    )
    print(a.out, len(want), "frames")


def rollouts(a):
    _, path = parse_ckpt(a.ckpt)
    use_demo = bool(a.root) and a.n > 0 and bool(a.tasks)
    p = Probe(path, a.root if use_demo else None, repo=a.repo, k=a.seeds)
    uids, chunks = [], []
    if use_demo:
        rng = np.random.default_rng(1)
        pool = p.table.row[p.table.task_index == a.tasks[0]].to_numpy()
        demo_rows = rng.choice(pool, min(a.n, len(pool)), replace=False)
        pr, _ = p.frames(demo_rows, 91_000)
        uids, chunks = [f"demo|{i}" for i in range(len(demo_rows))], [pr[:, :, :10]]
    env_pre, _ = make_env_pre_post_processors(env_cfg=LiberoEnv(task=a.env_task), policy_cfg=p.cfg)
    states = []
    for spec in a.harvest:
        name, d = parse_ckpt(spec)
        with open(os.path.join(d, "index.json")) as f:
            index = json.load(f)
        for e in index["episodes"]:
            with np.load(os.path.join(d, f"ep{e['ep']:03d}.npz")) as z:
                n = len(z["call_steps"])
                calls = [c for c in range(n) if c <= 14 or c % 4 == 0]
                arrs = {k[5:]: z[k][calls].copy() for k in z.files if k.startswith("obs__")}
            for q, c in enumerate(calls):
                uid = f"{name}|ep{e['ep']:03d}|c{c:02d}|{int(e['success'])}"
                states.append((uid, {k: v[q] for k, v in arrs.items()}, index["task"]))
    for j in range(0, len(states), BS):
        part = states[j : j + BS]
        o = preprocess_observation(_rebuild_env_obs([s[1] for s in part]))
        o["task"] = [s[2] for s in part]
        o = env_pre(o)
        chunks.append(p.chunks(p.pre(o), len(part), 77_000 + 131 * j)[:, :, :10])
        uids += [s[0] for s in part]
    np.savez_compressed(a.out, uids=np.array(uids), chunks=np.concatenate(chunks).astype(np.float32))
    print(a.out, len(uids), "states")


def report(a):
    ref = np.load(a.ref)
    for other in a.other:
        z = np.load(other)
        d = ((z["chunks"] - ref["chunks"]) ** 2).mean((1, 2, 3))
        if "meta" in ref:
            t, o = ref["meta"][:, 0], ref["meta"][:, 2]
            sel = np.isin(t, a.tasks) if a.tasks else np.ones(len(t), bool)
            print(other, {int(x): round(float(d[sel & (o == x)].mean()), 4) for x in np.unique(o)})
        else:
            u = [str(x) for x in ref["uids"]]
            pop = np.array([x.split("|")[0] for x in u])
            call = np.array([int(x.split("|")[2][1:]) if "|c" in x else -1 for x in u])
            for name in sorted(set(pop)):
                k = pop == name
                print(
                    other,
                    name,
                    {int(c): round(float(d[k & (call == c)].mean()), 4) for c in np.unique(call[k])},
                )


def ints(s):
    return [int(x) for x in s.split(",")]


def conds(s):
    return [(x.split(":")[0], float(x.split(":")[1]) if ":" in x else 0.0) for x in s.split(",")]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, fn in (("demo", demo), ("offsets", offsets), ("rollouts", rollouts)):
        s = sub.add_parser(name)
        s.add_argument("--ckpt", required=True, help="name=pretrained_model dir")
        s.add_argument("--root", default="outputs/libero_ext_v6")
        s.add_argument("--repo", default="libero_ext_v6")
        s.add_argument("--tasks", type=ints, required=(name != "rollouts"), default=[])
        s.add_argument("--out", required=True)
        s.add_argument("--n", type=int, default=96)
        s.add_argument("--seeds", type=int, default=2)
        if name == "demo":
            s.add_argument("--conds", type=conds, default=[("clean", 0.0)])
        if name == "offsets":
            s.add_argument("--offsets", type=ints, default=[0, 5, 10, 20, 40, 80, 160])
        if name == "rollouts":
            s.add_argument("--env_task", default="libero_ext")
            s.add_argument("--harvest", action="append", required=True, help="name=harvest dir (repeatable)")
        s.set_defaults(fn=fn)
    r = sub.add_parser("report")
    r.add_argument("--ref", required=True)
    r.add_argument("--other", action="append", required=True)
    r.add_argument("--tasks", type=ints)
    r.set_defaults(fn=report)
    a = p.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "6")))
    a.fn(a)


if __name__ == "__main__":
    main()
