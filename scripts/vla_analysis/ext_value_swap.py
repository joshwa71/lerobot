#!/usr/bin/env python
"""Rollouts of a checkpoint whose memory values are partly replaced by another checkpoint's (research_log2 Entry 6).

Runs probe_rollout_harvest.py unchanged (its CLI and HARVEST_* variables), with three additions:
  - value swap: SWAP_FROM=<pretrained_model dir> SWAP_TABLES=expert|vlm|all|E8+10,... [SWAP_BANDS=core,mid,tail,unread]
    [SWAP_TASK=<task whose reads define the bands>] copies those slots' values from SWAP_FROM into the loaded policy.
    A slot's band is the task's own usefulness u (reads / its core-50 boundary count, max over the sites of a table):
    core u >= 1, mid 0.25 <= u < 1, tail 0 < u < 0.25, unread u = 0;
  - handover: HAND_FROM=<harvest dir with the same layouts> [HAND_STEPS=10] replays that run's first env actions;
  - the object layout is pinned to the episode number. The env's own layout counter also advances on the resets that
    follow a success, so without the pin two policies see different layouts after the first success.
Camera images are not stored unless SWAP_IMAGES=1. Reads: SWAP_MEM (default outputs/analysis/ext20/memory).

  SWAP_FROM=<before>/pretrained_model SWAP_TABLES=expert SWAP_TASK=3 HARVEST_OUT=<dir> HARVEST_EPISODES=100 \\
  python scripts/vla_analysis/ext_value_swap.py --policy.path=<after>/pretrained_model --policy.n_action_steps=10 \\
    --env.type=libero --env.task=libero_ext --env.task_ids='[3]' --rename_map=... --eval.batch_size=1 --seed=1000
"""

import os

import numpy as np
import probe_rollout_harvest as harvest
import torch
from ext_veto import boundary, load
from safetensors import safe_open

EX = "model.vlm_with_expert.lm_expert.layers."
VL = "model.vlm_with_expert.vlm.model.text_model.layers."
SHARED = ".mlp.mem._storage_shared_from.slot_"
OWN = ".mlp.mem.slot_"
# value table -> (slot tensor prefix in the checkpoint, sites reading it); shared tables are saved under one site
TABLES = {
    "E4+6": (EX + "4" + OWN, [EX + "4", EX + "6"]),
    "E8+10": (EX + "10" + SHARED, [EX + "8", EX + "10"]),
    "E12": (EX + "12" + OWN, [EX + "12"]),
    "E14": (EX + "14" + OWN, [EX + "14"]),
    "V5+7": (VL + "5" + OWN, [VL + "5", VL + "7"]),
    "V9+11": (VL + "11" + SHARED, [VL + "9", VL + "11"]),
    "V13": (VL + "13" + OWN, [VL + "13"]),
}


def band_masks(reads, sites, n_slots=65536):
    """{band: bool mask} from a task's reads at a table's sites."""
    u = np.zeros(n_slots)
    for s in sites:
        u = np.maximum(u, reads[s] / boundary(reads[s]))
    return {
        "core": u >= 1,
        "mid": (u >= 0.25) & (u < 1),
        "tail": (u > 0) & (u < 0.25),
        "unread": u == 0,
    }


def swap_values(policy):
    src = os.environ["SWAP_FROM"]
    sel = os.environ["SWAP_TABLES"]
    bands = os.environ.get("SWAP_BANDS", "all")
    names = [
        n for n in TABLES if sel == "all" or sel == {"E": "expert", "V": "vlm"}[n[0]] or n in sel.split(",")
    ]
    reads = None
    if bands != "all":
        mem = os.environ.get("SWAP_MEM", "outputs/analysis/ext20/memory")
        reads, _ = load(mem, int(os.environ["SWAP_TASK"]), 65536)
    sd = policy.state_dict()
    with safe_open(os.path.join(src, "model.safetensors"), framework="pt") as f:
        for n in names:
            key, sites = TABLES[n]
            mask = np.ones(65536, bool)
            if reads is not None:
                b = band_masks(reads, sites)
                mask = np.logical_or.reduce([b[x] for x in bands.split(",")])
            idx = torch.from_numpy(np.where(mask)[0])
            for part in ("down", "up"):
                live, new = sd[key + part], f.get_tensor(key + part)
                with torch.no_grad():
                    live[idx.to(live.device)] = new[idx].to(live.device, live.dtype)
            print(f"[swap] {n}: {int(mask.sum())} slots from {src}", flush=True)


def main():
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "6")))
    make_policy, make_env = harvest.make_policy, harvest.make_env
    make_processors, flatten = harvest.make_env_pre_post_processors, harvest._flatten_raw_obs
    hand, hand_steps = os.environ.get("HAND_FROM", ""), int(os.environ.get("HAND_STEPS", "10"))
    pos = {"ep": -1, "step": 0}

    def make_policy_swapped(*a, **kw):
        policy = make_policy(*a, **kw)
        if os.environ.get("SWAP_FROM"):
            swap_values(policy)
        if hand:
            reset = policy.reset

            def counting_reset(*x, **y):
                pos["ep"] += 1
                pos["step"] = 0
                return reset(*x, **y)

            policy.reset = counting_reset
        return policy

    def make_processors_handover(*a, **kw):
        pre, post = make_processors(*a, **kw)
        if not hand:
            return pre, post

        def post_replay(x):
            out = post(x)
            n = pos["step"]
            pos["step"] += 1
            if n < hand_steps:
                rec = np.load(f"{hand}/ep{pos['ep']:03d}.npz")["actions"][n]
                act = out[harvest.ACTION]
                out[harvest.ACTION] = torch.as_tensor(rec, dtype=act.dtype).reshape(act.shape)
            return out

        return pre, post_replay

    def make_env_pinned(*a, **kw):
        envs = make_env(*a, **kw)
        ((_, tasks),) = envs.items()
        ((_, env),) = tasks.items()
        n = {"ep": 0}
        reset = env.reset

        def pinned_reset(*x, **y):
            for s in env.envs:
                s.unwrapped.init_state_id = n["ep"]
            n["ep"] += 1
            return reset(*x, **y)

        env.reset = pinned_reset
        return envs

    harvest.make_policy = make_policy_swapped
    harvest.make_env = make_env_pinned
    harvest.make_env_pre_post_processors = make_processors_handover
    if os.environ.get("SWAP_IMAGES", "0") != "1":
        harvest._flatten_raw_obs = lambda raw: {
            k: v for k, v in flatten(raw).items() if not k.startswith("px__")
        }
    harvest.main()


if __name__ == "__main__":
    main()
