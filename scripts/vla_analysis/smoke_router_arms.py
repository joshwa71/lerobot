#!/usr/bin/env python3
"""Thorough local smoke test for the two Entry-10 router warm-up arms:
  Arm 1 (wu_mix_s0_vlm_sentmix): vlm_instr_anchor_weight=0.5 + instr_attn_pool=True
  Arm 2 (wu_mix_s0_train_ancproj): train_anchor_proj=True

Verifies config guards, zero-init equivalence, broadcast vs route-once parity,
training vs inference KV-cache parity, gradient checkpointing parity, actual AdamW
weight updates during router warm-up (and exact 0.0 movement of frozen backbone/values),
downstream freeze in A-phase and sequential/audit modes, and save/load round-trip.
"""

import copy
import gc
import os
import tempfile

import torch

from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.modules.memory_config import MemoryLayerConfig
from lerobot.policies.modules.memory_lite import iter_memory_layers
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.scripts.lerobot_sequential_train import _freeze_to_selected_memory_params
from lerobot.scripts.lerobot_train import _flush_staged_contrastive_queues as flush_staged_routing_queries
from lerobot.utils.constants import ACTION, OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS, OBS_STATE

BASE = "/home/josh/phddev/lerobot/outputs/analysis/mix20/ckpts/stage1_050000"
if not os.path.isdir(BASE):
    BASE = "lerobot/smolvla_base"

TASKS = [
    "stack the left bowl on the right bowl and place them in the tray",
    "stack the right bowl on the left bowl and place them in the tray",
    "put the red mug on the plate",
    "put the white mug on the plate",
]
RESULTS: list[tuple[str, bool]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append((name, bool(ok)))
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}", flush=True)


def mem_cfg(**kw) -> MemoryLayerConfig:
    base = dict(
        enabled=True,
        layers=[4, 6, 8, 12],
        share_groups=[[4, 6]],
        vlm_layers=[5, 7, 9],
        vlm_share_groups=[[5, 7]],
        mem_n_keys=32,
        vlm_mem_n_keys=32,
        mem_knn=8,
        vlm_mem_knn=8,
        routing_loss_topk=8,
        mem_heads=4,
        mem_k_dim=128,
        value_type="lora",
        lora_rank=2,
        vlm_lora_rank=2,
        vlm_text_span=200,
        vlm_router_pool="anchored",
        vlm_router_pool_weights=[1.0, 0.5],
        vlm_route_once=True,
        expert_anchor_pool="text",
        expert_anchor_weight=0.4,
        expert_anchor_src_dim=960,
        use_frozen_base_input_features=True,
        frozen_prepass=True,
        contrastive_method="sample",
        contrastive_loss_weight=0.05,
        contrastive_query_queue=32,
        routing_inter_task_separation_weight=2.0,
        routing_query_queue=32,
    )
    base.update(kw)
    return MemoryLayerConfig(**base)


def make_policy(device: str, memory: MemoryLayerConfig, **cfg_kw) -> SmolVLAPolicy:
    cfg = PreTrainedConfig.from_pretrained(BASE)
    cfg.load_vlm_weights = False
    cfg.pretrained_path = BASE
    cfg.device = device
    cfg.memory_layers = True
    cfg.memory_layer = memory
    for k, v in cfg_kw.items():
        setattr(cfg, k, v)
    return SmolVLAPolicy.from_pretrained(BASE, config=cfg).to(device)


def make_batch(policy: SmolVLAPolicy, device: str, bs: int = 4, seed: int = 0) -> dict:
    g = torch.Generator().manual_seed(seed)
    tok = policy.model.vlm_with_expert.processor.tokenizer
    texts = [TASKS[i % len(TASKS)] + "\n" for i in range(bs)]
    enc = tok(
        texts,
        padding="max_length",
        max_length=policy.config.tokenizer_max_length,
        padding_side="right",
        return_tensors="pt",
    )
    # Use the SAME image for mirror-twin samples 0 and 1 to test same-image routing!
    imgs = {}
    for k in policy.config.image_features:
        img = torch.rand(bs, 3, 256, 256, generator=g)
        img[1] = img[0]
        imgs[k] = img
    state = torch.randn(bs, 6, generator=g)
    state[1] = state[0]
    batch = {
        OBS_STATE: state,
        ACTION: torch.randn(bs, policy.config.chunk_size, 6, generator=g),
        OBS_LANGUAGE_TOKENS: enc["input_ids"],
        OBS_LANGUAGE_ATTENTION_MASK: enc["attention_mask"].bool(),
        "task_index": torch.tensor([i % len(TASKS) for i in range(bs)], dtype=torch.long),
        **imgs,
    }
    return {k: v.to(device) for k, v in batch.items()}


def fixed_noise_time(policy: SmolVLAPolicy, batch: dict, seed: int = 1):
    g = torch.Generator().manual_seed(seed)
    bs = batch[ACTION].shape[0]
    noise = torch.randn(bs, policy.config.chunk_size, policy.config.max_action_dim, generator=g)
    t = torch.rand(bs, generator=g) * 0.9 + 0.05
    return noise.to(batch[ACTION].device), t.to(batch[ACTION].device)


def forward_total_loss(policy: SmolVLAPolicy, batch: dict, seed: int = 1) -> tuple[torch.Tensor, dict]:
    noise, t = fixed_noise_time(policy, batch, seed=seed)
    loss, loss_dict = policy.forward(dict(batch), noise=noise, time=t, task_ids=batch["task_index"])
    return loss, loss_dict


def perturb_values_and_scorers(policy: SmolVLAPolicy, seed: int = 3) -> None:
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for _, w in iter_memory_layers(policy):
            if not getattr(w.mem, "_shared_follower", False):
                for name, p in w.mem.named_parameters():
                    if "slot_up" in name:
                        p.copy_(torch.randn(p.shape, generator=g).to(p) * 0.05)
            for mod in (w.instr_pool_scorer, w.anchor_pool_scorer):
                if mod is not None:
                    mod.weight.copy_(torch.randn(mod.weight.shape, generator=g).to(mod.weight) * 0.2)


def velocity_train(policy: SmolVLAPolicy, batch: dict, noise: torch.Tensor) -> torch.Tensor:
    out = {}
    h = policy.model.action_out_proj.register_forward_hook(lambda m, a, o: out.__setitem__("v", o.detach()))
    with torch.no_grad():
        policy.forward(dict(batch), noise=noise, time=torch.ones(noise.shape[0], device=noise.device))
    h.remove()
    return out["v"].float()


def velocity_infer(policy: SmolVLAPolicy, batch: dict, noise: torch.Tensor) -> torch.Tensor:
    old = policy.model.config.num_steps
    policy.model.config.num_steps = 1
    with torch.no_grad():
        images, img_masks = policy.prepare_images(batch)
        state = policy.prepare_state(batch)
        x1 = policy.model.sample_actions(
            images, img_masks, batch[OBS_LANGUAGE_TOKENS], batch[OBS_LANGUAGE_ATTENTION_MASK], state, noise=noise
        )
    policy.model.config.num_steps = old
    return (noise - x1).float()


def main() -> None:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    # 0. Config validation guards
    for bad_name, bad_kw in [
        ("neg weight", dict(vlm_instr_anchor_weight=-0.1)),
        ("gt1 weight", dict(vlm_instr_anchor_weight=1.2)),
        ("unanchored", dict(vlm_instr_anchor_weight=0.5, vlm_router_pool="")),
    ]:
        ok = False
        try:
            mem_cfg(**bad_kw)
        except ValueError:
            ok = True
        check(f"guard: {bad_name}", ok)

    # 1. Zero-init instr_attn_pool == legacy uniform mean pool
    torch.manual_seed(42)
    p_ref = make_policy(dev, mem_cfg(instr_attn_pool=False, vlm_instr_anchor_weight=0.0)).eval()
    batch = make_batch(p_ref, dev)
    torch.manual_seed(42)
    p_att = make_policy(dev, mem_cfg(instr_attn_pool=True, vlm_instr_anchor_weight=0.0)).eval()
    # Copy exact random init weights from p_ref into p_att (scorers stay zero)
    p_att.load_state_dict(p_ref.state_dict(), strict=False)
    with torch.no_grad():
        l_ref, _ = forward_total_loss(p_ref, batch)
        l_att, _ = forward_total_loss(p_att, batch)
    diff0 = abs(l_ref.item() - l_att.item())
    check("zero-init instr_attn_pool matches uniform mean", diff0 < 1e-5, f"diff={diff0:.2e}")
    del p_ref, p_att
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Broadcast == Route-once & Train == Infer & Grad Checkpointing on Arm 1
    p1 = make_policy(dev, mem_cfg(vlm_instr_anchor_weight=0.5, instr_attn_pool=True)).float()
    perturb_values_and_scorers(p1)
    p1.eval()
    noise, _ = fixed_noise_time(p1, batch, seed=9)
    vt = velocity_train(p1, batch, noise)
    vi = velocity_infer(p1, batch, noise)
    d_ti = (vt - vi).abs().max().item()
    check("Arm 1 train == infer (KV cache + frozen pre-pass)", d_ti < 1e-4, f"max diff={d_ti:.2e}")

    # Broadcast vs route-once parity on VLM outputs & retrieved slot sets
    with torch.no_grad():
        for _, w in p1.model.vlm_with_expert._memory_wrappers()[1]:
            w.route_once = True
            w.mem.EVAL_MEMORY = True
        v_ro = velocity_train(p1, batch, noise)
        idx_ro = {n: sorted(w.mem.last_indices.reshape(-1).tolist()) for n, w in iter_memory_layers(p1) if w.text_span > 0}
        for _, w in p1.model.vlm_with_expert._memory_wrappers()[1]:
            w.route_once = False
        v_bc = velocity_train(p1, batch, noise)
        idx_bc = {n: sorted(w.mem.last_indices.reshape(-1).tolist()) for n, w in iter_memory_layers(p1) if w.text_span > 0}
        for _, w in p1.model.vlm_with_expert._memory_wrappers()[1]:
            w.route_once = True
            w.mem.EVAL_MEMORY = False
    d_rb = (v_ro - v_bc).abs().max().item()
    idx_eq = all(idx_ro[n] == idx_bc[n] for n in idx_ro)
    check("Arm 1 broadcast == route-once (outputs & indices)", d_rb < 1e-5 and idx_eq, f"diff={d_rb:.2e}, idx_eq={idx_eq}")

    # Grad checkpointing parity on Arm 1 + Arm 2 combined
    p_gc = make_policy(
        dev,
        mem_cfg(vlm_instr_anchor_weight=0.5, instr_attn_pool=True, train_anchor_proj=True, router_only_fast=True),
        train_router_only=True,
    ).float()
    perturb_values_and_scorers(p_gc)
    p_gc.train()
    p_gc.zero_grad(set_to_none=True)
    la, _ = forward_total_loss(p_gc, batch, seed=11)
    la.backward()
    ga = {n: q.grad.clone() for n, q in p_gc.named_parameters() if q.grad is not None}

    # Clear staged batches (without flushing into the live queue) so both forwards see identical queue state
    for _, w in iter_memory_layers(p_gc):
        w.mem._pending_contrastive_batches.clear()
        w.mem._pending_routing_batches.clear()
    p_gc.zero_grad(set_to_none=True)
    p_gc.model.vlm_with_expert.gradient_checkpointing_enable()
    lb, _ = forward_total_loss(p_gc, batch, seed=11)
    lb.backward()
    gb = {n: q.grad.clone() for n, q in p_gc.named_parameters() if q.grad is not None}
    p_gc.model.vlm_with_expert.gradient_checkpointing_disable()
    gdiff = max((ga[n] - gb[n]).abs().max().item() for n in ga) if ga.keys() == gb.keys() else float("inf")
    check("grad checkpointing parity (all router + scorer + anchor_proj grads)", abs(la.item() - lb.item()) < 1e-5 and gdiff < 1e-4, f"gdiff={gdiff:.2e}, n={len(ga)}")
    del p1, p_gc
    gc.collect()
    torch.cuda.empty_cache()

    # 3. Actual AdamW weight updates in Arm 1 warm-up (wu_mix_s0_vlm_sentmix)
    w1 = make_policy(
        dev,
        mem_cfg(vlm_instr_anchor_weight=0.5, instr_attn_pool=True, train_anchor_proj=False, router_only_fast=True, vlm_route_once=False),
        train_router_only=True,
    )
    w1.train()
    snap1 = {n: q.detach().float().clone() for n, q in w1.named_parameters()}
    opt1 = torch.optim.AdamW(w1.get_optim_params(), lr=1e-3)
    for step in range(3):
        opt1.zero_grad(set_to_none=True)
        loss, ld = forward_total_loss(w1, batch, seed=20 + step)
        # Note: in lerobot_train, policy.forward already includes routing + contrastive losses!
        loss.backward()
        opt1.step()
        flush_staged_routing_queries(w1)
    moved1 = {n: (q.detach().float() - snap1[n]).abs().max().item() for n, q in w1.named_parameters()}
    vlm_scorers = [d for n, d in moved1.items() if "instr_pool_scorer" in n]
    exp_scorers = [d for n, d in moved1.items() if "anchor_pool_scorer" in n]
    keys_m = [d for n, d in moved1.items() if ".mlp.mem.keys" in n]
    qproj_m = [d for n, d in moved1.items() if ".mlp.mem.query_proj." in n]
    anc_m = [d for n, d in moved1.items() if ".mlp.anchor_proj." in n]
    frozen_m = [d for n, d in moved1.items() if not any(x in n for x in (".mlp.mem.keys", ".mlp.mem.query_proj.", "instr_pool_scorer", "anchor_pool_scorer"))]
    check(
        "Arm 1 warm-up AdamW updates keys, query_proj, VLM & expert pool scorers; freezes anchor_proj + values + base",
        all(d > 1e-5 for d in vlm_scorers)
        and all(d > 1e-5 for d in exp_scorers)
        and all(d > 1e-5 for d in keys_m)
        and all(d > 1e-5 for d in qproj_m)
        and all(d == 0.0 for d in anc_m)
        and max(frozen_m) == 0.0,
        f"vlm_sc={min(vlm_scorers):.2e}, exp_sc={min(exp_scorers):.2e}, keys={min(keys_m):.2e}, frozen_max={max(frozen_m):.2e}",
    )
    del w1, opt1
    gc.collect()
    torch.cuda.empty_cache()

    # 4. Actual AdamW weight updates in Arm 2 warm-up (wu_mix_s0_train_ancproj) + Save/Load + Downstream Freeze
    w2 = make_policy(
        dev,
        mem_cfg(train_anchor_proj=True, vlm_instr_anchor_weight=0.5, instr_attn_pool=True, router_only_fast=True, vlm_route_once=False),
        train_router_only=True,
    )
    w2.train()
    snap2 = {n: q.detach().float().clone() for n, q in w2.named_parameters()}
    opt2 = torch.optim.AdamW(w2.get_optim_params(), lr=1e-3)
    for step in range(3):
        opt2.zero_grad(set_to_none=True)
        loss, _ = forward_total_loss(w2, batch, seed=30 + step)
        loss.backward()
        opt2.step()
        flush_staged_routing_queries(w2)
    moved2 = {n: (q.detach().float() - snap2[n]).abs().max().item() for n, q in w2.named_parameters()}
    anc2 = [d for n, d in moved2.items() if ".mlp.anchor_proj." in n]
    frozen2 = [d for n, d in moved2.items() if not any(x in n for x in (".mlp.mem.keys", ".mlp.mem.query_proj.", ".mlp.anchor_proj.", "instr_pool_scorer", "anchor_pool_scorer"))]
    check(
        "Arm 2 warm-up AdamW updates every anchor_proj; freezes values + base",
        len(anc2) == 4 and all(d > 1e-5 for d in anc2) and max(frozen2) == 0.0,
        f"anc_min={min(anc2):.2e}, frozen_max={max(frozen2):.2e}",
    )

    # Save / load round-trip into A-phase (train_memory_only=True, freeze_memory_router=True)
    with tempfile.TemporaryDirectory() as tmpd:
        w2.save_pretrained(tmpd)
        cfg_a = copy.deepcopy(w2.config)
        cfg_a.pretrained_path = tmpd
        cfg_a.train_router_only = False
        cfg_a.train_memory_only = True
        cfg_a.freeze_memory_router = True
        cfg_a.memory_layer.router_only_fast = False
        cfg_a.memory_layer.vlm_route_once = True
        pa = SmolVLAPolicy.from_pretrained(tmpd, config=cfg_a).to(dev)

    # Verify loaded weights match trained w2 bit-for-bit
    w2_sd = dict(w2.named_parameters())
    pa_sd = dict(pa.named_parameters())
    rt_diff = max(
        (w2_sd[n].detach().float() - pa_sd[n].detach().float()).abs().max().item()
        for n in w2_sd
        if any(x in n for x in ("anchor_proj", "instr_pool_scorer", "anchor_pool_scorer", ".mlp.mem.keys"))
    )
    check("save/load round-trip preserves trained anchor_proj & scorers", rt_diff == 0.0, f"max diff={rt_diff:.2e}")

    # Verify A-phase freeze + value update
    pa.train()
    snap_a = {n: q.detach().float().clone() for n, q in pa.named_parameters()}
    opt_a = torch.optim.AdamW(pa.get_optim_params(), lr=1e-3)
    for step in range(2):
        opt_a.zero_grad(set_to_none=True)
        loss, _ = forward_total_loss(pa, batch, seed=40 + step)
        loss.backward()
        opt_a.step()
    moved_a = {n: (q.detach().float() - snap_a[n]).abs().max().item() for n, q in pa.named_parameters()}
    router_a = [d for n, d in moved_a.items() if any(x in n for x in (".mlp.mem.keys", ".mlp.mem.query_proj.", ".mlp.anchor_proj.", "instr_pool_scorer", "anchor_pool_scorer"))]
    vals_a = [d for n, d in moved_a.items() if "slot_up" in n]
    check(
        "A-phase freezes router + anchor_proj + scorers (0.0) while updating values",
        max(router_a) == 0.0 and any(d > 1e-6 for d in vals_a),
        f"router_max={max(router_a):.2e}, val_max={max(vals_a):.2e}",
    )

    # Verify sequential/audit freeze helper
    _freeze_to_selected_memory_params(pa, train_memory_value=True, train_memory_keys=False, train_query_proj=False)
    seq_tr = [n for n, q in pa.named_parameters() if q.requires_grad]
    bad_seq = [n for n in seq_tr if any(x in n for x in ("anchor_proj", "instr_pool_scorer", "anchor_pool_scorer", "keys", "query_proj"))]
    check("sequential/audit freeze excludes anchor_proj & scorers", len(seq_tr) > 0 and len(bad_seq) == 0, f"trainable={len(seq_tr)}, bad={bad_seq}")

    n_fail = sum(not ok for _, ok in RESULTS)
    print(f"\n{len(RESULTS) - n_fail}/{len(RESULTS)} passed")
    raise SystemExit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
