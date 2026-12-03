# SmolVLA base on the coverage-split pretraining set (scripts/libero_tasks/coverage_split_s0.json): 59 libero_90 tasks + 30
# libero_ext tasks, built by cluster/jobs/build_libero_mix.sh into libero_mix_s0_pre. Every primitive, subject, target
# and arena of the 60 sequential tasks appears in at least two of these tasks. Otherwise identical to l90_base.sh
# (smolvla_base -> all weights, no memory, 50k steps, bs32, warmup 4k / cosine decay over 50k).
#   HOLD_JID=<build job> cluster/jobs/smolvla/chain.sh cluster/jobs/smolvla/configs/mix_s0_base.sh stage1
NAME=smolvla_mix_s0_base
WANDB=(--wandb.enable=false)
NUM_WORKERS=8

# bs32 all weights without checkpointing: ~33 GiB estimated peak, so GPUs with >= 48 GB.
GPUS="gpu=true,gpu_type=(a100_80|a40|a6000|h100|l40s|rtx6000ada)"
# Scratch: the dataset (~80 GB) + its HF datasets cache (~80 GB) + checkpoints.
RES_STAGE1="tmem=64G,h_rt=36:00:00,tscratch=200G"
RUN_MARGIN_MIN=30

PRETRAIN_DATASET=libero_mix_s0_pre
STAGE1_CKPT=""
STAGE1_FROM=lerobot/smolvla_base
STAGE1_STEPS=50000
STAGE1_ARGS=(
  --batch_size=32 --save_freq=5000
  --policy.train_expert_only=false --policy.freeze_vision_encoder=false
  --policy.scheduler_warmup_steps=4000 --policy.scheduler_decay_steps=50000
)
