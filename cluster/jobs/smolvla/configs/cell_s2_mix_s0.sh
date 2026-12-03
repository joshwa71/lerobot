# The paper cell's pretraining stages (cell_s2_seq5.sh: warm-up, audit, A-phase) on the coverage split
# (scripts/libero_tasks/coverage_split_s0.json), from its own stage-1 base (configs/mix_s0_base.sh):
#   - warm-up and A-phase on the pretraining set libero_mix_s0_pre (59 libero_90 + 30 libero_ext tasks) instead of
#     libero_90; every primitive, subject, target and arena of the sequential tasks is in >= 2 of its tasks;
#   - the held-out audit on all 60 sequential tasks (libero_mix_s0_seq, task indices in the merged 133-task table:
#     libero_90's table at 0-72, libero_ext's at 73-132) instead of libero_10's ten;
#   - every other setting as cell_s2_seq5.sh (layout, separation 2, contrastive 0.05, expert anchor 0.4, steps).
# seq / tri are not run from this config: the sequence mixes two env suites (libero_90 and libero_ext), which the
# trainer's rollouts and the evals do not support yet (DS_TO_ENV maps into one suite).
#   HOLD_JID=<stage-1 job> cluster/jobs/smolvla/chain.sh cluster/jobs/smolvla/configs/cell_s2_mix_s0.sh warmup audit aphase

NAME=cell_s2_mix_s0
WANDB=(--wandb.enable=false)
NUM_WORKERS=8

GPUS="gpu=true,gpu_type=(a100_80|a40|a6000|h100|l40s|rtx6000ada)"   # >= 48 GB
RES_WARMUP="tmem=64G,h_rt=24:00:00,tscratch=240G"   # ~80 GB data + ~80 GB HF datasets cache + checkpoints
RES_AUDIT="tmem=48G,h_rt=12:00:00,tscratch=160G"   # ~60 GB data + cache + init
RES_APHASE="tmem=64G,h_rt=48:00:00,tscratch=240G"   # + init 7 GB + 19 GB checkpoints
RES_SEQ="tmem=64G,h_rt=72:00:00,tscratch=100G"      # libero_10 24 GB with cache + init + five 7 GB boundary checkpoints
RES_TRI="tmem=48G,h_rt=24:00:00,tscratch=40G"
RES_EVAL="tmem=48G,h_rt=24:00:00,tscratch=40G"
RUN_MARGIN_MIN=30

# ---- data ($HF_LEROBOT_HOME/<name>) ----
PRETRAIN_DATASET=libero_mix_s0_pre
SEQ_DATASET=libero_mix_s0_seq
SEQ_TASKS='[113,57,116,62,77,52,25,106,41,132,127,22,63,67,12,74,43,59,81,10,58,102,83,78,124,76,72,100,1,122,9,51,98,94,34,70,66,48,93,104,99,33,20,50,31,96,37,89,97,5,126,49,120,73,35,87,54,91,110,125]'   # the split's order
DS_TO_ENV='{}'   # two env suites: not supported yet (see above)

# ---- stage 1: the coverage-split base (configs/mix_s0_base.sh) ----
STAGE1_CKPT=$CLUSTER_ROOT/runs/smolvla_mix_s0_base/stage1/checkpoints/050000/pretrained_model

# ---- memory: attached at the warm-up, carried in the checkpoints from then on ----
MEMORY=(
  --policy.memory_layers=true --policy.memory_layer.enabled=true
  --policy.memory_layer.layers='[4,6,8,10,12,14]' --policy.memory_layer.share_groups='[[4,6],[8,10]]'
  --policy.memory_layer.vlm_layers='[5,7,9,11,13]' --policy.memory_layer.vlm_share_groups='[[5,7],[9,11]]'
  --policy.memory_layer.mem_n_keys=256 --policy.memory_layer.vlm_mem_n_keys=256
  --policy.memory_layer.value_type=lora --policy.memory_layer.lora_rank=2 --policy.memory_layer.vlm_lora_rank=2
  --policy.memory_layer.mem_heads=4 --policy.memory_layer.mem_k_dim=512
  --policy.memory_layer.mem_knn=36 --policy.memory_layer.routing_loss_topk=36 --policy.memory_layer.vlm_mem_knn=16
  --policy.memory_layer.mem_gated=true --policy.memory_layer.swilu_projection=true
  --policy.memory_layer.vlm_text_span=200
  --policy.memory_layer.vlm_router_pool=anchored --policy.memory_layer.vlm_router_pool_weights='[1.0,0.5]'
  --policy.memory_layer.expert_anchor_pool=text --policy.memory_layer.expert_anchor_weight=0.4
  --policy.memory_layer.expert_anchor_src_dim=960
  --policy.memory_layer.lang_to_query=false
  --policy.memory_layer.use_frozen_base_input_features=true --policy.memory_layer.frozen_prepass=true
  --policy.memory_layer.memory_lr=0.001 --policy.memory_layer.value_fixed_lr=0.001
  --policy.memory_layer.log_usage=true
)

# ---- router warm-up: keys + query projections only, routing losses only ----
WARMUP_STEPS=10000
WARMUP_ARGS=(
  --batch_size=32 --save_freq=2500 --policy.optimizer_lr=1e-4
  --policy.train_router_only=true --policy.memory_layer.router_only_fast=true
  --policy.memory_layer.vlm_route_once=false --policy.memory_layer.aggregate_usage=true
  --policy.memory_layer.contrastive_method=sample --policy.memory_layer.contrastive_loss_weight=0.05
  --policy.memory_layer.contrastive_margin=0.0 --policy.memory_layer.contrastive_query_queue=512
  --policy.memory_layer.routing_intra_task_locality_weight=0
  --policy.memory_layer.routing_inter_task_separation_weight=2.0 --policy.memory_layer.routing_query_queue=512
)

# ---- held-out routing audit: stream all 60 sequential tasks through the frozen warm-up checkpoint ----
AUDIT_TASKS=$SEQ_TASKS
AUDIT_ARGS=(
  --batch_size=8 --online_steps_per_task=400
  --policy.memory_layer.aggregate_usage=false --policy.memory_layer.vlm_route_once=true
  --policy.memory_layer.router_only_fast=false
  --tfidf_enable=true --tfidf_top_t=1536 --use_online_idf_stats=true --idf_exponent=1
  --memory_value_lr=1e-12 --memory_value_lr_end=1e-12 --memory_value_scheduler_type=linear
)

# ---- A-phase: values (+ gate / projections) on the pretraining data, router frozen ----
APHASE_STEPS=10000
APHASE_ARGS=(
  --batch_size=32 --save_freq=5000
  --policy.train_router_only=false --policy.memory_layer.router_only_fast=false
  --policy.train_memory_only=true --policy.freeze_memory_router=true
  --policy.memory_layer.vlm_route_once=true
)

# ---- sequential adaptation on SEQ_TASKS: values only ----
SEQ_STEPS_PER_TASK=5000
SEQ_ARGS=(
  --batch_size=16 --gradient_accumulation_steps=2
  --policy.train_router_only=false --policy.memory_layer.router_only_fast=false
  --policy.memory_layer.vlm_route_once=true --policy.memory_layer.aggregate_usage=false
  --policy.n_action_steps=10
  --save_after_each_task=true --reinit_optimizer_each_task=true
  --tfidf_enable=true --tfidf_top_t=3072 --use_online_idf_stats=true --idf_exponent=1
  --protect_prior_slots=true --protect_beta=4 --protect_mode=rank --protect_u_norm=corefrac
  --memory_value_lr=2e-3 --memory_value_lr_end=2e-4 --memory_value_scheduler_type=linear
)

# ---- evaluation: tri (retention triangle) per task boundary; eval on the final checkpoint ----
EVAL_SEEDS=(1000 2000 3000 4000)
EVAL_ARGS=(--env.type=libero --env.task=libero_10 --eval.n_episodes=25 --eval.batch_size=5 --policy.n_action_steps=10)
