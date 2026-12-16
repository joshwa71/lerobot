# Router warm-up + 60-task held-out routing audit on coverage_split_s0:
# Combines VLM sentence-anchor mixing + learned attention pooling + trainable expert anchor
# projection at balanced mix ratio 0.35, while replacing unweighted mean separation with
# per-task Lp margin violation norm (margin=0.05, power=2.0) and negatives-only SupCon
# (contrastive_negatives_only=true) to reduce background footprint compression.
source "$REPO/cluster/jobs/smolvla/configs/cell_s2_mix_s0.sh"
NAME=wu_mix_s0_marginlp_w35
MEMORY+=(
  --policy.memory_layer.vlm_instr_anchor_weight=0.35
  --policy.memory_layer.expert_anchor_weight=0.35
  --policy.memory_layer.instr_attn_pool=true
  --policy.memory_layer.train_anchor_proj=true
)
WARMUP_ARGS+=(
  --policy.memory_layer.contrastive_negatives_only=true
  --policy.memory_layer.routing_separation_margin=0.05
  --policy.memory_layer.routing_separation_power=2.0
)
