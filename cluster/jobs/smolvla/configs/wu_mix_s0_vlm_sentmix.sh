# Router warm-up + 60-task held-out routing audit on coverage_split_s0:
# Mixes the RMS-normalized instruction sentence summary into VLM instruction-token routing
# queries (vlm_instr_anchor_weight=0.5) and uses a zero-initialized learned attention pooler
# over the instruction tokens (instr_attn_pool=true) for both VLM and expert summaries.
# Compare audit/memory_by_task against cell_s2_mix_s0/audit via probe_collision_routing.py.
source "$REPO/cluster/jobs/smolvla/configs/cell_s2_mix_s0.sh"
NAME=wu_mix_s0_vlm_sentmix
MEMORY+=(
  --policy.memory_layer.vlm_instr_anchor_weight=0.5
  --policy.memory_layer.instr_attn_pool=true
)
