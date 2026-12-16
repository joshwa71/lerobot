# Router warm-up + 60-task held-out routing audit (+ A-phase) on coverage_split_s0:
# Factorized Product-Key routing (pq_bochner_rff=true):
#   - Half 1 (q1, K1): frame-invariant pre-vision circular-shift token-bound Bochner Random
#     Fourier Features (gamma=1.4, shift=37, seed=17), separating same-scene, single-modifier,
#     and word-order permutation instructions onto disjoint Half-1 row subsets.
#   - Half 2 (q2, K2): pure RMS-normalized layer-local token/state features (vlm_router_pool=state,
#     expert_anchor_pool=""), preserving intra-task state-conditional trajectory capacity (core50).
source "$REPO/cluster/jobs/smolvla/configs/cell_s2_mix_s0.sh"
NAME=wu_mix_s0_bochner_pq
MEMORY+=(
  --policy.memory_layer.pq_bochner_rff=true
  --policy.memory_layer.pq_bochner_gamma=1.4
  --policy.memory_layer.pq_bochner_shift=37
  --policy.memory_layer.pq_bochner_seed=17
  --policy.memory_layer.pq_bochner_inv_tau=8.0
  --policy.memory_layer.pq_bochner_margin=0.03
  --policy.memory_layer.pq_s2_ratio=0.3375
  --policy.memory_layer.vlm_pq_s2_ratio=1.5
  --policy.memory_layer.pq_s1_row_band='[3.0,6.0]'
  --policy.memory_layer.vlm_pq_s1_row_band='[6.0,10.0]'
  --policy.memory_layer.vlm_router_pool=state
  --policy.memory_layer.expert_anchor_pool=""
)
WARMUP_ARGS+=(
  --policy.memory_layer.contrastive_loss_weight=0.0
  --policy.memory_layer.routing_inter_task_separation_weight=4.0
  --policy.memory_layer.routing_intra_task_locality_weight=2.0
  --policy.memory_layer.routing_global_balance_weight=2.0
)
