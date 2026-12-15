# Router warm-up + 60-task held-out routing audit on coverage_split_s0:
# Single-change arm enabling training of the expert anchor projection (.mlp.anchor_proj)
# during router warm-up (train_anchor_proj=true), against cell_s2_mix_s0/audit where
# anchor_proj stayed frozen at random initialization.
source "$REPO/cluster/jobs/smolvla/configs/cell_s2_mix_s0.sh"
NAME=wu_mix_s0_train_ancproj
MEMORY+=(
  --policy.memory_layer.train_anchor_proj=true
)
