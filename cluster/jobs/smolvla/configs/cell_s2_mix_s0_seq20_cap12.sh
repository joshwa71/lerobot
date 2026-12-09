# Per-slot max-norm projection arm on the first 20 sequential tasks of the coverage split (research_log2 Entry 9).
# Identical to cell_s2_mix_s0_seq20 in every setting (same SEQ_INIT A-phase, same 20 tasks, --protect_hard_u=1.0,
# 5,000 steps/task, in-run loss matrix + 20 in-run rollouts, full 20x20 4-seed retention triangle), adding only:
#   --slot_max_norm_mode=task1_core_p90 --slot_max_norm_scale=1.2
# Task 1 trains uncapped on the clean table; at its boundary each unique value tensor (slot_down, slot_up) records
# its 90th-percentile core-slot L2 norm R, and for tasks 2..20 every writable (u < 1) slot is projected onto
# ||row||_2 <= 1.2 * R after optimizer.step(). Locked core slots (u >= 1) are untouched.
#   cluster/jobs/smolvla/chain.sh cluster/jobs/smolvla/configs/cell_s2_mix_s0_seq20_cap12.sh seq
#   cluster/jobs/smolvla/chain.sh cluster/jobs/smolvla/configs/cell_s2_mix_s0_seq20_cap12.sh triseed
source "$REPO/cluster/jobs/smolvla/configs/cell_s2_mix_s0_seq20.sh"
NAME=cell_s2_mix_s0_seq20_cap12
SEQ_ARGS+=(--slot_max_norm_mode=task1_core_p90 --slot_max_norm_scale=1.2)
