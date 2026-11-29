# cell_s2_ext20v6_rand1 continued from its boundary 15 with the protection leak closed (research_log2 Entry 6).
# In rank mode the update set is the top tfidf_top_t (3072) READ slots by protected score, so when a batch reads fewer
# than 3072 slots outside the prior cores, protected (u = 1, score 0) slots fill the rest of the set. In
# cell_s2_ext20v6_rand1 this leak was 0 for tasks 2-8 and 2.5-14% of the update events of the one-step tasks from
# task 9 on (25, 11, 37, 15, 35), and those rows cost the earlier tasks most (task 3: 72 -> 10 when task 11 trained).
# Here tasks 16-20 (11, 29, 37, 15, 35) train from the same boundary-15 state with --protect_hard_u=1.0, which takes
# the u = 1 slots out of candidacy (the update set shrinks instead). Everything else is the original run's.
# Setup (once, on a login node, before submitting): the original's boundary 15 as this run's last checkpoint
#   R=$CLUSTER_ROOT/runs; mkdir -p $R/cell_s2_ext20v6_rand1_hv15/seq/checkpoints
#   rsync -a $R/cell_s2_ext20v6_rand1/seq/checkpoints/075000 $R/cell_s2_ext20v6_rand1_hv15/seq/checkpoints/
#   ln -sfn 075000 $R/cell_s2_ext20v6_rand1_hv15/seq/checkpoints/last
# then  cluster/jobs/smolvla/chain.sh cluster/jobs/smolvla/configs/cell_s2_ext20v6_rand1_hv15.sh seq
#       cluster/jobs/smolvla/chain.sh cluster/jobs/smolvla/configs/cell_s2_ext20v6_rand1_hv15.sh triseed
# The triangle covers rows 16 (task 3 right after task 11) and 20 (the final row), against the original's.
source "$REPO/cluster/jobs/smolvla/configs/cell_s2_ext20v6_rand1.sh"
NAME=cell_s2_ext20v6_rand1_hv15
SEQ_ARGS+=(--protect_hard_u=1.0)
TRI_ROWS="16 20"
RES_SEQ="tmem=64G,h_rt=24:00:00,tscratch=200G"   # 5 tasks x ~1.9 h
RES_TRISEED="tmem=48G,h_rt=24:00:00,tscratch=40G"
