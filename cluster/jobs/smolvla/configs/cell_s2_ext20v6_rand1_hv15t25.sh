# cell_s2_ext20v6_rand1 continued from its boundary 15 with the hard veto at u >= 0.25 (research_log2 Entry 6, second
# arm). The first arm (configs/cell_s2_ext20v6_rand1_hv15.sh, veto at u = 1, i.e. each earlier task's core-50) closed
# the protection leak but task 3 still collapsed when task 11 trained (row 16: 16 and 20 at seeds 1000 and 2000;
# original 8 and 8): task 11's writes still reached 9.5% of task 3's read mass, all in its unprotected tail. With
# corefrac usefulness, u >= 0.25 marks every slot an earlier task read at least a quarter as often as its core-50
# boundary: 81% of a task's read mass (core-50: 51%), and it would leave 2.2% of task 3's read mass under task 11's
# writes (9.6% at u = 1). The cost: 71% of each value table is vetoed while task 16 trains, 76% by task 20 (31% and
# 35% at u = 1). Everything else, the setup and the evaluation (rows 16 and 20) as the first arm:
#   R=$CLUSTER_ROOT/runs; mkdir -p $R/cell_s2_ext20v6_rand1_hv15t25/seq/checkpoints
#   rsync -a $R/cell_s2_ext20v6_rand1/seq/checkpoints/075000 $R/cell_s2_ext20v6_rand1_hv15t25/seq/checkpoints/
#   ln -sfn 075000 $R/cell_s2_ext20v6_rand1_hv15t25/seq/checkpoints/last
#   cluster/jobs/smolvla/chain.sh cluster/jobs/smolvla/configs/cell_s2_ext20v6_rand1_hv15t25.sh seq
#   cluster/jobs/smolvla/chain.sh cluster/jobs/smolvla/configs/cell_s2_ext20v6_rand1_hv15t25.sh triseed
source "$REPO/cluster/jobs/smolvla/configs/cell_s2_ext20v6_rand1.sh"
NAME=cell_s2_ext20v6_rand1_hv15t25
SEQ_ARGS+=(--protect_hard_u=0.25)
TRI_ROWS="16 20"
RES_SEQ="tmem=64G,h_rt=24:00:00,tscratch=200G"   # 5 tasks x ~1.9 h
RES_TRISEED="tmem=48G,h_rt=24:00:00,tscratch=40G"
