# Extending cell_s2_mix_s0_seq20 from 20 to 40 sequential tasks of the coverage split (research_log2 Entry 9).
# Same recipe as cell_s2_mix_s0_seq20 (hard core veto --protect_hard_u=1.0, 5,000 steps/task, in-run loss matrix,
# 20 in-run rollouts of each newly trained task, paired layouts, 25 episodes x 4 paired seeds).
# Tasks 1..40: 21 from libero_90, 19 from libero_ext, 21 two-step (tasks 21..40 add 9 libero_90, 11 libero_ext, 8 two-step).
#
# Resumes cleanly from cell_s2_mix_s0_seq20's completed boundary 20 (step 100000) and copies its completed tri rows 1..20
# so seq trains only tasks 21..40 (~48 h) and triseed evaluates rows 21..40 (~50 h/seed):
#   R=$CLUSTER_ROOT/runs
#   mkdir -p $R/cell_s2_mix_s0_seq40/seq/checkpoints $R/cell_s2_mix_s0_seq40/tri
#   rsync -a $R/cell_s2_mix_s0_seq20/seq/checkpoints/100000 $R/cell_s2_mix_s0_seq40/seq/checkpoints/
#   ln -sfn 100000 $R/cell_s2_mix_s0_seq40/seq/checkpoints/last
#   rsync -a $R/cell_s2_mix_s0_seq20/seq/eval $R/cell_s2_mix_s0_seq20/seq/memory_by_task $R/cell_s2_mix_s0_seq40/seq/
#   rsync -a $R/cell_s2_mix_s0_seq20/tri/ $R/cell_s2_mix_s0_seq40/tri/
# then:
#   cluster/jobs/smolvla/chain.sh cluster/jobs/smolvla/configs/cell_s2_mix_s0_seq40.sh seq
#   cluster/jobs/smolvla/chain.sh cluster/jobs/smolvla/configs/cell_s2_mix_s0_seq40.sh triseed
source "$REPO/cluster/jobs/smolvla/configs/cell_s2_mix_s0.sh"
NAME=cell_s2_mix_s0_seq40
SEQ_INIT=$CLUSTER_ROOT/runs/cell_s2_mix_s0/aphase/checkpoints/010000/pretrained_model
SEQ_TASKS='[113,57,116,62,77,52,25,106,41,132,127,22,63,67,12,74,43,59,81,10,58,102,83,78,124,76,72,100,1,122,9,51,98,94,34,70,66,48,93,104]'
DS_TO_ENV='{"113":0,"57":1,"116":2,"62":3,"77":4,"52":5,"25":6,"106":7,"41":8,"132":9,"127":10,"22":11,"63":12,"67":13,"12":14,"74":15,"43":16,"59":17,"81":18,"10":19,"58":20,"102":21,"83":22,"78":23,"124":24,"76":25,"72":26,"100":27,"1":28,"122":29,"9":30,"51":31,"98":32,"94":33,"34":34,"70":35,"66":36,"48":37,"93":38,"104":39,"99":40,"33":41,"20":42,"50":43,"31":44,"96":45,"37":46,"89":47,"97":48,"5":49,"126":50,"49":51,"120":52,"73":53,"35":54,"87":55,"54":56,"91":57,"110":58,"125":59}'
RES_SEQ="tmem=64G,h_rt=72:00:00,tscratch=200G"
SEQ_ARGS+=(
  --eval.type=loss --eval_loss_n_batches=16 --log_freq=100
  --protect_hard_u=1.0
  --current_task_rollout_episodes=20
  --env.type=libero --env.task=libero_mix_s0 --env.task_ids='[20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39]' --eval.batch_size=5
)
EVAL_ARGS=(--env.type=libero --env.task=libero_mix_s0 --eval.n_episodes=25 --eval.batch_size=5 --policy.n_action_steps=10)
TRI_ROWS="21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39 40"
RES_TRISEED="tmem=64G,h_rt=72:00:00,tscratch=40G"
TRI_WAIT_H=12
