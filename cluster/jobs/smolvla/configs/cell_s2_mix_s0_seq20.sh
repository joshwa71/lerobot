# The first 20 sequential tasks of the coverage split (research_log2 Entry 7) on the memory cell: the paper cell's
# sequential stage from this split's own A-phase (cell_s2_mix_s0), as the libero_ext 20-task run (cell_s2_ext20v6_rand1:
# 5,000 steps per task, the in-run loss matrix, 20 in-run rollouts of the just-trained task, the full retention triangle
# as 4 triseed jobs), plus the agreed leak patch (--protect_hard_u=1.0, research_log2 Entry 6).
# Envs: the fused suite libero_mix_s0 (src/lerobot/envs/libero_ext/suites/libero_mix_s0.json), the 60 sequential tasks
# in order, from libero_90 and libero_ext, each under its dataset's instruction; env id = position, so DS_TO_ENV maps a
# task's index in the merged 133-task table to its position.
#   cluster/jobs/smolvla/chain.sh cluster/jobs/smolvla/configs/cell_s2_mix_s0_seq20.sh seq
#   cluster/jobs/smolvla/chain.sh cluster/jobs/smolvla/configs/cell_s2_mix_s0_seq20.sh triseed
source "$REPO/cluster/jobs/smolvla/configs/cell_s2_mix_s0.sh"
NAME=cell_s2_mix_s0_seq20
SEQ_INIT=$CLUSTER_ROOT/runs/cell_s2_mix_s0/aphase/checkpoints/010000/pretrained_model
SEQ_TASKS='[113,57,116,62,77,52,25,106,41,132,127,22,63,67,12,74,43,59,81,10]'
DS_TO_ENV='{"113":0,"57":1,"116":2,"62":3,"77":4,"52":5,"25":6,"106":7,"41":8,"132":9,"127":10,"22":11,"63":12,"67":13,"12":14,"74":15,"43":16,"59":17,"81":18,"10":19,"58":20,"102":21,"83":22,"78":23,"124":24,"76":25,"72":26,"100":27,"1":28,"122":29,"9":30,"51":31,"98":32,"94":33,"34":34,"70":35,"66":36,"48":37,"93":38,"104":39,"99":40,"33":41,"20":42,"50":43,"31":44,"96":45,"37":46,"89":47,"97":48,"5":49,"126":50,"49":51,"120":52,"73":53,"35":54,"87":55,"54":56,"91":57,"110":58,"125":59}'
RES_SEQ="tmem=64G,h_rt=72:00:00,tscratch=200G"   # libero_mix_s0_seq 62 GB + cache + init + checkpoints in flight
SEQ_ARGS+=(
  --eval.type=loss --eval_loss_n_batches=16 --log_freq=100
  --protect_hard_u=1.0
  --current_task_rollout_episodes=20
  --env.type=libero --env.task=libero_mix_s0 --env.task_ids='[0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19]' --eval.batch_size=5
)
EVAL_ARGS=(--env.type=libero --env.task=libero_mix_s0 --eval.n_episodes=25 --eval.batch_size=5 --policy.n_action_steps=10)
# one seed's whole triangle: 210 task evaluations of 25 episodes, plus waiting on training
RES_TRISEED="tmem=48G,h_rt=72:00:00,tscratch=40G"
TRI_WAIT_H=8
