# 60-task sequential adaptation on coverage_split_s0 combining Factor 1 (Bochner Product-Key routing)
# and Factor 2 (within-task Core50 consolidation at default cutoff --protect_hard_u=1.0):
#   - Starting checkpoint: wu_mix_s0_bochner_pq/aphase/checkpoints/010000/pretrained_model
#   - Completes the zero-confound 2x2 factorial table at Row 40 against cell_s2_mix_s0_seq40,
#     cell_s2_bochner_pq_seq40, and cell_s2_mix_s0_consol_seq40, and continues through all 60 tasks.
#   - Within each task's 5,000 steps:
#       steps 1..2000:    standard broad fit (top_t=3072, protect_hard_u=1.0) + read-footprint accumulation
#       steps 2001..3500: cosine retraction of non-core rows back to W_start (alpha: 1 -> 0) + core training
#       steps 3501..5000: pure-core polish on writable core50 C_k (u >= 1.0) with non-core pinned at W_start (w in {0, 1})
# Submit:
#   cluster/jobs/smolvla/chain.sh cluster/jobs/smolvla/configs/cell_s2_bochner_pq_consol_seq60.sh seq seq seq
#   cluster/jobs/smolvla/chain.sh cluster/jobs/smolvla/configs/cell_s2_bochner_pq_consol_seq60.sh triseed
source "$REPO/cluster/jobs/smolvla/configs/wu_mix_s0_bochner_pq.sh"
NAME=cell_s2_bochner_pq_consol_seq60
SEQ_INIT=$CLUSTER_ROOT/runs/wu_mix_s0_bochner_pq/aphase/checkpoints/010000/pretrained_model
SEQ_TASKS='[113,57,116,62,77,52,25,106,41,132,127,22,63,67,12,74,43,59,81,10,58,102,83,78,124,76,72,100,1,122,9,51,98,94,34,70,66,48,93,104,99,33,20,50,31,96,37,89,97,5,126,49,120,73,35,87,54,91,110,125]'
DS_TO_ENV='{"113":0,"57":1,"116":2,"62":3,"77":4,"52":5,"25":6,"106":7,"41":8,"132":9,"127":10,"22":11,"63":12,"67":13,"12":14,"74":15,"43":16,"59":17,"81":18,"10":19,"58":20,"102":21,"83":22,"78":23,"124":24,"76":25,"72":26,"100":27,"1":28,"122":29,"9":30,"51":31,"98":32,"94":33,"34":34,"70":35,"66":36,"48":37,"93":38,"104":39,"99":40,"33":41,"20":42,"50":43,"31":44,"96":45,"37":46,"89":47,"97":48,"5":49,"126":50,"49":51,"120":52,"73":53,"35":54,"87":55,"54":56,"91":57,"110":58,"125":59}'
RES_SEQ="tmem=80G,h_rt=72:00:00,tscratch=200G"
SEQ_ARGS+=(
  --eval.type=loss --eval_loss_n_batches=16 --log_freq=100
  --protect_hard_u=1.0
  --core_consolidation_enable=true --core_consolidation_broad_steps=2000 --core_consolidation_retract_steps=1500
  --current_task_rollout_episodes=20
  --env.type=libero --env.task=libero_mix_s0 --env.task_ids='[0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59]' --eval.batch_size=5
)
EVAL_ARGS=(--env.type=libero --env.task=libero_mix_s0 --eval.n_episodes=25 --eval.batch_size=5 --policy.n_action_steps=10)
RES_TRISEED="tmem=64G,h_rt=72:00:00,tscratch=40G"
TRI_WAIT_H=16
PRUNE_NONMILESTONE_CKPTS=1
