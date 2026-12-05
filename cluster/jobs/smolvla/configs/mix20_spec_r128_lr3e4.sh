# Per-task LoRA specialists for the 20 tasks of cell_s2_mix_s0_seq20 (research_log2 Entry 8): the per-task ceiling
# against which the memory run's just-trained (diagonal) success is read, as ext20_spec_r128_v6 was for the libero_ext
# 20-task run (Entry 5). From this split's own stage-1 base (configs/mix_s0_base.sh, memory-free), on
# libero_mix_s0_seq; rank 128, alpha = r, 5k steps, LR 3e-4 linear to 3e-5 for every task (at 1e-3, 3 of the 20
# libero_ext specialists diverged; Entry 5 addendum); each evaluated on its own env of the fused suite libero_mix_s0
# (25 episodes x seeds 1000, 2000). 4 jobs of 5 specialists (the dataset staged once per job).
#   cluster/jobs/smolvla/chain.sh cluster/jobs/smolvla/configs/mix20_spec_r128_lr3e4.sh spec
RANK=128 LR=3e-4
source "$REPO/cluster/jobs/smolvla/configs/lora_common.sh"
NAME=mix20_spec_r128_lr3e4
STAGE1_CKPT=$CLUSTER_ROOT/runs/smolvla_mix_s0_base/stage1/checkpoints/050000/pretrained_model
SEQ_DATASET=libero_mix_s0_seq
SEQ_TASKS='[113,57,116,62,77,52,25,106,41,132,127,22,63,67,12,74,43,59,81,10]'
DS_TO_ENV='{"113":0,"57":1,"116":2,"62":3,"77":4,"52":5,"25":6,"106":7,"41":8,"132":9,"127":10,"22":11,"63":12,"67":13,"12":14,"74":15,"43":16,"59":17,"81":18,"10":19,"58":20,"102":21,"83":22,"78":23,"124":24,"76":25,"72":26,"100":27,"1":28,"122":29,"9":30,"51":31,"98":32,"94":33,"34":34,"70":35,"66":36,"48":37,"93":38,"104":39,"99":40,"33":41,"20":42,"50":43,"31":44,"96":45,"37":46,"89":47,"97":48,"5":49,"126":50,"49":51,"120":52,"73":53,"35":54,"87":55,"54":56,"91":57,"110":58,"125":59}'
SPEC_GROUP=5
RES_SPEC="tmem=64G,h_rt=24:00:00,tscratch=200G"   # libero_mix_s0_seq 62 GB + its HF datasets cache + base
EVAL_SEEDS=(1000 2000)
EVAL_ARGS=(--env.type=libero --env.task=libero_mix_s0 --eval.n_episodes=25 --eval.batch_size=5 --policy.n_action_steps=10)
