# LoRA specialists at LR 3e-4 for the tasks whose ext20_spec_r128_v6 specialist (LR 1e-3) diverged (research_log2
# Entry 5 addendum), beside configs/ext20_spec_r128_v6_t59_lr3e4.sh (task 59, which trained cleanly at 3e-4: loss
# 0.069 at 5k, 50 against 0 at 1e-3):
#   5  put the macaroni on the cabinet: loss 0.28 at 1k -> 0.76 at 2.2k, grad norm 6.9 at 3k, 0.38 at 5k; scored 48
#   18 put the ketchup in the fridge and put the macaroni in the tray: 0.30 -> 1.41 at ~2k, grad norm 39; scored 0
# Everything else as ext20_spec_r128_v6 (the full libero_ext_v6, rank 128, 5k steps, LR linear to LR/10, 25 episodes
# x seeds 1000, 2000). One job for both (the dataset is staged once).
#   cluster/jobs/smolvla/chain.sh cluster/jobs/smolvla/configs/ext20_spec_r128_v6_lr3e4_reruns.sh spec
RANK=128 LR=3e-4
source "$REPO/cluster/jobs/smolvla/configs/lora_common.sh"
NAME=ext20_spec_r128_v6_lr3e4_reruns
SEQ_DATASET=libero_ext_v6
SEQ_TASKS='[5,18]'
DS_TO_ENV="{$(for i in $(seq 0 59); do printf '"%d":%d,' "$i" "$i"; done | sed 's/,$//')}"
SPEC_GROUP=2
RES_SPEC="tmem=64G,h_rt=24:00:00,tscratch=200G"   # the full libero_ext_v6: 70 GB + its HF datasets cache
EVAL_SEEDS=(1000 2000)
EVAL_ARGS=(--env.type=libero --env.task=libero_ext --eval.n_episodes=25 --eval.batch_size=5 --policy.n_action_steps=10)
