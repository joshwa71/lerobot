# Task 59 (open the top drawer and put the popcorn in it) specialist at LR 3e-4, beside ext20_spec_r128_v6 (research_log2
# Entry 5, updates of 27 Nov). That run's LR 1e-3 specialist for 59 (job 7862170, 28 Nov) diverged: loss 0.28 at 800
# steps -> 1.42 at 2k, gradient norm up to 11.7, still 0.40 at 5k (other tasks end near 0.1), as on the v6 panel (the
# 15k LR 1e-3 arm diverged at ~1.2k; LR 3e-4 trained it to 52%). Everything else as ext20_spec_r128_v6 (the full
# libero_ext_v6, rank 128, 5k steps, LR linear to LR/10, 25 episodes x seeds 1000, 2000), so it reads as that run's
# specialist for 59 at the stable LR.
#   cluster/jobs/smolvla/chain.sh cluster/jobs/smolvla/configs/ext20_spec_r128_v6_t59_lr3e4.sh spec
RANK=128 LR=3e-4
source "$REPO/cluster/jobs/smolvla/configs/lora_common.sh"
NAME=ext20_spec_r128_v6_t59_lr3e4
SEQ_DATASET=libero_ext_v6
SEQ_TASKS='[59]'
DS_TO_ENV="{$(for i in $(seq 0 59); do printf '"%d":%d,' "$i" "$i"; done | sed 's/,$//')}"
SPEC_GROUP=1
RES_SPEC="tmem=64G,h_rt=24:00:00,tscratch=200G"   # the full libero_ext_v6: 70 GB + its HF datasets cache
EVAL_SEEDS=(1000 2000)
EVAL_ARGS=(--env.type=libero --env.task=libero_ext --eval.n_episodes=25 --eval.batch_size=5 --policy.n_action_steps=10)
