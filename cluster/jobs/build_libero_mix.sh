#!/bin/bash
# Build one part of a libero_90 + libero_ext split (scripts/libero_tasks/coverage_split.py) into $HF_LEROBOT_HOME/$NAME
# with scripts/datasets/build_libero_mix.py. CPU-only. Defaults: the pretraining part of coverage_split_s0.
#   qsub -l 'h=!(dip-207-1*|dip-207-2*|strangepork-205-1*)' cluster/jobs/build_libero_mix.sh
#   qsub -l 'h=!(...)' -v PART=sequence,NAME=libero_mix_s0_seq cluster/jobs/build_libero_mix.sh
# Scratch: the sources are staged one at a time and deleted after their subset (libero_90 65 GB, libero_ext_v6
# 70 GB), so the peak is the merge (two subsets + the merged copy) or the stats pass (the merged copy + its HF
# datasets cache): ~160 GB for the pretraining part. The result is copied to /SAN and renamed into place.
#$ -S /bin/bash
#$ -N build_libero_mix
# tmem and tscratch are per slot (SGE consumables), so x8: 64 GB of memory and 200 GB of scratch. (3 Dec 26:
# tscratch=200G asked for 1.6 TB and the job could never start.) No h_vmem: the stats pass memory-maps the merged
# dataset's arrow files (~80 GB), and h_vmem=8G (64 GB of address space) failed it with "Memory mapping file failed".
#$ -l tmem=8G,h_rt=16:00:00,tscratch=25G
#$ -pe smp 8
#$ -R y
#$ -j y
#$ -o /SAN/vision/jo71_vla_wd/logs/
set -euo pipefail
source /SAN/vision/jo71_vla_wd/lerobot/cluster/env.sh
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONFAULTHANDLER=1
PART=${PART:-pretrain}
SPLIT=${SPLIT:-scripts/libero_tasks/coverage_split_s0.json}
NAME=${NAME:-libero_mix_s0_pre}
D=$HF_LEROBOT_HOME
echo "== $(hostname) $(date) job=$JOB_ID slots=$NSLOTS PART=$PART SPLIT=$SPLIT NAME=$NAME"
cd "$REPO/scripts/datasets"
git log -1 --format='== repo %h %s'
if [ -f "$D/$NAME/meta/info.json" ]; then echo "== $D/$NAME already exists; nothing to do"; exit 0; fi
scratch_setup
META=$SCRATCH/meta_only
for src in libero_90 libero_ext_v6; do mkdir -p "$META/$src" && cp -r "$D/$src/meta" "$META/$src/"; done
ARGS=(--split "$REPO/$SPLIT" --part "$PART" --repo-id "$NAME" --work "$SCRATCH/work" --out "$SCRATCH/$NAME")
py() { timeout -s ABRT "$1" "$REPO/cluster/bin/ctr" python build_libero_mix.py "${ARGS[@]}" "${@:2}"; }

echo "== libero_90 subset $(date)"
L90=$(scratch_copy "$D/libero_90")
py 3h --stage subset --source libero_90 --l90 "$L90" --ext "$META/libero_ext_v6"
rm -rf "$L90"
echo "== libero_ext subset $(date)"
EXT=$(scratch_copy "$D/libero_ext_v6")
py 3h --stage subset --source libero_ext --l90 "$META/libero_90" --ext "$EXT"
rm -rf "$EXT"
echo "== merge + checks + stats $(date)"
py 8h --stage merge --l90 "$META/libero_90" --ext "$META/libero_ext_v6" --stats-workers 4
echo "== copy to /SAN $(date)"
timeout 4h rsync -a --timeout=600 "$SCRATCH/$NAME/" "$D/.$NAME.tmp/"
mv -T "$D/.$NAME.tmp" "$D/$NAME"
echo "== done $(date): $D/$NAME"
