#!/bin/bash
#SBATCH --job-name=lmsys-one-epoch
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100-sxm4-40gb:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=4-00:00:00
set -euo pipefail
umask 077
: "${CASCADE_PYTHON:?Existing cascade environment Python}"
: "${CASCADE_DATA:?Original job 20974 prepared data}"
: "${CASCADE_BASES:?Original verified base map}"
: "${CASCADE_RUN_ROOT:?Unique new output directory}"
: "${CASCADE_BATCH_SETTINGS:?Original matching measured batch settings}"
: "${CASCADE_PILOT_ROOT:?Original job 20974 pilot directory}"
cd "$HOME/LMSYS"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8
export CASCADE_ATTENTION=sdpa
unset PYTHONPATH
"$CASCADE_PYTHON" -c 'import os; from src.data import validate_prepared; m=validate_prepared(os.environ["CASCADE_DATA"]); assert m["data_policy"]=="arena33k_single_holdout" and m["validation_fold"]==0 and m["external_rows"]==24271 and set(m["external_revisions"])=={"lmsys/chatbot_arena_conversations"}'
nvidia-smi > "$CASCADE_RUN_ROOT/nvidia-smi.txt"
# The existing pilot and measured settings are checked for provenance by the launcher.
"$CASCADE_PYTHON" -u -m src.one_epoch_matrix --mode full --single-split \
 --families qwen3_14b qwen25_14b modernbert qwen3_8b llama31_8b \
 --attention sdpa --data "$CASCADE_DATA" --bases "$CASCADE_BASES" \
 --batch-settings "$CASCADE_BATCH_SETTINGS" --pilot-evidence "$CASCADE_PILOT_ROOT" \
 --output "$CASCADE_RUN_ROOT/full"
echo 'Five fresh one-epoch fits completed. Inspect model completion markers and validation artifacts.'
