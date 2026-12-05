#!/bin/bash
#SBATCH --job-name=lmsys-arena33k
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
: "${CASCADE_DATA:?Existing official-only prepared data}"
: "${CASCADE_BASES:?Existing local base map}"
: "${CASCADE_RUN_ROOT:?Unique existing output parent}"
: "${CASCADE_BATCH_SETTINGS:?Previously measured matching batch settings}"

cd "$HOME/LMSYS"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8
export CASCADE_ATTENTION=sdpa CASCADE_REPORT_NOTEBOOK=02_training_workflow.ipynb
unset PYTHONPATH
"$CASCADE_PYTHON" -c 'import os; from src.data import validate_prepared; m=validate_prepared(os.environ["CASCADE_DATA"]); assert m["data_policy"]=="arena33k_single_holdout" and m["validation_fold"]==0 and m["external_rows"]>0 and set(m["external_revisions"])=={"lmsys/chatbot_arena_conversations"}'
mkdir "$CASCADE_RUN_ROOT/notebooks"
export CASCADE_NOTEBOOK_HARDWARE="$CASCADE_RUN_ROOT/notebooks/06_hardware_executed.ipynb"
export CASCADE_NOTEBOOK_SNAPSHOTS="$CASCADE_RUN_ROOT/notebooks/snapshots"
"$CASCADE_PYTHON" -u scripts/validate_cascade_notebook.py --notebook "$CASCADE_REPORT_NOTEBOOK" \
 --prepared "$CASCADE_DATA" --output "$CASCADE_NOTEBOOK_HARDWARE"
finish_report() {
 status=$?
 trap - EXIT
 "$CASCADE_PYTHON" -u scripts/validate_cascade_notebook.py --notebook "$CASCADE_REPORT_NOTEBOOK" \
  --prepared "$CASCADE_DATA" --matrix "$CASCADE_RUN_ROOT/full" \
  --hardware-from "$CASCADE_NOTEBOOK_HARDWARE" \
  --output "$CASCADE_RUN_ROOT/notebooks/06_results_executed.ipynb" \
  || echo 'Report failed; preserve logs and inspect separately.'
 exit "$status"
}
trap finish_report EXIT
# Bounded application smoke tests use the NEW data manifest and reused settings.
# These are not repeated full training folds or experiment scores.
"$CASCADE_PYTHON" -u -m src.launch_matrix --mode pilot \
 --families qwen3_14b qwen25_14b modernbert qwen3_8b llama31_8b \
 --attention sdpa --data "$CASCADE_DATA" --bases "$CASCADE_BASES" \
 --batch-settings "$CASCADE_BATCH_SETTINGS" --output "$CASCADE_RUN_ROOT/pilot"
"$CASCADE_PYTHON" -u -m src.launch_matrix --mode full --single-split \
 --families qwen3_14b qwen25_14b modernbert qwen3_8b llama31_8b \
 --attention sdpa --data "$CASCADE_DATA" --bases "$CASCADE_BASES" \
 --batch-settings "$CASCADE_BATCH_SETTINGS" --pilot-evidence "$CASCADE_RUN_ROOT/pilot" \
 --output "$CASCADE_RUN_ROOT/full"
echo 'Five single-split fits completed; no weight averaging, repeated folds or meta training.'
