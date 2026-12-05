#!/bin/bash
#SBATCH --job-name=lmsys-continue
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
: "${CASCADE_SOURCE_ROOT:?Original job 20974 full directory}"
: "${CASCADE_PILOT_ROOT:?Original matching job 20974 pilot directory}"

cd "$HOME/LMSYS"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8
export CASCADE_ATTENTION=sdpa CASCADE_REPORT_NOTEBOOK=06_arena33k_single_holdout.ipynb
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
# Verify that a real saved adapter and head can be made trainable, stepped,
# saved, reloaded, and evaluated. A smoke failure prevents the full matrix.
SMOKE_BASE=$("$CASCADE_PYTHON" -c 'import json,os; print(json.load(open(os.environ["CASCADE_BASES"]))["qwen3_14b"])')
SMOKE_GPU="${CUDA_VISIBLE_DEVICES%%,*}"
CUDA_VISIBLE_DEVICES="$SMOKE_GPU" "$CASCADE_PYTHON" -u -m src.continue_entry \
 --family qwen3_14b --fold 0 --base "$SMOKE_BASE" --data "$CASCADE_DATA" \
 --continue-bundle "$CASCADE_SOURCE_ROOT/qwen3_14b/fold0/checkpoint_final" \
 --output "$CASCADE_RUN_ROOT/continuation-smoke" --epochs 1 --pilot-rows 6 \
 --validation-at-end --batch-size 1 --grad-accum 1 --attention sdpa --workers 0
# Existing job-20974 pilot evidence is checked against data and batch settings.
# This run loads the saved 1.5-epoch weights and starts a new optimizer/shuffle.
"$CASCADE_PYTHON" -u -m src.continue_matrix --mode full --single-split \
 --families qwen3_14b qwen25_14b modernbert qwen3_8b llama31_8b \
 --attention sdpa --data "$CASCADE_DATA" --bases "$CASCADE_BASES" \
 --batch-settings "$CASCADE_BATCH_SETTINGS" --pilot-evidence "$CASCADE_PILOT_ROOT" \
 --source-root "$CASCADE_SOURCE_ROOT" --output "$CASCADE_RUN_ROOT/full"
echo 'One additional epoch completed; new optimizer and shuffle; total exposure approximately 2.5 epochs.'
