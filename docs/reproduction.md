# Reproduction

## Environment and data

Create a fresh Python environment and install `requirements.txt` for baseline work. For neural training, install a PyTorch build suitable for the target Linux/CUDA environment first, then install `requirements-cascade.txt`. The latter includes the Qwen dependencies from `requirements-qwen.txt`. Version ranges here document the project environment, not a guarantee for every CUDA platform.

The competition CSVs, exact fold manifest, eligible Arena data and model snapshots are not included. Obtain them under their respective terms. The external Arena dataset and Llama models may require separate access approval and authentication. Preserve the original fold assignments and record dataset/model revisions and hashes.

For a local CPU test suite with the necessary dependencies installed:

```bash
python -m pytest -q
```

For the baseline-only environment:

```bash
python -m pytest -q tests/test_bow.py tests/test_qwen_protocol.py
```

## Training on Slurm

`scripts/run_arena33k_holdout.sbatch` is the original HKU-oriented single-holdout launcher. It requires explicit environment variables: `CASCADE_PYTHON`, `CASCADE_DATA`, `CASCADE_BASES`, `CASCADE_BATCH_SETTINGS` and `CASCADE_RUN_ROOT`. It expects existing prepared data, a local base-model map, matching benchmark settings, and an environment capable of executing its report notebook. See `configs/README.md` before running it.

The resource directives and local paths reflect one cluster. Adapt them to your scheduler and allocation. The launcher starts independent readers on two allocated GPUs; it records startup hardware in the results notebook and logs each model. A Slurm submission or successful `sbatch --test-only` does not establish training success. After completion, verify each `completed.json`, validation predictions and log, not merely scheduler status.

The repository also includes `scripts/run_arena33k_continue_one_epoch.sbatch` for a new training phase initialized from saved weights, and `scripts/run_arena33k_one_epoch.sbatch` for a fresh one-epoch experiment. Both require verified existing job-20974 data, bases, settings and pilot evidence; the continuation additionally requires the saved checkpoint root. A one-epoch job was prepared but its results are not reported here. Inspect each wrapper and adjust cluster-specific paths before use.

The original final checkpoints do **not** save full optimizer, sampler and RNG state. They can be used for inference and a new continuation phase, but not an exact mid-epoch resume. Never overwrite them.

## Kaggle inference

`src/kaggle_cascade_v4.py` is the mixed-checkpoint adaptive inference implementation; `src/kaggle_blend.py` validates bundles and base fingerprints. It needs the original four decoder bases/adapters/heads, the continued ModernBERT checkpoint, the original prepared manifest metadata and offline dependencies. Those assets are deliberately absent here.

The original Kaggle runtime used 1,024-token inputs and two T4 GPUs. Confirm actual current competition rules, accelerator availability, package compatibility, resource mounts, deadlines and output schema before use. First run a small offline pilot and a representative runtime benchmark; visible test examples alone cannot establish hidden-test runtime. Never claim a completed Kaggle score without a completed scoring submission.
