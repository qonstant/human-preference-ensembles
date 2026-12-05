# Configuration examples

`model_paths.example.json` shows the structure expected by `--bases` in `src.launch_matrix`. Replace every placeholder with an absolute path to the matching **base** snapshot on the machine running the job. The file is illustrative; it is not a functional or validated model map.

The Slurm wrapper additionally requires a prepared data directory, a provenance-matching measured batch-settings file, a new run root and the Python interpreter. These are provided as `CASCADE_DATA`, `CASCADE_BATCH_SETTINGS`, `CASCADE_RUN_ROOT` and `CASCADE_PYTHON`; `CASCADE_BASES` points to your completed model map. The wrapper runs bounded pilots before full training. Never place tokens or passwords in these files.
