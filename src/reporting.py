"""CPU-only reporting after actual fold completion; never initialize CUDA."""
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import subprocess
import sys
import json

from .contracts import write_json


def training_bar(total, description, stream=None, unit="update", leave=True):
    from tqdm.auto import tqdm
    return tqdm(total=total, desc=description, unit=unit, mininterval=5,
                dynamic_ncols=True, disable=False, leave=leave, file=stream or sys.stderr)


def read_training_history(path):
    """A concurrent reader may see only the prefix of the last appended line."""
    lines = Path(path).read_text().splitlines()
    rows = []
    for index, line in enumerate(lines):
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if index != len(lines) - 1:
                raise
    return rows


def progress_row(family, fold, progress, complete=False):
    n, total = progress["update"], progress["total_updates"]
    fraction = min(1.0, max(0.0, n / total))
    blocks = round(fraction * 12)
    eta = progress.get("training_updates_eta_seconds")
    return {"Reader": family, "Fold": fold, "Progress": "#" * blocks + "." * (12 - blocks) + f" {fraction:.1%}",
            "Updates": f"{n:,}/{total:,}", "Train loss": progress.get("training_loss_interval"),
            "Validation log loss": progress.get("validation_log_loss"),
            "Examples/s": progress.get("examples_per_second"), "Learning rate": progress.get("learning_rate"),
            "Training-only ETA (h)": eta / 3600 if eta is not None else None,
            "Saved state": "Completed" if complete else "Incomplete / last recorded"}


def snapshot_after_fold(data, matrix, family, fold):
    directory = os.environ.get("CASCADE_NOTEBOOK_SNAPSHOTS")
    hardware = os.environ.get("CASCADE_NOTEBOOK_HARDWARE")
    if not directory or not hardware:
        return None
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    tag = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    prefix = "06" if os.environ.get("CASCADE_REPORT_NOTEBOOK") in ("06_arena33k_single_holdout.ipynb", "02_training_workflow.ipynb") else "05" if os.environ.get("CASCADE_REPORT_NOTEBOOK") == "05_all_official_training.ipynb" else "04"
    task = "all" if prefix == "05" else f"fold{fold}"
    stem = f"{prefix}_{Path(matrix).name}_{family}_{task}_{tag}"
    output = directory / (stem + ".ipynb")
    status = directory / (stem + ".json")
    command = [sys.executable, "scripts/validate_cascade_notebook.py", "--prepared", str(data),
               "--matrix", str(matrix), "--hardware-from", hardware, "--output", str(output)]
    if os.environ.get("CASCADE_REPORT_NOTEBOOK"):
        command += ["--notebook", os.environ["CASCADE_REPORT_NOTEBOOK"]]
    try:
        with (directory / (stem + ".log")).open("x") as log:
            subprocess.run(command, check=True, timeout=300, stdout=log, stderr=subprocess.STDOUT,
                           env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
        if not output.is_file():
            raise RuntimeError("Notebook executor returned without a saved notebook")
        latest = directory.parent / f"{prefix}_results_latest.ipynb"
        temporary = latest.with_suffix(".partial.ipynb")
        shutil.copyfile(output, temporary)
        os.replace(temporary, latest)
        write_json(status, {"status": "saved", "notebook": output.name, "family": family,
                            "fold": fold, "hardware": "captured at this allocation's startup"})
        return output
    except Exception as exc:
        # Presentation failure must not discard an otherwise successful training fit.
        write_json(status, {"status": "report_failed", "family": family, "fold": fold,
                            "error_type": type(exc).__name__, "error": str(exc)})
        print(f"Notebook snapshot failed for {family}/fold{fold}; see {status}", flush=True)
        return None
