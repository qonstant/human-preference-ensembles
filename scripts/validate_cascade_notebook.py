"""Execute notebook 04 with expensive stages disabled, in a temporary local kernel."""
import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
import re
from copy import deepcopy

import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpecManager


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prepared", type=Path, help="Prepared manifest to show in the report")
    parser.add_argument("--matrix", type=Path, help="Observed matrix artifacts to summarize")
    parser.add_argument("--hardware-from", type=Path, help="Reuse actual startup hardware output in a CPU-only report")
    parser.add_argument("--notebook", choices=["archive/04_multi_reader_cascade.ipynb", "02_training_workflow.ipynb"], default="02_training_workflow.ipynb")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    root = Path(__file__).resolve().parents[1]
    notebook = nbformat.read(root / "notebooks" / args.notebook, as_version=4)
    nbformat.validate(notebook)
    notebook.metadata["report_slurm_job_id"] = os.environ.get("SLURM_JOB_ID")
    hardware_cell = None
    if args.hardware_from is not None:
        evidence = nbformat.read(args.hardware_from, as_version=4)
        hardware_cell = next(cell for cell in evidence.cells if cell.cell_type == "code" and 'subprocess.run(["nvidia-smi"]' in cell.source)
        if hardware_cell.execution_count is None or not hardware_cell.outputs or any(o.output_type == "error" for o in hardware_cell.outputs):
            raise ValueError("Startup hardware notebook has no successful executed evidence")
        text = "\n".join(str(o.get("text", "")) for o in hardware_cell.outputs)
        match = re.search(r"Slurm job:\s*(\S+)", text)
        job = os.environ.get("SLURM_JOB_ID")
        if job and (not match or match.group(1) != job):
            raise ValueError("Startup hardware evidence belongs to a different allocation")
    for index, cell in enumerate(notebook.cells):
        if cell.cell_type == "code":
            compile(cell.source, f"cell_{index}", "exec")
            for flag in ("RUN_PREPARE", "RUN_TABULAR", "RUN_META", "RUN_KAGGLE"):
                if f"{flag} = True" in cell.source:
                    raise ValueError("Disable expensive stages before notebook smoke validation")
    with tempfile.TemporaryDirectory(prefix="lmsys-notebook-kernel-") as temp:
        kernel = Path(temp) / "lmsys-cascade-test"
        kernel.mkdir()
        (kernel / "kernel.json").write_text(json.dumps({
            "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
            "display_name": "Cascade CPU test", "language": "python"}))
        manager = KernelManager(kernel_name="lmsys-cascade-test",
                                kernel_spec_manager=KernelSpecManager(kernel_dirs=[temp]))
        client = NotebookClient(notebook, km=manager, timeout=60, resources={"metadata": {"path": str(root)}})
        environment = dict(os.environ)
        if args.prepared is not None:
            environment["CASCADE_REPORT_PREPARED"] = str(args.prepared.resolve())
        if args.matrix is not None:
            environment["CASCADE_REPORT_MATRIX"] = str(args.matrix.resolve())
        if hardware_cell is not None:
            environment["CASCADE_REPORT_CACHED_HARDWARE"] = "1"
            environment["CUDA_VISIBLE_DEVICES"] = ""
        client.execute(env=environment)
    if hardware_cell is not None:
        target = next(cell for cell in notebook.cells if cell.cell_type == "code" and 'subprocess.run(["nvidia-smi"]' in cell.source)
        target.outputs = deepcopy(hardware_cell.outputs)
        target.metadata["hardware_evidence_source"] = args.hardware_from.name
        notebook.cells.insert(1, nbformat.v4.new_markdown_cell(
            "**Hardware evidence:** the output below was captured at allocation startup. "
            "This CPU-only snapshot refreshes saved training results; it does not rerun the GPU probe."))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    nbformat.write(notebook, args.output)
    print(f"Executed CPU notebook with expensive stages disabled: {args.output}")


if __name__ == "__main__":
    main()
