"""Deadline-stage contracts: unchanged folds, early results and free-GPU dispatch."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

from src.contracts import MODELS, PROTOCOL, file_digest, save_predictions, write_json
from src.early_results import evaluate
from src.launch_matrix import build_tasks
from src.official_only import derive


def prepared_fixture(folder):
    folder.mkdir()
    frame = pd.DataFrame([{"id": str(i), "prompt": "question", "response_a": "answer a",
        "response_b": "answer b", "source": "official", "prompt_hash": f"g{i}",
        "pair_hash": f"p{i}", "label": i % 3, "fold": i % 5} for i in range(60)])
    frame.to_parquet(folder / "train_folds.parquet", index=False)
    frame.drop(columns="fold").iloc[:1].to_parquet(folder / "external_dedup.parquet", index=False)
    write_json(folder / "manifest.json", {"protocol": PROTOCOL, "official_rows": len(frame),
        "external_rows": 1, "external_revisions": {"synthetic": "test"},
        "prepared_sha256": {name: file_digest(folder / name) for name in
                             ("train_folds.parquet", "external_dedup.parquet")}})
    return frame


def test_official_only_keeps_existing_fold_bytes_and_sources(tmp_path):
    source = tmp_path / "source"
    frame = prepared_fixture(source)
    before = {p.name: p.read_bytes() for p in source.iterdir()}
    manifest = derive(source, tmp_path / "official")
    assert manifest["external_rows"] == 0
    assert manifest["parent_manifest_sha256"] == file_digest(source / "manifest.json")
    assert (source / "train_folds.parquet").read_bytes() == (tmp_path / "official/train_folds.parquet").read_bytes()
    assert pd.read_parquet(tmp_path / "official/external_dedup.parquet").empty
    assert before == {p.name: p.read_bytes() for p in source.iterdir()}
    with pytest.raises(FileExistsError):
        derive(source, tmp_path / "official")


def test_round_robin_light_first_order():
    names = ["modernbert", "qwen3_8b", "llama31_8b"]
    assert build_tasks(names, "full", [0]) == [(name, 0) for name in names]
    assert build_tasks(names, "full")[:6] == [(name, fold) for fold in [0, 1] for name in names]
    with pytest.raises(ValueError):
        build_tasks(names, "full", [4])


def test_requested_priority_keeps_original_17_checkpoint_counts():
    from collections import Counter
    from src.launch_matrix import TRAINING_ORDER
    tasks=build_tasks(TRAINING_ORDER,'full')
    assert tasks[:2]==[('qwen3_14b',0),('qwen25_14b',0)]
    assert len(tasks)==17
    assert Counter(name for name,_ in tasks)=={'modernbert':5,'qwen3_14b':3,
        'qwen25_14b':3,'qwen3_8b':3,'llama31_8b':3}


def test_early_report_is_same_fold_fixed_blend_and_development_only(tmp_path):
    source = tmp_path / "source"
    prepared_fixture(source)
    data = tmp_path / "official"
    derive(source, data)
    frame = pd.read_parquet(data / "train_folds.parquet")
    val = frame[frame.fold == 0]
    names = ["modernbert", "qwen3_8b"]
    for name in names:
        folder = tmp_path / "matrix" / name / "fold0"
        folder.mkdir(parents=True)
        write_json(folder / "completed.json", {"pilot": False})
        for orientation in ("ab", "ba"):
            save_predictions(folder / f"oof_{orientation}.npz", val, np.zeros((len(val), 3)),
                family=name, fold=0, pilot=False, manifest_sha256=file_digest(data / "manifest.json"))
    report = evaluate(data, tmp_path / "matrix", names, 0, tmp_path / "early")
    assert report["independent_final_score"] is None
    assert report["blend_weights"] == {name: 0.5 for name in names}
    assert len(report["scores"]) == 6
    assert all(abs(row["log_loss"] - np.log(3)) < 1e-10 for row in report["scores"])
    assert (tmp_path / "early/predictions.npz").exists()
    write_json(tmp_path / "matrix/modernbert/fold0/completed.json", {"pilot": True})
    with pytest.raises(ValueError, match="Pilot"):
        evaluate(data, tmp_path / "matrix", names, 0, tmp_path / "invalid")
    assert not (tmp_path / "invalid").exists()


def test_dynamic_dispatch_and_later_completed_task_skipping(tmp_path, monkeypatch):
    import src.launch_matrix as launcher
    data = tmp_path / "data"
    data.mkdir()
    (data / "manifest.json").write_text('{}')
    base_map = {}
    for name in MODELS:
        p = tmp_path / "bases" / name
        p.mkdir(parents=True)
        (p / "config.json").write_text('{}')
        base_map[name] = str(p)
        pilot = tmp_path / "pilot" / name / "fold0"
        pilot.mkdir(parents=True)
        write_json(pilot / "completed.json", {"pilot": True})
        write_json(pilot / "run_info.json", {"manifest_sha256": file_digest(data / "manifest.json"),
                                             "arguments": {"attention": "sdpa"}})
    bases = tmp_path / "bases.json"
    write_json(bases, base_map)
    events = []
    class FakeProcess:
        def __init__(self, command, env, **kwargs):
            self.family = command[command.index("--family") + 1]
            self.folder = Path(command[command.index("--output") + 1])
            self.folder.mkdir(parents=True)
            self.remaining = 4 if self.family == "qwen3_8b" else 0
            self.code = None
            events.append(("start", self.family, env["CUDA_VISIBLE_DEVICES"]))
            write_json(self.folder / "run_info.json", {"family": self.family, "fold": 0,
                "manifest_sha256": file_digest(data / "manifest.json"), "arguments": {"attention": "sdpa"}})
        def poll(self):
            if self.code is not None:
                return self.code
            if self.remaining:
                self.remaining -= 1
                return None
            write_json(self.folder / "completed.json", {"pilot": False})
            events.append(("finish", self.family))
            self.code = 0
            return 0
    monkeypatch.setattr(launcher.subprocess, "Popen", FakeProcess)
    monkeypatch.setattr(launcher.time, "sleep", lambda _: None)
    monkeypatch.setenv("SLURM_JOB_ID", "synthetic1")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-owned-a,GPU-owned-b")
    def run(names, continuing=False):
        argv = ["launch", "--data", str(data), "--bases", str(bases), "--output", str(tmp_path / "matrix"),
                "--mode", "full", "--folds", "0", "--pilot-evidence", str(tmp_path / "pilot"),
                "--families", *names]
        if continuing:
            argv.append("--continue-completed")
        monkeypatch.setattr(sys, "argv", argv)
        launcher.main()
    run(["modernbert", "qwen3_8b", "llama31_8b"])
    llama_start = events.index(("start", "llama31_8b", "GPU-owned-a"))
    qwen_finish = events.index(("finish", "qwen3_8b"))
    assert llama_start < qwen_finish
    old_events = len(events)
    monkeypatch.setenv("SLURM_JOB_ID", "synthetic2")
    run(["modernbert", "qwen3_8b", "llama31_8b"], continuing=True)
    assert len(events) == old_events
    monkeypatch.setenv("SLURM_JOB_ID", "synthetic3")
    run(["qwen3_14b", "qwen25_14b"], continuing=True)
    assert len([e for e in events if e[0] == "start"]) == 5
    assert json.loads((tmp_path / "matrix/completed.json").read_text())["tasks"] == 5
