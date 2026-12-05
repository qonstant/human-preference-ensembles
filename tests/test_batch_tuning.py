"""Batch selection and Slurm orchestration tests without allocating GPUs."""
from argparse import Namespace
import json
from pathlib import Path
import sys

import pytest

from src.benchmark_batches import stress_tokens
from src.contracts import MODELS, file_digest, write_json
from src.launch_matrix import training_command
from src.tuning import candidates, choose_trial, settings_from_trial, validate_settings


def trial(batch, speed, reserved=70, status="ok", checkpointing=True):
    return {"batch_size": batch, "examples_per_second": speed, "peak_reserved_bytes": reserved,
            "total_memory_bytes": 100, "status": status, "gradient_checkpointing": checkpointing}


def test_select_fastest_safe_training_configuration():
    choices = [trial(1, 2), trial(4, 9), trial(8, 8), trial(16, 20, reserved=96),
               trial(32, 100, status="oom"), trial(2, float("inf"))]
    chosen = choose_trial(choices)
    assert chosen["batch_size"] == 4
    settings = settings_from_trial(chosen, "modernbert")
    assert settings["batch_size"] * settings["grad_accum"] == 32
    assert settings["workers"] == 2
    assert choose_trial([trial(4, 9), trial(2, 9)])["batch_size"] == 2


def test_reject_unsafe_or_missing_measurements():
    for choices in ([], [trial(1, 1, reserved=95)], [trial(1, float("nan"))]):
        with pytest.raises(RuntimeError):
            choose_trial(choices)


@pytest.mark.parametrize("family", list(MODELS))
def test_candidates_preserve_effective_batch_and_launch_settings(family, tmp_path):
    assert all(32 % batch == 0 for batch in candidates(family))
    settings = {"batch_size": 8, "grad_accum": 4, "gradient_checkpointing": False, "workers": 2}
    args = Namespace(data=tmp_path, mode="full", attention="sdpa", family_settings={family: settings})
    command = training_command(args, family, 0, tmp_path, tmp_path / "out")
    assert command[command.index("--batch-size") + 1] == "8"
    assert command[command.index("--grad-accum") + 1] == "4"
    assert "--no-gradient-checkpointing" in command
    assert command[command.index("--workers") + 1] == "2"


def test_invalid_settings_and_stress_lengths():
    for settings in ({"batch_size": 3, "grad_accum": 10, "gradient_checkpointing": True},
                     {"batch_size": 8, "grad_accum": 4, "gradient_checkpointing": "yes"}):
        with pytest.raises(ValueError):
            validate_settings(settings)
    assert stress_tokens([2, 9, 3], 2048)[-1] == 3
    assert len(stress_tokens([2, 9, 3], 2048)) == 2048
    with pytest.raises(ValueError):
        stress_tokens([], 2048)


def test_atomic_json_replacement(tmp_path):
    path = tmp_path / "progress.json"
    write_json(path, {"update": 1})
    write_json(path, {"update": 2})
    assert json.loads(path.read_text()) == {"update": 2}
    assert not list(tmp_path.glob("*.partial"))


def test_benchmark_driver_assigns_only_allocated_devices(tmp_path, monkeypatch):
    import src.benchmark_batches as benchmark
    data = tmp_path / "data"
    data.mkdir()
    (data / "manifest.json").write_text('{}')
    bases = tmp_path / "bases.json"
    bases.write_text(json.dumps({name: str(tmp_path / name) for name in MODELS}))
    output = tmp_path / "bench"
    calls, active = [], []
    class FakeProcess:
        def __init__(self, command, env, **kwargs):
            assert len(active) < 2
            active.append(self)
            self.code = None
            family = command[command.index("--family") + 1]
            destination = Path(command[command.index("--output") + 1])
            destination.mkdir(parents=True)
            write_json(destination / "completed.json", {"settings": settings_from_trial(trial(4, 2), family)})
            calls.append((family, env["CUDA_VISIBLE_DEVICES"]))
        def wait(self, **kwargs):
            if self in active:
                active.remove(self)
            self.code = 0
            return 0
        def poll(self):
            return self.code
    monkeypatch.setattr(benchmark.subprocess, "Popen", FakeProcess)
    monkeypatch.setenv("SLURM_JOB_ID", "synthetic")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-owned-a,GPU-owned-b")
    monkeypatch.setattr(sys, "argv", ["benchmark", "--data", str(data), "--bases", str(bases), "--output", str(output)])
    benchmark.main()
    assert len(calls) == 5
    assert {gpu for _, gpu in calls} == {"GPU-owned-a", "GPU-owned-b"}
    settings = json.loads((output / "batch_settings.json").read_text())
    assert settings["manifest_sha256"] == file_digest(data / "manifest.json")
    assert set(settings["families"]) == set(MODELS)


def test_full_run_rejects_pilot_with_different_tuned_batch(tmp_path, monkeypatch):
    import src.launch_matrix as launcher
    data = tmp_path / "data"
    data.mkdir()
    (data / "manifest.json").write_text('{}')
    bases = {}
    settings = {"batch_size": 8, "grad_accum": 4, "gradient_checkpointing": False, "workers": 2}
    for name in MODELS:
        base = tmp_path / "bases" / name
        base.mkdir(parents=True)
        (base / "config.json").write_text('{}')
        bases[name] = str(base)
        folder = tmp_path / "pilot" / name / "fold0"
        folder.mkdir(parents=True)
        write_json(folder / "completed.json", {"pilot": True})
        write_json(folder / "run_info.json", {"manifest_sha256": file_digest(data / "manifest.json"),
            "arguments": {"attention": "sdpa", "batch_size": 1, "grad_accum": 32,
                          "gradient_checkpointing": True, "workers": 0}})
    write_json(tmp_path / "bases.json", bases)
    write_json(tmp_path / "settings.json", {"protocol": "cascade-v1", "attention": "sdpa", "max_length": 2048,
        "manifest_sha256": file_digest(data / "manifest.json"), "bases_sha256": file_digest(tmp_path / "bases.json"),
        "families": {name: settings for name in MODELS}})
    monkeypatch.setenv("SLURM_JOB_ID", "synthetic")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-owned-a,GPU-owned-b")
    monkeypatch.setattr(sys, "argv", ["launch", "--data", str(data), "--bases", str(tmp_path / "bases.json"),
        "--output", str(tmp_path / "out"), "--mode", "full", "--pilot-evidence", str(tmp_path / "pilot"),
        "--batch-settings", str(tmp_path / "settings.json")])
    with pytest.raises(ValueError, match="Pilot batch settings differ"):
        launcher.main()
    assert not (tmp_path / "out").exists()
