"""Progress rendering and fault-isolated CPU report publication."""
import io
import json
from pathlib import Path

import pytest

from src.reporting import progress_row, read_training_history, snapshot_after_fold, training_bar


def test_bar_and_recorded_progress():
    stream = io.StringIO()
    with training_bar(2, "reader fold 0", stream=stream) as bar:
        bar.set_postfix(loss="0.95", val_logloss="1.01")
        bar.update(2)
    assert "100%" in stream.getvalue()
    assert "val_logloss=1.01" in stream.getvalue()
    row = progress_row("reader", 0, {"update": 2, "total_updates": 4,
        "training_loss_interval": .95, "training_updates_eta_seconds": 7200})
    assert "50.0%" in row["Progress"]
    assert row["Training-only ETA (h)"] == 2
    assert row["Saved state"] == "Incomplete / last recorded"


def test_concurrent_history_only_ignores_incomplete_last_record(tmp_path):
    path = tmp_path / "history.jsonl"
    path.write_text('{"update":1}\n{"up')
    assert read_training_history(path) == [{"update": 1}]
    path.write_text('{"up\n{"update":2}\n')
    with pytest.raises(json.JSONDecodeError):
        read_training_history(path)


def configure(monkeypatch, tmp_path):
    directory = tmp_path / "notebooks/snapshots"
    monkeypatch.setenv("CASCADE_NOTEBOOK_SNAPSHOTS", str(directory))
    monkeypatch.setenv("CASCADE_NOTEBOOK_HARDWARE", str(tmp_path / "hardware.ipynb"))
    return directory


def test_snapshot_publishes_latest_and_preserves_previous(monkeypatch, tmp_path):
    directory = configure(monkeypatch, tmp_path)
    calls = []
    def execute(command, **kwargs):
        assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == ""
        assert "--hardware-from" in command
        output = Path(command[command.index("--output") + 1])
        output.write_text(f"report {len(calls)}")
        calls.append(command)
    monkeypatch.setattr("src.reporting.subprocess.run", execute)
    first = snapshot_after_fold("data", "full", "reader", 0)
    second = snapshot_after_fold("data", "full", "reader", 1)
    assert first != second and first.read_text() == "report 0"
    assert second.read_text() == "report 1"
    assert (directory.parent / "04_results_latest.ipynb").read_text() == "report 1"
    assert json.loads(first.with_suffix(".json").read_text())["status"] == "saved"


def test_report_failure_does_not_fail_training_or_replace_latest(monkeypatch, tmp_path):
    directory = configure(monkeypatch, tmp_path)
    directory.mkdir(parents=True)
    latest = directory.parent / "04_results_latest.ipynb"
    latest.write_text("previous valid report")
    def fail(*args, **kwargs):
        raise RuntimeError("report kernel failed")
    monkeypatch.setattr("src.reporting.subprocess.run", fail)
    assert snapshot_after_fold("data", "full", "reader", 0) is None
    assert latest.read_text() == "previous valid report"
    status = json.loads(next(directory.glob("*.json")).read_text())
    assert status["status"] == "report_failed"


def test_all_official_snapshot_selects_notebook05(monkeypatch, tmp_path):
    directory = configure(monkeypatch, tmp_path)
    monkeypatch.setenv('CASCADE_REPORT_NOTEBOOK', '05_all_official_training.ipynb')
    def execute(command, **kwargs):
        assert command[command.index('--notebook') + 1] == '05_all_official_training.ipynb'
        Path(command[command.index('--output') + 1]).write_text('all-official report')
    monkeypatch.setattr('src.reporting.subprocess.run', execute)
    output = snapshot_after_fold('data', 'full', 'reader', 0)
    assert output.name.startswith('05_full_reader_all_')
    assert (directory.parent / '05_results_latest.ipynb').read_text() == 'all-official report'
