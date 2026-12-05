"""Synthetic contracts and CPU integration tests; no competition score estimates."""
import importlib
import json
from pathlib import Path
import pickle
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from src.contracts import (TARGETS, MODELS, digest, encode_pair, normalized_probabilities,
                           probabilities, route, save_predictions, load_predictions, swapped, file_digest, base_fingerprint)
from src.data import canonical_row, assign_folds, fold_training, load_official, validate_prepared
from src.features import PairFeatures
from src.inference import assemble_extras, atomic_npz, write_submission
from src.meta import meta_features, apply_calibration, calibrate, calibration_logits, tree_predict


def raw_rows(n=150):
    rows = []
    for i in range(n):
        rows.append({"id": str(i), "prompt": json.dumps([f"Question {i // 2}", "followup"]),
                     "response_a": json.dumps(["answer **one**", "```python\nx=1"]),
                     "response_b": json.dumps(["I'm sorry", "# header\n- bullet"]),
                     **{c: int(j == i % 3) for j, c in enumerate(TARGETS)}})
    return rows


def frame(n=150):
    return assign_folds(pd.DataFrame([canonical_row(r) for r in raw_rows(n)]))


def test_orientation_invariant_dedup_and_turn_alignment():
    raw = raw_rows(1)[0]
    original = canonical_row(raw)
    raw["response_a"], raw["response_b"] = raw["response_b"], raw["response_a"]
    assert canonical_row(raw)["pair_hash"] == original["pair_hash"]
    raw["response_a"] = '["missing turn"]'
    with pytest.raises(ValueError, match="Unaligned"):
        canonical_row(raw)


def test_external_schema_text_blocks_and_labels():
    a = [{"role": "user", "content": [{"type": "text", "text": "Question"}]},
         {"role": "assistant", "content": [{"type": "text", "text": "Response A"}]}]
    b = [{"role": "user", "content": "Question"}, {"role": "assistant", "content": "Response B"}]
    raw = {"id": "x", "conversation_a": a, "conversation_b": b, "winner": "tie (bothbad)"}
    assert canonical_row(raw, "external")["label"] == 2
    a[0]["content"].append({"type": "image", "image": "never-read"})
    with pytest.raises(ValueError, match="Multimodal"):
        canonical_row(raw, "external")


def test_group_split_and_external_prompt_exclusion():
    official = frame()
    ext = official.iloc[[0, 20, 40]].drop(columns="fold").copy()
    ext["pair_hash"] = ["different1", "different2", "different3"]
    for fold in range(5):
        train, val = fold_training(official, ext, fold)
        assert not set(train.prompt_hash) & set(val.prompt_hash)
        assert set(val.label) == {0, 1, 2}


class ToyTokenizer:
    eos_token_id = 1
    cls_token_id = 2
    sep_token_id = 3

    def encode(self, text, add_special_tokens=False):
        return [ord(char) + 10 for char in text]


@pytest.mark.parametrize("encoder", [False, True])
def test_real_token_budget_and_symmetric_head_tail(encoder):
    tokenizer = ToyTokenizer()
    row = {"prompt": "p" * 10000, "response_a": "A" + "a" * 10000 + "Z",
           "response_b": "B" + "b" * 10000 + "Y", "label": 0}
    encoded = encode_pair(row, tokenizer, 2048, encoder)
    assert len(encoded["input_ids"]) == 2048
    assert all(ord(c) + 10 in encoded["input_ids"] for c in "AZBY")
    assert len(encode_pair(swapped(row), tokenizer, 2048, encoder)["input_ids"]) == 2048
    assert swapped(swapped(row)) == row


def test_probability_routing_and_id_contracts(tmp_path):
    p = probabilities([[0, 0, 0], [3, -2, 0], [0, 0, 0]])
    assert route(p, 1 / 3, ["z", "q", "a"]).tolist() == [2]
    for bad in (np.zeros((2, 3)), [[np.nan, 0, 1]], [[-1, 1, 1]]):
        with pytest.raises(ValueError):
            normalized_probabilities(bad)
    df = frame().iloc[:3]
    path = tmp_path / "pred.npz"
    save_predictions(path, df, np.log(p))
    z, _ = load_predictions(path, df.iloc[::-1])
    np.testing.assert_allclose(probabilities(z), p[::-1])
    with pytest.raises(FileExistsError):
        save_predictions(path, df, np.log(p))
    with pytest.raises(ValueError, match="IDs"):
        load_predictions(path, df.iloc[:2])


def test_fold_local_tfidf():
    train = frame().iloc[:10]
    features = PairFeatures().fit(train)
    val = train.copy()
    val["response_a"] = "validationuniquetoken"
    assert "validationuniquetoken" not in features.tfidf.vocabulary_
    assert np.isfinite(features.transform(val)).all().all()


def predictions(df):
    rng = np.random.default_rng(55)
    return {f"{name}_{orientation}": rng.normal(size=(len(df), 3))
            for name in [*MODELS, "lgbm_s1"] for orientation in ("ab", "ba")}


def test_masked_meta_features_and_complete_chunks_only(tmp_path):
    df = frame().iloc[:6].reset_index(drop=True)
    preds = predictions(df)
    mask = np.array([True, False, False, False, False, False])
    features = meta_features(df, preds, mask)
    assert features.qwen3_8b_ab_logp_0.isna().tolist() == (~mask).tolist()
    ix = np.array([0, 1])
    for gpu in (0, 1):
        atomic_npz(tmp_path / f"primary_ba_gpu{gpu}_0.npz", indexes=ix, logits=np.zeros((2, 3)))
    atomic_npz(tmp_path / "secondary_gpu0_0.npz", indexes=ix, ab=np.zeros((2, 3)), ba=np.zeros((2, 3)))
    assert not assemble_extras(tmp_path, df, preds).any()
    atomic_npz(tmp_path / "secondary_gpu1_0.npz", indexes=ix, ab=np.zeros((2, 3)), ba=np.zeros((2, 3)))
    assert assemble_extras(tmp_path, df, preds).tolist() == [True, True, False, False, False, False]


def test_calibration_and_submission_id_order(tmp_path):
    rng = np.random.default_rng(42)
    z = rng.normal(size=(60, 3))
    config = calibrate(z, np.arange(60) % 3)
    p = apply_calibration(probabilities(z), config)
    np.testing.assert_allclose(p.sum(1), 1, atol=1e-12)
    df = frame().iloc[:3]
    sample = pd.DataFrame({"id": df.id.iloc[::-1].tolist()})
    path = tmp_path / "submission.csv"
    write_submission(path, sample, df, p[:3])
    result = pd.read_csv(path, dtype={"id": str})
    assert result.id.tolist() == sample.id.tolist()
    np.testing.assert_allclose(result[TARGETS].to_numpy(), normalized_probabilities(p[:3], 1e-4)[::-1])


def test_base_weight_fingerprint_rejects_adapters_and_detects_changes(tmp_path):
    (tmp_path / "config.json").write_text('{}')
    (tmp_path / "model.safetensors").write_bytes(b'fake weights for hash test only')
    before = base_fingerprint(tmp_path)
    (tmp_path / "model.safetensors").write_bytes(b'changed weights')
    assert base_fingerprint(tmp_path) != before
    (tmp_path / "adapter_config.json").write_text('{}')
    with pytest.raises(ValueError, match="adapter"):
        base_fingerprint(tmp_path)


def test_notebook_starts_with_hardware_evidence_and_keeps_training_disabled(monkeypatch, capsys):
    import shutil
    notebook = json.loads(Path("notebooks/archive/04_multi_reader_cascade.ipynb").read_text())
    code = ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"]
    assert 'subprocess.run(["nvidia-smi"]' in code[0]
    assert 'len(assigned_gpus) == 2' in code[0]
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    monkeypatch.setattr(shutil, "which", lambda _: None)
    exec(compile(code[0], "hardware_cell", "exec"), {})
    assert "CPU preview" in capsys.readouterr().out
    for flag in ("RUN_PREPARE", "RUN_TABULAR", "RUN_META", "RUN_KAGGLE"):
        assert any(f"{flag} = False" in cell for cell in code)


def test_notebook_result_table_uses_saved_completion_markers(tmp_path):
    # Synthetic fixtures only; this test never writes an executed notebook.
    notebook = json.loads(Path("notebooks/archive/04_multi_reader_cascade.ipynb").read_text())
    cell = next("".join(c["source"]) for c in notebook["cells"]
                if c["cell_type"] == "code" and "completed_rows, incomplete_rows" in "".join(c["source"]))
    completed = tmp_path / "reader" / "fold0"
    incomplete = tmp_path / "reader" / "fold1"
    for fold, folder in enumerate((completed, incomplete)):
        folder.mkdir(parents=True)
        (folder / "run_info.json").write_text(json.dumps({"family": "synthetic", "fold": fold, "pilot": True}))
    (completed / "completed.json").write_text(json.dumps({"oof_ab_log_loss": 1.1,
        "elapsed_seconds": 3600, "peak_allocated_gib": 1, "reload_max_abs_logit_difference": 0}))
    # Compile/extract only the result reading block to avoid IPython dependency.
    cell = cell.replace("from IPython.display import Markdown, display", "")
    tables = []
    exec(compile(cell, "results_cell", "exec"), {"MATRIX": tmp_path, "pd": pd,
         "json": json, "display": tables.append, "Markdown": str})
    assert len(tables) == 2
    assert tables[0].iloc[0]["Run type"] == "Pilot"
    assert tables[0].iloc[0]["Reader"] == "synthetic"
    assert tables[1].iloc[0]["Fold"] == 1


@pytest.mark.parametrize("family", ["modernbert", "qwen3_14b"])
@pytest.mark.parametrize("mode", ["pilot", "full"])
def test_launcher_passes_explicit_sdpa_to_encoder_and_decoder(family, mode, tmp_path):
    from argparse import Namespace
    from src.launch_matrix import training_command
    args = Namespace(data=tmp_path / "data", mode=mode, attention="sdpa")
    command = training_command(args, family, 0, tmp_path / "base", tmp_path / "output")
    assert command[command.index("--attention") + 1] == "sdpa"
    assert command[command.index("-m") + 1] == ("src.03_train_encoder" if family == "modernbert" else "src.04_train_llm")
    assert ("--pilot-rows" in command) == (mode == "pilot")


def test_full_matrix_rejects_a_different_pilot_backend(tmp_path, monkeypatch):
    from src.launch_matrix import main
    data, pilot = tmp_path / "data", tmp_path / "pilot"
    data.mkdir()
    (data / "manifest.json").write_text('{}')
    bases = {}
    for family in MODELS:
        base = tmp_path / "bases" / family
        base.mkdir(parents=True)
        (base / "config.json").write_text('{}')
        bases[family] = str(base)
        folder = pilot / family / "fold0"
        folder.mkdir(parents=True)
        (folder / "completed.json").write_text(json.dumps({"pilot": True}))
        (folder / "run_info.json").write_text(json.dumps({"manifest_sha256": file_digest(data / "manifest.json"),
            "arguments": {"attention": "flash_attention_2"}}))
    base_map = tmp_path / "bases.json"
    base_map.write_text(json.dumps(bases))
    monkeypatch.setenv("SLURM_JOB_ID", "synthetic")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-assigned-a,GPU-assigned-b")
    monkeypatch.setattr(sys, "argv", ["launch_matrix", "--data", str(data), "--bases", str(base_map),
        "--output", str(tmp_path / "output"), "--mode", "full", "--pilot-evidence", str(pilot), "--attention", "sdpa"])
    with pytest.raises(ValueError, match="attention backend"):
        main()
    assert not (tmp_path / "output").exists()


def test_cpu_tabular_meta_pipeline(tmp_path):
    pytest.importorskip("pyarrow")
    pytest.importorskip("lightgbm")
    pytest.importorskip("catboost")
    data = tmp_path / "data"
    data.mkdir()
    raw = tmp_path / "train.csv"
    pd.DataFrame(raw_rows(300)).to_csv(raw, index=False)
    subprocess.run([sys.executable, "-m", "src.01_prepare_data", "--official", str(raw),
                    "--output", str(data / "prepared")], check=True, capture_output=True)
    prepared = data / "prepared"
    validate_prepared(prepared)
    df = pd.read_parquet(prepared / "train_folds.parquet")
    artifacts = tmp_path / "artifacts"
    subprocess.run([sys.executable, "-m", "src.02_train_tabular", "--data", str(prepared),
                    "--output", str(artifacts / "lgbm_s1"), "--trees", "3"], check=True, capture_output=True)
    # Synthetic neural predictions exercise the artifact contract, not model quality.
    for name in MODELS:
        for fold in range(3):
            part = df[df.fold == fold]
            folder = artifacts / name / f"fold{fold}"
            folder.mkdir(parents=True)
            rng = np.random.default_rng(fold)
            for orientation in ("ab", "ba"):
                save_predictions(folder / f"oof_{orientation}.npz", part,
                                 rng.normal(size=(len(part), 3)), family=name, fold=fold,
                                 manifest_sha256=file_digest(prepared / "manifest.json"))
    subprocess.run([sys.executable, "-m", "src.05_train_meta_tree", "--data", str(prepared),
                    "--artifacts", str(artifacts), "--output", str(tmp_path / "meta")], check=True, capture_output=True)
    report = json.loads((tmp_path / "meta" / "report.json").read_text())
    assert report["independent_final_score"] is None
    with (tmp_path / "meta" / "meta_ensemble.pkl").open("rb") as stream:
        bundle = pickle.load(stream)
    assert bundle["encoder_folds"] == [0]
    p = predictions(df)
    features = meta_features(df, p, np.zeros(len(df), dtype=bool))
    result = apply_calibration(tree_predict(bundle["models"], features[bundle["columns"]]), bundle["calibration"])
    assert np.isfinite(result).all()
    np.testing.assert_allclose(result.sum(1), 1)
    with (prepared / "external_dedup.parquet").open("ab") as stream:
        stream.write(b'changed after preparation')
    with pytest.raises(ValueError, match="changed"):
        validate_prepared(prepared)


def test_tiny_qwen_weighted_head_lora_save_reload_cpu(tmp_path):
    # Isolate CUDA-library imports from the parent process's native tree libraries.
    # This also keeps the CPU-only suite useful when torch is not installed.
    if importlib.util.find_spec("torch") is None:
        pytest.skip("torch is not installed")
    subprocess.run([sys.executable, "-c",
        "import runpy,sys; from pathlib import Path; "
        "runpy.run_path('tests/test_cascade.py')['_tiny_qwen_check'](Path(sys.argv[1]))",
        str(tmp_path)], check=True, timeout=90, capture_output=True)


def _tiny_qwen_check(tmp_path):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from peft import LoraConfig, get_peft_model, PeftModel
    from src.neural import MultiLayerSequenceClassifier, WeightedHead
    torch.manual_seed(42)
    config = transformers.Qwen3Config(vocab_size=128, hidden_size=32, intermediate_size=64,
        num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        pad_token_id=0, eos_token_id=1, attention_dropout=0.0)
    config._attn_implementation = "sdpa"
    base = transformers.Qwen3ForCausalLM(config)
    base.save_pretrained(tmp_path / "base")
    peft = get_peft_model(base, LoraConfig(r=2, lora_alpha=4, target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"))
    model = MultiLayerSequenceClassifier(peft)
    ids = torch.tensor([[0, 0, 5, 6, 1], [7, 8, 9, 10, 1]])
    mask = (ids != 0).long()
    model.train()
    loss = torch.nn.functional.cross_entropy(model(ids, mask), torch.tensor([0, 2]))
    loss.backward()
    assert model.head.layer_weights.grad is not None
    assert any(p.grad is not None for n, p in model.named_parameters() if "lora_B" in n)
    model.eval()
    with torch.no_grad():
        expected = model(ids, mask)
    model.backbone.save_pretrained(tmp_path / "adapter")
    torch.save(model.head.state_dict(), tmp_path / "custom_head.pt")
    restored = MultiLayerSequenceClassifier(PeftModel.from_pretrained(
        transformers.Qwen3ForCausalLM.from_pretrained(tmp_path / "base"), tmp_path / "adapter"))
    restored.head.load_state_dict(torch.load(tmp_path / "custom_head.pt", weights_only=True))
    restored.eval()
    with torch.no_grad():
        actual = restored(ids, mask)
    torch.testing.assert_close(actual, expected)
    # Pooling must honor the attention mask with right padding too.
    head = WeightedHead(8).eval()
    hidden = tuple(torch.randn(2, 5, 8) for _ in range(4))
    right_mask = torch.tensor([[1, 1, 0, 0, 0], [1, 1, 1, 1, 1]])
    changed = tuple(x.clone() for x in hidden)
    for tensor in changed:
        tensor[0, 2:] = 1e6
    torch.testing.assert_close(head(hidden, right_mask), head(changed, right_mask))
    # ModernBERT must also support SDPA without the separate flash-attn extension.
    encoder_config = transformers.ModernBertConfig(vocab_size=128, hidden_size=32,
        intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
        max_position_embeddings=128, local_attention=8, global_attn_every_n_layers=2,
        reference_compile=False, cls_token_id=2, sep_token_id=3, pad_token_id=0, num_labels=3)
    encoder_config._attn_implementation = "sdpa"
    encoder = transformers.ModernBertForSequenceClassification(encoder_config)
    encoder_ids = torch.tensor([[2, 5, 6, 3, 0, 0], [2, 7, 8, 9, 10, 3]])
    encoder_mask = (encoder_ids != 0).long()
    encoder.train()
    output = encoder(input_ids=encoder_ids, attention_mask=encoder_mask, labels=torch.tensor([0, 2]))
    output.loss.backward()
    assert torch.isfinite(output.loss)
    assert encoder.classifier.weight.grad is not None
    encoder.eval()
    with torch.no_grad():
        expected = encoder(input_ids=encoder_ids, attention_mask=encoder_mask).logits
    encoder.save_pretrained(tmp_path / "encoder")
    # Emulate a source checkpoint that enables automatic GPU compilation.
    # The exact production loader must override it, rather than relying on
    # CPU-only auto-detection to disable compilation as earlier tests did.
    config_path = tmp_path / "encoder" / "config.json"
    saved_config = json.loads(config_path.read_text())
    saved_config["reference_compile"] = True
    config_path.write_text(json.dumps(saved_config))
    from src.neural import load_encoder_classifier
    restored_encoder = load_encoder_classifier(tmp_path / "encoder", attn_implementation="sdpa").eval()
    assert restored_encoder.config.reference_compile is False
    def unexpected_compilation(*args, **kwargs):
        raise AssertionError("ModernBERT entered a compiled reference block")
    patched_blocks = 0
    for module in restored_encoder.modules():
        for method in ("compiled_embeddings", "compiled_mlp", "compiled_head"):
            if hasattr(module, method):
                setattr(module, method, unexpected_compilation)
                patched_blocks += 1
    assert patched_blocks >= 3
    with torch.no_grad():
        actual = restored_encoder(input_ids=encoder_ids, attention_mask=encoder_mask).logits
    torch.testing.assert_close(expected, actual)
    restored_encoder.train()
    restored_output = restored_encoder(input_ids=encoder_ids, attention_mask=encoder_mask,
                                      labels=torch.tensor([0, 2]))
    restored_output.loss.backward()
    assert torch.isfinite(restored_output.loss)
    # The benchmark's optimizer update must retain effective batch 32.
    from contextlib import nullcontext
    from unittest.mock import patch
    from src.benchmark_batches import benchmark_update
    from src.neural import loader_options
    assert "prefetch_factor" not in loader_options(0)
    assert loader_options(2)["multiprocessing_context"] == "spawn"
    benchmark_optimizer = torch.optim.AdamW(restored_encoder.parameters(), lr=1e-3)
    old_weight = restored_encoder.classifier.weight.detach().clone()
    forward_batches = []
    hook = restored_encoder.register_forward_pre_hook(lambda module, args, kwargs:
        forward_batches.append(kwargs["input_ids"].shape[0]), with_kwargs=True)
    with patch("torch.autocast", side_effect=lambda *args, **kwargs: nullcontext()):
        benchmark_update(restored_encoder, benchmark_optimizer, encoder_ids[0], 8, encoder=True)
    hook.remove()
    assert forward_batches == [8, 8, 8, 8]
    assert not torch.equal(old_weight, restored_encoder.classifier.weight.detach())
