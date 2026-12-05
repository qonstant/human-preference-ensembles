# Predicting chatbot preferences

Given a prompt and two anonymous chatbot responses, predict whether a person prefers **A**, prefers **B**, or votes for a **tie**. This project builds a bag-of-words baseline, fine-tunes five classifiers, and evaluates a time-budgeted ensemble for the [LMSYS Chatbot Arena competition](https://www.kaggle.com/competitions/lmsys-chatbot-arena).

[Baseline notebook](notebooks/01_baseline.ipynb) · [Training workflow](notebooks/02_training_workflow.ipynb) · [Training results](notebooks/03_results.ipynb) · [Ensemble and Kaggle results](notebooks/04_ensemble_results.ipynb)

## Results

| Experiment | Evaluation | Log loss ↓ |
| :--- | :--- | ---: |
| TF–IDF + pairwise logistic regression | Five-fold prompt-grouped OOF | 1.03707 |
| Qwen3-14B, final 1.5-epoch checkpoint | Fixed validation fold | 0.90651 |
| Five-model probability blend | Blend check subset | 0.86965 |
| Time-budgeted cascade v2 | Kaggle public / private | **0.85939 / 0.99743** |
| Adaptive difficulty cascade | Kaggle public / private | 0.86025 / 0.99867 |
| Mixed-checkpoint adaptive cascade | Kaggle public / private | 0.86244 / 0.99935 |

The Kaggle scores are transcribed from the submission page shown by the project owner. They are **not** the same metric sample as the local validation results. The baseline uses a different five-fold protocol from the single-holdout neural experiments, so its OOF loss is not a controlled comparison with the neural scores. The blend check subset was reused for experimentation and is a development estimate, not an untouched final test.

The continuation experiment trained the 1.5-epoch checkpoints for one additional pass with a **new optimizer and shuffle**. It improved ModernBERT's individual holdout loss slightly, but all four decoder losses worsened. This does not identify the cause or establish an optimal epoch count. See [experiments and limitations](docs/experiments.md).

## Approach

```mermaid
flowchart TD
    input["Prompt + response A + response B"]

    subgraph first["1 · Initial readers"]
        bert["ModernBERT"]
        qwen8["Qwen3-8B"]
        llama["Llama 3.1-8B"]
    end

    probs["A / B / tie probabilities"]
    rank["Rank by uncertainty + model disagreement"]
    queue["Priority queue · selected rows"]

    subgraph extra["2 · Time-budgeted readers"]
        qwen14["Qwen3-14B"]
        qwen25["Qwen2.5-14B"]
    end

    blend["Combine available probabilities"]
    output["submission.csv · P(A), P(B), P(tie)"]

    input --> bert & qwen8 & llama
    bert & qwen8 & llama --> probs
    probs --> rank --> queue
    input --> queue
    queue --> qwen14 & qwen25
    probs --> blend
    qwen14 & qwen25 --> blend
    blend --> output

    classDef entry fill:#e8f0fb,stroke:#6b8fc4,color:#17304f
    classDef small fill:#e1f2ea,stroke:#69a987,color:#123a2a
    classDef decision fill:#fff1d9,stroke:#c49a4e,color:#513811
    classDef large fill:#efe8fb,stroke:#9a7cc5,color:#30204b
    classDef result fill:#dbeef3,stroke:#659aaa,color:#153942
    class input entry
    class bert,qwen8,llama small
    class rank,queue decision
    class qwen14,qwen25 large
    class probs,blend,output result
```

The final Kaggle cascade is an **experimental routing and probability-blending system**. It is distinct from the fixed five-model blend used in the local ensemble analysis. Its fitted weights and routing behavior depend on which readers actually finish; its time limits are best-effort, not a runtime guarantee. Details and evaluated variants are in [architecture](docs/architecture.md).

## Data and training

The original five readers each used **45,980 official training examples + 24,271 eligible Arena 33K examples**, with **11,497 official fold-0 examples** held out for validation. Duplicate pairs and external examples sharing a normalized validation prompt were excluded. Exact text matching cannot rule out semantic or near-duplicate leakage.

The original run used 1.5 epochs and a 2,048-token training limit. Qwen and Llama readers used 4-bit QLoRA and a trained three-class head; ModernBERT was fine-tuned as a classifier. The completed five-model Slurm run took approximately **45 h 29 min** on two A100 40 GB GPUs, with readers running concurrently. Its saved report includes the hardware output captured from that allocation.

## Repository layout

```text
baseline/            TF–IDF and pairwise baseline
configs/             Example local path configuration and execution notes
docs/                Architecture, experiments and reproduction
notebooks/           Narrative notebooks and saved aggregate results
reports/aggregate/   Small aggregate validation metrics; no row-level predictions
scripts/             Slurm and notebook-report entry points
src/                 Data contracts, model training, evaluation and inference
tests/               CPU and synthetic checks
```

The structure takes inspiration from the separation of training code, examples and tests in [Mistral's fine-tuning repository](https://github.com/mistralai/mistral-finetune), which is archived. This project uses its own task-specific code; it is not a Mistral training implementation.

## Get started

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q tests/test_bow.py tests/test_qwen_protocol.py
```

The lightweight requirements support the baseline tests. Additional training/ensemble tests and GPU training require the corresponding dependencies and a compatible PyTorch/CUDA environment; see [reproduction](docs/reproduction.md). Training requires separately obtained data, approved access to gated model/dataset resources, and model weights. Slurm scripts are HKU-specific examples and must be adapted to your scheduler and paths.

**Data and model terms:** model outputs in Arena 33K are described as CC BY-NC 4.0 in its [dataset card](https://huggingface.co/datasets/lmsys/chatbot_arena_conversations); the competition and each base model have their own terms. This repository intentionally excludes datasets, checkpoints, credentials and per-example predictions. The project code license has not been selected here; do not assume third-party assets inherit it.
