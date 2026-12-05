# Model and ensemble architecture

## Reader models

For each comparison, the input contains the prompt and responses A and B. Decoder readers use a frozen 4-bit base with trainable LoRA adapters and a learned three-class head. The head combines representations from the last four transformer layers at the last non-padding token, then applies normalization and a linear classifier. ModernBERT is a fine-tuned sequence classifier. Softmax converts logits into probabilities in the explicit order **A, B, tie**.

The original training protocol used a 2,048-token budget, field-aware truncation, random A/B swapping during training, 1.5 epochs, and one fixed final checkpoint. The 2.5-epoch exposure experiment was a later one-epoch continuation with a new optimizer/scheduler and fresh shuffle; it was not an exact resume.

## Fixed probability blend

Each model predicts every row, and class probabilities—not network weights—are combined with fixed non-negative weights. For class `c`:

```text
p(c) = 0.303265 × p_Qwen3-14B(c) + 0.340853 × p_Qwen2.5-14B(c)
     + 0.166019 × p_Qwen3-8B(c)  + 0.120980 × p_Llama-8B(c)
     + 0.068882 × p_ModernBERT(c)
```

Numbers above are rounded. The exact code coefficients are in `src/kaggle_blend.py`. Weights were fitted on a grouped selection portion of fold 0 and checked on the remaining grouped portion; the check portion was later reused in development. This is not a Kaggle score or an independent final test.

## Time-budgeted cascades

The Kaggle experiments first obtain available predictions from ModernBERT, Qwen3-8B and Llama-8B. Difficulty is the entropy of their mean prediction plus their mean pairwise Jensen–Shannon divergence. The 14B readers run on difficult rows; time limits, sorting, memory and completion affect their actual coverage. Two T4 GPUs can run one reader each, with independent VRAM.

The v2 cascade uses a fixed 45% target and a log-probability pool with rank-dependent 14B share. The later adaptive version runs the 14Bs through a priority queue and uses conditional probability weights according to which readers finished. The mixed-checkpoint version uses the original four decoder checkpoints and the later ModernBERT; its dynamic weights were fitted on a fixed 85%/5% selection replay, not at its actual hidden-test coverage. It uses 1,024-token Kaggle inputs, unlike the 2,048-token BF16 validation predictions used to fit weights. It refuses to write an output if a row has no usable model prediction. Any runtime or quality benefit must be measured.

`src/kaggle_cascade_v4.py` records the experimental implementation, and the aggregate fitted weights are in `reports/aggregate/mixed_conditional_weights.json`. A saved three-row visible preview is not evidence that the scoring rerun will finish within its limit. The uploaded checkpoint assets and exact competition environment are required to reproduce the Kaggle run.
