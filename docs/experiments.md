# Experiments and interpretation

## Baseline

The TF–IDF + pairwise logistic regression baseline reached prompt-grouped five-fold out-of-fold log loss **1.03707** and accuracy **46.75%**. Configuration selection used these folds, and the baseline's fold protocol differs from the neural experiment.

## Job 20974: single holdout

All five readers trained on the same 45,980 official plus 24,271 eligible external rows and evaluated once on the same 11,497 held-out rows. Lower multiclass log loss is better.

| Model | 1.5 epochs | One extra epoch from saved weights |
| :--- | ---: | ---: |
| Qwen3-14B | 0.90651 | 0.95308 |
| Qwen2.5-14B | 0.90853 | 0.96331 |
| Qwen3-8B | 0.92011 | 0.96884 |
| Llama 3.1-8B | 0.95755 | 1.01476 |
| ModernBERT-large | 1.08748 | 1.08481 |

The continued models start from saved weights but use a new optimizer, learning-rate schedule and shuffled pass. The prior sampler/RNG state was not saved; they are not exact 2.5-epoch resumptions. The completion and validation metrics were reported from job 21364 and reproduced from aligned saved prediction arrays. We cannot conclude that a particular epoch count is optimal or isolate the reason for the change.

## Ensemble development

The original fixed five-reader probability blend obtained **0.87211** on the selection subset and **0.86965** on the check subset. A 45%-coverage cascade replay on those same check examples obtained **0.87940**; a mixed-checkpoint 45% replay obtained **0.87861**. Those are 2,048-token BF16 development predictions, not hidden-test measurements. Multiple model combinations and routing rules were compared on the check set, so it is no longer an untouched holdout. Results and fitted coefficients are recorded in `reports/aggregate/` without per-row data.

A separate three-level mixed-checkpoint replay fitted conditional weights on selection rows using 15% small-only, 80% one-14B and 5% two-14B routing; its check loss was **0.87836**. Dynamic runtime coverage and 1,024-token T4 inference differ from that replay.

## Kaggle submissions

The project owner provided the following completed late-submission scores:

| Submission | Public | Private |
| :--- | ---: | ---: |
| ModernBERT earlier baseline | 1.08307 | 1.16585 |
| Cascade v2 | **0.85939** | **0.99743** |
| Adaptive difficulty cascade | 0.86025 | 0.99867 |
| Mixed-checkpoint adaptive cascade | 0.86244 | 0.99935 |

The serial five-model Kaggle notebook timed out on the scoring run. Visible three-row notebook execution should not be confused with scoring-run completion. Public and private leaderboard losses come from different test subsets; neither measures all possible deployment data. Small score differences do not by themselves establish why a version changed.
