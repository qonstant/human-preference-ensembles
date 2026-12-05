# Contributing

Set up a project-specific environment as described in [reproduction](docs/reproduction.md). Keep changes focused and explain the behavior and tests in a pull request. Run the relevant CPU tests and, for GPU changes, clearly distinguish local checks from observed GPU execution.

- Keep data preparation, training, evaluation and inference responsibilities explicit.
- Preserve split definitions and checkpoint provenance; use new output locations for new runs.
- Do not commit private data, per-example predictions, credentials, environments or model weights. Review notebook outputs as well as code.
- Document configuration, assumptions and failure modes. Never present simulated or unobserved results as completed runs.
- Check the intended repository root and staged files before committing. Follow the data, model and competition licenses separately.
