"""CPU-testable rules for measured, per-family GPU training configurations."""
import math
from .contracts import MODELS

EFFECTIVE_BATCH = 32


def candidates(family):
    if family not in MODELS:
        raise ValueError(f"Unknown family: {family}")
    sizes = [1, 2, 4, 8, 16, 32] if family == "modernbert" else [1, 2, 4, 8, 16]
    return sizes


def validate_settings(settings):
    batch = settings.get("batch_size")
    accumulation = settings.get("grad_accum")
    workers = settings.get("workers", 0)
    if (type(batch) is not int or type(accumulation) is not int or batch < 1
            or accumulation < 1 or batch * accumulation != EFFECTIVE_BATCH):
        raise ValueError("Training settings must preserve effective batch size 32")
    if type(settings.get("gradient_checkpointing")) is not bool:
        raise ValueError("Gradient checkpointing must be explicit")
    if type(workers) is not int or workers < 0 or workers > 4:
        raise ValueError("Invalid data-loader worker count")
    return {**settings, "workers": workers}


def choose_trial(trials, memory_fraction=0.90):
    """Prefer the fastest observed training rate among stable, safe candidates."""
    if not 0 < memory_fraction < 1:
        raise ValueError("Memory fraction must leave headroom")
    valid = [t for t in trials if t.get("status") == "ok"
             and math.isfinite(t["examples_per_second"]) and t["examples_per_second"] > 0
             and t["total_memory_bytes"] > 0
             and 0 <= t["peak_reserved_bytes"] <= t["total_memory_bytes"] * memory_fraction]
    if not valid:
        raise RuntimeError("No measured configuration passed the memory/performance checks")
    # Prefer smaller batches if measured throughput is exactly tied.
    return max(valid, key=lambda t: (t["examples_per_second"], -t["batch_size"]))


def settings_from_trial(trial, family):
    return validate_settings({"batch_size": trial["batch_size"],
        "grad_accum": EFFECTIVE_BATCH // trial["batch_size"],
        "gradient_checkpointing": trial["gradient_checkpointing"],
        "workers": 2 if family == "modernbert" else 1})
