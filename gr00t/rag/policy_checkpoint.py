"""Atomic RA-VLA policy checkpoints with optimizer, scheduler and RNG state."""

from dataclasses import asdict
import json
import os
from pathlib import Path
import random
import shutil
import tempfile
from itertools import islice

import numpy as np
import torch

from gr00t.utils.checkpoint import complete_checkpoint
from gr00t.experiment.trainer import BaseSampler
from gr00t.rag.policy_recipe import policy_recipe, validate_resume_budget


class ResumableSampler(BaseSampler):
    """Skip already consumed indices before video decoding, retaining paired BC indices."""

    offset = 0

    def __iter__(self):
        return islice(super().__iter__(), self.offset, None)

    def __len__(self):
        return max(0, super().__len__() - self.offset)


def resume_metrics(path, step):
    """Archive post-checkpoint metrics before replaying steps after preemption."""
    path = Path(path)
    if not path.exists():
        return
    raw = path.read_bytes()
    lines = raw.splitlines(keepends=True)
    kept = []
    for number, line in enumerate(lines):
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            if number == len(lines) - 1 and not raw.endswith(b"\n"):
                break
            raise ValueError("Invalid metrics history") from None
        if record["step"] <= step:
            kept.append(line if line.endswith(b"\n") else line + b"\n")
    resumed = b"".join(kept)
    if resumed != raw:
        with tempfile.NamedTemporaryFile(
            dir=path.parent, prefix=f"metrics_before_resume_{step}_", suffix=".jsonl", delete=False
        ) as archive:
            archive.write(raw)
        path.write_bytes(resumed)


def rng_state():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"]:
        if len(state["cuda"]) != torch.cuda.device_count():
            raise ValueError("Resume requires the same number of visible CUDA devices")
        torch.cuda.set_rng_state_all(state["cuda"])


def read_resume_state(config):
    extending = getattr(config, "extend_training", False)
    if extending and (config.resume_from_checkpoint is None or config.max_steps is None):
        raise ValueError("extend_training requires resume_from_checkpoint and explicit max_steps")
    if config.resume_from_checkpoint is None:
        return None
    path = Path(config.resume_from_checkpoint).expanduser().resolve()
    if not complete_checkpoint(path) or not (path / "training_state.pt").is_file():
        raise ValueError("Resume requires a complete policy checkpoint with training_state.pt")
    # This is an explicitly selected, trusted local optimizer/RNG checkpoint.
    state = torch.load(path / "training_state.pt", map_location="cpu", weights_only=False)
    if state.get("version") != 1:
        raise ValueError("Unsupported policy checkpoint version")
    immutable = (
        "seed",
        "dataset_paths",
        "retriever_path",
        "memory_path",
        "data_config",
        "pretrained_model_path",
        "task_map",
        "k",
        "margin",
        "lambda_",
        "batch_size",
        "learning_rate",
        "weight_decay",
        "max_norm",
        "dataset_weights",
        "balanced_primary_batches",
        "primary_sampling",
        "mask_padding",
        "allow_smoke_memory",
        "history_caches",
        "history_integration",
        "training_recipe",
        "scheduler_steps",
        "warmup_steps",
        "flow_init",
    )
    current = asdict(config)
    for name in immutable:
        old, new = state["config"].get(name), current.get(name)
        if name == "history_integration":
            old, new = old or "concat", new or "concat"
        if name == "training_recipe":
            old, new = old or "legacy", new or "legacy"
        if name == "flow_init":
            old, new = old or "retrieved", new or "retrieved"
        if old != new:
            raise ValueError(f"Resume configuration changed: {name}")
    target = config.max_steps if config.max_steps is not None else state["total_steps"]
    recipe = policy_recipe(
        getattr(config, "training_recipe", "legacy"),
        learning_rate=config.learning_rate,
        scheduler_steps=getattr(config, "scheduler_steps", None),
        warmup_steps=getattr(config, "warmup_steps", None),
    )
    validate_resume_budget(
        state["total_steps"], target, allow_extension=extending, scheduler_steps=recipe["scheduler_steps"]
    )
    if target > state["total_steps"] and Path(config.vla_path).resolve() == path.parent:
        raise ValueError("Use a separate output directory when extending training")
    if state["global_step"] >= target:
        raise ValueError("Checkpoint has already reached its training step budget")
    return state


def save_policy_checkpoint(path, model, mixture, optimizer, scheduler, config, **progress):
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"Checkpoint already exists: {path}")
    temporary = Path(tempfile.mkdtemp(prefix=".pending_policy_", dir=path.parent))
    try:
        mixture.save_metadata(str(temporary))
        model.save_pretrained(str(temporary))
        state = {
            "version": 1,
            "config": asdict(config),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "rng": rng_state(),
            **progress,
        }
        torch.save(state, temporary / "training_state.pt")
        # Also makes checkpoint-N completeness visible to common local helpers.
        (temporary / "trainer_state.json").write_text(
            json.dumps({"global_step": progress["global_step"], "epoch": progress["epoch"]}) + "\n"
        )
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    return str(path.resolve())
