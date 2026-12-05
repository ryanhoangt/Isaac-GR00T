"""Explicit policy optimization recipes; legacy runs retain their original defaults."""

import math

from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from transformers import get_cosine_schedule_with_warmup


def policy_recipe(name="legacy", *, learning_rate=None, scheduler_steps=None, warmup_steps=None):
    if name not in ("legacy", "gr00t"):
        raise ValueError("Unknown policy training recipe")
    matched = name == "gr00t"
    lr = learning_rate if learning_rate is not None else (1e-4 if matched else 2e-4)
    horizon = scheduler_steps if scheduler_steps is not None else (40000 if matched else None)
    warmup = warmup_steps if warmup_steps is not None else (2000 if matched else 0)
    if not math.isfinite(lr) or lr <= 0:
        raise ValueError("learning_rate must be finite and positive")
    if horizon is not None and (type(horizon) is not int or horizon < 1):
        raise ValueError("scheduler_steps must be a positive integer")
    if type(warmup) is not int or warmup < 0 or (horizon is not None and warmup >= horizon):
        raise ValueError("warmup_steps must be nonnegative and below scheduler_steps")
    if not matched and warmup:
        raise ValueError("Warm-up requires training_recipe=gr00t")
    return {
        "name": name,
        "learning_rate": lr,
        "adam_betas": [0.95 if matched else 0.9, 0.999],
        "adam_epsilon": 1e-8,
        "trainable_dtype": "float32" if matched else "bfloat16",
        "autocast_dtype": "bfloat16" if matched else None,
        "scheduler": "warmup_cosine" if matched else "cosine",
        "scheduler_steps": horizon,
        "warmup_steps": warmup,
    }


def validate_resume_budget(previous, requested, *, allow_extension=False, scheduler_steps=None):
    """A longer stopping budget must retain an independently fixed LR horizon."""
    if requested == previous:
        return
    if not allow_extension or requested < previous:
        raise ValueError("Resume must keep the original max_steps/scheduler horizon; opt in with extend_training")
    if scheduler_steps is None:
        raise ValueError("Extending training requires a fixed scheduler horizon")
    if requested > scheduler_steps:
        raise ValueError("Extended max_steps exceeds the original scheduler horizon")


def build_policy_optimizer(parameters, recipe, *, total_steps, weight_decay):
    horizon = recipe["scheduler_steps"] or total_steps
    if total_steps > horizon:
        raise ValueError("Training max_steps exceeds scheduler_steps")
    optimizer = AdamW(
        parameters,
        lr=recipe["learning_rate"],
        weight_decay=weight_decay,
        betas=tuple(recipe["adam_betas"]),
        eps=recipe["adam_epsilon"],
    )
    if recipe["name"] == "gr00t":
        scheduler = get_cosine_schedule_with_warmup(optimizer, recipe["warmup_steps"], horizon)
    else:
        scheduler = CosineAnnealingLR(optimizer, horizon)
    return optimizer, scheduler
