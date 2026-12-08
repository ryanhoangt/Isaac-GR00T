"""Paired action-chunk sensitivity to retrieved context (RA-VLA Eq. 8)."""

from contextlib import contextmanager, ExitStack
import copy
import hashlib
import math
import random

import torch


def query_seed(seed, *identity):
    text = ":".join(map(str, (seed, *identity)))
    return int(hashlib.sha256(text.encode()).hexdigest()[:15], 16)


def relative_contextual_sensitivity(reference, alternative, *, epsilon=1e-8):
    """One Frobenius-norm ratio per [horizon, valid-action-dim] chunk.

    Callers select real action dimensions before calling; padded coordinates
    must never contribute to the numerator or denominator.
    """
    if (
        reference.ndim != 3
        or reference.shape != alternative.shape
        or not reference.numel()
        or not math.isfinite(epsilon)
        or epsilon <= 0
    ):
        raise ValueError("Expected matching [batch,horizon,valid-action-dim] tensors and positive epsilon")
    a, b = reference.float(), alternative.float()
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise ValueError("Predicted actions must be finite")
    denominator = torch.linalg.vector_norm(a.flatten(1), dim=1)
    numerator = torch.linalg.vector_norm((a - b).flatten(1), dim=1)
    return {
        "relative": numerator / denominator.clamp_min(epsilon),
        "difference_norm": numerator,
        "reference_norm": denominator,
        "denominator_clamped": denominator < epsilon,
    }


def random_context_rows(memory, task, selected, *, scope, seed):
    """Task-uniform random context; same-task controls exclude retrieved rows."""
    rng = random.Random(seed)
    if scope == "other_task":
        choices = sorted(set(memory) - {task})
        if not choices:
            raise ValueError("Other-task random context requires at least two task banks")
        source = rng.choice(choices)
        available = list(range(len(memory[source]["keys"])))
    elif scope == "same_task":
        source = task
        available = sorted(set(range(len(memory[source]["keys"]))) - set(selected))
    else:
        raise ValueError("Unknown random-context scope")
    if len(available) < len(selected):
        raise ValueError("Not enough distinct random context rows")
    return source, rng.sample(available, len(selected))


@contextmanager
def temporary_attribute(obj, name, value):
    present = name in obj.__dict__
    previous = obj.__dict__.get(name)
    setattr(obj, name, value)
    try:
        yield
    finally:
        if present:
            setattr(obj, name, previous)
        else:
            delattr(obj, name)


def paired_context_predictions(head, backbone, action_inputs, relevant, alternative, *, seed):
    """Compare end-to-end context changes and a fixed-source attention control.

    Each context supplies ret_actions, ret_backbone_output and optionally
    retrieval_similarity. Current observations, language, state and history
    stay fixed. Common random numbers isolate context effects in Gaussian
    policies. The secondary control also fixes the actual flow source and
    guidance starting time, so changing the retrieved action prior cannot
    mechanically inflate the apparent cross-attention sensitivity.
    """
    if head.training:
        raise ValueError("Context sensitivity requires eval mode")
    device = next(head.parameters()).device
    devices = [device.index] if device.type == "cuda" else []
    source_method = head.initial_flow_state
    guidance = getattr(head, "prior_guidance", None)
    guidance_method = guidance.initialize if guidance is not None else None
    captured = {}

    def capture_source(*args, **kwargs):
        result = source_method(*args, **kwargs)
        captured["source"] = result.detach().clone()
        return result

    def capture_guidance(*args, **kwargs):
        result = guidance_method(*args, **kwargs)
        captured["guided_source"], captured["start"] = (x.detach().clone() for x in result)
        return result

    def predict(context, *, capture=False, fixed=False):
        inputs = copy.deepcopy(action_inputs)
        inputs.update(copy.deepcopy(context))
        with torch.random.fork_rng(devices=devices), torch.inference_mode(), ExitStack() as stack:
            torch.manual_seed(seed)
            if capture:
                stack.enter_context(temporary_attribute(head, "initial_flow_state", capture_source))
                if guidance is not None:
                    stack.enter_context(temporary_attribute(guidance, "initialize", capture_guidance))
            elif fixed:
                stack.enter_context(
                    temporary_attribute(head, "initial_flow_state", lambda *a, **kw: captured["source"].clone())
                )
                if guidance is not None:
                    stack.enter_context(
                        temporary_attribute(
                            guidance,
                            "initialize",
                            lambda *a, **kw: (captured["guided_source"].clone(), captured["start"].clone()),
                        )
                    )
            return head.get_action(copy.deepcopy(backbone), inputs).action_pred.detach().clone()

    reference = predict(relevant, capture=True)
    changed = predict(alternative)
    if head.flow_init == "gaussian" and guidance is None:
        # The total intervention already has an identical Gaussian source.
        fixed = changed
    else:
        fixed = predict(alternative, fixed=True)
    return {"reference": reference, "alternative": changed, "fixed_source_alternative": fixed}
