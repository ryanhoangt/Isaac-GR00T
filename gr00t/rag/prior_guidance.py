"""Inference-only intermediate flow initialization from a retrieved action prior."""

import math

import torch


def prior_guidance_kwargs(config):
    return {
        name: getattr(config, name, default)
        for name, default in {
            "prior_guidance": "none",
            "prior_strength": 0.5,
            "prior_sim_low": 0.0,
            "prior_sim_high": 1.0,
        }.items()
    }


def prior_guidance_spec(
    prior_guidance="none", prior_strength=0.5, prior_sim_low=0.0, prior_sim_high=1.0, *, flow_init=None
):
    if prior_guidance not in ("none", "fixed", "raw_sim"):
        raise ValueError("Unknown prior_guidance mode")
    if not math.isfinite(prior_strength) or not 0 <= prior_strength < 1:
        raise ValueError("prior_strength must be finite and in [0,1)")
    if (
        not all(math.isfinite(x) for x in (prior_sim_low, prior_sim_high))
        or not -1 <= prior_sim_low < prior_sim_high <= 1
    ):
        raise ValueError("Require -1 <= prior_sim_low < prior_sim_high <= 1")
    if prior_guidance == "none":
        return None
    if flow_init is not None and flow_init != "gaussian":
        raise ValueError("Prior guidance requires a Gaussian-trained checkpoint")
    result = {
        "version": 1,
        "mode": prior_guidance,
        "strength": float(prior_strength),
        "sampler": "intermediate_euler_fixed_steps_v1",
        "time_convention": "0_noise_1_action",
        "prior": "mean_selected_actions",
        "similarity": "mean_selected_cosine_fp32",
    }
    if prior_guidance == "raw_sim":
        result.update(sim_low=float(prior_sim_low), sim_high=float(prior_sim_high))
    return result


class PriorGuidance:
    def __init__(self, spec):
        self.spec = dict(spec)
        self.requests = self.samples = 0
        self.totals = {
            name: {"sum": 0.0, "sum_sq": 0.0, "min": float("inf"), "max": -float("inf")}
            for name in ("similarity", "start_time")
        }
        self.last = None

    def initialize(self, noise, prior, similarity):
        if prior.shape != noise.shape or similarity is None or similarity.shape != (len(noise),):
            raise ValueError("Guidance needs a matching action prior and one similarity per sample")
        similarity = similarity.detach().to(device=noise.device, dtype=torch.float32)
        if not torch.isfinite(similarity).all():
            raise ValueError("Guidance similarity must be finite")
        if self.spec["mode"] == "fixed":
            start = torch.full_like(similarity, self.spec["strength"])
        else:
            confidence = (
                (similarity - self.spec["sim_low"]) / (self.spec["sim_high"] - self.spec["sim_low"])
            ).clamp(0, 1)
            start = self.spec["strength"] * confidence
        weight = start[:, None, None]
        initial = ((1 - weight) * noise.float() + weight * prior.float()).to(noise.dtype)
        self.requests += 1
        self.samples += len(noise)
        self.last = {}
        for name, values in (("similarity", similarity), ("start_time", start)):
            items = values.cpu().tolist()
            self.last[name] = items
            aggregate = self.totals[name]
            aggregate["sum"] += sum(items)
            aggregate["sum_sq"] += sum(x * x for x in items)
            aggregate["min"] = min(aggregate["min"], min(items))
            aggregate["max"] = max(aggregate["max"], max(items))
        return initial, start

    def status(self):
        result = {"spec": self.spec, "requests": self.requests, "samples": self.samples, "last": self.last}
        for name, aggregate in self.totals.items():
            if not self.samples:
                result[name] = None
                continue
            mean = aggregate["sum"] / self.samples
            result[name] = {
                "mean": mean,
                "std": math.sqrt(max(0.0, aggregate["sum_sq"] / self.samples - mean * mean)),
                "min": aggregate["min"],
                "max": aggregate["max"],
            }
        return result
