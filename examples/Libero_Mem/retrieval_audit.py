"""Offline retrieval diagnostics; progress labels are scorer-only metadata.

The shipped refinement annotations count completed placements. They are not
fine-grained manipulation phases or a certificate of action compatibility.
"""

import re

import numpy as np


ORDINALS = {word: i + 1 for i, word in enumerate(("one", "two", "three", "four", "five", "six", "seven"))}


def progress_labels(exo, ego, *, total):
    """Reject missing, camera-inconsistent, nonmonotonic or skipped labels."""
    if not exo or len(exo) != len(ego):
        raise ValueError("Annotation lengths differ")
    labels, descriptions = [], []
    for a, b in zip(exo, ego):
        if any("robot" not in camera or len(camera["robot"]) != 3 for camera in (a, b)):
            raise ValueError("Missing robot progress annotation")
        text = str(a["robot"][2])
        if text != str(b["robot"][2]):
            raise ValueError("Camera progress annotations disagree")
        match = re.fullmatch(r"(one|two|three|four|five|six|seven): .+", text)
        if text == "0":
            number = 0
        elif match:
            number = ORDINALS[match[1]]
        else:
            raise ValueError(f"Unrecognized progress annotation: {text}")
        labels.append(number)
        descriptions.append(text)
    labels = np.asarray(labels, dtype=np.int64)
    if labels[0] != 0 or labels[-1] != total or np.any((np.diff(labels) < 0) | (np.diff(labels) > 1)):
        raise ValueError("Incomplete, skipped or nonmonotonic progress annotations")
    return labels, descriptions


def stratified_frames(labels, per_progress=6, boundary_guard=2, horizon=16):
    """Fixed progress-balanced query set, with full future expert action chunks.

    Labels may select evaluation frames, but are never supplied to the encoder.
    Exclude +/- guard frames around annotation changes, including terminal ones.
    """
    labels = np.asarray(labels)
    if min(per_progress, horizon) < 1 or boundary_guard < 0 or labels.ndim != 1:
        raise ValueError("Invalid query selection settings")
    valid = np.arange(len(labels)) <= len(labels) - horizon
    for boundary in np.flatnonzero(labels[1:] != labels[:-1]) + 1:
        valid[max(0, boundary - boundary_guard) : boundary + boundary_guard + 1] = False
    frames = []
    for label in np.unique(labels):
        candidates = np.flatnonzero(valid & (labels == label))
        if len(candidates):
            frames.extend(
                candidates[
                    np.unique(np.linspace(0, len(candidates) - 1, min(per_progress, len(candidates)), dtype=int))
                ]
            )
    return sorted(map(int, frames))


def score_query(scores, visual_scores, query_progress, candidate_progress, action_errors, *, counting=False):
    """Rank the unmodified full bank, including end-of-demo candidates.

    Action errors must be NaN for candidates without a full 16-step chunk.
    Their retrieval remains visible: action_valid_top1 reports the denominator.
    """
    scores, visual_scores, action_errors = (
        np.asarray(x, dtype=float) for x in (scores, visual_scores, action_errors)
    )
    progress = np.asarray(candidate_progress)
    if (
        scores.ndim != 1
        or not len(scores)
        or any(x.shape != scores.shape for x in (visual_scores, action_errors, progress))
        or not np.isfinite(scores).all()
        or not np.isfinite(visual_scores).all()
    ):
        raise ValueError("Invalid candidate scores/labels")
    # Stable row-order tie breaking, FP32 scores; report BF16 deployment separately.
    order = np.argsort(-scores, kind="stable")
    visual_order = np.argsort(-visual_scores, kind="stable")[:10]
    good = progress == query_progress
    mixed = bool(good[visual_order].any() and (~good[visual_order]).any())
    best = int(order[0])
    eligible = np.isfinite(action_errors)
    regret = float(action_errors[best] - action_errors[eligible].min()) if eligible[best] else None
    return {
        "top5": order[:5].tolist(),
        "progress_hit1": float(good[best]),
        "progress_hit5": float(good[order[:5]].any()),
        "oracle_coverage": float(good.any()),
        "progress_hit1_covered": float(good[best]) if good.any() else None,
        "mixed_progress_visual_top10": float(mixed),
        "wrong_cycle1": float(not good[best]) if counting else None,
        "wrong_cycle1_mixed_visual": float(not good[best]) if counting and mixed else None,
        "action_valid_top1": float(eligible[best]),
        "action_mse1": float(action_errors[best]) if eligible[best] else None,
        "action_regret1": regret,
        "action_regret1_common_valid": None,
        "deployment_progress_hit1": None,
        "deployment_progress_hit5": None,
        "deployment_wrong_cycle1": None,
        "fp32_dot_progress_hit1": None,
        "visual_top1": int(np.argmax(visual_scores)),
    }


METRICS = (
    "progress_hit1",
    "progress_hit5",
    "oracle_coverage",
    "progress_hit1_covered",
    "mixed_progress_visual_top10",
    "wrong_cycle1",
    "wrong_cycle1_mixed_visual",
    "action_valid_top1",
    "action_mse1",
    "action_regret1",
    "action_regret1_common_valid",
    "deployment_progress_hit1",
    "deployment_progress_hit5",
    "deployment_wrong_cycle1",
    "fp32_dot_progress_hit1",
)


def summarize(rows, *, bootstrap=1000, seed=42, comparisons=()):
    """Equal queries within demo, equal demos within task, equal task macro.

    Paired bootstrap resamples query demos within each fixed task. This measures
    demo uncertainty on these tasks; it does not estimate across-task variance.
    """
    models = sorted({row["model"] for row in rows})
    tasks = sorted({row["task_number"] for row in rows})
    ids = {t: sorted({r["episode_index"] for r in rows if r["task_number"] == t}) for t in tasks}
    values = {}
    for model in models:
        for metric in METRICS:
            for task in tasks:
                for episode in ids[task]:
                    items = [
                        r[metric]
                        for r in rows
                        if r["model"] == model
                        and r["task_number"] == task
                        and r["episode_index"] == episode
                        and r[metric] is not None
                    ]
                    values[model, metric, task, episode] = float(np.mean(items)) if items else None

    def average(model, metric, draws):
        task_means = []
        for task, episodes in draws.items():
            items = [
                values[model, metric, task, e] for e in episodes if values[model, metric, task, e] is not None
            ]
            if items:
                task_means.append(float(np.mean(items)))
        return float(np.mean(task_means)) if task_means else None

    result = {"models": {}, "paired_delta_history_minus_current": {}}
    rng = np.random.default_rng(seed)
    draws = [{t: rng.choice(es, len(es)).tolist() for t, es in ids.items()} for _ in range(bootstrap)]
    for model in models:
        result["models"][model] = {}
        for metric in METRICS:
            point = average(model, metric, ids)
            samples = [average(model, metric, draw) for draw in draws] if point is not None else []
            samples = [x for x in samples if x is not None]
            result["models"][model][metric] = {
                "macro": point,
                "ci95": np.quantile(samples, [0.025, 0.975]).tolist() if samples else None,
                "per_task": {str(t): average(model, metric, {t: ids[t]}) for t in tasks},
                "eligible_queries": sum(r[metric] is not None for r in rows if r["model"] == model),
            }
    result["paired_comparisons"] = {}
    if "history" in models:
        for reference in (m for m in models if m != "history"):
            comparison = {}
            for metric in METRICS:
                a, b = (result["models"][m][metric]["macro"] for m in (reference, "history"))
                if a is not None and b is not None:
                    samples = [(average("history", metric, d), average(reference, metric, d)) for d in draws]
                    samples = [h - c for h, c in samples if h is not None and c is not None]
                    comparison[metric] = {"delta": b - a, "ci95": np.quantile(samples, [0.025, 0.975]).tolist()}
            result["paired_comparisons"][f"history_minus_{reference}"] = comparison
        result["paired_delta_history_minus_current"] = result["paired_comparisons"].get(
            "history_minus_current", {}
        )
    for left, right in comparisons:
        if left not in models or right not in models:
            raise ValueError("Paired comparison refers to an unknown model")
        comparison = {}
        for metric in METRICS:
            a, b = (result["models"][m][metric]["macro"] for m in (left, right))
            if a is not None and b is not None:
                samples = [(average(left, metric, d), average(right, metric, d)) for d in draws]
                samples = [lv - rv for lv, rv in samples if lv is not None and rv is not None]
                comparison[metric] = {"delta": a - b, "ci95": np.quantile(samples, [0.025, 0.975]).tolist()}
        result["paired_comparisons"][f"{left}_minus_{right}"] = comparison
    return result
