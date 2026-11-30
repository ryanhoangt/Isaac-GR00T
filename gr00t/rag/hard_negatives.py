"""Deterministic intra-trajectory negative candidates, not semantic labels.

Use frozen current-image similarity and time separation. Action disagreement is
diagnostic by default; optional progress annotations never enter selection.
No history embeddings or future images enter ranking. These are candidates,
not certified semantic negatives.
"""

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class MiningConfig:
    horizon: int = 16
    min_gap: int = 32
    min_cosine: float = 0.98
    min_camera_cosine: float = 0.95
    min_action_rmse: float = 0.35
    step_rmse_threshold: float = 0.25
    min_disagreement_fraction: float = 0.5
    shift_tolerance: int = 2
    negatives_per_anchor: int = 2

    def validate(self):
        if (
            any(type(x) is not int or x < 1 for x in (self.horizon, self.min_gap, self.negatives_per_anchor))
            or type(self.shift_tolerance) is not int
            or self.shift_tolerance < 0
            or self.min_gap < self.horizon + 2 * self.shift_tolerance
            or not -1 <= self.min_camera_cosine <= self.min_cosine <= 1
            or not 0 <= self.min_disagreement_fraction <= 1
            or not all(np.isfinite(v) and v > 0 for v in (self.min_action_rmse, self.step_rmse_threshold))
        ):
            raise ValueError("Invalid hard-negative mining settings or overlapping action windows")
        return self


def normalized_descriptors(features):
    values = np.asarray(features, dtype=np.float32)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("Expected finite [frames, features] descriptors")
    norms = np.linalg.norm(values, axis=-1, keepdims=True)
    if np.any(norms <= 1e-10):
        raise ValueError("Zero visual descriptor")
    return values / norms


def mine_episode(frame_ids, descriptors, actions, config=MiningConfig()):
    """Return directed anchor->negative pairs, at most K per anchor.

    descriptors: [sampled frames, cameras, dim], using *current* images only.
    actions: complete per-frame physical actions in TRAIN normalization.
    Return two pools with independent per-anchor caps. The action-gated pool
    requires disagreement under every valid +/- temporal shift. The visual/time
    pool may have identical actions. No progress annotations enter either pool.
    """
    config.validate()
    frames = np.asarray(frame_ids)
    views, actions = np.asarray(descriptors), np.asarray(actions, dtype=np.float32)
    if (
        frames.ndim != 1
        or frames.dtype.kind not in "iu"
        or len(set(frames.tolist())) != len(frames)
        or np.any(frames < 0)
        or np.any(np.diff(frames) <= 0)
        or views.ndim != 3
        or len(views) != len(frames)
        or views.shape[1] < 1
        or actions.ndim != 2
        or actions.shape[1] < 1
        or not np.isfinite(actions).all()
        or (len(frames) and frames[-1] + config.horizon > len(actions))
    ):
        raise ValueError("Invalid frame IDs, two-view descriptors or full action chunks")
    normalized = np.stack([normalized_descriptors(views[:, v]) for v in range(views.shape[1])], axis=1)
    similarity = np.clip(np.stack([normalized[:, v] @ normalized[:, v].T for v in range(views.shape[1])]), -1, 1)
    mean_similarity = similarity.mean(0)
    temporal = np.abs(frames[:, None] - frames[None]) >= config.min_gap
    visual = temporal & (mean_similarity >= config.min_cosine) & (similarity.min(0) >= config.min_camera_cosine)
    counters = {
        "sampled_anchors": len(frames),
        "ordered_pairs": len(frames) * max(0, len(frames) - 1),
        "time_gate": int(temporal.sum()),
        "visual_gate": int(visual.sum()),
        "action_conflict_subset": 0,
    }
    pairs, action_pairs = [], []
    for i, anchor in enumerate(frames):
        accepted = []
        query = actions[anchor : anchor + config.horizon]
        for j in np.flatnonzero(visual[i]):
            negative = int(frames[j])
            distances, fractions = [], []
            for shift in range(-config.shift_tolerance, config.shift_tolerance + 1):
                start = negative + shift
                if start < 0 or start + config.horizon > len(actions):
                    continue
                per_step = np.sqrt(np.mean((query - actions[start : start + config.horizon]) ** 2, axis=1))
                distances.append(float(np.sqrt(np.mean(per_step**2))))
                fractions.append(float(np.mean(per_step >= config.step_rmse_threshold)))
            conflict = (
                min(distances) >= config.min_action_rmse and min(fractions) >= config.min_disagreement_fraction
            )
            counters["action_conflict_subset"] += int(conflict)
            accepted.append(
                {
                    "anchor_frame": int(anchor),
                    "negative_frame": negative,
                    "frame_gap": int(abs(anchor - negative)),
                    "visual_cosine": float(mean_similarity[i, j]),
                    "camera_cosines": similarity[:, i, j].astype(float).tolist(),
                    "action_conflict": bool(conflict),
                    "action_rmse_min_shift": min(distances),
                    "disagreement_fraction_min_shift": min(fractions),
                }
            )
        accepted.sort(key=lambda p: (-p["visual_cosine"], p["negative_frame"]))
        pairs.extend(accepted[: config.negatives_per_anchor])
        action_pairs.extend([p for p in accepted if p["action_conflict"]][: config.negatives_per_anchor])
    common = {p["anchor_frame"] for p in pairs} & {p["anchor_frame"] for p in action_pairs}
    counters.update(
        emitted_pairs=len(pairs),
        covered_anchors=len({p["anchor_frame"] for p in pairs}),
        action_emitted_pairs=len(action_pairs),
        action_covered_anchors=len({p["anchor_frame"] for p in action_pairs}),
        common_anchors=len(common),
    )
    return {"settings": asdict(config), "counts": counters, "pairs": pairs, "action_conflict_pairs": action_pairs}
