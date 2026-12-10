"""Support selection, frame provenance and frozen visual pooling for GL-VLA.

This module does not construct a Perceiver or change RA-VLA inference. Demo IDs
are bank-wide integers; trajectory IDs are only unique within their dataset.
"""

import random

import torch


SCHEMA_VERSION = 1
VIEW_KEYS = ("video.image", "video.wrist_image")


def sampled_frame_ids(length, stride, *, include_last=False):
    """Sample the entire trajectory, optionally including its final frame."""
    if length < 1 or stride < 1:
        raise ValueError("Trajectory length and frame stride must be positive")
    frames = list(range(0, length, stride))
    if include_last and frames[-1] != length - 1:
        frames.append(length - 1)
    return frames


def frame_progress(frame_ids, length):
    """Normalized positions in the original demo, including single-frame demos."""
    return torch.as_tensor(frame_ids, dtype=torch.float32) / max(length - 1, 1)


def select_support_manifest(datasets, num_trajs_per_task=3, seed=0, max_tasks=None):
    """Select support episodes once, independently of feature extraction RNGs."""
    if num_trajs_per_task < 1 or (max_tasks is not None and max_tasks < 1):
        raise ValueError("Support count and max_tasks must be positive")
    rng = random.Random(seed)
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "selection_seed": seed,
        "datasets": [
            {"dataset_id": i, "path": str(dataset.dataset_path.resolve())} for i, dataset in enumerate(datasets)
        ],
        "tasks": {},
        "demonstrations": [],
    }
    for dataset_id, dataset in enumerate(datasets):
        for task in sorted(dataset.task_groups):
            if max_tasks is not None and len(manifest["tasks"]) >= max_tasks:
                break
            if task in manifest["tasks"]:
                raise ValueError(f"Duplicate task across datasets: {task}")
            available = [int(t) for t in dataset.task_groups[task]]
            if len(available) < num_trajs_per_task:
                raise ValueError(f"Task {task!r} has fewer than {num_trajs_per_task} demos")
            selected = rng.sample(available, num_trajs_per_task)
            demo_ids = []
            for trajectory_id in selected:
                demo_id = len(manifest["demonstrations"])
                length = int(dataset.trajectory_lengths[dataset.get_trajectory_index(trajectory_id)])
                if length < 1:
                    raise ValueError(f"Empty trajectory: {trajectory_id}")
                manifest["demonstrations"].append(
                    {
                        "demo_id": demo_id,
                        "dataset_id": dataset_id,
                        "trajectory_id": trajectory_id,
                        "task": task,
                        "num_frames": length,
                    }
                )
                demo_ids.append(demo_id)
            manifest["tasks"][task] = {
                "dataset_id": dataset_id,
                "support_demo_ids": demo_ids,
                "query_trajectory_ids": [t for t in available if t not in selected],
            }
    if not manifest["tasks"]:
        raise ValueError("No tasks selected")
    validate_support_manifest(manifest, datasets)
    return manifest


def validate_support_manifest(manifest, datasets):
    """Check a saved selection before replaying it against real datasets."""
    if manifest["schema_version"] != SCHEMA_VERSION:
        raise ValueError("Unsupported support manifest version")
    expected_paths = [str(d.dataset_path.resolve()) for d in datasets]
    if manifest["datasets"] != [{"dataset_id": i, "path": path} for i, path in enumerate(expected_paths)]:
        raise ValueError("Manifest dataset paths/order differ from --dataset-paths")
    records = {}
    seen = set()
    for record in manifest["demonstrations"]:
        demo_id = record["demo_id"]
        dataset_id = record["dataset_id"]
        trajectory_id = record["trajectory_id"]
        if demo_id in records or (dataset_id, trajectory_id) in seen:
            raise ValueError("Duplicate support demo in manifest")
        if not isinstance(demo_id, int) or demo_id < 0 or not 0 <= dataset_id < len(datasets):
            raise ValueError("Invalid demo or dataset ID")
        dataset = datasets[dataset_id]
        if trajectory_id not in dataset.task_groups.get(record["task"], []):
            raise ValueError("Support trajectory does not belong to the recorded task")
        length = int(dataset.trajectory_lengths[dataset.get_trajectory_index(trajectory_id)])
        if record["num_frames"] != length or length < 1:
            raise ValueError("Support trajectory length differs from manifest")
        records[demo_id] = record
        seen.add((dataset_id, trajectory_id))
    referenced = []
    for task, selection in manifest["tasks"].items():
        ids = selection["support_demo_ids"]
        if not ids or len(ids) != len(set(ids)):
            raise ValueError("A task must have unique support demos")
        support = []
        for demo_id in ids:
            record = records.get(demo_id)
            if record is None or record["task"] != task or record["dataset_id"] != selection["dataset_id"]:
                raise ValueError("Task-to-demo association differs from manifest")
            support.append(record["trajectory_id"])
        available = datasets[selection["dataset_id"]].task_groups[task]
        expected_queries = [int(t) for t in available if t not in support]
        if selection["query_trajectory_ids"] != expected_queries:
            raise ValueError("Query trajectories must be the complement of support demos")
        referenced.extend(ids)
    if not referenced or sorted(referenced) != sorted(records):
        raise ValueError("Every support demo must belong to exactly one task")


def local_provenance(record, frame_ids):
    """One tensor row per local segment; IDs index the global demo dictionary."""
    count = len(frame_ids)
    return {
        "demo_ids": torch.full((count,), record["demo_id"], dtype=torch.long),
        "dataset_ids": torch.full((count,), record["dataset_id"], dtype=torch.long),
        "trajectory_ids": torch.full((count,), record["trajectory_id"], dtype=torch.long),
        "frame_ids": torch.tensor(frame_ids, dtype=torch.long),
        "demo_lengths": torch.full((count,), record["num_frames"], dtype=torch.long),
        "frame_progress": frame_progress(frame_ids, record["num_frames"]),
    }


def pool_visual_features(features, input_ids, attention_mask, image_token_id, num_views=2):
    """Mean-pool VLM visual positions separately for each ordered camera view.

    Token boundaries come from actual image-token runs, excluding text/padding.
    The LIBERO transform supplies one image per view, in VIEW_KEYS order. Fail
    on a different layout instead of silently splitting a sequence in half.
    """
    if features.ndim != 3 or features.shape[:2] != input_ids.shape or input_ids.shape != attention_mask.shape:
        raise ValueError("Backbone features, input IDs and attention mask must align")
    pooled = []
    for row, ids, mask in zip(features, input_ids, attention_mask):
        visual = (ids == image_token_id) & mask.bool()
        indices = visual.nonzero(as_tuple=True)[0]
        if len(indices) == 0:
            raise ValueError("No valid visual tokens found")
        splits = (indices[1:] != indices[:-1] + 1).nonzero(as_tuple=True)[0] + 1
        boundaries = [0, *splits.tolist(), len(indices)]
        if len(boundaries) - 1 != num_views:
            raise ValueError(f"Expected {num_views} image-token runs, found {len(boundaries) - 1}")
        views = [
            row[indices[start:end]].float().mean(dim=0).to(features.dtype)
            for start, end in zip(boundaries[:-1], boundaries[1:])
        ]
        pooled.append(torch.stack(views))
    return torch.stack(pooled)
