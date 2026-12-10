"""Data contracts for training GL-VLA from a frozen GR00T base backbone."""

import hashlib
import json
from pathlib import Path
import random

import torch
from torch.utils.data import Dataset

from gr00t.rag.support_memory import SCHEMA_VERSION, VIEW_KEYS, frame_progress, sampled_frame_ids


ID_SUITES = {"libero_goal", "libero_object", "libero_spatial"}


def inspect_training_sources(support_dir, retriever_path, pretrained_model_path=None):
    """Fail before loading models if cache sources or normalization differ."""
    support_dir = Path(support_dir)
    manifest = json.loads((support_dir / "support_manifest.json").read_text())
    if any(Path(d["path"]).name not in ID_SUITES for d in manifest["datasets"]):
        raise ValueError("Training accepts G/O/S only; held-out Long cannot be a training source")
    extraction = manifest["extraction"]
    base = Path(extraction["checkpoint"]["path"])
    if pretrained_model_path is not None and Path(pretrained_model_path).resolve() != base.resolve():
        raise ValueError("Base path differs from the backbone used to build support features")
    base_config = json.loads((base / "config.json").read_text())
    if base_config.get("architectures") != ["GR00T_N1_5"] or base_config.get("global_context_cfg"):
        raise ValueError("Rebuild support features from GR00T base, not a trained RA-VLA checkpoint")
    if Path(retriever_path).resolve() != Path(extraction["retriever"]["path"]).resolve():
        raise ValueError("Retriever differs from the one used to build support keys")
    for source in (extraction["checkpoint"], extraction["retriever"]):
        for entry in source["files"]:
            path = Path(source["path"]) / entry["name"]
            stat = path.stat()
            if stat.st_size != entry["bytes"] or stat.st_mtime_ns != entry["mtime_ns"]:
                raise ValueError(f"Cache source changed since extraction: {path}")
    digest = hashlib.sha256((support_dir / "metadata.pt").read_bytes()).hexdigest()
    if digest != extraction["metadata_sha256"]:
        raise ValueError("Support normalization metadata differs from extraction")
    return manifest, base


def validate_support_bank(manifest, memory, cache):
    """Validate the joins used for local/global context without fitting anything."""
    if manifest["schema_version"] != SCHEMA_VERSION or cache["schema_version"] != SCHEMA_VERSION:
        raise ValueError("Unsupported support bank version")
    if cache["view_keys"] != list(VIEW_KEYS) or set(memory) != set(manifest["tasks"]):
        raise ValueError("Support bank task membership or camera order differs")
    records = {r["demo_id"]: r for r in manifest["demonstrations"]}
    if set(records) != set(cache["demonstrations"]):
        raise ValueError("Global demo identities differ from manifest")
    extraction = manifest["extraction"]
    for demo_id, record in records.items():
        demo = cache["demonstrations"][demo_id]
        if any(demo[key] != value for key, value in record.items()):
            raise ValueError("Global source provenance differs from manifest")
        expected = sampled_frame_ids(record["num_frames"], extraction["global_frame_stride"], include_last=True)
        if demo["frame_ids"].tolist() != expected or demo["features"].ndim != 3:
            raise ValueError("Global frame order or feature shape differs")
        if demo["features"].shape[:2] != (len(expected), len(VIEW_KEYS)):
            raise ValueError("Global frame/view dimensions differ")
        if not torch.equal(demo["frame_progress"], frame_progress(expected, record["num_frames"])):
            raise ValueError("Global frame progress differs from original positions")
        if demo["features"].requires_grad or not torch.isfinite(demo["features"]).all():
            raise ValueError("Global descriptors must be frozen and finite")
    required = {
        "keys",
        "action",
        "pixel_values",
        "backbone_features",
        "backbone_attention_mask",
        "demo_ids",
        "dataset_ids",
        "trajectory_ids",
        "frame_ids",
        "demo_lengths",
        "frame_progress",
    }
    for task, selection in manifest["tasks"].items():
        local = memory[task]
        if not required <= local.keys() or not len(local["keys"]):
            raise ValueError("Local bank requires tensors and row-aligned provenance")
        if any(len(value) != len(local["keys"]) for value in local.values()):
            raise ValueError("Local bank row counts differ")
        expected_demo_ids = []
        for demo_id in selection["support_demo_ids"]:
            record = records[demo_id]
            frames = sampled_frame_ids(record["num_frames"], extraction["frame_stride"])
            expected_demo_ids.extend([demo_id] * len(frames))
            selected = local["demo_ids"] == demo_id
            if local["frame_ids"][selected].tolist() != frames:
                raise ValueError("Local frame order differs from source demo")
            for name, column in (
                ("dataset_id", "dataset_ids"),
                ("trajectory_id", "trajectory_ids"),
                ("num_frames", "demo_lengths"),
            ):
                if not (local[column][selected] == record[name]).all():
                    raise ValueError("Local source provenance differs from global demo")
            if not torch.equal(local["frame_progress"][selected], frame_progress(frames, record["num_frames"])):
                raise ValueError("Local frame progress differs")
        if local["demo_ids"].tolist() != expected_demo_ids:
            raise ValueError("Local demo membership/order differs from manifest")


def split_query_trajectories(manifest, validation_trajs_per_task=1, seed=0):
    """Reserve ID validation episodes, disjoint from both support and training."""
    if validation_trajs_per_task < 0:
        raise ValueError("Validation trajectory count must be nonnegative")
    rng = random.Random(seed)
    split = {"train": {}, "validation": {}}
    for task, selection in manifest["tasks"].items():
        queries = selection["query_trajectory_ids"]
        if len(queries) <= validation_trajs_per_task:
            raise ValueError(f"Not enough query trajectories for training and validation: {task}")
        validation = set(rng.sample(queries, validation_trajs_per_task))
        split["train"][task] = [t for t in queries if t not in validation]
        split["validation"][task] = [t for t in queries if t in validation]
    return split


class ManifestQueryDataset(Dataset):
    """Only query frames from explicit trajectory IDs; support demos stay out."""

    def __init__(self, datasets, manifest, trajectories):
        self.datasets = datasets
        self.frame_paths = []
        records = {r["demo_id"]: r for r in manifest["demonstrations"]}
        for task, selection in manifest["tasks"].items():
            query_ids = trajectories[task]
            support_ids = {records[i]["trajectory_id"] for i in selection["support_demo_ids"]}
            if len(query_ids) != len(set(query_ids)) or not set(query_ids) <= set(
                selection["query_trajectory_ids"]
            ):
                raise ValueError("Training/validation trajectories must come from the query partition")
            if support_ids & set(query_ids):
                raise ValueError("Support demos cannot appear among queries")
            dataset_id = selection["dataset_id"]
            dataset = datasets[dataset_id]
            for trajectory in query_ids:
                if trajectory not in dataset.task_groups[task]:
                    raise ValueError("Query trajectory belongs to a different task")
                length = int(dataset.trajectory_lengths[dataset.get_trajectory_index(trajectory)])
                self.frame_paths.extend((dataset_id, trajectory, frame) for frame in range(length))

    def __len__(self):
        return len(self.frame_paths)

    def __getitem__(self, index):
        dataset_id, trajectory, frame = self.frame_paths[index]
        dataset = self.datasets[dataset_id]
        return dataset.transforms(dataset.get_step_data(trajectory, frame))
