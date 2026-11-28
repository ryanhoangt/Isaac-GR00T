"""Episode-wise, resumable visual memory cache for original RoboMME LeRobot v2.

Source rows keep their original episode/frame indices. Conditioning-video rows
are inputs, never training labels. The cache has no trainable transformations,
normalization statistics, subgoal/oracle annotations or cross-episode context.
"""

from collections.abc import Mapping
import copy
import hashlib
from numbers import Integral
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from examples.RoboMME.memory_config import load_memory_config, validate_memory_config
from scripts.convert_robomme_lerobot import decode_image, load_source


from gr00t.data.memory_cache import (
    CACHE_VERSION,
    file_sha256,
    json_fingerprint as json_fingerprint,
    write_json_atomic as write_json_atomic,
    load_cached_episode as load_cached_episode,
    build_feature_cache as _build_feature_cache,
)

DEFAULT_CACHE_CONFIG = Path(__file__).parent / "config/cache_visual_features.yaml"


def load_cache_config(path=DEFAULT_CACHE_CONFIG):
    config = yaml.safe_load(Path(path).read_text())
    return validate_cache_config(config)


def validate_cache_config(config):
    fields = {
        "source",
        "model_path",
        "output",
        "memory_config",
        "batch_size",
        "device",
        "compute_dtype",
        "storage_dtype",
        "attention_implementation",
        "verify",
    }
    if not isinstance(config, Mapping) or set(config) != fields:
        raise ValueError(f"Cache YAML must contain exactly {sorted(fields)}")
    for name in ("source", "model_path", "output", "memory_config", "device"):
        if not isinstance(config[name], str) or not config[name].strip():
            raise ValueError(f"{name} must be a nonempty string")
    if (
        isinstance(config["batch_size"], bool)
        or not isinstance(config["batch_size"], Integral)
        or config["batch_size"] < 1
    ):
        raise ValueError("batch_size must be a positive integer")
    if config["compute_dtype"] not in ("float32", "float16", "bfloat16"):
        raise ValueError("Unsupported compute_dtype")
    if config["storage_dtype"] not in ("float16", "float32"):
        raise ValueError("storage_dtype must be float16 or float32 (NumPy has no native bfloat16)")
    if config["attention_implementation"] not in ("eager", "sdpa", "flash_attention_2"):
        raise ValueError("Unsupported attention_implementation")
    if not isinstance(config["verify"], bool):
        raise ValueError("verify must be boolean")
    return config


def cache_plan(source, memory_config, *, episode_indices=None, storage_dtype="float16"):
    """Metadata-only dry run: no model import, image decoding or writes."""
    if storage_dtype not in ("float16", "float32"):
        raise ValueError("storage_dtype must be float16 or float32")
    source, info, _, jobs = load_source(source, episode_indices)
    config = (
        copy.deepcopy(validate_memory_config(memory_config))
        if isinstance(memory_config, Mapping)
        else load_memory_config(memory_config)
    )
    feature_spec = {
        "camera": "image",
        "num_views": 1,
        "token_per_image": config["token_per_image"],
        "image_dim": config["memory_feature"]["img"]["input_dim"],
        "pool_type": config["pool_type"],
        "storage_dtype": storage_dtype,
    }
    total_frames = sum(job["source_length"] for job in jobs)
    return {
        "cache_version": CACHE_VERSION,
        "source": str(source),
        "source_metadata_sha256": {
            name: file_sha256(source / "meta" / name) for name in ("info.json", "episodes.jsonl", "tasks.jsonl")
        },
        "source_fps": info["fps"],
        "memory_config": config,
        "feature_spec": feature_spec,
        "source_episodes": jobs,
        "total_frames": total_frames,
        "feature_bytes": total_frames * 16 * feature_spec["image_dim"] * np.dtype(storage_dtype).itemsize,
    }


def _read_episode(job):
    path = Path(job["parquet"])
    data = pd.read_parquet(
        path,
        columns=["image", "episode_index", "frame_index", "is_demo", "exec_start_idx", "state", "actions"],
        engine="pyarrow",
        use_threads=False,
    )
    length = job["source_length"]
    if len(data) != length or not (data["episode_index"] == job["source_episode_index"]).all():
        raise ValueError(f"Wrong source episode identity/length: {path}")
    if not np.array_equal(data["frame_index"], np.arange(length)):
        raise ValueError(f"Non-contiguous source frame indices: {path}")
    if not pd.api.types.is_bool_dtype(data["is_demo"]):
        raise ValueError(f"is_demo must be boolean: {path}")
    flags = data["is_demo"].to_numpy()
    execution = np.flatnonzero(~flags)
    if not len(execution):
        raise ValueError(f"No execution frames: {path}")
    start = int(execution[0])
    if flags[start:].any() or not (data["exec_start_idx"] == start).all():
        raise ValueError(f"Invalid demo prefix or exec_start_idx: {path}")
    vector_hashes = {}
    for key in ("state", "actions"):
        vectors = np.stack(data[key]).astype("<f4")
        if vectors.shape != (length, 8) or not np.isfinite(vectors).all():
            raise ValueError(f"Expected finite [frames,8] {key}: {path}")
        vector_hashes[key] = hashlib.sha256(vectors[start:].tobytes()).hexdigest()
    # Embedded image bytes are covered by the parquet hash. Also bind any local
    # image assets referenced through paths, so changing a PNG invalidates resume.
    assets = {}
    for value in data["image"]:
        if isinstance(value, dict):
            value = None if value.get("bytes") is not None else value.get("path")
        if isinstance(value, str):
            if "://" in value:
                raise ValueError("Only local image assets are supported")
            candidate = Path(value)
            candidates = (
                [candidate]
                if candidate.is_absolute()
                else [Path(job["source"]) / candidate, path.parent / candidate]
            )
            asset = next((p.resolve() for p in candidates if p.is_file()), None)
            if asset is None:
                raise FileNotFoundError(value)
            if str(asset) not in assets:
                assets[str(asset)] = file_sha256(asset)
    provenance = {
        "source_episode_index": job["source_episode_index"],
        "frames": length,
        "exec_start_idx": start,
        "demo_frames": start,
        "execution_frames": length - start,
        "source_parquet_sha256": file_sha256(path),
        "local_image_sha256": assets,
        "execution_vectors_sha256": vector_hashes,
    }
    return data, provenance


def _decode_batch(data, job, start, end):
    frames = []
    for index in range(start, end):
        image = decode_image(data["image"].iloc[index], Path(job["source"]), Path(job["parquet"]))
        if list(image.shape) != job["shapes"]["image"]:
            raise ValueError(f"Wrong image shape at source frame {index}: {job['parquet']}")
        frames.append(image)
    return np.stack(frames)


def build_feature_cache(plan, output, encoder, *, batch_size=16, resume=False, verify=True, run_config=None):
    return _build_feature_cache(
        plan,
        output,
        encoder,
        plan_factory=cache_plan,
        read_episode=_read_episode,
        decode_batch=_decode_batch,
        batch_size=batch_size,
        resume=resume,
        verify=verify,
        run_config=run_config,
    )
