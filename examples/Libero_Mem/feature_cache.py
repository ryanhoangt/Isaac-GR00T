"""Video-backed visual memory cache for LIBERO-Mem and auxiliary LIBERO."""

from collections.abc import Mapping
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from examples.RoboMME.memory_config import DEFAULT_MEMORY_CONFIG, load_memory_config, validate_memory_config
from examples.Libero_Mem.tasks import TASK_BY_NAME
from gr00t.data.memory_cache import (
    CACHE_VERSION,
    file_sha256,
    json_fingerprint,
    load_cached_episode as load_cached_episode,
    build_feature_cache as build_shared_cache,
)


SOURCE_FORMAT = "libero_video_v21"


def _json_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def file_identity(path):
    stat = Path(path).stat()
    return [stat.st_size, stat.st_mtime_ns]


def validate_source(job):
    for field in ("parquet", "video"):
        if file_identity(job[field]) != job[f"{field}_identity"]:
            raise ValueError(f"Source {field} changed: {job[field]}")


def source_inventory(source, episode_indices=None):
    source = Path(source).expanduser().resolve(strict=True)
    info = json.loads((source / "meta/info.json").read_text())
    if info["codebase_version"] != "v2.1" or info["fps"] != 20:
        raise ValueError("Expected LIBERO LeRobot v2.1 at 20 FPS")
    for key, size in (("observation.state", 8), ("action", 7)):
        if info["features"][key]["shape"] != [size] or info["features"][key]["dtype"] != "float32":
            raise ValueError(f"Wrong LIBERO feature schema: {key}")
    modality = json.loads((source / "meta/modality.json").read_text())
    video_key = modality["video"]["image"]["original_key"]
    feature = info["features"][video_key]
    if feature["dtype"] != "video" or feature["shape"] != [256, 256, 3]:
        raise ValueError("Expected a 256x256 RGB front-view video")
    tasks = _json_lines(source / "meta/tasks.jsonl")
    instructions = {row["task_index"]: row["task"] for row in tasks}
    episodes = _json_lines(source / "meta/episodes.jsonl")
    ids = [episode["episode_index"] for episode in episodes]
    if (
        len(instructions) != len(tasks)
        or len(tasks) != info["total_tasks"]
        or len(set(ids)) != len(ids)
        or len(episodes) != info["total_episodes"]
        or sum(episode["length"] for episode in episodes) != info["total_frames"]
    ):
        raise ValueError("Dataset metadata has duplicate identities or inconsistent counts")
    selected = set(ids) if episode_indices is None else set(episode_indices)
    if (
        not selected
        or selected - set(ids)
        or (episode_indices is not None and len(selected) != len(episode_indices))
        or any(type(index) is not int or index < 0 for index in selected)
    ):
        raise ValueError("episode_indices must be distinct source episode IDs")
    kind = "libero_mem" if "source_task_id" in info["features"] else "libero"
    metadata = ["info.json", "episodes.jsonl", "tasks.jsonl", "modality.json"]
    mappings = {}
    if kind == "libero_mem":
        metadata.append("episode_mapping.json")
        rows = json.loads((source / "meta/episode_mapping.json").read_text())
        rows = rows["episodes"] if isinstance(rows, dict) else rows
        mappings = {row["episode_index"]: row for row in rows}
        if len(mappings) != len(rows) or set(mappings) != set(ids):
            raise ValueError("LIBERO-Mem episode mappings disagree with inventory")
    namespace = json_fingerprint({"kind": kind, "tasks": tasks})
    jobs = []
    for episode in sorted(episodes, key=lambda row: row["episode_index"]):
        index, length = episode["episode_index"], episode["length"]
        if index not in selected:
            continue
        if type(length) is not int or length < 1:
            raise ValueError("Episode length must be positive")
        values = {"episode_index": index, "episode_chunk": index // info["chunks_size"]}
        parquet = source / info["data_path"].format(**values)
        video = source / info["video_path"].format(**values, video_key=video_key)
        mapping = mappings.get(index)
        key = mapping["source_episode_key"] if mapping else f"libero:{namespace}:{index}"
        if mapping and (
            mapping["task"] not in TASK_BY_NAME
            or mapping["source_episode_key"] != f"{mapping['task']}/{mapping['source_demo_id']}"
        ):
            raise ValueError("Invalid stable LIBERO-Mem episode identity")
        jobs.append(
            {
                "source": str(source),
                "source_episode_index": index,
                "source_length": length,
                "episode_key": key,
                "dataset_kind": kind,
                "namespace": namespace,
                "mapping": mapping,
                "instructions": instructions,
                "parquet": str(parquet),
                "video": str(video),
                "parquet_identity": file_identity(parquet),
                "video_identity": file_identity(video),
            }
        )
    return source, info, {name: file_sha256(source / "meta" / name) for name in metadata}, jobs


def cache_plan(source, memory_config=DEFAULT_MEMORY_CONFIG, *, episode_indices=None, storage_dtype="float16"):
    if storage_dtype not in ("float16", "float32"):
        raise ValueError("storage_dtype must be float16 or float32")
    source, info, hashes, jobs = source_inventory(source, episode_indices)
    config = (
        copy.deepcopy(validate_memory_config(memory_config))
        if isinstance(memory_config, Mapping)
        else load_memory_config(memory_config)
    )
    spec = {
        "camera": "image",
        "num_views": 1,
        "token_per_image": 16,
        "image_dim": config["memory_feature"]["img"]["input_dim"],
        "pool_type": config["pool_type"],
        "storage_dtype": storage_dtype,
    }
    frames = sum(job["source_length"] for job in jobs)
    return {
        "cache_version": CACHE_VERSION,
        "source_format": SOURCE_FORMAT,
        "source": str(source),
        "source_metadata_sha256": hashes,
        "source_fps": info["fps"],
        "memory_config": config,
        "feature_spec": spec,
        "source_episodes": jobs,
        "total_frames": frames,
        "feature_bytes": frames * 16 * spec["image_dim"] * np.dtype(storage_dtype).itemsize,
    }


def read_vectors(job):
    validate_source(job)
    columns = ["episode_index", "frame_index", "task_index", "observation.state", "action"]
    if job["dataset_kind"] == "libero_mem":
        columns += ["source_episode_key", "source_frame_index", "source_task_id", "source_demo_id"]
    data = pd.read_parquet(job["parquet"], columns=columns, engine="pyarrow", use_threads=False)
    integer_columns = ["episode_index", "frame_index", "task_index"]
    if job["dataset_kind"] == "libero_mem":
        integer_columns += ["source_frame_index", "source_task_id"]
    if any(data[column].dtype.kind not in "iu" for column in integer_columns):
        raise ValueError("Episode/frame/task IDs must be integer columns")
    length = job["source_length"]
    if (
        len(data) != length
        or not (data["episode_index"] == job["source_episode_index"]).all()
        or not np.array_equal(data["frame_index"], np.arange(length))
        or data["task_index"].nunique() != 1
    ):
        raise ValueError("Episode/frame/task alignment differs from metadata")
    instruction = job["instructions"].get(int(data["task_index"].iloc[0]))
    if not instruction:
        raise ValueError("Unknown instruction ID")
    hashes = {}
    for key, size in (("observation.state", 8), ("action", 7)):
        vectors = np.stack(data[key]).astype("<f4")
        if vectors.shape != (length, size) or not np.isfinite(vectors).all():
            raise ValueError(f"Invalid finite vectors: {key}")
        hashes[key] = hashlib.sha256(vectors.tobytes()).hexdigest()
    if job["dataset_kind"] == "libero_mem":
        mapping = job["mapping"]
        task = TASK_BY_NAME[mapping["task"]]
        if (
            not (data["source_episode_key"] == job["episode_key"]).all()
            or not np.array_equal(data["source_frame_index"], np.arange(length))
            or not (data["source_task_id"] == task.number).all()
            or not (data["source_demo_id"] == mapping["source_demo_id"]).all()
            or instruction != task.instruction
        ):
            raise ValueError("LIBERO-Mem source identity/frame order differs")
    validate_source(job)
    return data, hashes, instruction


class VideoEpisode:
    """Sequential bounded decoding; reopen when verification revisits earlier frames."""

    def __init__(self, job):
        self.job = job
        self.container = None
        self.position = 0

    def close(self):
        if self.container is not None:
            self.container.close()
            self.container = None

    def validate_source(self):
        validate_source(self.job)

    def read(self, start, end):
        import av

        if self.container is None or start < self.position:
            self.close()
            self.container = av.open(self.job["video"])
            stream = self.container.streams.video[0]
            stream.codec_context.thread_count = 1
            if stream.average_rate != 20 or (stream.width, stream.height) != (256, 256):
                self.close()
                raise ValueError("Wrong video FPS/resolution")
            self.frames = iter(self.container.decode(stream))
            self.position = 0
        result = []
        try:
            while self.position < end:
                frame = next(self.frames)
                if self.position >= start:
                    result.append(frame.to_ndarray(format="rgb24"))
                self.position += 1
        except StopIteration as error:
            raise ValueError("Video is shorter than the declared episode") from error
        if end == self.job["source_length"] and next(self.frames, None) is not None:
            raise ValueError("Video is longer than the declared episode")
        return np.stack(result)


def _read_episode(job):
    _, vectors, instruction = read_vectors(job)
    provenance = {
        "source_episode_index": job["source_episode_index"],
        "episode_key": job["episode_key"],
        "dataset_kind": job["dataset_kind"],
        "frames": job["source_length"],
        "instruction": instruction,
        "vectors_sha256": vectors,
        "source_parquet_sha256": file_sha256(job["parquet"]),
        "video_sha256": file_sha256(job["video"]),
    }
    if job["mapping"]:
        provenance["initial_state_sha256"] = job["mapping"]["initial_state_sha256"]
    validate_source(job)
    return VideoEpisode(job), provenance


def _decode_batch(reader, job, start, end):
    return reader.read(start, end)


def build_feature_cache(plan, output, encoder, *, batch_size=16, resume=False, verify=True, run_config=None):
    return build_shared_cache(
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
