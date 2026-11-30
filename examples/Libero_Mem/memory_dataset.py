"""Complete LIBERO episodes paired with the same FrameSamp memory as RoboMME."""

from collections import OrderedDict
import json

import numpy as np

from examples.Libero_Mem.feature_cache import SOURCE_FORMAT, file_sha256, read_vectors, source_inventory
from examples.Libero_Mem.memory_data_config import LiberoMemMemoryDataConfig, LiberoMemMemoryTransform
from gr00t.data.memory_dataset import CachedVisualMemoryDataset
from gr00t.rag.video_dataset import BoundedLeRobotVideoDataset


class LiberoMemMemoryDataset(CachedVisualMemoryDataset, BoundedLeRobotVideoDataset):
    data_config_type = LiberoMemMemoryDataConfig
    memory_transform_type = LiberoMemMemoryTransform

    def __init__(self, dataset_path, *args, video_cache_size=2, memory_episode_indices=None, **kwargs):
        _, _, _, jobs = source_inventory(dataset_path, episode_indices=memory_episode_indices)
        self._memory_jobs = {job["source_episode_index"]: job for job in jobs}
        self.dataset_kind = jobs[0]["dataset_kind"]
        super().__init__(
            dataset_path,
            *args,
            cache_size=video_cache_size,
            memory_episode_indices=memory_episode_indices,
            **kwargs,
        )

    def _validate_execution_episode(self, trajectory_id, length, records):
        if self._cache_manifest.get("source_format") != SOURCE_FORMAT:
            raise ValueError("Expected a LIBERO video feature cache")
        if not hasattr(self, "_cache_by_key"):
            self._cache_by_key = {record["source"]["episode_key"]: record for record in records.values()}
            if len(self._cache_by_key) != len(records):
                raise ValueError("Duplicate stable episode keys in cache")
        job = self._memory_jobs[trajectory_id]
        if job["source_length"] != length:
            raise ValueError("Trajectory length differs from cache inventory")
        _, vectors, instruction = read_vectors(job)
        record = self._cache_by_key.get(job["episode_key"])
        if record is None:
            raise ValueError(f"Missing cached episode: {job['episode_key']}")
        source_id = record["source_episode_index"]
        provenance = record["source"]
        expected = {
            "episode_key": job["episode_key"],
            "dataset_kind": self.dataset_kind,
            "frames": length,
            "instruction": instruction,
            "vectors_sha256": vectors,
            "video_sha256": file_sha256(job["video"]),
        }
        if job["mapping"]:
            expected["initial_state_sha256"] = job["mapping"]["initial_state_sha256"]
        if any(provenance.get(key) != value for key, value in expected.items()):
            raise ValueError("Training episode vectors/video/identity differ from cache")
        if (
            record["encoder_sha256"] != self.memory_encoder_sha256
            or record["feature_spec"] != self._cache_manifest["feature_spec"]
            or record["storage_dtype"] != self._cache_manifest["feature_spec"]["storage_dtype"]
            or record["shape"] != [length, 16, self.memory_config["memory_feature"]["img"]["input_dim"]]
            or json.loads((self.memory_cache / f"episode_{source_id:06d}/record.json").read_text()) != record
        ):
            raise ValueError("Cache episode record differs from manifest/settings")
        return source_id, np.arange(length, dtype=np.int64)

    def close(self):
        super().close()
        self._video_cache.clear()

    def __getstate__(self):
        state = super().__getstate__()
        state["_video_cache"] = OrderedDict()
        return state
