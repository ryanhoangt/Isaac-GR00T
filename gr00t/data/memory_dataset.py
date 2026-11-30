"""GR00T training samples paired with causal, full-episode visual memory.

This opt-in LeRobotSingleDataset subclass also works in LeRobotMixtureDataset:
memory is attached in get_step_data, which the mixture loader calls directly.
No new training samples or normalization statistics are created from the cache.
"""

from collections import OrderedDict
from collections.abc import Mapping
import copy
import json
from numbers import Integral
import os
from pathlib import Path

from gr00t.data.memory_cache import CACHE_VERSION, json_fingerprint, load_cached_episode
from gr00t.data.memory_config import (
    DEFAULT_MEMORY_CONFIG,
    load_memory_config,
    prepare_frame_sampling,
    validate_memory_config,
)
from gr00t.data.dataset import LeRobotSingleDataset


class CachedVisualMemoryDataset(LeRobotSingleDataset):
    data_config_type = None
    memory_transform_type = None

    def __init__(
        self,
        dataset_path,
        modality_configs=None,
        embodiment_tag="new_embodiment",
        video_backend="torchcodec",
        video_backend_kwargs=None,
        transforms=None,
        *,
        memory_cache,
        memory_config=DEFAULT_MEMORY_CONFIG,
        max_open_episodes=8,
        memory_episode_indices=None,
        **dataset_kwargs,
    ):
        if (
            isinstance(max_open_episodes, bool)
            or not isinstance(max_open_episodes, Integral)
            or max_open_episodes < 1
        ):
            raise ValueError("max_open_episodes must be a positive integer")
        self.memory_config = (
            copy.deepcopy(validate_memory_config(memory_config))
            if isinstance(memory_config, Mapping)
            else load_memory_config(memory_config)
        )
        self.memory_cache = Path(memory_cache).expanduser().resolve(strict=True)
        self.max_open_episodes = max_open_episodes
        self._feature_maps = OrderedDict()
        self._verified_files = {}
        self._owner_pid = os.getpid()
        config = self.data_config_type()
        if transforms is None:
            transforms = config.transform()
        if not transforms.transforms or not isinstance(transforms.transforms[-1], self.memory_transform_type):
            raise ValueError("Use memory data-config transforms to preserve memory fields")
        super().__init__(
            dataset_path=dataset_path,
            modality_configs=modality_configs if modality_configs is not None else config.modality_config(),
            embodiment_tag=embodiment_tag,
            video_backend=video_backend,
            video_backend_kwargs=video_backend_kwargs,
            **dataset_kwargs,
            transforms=transforms,
        )
        self._cache_manifest = json.loads((self.memory_cache / "manifest.json").read_text())
        manifest = self._cache_manifest
        if manifest.get("status") != "complete" or manifest.get("cache_version") != CACHE_VERSION:
            raise ValueError("Expected a complete visual-feature cache with the supported version")
        if manifest.get("encoder_sha256") != json_fingerprint(manifest["encoder"]):
            raise ValueError("Cache encoder fingerprint is inconsistent")
        self.memory_encoder_sha256 = manifest["encoder_sha256"]
        self.memory_encoder_signature = copy.deepcopy(manifest["encoder"])
        spec = manifest["feature_spec"]
        expected = {
            "camera": "image",
            "num_views": 1,
            "token_per_image": 16,
            "image_dim": self.memory_config["memory_feature"]["img"]["input_dim"],
            "pool_type": self.memory_config["pool_type"],
        }
        if any(spec.get(key) != value for key, value in expected.items()):
            raise ValueError("Memory config and cached visual feature settings differ")
        if any(manifest["encoder"].get(key) != spec[key] for key in ("pool_type", "image_dim", "token_per_image")):
            raise ValueError("Cache encoder and visual feature settings are inconsistent")
        if spec.get("storage_dtype") not in ("float16", "float32"):
            raise ValueError("Unsupported cached feature dtype")
        if float(self.lerobot_info_meta["fps"]) != float(manifest["source_fps"]):
            raise ValueError("Training dataset and cache source FPS differ")
        manifest_records = manifest["episodes"]
        records = {record["source_episode_index"]: record for record in manifest_records}
        if len(records) != len(manifest_records):
            raise ValueError("Duplicate source episode IDs in cache manifest")
        self._episode_bindings = {}
        self._cache_records = {}
        selected = set(map(int, self.trajectory_ids))
        if memory_episode_indices is not None:
            requested = list(memory_episode_indices)
            if (
                not requested
                or any(isinstance(i, bool) or not isinstance(i, Integral) for i in requested)
                or len(set(requested)) != len(requested)
                or set(requested) - selected
            ):
                raise ValueError("memory_episode_indices must select distinct existing episodes")
            selected = set(requested)
        seen_source_ids = set()
        for trajectory_id, length in zip(self.trajectory_ids, self.trajectory_lengths):
            if int(trajectory_id) not in selected:
                continue
            source_id, source_frames = self._validate_execution_episode(int(trajectory_id), int(length), records)
            if source_id in seen_source_ids:
                raise ValueError("A source episode appears more than once in the training dataset")
            seen_source_ids.add(source_id)
            self._episode_bindings[int(trajectory_id)] = (source_id, source_frames)
            self._cache_records[source_id] = records[source_id]

    def _validate_execution_episode(self, trajectory_id, length, records):
        raise NotImplementedError("Provide a source-specific episode binding")

    def _load_cached_episode(self, *args, **kwargs):
        return load_cached_episode(*args, **kwargs)

    def _close_maps(self):
        for features in self._feature_maps.values():
            features._mmap.close()
        self._feature_maps.clear()

    def close(self):
        """Release this process's open memmaps; other DataLoader workers own theirs."""
        self._close_maps()
        self._verified_files.clear()

    def __getstate__(self):
        # A spawned worker must reopen files instead of serializing array payloads.
        state = self.__dict__.copy()
        state["_feature_maps"] = OrderedDict()
        state["_verified_files"] = {}
        state["_owner_pid"] = None
        return state

    def _get_memory_features(self, source_id):
        if os.getpid() != self._owner_pid:
            self.close()
            self._owner_pid = os.getpid()
        path = self.memory_cache / f"episode_{source_id:06d}/features.npy"
        stat = path.stat()
        identity = (stat.st_size, stat.st_mtime_ns)
        if self._verified_files.get(source_id) != identity:
            previous = self._feature_maps.pop(source_id, None)
            if previous is not None:
                previous._mmap.close()
            features, record = self._load_cached_episode(self.memory_cache, source_id)
            if record != self._cache_records[source_id]:
                features._mmap.close()
                raise ValueError(f"Cache episode metadata changed after initialization: {source_id}")
            self._verified_files[source_id] = identity
            self._feature_maps[source_id] = features
        elif source_id not in self._feature_maps:
            features, record = self._load_cached_episode(self.memory_cache, source_id, verify_checksum=False)
            if record != self._cache_records[source_id]:
                features._mmap.close()
                raise ValueError(f"Cache episode metadata changed after initialization: {source_id}")
            self._feature_maps[source_id] = features
        self._feature_maps.move_to_end(source_id)
        while len(self._feature_maps) > self.max_open_episodes:
            _, evicted = self._feature_maps.popitem(last=False)
            evicted._mmap.close()
        return self._feature_maps[source_id]

    def get_memory_data(self, trajectory_id, base_index):
        """Read a causal prefix without decoding current images or actions.

        Bank encoders may bind only selected episodes. Ordinary training keeps
        the default full-coverage validation and unchanged sample indexing.
        """
        if int(trajectory_id) not in self._episode_bindings:
            raise ValueError("Episode is outside the selected memory bindings")
        source_id, frames = self._episode_bindings[int(trajectory_id)]
        if (
            isinstance(base_index, bool)
            or not isinstance(base_index, Integral)
            or not 0 <= base_index < len(frames)
        ):
            raise IndexError("Execution step is outside this trajectory")
        return prepare_frame_sampling(
            self._get_memory_features(source_id), int(frames[base_index]), self.memory_config
        )

    def get_step_data(self, trajectory_id, base_index):
        history = self.get_memory_data(trajectory_id, base_index)
        data = super().get_step_data(trajectory_id, base_index)
        data.update(history)
        return data
