"""RoboMME execution rows bound to the shared cached visual-memory dataset."""

import hashlib
import json
import numpy as np
import pandas as pd

from examples.RoboMME.feature_cache import load_cached_episode
from examples.RoboMME.memory_data_config import RoboMMEMemoryDataConfig, RoboMMEMemoryTransform
from gr00t.data.memory_dataset import CachedVisualMemoryDataset


class RoboMMEMemoryDataset(CachedVisualMemoryDataset):
    data_config_type = RoboMMEMemoryDataConfig
    memory_transform_type = RoboMMEMemoryTransform

    def _load_cached_episode(self, *args, **kwargs):
        return load_cached_episode(*args, **kwargs)

    def _validate_execution_episode(self, trajectory_id, length, records):
        path = self.dataset_path / self.data_path_pattern.format(
            episode_chunk=self.get_episode_chunk(trajectory_id),
            episode_index=trajectory_id,
        )
        columns = [
            "episode_index",
            "frame_index",
            "source_episode_index",
            "source_frame_index",
            "source_exec_start_idx",
            "is_demo",
            "state",
            "actions",
        ]
        data = pd.read_parquet(path, columns=columns, engine="pyarrow", use_threads=False)
        if len(data) != length or not (data["episode_index"] == trajectory_id).all():
            raise ValueError(f"Invalid converted episode identity/length: {path}")
        if not np.array_equal(data["frame_index"], np.arange(length)):
            raise ValueError(f"Converted frame indices must be contiguous: {path}")
        for name in ("source_episode_index", "source_frame_index", "source_exec_start_idx"):
            if data[name].dtype.kind not in "iu":
                raise ValueError(f"{name} must contain integer indices: {path}")
        source_ids = data["source_episode_index"].unique()
        if len(source_ids) != 1:
            raise ValueError(f"Converted episode contains multiple source episode IDs: {path}")
        source_id = int(source_ids[0])
        if source_id not in records:
            raise ValueError(f"Missing cached source episode {source_id} for {path}")
        record = records[source_id]
        episode_record_path = self.memory_cache / f"episode_{source_id:06d}/record.json"
        if json.loads(episode_record_path.read_text()) != record:
            raise ValueError(f"Cache episode record differs from manifest: {source_id}")
        provenance = record["source"]
        shape = [provenance["frames"], 16, self.memory_config["memory_feature"]["img"]["input_dim"]]
        if (
            record["shape"] != shape
            or record["encoder_sha256"] != self.memory_encoder_sha256
            or record["feature_spec"] != self._cache_manifest["feature_spec"]
            or record["storage_dtype"] != self._cache_manifest["feature_spec"]["storage_dtype"]
            or provenance["source_episode_index"] != source_id
        ):
            raise ValueError(f"Inconsistent cached source episode metadata: {source_id}")
        start = provenance["exec_start_idx"]
        source_frames = data["source_frame_index"].to_numpy(dtype=np.int64, copy=True)
        if (
            start < 0
            or not np.array_equal(source_frames, np.arange(start, provenance["frames"]))
            or length != provenance["execution_frames"]
            or not (data["source_exec_start_idx"] == start).all()
        ):
            raise ValueError(f"Converted execution rows do not match the full cached execution suffix: {path}")
        if not pd.api.types.is_bool_dtype(data["is_demo"]) or data["is_demo"].any():
            raise ValueError(f"Training samples must contain only execution rows: {path}")
        for name in ("state", "actions"):
            vectors = np.stack(data[name]).astype("<f4")
            if vectors.shape != (length, 8) or not np.isfinite(vectors).all():
                raise ValueError(f"Expected finite [execution_frames,8] {name}: {path}")
            if hashlib.sha256(vectors.tobytes()).hexdigest() != provenance["execution_vectors_sha256"][name]:
                raise ValueError(f"Execution {name} differ from the cached source: {path}")
        return source_id, source_frames
