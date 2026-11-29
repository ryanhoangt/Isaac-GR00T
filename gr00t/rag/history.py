"""Serializable bindings between history retrievers and frozen feature caches."""

import json
from pathlib import Path

from gr00t.data.memory_cache import CACHE_VERSION, file_sha256, json_fingerprint
from gr00t.data.memory_config import load_memory_config
from gr00t.data.visual_features import validate_memory_vision_signature


def history_training_spec(cache_paths, memory_config, *, dataset_count):
    """Validate cache geometry/encoder agreement; datasets validate episode contents.

    Fingerprint complete manifests rather than only cache paths. This is also
    used by the fold launcher so a planned recipe cannot silently change caches.
    """
    if cache_paths is None:
        return None
    if len(cache_paths) != dataset_count or not cache_paths:
        raise ValueError("Supply one history cache per dataset, in dataset-path order")
    config = load_memory_config(memory_config)
    caches = []
    signature = None
    for value in cache_paths:
        path = Path(value).expanduser().resolve(strict=True)
        manifest_path = path / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        encoder = manifest["encoder"]
        spec = manifest["feature_spec"]
        expected = {
            "camera": "image",
            "num_views": 1,
            "image_dim": config["memory_feature"]["img"]["input_dim"],
            "token_per_image": 16,
            "pool_type": config["pool_type"],
        }
        if (
            manifest.get("status") != "complete"
            or manifest.get("cache_version") != CACHE_VERSION
            or manifest.get("encoder_sha256") != json_fingerprint(encoder)
            or any(spec.get(key) != value for key, value in expected.items())
            or spec.get("storage_dtype") not in ("float16", "float32")
        ):
            raise ValueError("Expected complete compatible history feature caches")
        if signature is not None:
            validate_memory_vision_signature(encoder, signature, mismatch_context="History caches disagree")
        signature = encoder
        caches.append({"path": str(path), "manifest_sha256": file_sha256(manifest_path)})
    return {"mode": "framesamp_concat_v1", "config": config, "caches": caches, "encoder": signature}
