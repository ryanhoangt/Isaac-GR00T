"""Serializable bindings between history retrievers and frozen feature caches."""

import json
import copy
from collections.abc import Mapping
from pathlib import Path

from gr00t.data.memory_cache import CACHE_VERSION, file_sha256, json_fingerprint
from gr00t.data.memory_config import load_memory_config, validate_memory_config
from gr00t.data.visual_features import validate_memory_vision_signature


HISTORY_INTEGRATIONS = ("concat", "modulation", "staged")


def staged_cross_attention_split(dit_config):
    """Keep all pretrained blocks; split the cross-attention blocks equally."""
    layers = dit_config.get("num_layers", 12)
    if not dit_config.get("interleave_self_attention", False) or layers < 4 or layers % 4:
        raise ValueError("Staged history requires interleaved attention and num_layers divisible by 4")
    return layers // 4


def policy_history_spec(config, integration="concat", *, inner_dim=None):
    """Policy fusion is independent of retriever/cache history geometry."""
    if integration not in HISTORY_INTEGRATIONS:
        raise ValueError(f"history_integration must be one of {HISTORY_INTEGRATIONS}")
    if config is None:
        if integration != "concat":
            raise ValueError("History integration requires a history-conditioned retriever")
        return None
    validate_memory_config(config)
    if integration == "concat":
        return {"mode": "framesamp_context_concat_v1", "config": copy.deepcopy(config)}
    if integration == "staged":
        return {
            "mode": "framesamp_context_staged_v1",
            "config": copy.deepcopy(config),
            "routing": {
                "first_half_cross_attention": "current_and_history",
                "second_half_cross_attention": "current_and_retrieved",
            },
        }
    from gr00t.model.action_head.memory import validate_memory_config as validate_fusion

    fusion = copy.deepcopy(config)
    fusion["integration_type"] = "modulation"
    fusion = validate_fusion(fusion, inner_dim or fusion["memory_token_dim"])
    return {"mode": "framesamp_modulation_v1", "config": copy.deepcopy(config), "fusion_config": fusion}


def history_training_spec(cache_paths, memory_config, *, dataset_count):
    """Validate cache geometry/encoder agreement; datasets validate episode contents.

    Fingerprint complete manifests rather than only cache paths. This is also
    used by the fold launcher so a planned recipe cannot silently change caches.
    """
    if cache_paths is None:
        return None
    if len(cache_paths) != dataset_count or not cache_paths:
        raise ValueError("Supply one history cache per dataset, in dataset-path order")
    config = (
        copy.deepcopy(validate_memory_config(memory_config))
        if isinstance(memory_config, Mapping)
        else load_memory_config(memory_config)
    )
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


def bank_history_config(retriever_path, cache_paths, *, dataset_count):
    """Read history geometry from weights' config, never from a mutable YAML path."""
    root = Path(retriever_path)
    model_path = root / "config.json"
    model = json.loads(model_path.read_text()) if model_path.is_file() else {}
    config = model.get("history_config")
    if config is None:
        if cache_paths is not None:
            raise ValueError("Current-only retriever cannot build history keys")
        return None
    validate_memory_config(config)
    if cache_paths is None or len(cache_paths) != dataset_count:
        raise ValueError("History checkpoint requires one history cache per bank dataset")
    trained = json.loads((root / "history_training.json").read_text())
    if trained["config"] != config or trained["mode"] != "framesamp_concat_v1":
        raise ValueError("Checkpoint and trained history configuration differ")
    return trained


def serving_history_spec(checkpoint_path, retriever_path, memory_path):
    """Bind online geometry/encoder/storage to both trained streams and bank keys."""
    checkpoint, root = Path(checkpoint_path), Path(retriever_path)
    saved = json.loads((checkpoint / "config.json").read_text())
    retriever = json.loads((root / "config.json").read_text())
    bank = json.loads(Path(memory_path).with_suffix(".json").read_text())
    config = saved.get("ravla_history_config")
    if config is None:
        if retriever.get("history_config") is not None or bank.get("history") is not None:
            raise ValueError("Current-only policy cannot serve history-conditioned retrieval keys")
        return None
    validate_memory_config(config)
    trained = json.loads((root / "history_training.json").read_text())
    policy = json.loads((checkpoint.parent / "history_training.json").read_text())
    protocol = json.loads((checkpoint.parent / "policy_protocol.json").read_text())
    keys = bank.get("history", {})
    integration = saved.get("ravla_history_integration", "concat")
    expected_policy = policy_history_spec(config, integration)
    if (
        integration == "modulation"
        and saved.get("ravla_history_fusion_config") != expected_policy["fusion_config"]
    ):
        raise ValueError("Checkpoint policy fusion configuration differs")
    if (
        trained != policy
        or config != trained["config"]
        or config != retriever.get("history_config")
        or keys.get("mode") != trained["mode"]
        or keys.get("config") != config
        or protocol.get("history_policy") != expected_policy
    ):
        raise ValueError("Policy, retriever and support-key history configurations differ")
    validate_memory_vision_signature(
        keys["encoder"], trained["encoder"], mismatch_context="Support-key and policy history encoders differ"
    )
    dtypes = set()
    for cache in [*trained["caches"], *keys["caches"]]:
        path = Path(cache["path"]) / "manifest.json"
        if file_sha256(path) != cache["manifest_sha256"]:
            raise ValueError("History cache manifest changed since training/bank construction")
        manifest = json.loads(path.read_text())
        if manifest.get("status") != "complete":
            raise ValueError("Expected complete source history cache")
        validate_memory_vision_signature(
            manifest["encoder"], trained["encoder"], mismatch_context="History cache encoder differs"
        )
        dtypes.add(manifest["feature_spec"]["storage_dtype"])
    if len(dtypes) != 1 or not dtypes.issubset({"float16", "float32"}):
        raise ValueError("Training/support history storage dtypes must match")
    return {
        **trained,
        "storage_dtype": dtypes.pop(),
        **({"policy_history": expected_policy} if integration != "concat" else {}),
    }


def history_rpc_contract(spec):
    return {
        "protocol": "ravla_framesamp_online_v1",
        "config": spec["config"],
        "encoder_sha256": json_fingerprint(spec["encoder"]),
        "storage_dtype": spec["storage_dtype"],
        "encoder_batch_size": 1,
        **({"policy_history": spec["policy_history"]} if "policy_history" in spec else {}),
    }
