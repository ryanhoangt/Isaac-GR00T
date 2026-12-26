"""Validate policy-training inputs against their frozen retriever and memory."""

import json
from pathlib import Path

import torch

from gr00t.rag.memory import file_fingerprint, load_policy_memory
from gr00t.rag.history import HISTORY_INTEGRATIONS, bank_history_config, history_training_spec
from gr00t.data.visual_features import validate_memory_vision_signature


def resolve_policy_config(config):
    root = Path(config.retriever_path)
    trained_path = root / "training_config.json"
    trained = json.loads(trained_path.read_text()) if trained_path.is_file() else {}
    config.memory_path = config.memory_path or str(root / f"{config.memory_name}.pt")
    manifest_path = Path(config.memory_path).with_suffix(".json")
    manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else None
    cached = manifest.get("config", {}) if manifest else {}
    defaults = {
        "data_config": "examples.Libero.custom_data_config:LiberoDataConfig",
        "pretrained_model_path": "nvidia/GR00T-N1.5-3B",
    }
    for name, default in defaults.items():
        value = getattr(config, name) or cached.get(name) or trained.get(name) or default
        if any(source.get(name) is not None and source[name] != value for source in (trained, cached)):
            raise ValueError(f"{name} disagrees with the retriever/memory configuration")
        setattr(config, name, value)
    return manifest


def set_training_metadata(mixture, retriever_path):
    # Pickled DatasetMetadata comes from this trusted local training run.
    metadata = torch.load(Path(retriever_path) / "metadata.pt", map_location="cpu", weights_only=False)
    mixture.merged_metadata = metadata
    for dataset in mixture.datasets:
        dataset.set_transforms_metadata(metadata[dataset.tag])


def resolve_training_history(config, manifest):
    """Bind opt-in policy history to the frozen retriever and training banks."""
    root = Path(config.retriever_path)
    model_path = root / "config.json"
    model = json.loads(model_path.read_text()) if model_path.is_file() else {}
    integration = getattr(config, "history_integration", None)
    if integration is None and getattr(config, "resume_from_checkpoint", None):
        saved = json.loads((Path(config.resume_from_checkpoint) / "config.json").read_text())
        integration = saved.get("ravla_history_integration", "concat")
    integration = integration or "concat"
    if integration not in HISTORY_INTEGRATIONS:
        raise ValueError(f"history_integration must be one of {HISTORY_INTEGRATIONS}")
    if model.get("history_config") is None:
        if integration != "concat":
            raise ValueError("History integration requires a history-conditioned retriever")
        if getattr(config, "history_caches", None) is not None or (manifest or {}).get("history") is not None:
            raise ValueError("History inputs/banks require a history-conditioned retriever")
        return None
    trained = json.loads((root / "history_training.json").read_text())
    caches = getattr(config, "history_caches", None)
    if caches is None:
        caches = [item["path"] for item in trained["caches"]]
    bank_history_config(root, caches, dataset_count=len(config.dataset_paths))
    actual = history_training_spec(caches, trained["config"], dataset_count=len(config.dataset_paths))
    if actual != trained:
        raise ValueError("Policy training must use the retriever's original training history caches")
    cached = (manifest or {}).get("history")
    if cached is None or cached != actual:
        raise ValueError("Training bank history configuration/cache provenance differs from retriever")
    if getattr(config, "mask_padding", None) is False:
        raise ValueError("History policy requires padding masks")
    if getattr(config, "cache_video", False):
        raise ValueError("History training uses bounded video decoding; omit cache_video")
    config.mask_padding = True
    config.history_caches = [item["path"] for item in actual["caches"]]
    config.history_integration = integration
    return actual


def load_training_memory(config, mixture, device):
    path = Path(config.memory_path)
    manifest_path = path.with_suffix(".json")
    manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else None
    canonical = mixture.memory_key_type == "canonical_task"
    strict = canonical or getattr(mixture, "policy_sampling", False)
    if strict and manifest is None:
        raise ValueError("Policy memory requires its builder manifest")
    if manifest is not None:
        if manifest.get("status") != "complete":
            raise ValueError("Memory build is not complete")
        plan = manifest["plan"]
        if plan["key_type"] != mixture.memory_key_type:
            raise ValueError("Dataset and memory use different key types")
        if plan["is_smoke_sample"] and not getattr(config, "allow_smoke_memory", False):
            raise ValueError("Use a full memory build for policy training, not a capped smoke sample")
        if getattr(config, "allow_smoke_memory", False) and not 0 < (config.max_steps or 0) <= 10:
            raise ValueError("Smoke memory requires an explicit max_steps <= 10")
        if path.stat().st_size != manifest["output"]["bytes"]:
            raise ValueError("Memory file size disagrees with manifest")
        for source in manifest["retriever"]:
            # Match by filename/hash so copying the run to another VM remains valid.
            local = Path(config.retriever_path) / Path(source["path"]).name
            if file_fingerprint(local)["sha256"] != source["sha256"]:
                raise ValueError(f"Memory was built with different retriever/normalization: {local}")
        if strict:
            source_metadata = [
                {Path(item["path"]).name: item["sha256"] for item in report["metadata"]}
                for report in plan["datasets"]
            ]
            for dataset in mixture.datasets:
                root = Path(dataset.dataset_path) / "meta"
                actual = {
                    name: file_fingerprint(root / name)["sha256"]
                    for name in ("info.json", "episodes.jsonl", "tasks.jsonl", "modality.json")
                }
                if actual not in source_metadata:
                    raise ValueError("Training dataset metadata differs from the memory source")
        if getattr(config, "history_caches", None) is not None:
            history = resolve_training_history(config, manifest)
            for dataset in mixture.datasets:
                if dataset.memory_config != history["config"]:
                    raise ValueError("Policy dataset history configuration differs from retriever")
                validate_memory_vision_signature(
                    dataset.memory_encoder_signature,
                    history["encoder"],
                    mismatch_context="Policy dataset cache encoder differs",
                )
    offload_features = getattr(config, "offload_bank_features", False)
    memory = load_policy_memory(path, device, offload_features=offload_features)
    expected = mixture.required_memory_keys
    missing, extra = expected - memory.keys(), memory.keys() - expected
    if missing or (strict and extra):
        raise ValueError(f"Memory task coverage mismatch: missing={sorted(missing)}, extra={sorted(extra)}")
    for key in expected:
        bank = memory[key]
        count = len(bank["keys"])
        if count < config.k:
            raise ValueError(f"{key}: fewer than k={config.k} candidates")
        if any(
            len(bank[name]) != count
            for name in ("action", "pixel_values", "backbone_features", "backbone_attention_mask")
        ):
            raise ValueError(f"{key}: candidate tensor counts disagree")
        if bank["action"].shape[1:] != (16, 32):
            raise ValueError(f"{key}: expected action chunks [N,16,32]")
        if bank["backbone_features"].shape[:2] != bank["backbone_attention_mask"].shape:
            raise ValueError(f"{key}: backbone features/masks disagree")
        if canonical and ("action_mask" not in bank or bank["action_mask"].shape != bank["action"].shape):
            raise ValueError(f"{key}: missing or invalid action masks")
        if manifest and count != manifest["candidate_counts"][key]:
            raise ValueError(f"{key}: candidate count differs from manifest")
    report = {
        "backbone_features_device": "cpu" if offload_features else str(device),
        "memory_path": str(path.resolve()),
        "key_type": mixture.memory_key_type,
        "banks": len(memory),
        "candidates": sum(len(bank["keys"]) for bank in memory.values()),
        "k": config.k,
        "manifest": file_fingerprint(manifest_path) if manifest else None,
        "task_maps": [file_fingerprint(path) if path else None for path in mixture.memory_task_map_paths],
    }
    return memory, report
