"""Checkpoint-bound global token caches and GL-VLA inference loading."""

import hashlib
import json
import os
from pathlib import Path
import tempfile

from safetensors import safe_open
import torch

from gr00t.rag.global_context import GlobalTaskPerceiver, collate_global_demonstrations
from gr00t.rag.global_training import validate_support_bank
from gr00t.rag.support_memory import VIEW_KEYS


TOKEN_CACHE_VERSION = 1
INFERENCE_PRECISION = "fp32_head_amp_bf16"


def file_stamp(path):
    path = Path(path).resolve()
    stat = path.stat()
    return {"path": str(path), "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def checkpoint_identity(checkpoint):
    checkpoint = Path(checkpoint).resolve()
    weights = sorted(checkpoint.glob("model*.safetensors"))
    if not weights:
        raise ValueError("GL-VLA deployment requires a safetensors checkpoint")
    files = [checkpoint / "config.json", *weights]
    index = checkpoint / "model.safetensors.index.json"
    if index.exists():
        files.append(index)
    return {"files": [file_stamp(p) for p in files], "config_sha256": file_hash(checkpoint / "config.json")}


def component_state(checkpoint, prefix):
    """Read one module from single/sharded safetensors without loading the VLA."""
    checkpoint = Path(checkpoint)
    index = checkpoint / "model.safetensors.index.json"
    groups = {}
    if index.exists():
        for name, filename in json.loads(index.read_text())["weight_map"].items():
            if name.startswith(prefix):
                groups.setdefault(filename, []).append(name)
    else:
        for path in sorted(checkpoint.glob("model*.safetensors")):
            with safe_open(path, framework="pt", device="cpu") as handle:
                groups[path.name] = [name for name in handle.keys() if name.startswith(prefix)]
    state = {}
    for filename, names in groups.items():
        with safe_open(checkpoint / filename, framework="pt", device="cpu") as handle:
            for name in names:
                state[name.removeprefix(prefix)] = handle.get_tensor(name)
    if not state:
        raise ValueError(f"Checkpoint has no component {prefix}")
    return state


def support_identity(support_dir):
    root = Path(support_dir)
    return {
        "manifest_sha256": file_hash(root / "support_manifest.json"),
        "features_sha256": file_hash(root / "global_features.pt"),
        "metadata_sha256": file_hash(root / "metadata.pt"),
        "memory": file_stamp(root / "memory.pt"),
    }


def load_deployment_bank(support_dir, checkpoint, retriever_path=None):
    """Load a GOS or held-out support bank using the checkpoint's ID statistics."""
    root, checkpoint = Path(support_dir), Path(checkpoint)
    manifest = json.loads((root / "support_manifest.json").read_text())
    config = json.loads((checkpoint / "config.json").read_text())
    if not config.get("global_context_cfg"):
        raise ValueError("Checkpoint has no trained global Perceiver")
    extraction = manifest["extraction"]
    initialization = config.get("training_initialization", {})
    if initialization.get("kind") != "gr00t_base":
        raise ValueError("Expected a GL-VLA checkpoint trained from GR00T base")
    if Path(initialization["path"]).resolve() != Path(extraction["checkpoint"]["path"]).resolve():
        raise ValueError("Support features were extracted from a different base backbone")
    metadata_hash = file_hash(root / "metadata.pt")
    if metadata_hash != extraction["metadata_sha256"] or metadata_hash != file_hash(checkpoint / "metadata.pt"):
        raise ValueError("Support and policy normalization metadata differ")
    if (
        retriever_path is not None
        and Path(retriever_path).resolve() != Path(extraction["retriever"]["path"]).resolve()
    ):
        raise ValueError("Retriever differs from the support key encoder")
    for source in (extraction["checkpoint"], extraction["retriever"]):
        for entry in source["files"]:
            current = file_stamp(Path(source["path"]) / entry["name"])
            if current["bytes"] != entry["bytes"] or current["mtime_ns"] != entry["mtime_ns"]:
                raise ValueError("Support extraction source changed; rebuild its bank")
    memory = torch.load(root / "memory.pt", map_location="cpu", weights_only=True, mmap=True)
    features = torch.load(root / "global_features.pt", map_location="cpu", weights_only=True)
    validate_support_bank(manifest, memory, features)
    return manifest, memory, features


def load_global_perceiver(checkpoint, device):
    config = json.loads((Path(checkpoint) / "config.json").read_text())
    if not config.get("global_context_cfg"):
        raise ValueError("Checkpoint has no global Perceiver")
    model = GlobalTaskPerceiver(**config["global_context_cfg"]["perceiver_config"])
    model.load_state_dict(component_state(checkpoint, "action_head.global_perceiver."), strict=True)
    return model.to(device).eval().requires_grad_(False)


@torch.inference_mode()
def encode_global_tokens(perceiver, feature_cache, batch_size=1):
    if batch_size < 1:
        raise ValueError("Batch size must be positive")
    device = next(perceiver.parameters()).device
    records = list(feature_cache["demonstrations"].values())
    encoded = {}
    for start in range(0, len(records), batch_size):
        selected = records[start : start + batch_size]
        batch = {name: value.to(device) for name, value in collate_global_demonstrations(selected).items()}
        with torch.autocast(device.type, dtype=torch.bfloat16):
            tokens = perceiver(**batch).cpu()
        if not torch.isfinite(tokens).all():
            raise FloatingPointError("Non-finite global tokens")
        for record, token_set in zip(selected, tokens):
            encoded[record["demo_id"]] = {
                name: record[name] for name in ("demo_id", "dataset_id", "trajectory_id", "task", "num_frames")
            }
            encoded[record["demo_id"]]["tokens"] = token_set.clone()
    return encoded


def validate_token_cache(cache, checkpoint, support_dir, manifest):
    if cache.get("schema_version") != TOKEN_CACHE_VERSION or cache.get("kind") != "gl_vla_global_tokens":
        raise ValueError("Unsupported global token cache")
    if cache["checkpoint"] != checkpoint_identity(checkpoint):
        raise ValueError("Global token cache belongs to a different or changed checkpoint; precompute again")
    if cache["support"] != support_identity(support_dir):
        raise ValueError("Global token cache belongs to a different or changed support bank")
    if cache["precision"] != INFERENCE_PRECISION or cache["view_keys"] != list(VIEW_KEYS):
        raise ValueError("Global token cache precision or camera order differs")
    config = json.loads((Path(checkpoint) / "config.json").read_text())["global_context_cfg"]
    if cache["global_context_cfg"] != config:
        raise ValueError("Global token cache architecture differs")
    records = {r["demo_id"]: r for r in manifest["demonstrations"]}
    if set(cache["demonstrations"]) != set(records):
        raise ValueError("Global token demo IDs differ from support bank")
    shape = (config["perceiver_config"]["num_latents"], config["perceiver_config"]["dim"])
    for demo_id, record in records.items():
        encoded = cache["demonstrations"][demo_id]
        if any(encoded[name] != value for name, value in record.items()):
            raise ValueError("Global token source provenance differs")
        tokens = encoded["tokens"]
        if tokens.shape != shape or tokens.requires_grad or not torch.isfinite(tokens).all():
            raise ValueError("Global token shape or values are invalid")


def load_gl_vla_for_inference(checkpoint, device):
    """Preserve saved FP32 head weights and BF16 backbone/buffer initialization."""
    from gr00t.rag.ravla import RAVLA

    model = RAVLA.from_pretrained(str(checkpoint), torch_dtype=torch.bfloat16, device_map=device).eval()
    model.action_head.float()
    model.action_head.load_state_dict(component_state(checkpoint, "action_head."), strict=True)
    return model.requires_grad_(False)


def save_token_cache(path, cache):
    """Publish a complete cache atomically, without replacing existing output."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".pending_tokens_", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        with temporary.open("wb") as handle:
            torch.save(cache, handle)
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
