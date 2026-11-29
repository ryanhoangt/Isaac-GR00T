"""Lightweight completeness checks for local Hugging Face model checkpoints."""

import json
from pathlib import Path


def complete_checkpoint(path):
    """Require config, all weight shards, and Trainer state for checkpoint-N.

    This checks publication/completeness, not tensor contents or training quality.
    It imports no model framework and accepts pretrained snapshots without state.
    """
    root = Path(path).expanduser()
    if not (root / "config.json").is_file():
        return False
    if root.name.startswith("checkpoint-") and not (root / "trainer_state.json").is_file():
        return False
    try:
        if not isinstance(json.loads((root / "config.json").read_text()), dict):
            return False
        for index_name in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
            index = root / index_name
            if not index.is_file():
                continue
            mapping = json.loads(index.read_text()).get("weight_map")
            if not isinstance(mapping, dict) or not mapping:
                return False
            for name in mapping.values():
                if not isinstance(name, str) or not name:
                    return False
                relative = Path(name)
                if relative.is_absolute() or ".." in relative.parts:
                    return False
                shard = root / relative
                if not shard.is_file() or shard.stat().st_size == 0:
                    return False
            return True
        return any(
            (root / name).is_file() and (root / name).stat().st_size > 0
            for name in ("model.safetensors", "pytorch_model.bin")
        )
    except (OSError, ValueError, TypeError, AttributeError):
        return False
