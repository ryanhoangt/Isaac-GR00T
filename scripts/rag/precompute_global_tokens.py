"""Encode every support demo once using the Perceiver of a trained checkpoint."""

import argparse
import json
from pathlib import Path

import torch

from gr00t.rag.deployment import (
    INFERENCE_PRECISION,
    TOKEN_CACHE_VERSION,
    checkpoint_identity,
    encode_global_tokens,
    load_deployment_bank,
    load_global_perceiver,
    save_token_cache,
    support_identity,
    validate_token_cache,
)
from gr00t.rag.support_memory import VIEW_KEYS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-path", type=Path, required=True)
    parser.add_argument("--support-dir", type=Path, required=True)
    parser.add_argument("--output-path", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0", help="cuda:N or cpu")
    parser.add_argument("--batch-size", type=int, default=1)
    args = parser.parse_args()
    if args.output_path.exists():
        raise FileExistsError(args.output_path)
    if args.batch_size < 1:
        parser.error("batch-size must be positive")
    device = torch.device(args.device)
    if device.type not in ("cuda", "cpu"):
        parser.error("device must be cuda:N or cpu")
    identity = checkpoint_identity(args.checkpoint_path)
    support = support_identity(args.support_dir)
    manifest, _, features = load_deployment_bank(args.support_dir, args.checkpoint_path)
    perceiver = load_global_perceiver(args.checkpoint_path, device)
    cache = {
        "schema_version": TOKEN_CACHE_VERSION,
        "kind": "gl_vla_global_tokens",
        "checkpoint": identity,
        "support": support,
        "precision": INFERENCE_PRECISION,
        "encoding_device_type": device.type,
        "global_context_cfg": json.loads((args.checkpoint_path / "config.json").read_text())["global_context_cfg"],
        "view_keys": list(VIEW_KEYS),
        "demonstrations": encode_global_tokens(perceiver, features, args.batch_size),
    }
    # Recheck after encoding so changing source files cannot produce a mixed cache.
    validate_token_cache(cache, args.checkpoint_path, args.support_dir, manifest)
    save_token_cache(args.output_path, cache)
    print(f"Saved {len(cache['demonstrations'])} demos to {args.output_path}", flush=True)


if __name__ == "__main__":
    main()
