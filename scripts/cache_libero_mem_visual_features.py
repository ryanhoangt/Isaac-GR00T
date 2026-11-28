"""Cache frozen front-view memory for LIBERO-Mem or auxiliary LIBERO v2.1."""

import argparse
import json

from examples.Libero_Mem.feature_cache import DEFAULT_MEMORY_CONFIG, build_feature_cache, cache_plan
from examples.Libero_Mem.training import DEFAULT_BASE


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model-path", default=str(DEFAULT_BASE))
    parser.add_argument("--memory-config", default=str(DEFAULT_MEMORY_CONFIG))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--episode-indices", type=int, nargs="+")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--compute-dtype", choices=("float32", "float16", "bfloat16"), default="bfloat16")
    parser.add_argument("--storage-dtype", choices=("float16", "float32"), default="float16")
    parser.add_argument(
        "--attention-implementation", choices=("eager", "sdpa", "flash_attention_2"), default="flash_attention_2"
    )
    parser.add_argument("--gpu-memory-limit-gib", type=float)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--verify", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("batch-size must be positive")
    plan = cache_plan(
        args.source, args.memory_config, episode_indices=args.episode_indices, storage_dtype=args.storage_dtype
    )
    if args.dry_run:
        print(json.dumps({key: value for key, value in plan.items() if key != "source_episodes"}, indent=2))
        print("episode_indices:", [job["source_episode_index"] for job in plan["source_episodes"]])
        return 0
    import torch
    from examples.RoboMME.visual_features import FrozenMemoryVisionEncoder, load_frozen_eagle_vision

    if args.device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")
        if args.gpu_memory_limit_gib is not None:
            total = torch.cuda.get_device_properties(args.device).total_memory
            fraction = args.gpu_memory_limit_gib * 1024**3 / total
            if not 0 < fraction <= 1:
                raise ValueError("Invalid gpu-memory-limit-gib")
            torch.cuda.set_per_process_memory_fraction(fraction, device=args.device)
    eagle = load_frozen_eagle_vision(args.model_path, args.attention_implementation)
    encoder = FrozenMemoryVisionEncoder(
        eagle, plan["memory_config"], device=args.device, compute_dtype=args.compute_dtype
    )
    result = build_feature_cache(
        plan,
        args.output,
        encoder,
        batch_size=args.batch_size,
        resume=args.resume,
        verify=args.verify,
        run_config=vars(args),
    )
    print(
        json.dumps(
            {"status": result["status"], "episodes": len(result["episodes"]), "frames": result["completed_frames"]}
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
