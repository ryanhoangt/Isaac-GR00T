"""Mine inspectable training-fold candidates; no retriever/policy training."""

import argparse
from dataclasses import asdict
import inspect
import json
from pathlib import Path
import random
import time

import numpy as np

from examples.Libero_Mem.feature_cache import source_inventory, read_vectors
from examples.Libero_Mem.tasks import TASK_BY_NUMBER
from examples.Libero_Mem.training import _dataset
from gr00t.data.memory_cache import file_sha256, load_cached_episode
from gr00t.rag.hard_negatives import MiningConfig, mine_episode
from scripts.rag.mine_dtw_pairs import ParquetDataset, record_seed
from scripts.rag.precompute_retrieval import atomic_json, digest, run_lock
from scripts.rag.retrieval_viewer_data import decode_frames


def build_plan(args):
    root = args.retriever_path.resolve(strict=True)
    protocol = json.loads((root / "libero_mem_protocol.json").read_text())
    if protocol["training_fold"] != args.training_fold:
        raise ValueError("Mining requires the declared retriever training fold, never the held-out fold")
    primary = [(i, d) for i, d in enumerate(protocol["datasets"]) if d["role"] == "libero_mem"]
    if len(primary) != 1:
        raise ValueError("Expected one primary LIBERO-Mem training dataset")
    index, dataset = primary[0]
    if _dataset(Path(dataset["path"]), fold=args.training_fold) != dataset:
        raise ValueError("Training dataset differs from the retriever protocol")
    trained = json.loads((root / "history_training.json").read_text())
    if protocol.get("history") != trained:
        raise ValueError("History cache protocol differs from the retriever recipe")
    cache_path = Path(trained["caches"][index]["path"])
    manifest_path = cache_path / "manifest.json"
    if file_sha256(manifest_path) != trained["caches"][index]["manifest_sha256"]:
        raise ValueError("Training feature cache manifest changed")
    manifest = json.loads(manifest_path.read_text())
    if manifest["status"] != "complete" or manifest["encoder"] != trained["encoder"]:
        raise ValueError("Expected the complete frozen training feature cache")
    _, info, _, jobs = source_inventory(dataset["path"])
    selected = []
    for number in sorted({j["mapping"]["source_task_id"] for j in jobs}):
        if TASK_BY_NUMBER[number].fold != args.training_fold:
            raise ValueError("Held-out task found in mining input")
        if args.task_numbers and number not in args.task_numbers:
            continue
        group = [j for j in jobs if j["mapping"]["source_task_id"] == number]
        if args.demos_per_task is not None:
            rng = random.Random(record_seed(args.seed, f"intra-traj:{number}"))
            group = rng.sample(group, min(len(group), args.demos_per_task))
        selected.extend(group)
    if args.task_numbers and set(args.task_numbers) - {j["mapping"]["source_task_id"] for j in selected}:
        raise ValueError("Requested task is outside the training fold")
    if not selected:
        raise ValueError("No training demonstrations selected")
    output = args.output_dir.resolve()
    if any(
        output.is_relative_to(p) or p.is_relative_to(output)
        for p in (root, Path(dataset["path"]).resolve(), cache_path)
    ):
        raise ValueError("Mining output must be outside checkpoints, datasets and source caches")
    selected.sort(key=lambda j: j["source_episode_index"])
    adapter = ParquetDataset(dataset["path"], "libero_mem")
    sources = []
    for job in selected:
        episode = job["source_episode_index"]
        source = adapter.source(episode)
        sources.append(
            {
                "episode_index": episode,
                "episode_key": job["episode_key"],
                "initial_state_sha256": job["mapping"]["initial_state_sha256"],
                "task_number": job["mapping"]["source_task_id"],
                "source": source,
            }
        )
    settings = MiningConfig(**{name: getattr(args, name) for name in MiningConfig.__dataclass_fields__}).validate()
    signature = {
        "version": 1,
        "training_fold": args.training_fold,
        "dataset": dataset,
        "retriever_protocol_sha256": file_sha256(root / "libero_mem_protocol.json"),
        "normalization_sha256": file_sha256(root / "metadata.pt"),
        "history_manifest_sha256": file_sha256(manifest_path),
        "encoder": trained["encoder"],
        "views": args.views,
        "frame_stride": args.frame_stride,
        "seed": args.seed,
        "batch_size": args.batch_size,
        "mining": asdict(settings),
        "sources": sources,
        "algorithm_sha256": file_sha256(Path(inspect.getfile(mine_episode))),
        "exporter_sha256": file_sha256(Path(__file__)),
    }
    return root, trained, cache_path, manifest, selected, adapter, settings, signature


def action_normalizer(root):
    import torch
    from examples.Libero.custom_data_config import LiberoDataConfig
    from gr00t.data.transform.state_action import StateActionToTensor, StateActionTransform

    keys = LiberoDataConfig.action_keys
    metadata = torch.load(root / "metadata.pt", map_location="cpu", weights_only=False)["new_embodiment"]
    tensor = StateActionToTensor(apply_to=keys)
    transform = StateActionTransform(apply_to=keys, normalization_modes={k: "min_max" for k in keys})
    transform.set_metadata(metadata)
    transform.eval()

    def normalize(actions):
        data = {key: actions[:, i : i + 1].copy() for i, key in enumerate(keys)}
        data = transform(tensor(data))
        return np.concatenate([data[key].numpy() for key in keys], axis=1).astype(np.float32)

    return normalize


def extract_descriptors(job, frames, cache_path, cache_record, adapter, encoder, batch_size):
    _, vectors, instruction = read_vectors(job)
    source = cache_record["source"]
    if (
        source["vectors_sha256"] != vectors
        or source["instruction"] != instruction
        or source["video_sha256"] != file_sha256(job["video"])
    ):
        raise ValueError("Training vectors/front video differ from frozen cache")
    features, record = load_cached_episode(cache_path, cache_record["source_episode_index"])
    try:
        if record != cache_record or len(features) != job["source_length"]:
            raise ValueError("Cache record/length differs from training dataset")
        front = np.asarray(features[frames], dtype=np.float32).mean(1)
    finally:
        features._mmap.close()
    views = [front]
    if encoder is not None and len(frames):
        path = adapter.path(job["source_episode_index"], "video_path", video_key=adapter.video_keys["Wrist"])
        images = decode_frames(path, frames, job["source_length"])
        wrist = []
        for start in range(0, len(images), batch_size):
            # Match the existing feature-cache storage rounding before pooling.
            tokens = encoder.encode(images[start : start + batch_size]).astype(record["storage_dtype"])
            wrist.append(tokens.astype(np.float32).mean(1))
        views.append(np.concatenate(wrist))
    elif encoder is not None:
        views.append(front.copy())
    return np.stack(views, axis=1)


def export(args):
    started = time.monotonic()
    root, trained, cache_path, manifest, jobs, adapter, settings, signature = build_plan(args)
    fingerprint = digest(signature)
    if args.dry_run:
        result = {
            "status": "dry_run",
            "training_fold": args.training_fold,
            "episodes": len(jobs),
            "frames": sum(j["source_length"] for j in jobs),
            "views": args.views,
            "settings": asdict(settings),
            "task_numbers": sorted({j["mapping"]["source_task_id"] for j in jobs}),
        }
        print(json.dumps(result, indent=2), flush=True)
        return result
    records = {r["source"]["episode_key"]: r for r in manifest["episodes"]}
    normalize = action_normalizer(root)
    encoder = None
    metadata = {
        "schema_version": 1,
        "status": "running",
        "fingerprint": fingerprint,
        "signature": signature,
        "planned_episodes": len(jobs),
        "completed_episodes": 0,
        "scope": "training-fold primary demos only; candidate negatives, not verified semantic labels; training unchanged",
        "descriptor": "mean of 16 frozen memory-vision tokens per current camera; average camera cosine with per-camera gate",
    }
    with run_lock(args.output_dir):
        path = args.output_dir / "metadata.json"
        if path.exists() and json.loads(path.read_text())["fingerprint"] != fingerprint:
            raise ValueError("Inputs/settings/code changed; choose a fresh output directory")
        atomic_json(path, metadata)
        all_records = []
        try:
            for ordinal, job in enumerate(jobs):
                episode = job["source_episode_index"]
                target = args.output_dir / "episodes" / f"episode_{episode:06d}.json"
                descriptor_path = target.with_suffix(".npz")
                if adapter.source(episode) != signature["sources"][ordinal]["source"]:
                    raise ValueError("Episode sources changed during mining")
                if target.exists():
                    record = json.loads(target.read_text())
                    if (
                        record["fingerprint"] != fingerprint
                        or file_sha256(descriptor_path) != record["descriptor_sha256"]
                    ):
                        raise ValueError("Completed mining episode or descriptors changed")
                else:
                    if args.views == "both" and encoder is None:
                        import torch
                        from gr00t.data.visual_features import (
                            FrozenMemoryVisionEncoder,
                            load_frozen_eagle_vision,
                            validate_memory_vision_signature,
                        )

                        if not torch.cuda.is_available():
                            raise ValueError(
                                "Two-view mining needs a GPU for frozen wrist features; front-only is diagnostic"
                            )
                        total = torch.cuda.get_device_properties(0).total_memory
                        torch.cuda.set_per_process_memory_fraction(args.gpu_memory_limit_gib * 1024**3 / total)
                        eagle = load_frozen_eagle_vision(
                            json.loads((root / "libero_mem_protocol.json").read_text())["base_model"]
                        )
                        encoder = FrozenMemoryVisionEncoder(
                            eagle, trained["config"], device="cuda", compute_dtype="bfloat16"
                        )
                        validate_memory_vision_signature(
                            encoder.signature,
                            trained["encoder"],
                            mismatch_context="Hard-negative wrist encoder differs from frozen front cache",
                        )
                    frames = np.arange(
                        0, max(0, job["source_length"] - settings.horizon + 1), args.frame_stride, dtype=np.int64
                    )
                    descriptors = extract_descriptors(
                        job, frames, cache_path, records[job["episode_key"]], adapter, encoder, args.batch_size
                    )
                    values = adapter.get_trajectory_data(episode)
                    actions = normalize(np.stack(values[adapter.action_column]))
                    record = mine_episode(frames, descriptors, actions, settings)
                    source = signature["sources"][ordinal]
                    record.update(
                        {
                            "fingerprint": fingerprint,
                            **source,
                            "instruction": job["instructions"][int(values["task_index"].iloc[0])],
                            "review_status": "unreviewed",
                        }
                    )
                    for pair in [*record["pairs"], *record["action_conflict_pairs"]]:
                        pair["id"] = f"{job['episode_key']}:{pair['anchor_frame']}:{pair['negative_frame']}"
                    descriptor_path.parent.mkdir(parents=True, exist_ok=True)
                    temporary = descriptor_path.with_suffix(".pending.npz")
                    np.savez_compressed(
                        temporary,
                        frame_ids=frames,
                        descriptors=descriptors,
                        normalized_actions=actions,
                        fingerprint=np.array(fingerprint),
                    )
                    temporary.replace(descriptor_path)
                    record["descriptor_sha256"] = file_sha256(descriptor_path)
                    if adapter.source(episode) != signature["sources"][ordinal]["source"]:
                        raise ValueError("Episode sources changed during extraction")
                    atomic_json(target, record)
                all_records.append(record)
                metadata["completed_episodes"] = len(all_records)
                atomic_json(path, metadata)
                print(
                    json.dumps(
                        {
                            "episode": episode,
                            "task": record["task_number"],
                            "pairs": len(record["pairs"]),
                            "done": len(all_records),
                            "total": len(jobs),
                            "seconds": round(time.monotonic() - started, 1),
                        }
                    ),
                    flush=True,
                )
            pools = {}
            for pool, field in (("visual_time", "pairs"), ("visual_time_action", "action_conflict_pairs")):
                pairs = [
                    {
                        "episode_index": r["episode_index"],
                        "episode_key": r["episode_key"],
                        "task_number": r["task_number"],
                        **p,
                    }
                    for r in all_records
                    for p in r[field]
                ]
                pools[pool] = pairs
                destination = args.output_dir / f"{pool}.jsonl"
                temporary = destination.with_suffix(".pending.jsonl")
                with temporary.open("w") as file:
                    for pair in pairs:
                        file.write(json.dumps(pair, allow_nan=False) + "\n")
                temporary.replace(destination)
            pairs = pools["visual_time"]
            per_task = {}
            for number in sorted({r["task_number"] for r in all_records}):
                selected = [r for r in all_records if r["task_number"] == number]
                per_task[str(number)] = {k: sum(r["counts"][k] for r in selected) for k in selected[0]["counts"]}
                per_task[str(number)]["episodes"] = len(selected)
            summary = {
                "status": "complete",
                "fingerprint": fingerprint,
                "episodes": len(all_records),
                "pairs": {p: len(v) for p, v in pools.items()},
                "per_task": per_task,
                "seconds": time.monotonic() - started,
                "is_subset": args.demos_per_task is not None or args.task_numbers is not None,
                "views": args.views,
                "review_status": "unreviewed",
                "training_modified": False,
                "metric_quantiles": {
                    k: np.quantile([p[k] for p in pairs], [0, 0.1, 0.5, 0.9, 1]).tolist()
                    for k in (
                        "visual_cosine",
                        "frame_gap",
                        "action_rmse_min_shift",
                        "disagreement_fraction_min_shift",
                    )
                }
                if pairs
                else {},
            }
            if encoder is not None:
                summary["gpu_peak_allocated_gib"] = torch.cuda.max_memory_allocated() / 1024**3
                summary["gpu_peak_reserved_gib"] = torch.cuda.max_memory_reserved() / 1024**3
            atomic_json(args.output_dir / "summary.json", summary)
            metadata.update(
                status="complete", pairs_sha256={p: file_sha256(args.output_dir / f"{p}.jsonl") for p in pools}
            )
            atomic_json(path, metadata)
            print(json.dumps(summary, indent=2), flush=True)
            return summary
        except BaseException as error:
            metadata.update(status="failed", error=str(error))
            atomic_json(path, metadata)
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retriever-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--training-fold", choices=("A", "B"), default="A")
    parser.add_argument("--task-numbers", type=int, nargs="+")
    parser.add_argument("--demos-per-task", type=int)
    parser.add_argument("--frame-stride", type=int, default=4)
    parser.add_argument("--views", choices=("both", "front"), default="both")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--gpu-memory-limit-gib", type=float, default=4.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true")
    for field, default in asdict(MiningConfig()).items():
        parser.add_argument("--" + field.replace("_", "-"), type=type(default), default=default)
    args = parser.parse_args()
    if min(args.frame_stride, args.batch_size, args.gpu_memory_limit_gib) <= 0 or (
        args.demos_per_task is not None and args.demos_per_task < 1
    ):
        parser.error("Invalid frame stride, batch size, memory cap or demo count")
    export(args)


if __name__ == "__main__":
    main()
