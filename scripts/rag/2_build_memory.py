"""Build auditable RA-VLA demo memory with bounded video/GPU batches."""

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from time import perf_counter
from typing import List

import torch
from tqdm import tqdm
import tyro

from gr00t.data.dataset import CachedLeRobotSingleDataset
from gr00t.data.schema import EmbodimentTag
from gr00t.experiment.data_config import load_data_config
from gr00t.model.gr00t_n1 import GR00T_N1_5
from gr00t.model.transforms import DefaultDataCollator
from gr00t.rag.memory import (
    encode_memory_bank,
    file_fingerprint,
    plan_memory,
    save_memory,
    rekey_memory_bank,
    select_reused_bank,
    validate_reuse_manifest,
    verify_payload,
)
from gr00t.rag.history import bank_history_config, history_training_spec
from gr00t.rag.retriever import RetrieverWrapperWithHead
from gr00t.rag.utils import seed_everything
from gr00t.rag.video_dataset import BoundedLeRobotVideoDataset
from scripts.rag.precompute_retrieval import atomic_json, run_lock, stamp

DATA_CONFIG = "examples.Libero.custom_data_config:LiberoDataConfig"
EMBODIMENT_TAG = "new_embodiment"
VIDEO_BACKEND = "torchvision_av"
PRETRAINED_VLA_PATH = "nvidia/GR00T-N1.5-3B"


@dataclass
class ArgsConfig:
    seed: int = 0
    cuda: int = 0
    retriever_path: str = "models/retriever/default"
    dataset_paths: List[str] = field(default_factory=list)
    memory_name: str = "memory"
    data_config: str | None = None
    """Defaults to retriever training config, or LIBERO for released models."""
    pretrained_model_path: str | None = None
    task_map: str | None = None
    """For one dataset; otherwise auto-load meta/episode_tasks.json."""
    tasks: List[str] | None = None
    """Canonical task names for RoboMME; instruction keys for LIBERO."""
    num_trajs_per_task: int = 3
    frame_stride: int = 4
    batch_size: int = 4
    cache_video: bool = False
    video_cache_size: int = 2
    max_frames_per_demo: int | None = None
    """Smoke-test cap; omit to encode every strided frame of each demo."""
    dry_run: bool = False
    """Print the plan without loading models or writing files."""
    history_caches: List[str] | None = None
    """One feature cache per dataset; history geometry comes from the checkpoint."""
    build_missing_history_cache: bool = False
    """Extract complete selected-demo prefixes into missing/incomplete caches."""
    reuse_memory: str | None = None
    """Reuse compatible policy-context tensors from this bank; only keys change."""
    gpu_memory_fraction: float | None = None


def resolve_training_config(config):
    path = Path(config.retriever_path) / "training_config.json"
    trained = json.loads(path.read_text()) if path.is_file() else {}
    for name, default in (("data_config", DATA_CONFIG), ("pretrained_model_path", PRETRAINED_VLA_PATH)):
        supplied, expected = getattr(config, name), trained.get(name)
        if supplied is not None and expected is not None and supplied != expected:
            raise ValueError(f"{name} disagrees with retriever training_config.json")
        setattr(config, name, supplied or expected or default)


def main(config: ArgsConfig):
    if not config.dataset_paths or min(config.batch_size, config.video_cache_size) < 1 or config.cuda < 0:
        raise ValueError("Supply datasets, positive batch/cache sizes and a nonnegative GPU index")
    if config.task_map is not None and len(config.dataset_paths) != 1:
        raise ValueError("An explicit --task-map requires one dataset")
    if Path(config.memory_name).name != config.memory_name or config.memory_name in ("", ".", ".."):
        raise ValueError("memory_name must be a filename stem, not a path")
    resolve_training_config(config)
    seed_everything(config.seed)
    root = Path(config.retriever_path)
    history = bank_history_config(root, config.history_caches, dataset_count=len(config.dataset_paths))
    if (config.reuse_memory is not None or config.build_missing_history_cache) and history is None:
        raise ValueError("History bank options require a history-conditioned retriever")
    if history and config.cache_video:
        raise ValueError("History banks use bounded videos; omit --cache-video")
    if config.gpu_memory_fraction is not None and not 0 < config.gpu_memory_fraction <= 1:
        raise ValueError("gpu_memory_fraction must be in (0,1]")
    output, manifest_path = root / f"{config.memory_name}.pt", root / f"{config.memory_name}.json"
    if not config.dry_run and (output.exists() or manifest_path.exists()):
        raise FileExistsError("Memory or manifest already exists; choose another --memory-name")
    data_config = load_data_config(config.data_config)
    full_cache = config.cache_video and not config.dry_run
    dataset_class = CachedLeRobotSingleDataset if full_cache else BoundedLeRobotVideoDataset
    datasets = []
    for path in config.dataset_paths:
        transforms = data_config.transform()
        transforms.eval()  # Deterministic images; keep action output in the final transform.
        transforms.transforms[-1].train()
        dataset = dataset_class(
            dataset_path=path,
            modality_configs=data_config.modality_config(),
            transforms=transforms,
            embodiment_tag=EmbodimentTag(EMBODIMENT_TAG),
            video_backend=VIDEO_BACKEND,
            **({} if full_cache else {"cache_size": config.video_cache_size}),
        )
        datasets.append(dataset)
    plan = plan_memory(
        datasets,
        num_trajs_per_task=config.num_trajs_per_task,
        frame_stride=config.frame_stride,
        seed=config.seed,
        tasks=config.tasks,
        task_map=config.task_map,
        max_frames_per_demo=config.max_frames_per_demo,
    )
    print(
        f"Memory: {len(plan['banks'])} {plan['key_type']} banks, "
        f"{config.num_trajs_per_task} demos/bank, {plan['num_candidates']} candidates; "
        f"smoke_cap={plan['is_smoke_sample']}",
        flush=True,
    )
    if config.dry_run:
        if history:
            plan["history"] = {
                "mode": history["mode"],
                "config": history["config"],
                "caches": config.history_caches,
                "selected_episode_indices": [
                    sorted(
                        {d["episode_index"] for b in plan["banks"] if b["dataset_index"] == i for d in b["demos"]}
                    )
                    for i in range(len(datasets))
                ],
                "build_missing_history_cache": config.build_missing_history_cache,
            }
        print(json.dumps(plan, indent=2))
        return plan
    if not torch.cuda.is_available():
        raise RuntimeError("Run encoding in a GPU allocation; --dry-run supports CPU")
    # Use TRAIN normalization even when encoding held-out support demos.
    metadata_path = root / "metadata.pt"
    metadata = torch.load(metadata_path, map_location="cpu", weights_only=False)
    for dataset in datasets:
        dataset.set_transforms_metadata(metadata[dataset.tag])
    weight_paths = sorted({*root.glob("*.safetensors"), *root.glob("pytorch_model*.bin")})
    if not weight_paths:
        raise FileNotFoundError(f"No trained retriever weights in {root}")
    provenance_paths = [metadata_path, root / "config.json", *weight_paths]
    if (root / "training_config.json").is_file():
        provenance_paths.append(root / "training_config.json")
    if history:
        provenance_paths.append(root / "history_training.json")
    sources = []
    for bank in plan["banks"]:
        dataset = datasets[bank["dataset_index"]]
        for demo in bank["demos"]:
            episode = demo["episode_index"]
            parquet = dataset.dataset_path / dataset.data_path_pattern.format(
                episode_chunk=dataset.get_episode_chunk(episode),
                episode_index=episode,
            )
            sources.append(
                {
                    "dataset_index": bank["dataset_index"],
                    "episode_index": episode,
                    "parquet": file_fingerprint(parquet),
                    "videos": {
                        key: stamp(dataset.get_video_path(episode, key.removeprefix("video.")))
                        for key in dataset.modality_keys["video"]
                    },
                }
            )
    reused_manifest = None
    if config.reuse_memory:
        if Path(config.reuse_memory).resolve() == output.resolve():
            raise ValueError("Reuse output must differ from source bank")
        reused_manifest = validate_reuse_manifest(
            config.reuse_memory,
            plan,
            sources,
            metadata_path=metadata_path,
            pretrained_model_path=config.pretrained_model_path,
        )
    if history:
        for cache in config.history_caches:
            path = Path(cache) / "manifest.json"
            if (
                not path.is_file() or json.loads(path.read_text()).get("status") != "complete"
            ) and not config.build_missing_history_cache:
                raise ValueError("Missing complete history cache; build selected demo prefixes first")
    manifest = {
        "version": 1,
        "status": "planned",
        "config": asdict(config),
        "plan": plan,
        "retriever": [file_fingerprint(path) for path in provenance_paths],
        "sources": sources,
        "implementation": [
            file_fingerprint(Path(__file__)),
            file_fingerprint(Path(__file__).resolve().parents[2] / "gr00t/rag/memory.py"),
        ],
        "completed_banks": [],
        "normalization_source": str(metadata_path.resolve()),
        "lookup": "Canonical task IDs for indexed datasets; candidate instructions remain in embeddings.",
    }
    if history:
        repo = Path(__file__).resolve().parents[2]
        manifest["implementation"] += [
            file_fingerprint(repo / name)
            for name in (
                "gr00t/rag/retriever.py",
                "gr00t/data/memory_config.py",
                "gr00t/data/memory_dataset.py",
                "examples/Libero_Mem/memory_dataset.py",
            )
        ]
    started = perf_counter()
    with run_lock(root):
        if output.exists() or manifest_path.exists():
            raise FileExistsError("Memory or manifest already exists; choose another --memory-name")
        atomic_json(manifest_path, manifest)
        try:
            device = f"cuda:{config.cuda}"
            torch.cuda.set_device(config.cuda)
            if config.gpu_memory_fraction is not None:
                torch.cuda.set_per_process_memory_fraction(config.gpu_memory_fraction, config.cuda)
            torch.cuda.reset_peak_memory_stats(device)
            vla = (
                GR00T_N1_5.from_pretrained(
                    config.pretrained_model_path,
                    torch_dtype=torch.bfloat16,
                    device_map=device,
                )
                .eval()
                .requires_grad_(False)
            )
            vla.compute_dtype = vla.config.compute_dtype = "bfloat16"
            if history:
                from examples.Libero_Mem.feature_cache import cache_plan, build_feature_cache
                from examples.Libero_Mem.memory_dataset import LiberoMemMemoryDataset
                from gr00t.data.visual_features import FrozenMemoryVisionEncoder, validate_memory_vision_signature

                encoder = FrozenMemoryVisionEncoder(
                    vla.backbone.eagle_model, history["config"], device=device, compute_dtype="bfloat16"
                )
                validate_memory_vision_signature(
                    encoder.signature,
                    history["encoder"],
                    mismatch_context="Bank backbone differs from trained history encoder",
                )
                bound = []
                for i, (dataset, cache) in enumerate(zip(datasets, config.history_caches)):
                    episodes = sorted(
                        {d["episode_index"] for b in plan["banks"] if b["dataset_index"] == i for d in b["demos"]}
                    )
                    if not episodes:
                        bound.append(dataset)
                        continue
                    cache_path = Path(cache)
                    cache_manifest = cache_path / "manifest.json"
                    if (
                        not cache_manifest.is_file()
                        or json.loads(cache_manifest.read_text()).get("status") != "complete"
                    ):
                        feature_plan = cache_plan(
                            dataset.dataset_path, history["config"], episode_indices=episodes
                        )
                        print(
                            f"Extracting complete history for {len(episodes)} selected demos into {cache_path}",
                            flush=True,
                        )
                        build_feature_cache(
                            feature_plan, cache_path, encoder, batch_size=16, resume=cache_manifest.is_file()
                        )
                    transform = data_config.transform()
                    transform.eval()
                    transform.transforms[-1].train()
                    selected = LiberoMemMemoryDataset(
                        dataset.dataset_path,
                        memory_cache=cache_path,
                        memory_config=history["config"],
                        memory_episode_indices=episodes,
                        transforms=transform,
                        video_backend=VIDEO_BACKEND,
                        video_cache_size=config.video_cache_size,
                    )
                    selected.set_transforms_metadata(metadata[selected.tag])
                    validate_memory_vision_signature(
                        encoder.signature,
                        selected.memory_encoder_signature,
                        mismatch_context="Bank history cache differs from trained encoder",
                    )
                    bound.append(selected)
                datasets = bound
                manifest["history"] = history_training_spec(
                    config.history_caches, history["config"], dataset_count=len(datasets)
                )
            retriever = (
                RetrieverWrapperWithHead.from_pretrained(
                    config.retriever_path,
                    torch_dtype=torch.bfloat16,
                    device_map=device,
                )
                .eval()
                .requires_grad_(False)
            )
            collator = DefaultDataCollator()
            memory = {}
            originals = {}
            source_memory = (
                torch.load(config.reuse_memory, map_location="cpu", mmap=True, weights_only=True)
                if config.reuse_memory
                else None
            )
            source_plans = {b["key"]: b for b in reused_manifest["plan"]["banks"]} if reused_manifest else {}
            manifest["status"] = "encoding"
            for bank in tqdm(plan["banks"], desc="Memory banks"):
                if source_memory is not None:
                    if bank["key"] not in source_memory or bank["key"] not in source_plans:
                        raise ValueError("Requested task is missing from reuse bank")
                    payload = select_reused_bank(source_memory[bank["key"]], source_plans[bank["key"]], bank)
                    originals[bank["key"]] = payload
                    memory[bank["key"]] = rekey_memory_bank(
                        datasets[bank["dataset_index"]],
                        bank,
                        payload,
                        collator,
                        vla,
                        retriever,
                        config.batch_size,
                    )
                else:
                    memory[bank["key"]] = encode_memory_bank(
                        datasets[bank["dataset_index"]],
                        bank,
                        collator,
                        vla,
                        retriever,
                        config.batch_size,
                    )
                manifest["completed_banks"].append(bank["key"])
                atomic_json(manifest_path, manifest)
            save_memory(memory, output)
            if source_memory is not None:
                restored = torch.load(output, map_location="cpu", mmap=True, weights_only=True)
                unchanged_bytes = verify_payload(originals, restored)
                manifest["reuse"] = {
                    "source_memory": file_fingerprint(config.reuse_memory),
                    "source_manifest": file_fingerprint(Path(config.reuse_memory).with_suffix(".json")),
                    "only_keys_changed": True,
                    "payload_bitwise_equal": True,
                    "unchanged_payload_bytes": unchanged_bytes,
                }
            manifest.update(
                {
                    "status": "complete",
                    "output": {"path": str(output.resolve()), "bytes": output.stat().st_size},
                    "gpu_peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 1024**3,
                    "gpu_peak_reserved_gib": torch.cuda.max_memory_reserved(device) / 1024**3,
                    "candidate_counts": {key: len(bank["keys"]) for key, bank in memory.items()},
                }
            )
        except BaseException as error:
            manifest.update({"status": "failed", "error": f"{type(error).__name__}: {error}"})
            raise
        finally:
            for dataset in datasets:
                if hasattr(dataset, "close"):
                    dataset.close()
            manifest["seconds"] = perf_counter() - started
            atomic_json(manifest_path, manifest)
    print(f"Saved {output} and {manifest_path}", flush=True)
    return manifest


if __name__ == "__main__":
    main(tyro.cli(ArgsConfig))
