"""Fold-aware RA-VLA retriever and demo-bank recipes using existing entry points."""

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess
import sys

from examples.Libero_Mem.selection import REPO, file_hash, write_summary
from examples.Libero_Mem.tasks import get_fold
from examples.Libero_Mem.training import DEFAULT_BASE, _dataset
from gr00t.utils.checkpoint import complete_checkpoint
from gr00t.data.memory_config import DEFAULT_MEMORY_CONFIG
from gr00t.rag.history import history_training_spec
from gr00t.rag.hard_negative_training import hard_negative_spec, training_recipe

DATA_CONFIG = "examples.Libero.custom_data_config:LiberoDataConfig"
SUITES = ("spatial", "object", "goal", "long")


@dataclass(frozen=True)
class RetrievalConfig:
    stage: str
    fold: str
    retriever_path: Path
    auxiliary_root: Path
    datasets_root: Path = Path("/mnt/data/vhoangth2/datasets")
    base_model: Path = DEFAULT_BASE
    source_audit: Path | None = None
    seed: int = 42
    num_iterations: int = 1000
    num_trajs: int = 10
    num_frames: int = 20
    num_workers: int = 2
    num_trajs_per_task: int = 3
    frame_stride: int = 4
    batch_size: int = 4
    max_frames_per_demo: int | None = None
    dry_run: bool = False
    history_cache_root: Path | None = None
    memory_config: Path = DEFAULT_MEMORY_CONFIG
    reuse_memory: Path | None = None
    support_history_cache: Path | None = None
    memory_name: str | None = None
    gpu_memory_fraction: float | None = None
    hard_negative_export: Path | None = None
    hard_negative_pool: str = "visual_time"
    hard_negative_anchor_scope: str = "common"
    hard_negative_budget: int = 32
    hard_negatives_per_anchor: int = 1
    hard_negative_weight: float = 0.1
    hard_negative_temperature: float = 0.1
    hard_negative_margin: float = 0.05


def _mapping(path):
    rows = json.loads((Path(path) / "meta/episode_mapping.json").read_text())
    return rows["episodes"] if isinstance(rows, dict) else rows


def retrieval_plan(config):
    if config.fold not in ("A", "B") or config.stage not in ("retriever", "training-memory", "support-memory"):
        raise ValueError("Choose fold A/B and a known stage")
    if config.stage == "retriever" and (config.reuse_memory or config.support_history_cache or config.memory_name):
        raise ValueError("Bank options require training-memory or support-memory stage")
    if config.hard_negative_export is not None and config.stage != "retriever":
        raise ValueError("Bank stages inherit the trained hard-negative recipe; omit hard_negative_export")
    if config.gpu_memory_fraction is not None and not 0 < config.gpu_memory_fraction <= 1:
        raise ValueError("gpu_memory_fraction must be in (0,1]")
    if config.support_history_cache and config.stage != "support-memory":
        raise ValueError("support_history_cache requires support-memory stage")
    for name in ("num_iterations", "num_trajs", "num_frames", "num_trajs_per_task", "frame_stride", "batch_size"):
        if type(getattr(config, name)) is not int or getattr(config, name) < 1:
            raise ValueError(f"{name} must be a positive integer")
    if not 0 <= config.seed < 2**32 or config.num_workers < 0 or config.num_trajs % 2:
        raise ValueError("Invalid seed/workers; num_trajs must be even for 50/50 groups")
    if config.num_trajs // 2 > 5:
        raise ValueError("At most five primary task groups per batch: num_trajs <= 10")
    base = config.base_model.expanduser().resolve(strict=True)
    if not complete_checkpoint(base):
        raise ValueError("Incomplete pretrained GR00T checkpoint")
    primary = _dataset(config.datasets_root / f"libero_mem_fold_{config.fold.lower()}_train", fold=config.fold)
    auxiliary = [_dataset(config.auxiliary_root / suite) for suite in SUITES]
    train = [primary, *auxiliary]
    instructions = [task for dataset in train for task in dataset["tasks"]]
    if len(set(instructions)) != len(instructions):
        raise ValueError("Instruction-keyed banks require unique instruction keys across datasets")
    root = config.retriever_path.expanduser().absolute()
    if any(root.resolve().is_relative_to(Path(item["path"])) for item in train):
        raise ValueError("Retriever output must be outside datasets")
    protocol = {
        "version": 1,
        "retriever_seed": config.seed,
        "training_fold": config.fold,
        **get_fold(config.fold),
        "datasets": train,
        "dataset_weights": [1.0, 0.25, 0.25, 0.25, 0.25],
        "dataset_probabilities": [0.5, 0.125, 0.125, 0.125, 0.125],
        "pair_groups": "half_primary_half_auxiliary",
        "normalization": "training_mixture_only",
        "base_model": str(base),
        "data_config": DATA_CONFIG,
    }
    history = None
    saved = None
    if config.stage != "retriever":
        saved = json.loads((root / "libero_mem_protocol.json").read_text())
        history = saved.get("history")
        if history:
            actual = history_training_spec(
                [x["path"] for x in history["caches"]], history["config"], dataset_count=len(train)
            )
            if actual != history:
                raise ValueError("Retriever training history caches/config changed")
            protocol.update(
                version=2,
                history=history,
                data_config="examples.Libero_Mem.memory_data_config:LiberoMemMemoryDataConfig",
            )
    if config.history_cache_root is not None:
        memory_config = history["config"] if history else config.memory_config
        history = history_training_spec(
            [
                config.history_cache_root / f"fold_{config.fold.lower()}",
                *[config.history_cache_root / suite for suite in SUITES],
            ],
            memory_config,
            dataset_count=len(train),
        )
        protocol.update(
            version=2,
            history=history,
            data_config="examples.Libero_Mem.memory_data_config:LiberoMemMemoryDataConfig",
        )
    mined = None
    if config.stage == "retriever" and config.hard_negative_export is not None:
        mined = training_recipe(
            hard_negative_spec(
                config.hard_negative_export,
                config.hard_negative_pool,
                [d["path"] for d in train],
                history,
                training_fold=config.fold,
            ),
            config,
        )
        protocol.update(version=3, hard_negative_training=mined)
    elif saved and saved.get("hard_negative_training"):
        mined = saved["hard_negative_training"]
        actual = hard_negative_spec(
            mined["export"], mined["pool"], [d["path"] for d in train], history, training_fold=config.fold
        )
        if any(mined.get(k) != v for k, v in actual.items()):
            raise ValueError("Trained mined-negative export/provenance changed")
        protocol.update(version=3, hard_negative_training=mined)
    common = [sys.executable, "-m"]
    if config.stage == "retriever":
        if root.exists():
            raise FileExistsError("Choose a fresh retriever_path")
        command = [
            *common,
            "scripts.rag.1_train_retriever",
            "--retriever-path",
            str(root),
            "--dataset-paths",
            *[d["path"] for d in train],
            "--pretrained-model-path",
            str(base),
            "--data-config",
            protocol["data_config"],
            "--dataset-weights",
            "1",
            ".25",
            ".25",
            ".25",
            ".25",
            "--balanced-primary-groups",
            "--seed",
            str(config.seed),
            "--num-trajs",
            str(config.num_trajs),
            "--num-frames",
            str(config.num_frames),
            "--num-iterations",
            str(config.num_iterations),
            "--num-workers",
            str(config.num_workers),
        ]
        if history:
            command += [
                "--history-caches",
                *[item["path"] for item in history["caches"]],
                "--memory-config",
                str(config.memory_config.expanduser().resolve(strict=True)),
            ]
        if mined:
            command += [
                "--hard-negative-export",
                mined["export"],
                "--hard-negative-pool",
                mined["pool"],
                "--hard-negative-anchor-scope",
                mined["anchor_scope"],
                "--hard-negative-budget",
                str(mined["budget"]),
                "--hard-negatives-per-anchor",
                str(mined["per_anchor"]),
                "--hard-negative-weight",
                str(mined["weight"]),
                "--hard-negative-temperature",
                str(mined["temperature"]),
                "--hard-negative-margin",
                str(mined["margin"]),
            ]
        if config.gpu_memory_fraction is not None:
            command += ["--gpu-memory-fraction", str(config.gpu_memory_fraction)]
        return {"stage": config.stage, "protocol": protocol, "command": command}
    if saved != protocol:
        raise ValueError("Retriever training fold, datasets, normalization or base model changed")
    if (
        not complete_checkpoint(root)
        or not (root / "metadata.pt").is_file()
        or not (root / "completed.json").is_file()
    ):
        raise ValueError("Train the retriever before building banks")
    datasets = train
    if config.stage == "support-memory":
        other = "B" if config.fold == "A" else "A"
        support = _dataset(config.datasets_root / f"libero_mem_fold_{other.lower()}_train", fold=other)
        if root.resolve().is_relative_to(Path(support["path"])):
            raise ValueError("Memory output must be outside support data")
        datasets = [support]
        if config.source_audit is None:
            raise ValueError("Support memory requires source_audit to exclude Raw unseen initial states")
        audit = json.loads(config.source_audit.read_text())
        from examples.Libero_Mem.source import AUDIT_VERSION

        if audit.get("status") != "complete" or audit.get("audit_version") != AUDIT_VERSION:
            raise ValueError("Expected completed source audit")
        records = {row["name"]: row for row in audit["tasks"]}
        for row in _mapping(support["path"]):
            record = records[row["task"]]
            full = {demo["initial_state_sha256"] for demo in record["full_demos"]}
            raw = sorted(record["raw_demos"], key=lambda d: int(d["demo_id"].removeprefix("demo_")))
            unseen = {demo["initial_state_sha256"] for demo in raw[-20:]}
            if len(raw) < 20 or row["initial_state_sha256"] not in full or row["initial_state_sha256"] in unseen:
                raise ValueError("Support demonstration overlaps unseen query states or is absent from Full")
        protocol = {
            **protocol,
            "support_dataset": support,
            "source_audit_sha256": file_hash(config.source_audit),
            "support_query_initial_states_disjoint": True,
        }
    name = config.memory_name or (
        "libero_mem_train" if config.stage == "training-memory" else "libero_mem_support"
    )
    if Path(name).name != name or name in ("", ".", ".."):
        raise ValueError("memory_name must be a filename stem")
    if not config.dry_run and ((root / (name + ".pt")).exists() or (root / (name + ".json")).exists()):
        raise FileExistsError("Memory output already exists")
    command = [
        *common,
        "scripts.rag.2_build_memory",
        "--retriever-path",
        str(root),
        "--dataset-paths",
        *[d["path"] for d in datasets],
        "--memory-name",
        name,
        "--num-trajs-per-task",
        str(config.num_trajs_per_task),
        "--frame-stride",
        str(config.frame_stride),
        "--batch-size",
        str(config.batch_size),
        "--seed",
        str(config.seed),
    ]
    if config.max_frames_per_demo is not None:
        command += ["--max-frames-per-demo", str(config.max_frames_per_demo)]
    if history:
        if config.stage == "training-memory":
            cache_paths = [x["path"] for x in history["caches"]]
        else:
            cache_paths = [
                str(config.support_history_cache or root / "history_features" / f"support_fold_{other.lower()}")
            ]
            command += ["--build-missing-history-cache"]
        command += ["--history-caches", *cache_paths]
    elif config.reuse_memory or config.support_history_cache:
        raise ValueError("History bank options require a history-conditioned retriever")
    if config.reuse_memory:
        command += ["--reuse-memory", str(config.reuse_memory.expanduser().resolve(strict=True))]
    if config.gpu_memory_fraction is not None:
        if not 0 < config.gpu_memory_fraction <= 1:
            raise ValueError("gpu_memory_fraction must be in (0,1]")
        command += ["--gpu-memory-fraction", str(config.gpu_memory_fraction)]
    return {"stage": config.stage, "protocol": protocol, "memory_name": name, "command": command}


def run_retrieval(config):
    plan = retrieval_plan(config)
    if config.dry_run:
        return {"status": "dry_run", **plan}
    root = config.retriever_path.expanduser().absolute()
    if config.stage == "retriever":
        root.mkdir(parents=True)
        write_summary(root / "libero_mem_protocol.json", plan["protocol"])
    env = os.environ.copy()
    env.update(
        PYTHONPATH=str(REPO) + os.pathsep + env.get("PYTHONPATH", ""),
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        USE_TF="0",
        USE_FLAX="0",
        HF_HUB_OFFLINE="1",
        NO_ALBUMENTATIONS_UPDATE="1",
        TOKENIZERS_PARALLELISM="false",
    )
    for dataset in plan["protocol"]["datasets"]:
        for name, digest in dataset["metadata_sha256"].items():
            if file_hash(Path(dataset["path"]) / name) != digest:
                raise ValueError("Dataset metadata changed after planning")
    for cache in plan["protocol"].get("history", {}).get("caches", []):
        if file_hash(Path(cache["path"]) / "manifest.json") != cache["manifest_sha256"]:
            raise ValueError("History cache changed after planning")
    with (root / (config.stage + ".log")).open("w") as log:
        subprocess.run(plan["command"], env=env, cwd=REPO, stdout=log, stderr=subprocess.STDOUT, check=True)
    if config.stage != "retriever":
        path = root / (plan["memory_name"] + ".json")
        manifest = json.loads(path.read_text())
        manifest["libero_mem_protocol"] = plan["protocol"]
        source_by_index = (
            [*plan["protocol"]["datasets"]]
            if config.stage == "training-memory"
            else [plan["protocol"]["support_dataset"]]
        )
        selected = []
        for bank in manifest["plan"]["banks"]:
            source = Path(source_by_index[bank["dataset_index"]]["path"])
            if (
                not (source / "meta/episode_mapping.json").is_file()
                or "source_task_id" not in json.loads((source / "meta/info.json").read_text())["features"]
            ):
                continue
            mappings = {row["episode_index"]: row for row in _mapping(source)}
            for demo in bank["demos"]:
                selected.append(mappings[demo["episode_index"]])
        manifest["selected_libero_mem_demonstrations"] = selected
        write_summary(path, manifest)
    return {"status": "completed", **plan}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("retriever", "training-memory", "support-memory"), required=True)
    parser.add_argument("--fold", choices=("A", "B"), required=True)
    parser.add_argument("--retriever-path", type=Path, required=True)
    parser.add_argument("--auxiliary-root", type=Path, required=True)
    parser.add_argument("--datasets-root", type=Path, default=RetrievalConfig.datasets_root)
    parser.add_argument("--base-model", type=Path, default=DEFAULT_BASE)
    parser.add_argument("--source-audit", type=Path)
    parser.add_argument(
        "--history-cache-root",
        type=Path,
        help="Opt in to FrameSamp history: fold_a/fold_b plus spatial/object/goal/long caches",
    )
    parser.add_argument("--memory-config", type=Path, default=DEFAULT_MEMORY_CONFIG)
    parser.add_argument("--reuse-memory", type=Path, help="Reuse a compatible existing bank's non-key payload")
    parser.add_argument(
        "--support-history-cache",
        type=Path,
        help="Optional full/selected support feature cache; defaults inside the new retriever root",
    )
    parser.add_argument("--memory-name", help="Override bank output stem, e.g. for a capped smoke build")
    parser.add_argument("--gpu-memory-fraction", type=float)
    parser.add_argument("--hard-negative-export", type=Path)
    parser.add_argument(
        "--hard-negative-pool", choices=("visual_time", "visual_time_action"), default="visual_time"
    )
    parser.add_argument("--hard-negative-anchor-scope", choices=("common", "selected"), default="common")
    for name in ("hard_negative_budget", "hard_negatives_per_anchor"):
        parser.add_argument("--" + name.replace("_", "-"), type=int, default=getattr(RetrievalConfig, name))
    for name in ("hard_negative_weight", "hard_negative_temperature", "hard_negative_margin"):
        parser.add_argument("--" + name.replace("_", "-"), type=float, default=getattr(RetrievalConfig, name))
    for name in (
        "seed",
        "num_iterations",
        "num_trajs",
        "num_frames",
        "num_workers",
        "num_trajs_per_task",
        "frame_stride",
        "batch_size",
    ):
        parser.add_argument("--" + name.replace("_", "-"), type=int, default=getattr(RetrievalConfig, name))
    parser.add_argument("--max-frames-per-demo", type=int)
    parser.add_argument("--dry-run", action="store_true")
    print(json.dumps(run_retrieval(RetrievalConfig(**vars(parser.parse_args(argv)))), indent=2))


if __name__ == "__main__":
    main()
