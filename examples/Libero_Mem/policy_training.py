"""Fold-aware LIBERO-Mem recipe for the existing RA-VLA policy trainer."""

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess
import sys

from examples.Libero_Mem.retrieval import RetrievalConfig, retrieval_plan
from examples.Libero_Mem.selection import REPO, file_hash, write_summary
from examples.Libero_Mem.training import DEFAULT_BASE
from gr00t.utils.checkpoint import complete_checkpoint
from gr00t.rag.history import (
    HISTORY_INTEGRATIONS,
    history_training_spec,
    policy_history_spec,
    staged_cross_attention_split,
)
from gr00t.rag.policy_recipe import policy_recipe, validate_resume_budget


@dataclass(frozen=True)
class PolicyTrainingConfig:
    fold: str
    retriever_path: Path
    output_dir: Path
    auxiliary_root: Path
    datasets_root: Path = Path("/mnt/data/vhoangth2/datasets")
    base_model: Path = DEFAULT_BASE
    memory_path: Path | None = None
    seed: int = 42
    max_steps: int = 40000
    save_steps: int = 10000
    batch_size: int = 32
    num_workers: int = 2
    k: int = 1
    margin: float = 0.01
    lambda_: float = 0.1
    allow_smoke_memory: bool = False
    resume_from_checkpoint: Path | None = None
    extend_training: bool = False
    wandb_mode: str = "offline"
    wandb_project: str = "icl-vla-uncertainty"
    wandb_name: str | None = None
    dry_run: bool = False
    gpu_memory_fraction: float | None = None
    offload_bank_features: bool = False
    history_integration: str | None = None
    training_recipe: str = "legacy"
    scheduler_steps: int | None = None
    warmup_steps: int | None = None
    flow_init: str = "retrieved"


def policy_training_plan(config):
    if config.extend_training and config.resume_from_checkpoint is None:
        raise ValueError("extend_training requires resume_from_checkpoint")
    if config.flow_init not in ("retrieved", "gaussian"):
        raise ValueError("flow_init must be retrieved or gaussian")
    optimization = policy_recipe(
        config.training_recipe,
        scheduler_steps=config.scheduler_steps,
        warmup_steps=config.warmup_steps,
    )
    if optimization["scheduler_steps"] is not None and config.max_steps > optimization["scheduler_steps"]:
        raise ValueError("Training max_steps exceeds scheduler_steps")
    for name in ("max_steps", "save_steps", "batch_size", "k"):
        if type(getattr(config, name)) is not int or getattr(config, name) < 1:
            raise ValueError(f"{name} must be a positive integer")
    if config.batch_size % 2 or config.num_workers < 0 or not 0 <= config.seed < 2**32:
        raise ValueError("Use even batches and nonnegative workers/valid seed")
    if config.allow_smoke_memory and config.max_steps > 10:
        raise ValueError("Smoke memory requires max_steps <= 10")
    if config.wandb_mode not in ("offline", "online", "disabled"):
        raise ValueError("Invalid wandb_mode")
    if config.gpu_memory_fraction is not None and not 0 < config.gpu_memory_fraction <= 1:
        raise ValueError("gpu_memory_fraction must be in (0,1]")
    root = config.retriever_path.expanduser().resolve(strict=True)
    trained_protocol = json.loads((root / "libero_mem_protocol.json").read_text())
    recipe = retrieval_plan(
        RetrievalConfig(
            stage="training-memory",
            fold=config.fold,
            retriever_path=root,
            auxiliary_root=config.auxiliary_root,
            datasets_root=config.datasets_root,
            base_model=config.base_model,
            seed=trained_protocol["retriever_seed"],
            dry_run=True,
        )
    )
    memory = (config.memory_path or root / "libero_mem_train.pt").expanduser().resolve(strict=True)
    manifest_path = memory.with_suffix(".json")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("status") != "complete" or manifest["plan"]["key_type"] != "instruction":
        raise ValueError("Expected complete instruction-keyed training banks")
    if manifest["plan"]["is_smoke_sample"] and not config.allow_smoke_memory:
        raise ValueError("Use full training banks; capped banks require allow_smoke_memory")
    if memory.stat().st_size != manifest["output"]["bytes"]:
        raise ValueError("Training bank size changed")
    expected_keys = {task for dataset in recipe["protocol"]["datasets"] for task in dataset["tasks"]}
    if set(manifest["candidate_counts"]) != expected_keys:
        raise ValueError("Training banks must cover exactly the training fold and all auxiliary tasks")
    if any(count < config.k for count in manifest["candidate_counts"].values()):
        raise ValueError("Training bank has fewer than k candidates")
    for source in manifest["retriever"]:
        if file_hash(root / Path(source["path"]).name) != source["sha256"]:
            raise ValueError("Training banks were encoded with a different retriever or normalization")
    expected_metadata = [
        {
            Path(name).name: digest
            for name, digest in dataset["metadata_sha256"].items()
            if Path(name).name in ("info.json", "episodes.jsonl", "tasks.jsonl", "modality.json")
        }
        for dataset in recipe["protocol"]["datasets"]
    ]
    actual_metadata = [
        {Path(item["path"]).name: item["sha256"] for item in dataset["metadata"]}
        for dataset in manifest["plan"]["datasets"]
    ]
    if actual_metadata != expected_metadata:
        raise ValueError("Training bank source datasets differ from the retriever recipe")
    history = trained_protocol.get("history")
    integration = config.history_integration
    if integration is None and config.resume_from_checkpoint is not None:
        saved_config = json.loads((config.resume_from_checkpoint / "config.json").read_text())
        integration = saved_config.get("ravla_history_integration", "concat")
    integration = integration or "concat"
    inner_dim = None
    if integration == "modulation" and history:
        base_config = json.loads((config.base_model / "config.json").read_text())
        dit = base_config["action_head_cfg"]["diffusion_model_cfg"]
        inner_dim = dit.get("num_attention_heads", 8) * dit.get("attention_head_dim", 64)
    policy_history = policy_history_spec(history["config"] if history else None, integration, inner_dim=inner_dim)
    if integration == "staged":
        base_config = json.loads((config.base_model / "config.json").read_text())
        staged_cross_attention_split(base_config["action_head_cfg"]["diffusion_model_cfg"])
    if history:
        if (
            manifest.get("history") != history
            or manifest.get("libero_mem_protocol") != trained_protocol
            or json.loads((root / "config.json").read_text()).get("history_config") != history["config"]
        ):
            raise ValueError("History checkpoint, training bank and fold protocol differ")
        if (
            history_training_spec(
                [c["path"] for c in history["caches"]],
                history["config"],
                dataset_count=len(recipe["protocol"]["datasets"]),
            )
            != history
        ):
            raise ValueError("Training history cache provenance changed")
    output = config.output_dir.expanduser().absolute()
    if output.resolve().is_relative_to(root) or any(
        output.resolve().is_relative_to(Path(dataset["path"])) for dataset in recipe["protocol"]["datasets"]
    ):
        raise ValueError("Policy output must be outside retriever and dataset directories")
    protocol = {
        "version": 1,
        "retriever_protocol": recipe["protocol"],
        "memory_path": str(memory),
        "memory_manifest_sha256": file_hash(manifest_path),
        "policy_seed": config.seed,
        "max_steps": config.max_steps,
        "batch_size": config.batch_size,
        "primary_sampling": "epoch",
        "primary_probability": 0.5,
        "augmentation_rng": "per_sample_epoch_position_seed",
        "is_smoke_run": config.allow_smoke_memory,
    }
    if history:
        protocol.update(
            version={"concat": 2, "modulation": 3, "staged": 4}[integration], history_policy=policy_history
        )
    if config.training_recipe != "legacy" or config.scheduler_steps is not None or config.warmup_steps is not None:
        protocol["optimization_recipe"] = optimization
    if config.flow_init != "retrieved":
        protocol["flow_init"] = config.flow_init
    if config.resume_from_checkpoint is not None:
        checkpoint = config.resume_from_checkpoint.expanduser().resolve(strict=True)
        if not complete_checkpoint(checkpoint) or not (checkpoint / "training_state.pt").is_file():
            raise ValueError("Resume requires a complete policy checkpoint with optimizer/RNG state")
        saved = json.loads((checkpoint.parent / "policy_protocol.json").read_text())
        if {**saved, "max_steps": config.max_steps} != protocol:
            raise ValueError("Resume policy protocol changed")
        validate_resume_budget(
            saved["max_steps"],
            config.max_steps,
            allow_extension=config.extend_training,
            scheduler_steps=optimization["scheduler_steps"],
        )
        if config.max_steps > saved["max_steps"] and output.resolve() == checkpoint.parent:
            raise ValueError("Use a separate output directory when extending training")
    elif (output / "training_config.json").exists() or list(output.glob("checkpoint*")):
        raise FileExistsError("Choose a fresh output_dir or explicitly resume")
    if (output / "policy_protocol.json").exists():
        if (
            config.resume_from_checkpoint is None
            or json.loads((output / "policy_protocol.json").read_text()) != protocol
        ):
            raise FileExistsError(
                "Output already contains a policy protocol; explicitly resume or use a fresh directory"
            )
    command = [
        sys.executable,
        "-u",
        "-m",
        "scripts.rag.3_train_ravla",
        "--dataset-paths",
        *[dataset["path"] for dataset in recipe["protocol"]["datasets"]],
        "--retriever-path",
        str(root),
        "--memory-path",
        str(memory),
        "--data-config",
        recipe["protocol"]["data_config"],
        "--pretrained-model-path",
        recipe["protocol"]["base_model"],
        "--vla-path",
        str(output),
        "--seed",
        str(config.seed),
        "--dataset-weights",
        "1",
        ".25",
        ".25",
        ".25",
        ".25",
        "--balanced-primary-batches",
        "--primary-sampling",
        "epoch",
        "--mask-padding",
        "True",
        "--batch-size",
        str(config.batch_size),
        "--max-steps",
        str(config.max_steps),
        "--save-steps",
        str(config.save_steps),
        "--num-workers",
        str(config.num_workers),
        "--k",
        str(config.k),
        "--margin",
        str(config.margin),
        "--lambda-",
        str(config.lambda_),
        "--wandb-mode",
        config.wandb_mode,
        "--wandb-project",
        config.wandb_project,
        "--wandb-name",
        config.wandb_name or output.name,
    ]
    if config.num_workers:
        command += ["--dataloader-multiprocessing-context", "spawn"]
    command += ["--training-recipe", config.training_recipe]
    command += ["--flow-init", config.flow_init]
    if config.scheduler_steps is not None:
        command += ["--scheduler-steps", str(config.scheduler_steps)]
    if config.warmup_steps is not None:
        command += ["--warmup-steps", str(config.warmup_steps)]
    if history:
        command += ["--history-caches", *[c["path"] for c in history["caches"]]]
        command += ["--history-integration", integration]
    if config.gpu_memory_fraction is not None:
        command += ["--gpu-memory-fraction", str(config.gpu_memory_fraction)]
    if config.offload_bank_features:
        command += ["--offload-bank-features"]
    if config.allow_smoke_memory:
        command += ["--allow-smoke-memory"]
    if config.resume_from_checkpoint is not None:
        command += ["--resume-from-checkpoint", str(checkpoint)]
    if config.extend_training:
        command += ["--extend-training"]
    return {"protocol": protocol, "command": command}


def run_policy_training(config):
    plan = policy_training_plan(config)
    if config.dry_run:
        return {"status": "dry_run", **plan}
    output = config.output_dir.expanduser().absolute()
    output.mkdir(parents=True, exist_ok=True)
    if not (output / "policy_protocol.json").exists():
        write_summary(output / "policy_protocol.json", plan["protocol"])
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
    print(f"Policy log: {output / 'policy.log'}", flush=True)
    with (output / "policy.log").open("a" if config.resume_from_checkpoint else "w") as log:
        subprocess.run(plan["command"], env=env, cwd=REPO, stdout=log, stderr=subprocess.STDOUT, check=True)
    return {"status": "completed", **plan}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", choices=("A", "B"), required=True)
    for name in ("retriever_path", "output_dir", "auxiliary_root"):
        parser.add_argument("--" + name.replace("_", "-"), type=Path, required=True)
    for name in ("datasets_root", "base_model", "memory_path", "resume_from_checkpoint"):
        parser.add_argument("--" + name.replace("_", "-"), type=Path, default=getattr(PolicyTrainingConfig, name))
    for name in ("seed", "max_steps", "save_steps", "batch_size", "num_workers", "k"):
        parser.add_argument("--" + name.replace("_", "-"), type=int, default=getattr(PolicyTrainingConfig, name))
    parser.add_argument("--margin", type=float, default=PolicyTrainingConfig.margin)
    parser.add_argument("--lambda", dest="lambda_", type=float, default=PolicyTrainingConfig.lambda_)
    parser.add_argument("--wandb-mode", choices=("online", "offline", "disabled"), default="offline")
    parser.add_argument("--wandb-project", default=PolicyTrainingConfig.wandb_project)
    parser.add_argument("--wandb-name")
    parser.add_argument("--allow-smoke-memory", action="store_true")
    parser.add_argument("--extend-training", action="store_true")
    parser.add_argument("--gpu-memory-fraction", type=float)
    parser.add_argument("--offload-bank-features", action="store_true")
    parser.add_argument("--history-integration", choices=HISTORY_INTEGRATIONS, default=None)
    parser.add_argument("--training-recipe", choices=("legacy", "gr00t"), default="legacy")
    parser.add_argument("--scheduler-steps", type=int)
    parser.add_argument("--warmup-steps", type=int)
    parser.add_argument("--flow-init", choices=("retrieved", "gaussian"), default="retrieved")
    parser.add_argument("--dry-run", action="store_true")
    print(json.dumps(run_policy_training(PolicyTrainingConfig(**vars(parser.parse_args(argv)))), indent=2))


if __name__ == "__main__":
    main()
