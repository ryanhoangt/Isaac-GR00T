"""Train GL-VLA from GR00T base using a recorded G/O/S support bank."""

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import shutil
from time import perf_counter
from typing import Literal

import torch
from torch.nn.utils import clip_grad_norm_
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
import tyro

from gr00t.data.schema import EmbodimentTag
from gr00t.experiment.data_config import load_data_config
from gr00t.rag.global_training import (
    ManifestQueryDataset,
    inspect_training_sources,
    split_query_trajectories,
    validate_support_bank,
)
from gr00t.rag.ravla import RAVLA, RAVLADataCollator
from gr00t.rag.retriever import RetrieverWrapperWithHead
from gr00t.rag.support_memory import validate_support_manifest
from gr00t.rag.utils import seed_everything
from gr00t.rag.video_dataset import BoundedLeRobotVideoDataset


@dataclass
class ArgsConfig:
    support_dir: Path
    retriever_path: Path
    output_dir: Path
    pretrained_model_path: Path | None = None
    seed: int = 42
    cuda: int = 0
    batch_size: int = 32
    num_epochs: int = 3
    num_workers: int = 2
    video_cache_size: int = 2
    learning_rate: float = 2e-4
    weight_decay: float = 1e-5
    max_norm: float = 1.0
    margin: float = 0.01
    adherence_weight: float = 0.1
    delta_weight: float = 0.1
    validation_trajs_per_task: int = 1
    max_validation_batches: int | None = None
    max_steps: int | None = None
    save_every_epochs: int = 1
    log_freq: int = 20
    wandb_enable: bool = True
    wandb_project: str = "icl-vla-uncertainty"
    wandb_entity: str | None = None
    wandb_name: str | None = None
    wandb_group: str = "libero_long_loso"
    wandb_mode: Literal["online", "offline", "disabled"] | None = None


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, default=str) + "\n")


def make_datasets(manifest, metadata, cache_size, training):
    data_config = load_data_config("examples.Libero.custom_data_config:LiberoDataConfig")
    datasets = []
    for source in manifest["datasets"]:
        path = Path(source["path"])
        if not (path / "meta/stats.json").is_file():
            raise FileNotFoundError(f"Existing dataset statistics required: {path}")
        transforms = data_config.transform()
        dataset = BoundedLeRobotVideoDataset(
            dataset_path=path,
            modality_configs=data_config.modality_config(),
            embodiment_tag=EmbodimentTag("new_embodiment"),
            transforms=transforms,
            video_backend="torchvision_av",
            cache_size=cache_size,
        )
        dataset.set_transforms_metadata(metadata[dataset.tag])
        if training:
            transforms.train()
        else:
            transforms.eval()
            transforms.transforms[-1].train()  # Emit target actions without video augmentation.
        transforms.transforms[-1].language_dropout_prob = 0.0
        datasets.append(dataset)
    return datasets


def make_loader(dataset, config, training):
    return DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=training,
        drop_last=False,
        num_workers=config.num_workers,
        collate_fn=RAVLADataCollator(),
        generator=torch.Generator().manual_seed(config.seed),
        **(
            {"multiprocessing_context": "spawn", "prefetch_factor": 1, "persistent_workers": True}
            if config.num_workers
            else {}
        ),
    )


def initialize_model(base, config, memory, cache, device):
    # Start from base, not from either the authors' or our trained RA-VLA.
    vla = RAVLA.from_pretrained(
        str(base),
        torch_dtype=torch.bfloat16,
        device_map=device,
        margin=config.margin,
        lambda_=config.adherence_weight,
    )
    vla.backbone.requires_grad_(False)
    # Keep trainable master parameters/Adam states in FP32, with BF16 autocast
    # for forwards. The frozen backbone and frozen retriever remain BF16.
    vla.action_head.float()
    vla.init_new_weights()  # The local RA-VLA layers are new when starting from base.
    vla.enable_global_context()
    vla.enable_delta_reconstruction(weight=config.delta_weight)
    vla.config.training_initialization = {"kind": "gr00t_base", "path": str(base.resolve())}
    vla.compute_dtype = vla.config.compute_dtype = "bfloat16"
    retriever = (
        RetrieverWrapperWithHead.from_pretrained(
            str(config.retriever_path),
            torch_dtype=torch.bfloat16,
            device_map=device,
        )
        .eval()
        .requires_grad_(False)
    )
    vla.set_retrieval_components(retriever, memory, 1)
    vla.set_global_memory(cache)
    return vla.train()


@torch.no_grad()
def validate(vla, loader, config):
    if loader is None:
        return {}
    was_training = vla.training
    vla.eval()
    totals, count = {}, 0
    try:
        # Reuse validation noise across checkpoints without changing train RNG.
        with torch.random.fork_rng(devices=[config.cuda]):
            torch.manual_seed(config.seed + 1000)
            for index, inputs in enumerate(loader):
                if config.max_validation_batches is not None and index >= config.max_validation_batches:
                    break
                batch_size = len(inputs["state"])
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    losses = vla(inputs)
                if not torch.isfinite(losses.loss):
                    raise FloatingPointError("Non-finite validation loss")
                for name, value in losses.items():
                    totals[name] = totals.get(name, 0.0) + float(value) * batch_size
                count += batch_size
    finally:
        vla.train(was_training)
    return {f"validation/{name}": value / count for name, value in totals.items()}


def save_checkpoint(vla, config, name, state):
    path = config.output_dir / name
    path.mkdir()
    vla.save_pretrained(path)
    for filename in ("metadata.pt", "training_config.json", "support_manifest.json", "training_split.json"):
        shutil.copyfile(config.output_dir / filename, path / filename)
    write_json(path / "training_state.json", state)
    print(f"Saved {path}", flush=True)
    return str(path.resolve())


def _train(config, manifest, base, run):
    seed_everything(config.seed)
    device = torch.device(f"cuda:{config.cuda}")
    cache = torch.load(config.support_dir / "global_features.pt", map_location="cpu", weights_only=True)
    cpu_memory = torch.load(config.support_dir / "memory.pt", map_location="cpu", weights_only=True, mmap=True)
    validate_support_bank(manifest, cpu_memory, cache)
    metadata = torch.load(config.support_dir / "metadata.pt", map_location="cpu", weights_only=False)
    train_datasets = make_datasets(manifest, metadata, config.video_cache_size, True)
    validate_support_manifest(manifest, train_datasets)
    split = split_query_trajectories(manifest, config.validation_trajs_per_task, config.seed)
    write_json(config.output_dir / "training_split.json", split)
    train_dataset = ManifestQueryDataset(train_datasets, manifest, split["train"])
    train_loader = make_loader(train_dataset, config, True)
    validation_dataset, validation_loader = None, None
    if config.validation_trajs_per_task:
        validation_datasets = make_datasets(manifest, metadata, config.video_cache_size, False)
        validation_dataset = ManifestQueryDataset(validation_datasets, manifest, split["validation"])
        validation_loader = make_loader(validation_dataset, config, False)
    if not len(train_loader):
        raise ValueError("No training query frames")
    total_steps = min(
        config.max_steps or config.num_epochs * len(train_loader), config.num_epochs * len(train_loader)
    )
    memory = {
        task: {name: value.to(device) for name, value in local.items()} for task, local in cpu_memory.items()
    }
    del cpu_memory
    vla = initialize_model(base, config, memory, cache, device)
    # Global module initialization must not shift training noise/augmentation RNG.
    seed_everything(config.seed)
    parameters = [p for p in vla.parameters() if p.requires_grad]
    optimizer = AdamW(parameters, lr=config.learning_rate, weight_decay=config.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, total_steps)
    summary = {
        "initialization": "gr00t_base",
        "base_model": str(base),
        "total_steps": total_steps,
        "train_query_frames": len(train_dataset),
        "validation_query_frames": len(validation_dataset) if validation_dataset is not None else 0,
        "trainable_parameters": sum(p.numel() for p in parameters),
        "backbone_frozen": not any(p.requires_grad for p in vla.backbone.parameters()),
        "retriever_frozen": not any(p.requires_grad for p in vla.retriever[0].parameters()),
    }
    if run is not None:
        run.config.update(summary)
    print(json.dumps(summary), flush=True)
    global_step, last_saved_step, checkpoint = 0, 0, None
    start = perf_counter()
    with (config.output_dir / "metrics.jsonl").open("w") as metrics_file:

        def log(metrics):
            metrics_file.write(json.dumps(metrics) + "\n")
            metrics_file.flush()
            if run is not None:
                run.log(metrics)

        for epoch in range(1, config.num_epochs + 1):
            for batch_index, inputs in enumerate(train_loader):
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    losses = vla(inputs)
                if not torch.isfinite(losses.loss):
                    raise FloatingPointError("Non-finite training loss")
                losses.loss.backward()
                grad_norm = clip_grad_norm_(parameters, config.max_norm, error_if_nonfinite=True)
                learning_rate = optimizer.param_groups[0]["lr"]
                optimizer.step()
                scheduler.step()
                global_step += 1
                if global_step == 1 or global_step % config.log_freq == 0 or global_step == total_steps:
                    metrics = {f"train/{name}": float(value.detach()) for name, value in losses.items()}
                    metrics.update(
                        {
                            "global_step": global_step,
                            "epoch": epoch,
                            "train/learning_rate": learning_rate,
                            "train/grad_norm": float(grad_norm),
                            "train/weighted_delta_loss": config.delta_weight * float(losses.delta_loss.detach()),
                            "global/gate_abs_mean": float(
                                torch.stack(
                                    [
                                        layer.gate.detach().tanh().abs()
                                        for layer in vla.action_head.model.global_attentions.values()
                                    ]
                                ).mean()
                            ),
                            "global/perceiver_projection_grad_norm": float(
                                vla.action_head.global_perceiver.input_projection.weight.grad.norm()
                            ),
                        }
                    )
                    log(metrics)
                    print(
                        f"Step {global_step}/{total_steps}: action={metrics['train/action_loss']:.5f} "
                        f"delta={metrics['train/delta_loss']:.5f} total={metrics['train/loss']:.5f}",
                        flush=True,
                    )
                if global_step >= total_steps:
                    break
            log({"global_step": global_step, "epoch": epoch, **validate(vla, validation_loader, config)})
            state = {"global_step": global_step, "epoch": epoch}
            completed_epoch = batch_index + 1 == len(train_loader)
            if completed_epoch and epoch % config.save_every_epochs == 0:
                checkpoint = save_checkpoint(vla, config, f"checkpoint_{epoch}", state)
                last_saved_step = global_step
            if global_step >= total_steps:
                break
        if last_saved_step != global_step:
            checkpoint = save_checkpoint(vla, config, f"checkpoint_step_{global_step}", state)
    summary.update(
        {
            "global_step": global_step,
            "last_checkpoint": checkpoint,
            "seconds": perf_counter() - start,
            "gpu_peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 1024**3,
        }
    )
    write_json(config.output_dir / "summary.json", summary)
    if run is not None:
        run.summary.update(summary)


def main(config):
    positive = (
        config.batch_size,
        config.num_epochs,
        config.video_cache_size,
        config.save_every_epochs,
        config.log_freq,
        config.learning_rate,
        config.max_norm,
    )
    if min(positive) <= 0 or config.num_workers < 0 or config.validation_trajs_per_task < 0:
        raise ValueError("Invalid training counts or learning rate")
    if any(value is not None and value < 1 for value in (config.max_steps, config.max_validation_batches)):
        raise ValueError("Optional step limits must be positive")
    if not torch.cuda.is_available():
        raise RuntimeError("Run training on an allocated GPU node; CUDA is required")
    manifest, base = inspect_training_sources(
        config.support_dir, config.retriever_path, config.pretrained_model_path
    )
    if config.output_dir.exists() and any(config.output_dir.iterdir()):
        raise FileExistsError("Use a fresh output directory")
    config.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(
        config.output_dir / "training_config.json",
        {
            **asdict(config),
            "base_model": str(base),
            "initialization": "gr00t_base",
            "precision": "bf16_frozen_backbone_fp32_trainable_head_amp_bf16",
        },
    )
    shutil.copyfile(config.support_dir / "metadata.pt", config.output_dir / "metadata.pt")
    shutil.copyfile(config.support_dir / "support_manifest.json", config.output_dir / "support_manifest.json")
    run, exit_code = None, 1
    try:
        if config.wandb_enable:
            import wandb

            run = wandb.init(
                project=config.wandb_project,
                entity=config.wandb_entity,
                name=config.wandb_name or config.output_dir.name,
                group=config.wandb_group,
                mode=config.wandb_mode,
                dir=str(config.output_dir.resolve()),
                config=json.loads((config.output_dir / "training_config.json").read_text()),
            )
            run.define_metric("global_step")
            for prefix in ("train", "validation", "global"):
                run.define_metric(f"{prefix}/*", step_metric="global_step")
        _train(config, manifest, base, run)
        exit_code = 0
    finally:
        if run is not None:
            run.finish(exit_code=exit_code)


if __name__ == "__main__":
    main(tyro.cli(ArgsConfig))
