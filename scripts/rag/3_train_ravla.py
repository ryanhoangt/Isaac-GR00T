"""Train RA-VLA with validated demo memory and optional bounded step runs."""

from dataclasses import asdict, dataclass, field
import json
import math
import os
from pathlib import Path
from time import perf_counter
from typing import List, Literal

import torch
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader
from tqdm import tqdm
import tyro

from gr00t.data.dataset import CachedLeRobotSingleDataset
from gr00t.data.schema import EmbodimentTag
from gr00t.experiment.data_config import load_data_config
from gr00t.rag.data import FramePathsMixtureDataset, PolicyFrameMixtureDataset
from gr00t.rag.policy_checkpoint import (
    ResumableSampler,
    read_resume_state,
    restore_rng,
    resume_metrics,
    save_policy_checkpoint,
)
from gr00t.rag.ravla import RAVLADataCollator, RAVLA
from gr00t.rag.policy_recipe import build_policy_optimizer, policy_recipe
from gr00t.rag.retriever import RetrieverWrapperWithHead
from gr00t.rag.training import (
    load_training_memory,
    resolve_policy_config,
    resolve_training_history,
    set_training_metadata,
)
from gr00t.rag.utils import seed_everything, get_elapsed_time, log_message
from gr00t.rag.video_dataset import BoundedLeRobotVideoDataset

EMBODIMENT_TAG = "new_embodiment"
VIDEO_BACKEND = "torchvision_av"


@dataclass
class ArgsConfig:
    seed: int = 0
    cuda: int = 0
    dataset_paths: List[str] = field(default_factory=list)
    retriever_path: str = "models/retriever/default"
    memory_name: str = "memory"
    memory_path: str | None = None
    data_config: str | None = None
    pretrained_model_path: str | None = None
    task_map: str | None = None
    vla_path: str = "models/ravla/default"

    dataset_weights: List[float] | None = None
    balanced_primary_batches: bool = False
    primary_sampling: Literal["replacement", "epoch"] = "replacement"
    dataloader_multiprocessing_context: Literal["spawn", "fork", "forkserver"] | None = None
    mask_padding: bool | None = None
    allow_smoke_memory: bool = False
    """Permit capped memory only for explicitly bounded runs of at most ten steps."""
    save_steps: int | None = None
    resume_from_checkpoint: str | None = None
    extend_training: bool = False
    """Allow a larger stopping budget with unchanged fixed LR schedule, into a separate output."""

    k: int = 1
    margin: float = 0.01
    lambda_: float = 0.1
    batch_size: int = 32
    num_epochs: int = 3
    max_steps: int | None = None
    """Positive optimizer-step budget overriding num_epochs; useful for smoke tests."""
    num_workers: int = 2
    cache_video: bool = False
    video_cache_size: int = 2
    history_caches: List[str] | None = None
    """History cache per training source; inferred from a history retriever if omitted."""
    history_integration: Literal["concat", "modulation", "staged"] | None = None
    """Default concat for fresh history runs; infer saved mode when resuming."""
    flow_init: Literal["retrieved", "gaussian"] = "retrieved"
    """Flow source distribution, saved with policy weights for automatic inference reload."""
    gpu_memory_fraction: float | None = None
    offload_bank_features: bool = False
    """Keep frozen bank contexts on CPU; transfer selected rows during prepare_input."""
    training_recipe: Literal["legacy", "gr00t"] = "legacy"
    """gr00t uses FP32 trainable weights, BF16 autocast and the GR00T AdamW recipe."""
    learning_rate: float | None = None
    scheduler_steps: int | None = None
    """LR horizon independent of max_steps; gr00t defaults to 40000."""
    warmup_steps: int | None = None
    """gr00t defaults to 2000, even for a shorter diagnostic run."""
    weight_decay: float = 1e-5
    max_norm: float = 1.0
    save_start_epoch: int = 1
    save_interval: int = 1

    wandb_enable: bool = True
    wandb_project: str = "icl-vla-uncertainty"
    wandb_entity: str | None = None
    wandb_name: str | None = None
    wandb_group: str | None = None
    wandb_mode: Literal["online", "offline", "disabled"] | None = None
    log_freq: int = 20


def main(config: ArgsConfig):
    recipe = policy_recipe(
        config.training_recipe,
        learning_rate=config.learning_rate,
        scheduler_steps=config.scheduler_steps,
        warmup_steps=config.warmup_steps,
    )
    config.learning_rate = recipe["learning_rate"]
    if recipe["scheduler_steps"] is not None and (config.max_steps or 0) > recipe["scheduler_steps"]:
        raise ValueError("Training max_steps exceeds scheduler_steps")
    if config.log_freq < 1:
        raise ValueError("log_freq must be positive")
    if (
        not config.dataset_paths
        or min(
            config.batch_size,
            config.num_epochs,
            config.video_cache_size,
            config.save_start_epoch,
            config.save_interval,
        )
        < 1
    ):
        raise ValueError("Supply datasets and positive batch/epoch/cache/save counts")
    if config.num_workers < 0 or config.cuda < 0 or not 1 <= config.k <= 8:
        raise ValueError("Invalid workers/GPU index; k must be between 1 and 8")
    if config.max_steps is not None and config.max_steps < 1:
        raise ValueError("max_steps must be positive")
    if config.batch_size < 2 and config.lambda_ > 0:
        raise ValueError("Adherence training needs batch_size >= 2 for context replacement")
    if config.save_steps is not None and config.save_steps < 1:
        raise ValueError("save_steps must be positive")
    if config.allow_smoke_memory and not 0 < (config.max_steps or 0) <= 10:
        raise ValueError("Smoke memory requires an explicit max_steps <= 10")
    if config.dataset_weights is not None and (
        len(config.dataset_weights) != len(config.dataset_paths)
        or any(not math.isfinite(w) or w <= 0 for w in config.dataset_weights)
        or 1.0 not in config.dataset_weights
    ):
        raise ValueError("dataset_weights must match datasets, be positive and include weight 1")
    if config.primary_sampling == "epoch" and (
        not config.balanced_primary_batches or config.batch_size % 2 or config.task_map is not None
    ):
        raise ValueError("Epoch BC requires balanced, even batches and instruction-keyed data")
    if config.balanced_primary_batches and config.primary_sampling != "epoch":
        raise ValueError("Balanced policy training requires primary_sampling=epoch")
    output = Path(config.vla_path)
    if config.resume_from_checkpoint is None and (
        (output / "training_config.json").exists() or list(output.glob("checkpoint*"))
    ):
        raise FileExistsError("Training output already exists; choose a fresh --vla-path")
    manifest = resolve_policy_config(config)
    history = resolve_training_history(config, manifest)
    if config.gpu_memory_fraction is not None and not 0 < config.gpu_memory_fraction <= 1:
        raise ValueError("gpu_memory_fraction must be in (0,1]")
    resume_state = read_resume_state(config)
    if resume_state and resume_state.get("history_training_spec") != history:
        raise ValueError("Resume history cache/config provenance changed")
    output.mkdir(parents=True, exist_ok=True)
    run_config = {
        **asdict(config),
        "base_model": config.pretrained_model_path,
        "embodiment_tag": EMBODIMENT_TAG,
        "video_backend": VIDEO_BACKEND,
        "optimization_recipe": recipe,
    }
    if not (output / "training_config.json").exists():
        (output / "training_config.json").write_text(json.dumps(run_config, indent=2) + "\n")
    run = None
    exit_code = 1
    try:
        if config.wandb_enable:
            import wandb

            run = wandb.init(
                project=config.wandb_project,
                entity=config.wandb_entity,
                name=config.wandb_name or os.environ.get("WANDB_NAME") or output.name,
                group=config.wandb_group,
                mode=config.wandb_mode,
                dir=str(output.resolve()),
                config=run_config,
            )
            run.define_metric("global_step")
            run.define_metric("train/*", step_metric="global_step")
            run.define_metric("epoch")
            run.define_metric("epoch/*", step_metric="epoch")
        result = _train(config, run, resume_state, history=history)
        exit_code = 0
        return result
    finally:
        if run is not None:
            run.finish(exit_code=exit_code)


def _train(config: ArgsConfig, run=None, resume_state=None, history=None):
    # Logging initialization must not shift the training RNG stream.
    seed_everything(config.seed)
    started = perf_counter()
    device = torch.device(f"cuda:{config.cuda}" if torch.cuda.is_available() else "cpu")
    recipe = policy_recipe(
        config.training_recipe,
        learning_rate=config.learning_rate,
        scheduler_steps=config.scheduler_steps,
        warmup_steps=config.warmup_steps,
    )
    matched = config.training_recipe == "gr00t"
    if device.type == "cuda":
        torch.cuda.set_device(device)
        if matched:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        if config.gpu_memory_fraction is not None:
            torch.cuda.set_per_process_memory_fraction(config.gpu_memory_fraction, config.cuda)
        torch.cuda.reset_peak_memory_stats(device)
    data_config_cls = load_data_config(config.data_config)
    dataset_class = CachedLeRobotSingleDataset if config.cache_video else BoundedLeRobotVideoDataset
    dataset_kwargs = {} if config.cache_video else {"cache_size": config.video_cache_size}
    if history:
        from examples.Libero_Mem.memory_dataset import LiberoMemMemoryDataset

        dataset_class = LiberoMemMemoryDataset
    data_mixture = []
    for dataset_index, path in enumerate(config.dataset_paths):
        if history:
            dataset_kwargs = {
                "memory_cache": config.history_caches[dataset_index],
                "memory_config": history["config"],
                "video_cache_size": config.video_cache_size,
            }
        dataset = dataset_class(
            dataset_path=path,
            modality_configs=data_config_cls.modality_config(),
            transforms=data_config_cls.transform(),
            embodiment_tag=EmbodimentTag(EMBODIMENT_TAG),
            video_backend=VIDEO_BACKEND,
            **dataset_kwargs,
        )
        weight = config.dataset_weights[dataset_index] if config.dataset_weights is not None else 1.0
        data_mixture.append((dataset, weight))
    mixture_class = PolicyFrameMixtureDataset if config.primary_sampling == "epoch" else FramePathsMixtureDataset
    mixture = mixture_class(
        data_mixture=data_mixture,
        mode="train",
        metadata_config={"percentile_mixing_method": "weighted_average"},
        balance_dataset_weights=config.dataset_weights is None,
        seed=config.seed,
        **(
            {"balanced_primary_batches": True, "primary_sampling": "epoch"}
            if config.primary_sampling == "epoch"
            else {"memory_task_keys": True, "task_map": config.task_map}
        ),
    )
    set_training_metadata(mixture, config.retriever_path)
    mixture.save_metadata(config.vla_path)
    canonical = mixture.memory_key_type == "canonical_task"
    collator = RAVLADataCollator(require_memory_key=canonical)
    sampler = ResumableSampler(mixture, shuffle=True, seed=config.seed)
    loader_generator = torch.Generator()
    dataloader = DataLoader(
        mixture,
        batch_size=config.batch_size,
        sampler=sampler,
        generator=loader_generator,
        num_workers=config.num_workers,
        collate_fn=collator,
        drop_last=config.primary_sampling != "epoch",
        **(
            {
                "prefetch_factor": 1,
                **(
                    {"multiprocessing_context": config.dataloader_multiprocessing_context}
                    if config.dataloader_multiprocessing_context
                    else {}
                ),
            }
            if config.num_workers
            else {}
        ),
    )
    if len(dataloader) == 0:
        raise ValueError("No training batches; reduce batch_size or supply more data")
    steps_per_epoch = len(dataloader)
    total_steps = config.max_steps or config.num_epochs * steps_per_epoch
    epochs = math.ceil(total_steps / steps_per_epoch)
    if resume_state and (
        (
            resume_state["total_steps"] != total_steps
            and not (config.extend_training and total_steps > resume_state["total_steps"])
        )
        or resume_state["steps_per_epoch"] != steps_per_epoch
    ):
        raise ValueError("Resume data length or scheduler horizon changed")
    memory, memory_report = load_training_memory(config, mixture, device)
    output = Path(config.vla_path)
    if history:
        (output / "history_training.json").write_text(json.dumps(history, indent=2) + "\n")
    (output / "memory_validation.json").write_text(json.dumps(memory_report, indent=2) + "\n")
    retriever = (
        RetrieverWrapperWithHead.from_pretrained(
            config.retriever_path,
            torch_dtype=torch.bfloat16,
            device_map=device,
        )
        .eval()
        .requires_grad_(False)
    )
    vla = RAVLA.from_pretrained(
        config.resume_from_checkpoint or config.pretrained_model_path,
        # Load FP32 directly: casting BF16 weights back would lose pretrained precision.
        torch_dtype=torch.float32 if matched else torch.bfloat16,
        device_map=device,
        margin=config.margin,
        lambda_=config.lambda_,
        flow_init=config.flow_init,
        mask_padding=config.mask_padding if config.mask_padding is not None else canonical,
        **(
            {"history_config": history["config"], "history_integration": config.history_integration}
            if history
            else {}
        ),
    ).train()
    if matched:
        # Preserve the frozen BF16 encoder used to build existing banks/caches.
        vla.backbone.to(dtype=torch.bfloat16)
    vla.backbone.eval()
    if history:
        from gr00t.data.visual_features import memory_vision_signature, validate_memory_vision_signature

        signature = memory_vision_signature(
            vla.backbone.eagle_model, history["config"], compute_dtype="bfloat16", device_type=device.type
        )
        validate_memory_vision_signature(
            signature, history["encoder"], mismatch_context="Policy backbone differs from history encoder"
        )
    vla.set_retrieval_components(retriever, memory, config.k)
    if resume_state is None:
        vla.init_new_weights()
    vla.compute_dtype = vla.config.compute_dtype = "bfloat16"
    vla.config.ravla_memory_key_type = mixture.memory_key_type
    vla.config.ravla_data_config = config.data_config

    parameters = [p for p in vla.parameters() if p.requires_grad]
    if matched and any(p.dtype != torch.float32 for p in parameters):
        raise ValueError("GR00T recipe requires FP32 trainable policy weights")
    trainable = [(name, p) for name, p in vla.named_parameters() if p.requires_grad]
    tracked = next(
        ((name, p) for name, p in trainable if name.endswith("ret_action_encoder.weight")), trainable[0]
    )
    initial_parameter = tracked[1].detach().clone()
    retriever_sample = next(retriever.parameters())
    initial_retriever = retriever_sample.detach().clone()
    backbone_sample = next(vla.backbone.parameters())
    initial_backbone = backbone_sample.detach().clone()
    history_parameter = (
        (
            vla.action_head.memory_encoder.encoder_static.weight
            if config.history_integration == "modulation"
            else vla.action_head.history_context.image_projection.weight
        )
        if history
        else None
    )
    initial_history = history_parameter.detach().clone() if history else None
    modulation_parameter = (
        vla.action_head.model.transformer_blocks[0].memory_modulation.modulation.weight
        if history and config.history_integration == "modulation"
        else None
    )
    initial_modulation = modulation_parameter.detach().clone() if modulation_parameter is not None else None
    if any(p.requires_grad for p in vla.backbone.parameters()):
        raise ValueError("Cached memory requires a frozen policy backbone")
    optimizer, scheduler = build_policy_optimizer(
        parameters, recipe, total_steps=total_steps, weight_decay=config.weight_decay
    )
    if run is not None:
        run.config.update(
            {
                "steps_per_epoch": len(dataloader),
                "total_steps": total_steps,
                "trainable_parameters": sum(p.numel() for p in parameters),
                "device": str(device),
                "memory_key_type": mixture.memory_key_type,
            }
        )
    metrics_path = output / "metrics.jsonl"
    global_step, completed_epochs = 0, 0
    checkpoints = []
    last_values = {}
    first_epoch, skipped_batches = 1, 0
    if resume_state:
        if resume_state["memory_manifest_sha256"] != (memory_report.get("manifest") or {}).get("sha256"):
            raise ValueError("Resume memory manifest changed")
        optimizer.load_state_dict(resume_state["optimizer"])
        scheduler.load_state_dict(resume_state["scheduler"])
        global_step = resume_state["global_step"]
        completed_epochs = resume_state["completed_epochs"]
        first_epoch, skipped_batches = resume_state["epoch"], resume_state["batch_index"]
        if skipped_batches == steps_per_epoch:
            first_epoch, skipped_batches = first_epoch + 1, 0
        checkpoints = resume_state["checkpoints"]
        last_values = resume_state["last_values"]
        for existing in output.glob("checkpoint-*"):
            number = existing.name.removeprefix("checkpoint-")
            if number.isdigit() and int(number) > global_step:
                raise ValueError("Output contains later checkpoints; resume into a fresh vla_path")
        resume_metrics(metrics_path, global_step)
        restore_rng(resume_state["rng"])
        # Release the large CPU optimizer copy once its tensors have moved to the model device.
        del resume_state["optimizer"]
    if not metrics_path.exists():
        metrics_path.write_text("")

    def save(name, epoch, batch_index, completed):
        checkpoint = output / name
        published = str(checkpoint.resolve())
        save_policy_checkpoint(
            checkpoint,
            vla,
            mixture,
            optimizer,
            scheduler,
            config,
            global_step=global_step,
            completed_epochs=completed,
            epoch=epoch,
            batch_index=batch_index,
            total_steps=total_steps,
            steps_per_epoch=steps_per_epoch,
            checkpoints=[*checkpoints, published],
            last_values=last_values,
            memory_manifest_sha256=(memory_report.get("manifest") or {}).get("sha256"),
            history_training_spec=history,
        )
        checkpoints.append(published)
        if run is not None:
            run.summary["last_checkpoint"] = published

    print(
        f"Training {total_steps} optimizer steps; key_type={mixture.memory_key_type}; "
        f"memory_candidates={memory_report['candidates']}; batch_size={config.batch_size}",
        flush=True,
    )
    for epoch in range(first_epoch, epochs + 1):
        sampler.set_epoch(epoch - 1)
        sampler.offset = skipped_batches * config.batch_size
        loader_generator.manual_seed(config.seed + epoch - 1)
        start_time = perf_counter()
        sums = {"loss": 0.0, "mse_loss": 0.0, "margin_loss": 0.0}
        batches = 0
        for batch_index, inputs in enumerate(tqdm(dataloader), start=skipped_batches + 1):
            if global_step == 0 and isinstance(inputs, dict):
                (output / "first_batch.json").write_text(
                    json.dumps(
                        {
                            "tasks": inputs["tasks"],
                            "action_shape": list(inputs["action"].shape),
                            "state_shape": list(inputs["state"].shape),
                            "action_dimensions": inputs["action_mask"][0].any(0).nonzero().flatten().tolist(),
                            **(
                                {
                                    "history_image_shape": list(inputs["static_image_emb"].shape),
                                    "history_position_shape": list(inputs["static_pos_emb"].shape),
                                    "history_valid_tokens": inputs["static_mask"].sum(-1).tolist(),
                                }
                                if history
                                else {}
                            ),
                        },
                        indent=2,
                    )
                    + "\n"
                )
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=matched):
                losses = vla(inputs)
            values = {"loss": losses.loss, "mse_loss": losses.mse_loss, "margin_loss": losses.margin_loss}
            if not all(torch.isfinite(value).all() for value in values.values()):
                raise FloatingPointError(f"Non-finite training loss at step {global_step + 1}")
            learning_rate = optimizer.param_groups[0]["lr"]
            losses.loss.backward()
            grad_norm = clip_grad_norm_(parameters, config.max_norm, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            global_step += 1
            batches += 1
            last_values = {key: float(value.detach()) for key, value in values.items()}
            for key, value in last_values.items():
                sums[key] += value
            record = {
                "step": global_step,
                "epoch": epoch,
                **last_values,
                "learning_rate": learning_rate,
                "grad_norm": float(grad_norm),
            }
            with metrics_path.open("a") as file:
                file.write(json.dumps(record) + "\n")
            last_batch = batch_index == steps_per_epoch or global_step == total_steps
            if run is not None and (global_step == 1 or global_step % config.log_freq == 0 or last_batch):
                run.log(
                    {
                        "global_step": global_step,
                        "train/epoch": epoch - 1 + batch_index / steps_per_epoch,
                        **{f"train/{key}": value for key, value in last_values.items()},
                        "train/learning_rate": learning_rate,
                        "train/grad_norm": float(grad_norm),
                    }
                )
            if config.save_steps is not None and (
                global_step % config.save_steps == 0 or global_step == total_steps
            ):
                save(
                    f"checkpoint-{global_step}",
                    epoch,
                    batch_index,
                    completed_epochs + int(batch_index == steps_per_epoch),
                )
            if global_step >= total_steps:
                break
        full_epoch = batch_index == steps_per_epoch
        skipped_batches = 0
        sampler.offset = 0
        completed_epochs += int(full_epoch)
        elapsed = perf_counter() - start_time
        means = {key: value / batches for key, value in sums.items()}
        log_message(
            f"[Epoch {epoch}/{epochs}] Loss: {means['loss']:.4f} | "
            f"{get_elapsed_time(start_time, perf_counter())} | steps={global_step}",
            config.vla_path,
        )
        if run is not None:
            run.log(
                {
                    "global_step": global_step,
                    "epoch": epoch,
                    **{f"epoch/{key}": value for key, value in means.items()},
                    "epoch/seconds": elapsed,
                }
            )
            run.summary.update({"completed_epochs": completed_epochs, "global_step": global_step})
        scheduled = full_epoch and epoch >= config.save_start_epoch and epoch % config.save_interval == 0
        if config.save_steps is None and (scheduled or global_step == total_steps):
            name = f"checkpoint_{epoch}" if full_epoch else f"checkpoint_step_{global_step}"
            save(name, epoch, batch_index, completed_epochs)
        if global_step >= total_steps:
            break
    report = {
        "optimizer_steps": global_step,
        "resumed_from": config.resume_from_checkpoint,
        "previous_step_budget": resume_state["total_steps"] if resume_state else None,
        "steps_per_epoch": steps_per_epoch,
        "primary_sampling": config.primary_sampling,
        "flow_init": config.flow_init,
        **({"history_integration": config.history_integration} if history else {}),
        "completed_epochs": completed_epochs,
        "partial_epoch": not full_epoch,
        "final_losses": last_values,
        "checkpoints": checkpoints,
        "tracked_parameter": tracked[0],
        "parameter_max_abs_change": float((tracked[1].detach() - initial_parameter).abs().max()),
        "history_image_weight_max_abs_change": float((history_parameter.detach() - initial_history).abs().max())
        if history
        else None,
        **(
            {
                "history_modulation_weight_max_abs_change": float(
                    (modulation_parameter.detach() - initial_modulation).abs().max()
                )
            }
            if modulation_parameter is not None
            else {}
        ),
        "retriever_frozen": not any(p.requires_grad for p in retriever.parameters()),
        "retriever_has_gradients": any(p.grad is not None for p in retriever.parameters()),
        "retriever_sample_unchanged": torch.equal(retriever_sample.detach(), initial_retriever),
        "backbone_frozen": not any(p.requires_grad for p in vla.backbone.parameters()),
        "backbone_has_gradients": any(p.grad is not None for p in vla.backbone.parameters()),
        "backbone_sample_unchanged": torch.equal(backbone_sample.detach(), initial_backbone),
        "gpu_peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 1024**3
        if device.type == "cuda"
        else None,
        "gpu_peak_reserved_gib": torch.cuda.max_memory_reserved(device) / 1024**3
        if device.type == "cuda"
        else None,
        "seconds": perf_counter() - started,
    }
    (output / "completed.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    main(tyro.cli(ArgsConfig))
