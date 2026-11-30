from typing import List
from dataclasses import dataclass, field, asdict
from time import perf_counter
import json
import math
from pathlib import Path
import tyro
from tqdm import tqdm

import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.nn.utils import clip_grad_norm_

from gr00t.experiment.data_config import load_data_config
from gr00t.data.schema import EmbodimentTag
from gr00t.data.dataset import CachedLeRobotSingleDataset
from gr00t.rag.video_dataset import BoundedLeRobotVideoDataset
from gr00t.model.transforms import DefaultDataCollator
from gr00t.model.gr00t_n1 import GR00T_N1_5

from gr00t.rag.data import FramePathsMixtureDataset, AlignedFramesBatchSampler
from gr00t.rag.retriever import get_config, RetrieverWrapperWithHead
from gr00t.rag.utils import seed_everything, get_elapsed_time, log_message
from gr00t.data.memory_config import DEFAULT_MEMORY_CONFIG
from gr00t.rag.history import history_training_spec
from gr00t.rag.hard_negative_training import (
    hard_negative_spec,
    training_recipe,
    load_training_index,
    HardNegativeBatchSampler,
    HardNegativeDataset,
    HardNegativeCollator,
    hard_negative_loss,
)

DATA_CONFIG = "examples.Libero.custom_data_config:LiberoDataConfig"
EMBODIMENT_TAG = "new_embodiment"
VIDEO_BACKEND = "torchvision_av"
PRETRAINED_VLA_PATH = "nvidia/GR00T-N1.5-3B"


@dataclass
class ArgsConfig:
    seed: int = 0
    cuda: int = 0

    dataset_paths: List[str] = field(default_factory=list)
    retriever_path: str = "models/retriever/default"
    data_config: str = DATA_CONFIG
    pretrained_model_path: str = PRETRAINED_VLA_PATH
    task_map: str | None = None
    """Episode-task index for one dataset; auto-load meta/episode_tasks.json when present."""

    dataset_weights: List[float] | None = None
    balanced_primary_groups: bool = False
    """Exactly half the demo-pair groups from the weight-1 primary dataset."""
    num_trajs: int = 10
    num_frames: int = 20
    num_iterations: int = 10 * 75  # 1 epoch ~ (30 * 50 / 2 / N_traj) iterations
    num_workers: int = 2
    cache_video: bool = False
    video_cache_size: int = 2
    history_caches: List[str] | None = None
    """Enable causal history using one frozen feature cache per dataset, in the same order."""
    memory_config: str = str(DEFAULT_MEMORY_CONFIG)
    hard_negative_export: str | None = None
    hard_negative_pool: str = "visual_time"
    hard_negative_anchor_scope: str = "common"
    hard_negative_budget: int = 32
    hard_negatives_per_anchor: int = 1
    hard_negative_weight: float = 0.1
    hard_negative_temperature: float = 0.1
    hard_negative_margin: float = 0.05
    gpu_memory_fraction: float | None = None

    hidden_size: int = 512
    num_attention_heads: int = 8
    intermediate_size: int = 1024
    num_hidden_layers: int = 2

    learning_rate: float = 1e-4
    weight_decay: float = 1e-5
    temperature: float = 1e-2
    max_norm: float = 1.0

    print_interval: int = 25


def main(config: ArgsConfig):
    if not config.dataset_paths:
        raise ValueError("Supply at least one --dataset-paths directory")
    if config.task_map is not None and len(config.dataset_paths) != 1:
        raise ValueError("An explicit --task-map requires a single --dataset-paths directory")
    if (
        min(
            config.num_trajs,
            config.num_frames,
            config.num_iterations,
            config.print_interval,
            config.video_cache_size,
        )
        < 1
    ):
        raise ValueError("Sampling, iteration, logging and cache counts must be positive")
    if config.num_workers < 0 or config.temperature <= 0:
        raise ValueError("num_workers must be nonnegative and temperature must be positive")
    if config.num_trajs * config.num_frames < 2:
        raise ValueError("Need at least two positive pairs per batch for contrastive negatives")
    if config.dataset_weights is not None and (
        len(config.dataset_weights) != len(config.dataset_paths)
        or any(not math.isfinite(w) or w <= 0 for w in config.dataset_weights)
        or 1.0 not in config.dataset_weights
    ):
        raise ValueError("dataset_weights must be positive, finite, match datasets and include weight 1")
    history_spec = history_training_spec(
        config.history_caches, config.memory_config, dataset_count=len(config.dataset_paths)
    )
    if history_spec and config.cache_video:
        raise ValueError("History datasets use bounded video caching; omit --cache-video")
    if (
        config.hard_negative_anchor_scope not in ("common", "selected")
        or min(config.hard_negative_budget, config.hard_negatives_per_anchor) < 1
        or not math.isfinite(config.hard_negative_weight)
        or config.hard_negative_weight <= 0
        or not math.isfinite(config.hard_negative_temperature)
        or config.hard_negative_temperature <= 0
        or not math.isfinite(config.hard_negative_margin)
        or config.hard_negative_margin < 0
    ):
        raise ValueError("Invalid mined-negative sampling/loss settings")
    mined_spec = hard_negative_spec(
        config.hard_negative_export, config.hard_negative_pool, config.dataset_paths, history_spec
    )
    mined_spec = training_recipe(mined_spec, config)
    output = Path(config.retriever_path)
    protocol_path = output / "libero_mem_protocol.json"
    if protocol_path.is_file():
        protocol = json.loads(protocol_path.read_text())
        if protocol.get("history") != history_spec:
            raise ValueError("History cache/config changed after the fold training recipe was planned")
        if protocol.get("hard_negative_training") != mined_spec:
            raise ValueError("Mined-negative pool/recipe changed after fold planning")
    if list(output.glob("*.safetensors")) or list(output.glob("pytorch_model*.bin")):
        raise ValueError(f"Checkpoint already exists in {output}; choose a fresh --retriever-path")
    output.mkdir(parents=True, exist_ok=True)
    (output / "training_config.json").write_text(json.dumps(asdict(config), indent=2) + "\n")
    if history_spec:
        (output / "history_training.json").write_text(json.dumps(history_spec, indent=2) + "\n")
    seed_everything(config.seed)
    device = torch.device(f"cuda:{config.cuda}" if torch.cuda.is_available() else "cpu")
    if config.gpu_memory_fraction is not None:
        if device.type != "cuda" or not 0 < config.gpu_memory_fraction <= 1:
            raise ValueError("gpu_memory_fraction requires CUDA and a value in (0,1]")
        torch.cuda.set_per_process_memory_fraction(config.gpu_memory_fraction, config.cuda)

    data_config_cls = load_data_config(config.data_config)
    modality_configs = data_config_cls.modality_config()
    embodiment_tag = EmbodimentTag(EMBODIMENT_TAG)

    data_mixture = []
    dataset_class = CachedLeRobotSingleDataset if config.cache_video else BoundedLeRobotVideoDataset
    dataset_kwargs = {} if config.cache_video else {"cache_size": config.video_cache_size}
    if history_spec:
        from examples.Libero_Mem.memory_dataset import LiberoMemMemoryDataset

        dataset_class = LiberoMemMemoryDataset
    for dataset_index, dataset_path in enumerate(config.dataset_paths):
        if history_spec:
            dataset_kwargs = {
                "video_cache_size": config.video_cache_size,
                "memory_cache": history_spec["caches"][dataset_index]["path"],
                "memory_config": history_spec["config"],
            }
        # Transforms keep mutable dataset metadata: give each dataset its own instance.
        dataset = dataset_class(
            dataset_path=dataset_path,
            modality_configs=modality_configs,
            transforms=data_config_cls.transform(),
            embodiment_tag=embodiment_tag,
            video_backend=VIDEO_BACKEND,
            **dataset_kwargs,
        )
        data_mixture.append((dataset, config.dataset_weights[dataset_index] if config.dataset_weights else 1.0))

    mixture_dataset = FramePathsMixtureDataset(
        data_mixture=data_mixture,
        mode="train",
        balance_dataset_weights=config.dataset_weights is None,
        metadata_config={"percentile_mixing_method": "weighted_average"},
    )
    batch_sampler = AlignedFramesBatchSampler(
        mixture_dataset,
        config.num_trajs,
        config.num_frames,
        config.num_iterations,
        task_map=config.task_map,
        balanced_primary_groups=config.balanced_primary_groups,
    )
    (output / "sampling_report.json").write_text(json.dumps(batch_sampler.sampling_report, indent=2) + "\n")
    for report in batch_sampler.sampling_report:
        print(
            f"{report['dataset']}: {report['eligible_groups']}/{report['total_groups']} eligible alignment groups; "
            f"{report['eligible_demonstrations']}/{report['total_demonstrations']} demonstrations used for pairs; "
            f"{report['skipped_group_count']} groups skipped (dataset unchanged)",
            flush=True,
        )
    (output / "mixture_recipe.json").write_text(
        json.dumps(
            {
                "dataset_paths": config.dataset_paths,
                "dataset_probabilities": mixture_dataset.dataset_sampling_weights.tolist(),
                "balanced_primary_groups": config.balanced_primary_groups,
                "normalization": "training_mixture_only",
                "observations_per_batch": 2 * config.num_trajs * config.num_frames,
            },
            indent=2,
        )
    )
    mixture_dataset.save_metadata(config.retriever_path)
    collator = DefaultDataCollator()
    loader_dataset, loader_sampler, loader_collator = mixture_dataset, batch_sampler, collator
    if mined_spec:
        primary = mixture_dataset.datasets[mined_spec["primary_dataset_index"]]
        index, checks = load_training_index(
            mined_spec, primary, output / "metadata.pt", anchor_scope=config.hard_negative_anchor_scope
        )
        mined_spec = {**mined_spec, "validation": checks}
        (output / "hard_negative_training.json").write_text(json.dumps(mined_spec, indent=2) + "\n")
        loader_dataset = HardNegativeDataset(mixture_dataset)
        loader_sampler = HardNegativeBatchSampler(
            batch_sampler,
            mixture_dataset,
            index,
            budget=config.hard_negative_budget,
            per_anchor=config.hard_negatives_per_anchor,
            seed=config.seed,
        )
        loader_collator = HardNegativeCollator(collator)

    dataloader = DataLoader(
        loader_dataset,
        batch_sampler=loader_sampler,
        num_workers=config.num_workers,
        collate_fn=loader_collator,
        # Bound queued CPU batches; default prefetch=2 can retain several large batches.
        **(
            {"prefetch_factor": 1, **({"multiprocessing_context": "spawn"} if history_spec else {})}
            if config.num_workers
            else {}
        ),
    )

    vla = GR00T_N1_5.from_pretrained(
        config.pretrained_model_path,
        torch_dtype=torch.bfloat16,
        device_map=device,
    ).eval()
    vla.requires_grad_(False)

    vla.compute_dtype = "bfloat16"
    vla.config.compute_dtype = "bfloat16"
    llm_hidden_size = vla.backbone.eagle_model.config.text_config.hidden_size
    if history_spec:
        from gr00t.data.visual_features import memory_vision_signature, validate_memory_vision_signature

        signature = memory_vision_signature(
            vla.backbone.eagle_model,
            history_spec["config"],
            compute_dtype="bfloat16",
            device_type=device.type,
        )
        for dataset, _ in data_mixture:
            validate_memory_vision_signature(
                signature,
                dataset.memory_encoder_signature,
                mismatch_context="Training backbone differs from history cache",
            )

    args = asdict(config)
    args["llm_hidden_size"] = llm_hidden_size
    args["history_config"] = history_spec["config"] if history_spec else None
    bert_config = get_config(args)

    retriever = RetrieverWrapperWithHead(bert_config)
    retriever = retriever.to(device, torch.bfloat16).train()
    initial_linear = retriever.linear.weight.detach().clone()
    initial_history = retriever.history_image_projection.weight.detach().clone() if history_spec else None

    optimizer = AdamW(retriever.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, config.num_iterations)

    start_time = perf_counter()
    train_loss = 0
    interval_steps = 0
    mined_rows_total = 0
    mined_steps = 0
    metrics_path = output / "metrics.jsonl"
    metrics_path.write_text("")
    print(
        f"Training {config.num_iterations} optimizer steps; {2 * config.num_trajs * config.num_frames} observations/batch; bounded_video_cache={not config.cache_video}",
        flush=True,
    )
    for iteration, inputs in tqdm(enumerate(dataloader, start=1), total=config.num_iterations):
        positive_inputs = inputs["positive"] if mined_spec else inputs
        vl_embeds = retriever(vla, positive_inputs)
        simclr_loss = retriever.compute_simclr_loss(vl_embeds, config.temperature)
        loss = simclr_loss
        extra_metrics = {}
        if mined_spec:
            negative_embeddings = retriever(vla, inputs["negative"]) if inputs["negative"] is not None else None
            mined_loss, metrics = hard_negative_loss(
                vl_embeds,
                negative_embeddings,
                inputs["anchor_indices"],
                inputs["positive_indices"],
                temperature=config.hard_negative_temperature,
                margin=config.hard_negative_margin,
            )
            loss = simclr_loss + config.hard_negative_weight * mined_loss
            rows = len(inputs["anchor_indices"])
            mined_rows_total += rows
            mined_steps += int(rows > 0)
            extra_metrics = {
                "simclr_loss": float(simclr_loss.detach()),
                "hard_negative_loss": float(mined_loss.detach()),
                "hard_negative_rows": rows,
                "hard_negative_eligible_rows": inputs["stats"]["eligible_positive_rows"],
                "hard_negative_action_conflict_fraction": inputs["action_conflict_fraction"],
                **metrics,
            }
            if iteration == 1:
                (output / "first_hard_negative_batch.json").write_text(
                    json.dumps(
                        {
                            "positive_observations": len(vl_embeds),
                            "negative_observations": rows,
                            "anchor_indices": inputs["anchor_indices"].tolist(),
                            "positive_indices": inputs["positive_indices"].tolist(),
                            "pair_ids": inputs["pair_ids"],
                            "positive_history_shape": list(positive_inputs["static_image_emb"].shape),
                            "negative_history_shape": list(inputs["negative"]["static_image_emb"].shape)
                            if rows
                            else None,
                            "negative_valid_tokens": inputs["negative"]["static_mask"].sum(-1).tolist()
                            if rows
                            else [],
                        },
                        indent=2,
                    )
                    + "\n"
                )
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite loss at iteration {iteration}")

        loss.backward()
        grad_norm = clip_grad_norm_(retriever.parameters(), config.max_norm, error_if_nonfinite=True)
        learning_rate = optimizer.param_groups[0]["lr"]
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()

        train_loss += loss.item()
        interval_steps += 1
        with metrics_path.open("a") as file:
            file.write(
                json.dumps(
                    {
                        "step": iteration,
                        "loss": loss.item(),
                        "grad_norm": float(grad_norm),
                        "learning_rate": learning_rate,
                        "observations": len(vl_embeds),
                        **extra_metrics,
                    }
                )
                + "\n"
            )

        if iteration % config.print_interval == 0 or iteration == config.num_iterations:
            train_loss /= interval_steps
            end_time = perf_counter()
            elapsed_time = get_elapsed_time(start_time, end_time)

            message = f"[Iter {iteration:3}/{config.num_iterations}] Loss: {train_loss:6.4f} | {elapsed_time}"
            log_message(message, config.retriever_path)

            start_time = perf_counter()
            train_loss = 0
            interval_steps = 0

    if mined_spec and mined_rows_total == 0:
        raise RuntimeError("No mined negatives were consumed; inspect pool/grid coverage before training")
    retriever.save_pretrained(config.retriever_path)
    (output / "completed.json").write_text(
        json.dumps(
            {
                "optimizer_steps": iteration,
                **(
                    {
                        "hard_negative_rows_total": mined_rows_total,
                        "steps_with_hard_negatives": mined_steps,
                        "hard_negative_pool": config.hard_negative_pool,
                    }
                    if mined_spec
                    else {}
                ),
                "dataset_group_totals": batch_sampler.dataset_group_totals,
                "final_loss": loss.item(),
                "linear_weight_max_abs_change": float(
                    (retriever.linear.weight.detach() - initial_linear).abs().max()
                ),
                "history_image_weight_max_abs_change": float(
                    (retriever.history_image_projection.weight.detach() - initial_history).abs().max()
                )
                if history_spec
                else None,
                "gpu_peak_reserved_gib": torch.cuda.max_memory_reserved(device) / 1024**3
                if device.type == "cuda"
                else None,
                "base_model_frozen": not any(parameter.requires_grad for parameter in vla.parameters()),
                "base_model_has_gradients": any(parameter.grad is not None for parameter in vla.parameters()),
                "gpu_peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 1024**3
                if device.type == "cuda"
                else None,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    config = tyro.cli(ArgsConfig)
    main(config)
