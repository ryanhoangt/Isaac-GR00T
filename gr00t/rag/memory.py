"""Plan and encode bounded batches for canonical-task or LIBERO memory banks."""

import hashlib
import json
from pathlib import Path
import random
import tempfile

import torch
import numpy as np
from torch.nn.utils.rnn import pad_sequence

from gr00t.rag.data import _alignment_task_names
from gr00t.data.memory_cache import file_sha256


def file_fingerprint(path):
    path = Path(path).resolve()
    return {"path": str(path), "sha256": file_sha256(path)}


def load_policy_memory(path, device, *, offload_features=False):
    """Keep source images on CPU; policies consume cached backbone features.

    Load on CPU first so unused images never occupy GPU memory, even during
    startup. Memory mapping avoids eagerly reading those image pages into RAM.
    With offload_features, cached contexts/masks also remain on CPU. Policy
    prepare_input moves only the selected rows to its device. Keys/actions
    stay on the policy device, preserving native retrieval ranking/dtypes.
    The bank file and all tensor values/dtypes remain unchanged.
    """
    try:
        memory = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    except RuntimeError as error:
        # Retain support for older banks using torch.save's pre-zip format.
        if "mmap can only be used with files saved with" not in str(error):
            raise
        memory = torch.load(path, map_location="cpu", weights_only=True)
    cpu_fields = {"pixel_values"}
    if offload_features:
        cpu_fields.update(("backbone_features", "backbone_attention_mask"))
    for bank in memory.values():
        for name, value in bank.items():
            if name not in cpu_fields and isinstance(value, torch.Tensor):
                bank[name] = value.to(device)
    return memory


def plan_memory(
    datasets, *, num_trajs_per_task=3, frame_stride=4, seed=0, tasks=None, task_map=None, max_frames_per_demo=None
):
    """Select exactly N demos per bank, including singleton-instruction demos.

    An indexed dataset uses canonical task banks, with no exact-instruction
    prefilter at lookup time. Demos retain their own instruction for encoding.
    Unindexed LIBERO datasets keep their original instruction keys.
    """
    if not datasets or min(num_trajs_per_task, frame_stride) < 1:
        raise ValueError("Datasets, demo count and frame stride must be positive")
    if max_frames_per_demo is not None and max_frames_per_demo < 1:
        raise ValueError("max_frames_per_demo must be positive")
    if task_map is not None and len(datasets) != 1:
        raise ValueError("An explicit --task-map requires one dataset")
    groups, reports = {}, []
    for dataset_id, dataset in enumerate(datasets):
        owners, index_path = _alignment_task_names(dataset, task_map)
        grouping = "canonical_task" if owners is not None else "instruction"
        lengths = dict(zip(map(int, dataset.trajectory_ids), map(int, dataset.trajectory_lengths)))
        instructions, local_groups = {}, {}
        for instruction, episodes in dataset.task_groups.items():
            for episode in episodes:
                episode = int(episode)
                if episode in instructions:
                    raise ValueError(f"Episode {episode} occurs in multiple instruction groups")
                instructions[episode] = instruction
                key = owners[episode] if owners is not None else instruction
                local_groups.setdefault(key, []).append(episode)
        if set(instructions) != set(lengths) or any(length < 1 for length in lengths.values()):
            raise ValueError("Memory groups must cover every nonempty episode exactly once")
        for key, episodes in local_groups.items():
            if key in groups:
                raise ValueError(f"Duplicate memory key across datasets: {key}")
            groups[key] = (dataset_id, episodes, lengths, instructions)
        root = Path(dataset.dataset_path)
        reports.append(
            {
                "dataset": str(root.resolve()),
                "grouping": grouping,
                "task_map": file_fingerprint(index_path) if index_path is not None else None,
                "metadata": [
                    file_fingerprint(root / "meta" / name)
                    for name in ("info.json", "episodes.jsonl", "tasks.jsonl", "modality.json")
                    if (root / "meta" / name).is_file()
                ],
                "num_tasks": len(local_groups),
                "num_demonstrations": len(lengths),
            }
        )
    if len({report["grouping"] for report in reports}) != 1:
        raise ValueError("Cannot mix canonical-task and instruction-keyed datasets")
    if tasks is not None and (not tasks or set(tasks) - set(groups)):
        raise ValueError(f"Unknown or empty --tasks: {tasks}")
    banks = []
    for key in sorted(groups if tasks is None else set(tasks)):
        dataset_id, episodes, lengths, instructions = groups[key]
        if len(episodes) < num_trajs_per_task:
            raise ValueError(f"{key}: need {num_trajs_per_task} distinct demos, found {len(episodes)}")
        task_seed = int(hashlib.sha256(json.dumps([seed, key]).encode()).hexdigest()[:16], 16)
        selected = random.Random(task_seed).sample(sorted(episodes), num_trajs_per_task)
        demos = [
            {
                "episode_index": episode,
                "length": lengths[episode],
                "instruction": instructions[episode],
                "frame_indices": list(range(0, lengths[episode], frame_stride))[:max_frames_per_demo],
            }
            for episode in selected
        ]
        banks.append(
            {
                "key": key,
                "dataset_index": dataset_id,
                "demos": demos,
                "num_candidates": sum(len(demo["frame_indices"]) for demo in demos),
            }
        )
    return {
        "version": 1,
        "key_type": reports[0]["grouping"],
        "seed": seed,
        "num_trajs_per_task": num_trajs_per_task,
        "frame_stride": frame_stride,
        "max_frames_per_demo": max_frames_per_demo,
        "is_smoke_sample": max_frames_per_demo is not None,
        "datasets": reports,
        "banks": banks,
        "num_candidates": sum(bank["num_candidates"] for bank in banks),
    }


@torch.inference_mode()
def encode_memory_bank(dataset, plan, collator, vla, retriever, batch_size=8):
    """Stream transforms/inference and retain only CPU tensors between batches."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    frames = [(demo["episode_index"], frame) for demo in plan["demos"] for frame in demo["frame_indices"]]
    if not frames:
        raise ValueError("Cannot encode an empty memory bank")
    data = {key: [] for key in ("pixel_values", "action", "action_mask", "keys")}
    features, masks = [], []
    for start in range(0, len(frames), batch_size):
        batch_frames = frames[start : start + batch_size]
        inputs = collator(
            [dataset.transforms(dataset.get_step_data(episode, frame)) for episode, frame in batch_frames]
        )
        pixels = inputs["eagle_pixel_values"]
        if pixels.shape[0] != 2 * len(batch_frames):
            raise ValueError("Memory encoder requires exactly two camera images per candidate")
        data["pixel_values"].append(pixels.detach().cpu().unflatten(0, (-1, 2)))
        for name in ("action", "action_mask"):
            data[name].append(inputs[name].detach().cpu())
        data["keys"].append(retriever(vla, inputs).detach().cpu())
        backbone_inputs, _ = vla.prepare_input(inputs)
        output = vla.backbone(backbone_inputs)
        batch_features = output["backbone_features"].detach().cpu()
        batch_masks = output["backbone_attention_mask"].detach().cpu()
        for value, mask in zip(batch_features, batch_masks):
            valid = mask.bool()
            if not valid.any():
                raise ValueError("Cached backbone sequence has no valid tokens")
            # Different instructions/batches have different padding lengths.
            features.append(value[valid])
            masks.append(mask[valid])
        del output, backbone_inputs, inputs
    result = {key: torch.cat(parts) for key, parts in data.items()}
    result["backbone_features"] = pad_sequence(features, batch_first=True, padding_side="left")
    result["backbone_attention_mask"] = pad_sequence(masks, batch_first=True, padding_side="left")
    result["episode_ids"] = torch.tensor([episode for episode, _ in frames])
    result["frame_ids"] = torch.tensor([frame for _, frame in frames])
    if any(value.shape[0] != len(frames) for value in result.values()):
        raise ValueError("Cached candidate counts disagree")
    if any(value.is_floating_point() and not torch.isfinite(value).all() for value in result.values()):
        raise ValueError("Non-finite cached memory tensors")
    return result


def save_memory(memory, path):
    """Save CPU tensors atomically, verifying a reload before publishing."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"Memory already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix="pending_memory_", suffix=".pt", delete=False
    ) as file:
        temporary = Path(file.name)
    try:
        torch.save(memory, temporary)
        restored = torch.load(temporary, map_location="cpu", weights_only=True, mmap=True)
        for key, bank in memory.items():
            for name, tensor in bank.items():
                if (
                    tensor.device.type != "cpu"
                    or tensor.requires_grad
                    or not torch.equal(tensor, restored[key][name])
                ):
                    raise ValueError(f"Memory reload/device validation failed: {key}/{name}")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def memory_inputs(task, pixels, transform, collator, history=None):
    """Use normal image/text token layout, then insert the exact cached pixels.

    The buffer already contains normalized, cropped images. Running the full
    video transforms again would crop them twice. Placeholder images only build
    the two-camera prompt/layout; their processed pixel values are discarded.
    """
    if pixels.ndim != 5 or tuple(pixels.shape[1:3]) != (2, 3):
        raise ValueError(f"Expected [N, 2, 3, H, W] cached pixels, got {pixels.shape}")
    count, _, _, height, width = pixels.shape
    observation = {
        "video": np.zeros((1, 2, height, width, 3), dtype=np.uint8),
        "annotation.human.action.task_description": [task],
    }
    if history is None:
        inputs = collator([transform(observation)] * count)
    else:
        if len(history) != count:
            raise ValueError("Need one causal history prefix per cached candidate")
        inputs = collator([transform({**observation, **prefix}) for prefix in history])
    cached = pixels.flatten(0, 1)
    if inputs["eagle_pixel_values"].shape != cached.shape:
        raise ValueError("Cached images disagree with processor's image/tile layout")
    inputs["eagle_pixel_values"] = cached
    return inputs


def verify_payload(original, rewritten):
    if original.keys() != rewritten.keys():
        raise ValueError("Task sets changed")
    count = 0
    for task, payload in original.items():
        if payload.keys() != rewritten[task].keys():
            raise ValueError(f"Payload fields changed for {task}")
        for name, tensor in payload.items():
            replacement = rewritten[task][name]
            if tensor.shape != replacement.shape or tensor.dtype != replacement.dtype:
                raise ValueError(f"Shape/dtype changed: {task}/{name}")
            if name != "keys":
                if not torch.equal(
                    tensor.contiguous().view(torch.uint8), replacement.contiguous().view(torch.uint8)
                ):
                    raise ValueError(f"Payload changed: {task}/{name}")
                count += tensor.numel() * tensor.element_size()
    return count


def select_reused_bank(payload, source_plan, target_plan):
    """Validate ordered candidate identity and select matching cached payload rows."""
    for name in ("key", "dataset_index"):
        if source_plan[name] != target_plan[name]:
            raise ValueError("Reuse bank task/dataset differs from requested selection")
    source_frames = [(d["episode_index"], f) for d in source_plan["demos"] for f in d["frame_indices"]]
    target_frames = [(d["episode_index"], f) for d in target_plan["demos"] for f in d["frame_indices"]]
    if source_plan["num_candidates"] != len(source_frames) or target_plan["num_candidates"] != len(target_frames):
        raise ValueError("Reuse plan candidate counts disagree with selected frames")
    source_demos = {d["episode_index"]: d for d in source_plan["demos"]}
    if len(source_demos) != len(source_plan["demos"]) or len(set(source_frames)) != len(source_frames):
        raise ValueError("Duplicate candidate/demo identities in reuse bank")
    for demo in target_plan["demos"]:
        original = source_demos.get(demo["episode_index"])
        if original is None or any(original[k] != demo[k] for k in ("length", "instruction")):
            raise ValueError("Reuse demonstration identity/instruction differs")
    required = {
        "keys",
        "pixel_values",
        "action",
        "action_mask",
        "backbone_features",
        "backbone_attention_mask",
        "episode_ids",
        "frame_ids",
    }
    if not required.issubset(payload) or any(
        not isinstance(t, torch.Tensor) or t.ndim < 1 or len(t) != len(source_frames) for t in payload.values()
    ):
        raise ValueError("Malformed reuse payload or candidate count")
    if any(
        payload[key].ndim != 1 or payload[key].dtype not in (torch.int32, torch.int64)
        for key in ("episode_ids", "frame_ids")
    ):
        raise ValueError("Reuse episode/frame IDs must be one-dimensional integer tensors")
    actual_frames = list(zip(payload["episode_ids"].tolist(), payload["frame_ids"].tolist()))
    if actual_frames != source_frames:
        raise ValueError("Reuse payload row identities disagree with source manifest")
    positions = {pair: i for i, pair in enumerate(source_frames)}
    if not target_frames or len(set(target_frames)) != len(target_frames) or set(target_frames) - positions.keys():
        raise ValueError("Requested frames are missing or duplicated in reuse bank")
    if source_frames == target_frames:
        return dict(payload)
    indices = torch.tensor([positions[pair] for pair in target_frames])
    return {key: tensor.index_select(0, indices) for key, tensor in payload.items()}


@torch.inference_mode()
def rekey_memory_bank(dataset, plan, payload, collator, vla, retriever, batch_size=8):
    """Reuse all policy context tensors; only re-encode current/history retrieval keys."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    instructions = {d["episode_index"]: d["instruction"] for d in plan["demos"]}
    frames = list(zip(payload["episode_ids"].tolist(), payload["frame_ids"].tolist()))
    keys = []
    transform = dataset.transforms.transforms[-1]
    for start in range(0, len(frames), batch_size):
        batch = frames[start : start + batch_size]
        prefixes = [dataset.get_memory_data(ep, frame) for ep, frame in batch]
        # LIBERO banks are instruction-keyed; fail rather than conflate a
        # canonical-task bank containing different demo instructions.
        tasks = {instructions[ep] for ep, _ in batch}
        if len(tasks) != 1:
            raise ValueError("History payload reuse requires instruction-keyed banks")
        inputs = memory_inputs(
            next(iter(tasks)),
            payload["pixel_values"][start : start + len(batch)],
            transform,
            collator,
            history=prefixes,
        )
        encoded = retriever(vla, inputs).detach().cpu().to(payload["keys"].dtype)
        if encoded.ndim != 2 or not torch.isfinite(encoded).all():
            raise ValueError("Invalid history retrieval keys")
        keys.append(encoded)
    result = {**payload, "keys": torch.cat(keys)}
    if result["keys"].shape != payload["keys"].shape:
        raise ValueError("Reused key dimensions differ; rebuild the bank payload")
    return result


def validate_reuse_manifest(path, plan, sources, *, metadata_path, pretrained_model_path):
    """Require matching immutable inputs and the supported frozen LIBERO recipe."""
    path = Path(path).resolve(strict=True)
    manifest = json.loads(path.with_suffix(".json").read_text())
    if manifest.get("status") != "complete" or manifest["output"]["bytes"] != path.stat().st_size:
        raise ValueError("Reuse memory must be complete and match its recorded file size")
    source_plan = manifest["plan"]
    for name in ("version", "key_type", "seed", "num_trajs_per_task", "datasets"):
        if source_plan[name] != plan[name]:
            raise ValueError(f"Reuse memory plan differs: {name}")
    cfg = manifest["config"]
    if (
        cfg.get("data_config")
        not in (
            "examples.Libero.custom_data_config:LiberoDataConfig",
            "examples.Libero_Mem.memory_data_config:LiberoMemMemoryDataConfig",
        )
        or Path(cfg["pretrained_model_path"]).resolve() != Path(pretrained_model_path).resolve()
        or plan["key_type"] != "instruction"
    ):
        raise ValueError("Reuse requires the same frozen LIBERO backbone and transforms")
    source_root = Path(cfg["retriever_path"])
    for record in manifest["retriever"]:
        if file_sha256(source_root / Path(record["path"]).name) != record["sha256"]:
            raise ValueError("Reuse retriever/normalization provenance changed")

    def metadata_contents(path):
        values = torch.load(path, map_location="cpu", weights_only=False)
        return {
            key: value.model_dump(mode="json") if hasattr(value, "model_dump") else value
            for key, value in values.items()
        }

    if metadata_contents(manifest["normalization_source"]) != metadata_contents(metadata_path):
        raise ValueError("Reuse normalization differs from retriever training")
    originals = {(x["dataset_index"], x["episode_index"]): x for x in manifest["sources"]}
    if any(originals.get((x["dataset_index"], x["episode_index"])) != x for x in sources):
        raise ValueError("Reuse episode source files changed")
    return manifest
