"""Build a local RA-VLA bank and full-demo frozen descriptors with provenance.

Run on a GPU node: python -m scripts.rag.build_support_memory --help
This is GL-VLA data preparation only; it does not train or modify a policy.
"""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import shutil


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-paths", type=Path, nargs="+", required=True)
    parser.add_argument(
        "--checkpoint-path", type=Path, required=True, help="Local GR00T base or RA-VLA checkpoint"
    )
    parser.add_argument("--retriever-path", type=Path, required=True)
    parser.add_argument("--metadata-path", type=Path, help="ID metadata.pt; defaults to checkpoint metadata")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--support-manifest", type=Path, help="Replay a previously recorded support selection")
    parser.add_argument("--num-trajs-per-task", type=int, default=3)
    parser.add_argument("--frame-stride", type=int, default=4, help="Local retrieval segment stride")
    parser.add_argument("--global-frame-stride", type=int, default=4, help="Full-demo descriptor sampling stride")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cuda", type=int, default=0)
    parser.add_argument("--max-tasks", type=int, help="Limit task count for a small data-preparation check")
    args = parser.parse_args()
    for name in ("num_trajs_per_task", "frame_stride", "global_frame_stride", "batch_size", "max_tasks"):
        value = getattr(args, name)
        if value is not None and value < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.support_manifest and args.max_tasks is not None:
        parser.error("--max-tasks cannot modify a replayed support manifest")
    return args


def source_stamp(directory):
    """Record local model identity without reading multi-GB weights again."""
    directory = directory.resolve()
    files = sorted({*directory.glob("*.json"), *directory.glob("*.safetensors"), *directory.glob("*.bin")})
    return {
        "path": str(directory),
        "files": [
            {"name": path.name, "bytes": path.stat().st_size, "mtime_ns": path.stat().st_mtime_ns}
            for path in files
        ],
    }


def extract_demo(record, dataset, vla, retriever, collator, *, batch_size, frame_stride, global_frame_stride):
    import torch

    from gr00t.rag.support_memory import (
        frame_progress,
        local_provenance,
        pool_visual_features,
        sampled_frame_ids,
    )

    length = record["num_frames"]
    local_ids = sampled_frame_ids(length, frame_stride)
    global_ids = sampled_frame_ids(length, global_frame_stride, include_last=True)
    union_ids = sorted(set(local_ids) | set(global_ids))
    local_set, global_set = set(local_ids), set(global_ids)
    local = defaultdict(list)
    global_features = []
    image_token_id = vla.backbone.eagle_model.image_token_index

    for start in range(0, len(union_ids), batch_size):
        ids = union_ids[start : start + batch_size]
        examples = [dataset.transforms(dataset.get_step_data(record["trajectory_id"], frame)) for frame in ids]
        inputs = collator(examples)
        # All batch features are extracted before trainable action-head processing.
        with torch.inference_mode():
            backbone_inputs, _ = vla.prepare_input(inputs)
            outputs = vla.backbone(backbone_inputs)
            pooled = pool_visual_features(
                outputs["backbone_features"],
                backbone_inputs["eagle_input_ids"],
                outputs["backbone_attention_mask"],
                image_token_id,
            ).cpu()
            rows = [i for i, frame in enumerate(ids) if frame in local_set]
            if rows:
                # Avoid computing retriever keys for global-only frame positions.
                local_inputs = collator([examples[i] for i in rows])
                keys = retriever(vla, local_inputs).cpu()
                pixels = local_inputs["eagle_pixel_values"]
                if len(pixels) != 2 * len(rows):
                    raise ValueError("Expected exactly two camera images per local segment")
                local["keys"].extend(keys.unbind())
                local["pixel_values"].extend(pixels.unflatten(0, (-1, 2)).unbind())
                local["action"].extend(local_inputs["action"].unbind())
                for i in rows:
                    valid = outputs["backbone_attention_mask"][i].bool()
                    local["backbone_features"].append(outputs["backbone_features"][i][valid].cpu())
                    local["backbone_attention_mask"].append(outputs["backbone_attention_mask"][i][valid].cpu())
        global_features.extend(pooled[i] for i, frame in enumerate(ids) if frame in global_set)

    local.update({name: list(values.unbind()) for name, values in local_provenance(record, local_ids).items()})
    global_demo = {
        **record,
        "features": torch.stack(global_features),  # [sampled time, camera, frozen VLM dimension]
        "frame_ids": torch.tensor(global_ids, dtype=torch.long),
        "frame_progress": frame_progress(global_ids, length),
    }
    return local, global_demo


def main(args):
    import torch
    from torch.nn.utils.rnn import pad_sequence

    from gr00t.data.schema import EmbodimentTag
    from gr00t.experiment.data_config import load_data_config
    from gr00t.model.transforms import DefaultDataCollator
    from gr00t.model.gr00t_n1 import GR00T_N1_5
    from gr00t.rag.ravla import RAVLA
    from gr00t.rag.retriever import RetrieverWrapperWithHead
    from gr00t.rag.support_memory import (
        SCHEMA_VERSION,
        VIEW_KEYS,
        select_support_manifest,
        validate_support_manifest,
    )
    from gr00t.rag.utils import seed_everything
    from gr00t.rag.video_dataset import BoundedLeRobotVideoDataset

    if not torch.cuda.is_available():
        raise RuntimeError("Run feature extraction on a GPU node; CUDA is required")
    device = torch.device(f"cuda:{args.cuda}")
    metadata_path = args.metadata_path or args.checkpoint_path / "metadata.pt"
    for path in [args.checkpoint_path / "config.json", args.retriever_path / "config.json", metadata_path]:
        if not path.is_file():
            raise FileNotFoundError(path)
    for name in ("memory.pt", "global_features.pt", "support_manifest.json", "metadata.pt"):
        if (args.output_dir / name).exists():
            raise FileExistsError(f"Use a new output directory: {args.output_dir / name}")
    seed_everything(args.seed)
    metadata = torch.load(metadata_path, map_location="cpu", weights_only=False)
    data_config = load_data_config("examples.Libero.custom_data_config:LiberoDataConfig")
    datasets = []
    for path in args.dataset_paths:
        # The legacy dataset reader fits and writes statistics if this file is
        # missing. Do not allow that side effect, especially on held-out Long.
        if not (path / "meta/stats.json").is_file():
            raise FileNotFoundError(f"Dataset must already have meta/stats.json: {path}")
        transforms = data_config.transform()
        dataset = BoundedLeRobotVideoDataset(
            dataset_path=path,
            modality_configs=data_config.modality_config(),
            transforms=transforms,
            embodiment_tag=EmbodimentTag("new_embodiment"),
            video_backend="torchvision_av",
            cache_size=2,
        )
        # Apply the same ID normalization to support data from any suite.
        dataset.set_transforms_metadata(metadata[dataset.tag])
        transforms.eval()
        transforms.transforms[-1].train()  # Emit action chunks as well as observations.
        transforms.transforms[-1].language_dropout_prob = 0.0
        datasets.append(dataset)

    if args.support_manifest:
        manifest = json.loads(args.support_manifest.read_text())
        validate_support_manifest(manifest, datasets)
    else:
        manifest = select_support_manifest(datasets, args.num_trajs_per_task, args.seed, args.max_tasks)
    manifest["extraction"] = {
        "checkpoint": source_stamp(args.checkpoint_path),
        "retriever": source_stamp(args.retriever_path),
        "metadata_path": str(metadata_path.resolve()),
        "metadata_sha256": hashlib.sha256(metadata_path.read_bytes()).hexdigest(),
        "frame_stride": args.frame_stride,
        "global_frame_stride": args.global_frame_stride,
        "global_includes_last_frame": True,
        "view_keys": list(VIEW_KEYS),
        "pooling": "mean_of_visual_token_positions_per_view",
        "feature_stage": "frozen_backbone_output_before_action_head",
        "dtype": "bfloat16",
        "batch_size": args.batch_size,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output_dir / "support_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    shutil.copyfile(metadata_path, args.output_dir / "metadata.pt")

    checkpoint_config = json.loads((args.checkpoint_path / "config.json").read_text())
    model_class = RAVLA if "RAVLA" in checkpoint_config.get("architectures", []) else GR00T_N1_5
    vla = model_class.from_pretrained(
        str(args.checkpoint_path), torch_dtype=torch.bfloat16, device_map=device
    ).eval()
    vla.requires_grad_(False)
    vla.compute_dtype = vla.config.compute_dtype = "bfloat16"
    retriever = RetrieverWrapperWithHead.from_pretrained(
        str(args.retriever_path),
        torch_dtype=torch.bfloat16,
        device_map=device,
    ).eval()
    retriever.requires_grad_(False)
    collator = DefaultDataCollator()
    memory, global_demos = {}, {}
    records = {r["demo_id"]: r for r in manifest["demonstrations"]}
    for task_index, (task, selection) in enumerate(manifest["tasks"].items(), start=1):
        task_data = defaultdict(list)
        for demo_id in selection["support_demo_ids"]:
            record = records[demo_id]
            local, global_demo = extract_demo(
                record,
                datasets[record["dataset_id"]],
                vla,
                retriever,
                collator,
                batch_size=args.batch_size,
                frame_stride=args.frame_stride,
                global_frame_stride=args.global_frame_stride,
            )
            for name, rows in local.items():
                task_data[name].extend(rows)
            global_demos[demo_id] = global_demo
            print(
                f"[{task_index}/{len(manifest['tasks'])}] demo={demo_id} "
                f"trajectory={record['trajectory_id']} length={record['num_frames']} "
                f"local={len(local['frame_ids'])} global={len(global_demo['frame_ids'])} "
                f"shape={list(global_demo['features'].shape)}",
                flush=True,
            )
        memory[task] = {
            name: pad_sequence(rows, batch_first=True, padding_side="left")
            if name in ("backbone_features", "backbone_attention_mask")
            else torch.stack(rows)
            for name, rows in task_data.items()
        }

    # A manifest alone is not a completed bank: both tensor files must exist.
    torch.save(memory, args.output_dir / "memory.pt")
    torch.save(
        {
            "schema_version": SCHEMA_VERSION,
            "view_keys": list(VIEW_KEYS),
            "demonstrations": global_demos,
        },
        args.output_dir / "global_features.pt",
    )
    print(f"Saved {len(memory)} tasks / {len(global_demos)} support demos to {args.output_dir}", flush=True)


if __name__ == "__main__":
    main(parse_args())
