"""Compare frozen current-only/history retrievers on disjoint Full query demos.

Stages are separately resumable: prepare, cache, infer, report. No optimization
or policy rollout is run. Annotations are used only for query selection/scoring.
"""

import argparse
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np

from examples.Libero_Mem.retrieval_audit import progress_labels, score_query, stratified_frames, summarize
from gr00t.data.memory_cache import file_sha256, write_json_atomic


TOTALS = {1: 1, 2: 1, 3: 3, 4: 3, 5: 5, 6: 7, 7: 3, 8: 4, 9: 2, 10: 2}
MODELS = ("current", "history", "history_reversed_past", "history_repeated_current", "elapsed_time")
INFERENCE_VERSION = 2


def load_plan(output):
    plan = json.loads((output / "plan.json").read_text())
    for record in plan["provenance"]:
        if file_sha256(record["path"]) != record["sha256"]:
            raise ValueError(f"Audit source changed: {record['path']}")
    from examples.Libero_Mem.tasks import get_fold

    expected = get_fold("A")
    for mode in ("current", "history"):
        root = Path(plan[mode])
        protocol = json.loads((root / "libero_mem_protocol.json").read_text())
        config = json.loads((root / "config.json").read_text())
        if (
            protocol["training_fold"] != "A"
            or protocol["train_tasks"] != expected["train_tasks"]
            or protocol["held_out_tasks"] != expected["held_out_tasks"]
            or Path(plan["dataset"]).resolve() in [Path(p).resolve() for p in config["args"]["dataset_paths"]]
        ):
            raise ValueError("Checkpoint training protocol overlaps the held-out audit task fold")
    return plan


def prepare(args):
    import h5py

    from examples.Libero_Mem.feature_cache import read_vectors, source_inventory
    from examples.Libero_Mem.source import vector_fingerprint
    from examples.Libero_Mem.tasks import TASK_BY_NUMBER

    output = args.output
    if output.exists():
        raise FileExistsError(output)
    old_manifest = args.current / "libero_mem_support.json"
    new_manifest = args.history / "libero_mem_support.json"
    old, new = [json.loads(p.read_text()) for p in (old_manifest, new_manifest)]
    if old["status"] != "complete" or new["status"] != "complete" or old["plan"] != new["plan"]:
        raise ValueError("Complete support banks must have identical plans")
    bank_plan = old["plan"]
    if bank_plan["is_smoke_sample"] or bank_plan["num_trajs_per_task"] != 3 or bank_plan["frame_stride"] != 4:
        raise ValueError("Expected the production three-demo stride-four support bank")
    dataset = Path(bank_plan["datasets"][0]["dataset"])
    if any(Path(p) != dataset for p in new["config"]["dataset_paths"]):
        raise ValueError("Dataset mismatch")
    mappings = json.loads((dataset / "meta/episode_mapping.json").read_text())
    mapping = {r["episode_index"]: r for r in mappings}
    audit = json.loads(args.source_audit.read_text())
    meta_path = Path(audit["metadata"]["path"])
    if file_sha256(meta_path) != audit["metadata"]["sha256"]:
        raise ValueError("Full annotations changed since source audit")
    metadata = json.loads(meta_path.read_text())
    episodes, task_records = {}, []
    for bank in bank_plan["banks"]:
        support = [d["episode_index"] for d in bank["demos"]]
        task = mapping[support[0]]["source_task_id"]
        expected = TASK_BY_NUMBER[task]
        if expected.fold != "B" or bank["key"] != expected.instruction:
            raise ValueError("This pilot expects fold A checkpoints evaluated on held-out B tasks")
        excluded_initials = {mapping[e]["initial_state_sha256"] for e in support}
        available = [
            r["episode_index"]
            for r in mappings
            if r["source_task_id"] == task and r["initial_state_sha256"] not in excluded_initials
        ]
        seed = int(hashlib.sha256(f"{args.seed}:{task}:retrieval-audit-v1".encode()).hexdigest()[:16], 16)
        query = random.Random(seed).sample(sorted(available), args.query_demos)
        task_records.append(
            {"task_number": task, "instruction": bank["key"], "support_episodes": support, "query_episodes": query}
        )
        selected = support + query
        _, _, _, jobs = source_inventory(dataset, episode_indices=selected)
        for job in jobs:
            ep = job["source_episode_index"]
            m = mapping[ep]
            record = metadata[m["task"]][m["source_demo_id"]]
            if (
                record["success"] is not True
                or record["task_description"] != expected.instruction
                or vector_fingerprint(record["initial_state"]) != m["initial_state_sha256"]
            ):
                raise ValueError("Annotation identity differs from converted demo")
            labels, descriptions = progress_labels(record["exo_boxes"], record["ego_boxes"], total=TOTALS[task])
            if len(labels) != job["source_length"]:
                raise ValueError("Progress annotations have wrong frame count")
            data, _, _ = read_vectors(job)
            with h5py.File(m["source_file"], "r") as f:
                group = f[f"data/{m['source_demo_id']}"]
                actions = group["actions"][:].astype(np.float32)
                actions[:, -1] = (1 - actions[:, -1]) / 2
                state = np.concatenate([group["obs/ee_states"][:], group["obs/gripper_states"][:]], axis=1)
            if not np.array_equal(actions, np.stack(data["action"])) or not np.array_equal(
                state.astype(np.float32), np.stack(data["observation.state"])
            ):
                raise ValueError("Full/parquet vectors or frame order differ")
            episodes[str(ep)] = {
                "episode_index": ep,
                "task_number": task,
                "mapping": m,
                "progress": labels.tolist(),
                "progress_descriptions": descriptions,
                "query_frames": stratified_frames(labels, args.per_progress, args.boundary_guard)
                if ep in query
                else [],
            }
    paths = [
        old_manifest,
        new_manifest,
        args.source_audit,
        meta_path,
        dataset / "meta/episode_mapping.json",
        dataset / "meta/info.json",
        dataset / "meta/episodes.jsonl",
        dataset / "meta/tasks.jsonl",
        dataset / "meta/modality.json",
    ]
    for root in (args.current, args.history):
        paths.extend([root / "config.json", root / "metadata.pt", *sorted(root.glob("*.safetensors"))])
    if not any(p.suffix == ".safetensors" for p in paths):
        raise ValueError("Missing trained checkpoint weights")
    plan = {
        "version": 1,
        "status": "prepared",
        "training_fold": "A",
        "evaluation_fold": "B",
        "seed": args.seed,
        "dataset": str(dataset),
        "current": str(args.current.resolve()),
        "history": str(args.history.resolve()),
        "tasks": task_records,
        "episodes": episodes,
        "query_demos_per_task": args.query_demos,
        "queries_per_progress_max": args.per_progress,
        "boundary_guard": args.boundary_guard,
        "horizon": 16,
        "provenance": [{"path": str(p.resolve()), "sha256": file_sha256(p)} for p in paths],
        "label_scope": "completed-placement ordinal, not fine-grained phase or action equivalence",
        "visual_neighborhood": "top10 by concatenated camera-wise mean frozen pre-LLM vision tokens",
        "scope": "teacher-forced Full demos excluded from support; no Raw test queries, no policy rollout",
    }
    output.mkdir(parents=True)
    write_json_atomic(output / "plan.json", plan)
    print(
        json.dumps(
            {
                "episodes": len(episodes),
                "query_demos": sum(len(t["query_episodes"]) for t in task_records),
                "query_frames": sum(len(e["query_frames"]) for e in episodes.values()),
            }
        ),
        flush=True,
    )


def cache(args):
    import torch

    from examples.Libero_Mem.feature_cache import build_feature_cache, cache_plan
    from gr00t.data.visual_features import FrozenMemoryVisionEncoder, load_frozen_eagle_vision

    plan = load_plan(args.output)
    config = json.loads((Path(plan["history"]) / "config.json").read_text())
    ids = sorted(e["episode_index"] for e in plan["episodes"].values() if e["query_frames"])
    jobs = cache_plan(plan["dataset"], config["history_config"], episode_indices=ids)
    torch.cuda.set_per_process_memory_fraction(args.gpu_memory_fraction)
    eagle = load_frozen_eagle_vision(config["args"]["pretrained_model_path"], "flash_attention_2")
    encoder = FrozenMemoryVisionEncoder(eagle, jobs["memory_config"], device="cuda", compute_dtype="bfloat16")
    result = build_feature_cache(
        jobs,
        args.output / "query_features",
        encoder,
        batch_size=16,
        resume=(args.output / "query_features").exists(),
        verify=True,
    )
    print(json.dumps({"status": result["status"], "frames": result["completed_frames"]}), flush=True)


def reverse_past(history):
    """Reverse past image-to-time assignments, keeping current, positions/mask fixed.

    This is a temporal corruption diagnostic, not a plausible counterfactual demo.
    Reordering image and position tokens together would be permutation invariant.
    """
    import torch

    result = dict(history)
    result["static_image_emb"] = history["static_image_emb"].clone()
    changed = []
    for index, mask in enumerate(history["static_mask"]):
        count = int(mask.sum()) // 16
        changed.append(count > 2)
        if count > 2:
            frames = history["static_image_emb"][index, : 16 * (count - 1)].reshape(count - 1, 16, -1)
            result["static_image_emb"][index, : 16 * (count - 1)] = torch.flip(frames, [0]).flatten(0, 1)
    return result, changed


def evaluation_sample(dataset, episode, frame):
    """Keep deterministic eval preprocessing and retain normalized expert labels.

    GR00T's final transform deliberately omits actions in eval mode; capture
    them after the existing normalization/concatenation, before that transform.
    """
    data = dataset.get_step_data(episode, frame)
    for transform in dataset.transforms.transforms[:-1]:
        data = transform(data)
    actions = np.array(data["action"], dtype=np.float32, copy=True)
    return dataset.transforms.transforms[-1](data), actions


def repeat_current(history):
    """Remove past visual content while retaining observed times and token budget."""
    result = dict(history)
    result["static_image_emb"] = history["static_image_emb"].clone()
    for index, mask in enumerate(history["static_mask"]):
        count = int(mask.sum()) // 16
        current = history["static_image_emb"][index, (count - 1) * 16 : count * 16]
        result["static_image_emb"][index, : count * 16] = current.repeat(count, 1)
    return result


def validate_rgb(args):
    """Check both cameras at first/middle/last frames, allowing MP4 compression."""
    import av
    import h5py

    from examples.Libero_Mem.conversion import canonical_rgb

    plan = load_plan(args.output)
    info = json.loads((Path(plan["dataset"]) / "meta/info.json").read_text())
    modality = json.loads((Path(plan["dataset"]) / "meta/modality.json").read_text())
    checks = []
    for episode in plan["episodes"].values():
        mapping, index = episode["mapping"], episode["episode_index"]
        length = len(episode["progress"])
        for camera, source_name in (("image", "agentview_rgb"), ("wrist_image", "eye_in_hand_rgb")):
            video_key = modality["video"][camera]["original_key"]
            path = Path(plan["dataset"]) / info["video_path"].format(
                episode_chunk=index // info["chunks_size"], episode_index=index, video_key=video_key
            )
            with av.open(str(path)) as container, h5py.File(mapping["source_file"], "r") as source:
                stream = container.streams.video[0]
                stream.codec_context.thread_count = 1
                count = 0
                for frame_id, frame in enumerate(container.decode(stream)):
                    count += 1
                    if frame_id not in {0, length // 2, length - 1}:
                        continue
                    actual = frame.to_ndarray(format="rgb24").astype(np.float32)
                    expected = canonical_rgb(
                        source[f"data/{mapping['source_demo_id']}/obs/{source_name}"][frame_id]
                    ).astype(np.float32)
                    mae = float(np.mean(np.abs(actual - expected)))
                    checks.append(
                        {"episode_index": index, "camera": camera, "frame_index": frame_id, "rgb_mae_255": mae}
                    )
                    if mae > 8:
                        raise ValueError(f"Unexpected RGB alignment/compression error: {checks[-1]}")
                if count != length:
                    raise ValueError("Video frame count differs from annotation length")
    result = {
        "status": "passed",
        "checks": checks,
        "samples": len(checks),
        "max_rgb_mae_255": max(c["rgb_mae_255"] for c in checks),
        "scope": "Both cameras: first/middle/last frames in every selected demo; MAE threshold8/255 after canonical_rgb",
    }
    write_json_atomic(args.output / "rgb_alignment.json", result)
    print(json.dumps({k: v for k, v in result.items() if k != "checks"}), flush=True)


def infer(args):
    import torch
    from torch.nn.functional import normalize

    from examples.Libero.custom_data_config import LiberoDataConfig
    from examples.Libero_Mem.memory_dataset import LiberoMemMemoryDataset
    from gr00t.data.memory_transform import MEMORY_KEYS
    from gr00t.data.visual_features import FrozenMemoryVisionEncoder, validate_memory_vision_signature
    from gr00t.model.gr00t_n1 import GR00T_N1_5
    from gr00t.model.transforms import DefaultDataCollator
    from gr00t.rag.memory import memory_inputs, verify_payload
    from gr00t.rag.retriever import RetrieverWrapperWithHead

    plan = load_plan(args.output)
    torch.manual_seed(plan["seed"])
    torch.cuda.set_per_process_memory_fraction(args.gpu_memory_fraction)
    torch.cuda.reset_peak_memory_stats()
    roots = {m: Path(plan[m]) for m in ("current", "history")}
    retrievers = {
        m: RetrieverWrapperWithHead.from_pretrained(str(p), torch_dtype=torch.bfloat16)
        .cuda()
        .eval()
        .requires_grad_(False)
        for m, p in roots.items()
    }
    current, history = retrievers["current"], retrievers["history"]
    if current.history_config is not None or history.history_config is None:
        raise ValueError("Checkpoint modes do not match comparison")
    if current.config.args["pretrained_model_path"] != history.config.args["pretrained_model_path"]:
        raise ValueError("Frozen bases differ")
    vla = (
        GR00T_N1_5.from_pretrained(
            current.config.args["pretrained_model_path"], torch_dtype=torch.bfloat16, device_map="cuda"
        )
        .eval()
        .requires_grad_(False)
    )
    vla.compute_dtype = vla.config.compute_dtype = "bfloat16"
    banks = {
        m: torch.load(p / "libero_mem_support.pt", map_location="cpu", mmap=True, weights_only=True)
        for m, p in roots.items()
    }
    unchanged = verify_payload(banks["current"], banks["history"])
    metadata = {m: torch.load(p / "metadata.pt", map_location="cpu", weights_only=False) for m, p in roots.items()}

    # Same normalization is required, not just same dataset name.
    def decoded(value):
        return value.model_dump(mode="json") if hasattr(value, "model_dump") else value

    if json.dumps(decoded(metadata["current"]["new_embodiment"]), sort_keys=True) != json.dumps(
        decoded(metadata["history"]["new_embodiment"]), sort_keys=True
    ):
        raise ValueError("Training normalization differs")
    ids = sorted(e["episode_index"] for e in plan["episodes"].values() if e["query_frames"])
    dataset = LiberoMemMemoryDataset(
        plan["dataset"],
        memory_cache=args.output / "query_features",
        memory_config=history.history_config,
        memory_episode_indices=ids,
        video_backend="torchvision_av",
    )
    dataset.set_transforms_metadata(metadata["history"][dataset.tag])
    dataset.transforms.eval()
    encoder = FrozenMemoryVisionEncoder(
        vla.backbone.eagle_model, history.history_config, device="cuda", compute_dtype="bfloat16"
    )
    validate_memory_vision_signature(
        encoder.signature, dataset.memory_encoder_signature, mismatch_context="Audit backbone/cache mismatch"
    )
    transform = LiberoDataConfig().transform().transforms[-1]
    transform.set_metadata(metadata["current"]["new_embodiment"])
    transform.eval()
    collator = DefaultDataCollator()
    candidate_plan = {
        b["key"]: b
        for b in json.loads((roots["current"] / "libero_mem_support.json").read_text())["plan"]["banks"]
    }
    observations = args.output / "observations"
    observations.mkdir(exist_ok=True)
    started = time.monotonic()
    try:
        with torch.inference_mode():
            for task in plan["tasks"]:
                instruction, number = task["instruction"], task["task_number"]
                bank = banks["current"][instruction]
                reference = [
                    (d["episode_index"], f)
                    for d in candidate_plan[instruction]["demos"]
                    for f in d["frame_indices"]
                ]
                if list(zip(bank["episode_ids"].tolist(), bank["frame_ids"].tolist())) != reference:
                    raise ValueError("Bank row identities differ from saved plan")
                progress = np.array([plan["episodes"][str(e)]["progress"][f] for e, f in reference])
                valid_chunk = np.array([f + 16 <= len(plan["episodes"][str(e)]["progress"]) for e, f in reference])
                keys = {m: normalize(banks[m][instruction]["keys"].float().cuda(), dim=-1) for m in roots}
                descriptors = []
                reference_cos = []
                for start in range(0, len(reference), args.batch_size):
                    pixels = bank["pixel_values"][start : start + args.batch_size]
                    inputs = memory_inputs(instruction, pixels, transform, collator)
                    tokens, mask = current.current_tokens(vla, inputs)
                    visual = tokens[
                        inputs["eagle_input_ids"].to(tokens.device) == vla.backbone.eagle_model.image_token_index
                    ]
                    visual = visual.reshape(len(pixels), 2, -1, tokens.shape[-1]).float().mean(2)
                    descriptors.append(normalize(visual.flatten(1), dim=-1).cpu())
                    if start == 0:
                        predicted = normalize(current.encode_tokens(tokens, mask).float(), dim=-1)
                        reference_cos = (predicted * keys["current"][: len(pixels)]).sum(-1).tolist()
                        if min(reference_cos) < 0.995:
                            raise ValueError("Cached-pixel reconstruction failed reference key check")
                descriptors = torch.cat(descriptors).cuda()
                np.savez(
                    args.output / f"candidates_T{number}.npz",
                    progress=progress,
                    episode_ids=bank["episode_ids"].numpy(),
                    frame_ids=bank["frame_ids"].numpy(),
                    descriptors=descriptors.cpu().numpy(),
                    chunk_valid=valid_chunk,
                )
                for ep in task["query_episodes"]:
                    target = observations / f"episode_{ep:06d}.json"
                    if target.exists():
                        saved = json.loads(target.read_text())
                        if saved["plan_sha256"] != file_sha256(args.output / "plan.json"):
                            raise ValueError("Cannot resume records from another plan")
                        if saved.get("inference_version") == INFERENCE_VERSION:
                            if saved.get("batch_size") != args.batch_size:
                                raise ValueError("Keep inference batch size fixed when resuming")
                            continue
                    rows = []
                    frames = plan["episodes"][str(ep)]["query_frames"]
                    for start in range(0, len(frames), args.batch_size):
                        selected = frames[start : start + args.batch_size]
                        samples = [evaluation_sample(dataset, ep, f) for f in selected]
                        inputs = collator([sample[0] for sample in samples])
                        tokens, mask = current.current_tokens(vla, inputs)
                        prefix = {k: inputs[k] for k in MEMORY_KEYS}
                        corrupt, changed = reverse_past(prefix)
                        embeddings = {
                            "current": current.encode_tokens(tokens, mask),
                            "history": history.encode_tokens(tokens, mask, prefix),
                            "history_reversed_past": history.encode_tokens(tokens, mask, corrupt),
                            "history_repeated_current": history.encode_tokens(
                                tokens, mask, repeat_current(prefix)
                            ),
                        }
                        visual = tokens[
                            inputs["eagle_input_ids"].to(tokens.device)
                            == vla.backbone.eagle_model.image_token_index
                        ]
                        visual = visual.reshape(len(selected), 2, -1, tokens.shape[-1]).float().mean(2)
                        visual_scores = (normalize(visual.flatten(1), dim=-1) @ descriptors.T).cpu().numpy()
                        query_actions = torch.from_numpy(np.stack([sample[1] for sample in samples]))[:, :, :7]
                        errors = (
                            (query_actions[:, None] - bank["action"][None, :, :, :7].float())
                            .square()
                            .mean((2, 3))
                            .numpy()
                        )
                        errors[:, ~valid_chunk] = np.nan
                        for model in MODELS:
                            which = "current" if model == "current" else "history"
                            if model == "elapsed_time":
                                # Absolute observed time only; never use query episode length.
                                scores = -np.abs(np.asarray(selected)[:, None] - bank["frame_ids"].numpy()[None])
                                deployed_top = np.argsort(-scores, axis=1, kind="stable")[:, :5]
                                deployed_one = deployed_top[:, 0]
                                raw_top = deployed_top[:, 0]
                            else:
                                z = embeddings[model]
                                scores = (normalize(z.float(), dim=-1) @ keys[which].T).cpu().numpy()
                                original_keys = banks[which][instruction]["keys"].to(z.device, z.dtype)
                                # Match serving's torch.topk tie behavior on the GPU.
                                serving_scores = [query @ original_keys.T for query in z]
                                deployed_top = (
                                    torch.stack([s.topk(5).indices for s in serving_scores]).cpu().numpy()
                                )
                                # topk(1) and topk(5) may choose different tied top1s!
                                deployed_one = (
                                    torch.stack([s.topk(1).indices[0] for s in serving_scores]).cpu().numpy()
                                )
                                raw_top = (
                                    torch.stack(
                                        [
                                            (query.float() @ original_keys.float().T).topk(1).indices[0]
                                            for query in z
                                        ]
                                    )
                                    .cpu()
                                    .numpy()
                                )
                            for j, frame in enumerate(selected):
                                label = plan["episodes"][str(ep)]["progress"][frame]
                                metrics = score_query(
                                    scores[j],
                                    visual_scores[j],
                                    label,
                                    progress,
                                    errors[j],
                                    counting=number in (4, 6),
                                )
                                rows.append(
                                    {
                                        "model": model,
                                        "task_number": number,
                                        "episode_index": ep,
                                        "frame_index": frame,
                                        "progress": label,
                                        "history_corruption_changed": changed[j],
                                        **metrics,
                                        "deployment_progress_hit1": float(progress[deployed_one[j]] == label),
                                        "deployment_progress_hit5": float(
                                            (progress[deployed_top[j]] == label).any()
                                        ),
                                        "deployment_wrong_cycle1": float(progress[deployed_one[j]] != label)
                                        if number in (4, 6)
                                        else None,
                                        "fp32_dot_progress_hit1": float(progress[raw_top[j]] == label),
                                        "deployment_bf16_top1": int(deployed_one[j]),
                                        "fp32_dot_top1": int(raw_top[j]),
                                        "fp32_bf16_top1_agreement": metrics["top5"][0] == int(deployed_one[j]),
                                        "fp32_dot_bf16_top1_agreement": int(raw_top[j]) == int(deployed_one[j]),
                                        "top5_scores": scores[j, metrics["top5"]].tolist(),
                                    }
                                )
                    write_json_atomic(
                        target,
                        {
                            "plan_sha256": file_sha256(args.output / "plan.json"),
                            "inference_version": INFERENCE_VERSION,
                            "batch_size": args.batch_size,
                            "rows": rows,
                        },
                    )
                    print(
                        json.dumps(
                            {
                                "task": number,
                                "episode": ep,
                                "queries": len(frames),
                                "seconds": round(time.monotonic() - started, 1),
                            }
                        ),
                        flush=True,
                    )
                write_json_atomic(
                    args.output / f"validation_T{number}.json",
                    {
                        "reference_current_key_cosines": reference_cos,
                        "unchanged_support_payload_bytes": unchanged,
                        "gpu_peak_allocated_gib": torch.cuda.max_memory_allocated() / 1024**3,
                        "gpu_peak_reserved_gib": torch.cuda.max_memory_reserved() / 1024**3,
                    },
                )
    finally:
        dataset.close()


def report(args):
    plan = load_plan(args.output)
    rows = []
    plan_hash = file_sha256(args.output / "plan.json")
    for task in plan["tasks"]:
        for episode in task["query_episodes"]:
            result = json.loads((args.output / f"observations/episode_{episode:06d}.json").read_text())
            if result["plan_sha256"] != plan_hash:
                raise ValueError("Inference records disagree with plan")
            expected = {(m, f) for m in MODELS for f in plan["episodes"][str(episode)]["query_frames"]}
            if {(r["model"], r["frame_index"]) for r in result["rows"]} != expected or len(result["rows"]) != len(
                expected
            ):
                raise ValueError("Missing or duplicate query records")
            rows.extend(result["rows"])
    query_rows = {}
    for row in rows:
        query_rows.setdefault((row["episode_index"], row["frame_index"]), []).append(row)
    for records in query_rows.values():
        common = all(row["action_valid_top1"] for row in records)
        for row in records:
            row["action_regret1_common_valid"] = (
                row["action_regret1"] if common and row["action_valid_top1"] else None
            )
    summary = summarize(rows, bootstrap=args.bootstrap, seed=plan["seed"])
    summary.update(
        {
            "status": "complete",
            "plan_sha256": plan_hash,
            "scope": plan["scope"],
            "label_scope": plan["label_scope"],
            "query_frames": len(rows) // len(MODELS),
            "query_demos": sum(len(t["query_episodes"]) for t in plan["tasks"]),
            "aggregation": "query mean per demo; demo mean per task; task macro; paired demo bootstrap within fixed tasks",
            "action_error": "MSE in TRAIN minmax-normalized seven physical action channels, full horizon16 only",
            "alias_subset": plan["visual_neighborhood"] + "; contains both matching and different progress",
            "ranking": "FP32 cosine with stable row ties; serving BF16 dot+torch.topk(1) and unnormalized FP32 dot reported separately",
            "controls": "elapsed_time uses absolute frame distance only (no future length); repeated-current keeps times/mask and repeats latest observed pooled image; both are diagnostics, not retrained ablations",
            "bf16_agreement": {
                m: float(np.mean([r["fp32_bf16_top1_agreement"] for r in rows if r["model"] == m]))
                for m in summary["models"]
            },
            "inference_version": INFERENCE_VERSION,
            "gpu_peak_allocated_gib": max(
                json.loads(p.read_text())["gpu_peak_allocated_gib"] for p in args.output.glob("validation_T*.json")
            ),
        }
    )
    summary["artifact_provenance"] = [
        {"path": str(p.resolve()), "sha256": file_sha256(p)}
        for p in (
            Path(__file__),
            Path(__file__).parents[2] / "examples/Libero_Mem/retrieval_audit.py",
            Path(plan["current"]) / "libero_mem_support.pt",
            Path(plan["history"]) / "libero_mem_support.pt",
            Path(plan["current"]) / "libero_mem_protocol.json",
            Path(plan["history"]) / "libero_mem_protocol.json",
            args.output / "query_features/manifest.json",
        )
    ]
    rgb = json.loads((args.output / "rgb_alignment.json").read_text())
    if rgb["status"] != "passed":
        raise ValueError("RGB alignment validation required")
    summary["rgb_alignment"] = {k: v for k, v in rgb.items() if k != "checks"}
    write_json_atomic(args.output / "summary.json", summary)
    lines = [
        "# LIBERO-Mem frozen retriever audit",
        "",
        plan["scope"],
        "",
        f"{summary['query_demos']} query demos, {summary['query_frames']} queries; 3 support demos/task, stride4.",
        "",
        "Labels count completed placements; Progress Hit is NOT fine-grained Phase Hit.",
        "",
        "| Retriever | Progress Hit@1 | Progress Hit@5 | Wrong-cycle@1 (counting) | Action regret@1 (common valid) |",
        "|---|---:|---:|---:|---:|",
    ]
    for model, metrics in summary["models"].items():

        def value(metric, percent=True):
            item = metrics[metric]["macro"]
            return "n/a" if item is None else (f"{100 * item:.2f}%" if percent else f"{item:.5f}")

        lines.append(
            f"| {model} | {value('progress_hit1')} | {value('progress_hit5')} | {value('wrong_cycle1')} | {value('action_regret1_common_valid', False)} |"
        )
    lines.extend(
        [
            "",
            "Common-valid action regret uses queries where all five rankings retrieve full valid chunks; see eligible_queries/action_valid_top1 in summary.json.",
            "The reversed-past diagnostic changes image/time associations while fixing current observation and candidate keys.",
            "Bootstrap intervals describe query-demo variation on these five tasks. One fold/seed, teacher-forced images; no rollout SR claim.",
            "Annotations define coarse progress; lift/place ambiguity, delayed progress updates and alternative semantic plans remain unmeasured.",
        ]
    )
    lines.extend(["", "| Ranking | Current Hit@1 | History Hit@1 |", "|---|---:|---:|"])
    for label, metric in (
        ("BF16 dot, serving topk(1)", "deployment_progress_hit1"),
        ("FP32 dot, unnormalized", "fp32_dot_progress_hit1"),
        ("FP32 cosine", "progress_hit1"),
    ):
        a, b = [summary["models"][m][metric]["macro"] for m in ("current", "history")]
        lines.append(f"| {label} | {100 * a:.2f}% | {100 * b:.2f}% |")
    (args.output / "RESULTS.md").write_text("\n".join(lines) + "\n")
    plot_results(args.output, plan, rows, summary)
    print("\n".join(lines), flush=True)


def plot_results(output, plan, rows, summary):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import h5py

    from examples.Libero_Mem.conversion import canonical_rgb

    names = MODELS
    colors = ("#68788c", "#177b9b", "#cf8a42", "#6c9855", "#8c69a5")
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), constrained_layout=True)
    for ax, metric, title in zip(
        axes,
        ("progress_hit1", "progress_hit5", "wrong_cycle1"),
        ("Progress Hit@1 ↑", "Progress Hit@5 ↑", "Wrong-cycle@1 ↓ (T4/T6)"),
    ):
        for i, (model, color) in enumerate(zip(names, colors)):
            value = summary["models"][model][metric]
            mean, ci = value["macro"], value["ci95"]
            ax.bar(i, 100 * mean, color=color, width=0.65)
            ax.errorbar(
                i,
                100 * mean,
                yerr=np.array([[100 * (mean - ci[0])], [100 * (ci[1] - mean)]]),
                color="black",
                capsize=4,
            )
            ax.text(i, 100 * mean + 2, f"{100 * mean:.1f}", ha="center", fontsize=9)
        ax.set(
            xticks=range(5),
            xticklabels=("Current", "History", "Reversed\npast", "Repeated\ncurrent", "Elapsed\ntime"),
            ylim=(0, 105),
            title=title,
        )
        ax.set_ylabel("Task macro (%)")
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
    fig.suptitle(
        "LIBERO-Mem retrieval pilot — fold A → B, 25 query demos\nFP32 cosine / elapsed-time control; 95% demo bootstrap CI; coarse progress labels",
        fontsize=11,
    )
    for suffix in ("png", "pdf"):
        fig.savefig(output / f"retrieval_metrics.{suffix}", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    ranking_metrics = ("deployment_progress_hit1", "fp32_dot_progress_hit1", "progress_hit1")
    for ax, model in zip(axes, ("current", "history")):
        values = [100 * summary["models"][model][metric]["macro"] for metric in ranking_metrics]
        ax.bar(range(3), values, color=("#68788c", "#cf8a42", "#177b9b"))
        for index, value in enumerate(values):
            ax.text(index, value + 2, f"{value:.1f}", ha="center")
        ax.set(
            xticks=range(3),
            xticklabels=("BF16 dot\nserving K=1", "FP32 dot", "FP32 cosine"),
            ylim=(0, 105),
            title=model,
            ylabel="Progress Hit@1, task macro (%)",
        )
    fig.suptitle("Ranking protocol sensitivity — frozen weights and bank rows")
    fig.savefig(output / "serving_ranking.png", dpi=180)
    plt.close(fig)
    grouped = {}
    for row in rows:
        grouped.setdefault((row["episode_index"], row["frame_index"]), {})[row["model"]] = row
    examples, used = [], set()
    # Show successes and regressions symmetrically; deterministic ordering, no visual selection.
    for sign in (1, -1):
        selected = 0
        for key, models in sorted(grouped.items()):
            old, new = models["current"], models["history"]
            if (
                new["progress_hit1"] - old["progress_hit1"] != sign
                or key[0] in used
                or old["task_number"] not in (4, 6)
            ):
                continue
            examples.append((key, models))
            used.add(key[0])
            selected += 1
            if selected == 3:
                break
    if not examples:
        examples = list(sorted(grouped.items()))[:4]
    fig, axes = plt.subplots(
        len(examples), 3, figsize=(13, 2.5 * len(examples)), squeeze=False, constrained_layout=True
    )
    selected_metadata = []
    for row_index, ((episode, frame), models) in enumerate(examples):
        query = plan["episodes"][str(episode)]
        task = query["task_number"]
        candidates = np.load(output / f"candidates_T{task}.npz")
        panels = [(episode, frame, f"Query T{task}")]
        for model in ("current", "history"):
            index = models[model]["top5"][0]
            panels.append((int(candidates["episode_ids"][index]), int(candidates["frame_ids"][index]), model))
        selected_metadata.append(
            {
                "episode_index": episode,
                "frame_index": frame,
                "current_hit": models["current"]["progress_hit1"],
                "history_hit": models["history"]["progress_hit1"],
            }
        )
        for col, (ep, f, label) in enumerate(panels):
            record = plan["episodes"][str(ep)]
            mapping = record["mapping"]
            with h5py.File(mapping["source_file"], "r") as source:
                group = source[f"data/{mapping['source_demo_id']}/obs"]
                image = np.concatenate(
                    [canonical_rgb(group[camera][f]) for camera in ("agentview_rgb", "eye_in_hand_rgb")], axis=1
                )
            axes[row_index, col].imshow(image)
            axes[row_index, col].set_title(
                f"{label}: ep{ep}, frame{f}, completed={record['progress'][f]}", fontsize=9
            )
            axes[row_index, col].axis("off")
    fig.suptitle(
        "Counting retrieval examples: improvements and regressions\nSource Full RGB (canonical orientation); each panel shows both cameras",
        fontsize=11,
    )
    fig.savefig(output / "retrieval_examples.png", dpi=160)
    plt.close(fig)
    write_json_atomic(
        output / "retrieval_examples.json",
        {
            "selection": "First up to three improvements and three regressions; distinct counting query demos",
            "examples": selected_metadata,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "cache", "validate-rgb", "infer", "report"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--current", type=Path, default=Path("outputs/retriever/libero_mem_fold_a_s42"))
    parser.add_argument("--history", type=Path, default=Path("outputs/retriever/libero_mem_history_fold_a_s42"))
    parser.add_argument(
        "--source-audit",
        type=Path,
        default=Path("../Isaac-GR00T/outputs/libero_mem_source_audit_unit1_verified.json"),
    )
    parser.add_argument("--query-demos", type=int, default=5)
    parser.add_argument("--per-progress", type=int, default=6)
    parser.add_argument("--boundary-guard", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--gpu-memory-fraction", type=float, default=0.18)
    parser.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args()
    if (
        min(args.query_demos, args.per_progress, args.batch_size, args.bootstrap) < 1
        or args.boundary_guard < 0
        or not 0 < args.gpu_memory_fraction <= 1
    ):
        parser.error("Invalid audit settings")
    {"prepare": prepare, "cache": cache, "validate-rgb": validate_rgb, "infer": infer, "report": report}[
        args.stage
    ](args)


if __name__ == "__main__":
    main()
