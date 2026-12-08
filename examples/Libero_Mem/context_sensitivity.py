"""Offline policy context audit using the held-out retrieval-audit demo cohort."""

import argparse
from collections import defaultdict
import gc
import importlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn.functional import cosine_similarity
from transformers.feature_extraction_utils import BatchFeature

from gr00t.data.memory_cache import file_sha256, write_json_atomic
from gr00t.data.memory_transform import MEMORY_KEYS
from gr00t.rag.context_sensitivity import (
    paired_context_predictions,
    query_seed,
    random_context_rows,
    relative_contextual_sensitivity,
)
from scripts.rag.audit_libero_mem_retrieval import evaluation_sample, load_plan
from scripts.rag.precompute_retrieval import digest, model_stamp, stamp


def select_queries(plan, frames_per_demo=40, max_queries=None):
    if frames_per_demo < 1 or (max_queries is not None and max_queries < len(plan["tasks"])):
        raise ValueError("Positive frame count and at least one smoke query per task are required")
    groups = {}
    for task in plan["tasks"]:
        rows = []
        for episode in sorted(task["query_episodes"]):
            length = len(plan["episodes"][str(episode)]["progress"])
            if length - plan["horizon"] + 1 < frames_per_demo:
                raise ValueError("Query demo too short for distinct complete action chunks")
            frames = np.linspace(0, length - plan["horizon"], frames_per_demo, dtype=int)
            rows.extend(
                {
                    "task_number": task["task_number"],
                    "instruction": task["instruction"],
                    "episode_index": episode,
                    "frame_index": int(frame),
                }
                for frame in frames
            )
        groups[task["task_number"]] = rows
    if max_queries is not None:
        for index, task in enumerate(sorted(groups)):
            count = min(len(groups[task]), max_queries // len(groups) + (index < max_queries % len(groups)))
            indices = np.linspace(0, len(groups[task]) - 1, count, dtype=int)
            groups[task] = [groups[task][i] for i in indices]
    return [row for task in sorted(groups) for row in groups[task]]


def summarize(rows, *, expected):
    values = defaultdict(list)
    for row in rows:
        for name, metric in row["metrics"].items():
            values[name].append((row["task_number"], metric))

    def statistics(items):
        ratios = [x["relative"] for x in items]
        return {
            "mean": float(np.mean(ratios)),
            "median": float(np.median(ratios)),
            "p95": float(np.quantile(ratios, 0.95)),
            "queries": len(items),
            "mean_difference_norm": float(np.mean([x["difference_norm"] for x in items])),
            "mean_reference_norm": float(np.mean([x["reference_norm"] for x in items])),
            "denominator_clamped": sum(x["denominator_clamped"] for x in items),
        }

    return {
        "status": "completed" if len(rows) == expected else "running",
        "queries_completed": len(rows),
        "queries_expected": expected,
        "metrics": {
            name: {
                **statistics([v for _, v in pairs]),
                "per_task": {
                    str(task): statistics([v for t, v in pairs if t == task])
                    for task in sorted({t for t, _ in pairs})
                },
            }
            for name, pairs in sorted(values.items())
        },
    }


def context_inputs(memory, task, indices, query):
    bank = memory[task]
    keys = bank["keys"][indices]
    return {
        "ret_actions": bank["action"][indices],
        "ret_backbone_output": BatchFeature(
            {
                "backbone_features": bank["backbone_features"][indices],
                "backbone_attention_mask": bank["backbone_attention_mask"][indices],
            }
        ),
        "retrieval_similarity": cosine_similarity(query.float()[None], keys.float(), dim=-1).mean()[None],
    }


def physical_actions(policy, tensor):
    # Preserve continuous gripper values. The robot adapter's sign operation
    # would turn tiny changes around its threshold into discontinuous jumps.
    result = policy.transforms.unapply({"action": tensor[0].float().cpu()})
    action = torch.cat([torch.as_tensor(result[k]) for k in policy.modality_configs["action"].modality_keys], -1)
    action[:, 6] = 1 - 2 * action[:, 6]
    return action[None]


def audit(args):
    from examples.Libero_Mem.memory_dataset import LiberoMemMemoryDataset
    from gr00t.model.transforms import DefaultDataCollator

    plan = load_plan(args.reference_audit)
    reference_bank = json.loads((Path(plan["current"]) / "libero_mem_support.json").read_text())
    actual_bank = json.loads((args.retriever_path / "libero_mem_support.json").read_text())
    if actual_bank["plan"] != reference_bank["plan"]:
        raise ValueError("Checkpoint support cohort differs from the common audit support plan")
    queries = select_queries(plan, args.frames_per_demo, args.max_queries)
    source = importlib.import_module("scripts.rag.4_serve_ravla")
    config = source.ArgsConfig(
        checkpoint_path=str(args.checkpoint_path.resolve()),
        retriever_path=str(args.retriever_path.resolve()),
        memory_name="libero_mem_support",
        libero_mem_fold="A",
        source_audit=str(args.source_audit.resolve()),
        seed=args.seed,
        k=1,
        denoising_steps=args.denoising_steps,
        prior_guidance=args.prior_guidance,
        prior_strength=args.prior_strength,
        gpu_memory_fraction=args.gpu_memory_fraction,
    )
    fingerprint = {
        "version": 1,
        "checkpoint": model_stamp(args.checkpoint_path),
        "retriever": model_stamp(args.retriever_path),
        "bank": stamp(args.retriever_path / "libero_mem_support.pt"),
        "bank_manifest_sha256": file_sha256(args.retriever_path / "libero_mem_support.json"),
        "reference_plan_sha256": file_sha256(args.reference_audit / "plan.json"),
        "training_config_sha256": file_sha256(args.checkpoint_path.parent / "training_config.json"),
        "query_cache_manifest_sha256": file_sha256(args.reference_audit / "query_features/manifest.json"),
        "source_audit_sha256": file_sha256(args.source_audit),
        "implementation": {
            str(p): file_sha256(p)
            for p in (
                Path(__file__),
                Path(source.__file__).parents[2] / "gr00t/rag/context_sensitivity.py",
                Path(source.__file__).parents[2] / "gr00t/rag/ravla.py",
                Path(source.__file__).parents[2] / "gr00t/rag/retriever.py",
                Path(source.__file__).parents[2] / "gr00t/rag/prior_guidance.py",
            )
        },
        "queries": queries,
        "seed": args.seed,
        "denoising_steps": args.denoising_steps,
        "guidance": args.prior_guidance,
        "strength": args.prior_strength,
        "metric": "per_query_frobenius_ratio_valid7_eps1e-8",
        "scopes": ["other_task", "same_task"],
        "scope": "teacher-forced Full demos, disjoint from support; not Raw policy rollouts",
        "is_smoke_sample": args.max_queries is not None,
    }
    signature = digest(fingerprint)
    destination = args.output_dir
    path = destination / "plan.json"
    if path.exists():
        if not args.resume or json.loads(path.read_text())["signature"] != signature:
            raise ValueError("Output exists; resume requires identical checkpoints, cohort and audit settings")
    elif destination.exists() and any(destination.iterdir()):
        raise FileExistsError(destination)
    destination.mkdir(parents=True, exist_ok=True)
    write_json_atomic(path, {"signature": signature, **fingerprint})
    if args.dry_run:
        print(json.dumps({"queries": len(queries), "signature": signature, "smoke": args.max_queries is not None}))
        return
    dataset = policy = None
    rows = []
    started = time.monotonic()
    try:
        policy, info = source.build_policy(config)
        write_json_atomic(destination / "model_info.json", info)
        history_config = json.loads((Path(plan["history"]) / "config.json").read_text())["history_config"]
        ids = sorted({q["episode_index"] for q in queries})
        dataset = LiberoMemMemoryDataset(
            plan["dataset"],
            memory_cache=args.reference_audit / "query_features",
            memory_config=history_config,
            memory_episode_indices=ids,
            video_backend="torchvision_av",
        )
        metadata = torch.load(args.retriever_path / "metadata.pt", map_location="cpu", weights_only=False)
        dataset.set_transforms_metadata(metadata[dataset.tag])
        dataset.transforms.eval()
        collator = DefaultDataCollator()
        vla = policy.vla
        head = vla.action_head
        observations = destination / "observations"
        observations.mkdir(exist_ok=True)
        for episode in ids:
            episode_queries = [q for q in queries if q["episode_index"] == episode]
            record_path = observations / f"episode_{episode:06d}.json"
            if record_path.exists():
                record = json.loads(record_path.read_text())
                if record["signature"] != signature or len(record["rows"]) != len(episode_queries):
                    raise ValueError("Saved episode differs from audit plan")
                rows.extend(record["rows"])
                continue
            episode_rows = []
            for q in episode_queries:
                with torch.inference_mode():
                    sample, _ = evaluation_sample(dataset, episode, q["frame_index"])
                    if getattr(vla.config, "ravla_history_config", None) is None:
                        for key in MEMORY_KEYS:
                            sample.pop(key, None)
                    inputs = collator([sample])
                    query = vla.retriever[0](vla, inputs)[0]
                    task = q["instruction"]
                    bank = vla.memory[task]
                    selected = (query @ bank["keys"].T).topk(1).indices.tolist()
                    relevant = context_inputs(vla.memory, task, selected, query)
                    backbone_inputs, action_inputs = vla.prepare_input({**inputs, **relevant})
                    backbone = vla.backbone(backbone_inputs)
                    # prepare_input casts actions/history/features exactly as serving does.
                    relevant = {k: action_inputs[k] for k in relevant}
                    base_inputs = BatchFeature(
                        {
                            k: action_inputs[k]
                            for k in ("state", "embodiment_id", *MEMORY_KEYS)
                            if k in action_inputs
                        }
                    )
                    if not rows and not episode_rows:
                        sanity = paired_context_predictions(
                            head,
                            backbone,
                            base_inputs,
                            relevant,
                            relevant,
                            seed=query_seed(args.seed, episode, q["frame_index"], "flow_noise"),
                        )
                        assert torch.equal(sanity["reference"], sanity["alternative"])
                        assert torch.equal(sanity["reference"], sanity["fixed_source_alternative"])
                        write_json_atomic(
                            destination / "validation.json",
                            {
                                "same_context_same_noise_exact_zero": True,
                                "physical_actions_shape": list(
                                    physical_actions(policy, sanity["reference"]).shape
                                ),
                                "valid_action_dimensions": 7,
                            },
                        )
                    result = {
                        **q,
                        "retrieved": [
                            {
                                "row": i,
                                "episode_index": int(bank["episode_ids"][i]),
                                "frame_index": int(bank["frame_ids"][i]),
                            }
                            for i in selected
                        ],
                        "random": {},
                        "metrics": {},
                    }
                    for scope in ("other_task", "same_task"):
                        other_task, other_rows = random_context_rows(
                            vla.memory,
                            task,
                            selected,
                            scope=scope,
                            seed=query_seed(args.seed, episode, q["frame_index"], scope),
                        )
                        other = context_inputs(vla.memory, other_task, other_rows, query)
                        # Match native serving's dtype/device casts for both contexts.
                        _, prepared = vla.prepare_input({**inputs, **other})
                        other = {k: prepared[k] for k in other}
                        predictions = paired_context_predictions(
                            head,
                            backbone,
                            base_inputs,
                            relevant,
                            other,
                            seed=query_seed(args.seed, episode, q["frame_index"], "flow_noise"),
                        )
                        reference = predictions["reference"]
                        physical_reference = physical_actions(policy, reference)
                        for intervention, key in (
                            ("total", "alternative"),
                            ("fixed_source", "fixed_source_alternative"),
                        ):
                            alternative = predictions[key]
                            for space, a, b in (
                                ("normalized7", reference[:, :, :7], alternative[:, :, :7]),
                                ("physical7", physical_reference, physical_actions(policy, alternative)),
                            ):
                                metric = relative_contextual_sensitivity(a, b)
                                result["metrics"][f"{scope}/{intervention}/{space}"] = {
                                    k: v.item() for k, v in metric.items()
                                }
                        other_bank = vla.memory[other_task]
                        result["random"][scope] = {
                            "instruction": other_task,
                            "rows": [
                                {
                                    "row": i,
                                    "episode_index": int(other_bank["episode_ids"][i]),
                                    "frame_index": int(other_bank["frame_ids"][i]),
                                }
                                for i in other_rows
                            ],
                        }
                    episode_rows.append(result)
            rows.extend(episode_rows)
            write_json_atomic(record_path, {"signature": signature, "rows": episode_rows})
            summary = summarize(rows, expected=len(queries))
            summary.update(
                signature=signature,
                seconds=time.monotonic() - started,
                gpu_peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                gpu_peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
            )
            write_json_atomic(destination / "summary.json", summary)
            print(
                json.dumps(
                    {
                        "episode": episode,
                        "queries": len(rows),
                        "expected": len(queries),
                        "seconds": round(time.monotonic() - started, 1),
                    }
                ),
                flush=True,
            )
        summary = summarize(rows, expected=len(queries))
        summary.update(
            signature=signature,
            seconds=time.monotonic() - started,
            gpu_peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
            gpu_peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
        )
        write_json_atomic(destination / "summary.json", summary)
        return summary
    finally:
        if dataset is not None:
            dataset.close()
        del policy
        gc.collect()
        torch.cuda.empty_cache()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-path", type=Path, required=True)
    parser.add_argument("--retriever-path", type=Path, required=True)
    parser.add_argument("--reference-audit", type=Path, required=True)
    parser.add_argument("--source-audit", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--frames-per-demo", type=int, default=40)
    parser.add_argument("--max-queries", type=int)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--denoising-steps", type=int, default=4)
    parser.add_argument("--prior-guidance", choices=("none", "fixed", "raw_sim"), default="none")
    parser.add_argument("--prior-strength", type=float, default=0.5)
    parser.add_argument("--gpu-memory-fraction", type=float, default=0.35)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    audit(args)


if __name__ == "__main__":
    main()
