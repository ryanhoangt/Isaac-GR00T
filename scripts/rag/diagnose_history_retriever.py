"""Measure BF16 history batch sensitivity with current tokens/candidate keys fixed.

This builds a small diagnostic candidate set, not a production retrieval bank
and not an accuracy/success-rate evaluation. Reuse it after full training.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import normalize

from examples.Libero_Mem.feature_cache import VideoEpisode
from examples.Libero_Mem.memory_dataset import LiberoMemMemoryDataset
from gr00t.data.memory_config import prepare_frame_sampling
from gr00t.data.memory_transform import MEMORY_KEYS
from gr00t.data.visual_features import FrozenMemoryVisionEncoder, validate_memory_vision_signature
from gr00t.model.gr00t_n1 import GR00T_N1_5
from gr00t.model.transforms import DefaultDataCollator
from gr00t.rag.retriever import RetrieverWrapperWithHead


def ranking_comparison(first, second, candidates):
    """FP32 cosine scores expose drift without BF16 score quantization."""
    first, second, candidates = (normalize(x.float(), dim=-1) for x in (first, second, candidates))
    a, b = first @ candidates.T, second @ candidates.T
    margins = a.topk(2, dim=-1).values
    return {
        "z_relative_l2": float((first - second).norm() / first.norm()),
        "z_cosine_per_query": (first * second).sum(-1).tolist(),
        "score_max_abs_difference": float((a - b).abs().max()),
        "top1_agreement": float((a.argmax(-1) == b.argmax(-1)).float().mean()),
        "first_top1_indices": a.argmax(-1).tolist(),
        "second_top1_indices": b.argmax(-1).tolist(),
        "first_top1_margins": (margins[:, 0] - margins[:, 1]).tolist(),
    }


@torch.inference_mode()
def diagnose(args):
    if (
        not args.query_frames
        or min(args.query_frames) < 0
        or len(set(args.query_frames)) != len(args.query_frames)
    ):
        raise ValueError("Choose distinct nonnegative query frame indices")
    if min(args.batch_size, args.candidates) < 2:
        raise ValueError("batch_size and candidates must be at least two")
    if args.output.exists():
        raise FileExistsError("Choose a fresh diagnostic output JSON")
    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats(device)
    retriever = RetrieverWrapperWithHead.from_pretrained(args.retriever_path).to(device, torch.bfloat16).eval()
    if retriever.history_config is None:
        raise ValueError("Choose a history-conditioned checkpoint")
    vla = (
        GR00T_N1_5.from_pretrained(
            retriever.config.args["pretrained_model_path"], torch_dtype=torch.bfloat16, device_map=device
        )
        .eval()
        .requires_grad_(False)
    )
    vla.compute_dtype = vla.config.compute_dtype = "bfloat16"
    config = retriever.history_config
    encoder = FrozenMemoryVisionEncoder(vla.backbone.eagle_model, config, device=device, compute_dtype="bfloat16")
    dataset = LiberoMemMemoryDataset(
        args.dataset_path, memory_cache=args.feature_cache, memory_config=config, video_backend="torchvision_av"
    )
    try:
        validate_memory_vision_signature(
            encoder.signature,
            dataset.memory_encoder_signature,
            mismatch_context="Diagnostic backbone differs from cache",
        )
        dataset.transforms.eval()
        demos = next((ids for ids in dataset.task_groups.values() if len(ids) >= 2), None)
        if demos is None:
            raise ValueError("Diagnostic needs two demonstrations of one instruction")
        query_episode, candidate_episode = map(int, demos[:2])
        job = dataset._memory_jobs[query_episode]
        if max(args.query_frames) >= job["source_length"]:
            raise ValueError("Query frame is outside selected episode")
        source_id, _ = dataset._episode_bindings[query_episode]
        cached = dataset._get_memory_features(source_id)
        # Preserve original 16-frame chunk boundaries, including end-of-episode.
        stop = min(job["source_length"], (max(args.query_frames) // 16 + 1) * 16)
        reader = VideoEpisode(job)
        try:
            frames = reader.read(0, stop)
        finally:
            reader.close()
        dtype = dataset._cache_manifest["feature_spec"]["storage_dtype"]

        def encode_history(batch_size):
            return np.concatenate(
                [encoder.encode(frames[i : i + batch_size]) for i in range(0, len(frames), batch_size)]
            ).astype(dtype)

        batch_one, batch_sixteen = encode_history(1), encode_history(16)
        collate = DefaultDataCollator()
        candidate_length = len(dataset._episode_bindings[candidate_episode][1])
        candidate_frames = np.unique(np.linspace(0, candidate_length - 1, args.candidates, dtype=int)).tolist()
        if len(candidate_frames) < 2:
            raise ValueError("Diagnostic candidate episode needs at least two frames")

        def observations(episode, indices):
            return collate([dataset.transforms(dataset.get_step_data(episode, index)) for index in indices])

        candidate_keys = torch.cat(
            [
                retriever(vla, observations(candidate_episode, candidate_frames[start : start + args.batch_size]))
                for start in range(0, len(candidate_frames), args.batch_size)
            ]
        )
        queries = observations(query_episode, args.query_frames)
        current, current_mask = retriever.current_tokens(vla, queries)

        def embed(features):
            histories = [prepare_frame_sampling(features, step, config) for step in args.query_frames]
            history = {key: np.stack([item[key] for item in histories]) for key in MEMORY_KEYS}
            return retriever.encode_tokens(current, current_mask, history)

        z_cache, z_one, z_sixteen = (embed(features) for features in (cached, batch_one, batch_sixteen))
        cached_prefix = np.asarray(cached[:stop], dtype=np.float32)
        delta = batch_one.astype(np.float32) - batch_sixteen.astype(np.float32)
        report = {
            "checkpoint": str(args.retriever_path.resolve()),
            "query_episode": query_episode,
            "query_frames": args.query_frames,
            "candidate_episode": candidate_episode,
            "candidate_frames": candidate_frames,
            "history_config": config,
            "encoded_frames": stop,
            "cache_episode_batch_size": dataset._cache_records[source_id]["batch_size"],
            "batch1_vs_batch16_feature_relative_l2": float(
                np.linalg.norm(delta) / np.linalg.norm(batch_sixteen.astype(np.float32))
            ),
            "batch16_vs_cache_feature_max_abs": float(
                np.abs(batch_sixteen.astype(np.float32) - cached_prefix).max()
            ),
            "batch16_vs_batch1": ranking_comparison(z_sixteen, z_one, candidate_keys),
            "cache_vs_batch1": ranking_comparison(z_cache, z_one, candidate_keys),
            "gpu_peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 1024**3,
            "scope": "Small diagnostic candidate set; current tokens and candidate keys held fixed. Not retrieval accuracy or rollout success.",
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))
        return report
    finally:
        dataset.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retriever-path", type=Path, required=True)
    parser.add_argument("--dataset-path", type=Path, required=True)
    parser.add_argument("--feature-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--query-frames", type=int, nargs="+", default=[0, 7, 31, 63])
    parser.add_argument("--candidates", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=2)
    diagnose(parser.parse_args())


if __name__ == "__main__":
    main()
