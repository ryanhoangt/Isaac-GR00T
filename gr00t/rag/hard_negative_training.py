"""Opt-in mined negatives beside unchanged RA-VLA DTW positive batches.

No annotation-based selection, architecture change or new backbone parameters.
Positive batches retain the original ordering and SimCLR denominator. Extra
negatives receive their own causal prefix and a targeted two-way ranking loss.
"""

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset, Sampler

from gr00t.data.memory_cache import file_sha256
from gr00t.data.visual_features import validate_memory_vision_signature

POOLS = ("visual_time", "visual_time_action")


def training_recipe(spec, config):
    if spec is None:
        return None
    if (
        config.hard_negative_anchor_scope not in ("common", "selected")
        or min(config.hard_negative_budget, config.hard_negatives_per_anchor) < 1
        or not np.isfinite(config.hard_negative_weight)
        or config.hard_negative_weight <= 0
        or not np.isfinite(config.hard_negative_temperature)
        or config.hard_negative_temperature <= 0
        or not np.isfinite(config.hard_negative_margin)
        or config.hard_negative_margin < 0
    ):
        raise ValueError("Invalid mined-negative training recipe")
    return {
        **spec,
        "anchor_scope": config.hard_negative_anchor_scope,
        "budget": config.hard_negative_budget,
        "per_anchor": config.hard_negatives_per_anchor,
        "weight": config.hard_negative_weight,
        "temperature": config.hard_negative_temperature,
        "margin": config.hard_negative_margin,
    }


def hard_negative_spec(export, pool, dataset_paths, history, *, training_fold=None):
    """Metadata-only binding usable by the fold launcher before model loading."""
    if export is None:
        return None
    if history is None or pool not in POOLS:
        raise ValueError("Mined negatives require a history retriever and a known pool")
    root = Path(export).expanduser().resolve(strict=True)
    meta_path = root / "metadata.json"
    metadata = json.loads(meta_path.read_text())
    signature = metadata["signature"]
    if metadata["status"] != "complete" or signature["views"] != "both":
        raise ValueError("Training requires a complete two-camera mining export")
    primary = Path(signature["dataset"]["path"]).resolve()
    paths = [Path(p).resolve() for p in dataset_paths]
    if paths.count(primary) != 1 or (training_fold is not None and signature["training_fold"] != training_fold):
        raise ValueError("Mining must belong to the primary TRAIN dataset/fold")
    index = paths.index(primary)
    if signature["history_manifest_sha256"] != history["caches"][index]["manifest_sha256"]:
        raise ValueError("Mining and training history cache provenance differ")
    validate_memory_vision_signature(
        signature["encoder"], history["encoder"], mismatch_context="Mining and training vision encoders differ"
    )
    from examples.Libero_Mem.training import _dataset

    if _dataset(primary, fold=signature["training_fold"]) != signature["dataset"]:
        raise ValueError("Mining source dataset metadata changed")
    hashes = {}
    for name in POOLS:
        hashes[name] = file_sha256(root / f"{name}.jsonl")
        if hashes[name] != metadata["pairs_sha256"][name]:
            raise ValueError("Mining pool changed after export")
    return {
        "version": 1,
        "export": str(root),
        "fingerprint": metadata["fingerprint"],
        "pool": pool,
        "primary_dataset_index": index,
        "training_fold": signature["training_fold"],
        "pool_sha256": hashes,
        "mining_settings": signature["mining"],
        "uses_progress_labels": False,
    }


class MinedNegativeIndex:
    def __init__(self, pools, primary_dataset_index, pool, anchor_scope="common"):
        if pool not in POOLS or anchor_scope not in ("common", "selected"):
            raise ValueError("Choose a known pool and common/selected anchor scope")
        self.pool, self.scope, self.dataset_index = pool, anchor_scope, primary_dataset_index
        self.pools = {}
        for name in POOLS:
            groups = {}
            for record in pools[name]:
                key = (primary_dataset_index, record["episode_index"], record["anchor_frame"])
                groups.setdefault(key, []).append(record)
            self.pools[name] = groups
        self.eligible = set(self.pools[pool])
        if anchor_scope == "common":
            self.eligible &= set(self.pools[POOLS[0]]) & set(self.pools[POOLS[1]])
        if not self.eligible:
            raise ValueError("No eligible mined-negative anchors")

    def candidates(self, frame_path):
        return (
            self.pools[self.pool].get(tuple(map(int, frame_path)), [])
            if tuple(frame_path) in self.eligible
            else []
        )

    def available_count(self, frame_path, cap):
        if tuple(frame_path) not in self.eligible:
            return 0
        names = POOLS if self.scope == "common" else (self.pool,)
        return min(cap, *(len(self.pools[name][tuple(frame_path)]) for name in names))


def load_training_index(spec, dataset, normalization_path, *, anchor_scope="common"):
    """Reuse unit-1 reader; independently check rows and TRAIN-normalized actions.

    Comparing normalized action arrays avoids relying on torch.save byte identity
    for two semantically identical mixture-metadata files. No phase audit is read.
    """
    from scripts.rag.inspect_intra_traj_negatives import load_export
    from scripts.rag.mine_intra_traj_negatives import action_normalizer, ParquetDataset

    root = Path(spec["export"])
    metadata, pools, episodes = load_export(root)
    for name in POOLS:
        if metadata["pairs_sha256"][name] != spec["pool_sha256"][name]:
            raise ValueError("Mining changed after training planning")
    adapter = ParquetDataset(dataset.dataset_path, "libero_mem")
    normalize = action_normalizer(Path(normalization_path).parent)
    frame_sets = {}
    settings = metadata["signature"]["mining"]
    for ep, record in episodes.items():
        if adapter.source(ep) != record["source"]:
            raise ValueError("Mining episode vectors/videos changed")
        path = root / "episodes" / f"episode_{ep:06d}.npz"
        if file_sha256(path) != record["descriptor_sha256"]:
            raise ValueError("Mined descriptor/action artifact changed")
        with np.load(path, allow_pickle=False) as data:
            raw = np.stack(adapter.get_trajectory_data(ep)[adapter.action_column])
            if not np.array_equal(normalize(raw), data["normalized_actions"]):
                raise ValueError("Mining and training action normalization differ")
            frame_sets[ep] = set(map(int, data["frame_ids"]))
    for name, rows in pools.items():
        counts = {}
        for row in rows:
            ep, a, n = row["episode_index"], row["anchor_frame"], row["negative_frame"]
            if (
                ep not in episodes
                or row["episode_key"] != episodes[ep]["episode_key"]
                or a not in frame_sets[ep]
                or n not in frame_sets[ep]
                or abs(a - n) < settings["min_gap"]
                or row["visual_cosine"] < settings["min_cosine"]
                or min(row["camera_cosines"]) < settings["min_camera_cosine"]
            ):
                raise ValueError("Invalid mined-negative identity or visual/time constraints")
            if name == "visual_time_action" and (
                not row["action_conflict"]
                or row["action_rmse_min_shift"] < settings["min_action_rmse"]
                or row["disagreement_fraction_min_shift"] < settings["min_disagreement_fraction"]
            ):
                raise ValueError("Invalid action-gated candidate")
            key = (ep, a)
            counts[key] = counts.get(key, 0) + 1
            if counts[key] > settings["negatives_per_anchor"]:
                raise ValueError("Mined per-anchor cap exceeded")
    index = MinedNegativeIndex(pools, spec["primary_dataset_index"], spec["pool"], anchor_scope)
    return index, {
        "eligible_anchors": len(index.eligible),
        "pool_pairs": len(pools[spec["pool"]]),
        "normalization_matches_all_mined_episodes": True,
        "episodes": len(episodes),
    }


@dataclass(frozen=True)
class MinedSample:
    index: int
    negative: bool = False
    anchor: int = -1
    positive: int = -1
    seed: int = 0
    pair_id: str = ""
    action_conflict: bool = False
    stats: dict | None = None


class HardNegativeBatchSampler(Sampler):
    """Append mined rows using local RNG; never resample/filter DTW positives."""

    def __init__(self, positive_sampler, mixture, index, *, budget=32, per_anchor=1, seed=42):
        if min(budget, per_anchor) < 1:
            raise ValueError("Negative budget/per-anchor cap must be positive")
        self.base, self.mixture, self.index = positive_sampler, mixture, index
        self.budget, self.per_anchor, self.seed = budget, per_anchor, seed

    def __len__(self):
        return len(self.base)

    def __iter__(self):
        for step, batch in enumerate(self.base):
            count = len(batch)
            if count % 2:
                raise ValueError("DTW positives require two equal halves")
            rng = random.Random(int(hashlib.sha256(f"mined:{self.seed}:{step}".encode()).hexdigest()[:16], 16))
            eligible = [
                i
                for i, value in enumerate(batch)
                if self.index.available_count(self.mixture.all_frame_paths[value], self.per_anchor)
            ]
            rng.shuffle(eligible)
            requests = []
            for i in eligible:
                path = tuple(map(int, self.mixture.all_frame_paths[batch[i]]))
                number = min(self.index.available_count(path, self.per_anchor), self.budget - len(requests))
                if number <= 0:
                    break
                chosen = rng.sample(self.index.candidates(path), number)
                for pair in chosen:
                    target = (path[0], path[1], pair["negative_frame"])
                    flat = self.mixture.all_frame_paths_inverted[target]
                    requests.append(
                        MinedSample(
                            flat,
                            True,
                            i,
                            (i + count // 2) % count,
                            rng.getrandbits(32),
                            pair["id"],
                            pair["action_conflict"],
                        )
                    )
            stats = {
                "eligible_positive_rows": len(eligible),
                "negative_rows": len(requests),
                "positive_rows": count,
                "budget": self.budget,
            }
            positives = [MinedSample(int(value), stats=stats if i == 0 else None) for i, value in enumerate(batch)]
            yield positives + requests


@contextmanager
def isolated_negative_rng(seed):
    states = random.getstate(), np.random.get_state(), torch.get_rng_state()
    try:
        random.seed(seed)
        np.random.seed(seed)
        torch.set_rng_state(torch.Generator().manual_seed(seed).get_state())
        yield
    finally:
        random.setstate(states[0])
        np.random.set_state(states[1])
        torch.set_rng_state(states[2])


class HardNegativeDataset(Dataset):
    def __init__(self, mixture):
        self.mixture = mixture

    def __len__(self):
        return len(self.mixture)

    def __getitem__(self, request):
        if request.negative:
            with isolated_negative_rng(request.seed):
                feature = self.mixture[request.index]
        else:
            feature = self.mixture[request.index]
        return {**feature, "_mined_sample": request}


class HardNegativeCollator:
    def __init__(self, collator):
        self.collator = collator

    def __call__(self, features):
        positives, negatives, links = [], [], []
        for feature in features:
            row = dict(feature)
            request = row.pop("_mined_sample")
            if request.negative:
                negatives.append(row)
                links.append(request)
            else:
                positives.append(row)
        return {
            "positive": self.collator(positives),
            "negative": self.collator(negatives) if negatives else None,
            "anchor_indices": torch.tensor([r.anchor for r in links], dtype=torch.long),
            "positive_indices": torch.tensor([r.positive for r in links], dtype=torch.long),
            "pair_ids": [r.pair_id for r in links],
            "stats": features[0]["_mined_sample"].stats,
            "action_conflict_fraction": float(np.mean([r.action_conflict for r in links])) if links else None,
        }


def hard_negative_loss(positives, negatives, anchors, partners, *, temperature=0.1, margin=0.05):
    """FP32 two-way ranking: softplus((s_neg - s_DTW_positive + margin)/T)."""
    if not np.isfinite(temperature) or temperature <= 0 or not np.isfinite(margin) or margin < 0:
        raise ValueError("Hard-negative temperature/margin must be valid")
    if negatives is None or len(negatives) == 0:
        return positives.float().sum() * 0, {"hard_negative_gap": None, "hard_negative_violation_fraction": None}
    if (
        positives.ndim != 2
        or negatives.ndim != 2
        or positives.shape[1] != negatives.shape[1]
        or len(anchors) != len(negatives)
        or len(partners) != len(negatives)
    ):
        raise ValueError("Invalid mined-negative embeddings or pair links")
    anchors, partners = anchors.to(positives.device), partners.to(positives.device)
    a, p, n = positives[anchors].float(), positives[partners].float(), negatives.float()
    positive_sim, negative_sim = (a * p).sum(-1), (a * n).sum(-1)
    value = F.softplus((negative_sim - positive_sim + margin) / temperature).mean()
    return value, {
        "hard_negative_gap": float((positive_sim - negative_sim).detach().mean()),
        "hard_negative_violation_fraction": float((negative_sim + margin > positive_sim).float().mean()),
    }
