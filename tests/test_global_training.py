"""Check frozen delta targets, support/query splits and source validation."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from gr00t.rag.delta_reconstruction import FeatureDeltaDecoder
from gr00t.rag.global_training import (
    ManifestQueryDataset,
    inspect_training_sources,
    split_query_trajectories,
    validate_support_bank,
)
from gr00t.rag.support_memory import (
    SCHEMA_VERSION,
    VIEW_KEYS,
    frame_progress,
    local_provenance,
    select_support_manifest,
)


def test_delta_targets_stay_within_demo_and_camera_and_ignore_nan_padding():
    decoder = FeatureDeltaDecoder(input_dim=1, dim=8, heads=2)
    with torch.no_grad():
        decoder.output[-1].weight.zero_()
        decoder.output[-1].bias.zero_()
    features = torch.tensor(
        [
            [[[0.0], [100.0]], [[2.0], [104.0]], [[6.0], [110.0]]],
            [[[900.0], [1000.0]], [[float("nan")], [float("nan")]], [[float("nan")], [float("nan")]]],
        ]
    )
    mask = torch.tensor([[True, True, True], [True, False, False]])
    progress = torch.tensor([[0.0, 0.5, 1.0], [0.0, float("nan"), float("nan")]])
    features.requires_grad_()
    tokens = torch.randn(2, 3, 8, requires_grad=True)
    stats = decoder(tokens, features, progress, mask)
    # Four within-camera changes: 2,4,4,6. No transition into another demo.
    assert stats["delta_loss"].item() == 18
    assert stats["delta_target_mse"].item() == 18
    stats["delta_loss"].backward()
    assert features.grad is None
    assert torch.isfinite(tokens.grad).all()


def test_delta_backpropagates_to_global_context_and_regresses_in_fp32():
    torch.manual_seed(4)
    decoder = FeatureDeltaDecoder(input_dim=6, dim=16, heads=2)
    tokens = torch.randn(2, 3, 16, requires_grad=True)
    features = torch.randn(2, 4, 2, 6).bfloat16()
    positions = torch.linspace(0, 1, 4).repeat(2, 1)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        result = decoder(tokens, features, positions)
    assert result["delta_loss"].dtype == torch.float32
    result["delta_loss"].backward()
    assert tokens.grad.abs().sum() > 0 and torch.isfinite(tokens.grad).all()
    for parameter in decoder.parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()


def test_single_frame_or_no_valid_adjacent_frames_have_zero_auxiliary_loss():
    decoder = FeatureDeltaDecoder(input_dim=2, dim=8, heads=2)
    for time, mask in [(1, [[True]]), (3, [[True, False, True]])]:
        tokens = torch.randn(1, 3, 8, requires_grad=True)
        result = decoder(tokens, torch.randn(1, time, 2, 2), torch.zeros(1, time), torch.tensor(mask))
        assert result["delta_loss"].item() == 0
        result["delta_loss"].backward()
        assert torch.count_nonzero(tokens.grad) == 0


def selection():
    ids, lengths = [7, 23, 41, 80, 95], [3, 4, 5, 6, 7]
    dataset = SimpleNamespace(
        dataset_path=Path("libero_goal"),
        trajectory_lengths=lengths,
        task_groups={"task": ids},
        get_trajectory_index=lambda t: ids.index(t),
        get_step_data=lambda t, f: (t, f),
        transforms=lambda x: x,
    )
    manifest = select_support_manifest([dataset], num_trajs_per_task=1, seed=42)
    return dataset, manifest


def test_training_and_validation_query_frames_are_disjoint_from_support():
    dataset, manifest = selection()
    split = split_query_trajectories(manifest, validation_trajs_per_task=1, seed=42)
    assert split == split_query_trajectories(manifest, 1, 42)
    train = ManifestQueryDataset([dataset], manifest, split["train"])
    validation = ManifestQueryDataset([dataset], manifest, split["validation"])
    train_ids = {t for _, t, _ in train.frame_paths}
    val_ids = {t for _, t, _ in validation.frame_paths}
    support_ids = {r["trajectory_id"] for r in manifest["demonstrations"]}
    assert not train_ids & val_ids and not train_ids & support_ids and not val_ids & support_ids
    assert train[0] == train.frame_paths[0][1:]
    bad = deepcopy(split["train"])
    bad["task"].append(next(iter(support_ids)))
    with pytest.raises(ValueError, match="query partition"):
        ManifestQueryDataset([dataset], manifest, bad)


def test_bank_validator_rejects_wrong_local_or_global_provenance():
    _, manifest = selection()
    manifest["extraction"] = {"frame_stride": 1, "global_frame_stride": 1}
    record = manifest["demonstrations"][0]
    demo_id, length = record["demo_id"], record["num_frames"]
    ids = list(range(length))
    memory = {
        "task": {
            **local_provenance(record, ids),
            "keys": torch.zeros(length, 2),
            "action": torch.zeros(length, 4, 3),
            "pixel_values": torch.zeros(length, 2, 3, 1, 1),
            "backbone_features": torch.zeros(length, 5, 6),
            "backbone_attention_mask": torch.ones(length, 5),
        }
    }
    cache = {
        "schema_version": SCHEMA_VERSION,
        "view_keys": list(VIEW_KEYS),
        "demonstrations": {
            demo_id: {
                **record,
                "features": torch.zeros(length, 2, 6),
                "frame_ids": torch.tensor(ids),
                "frame_progress": frame_progress(ids, length),
            }
        },
    }
    validate_support_bank(manifest, memory, cache)
    bad = deepcopy(memory)
    bad["task"]["trajectory_ids"][0] += 1
    with pytest.raises(ValueError, match="provenance"):
        validate_support_bank(manifest, bad, cache)
    bad = deepcopy(cache)
    bad["demonstrations"][demo_id]["frame_ids"][-1] += 1
    with pytest.raises(ValueError, match="frame order"):
        validate_support_bank(manifest, memory, bad)


def test_training_source_requires_base_id_data_and_original_normalization(tmp_path):
    base, retriever, bank = [tmp_path / name for name in ("base", "retriever", "bank")]
    for path in (base, retriever, bank):
        path.mkdir()
    (base / "config.json").write_text(json.dumps({"architectures": ["GR00T_N1_5"]}))
    (bank / "metadata.pt").write_bytes(b"id normalization")
    manifest = {
        "datasets": [{"path": str(tmp_path / "libero_goal")}],
        "extraction": {
            "checkpoint": {"path": str(base), "files": []},
            "retriever": {"path": str(retriever), "files": []},
            "metadata_sha256": hashlib.sha256((bank / "metadata.pt").read_bytes()).hexdigest(),
        },
    }

    def write(value):
        (bank / "support_manifest.json").write_text(json.dumps(value))

    write(manifest)
    assert inspect_training_sources(bank, retriever)[1] == base
    bad = deepcopy(manifest)
    bad["datasets"][0]["path"] = str(tmp_path / "libero_10")
    write(bad)
    with pytest.raises(ValueError, match="held-out Long"):
        inspect_training_sources(bank, retriever)
    write(manifest)
    (base / "config.json").write_text(json.dumps({"architectures": ["RAVLA"]}))
    with pytest.raises(ValueError, match="GR00T base"):
        inspect_training_sources(bank, retriever)
    (base / "config.json").write_text(json.dumps({"architectures": ["GR00T_N1_5"]}))
    (bank / "metadata.pt").write_bytes(b"changed statistics")
    with pytest.raises(ValueError, match="normalization metadata"):
        inspect_training_sources(bank, retriever)
