"""Check support/query separation, camera pooling and local/global alignment."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from gr00t.rag.support_memory import (
    frame_progress,
    local_provenance,
    pool_visual_features,
    sampled_frame_ids,
    select_support_manifest,
    validate_support_manifest,
)
from scripts.rag.build_support_memory import extract_demo


def dataset(path="one", task="task"):
    # IDs deliberately do not equal row indices.
    lengths = {7: 9, 23: 14, 41: 1, 80: 8, 95: 12}
    return SimpleNamespace(
        dataset_path=Path(path),
        task_groups={task: list(lengths)},
        trajectory_lengths=list(lengths.values()),
        get_trajectory_index=lambda trajectory: list(lengths).index(trajectory),
    )


def test_selection_is_reproducible_disjoint_and_uses_dataset_scoped_ids():
    datasets = [dataset(), dataset("two", "other task")]
    manifest = select_support_manifest(datasets, seed=42)
    assert manifest == select_support_manifest(datasets, seed=42)
    assert len(manifest["demonstrations"]) == 6
    assert len({r["demo_id"] for r in manifest["demonstrations"]}) == 6
    for task, selection in manifest["tasks"].items():
        support = {r["trajectory_id"] for r in manifest["demonstrations"] if r["task"] == task}
        query = set(selection["query_trajectory_ids"])
        assert support.isdisjoint(query)
        assert support | query == {7, 23, 41, 80, 95}
    validate_support_manifest(manifest, datasets)


def test_manifest_replay_rejects_wrong_source_or_query_leakage():
    datasets = [dataset()]
    manifest = select_support_manifest(datasets)
    bad = deepcopy(manifest)
    bad["tasks"]["task"]["query_trajectory_ids"].append(bad["demonstrations"][0]["trajectory_id"])
    with pytest.raises(ValueError, match="complement"):
        validate_support_manifest(bad, datasets)
    with pytest.raises(ValueError, match="paths/order"):
        validate_support_manifest(manifest, [dataset("different")])
    bad = deepcopy(manifest)
    bad["demonstrations"][0]["num_frames"] += 1
    with pytest.raises(ValueError, match="length"):
        validate_support_manifest(bad, datasets)


def test_frame_sampling_covers_both_ends_and_progress_uses_original_length():
    assert sampled_frame_ids(10, 4) == [0, 4, 8]
    assert sampled_frame_ids(10, 4, include_last=True) == [0, 4, 8, 9]
    assert sampled_frame_ids(9, 4, include_last=True) == [0, 4, 8]
    assert sampled_frame_ids(1, 4, include_last=True) == [0]
    torch.testing.assert_close(frame_progress([0, 4, 9], 10), torch.tensor([0.0, 4 / 9, 1.0]))
    assert frame_progress([0], 1).item() == 0
    with pytest.raises(ValueError, match="positive"):
        sampled_frame_ids(0, 4)


def test_local_rows_keep_source_identity_and_frame_order():
    record = dict(demo_id=6, dataset_id=2, trajectory_id=23, num_frames=14)
    provenance = local_provenance(record, [0, 4, 8, 12])
    assert provenance["demo_ids"].tolist() == [6] * 4
    assert provenance["trajectory_ids"].tolist() == [23] * 4
    assert provenance["dataset_ids"].tolist() == [2] * 4
    assert provenance["demo_lengths"].tolist() == [14] * 4
    torch.testing.assert_close(provenance["frame_progress"], torch.tensor([0, 4, 8, 12]) / 13)


def test_pooling_excludes_text_and_padding_preserves_views_and_dtype():
    ids = torch.tensor([[99, 2, 99, 99, 3, 99, 99, 99, 4]])
    mask = torch.tensor([[0, 1, 1, 1, 1, 1, 1, 1, 1]])
    features = torch.tensor([999, 999, 2, 4, 999, 10, 20, 30, 999], dtype=torch.bfloat16)[None, :, None]
    result = pool_visual_features(features, ids, mask, 99)
    torch.testing.assert_close(result, torch.tensor([[[3.0], [20.0]]], dtype=torch.bfloat16))
    assert result.shape == (1, 2, 1)
    with pytest.raises(ValueError, match="image-token runs"):
        pool_visual_features(features, ids, torch.ones_like(mask), 99)
    with pytest.raises(ValueError, match="No valid visual"):
        pool_visual_features(features, ids, torch.zeros_like(mask), 99)


def test_extraction_links_local_segments_to_full_demo_with_different_strides():
    class Backbone:
        eagle_model = SimpleNamespace(image_token_index=99)

        def __call__(self, inputs):
            # Text and padding are intentionally huge; camera values differ.
            frames = inputs["frames"]
            values = torch.stack(
                [
                    frames * 0 + 999,
                    frames,
                    frames + 10,
                    frames * 0 + 999,
                    frames + 100,
                    frames + 110,
                    frames * 0 + 999,
                ],
                dim=1,
            )
            return {
                "backbone_features": values[:, :, None],
                "backbone_attention_mask": inputs["eagle_attention_mask"],
            }

    vla = SimpleNamespace(backbone=Backbone(), prepare_input=lambda inputs: (inputs, {}))
    fake_dataset = SimpleNamespace(
        transforms=lambda value: value,
        get_step_data=lambda trajectory, frame: {"trajectory": trajectory, "frame": frame},
    )

    def collator(examples):
        frames = torch.tensor([e["frame"] for e in examples], dtype=torch.float32)
        return {
            "frames": frames,
            "eagle_input_ids": torch.tensor([[0, 99, 99, 2, 99, 99, 3]]).repeat(len(examples), 1),
            "eagle_attention_mask": torch.tensor([[0, 1, 1, 1, 1, 1, 1]]).repeat(len(examples), 1),
            "eagle_pixel_values": frames.repeat_interleave(2)[:, None, None, None],
            "action": frames[:, None, None].expand(-1, 16, 32),
        }

    record = dict(demo_id=5, dataset_id=0, trajectory_id=23, task="task", num_frames=10)
    local, global_demo = extract_demo(
        record,
        fake_dataset,
        vla,
        lambda model, inputs: inputs["frames"][:, None],
        collator,
        batch_size=2,
        frame_stride=4,
        global_frame_stride=3,
    )
    assert [v.item() for v in local["frame_ids"]] == [0, 4, 8]
    assert [v.item() for v in local["demo_ids"]] == [5, 5, 5]
    assert [v.item() for v in local["keys"]] == [0, 4, 8]
    assert global_demo["frame_ids"].tolist() == [0, 3, 6, 9]
    expected = torch.tensor([[[5.0], [105.0]], [[8.0], [108.0]], [[11.0], [111.0]], [[14.0], [114.0]]])
    torch.testing.assert_close(global_demo["features"], expected)
    assert global_demo["frame_progress"].tolist() == pytest.approx([0, 1 / 3, 2 / 3, 1])
    for frame, pixels, action, feature in zip(
        [0, 4, 8], local["pixel_values"], local["action"], local["backbone_features"]
    ):
        assert pixels.flatten().tolist() == [frame, frame]
        assert action[0, 0] == frame
        assert feature.shape == (6, 1)  # Padding removed; original text remains in local features.
