"""Preserved DTW batches/RNG, matched negatives and targeted loss gradients."""

import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.nn.functional import normalize

from gr00t.rag.data import AlignedFramesBatchSampler
from gr00t.rag.hard_negative_training import (
    MinedNegativeIndex,
    MinedSample,
    HardNegativeBatchSampler,
    HardNegativeDataset,
    HardNegativeCollator,
    hard_negative_loss,
    training_recipe,
)
from test_retriever_sampling import make_dataset, mixture
from test_history_retriever import model as tiny_retriever, inputs as history_inputs


def pools(data):
    result = {name: [] for name in ("visual_time", "visual_time_action")}
    lengths = dict(zip(map(int, data.datasets[0].trajectory_ids), map(int, data.datasets[0].trajectory_lengths)))
    for _, ep, frame in data.all_frame_paths:
        for name in result:
            if name == "visual_time_action" and frame == 0:
                continue
            targets = [(frame + 2) % lengths[ep]]
            if name == "visual_time":
                targets.append((frame + 3) % lengths[ep])
            for n in targets:
                result[name].append(
                    {
                        "episode_index": ep,
                        "anchor_frame": frame,
                        "negative_frame": n,
                        "id": f"ep{ep}:{frame}:{n}",
                        "action_conflict": name.endswith("action"),
                    }
                )
    return result


def test_real_dtw_positive_batches_and_global_rng_are_preserved(tmp_path):
    dataset, _, _ = make_dataset(tmp_path / "source")
    data = mixture(dataset)
    random.seed(42)
    baseline = list(AlignedFramesBatchSampler(data, 2, 3, 3))
    state = random.getstate()
    for pool in ("visual_time", "visual_time_action"):
        index = MinedNegativeIndex(pools(data), 0, pool)
        random.seed(42)
        wrapped = list(
            HardNegativeBatchSampler(
                AlignedFramesBatchSampler(data, 2, 3, 3), data, index, budget=4, per_anchor=2, seed=9
            )
        )
        assert random.getstate() == state
        for original, batch in zip(baseline, wrapped):
            assert [r.index for r in batch if not r.negative] == original
            for row in (r for r in batch if r.negative):
                assert row.positive == (row.anchor + len(original) // 2) % len(original)
                a, n = data.all_frame_paths[original[row.anchor]], data.all_frame_paths[row.index]
                assert a[:2] == n[:2] and a[2] != n[2]


def test_common_scope_matches_anchor_rows_and_negative_counts_between_pools(tmp_path):
    dataset, _, _ = make_dataset(tmp_path / "source")
    data = mixture(dataset)
    batches = []
    for pool in ("visual_time", "visual_time_action"):
        random.seed(42)
        sampler = HardNegativeBatchSampler(
            AlignedFramesBatchSampler(data, 2, 3, 4),
            data,
            MinedNegativeIndex(pools(data), 0, pool, "common"),
            budget=8,
            per_anchor=2,
        )
        batches.append(list(sampler))
    for first, second in zip(*batches):
        assert [(r.anchor, r.positive) for r in first if r.negative] == [
            (r.anchor, r.positive) for r in second if r.negative
        ]


class AugmentedDataset:
    def __len__(self):
        return 10

    def __getitem__(self, index):
        if index == 9:
            raise ValueError("injected")
        return {
            "values": np.array([random.random(), np.random.rand(), float(torch.rand(()))]),
            "static_image_emb": np.full((index + 1, 2), index, np.float32),
        }


def seed():
    random.seed(12)
    np.random.seed(12)
    torch.manual_seed(12)


def test_negative_augmentation_isolated_and_uses_own_frame_prefix():
    data = AugmentedDataset()
    seed()
    expected = [data[i]["values"] for i in (0, 1)]
    seed()
    wrapped = HardNegativeDataset(data)
    first = wrapped[MinedSample(0)]
    neg = wrapped[MinedSample(3, negative=True, seed=99)]
    again = wrapped[MinedSample(3, negative=True, seed=99)]
    with pytest.raises(ValueError):
        wrapped[MinedSample(9, negative=True, seed=99)]
    second = wrapped[MinedSample(1)]
    np.testing.assert_array_equal(first["values"], expected[0])
    np.testing.assert_array_equal(second["values"], expected[1])
    np.testing.assert_array_equal(neg["values"], again["values"])
    assert neg["static_image_emb"].shape == (4, 2) and np.all(neg["static_image_emb"] == 3)


def test_collator_keeps_simclr_halves_separate_from_negative_rows():
    wrapped = HardNegativeDataset(AugmentedDataset())
    features = [wrapped[MinedSample(i, stats={"positive_rows": 4})] for i in range(4)]
    features += [wrapped[MinedSample(5, True, 0, 2, 33, "pair", True)]]

    def collate(rows):
        assert all("_mined_sample" not in row for row in rows)
        return {"values": np.stack([row["values"] for row in rows])}

    batch = HardNegativeCollator(collate)(features)
    assert len(batch["positive"]["values"]) == 4 and len(batch["negative"]["values"]) == 1
    assert batch["anchor_indices"].tolist() == [0] and batch["positive_indices"].tolist() == [2]


def test_targeted_loss_prefers_dtw_positive_over_negative_and_handles_empty():
    pos = torch.eye(2).repeat(2, 1).requires_grad_()
    a, p = torch.tensor([0, 1]), torch.tensor([2, 3])
    bad = torch.eye(2).requires_grad_()
    good = -bad.detach()
    first, _ = hard_negative_loss(pos, bad, a, p)
    second, _ = hard_negative_loss(pos, good, a, p)
    assert first > second + 0.5
    first.backward()
    assert pos.grad.abs().sum() > 0 and bad.grad.abs().sum() > 0
    zero, _ = hard_negative_loss(pos, None, torch.tensor([]), torch.tensor([]))
    assert zero == 0 and zero.requires_grad


def test_hard_negative_only_loss_trains_history_head_and_reload(tmp_path):
    retriever = tiny_retriever()
    current, mask, history = history_inputs()
    history["static_image_emb"].requires_grad_()
    z = retriever.encode_tokens(current, mask, history)
    neg = retriever.encode_tokens(current[:2] + 1, mask[:2], {k: v[:2] for k, v in history.items()})
    loss, _ = hard_negative_loss(z, neg, torch.tensor([0, 1]), torch.tensor([2, 3]))
    loss.backward()
    assert retriever.history_image_projection.weight.grad.abs().sum() > 0
    assert retriever.linear.weight.grad.abs().sum() > 0
    assert history["static_image_emb"].grad is None
    retriever.save_pretrained(tmp_path)
    restored = type(retriever).from_pretrained(tmp_path).eval()
    torch.testing.assert_close(z, restored.encode_tokens(current, mask, history), atol=0, rtol=0)


def test_bf16_loss_is_fp32_and_gradients_finite():
    q = normalize(torch.randn(4, 8), dim=-1).to(torch.bfloat16).requires_grad_()
    n = normalize(torch.randn(2, 8), dim=-1).to(torch.bfloat16).requires_grad_()
    value, _ = hard_negative_loss(q, n, torch.tensor([0, 1]), torch.tensor([2, 3]))
    assert value.dtype == torch.float32 and torch.isfinite(value)
    value.backward()
    assert torch.isfinite(q.grad).all() and torch.isfinite(n.grad).all()


@pytest.mark.parametrize(
    "field,value",
    [("hard_negative_temperature", 0), ("hard_negative_weight", -1), ("hard_negative_anchor_scope", "oracle")],
)
def test_invalid_recipe_rejected(field, value):
    config = SimpleNamespace(
        hard_negative_anchor_scope="common",
        hard_negative_budget=4,
        hard_negatives_per_anchor=1,
        hard_negative_weight=0.1,
        hard_negative_temperature=0.1,
        hard_negative_margin=0.05,
    )
    setattr(config, field, value)
    with pytest.raises(ValueError):
        training_recipe({"pool": "visual_time"}, config)
