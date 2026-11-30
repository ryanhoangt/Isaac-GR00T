"""Scorer validity, annotation safeguards and paired evaluation semantics."""

import numpy as np
import pytest
import torch

from examples.Libero_Mem.retrieval_audit import (
    progress_labels,
    score_query,
    stratified_frames,
    summarize,
)
from scripts.rag.audit_libero_mem_retrieval import evaluation_sample, repeat_current, reverse_past


def boxes(texts):
    return [{"robot": [10, [0, 0, 1, 1], text]} for text in texts]


def test_annotation_alignment_and_monotonicity():
    frames = boxes(["0", "0", "one: bowl 1 on plate 1", "two: bowl 1 on plate 1"])
    labels, _ = progress_labels(frames, frames, total=2)
    assert labels.tolist() == [0, 0, 1, 2]
    for bad in (["0", "two: bowl 1 on plate 1"], ["0", "one: a", "0"], ["0", "bad"]):
        with pytest.raises(ValueError):
            progress_labels(boxes(bad), boxes(bad), total=2)
    with pytest.raises(ValueError, match="disagree"):
        progress_labels(frames, boxes(["0"] * 4), total=2)


def test_query_selection_removes_boundary_and_truncated_chunks():
    labels = [0] * 20 + [1] * 20 + [2] * 20
    frames = stratified_frames(labels, per_progress=6, boundary_guard=2)
    assert len(frames) == 14
    assert all(f + 16 <= len(labels) for f in frames)
    assert all(abs(f - b) > 2 for f in frames for b in (20, 40))
    assert set(np.array(labels)[frames]) == {0, 1, 2}


def test_multi_positive_hit_coverage_and_action_denominators():
    result = score_query([0.2, 0.9, 0.4], [0.1, 0.9, 0.8], 1, [1, 2, 1], [0.5, np.nan, 0.1], counting=True)
    assert result["progress_hit1"] == 0 and result["progress_hit5"] == 1
    assert result["oracle_coverage"] == 1 and result["wrong_cycle1"] == 1
    assert result["wrong_cycle1_mixed_visual"] == 1
    assert result["action_regret1"] is None and result["action_valid_top1"] == 0
    result = score_query([0.2, 0.1, 0.4], [0.1, 0.9, 0.8], 3, [1, 2, 1], [0.5, 0.9, 0.1])
    assert result["oracle_coverage"] == 0 and result["progress_hit1_covered"] is None
    assert result["action_regret1"] == 0 and result["wrong_cycle1"] is None


def test_reverse_preserves_current_positions_padding_and_breaks_time_associations():
    history = {
        "static_image_emb": torch.arange(80.0).reshape(1, 80, 1),
        "static_pos_emb": torch.arange(80.0).reshape(1, 80, 1) + 100,
        "static_mask": torch.arange(80)[None] < 64,
    }
    other, changed = reverse_past(history)
    assert changed == [True]
    assert torch.equal(other["static_image_emb"][:, :16], history["static_image_emb"][:, 32:48])
    assert torch.equal(other["static_image_emb"][:, 48:], history["static_image_emb"][:, 48:])
    assert torch.equal(other["static_pos_emb"], history["static_pos_emb"])
    assert torch.equal(other["static_mask"], history["static_mask"])
    assert history["static_image_emb"][0, 0, 0] == 0


def test_repeated_current_keeps_times_and_uses_only_last_observed_frame():
    history = {
        "static_image_emb": torch.arange(80.0).reshape(1, 80, 1),
        "static_pos_emb": torch.arange(80.0).reshape(1, 80, 1) + 100,
        "static_mask": torch.arange(80)[None] < 64,
    }
    repeated = repeat_current(history)
    expected = history["static_image_emb"][:, 48:64]
    for start in range(0, 64, 16):
        assert torch.equal(repeated["static_image_emb"][:, start : start + 16], expected)
    assert torch.equal(repeated["static_image_emb"][:, 64:], history["static_image_emb"][:, 64:])
    assert torch.equal(repeated["static_pos_emb"], history["static_pos_emb"])


def test_action_labels_survive_final_eval_transform_without_enabling_augmentation():
    from types import SimpleNamespace

    def normalize(data):
        return {**data, "action": data["action"] * 2 - 1}

    def final_eval(data):
        return {key: value for key, value in data.items() if key != "action"}

    dataset = SimpleNamespace(
        get_step_data=lambda episode, frame: {"action": np.full((16, 7), 0.7), "state": np.zeros(8)},
        transforms=SimpleNamespace(transforms=[normalize, final_eval]),
    )
    inputs, action = evaluation_sample(dataset, 0, 1)
    assert "action" not in inputs and action.shape == (16, 7)
    np.testing.assert_allclose(action, 0.4)


def test_macro_equal_demo_and_paired_bootstrap():
    rows = []
    for task, episode, count in ((2, 0, 1), (2, 1, 9), (4, 2, 2)):
        for _ in range(count):
            for model in ("current", "history"):
                row = score_query([1, 0], [1, 0], 0, [0, 1], [0.1, 0.2])
                row["progress_hit1"] = float(model == "history" or episode == 1)
                rows.append({"task_number": task, "episode_index": episode, "model": model, **row})
    result = summarize(rows, bootstrap=30)
    assert result["models"]["current"]["progress_hit1"]["macro"] == 0.25
    assert result["models"]["history"]["progress_hit1"]["macro"] == 1
    assert result["paired_delta_history_minus_current"]["progress_hit1"]["delta"] == 0.75
    assert result["models"]["current"]["wrong_cycle1"]["macro"] is None
