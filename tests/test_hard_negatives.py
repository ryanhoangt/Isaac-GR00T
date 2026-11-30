"""Unsupervised pool selection, action-gated ablation and artifact integrity."""

from dataclasses import replace

import numpy as np
import pytest

from gr00t.rag.hard_negatives import MiningConfig, mine_episode


def settings():
    return MiningConfig(
        horizon=4,
        min_gap=8,
        min_cosine=0.95,
        min_camera_cosine=0.9,
        min_action_rmse=0.5,
        step_rmse_threshold=0.4,
        min_disagreement_fraction=0.75,
        shift_tolerance=1,
        negatives_per_anchor=1,
    )


def test_visual_time_keeps_identical_actions_and_action_pool_has_independent_cap():
    frames = np.array([0, 8, 16, 24])
    descriptors = np.ones((4, 2, 6), np.float32)
    actions = np.zeros((32, 7), np.float32)
    actions[16:24] = 1
    result = mine_episode(frames, descriptors, actions, settings())
    assert next(p for p in result["pairs"] if p["anchor_frame"] == 0)["negative_frame"] == 8
    strict = next(p for p in result["action_conflict_pairs"] if p["anchor_frame"] == 0)
    assert strict["negative_frame"] == 16 and strict["action_conflict"]
    assert strict not in result["pairs"]  # strict pool is not a filter of the capped first pool
    for field in ("pairs", "action_conflict_pairs"):
        anchors = [p["anchor_frame"] for p in result[field]]
        assert len(anchors) == len(set(anchors))
        assert all(p["frame_gap"] >= 8 for p in result[field])


def test_identical_actions_remain_in_visual_time_pool_without_phase_labels():
    result = mine_episode(np.array([0, 8]), np.ones((2, 2, 6)), np.zeros((16, 7)), settings())
    assert len(result["pairs"]) == 2 and not result["action_conflict_pairs"]
    assert all(not p["action_conflict"] for p in result["pairs"])


def test_wrist_gate_rejects_front_only_visual_aliasing():
    descriptors = np.ones((2, 2, 6))
    descriptors[1, 1] = -1
    result = mine_episode(np.array([0, 8]), descriptors, np.zeros((16, 7)), settings())
    assert result["counts"]["time_gate"] == 2 and result["counts"]["visual_gate"] == 0


def test_small_temporal_shift_does_not_create_action_conflict():
    actions = np.zeros((16, 7), np.float32)
    actions[:4] = np.array([0, 1, 0, 1])[:, None]
    actions[8:13] = np.array([1, 0, 1, 0, 1])[:, None]
    result = mine_episode(np.array([0, 8]), np.ones((2, 2, 6)), actions, settings())
    pair = next(p for p in result["pairs"] if p["anchor_frame"] == 0)
    assert pair["action_rmse_min_shift"] == 0 and not pair["action_conflict"]


def test_reproducible_topk_and_no_padding_or_nonfinite_features():
    frames, values, actions = np.array([0, 8]), np.ones((2, 2, 6)), np.zeros((16, 7))
    assert mine_episode(frames, values, actions, settings()) == mine_episode(frames, values, actions, settings())
    for indices in (np.array([0, 14]), np.array([0, 0]), np.array([8, 0])):
        with pytest.raises(ValueError):
            mine_episode(indices, values, actions, settings())
    values[0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        mine_episode(frames, values, actions, settings())
    with pytest.raises(ValueError):
        replace(settings(), min_gap=4).validate()


def test_empty_episode_has_no_candidates():
    result = mine_episode(np.array([], dtype=np.int64), np.empty((0, 2, 6)), np.zeros((2, 7)), settings())
    assert not result["pairs"] and not result["action_conflict_pairs"]


def test_export_resume_empty_action_pool_and_changed_sources(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import pandas as pd
    from scripts.rag import mine_intra_traj_negatives as exporter
    from scripts.rag.inspect_intra_traj_negatives import load_export

    source = {"length": 32, "revision": 1}
    adapter = SimpleNamespace(
        source=lambda episode: source.copy(),
        action_column="action",
        get_trajectory_data=lambda episode: pd.DataFrame(
            {"action": list(np.zeros((32, 7), np.float32)), "task_index": [0] * 32}
        ),
    )
    job = {
        "source_episode_index": 0,
        "source_length": 32,
        "episode_key": "task/demo_1",
        "instructions": {0: "task"},
    }
    signature = {
        "sources": [{"episode_index": 0, "episode_key": "task/demo_1", "task_number": 1, "source": source.copy()}],
        "encoder": {"weights": "fixed"},
    }
    monkeypatch.setattr(
        exporter,
        "build_plan",
        lambda args: (
            tmp_path,
            {},
            tmp_path,
            {"episodes": [{"source": {"episode_key": "task/demo_1"}}]},
            [job],
            adapter,
            settings(),
            signature,
        ),
    )
    monkeypatch.setattr(exporter, "action_normalizer", lambda root: lambda x: x)
    monkeypatch.setattr(exporter, "extract_descriptors", lambda job, frames, *a: np.ones((len(frames), 1, 6)))
    args = SimpleNamespace(
        output_dir=tmp_path / "export",
        dry_run=False,
        views="front",
        frame_stride=4,
        demos_per_task=None,
        task_numbers=None,
        batch_size=2,
    )
    first = exporter.export(args)
    assert first["pairs"]["visual_time"] > 0 and first["pairs"]["visual_time_action"] == 0
    before = (args.output_dir / "visual_time.jsonl").read_bytes()
    exporter.export(args)
    assert before == (args.output_dir / "visual_time.jsonl").read_bytes()
    _, pools, episodes = load_export(args.output_dir)
    assert not pools["visual_time_action"] and set(episodes) == {0}
    source["revision"] = 2
    with pytest.raises(ValueError, match="sources changed"):
        exporter.export(args)
    source["revision"] = 1
    exporter.export(args)
    (args.output_dir / "visual_time.jsonl").write_text("{}\n")
    with pytest.raises(ValueError, match="pairs changed"):
        load_export(args.output_dir)


def test_held_out_fold_is_rejected_before_any_mining(tmp_path):
    import json
    from types import SimpleNamespace
    from scripts.rag.mine_intra_traj_negatives import build_plan

    (tmp_path / "libero_mem_protocol.json").write_text(json.dumps({"training_fold": "B"}))
    with pytest.raises(ValueError, match="training fold"):
        build_plan(SimpleNamespace(retriever_path=tmp_path, training_fold="A"))
