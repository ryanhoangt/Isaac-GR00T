"""Balanced DTW groups, fold/support provenance and offline pair/viewer compatibility."""

from dataclasses import replace
import json
from pathlib import Path
import random
from types import SimpleNamespace

import numpy as np
import pytest

from examples.Libero_Mem.retrieval import RetrievalConfig, retrieval_plan
from examples.Libero_Mem.tasks import TASKS
from examples.Libero_Mem.source import AUDIT_VERSION
from gr00t.rag.data import AlignedFramesBatchSampler
from scripts.rag import mine_dtw_pairs as mining
from scripts.rag import retrieval_viewer_data as media
import test_libero_mem_training as training_tests

training_template = training_tests.training_template
canonical_template = training_tests.canonical_template
config = training_tests.config


@pytest.fixture
def inputs(config):
    # Auxiliary fixtures must have their own instruction keys, as real LIBERO does.
    for suite in ("spatial", "object", "goal", "long"):
        meta = config.auxiliary_root / suite / "meta"
        for name in ("tasks.jsonl", "episodes.jsonl"):
            rows = [json.loads(line) for line in (meta / name).read_text().splitlines()]
            for row in rows:
                if name == "tasks.jsonl":
                    row["task"] = suite + ": " + row["task"]
                else:
                    row["tasks"] = [suite + ": " + value for value in row["tasks"]]
            (meta / name).write_text("".join(json.dumps(row) + "\n" for row in rows))
    root = config.output_root.parent
    audit = {"status": "complete", "audit_version": AUDIT_VERSION, "tasks": []}
    for task in TASKS:
        fold = config.datasets_root / f"libero_mem_fold_{task.fold.lower()}_train"
        rows = json.loads((fold / "meta/episode_mapping.json").read_text())
        rows = rows["episodes"] if isinstance(rows, dict) else rows
        rows = [row for row in rows if row["task"] == task.name]
        full = [
            {"demo_id": f"demo_{i + 1}", "initial_state_sha256": row["initial_state_sha256"]}
            for i, row in enumerate(rows)
        ]
        tail = [
            {"demo_id": f"demo_{i + 100}", "initial_state_sha256": f"unseen-{task.number}-{i}"} for i in range(20)
        ]
        audit["tasks"].append({"name": task.name, "full_demos": full, "raw_demos": full + tail})
    path = root / "audit.json"
    path.write_text(json.dumps(audit))
    return RetrievalConfig(
        stage="retriever",
        fold="A",
        retriever_path=root / "retriever",
        auxiliary_root=config.auxiliary_root,
        datasets_root=config.datasets_root,
        base_model=config.base_model,
        source_audit=path,
        num_frames=2,
        num_trajs=4,
        num_iterations=2,
        num_trajs_per_task=2,
        dry_run=True,
    )


def mock_trained(config):
    protocol = retrieval_plan(config)["protocol"]
    root = config.retriever_path
    root.mkdir()
    for name, value in (("libero_mem_protocol.json", protocol), ("config.json", {}), ("completed.json", {})):
        (root / name).write_text(json.dumps(value))
    (root / "model.safetensors").write_bytes(b"fixture weights")
    (root / "metadata.pt").write_bytes(b"train normalization")
    if protocol.get("history"):
        (root / "history_training.json").write_text(json.dumps(protocol["history"]))
        (root / "config.json").write_text(json.dumps({"history_config": protocol["history"]["config"]}))


def with_history(inputs):
    from gr00t.data.memory_cache import CACHE_VERSION, json_fingerprint

    cache_root = inputs.retriever_path.parent / "history_features"
    encoder = {"pool_type": "mean", "image_dim": 2048, "token_per_image": 16}
    manifest = {
        "status": "complete",
        "cache_version": CACHE_VERSION,
        "encoder": encoder,
        "encoder_sha256": json_fingerprint(encoder),
        "feature_spec": {"camera": "image", "num_views": 1, "storage_dtype": "float16", **encoder},
    }
    for name in ("fold_a", "spatial", "object", "goal", "long"):
        folder = cache_root / name
        folder.mkdir(parents=True)
        (folder / "manifest.json").write_text(json.dumps(manifest))
    return replace(inputs, history_cache_root=cache_root), manifest


def test_history_recipe_binds_all_five_caches_and_preserves_sampling(inputs):
    config, manifest = with_history(inputs)
    cache_root = config.history_cache_root
    plan = retrieval_plan(config)
    assert plan["protocol"]["version"] == 2
    assert len(plan["protocol"]["history"]["caches"]) == 5
    assert "--history-caches" in plan["command"] and "--balanced-primary-groups" in plan["command"]
    assert plan["protocol"]["dataset_probabilities"] == [0.5, 0.125, 0.125, 0.125, 0.125]
    assert plan["protocol"]["data_config"].endswith(":LiberoMemMemoryDataConfig")
    assert not config.retriever_path.exists()
    mock_trained(config)
    for cache_arg in (None, cache_root):
        bank = retrieval_plan(replace(config, stage="training-memory", history_cache_root=cache_arg))
        assert "--history-caches" in bank["command"]
        assert bank["protocol"] == plan["protocol"]
    support = retrieval_plan(replace(config, stage="support-memory", history_cache_root=None))
    assert "--build-missing-history-cache" in support["command"]
    assert "support_fold_b" in " ".join(support["command"])
    assert not (config.retriever_path / "history_features").exists()
    manifest["status"] = "in_progress"
    (cache_root / "goal/manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="complete compatible"):
        retrieval_plan(replace(config, retriever_path=config.retriever_path.parent / "new"))


@pytest.mark.parametrize("pool", ["visual_time", "visual_time_action"])
def test_mined_recipe_binds_export_and_is_inherited_by_banks(inputs, pool):
    from gr00t.data.memory_cache import file_sha256

    config, _ = with_history(inputs)
    baseline = retrieval_plan(config)["protocol"]
    export = config.retriever_path.parent / "mined"
    export.mkdir()
    hashes = {}
    for name in ("visual_time", "visual_time_action"):
        path = export / f"{name}.jsonl"
        path.write_text(json.dumps({"fixture": name}) + "\n")
        hashes[name] = file_sha256(path)
    metadata = {
        "status": "complete",
        "fingerprint": "fixture-export",
        "pairs_sha256": hashes,
        "signature": {
            "views": "both",
            "training_fold": "A",
            "dataset": baseline["datasets"][0],
            "history_manifest_sha256": baseline["history"]["caches"][0]["manifest_sha256"],
            "encoder": baseline["history"]["encoder"],
            "mining": {"min_gap": 32},
        },
    }
    (export / "metadata.json").write_text(json.dumps(metadata))
    config = replace(config, hard_negative_export=export, hard_negative_pool=pool, gpu_memory_fraction=0.2)
    plan = retrieval_plan(config)
    recipe = plan["protocol"]["hard_negative_training"]
    assert plan["protocol"]["version"] == 3
    assert recipe["pool"] == pool and recipe["anchor_scope"] == "common"
    assert recipe["uses_progress_labels"] is False
    assert "--hard-negative-export" in plan["command"] and "--gpu-memory-fraction" in plan["command"]
    for key, value in baseline.items():
        if key != "version":
            assert plan["protocol"][key] == value
    mock_trained(config)
    for stage in ("training-memory", "support-memory"):
        bank = retrieval_plan(replace(config, stage=stage, hard_negative_export=None))
        assert bank["protocol"]["hard_negative_training"] == recipe
        assert "--hard-negative-export" not in bank["command"]
    with pytest.raises(ValueError, match="inherit"):
        retrieval_plan(replace(config, stage="training-memory"))
    # Re-plan against fresh output: wrong fold/cache or a modified pool must fail.
    config = replace(config, retriever_path=config.retriever_path.parent / "fresh")
    for field, wrong, message in (
        ("training_fold", "B", "TRAIN"),
        ("history_manifest_sha256", "wrong", "cache provenance"),
    ):
        original = metadata["signature"][field]
        metadata["signature"][field] = wrong
        (export / "metadata.json").write_text(json.dumps(metadata))
        with pytest.raises(ValueError, match=message):
            retrieval_plan(config)
        metadata["signature"][field] = original
    (export / "metadata.json").write_text(json.dumps(metadata))
    (export / "visual_time.jsonl").write_text("changed")
    with pytest.raises(ValueError, match="pool changed"):
        retrieval_plan(config)


@pytest.mark.parametrize("fold", ["A", "B"])
def test_plan_keeps_heldout_out_of_retriever_and_uses_exact_mixture(inputs, fold):
    inputs = replace(inputs, fold=fold)
    plan = retrieval_plan(inputs)
    assert len(plan["protocol"]["datasets"]) == 5
    assert plan["protocol"]["dataset_probabilities"] == [0.5, 0.125, 0.125, 0.125, 0.125]
    assert not set(plan["protocol"]["train_tasks"]) & set(plan["protocol"]["held_out_tasks"])
    assert "--balanced-primary-groups" in plan["command"]
    assert not inputs.retriever_path.exists()
    with pytest.raises(ValueError, match="num_trajs"):
        retrieval_plan(replace(inputs, num_trajs=12))


@pytest.mark.parametrize("fold", ["A", "B"])
def test_support_protocol_rejects_unseen_overlap_or_changed_training_data(inputs, fold):
    inputs = replace(inputs, fold=fold)
    mock_trained(inputs)
    support = replace(inputs, stage="support-memory")
    plan = retrieval_plan(support)
    assert plan["protocol"]["support_query_initial_states_disjoint"]
    assert len(plan["protocol"]["support_dataset"]["tasks"]) == 5
    other = "B" if fold == "A" else "A"
    assert f"fold_{other.lower()}_train" in plan["protocol"]["support_dataset"]["path"]
    audit = json.loads(inputs.source_audit.read_text())
    row = next(
        row for row in audit["tasks"] if row["name"] == next(task.name for task in TASKS if task.fold == other)
    )
    row["raw_demos"][-1]["initial_state_sha256"] = row["full_demos"][0]["initial_state_sha256"]
    inputs.source_audit.write_text(json.dumps(audit))
    with pytest.raises(ValueError, match="overlaps"):
        retrieval_plan(support)
    with pytest.raises(ValueError, match="changed"):
        retrieval_plan(replace(inputs, stage="training-memory", seed=43))


def test_balanced_group_batches_and_positive_halves_match(monkeypatch):
    import gr00t.rag.data as module

    datasets = [SimpleNamespace(dataset_path=Path(str(i))) for i in range(5)]
    groups = {"a": [0, 1], "b": [2, 3]}
    monkeypatch.setattr(module, "get_alignment_groups", lambda *args: (groups, {"groups": 2}))
    monkeypatch.setattr(module, "get_aligned_frame_ids", lambda *args: ([0, 1], [2, 3]))
    paths = {(d, ep, f): d * 100 + ep * 10 + f for d in range(5) for ep in range(4) for f in range(4)}
    inverse = {value: key for key, value in paths.items()}
    mix = SimpleNamespace(
        datasets=datasets,
        primary_dataset_indices=np.array([True, False, False, False, False]),
        dataset_sampling_weights=np.array([0.5, 0.125, 0.125, 0.125, 0.125]),
        all_frame_paths_inverted=paths,
    )
    sampler = AlignedFramesBatchSampler(mix, 4, 2, 100, balanced_primary_groups=True)
    random.seed(42)
    for batch in sampler:
        first, second = batch[:8], batch[8:]
        assert sum(inverse[index][0] == 0 for index in first) == 4
        assert sum(inverse[index][0] == 0 for index in second) == 4
        for a, b in zip(first, second):
            da, ea, fa = inverse[a]
            db, eb, fb = inverse[b]
            assert da == db and ea != eb and ea // 2 == eb // 2 and fa + 2 == fb
    assert sampler.dataset_group_totals[0] == sum(sampler.dataset_group_totals[1:]) == 200
    assert all(20 < value < 80 for value in sampler.dataset_group_totals[1:])


def test_offline_export_resume_and_video_decode_with_stable_mem_identity(inputs):
    args = SimpleNamespace(
        dataset_kind="libero_mem",
        dataset_path=inputs.datasets_root / "libero_mem_fold_a_train",
        training_fold="A",
        auxiliary_root=None,
        task_ids=None,
        tasks_per_suite=0,
        pairs_per_task=1,
        num_frames=2,
        seed=42,
        output_dir=inputs.retriever_path.parent / "pairs",
        dry_run=False,
    )
    mining.export(args)
    before = (args.output_dir / "pairs.jsonl").read_bytes()
    mining.export(args)
    assert (args.output_dir / "pairs.jsonl").read_bytes() == before
    records = mining.read_records(args.output_dir / "pairs.jsonl")
    assert len(records) == 5
    assert {row["canonical_task_number"] for row in records} == {1, 3, 5, 7, 9}
    for record in records:
        assert record["observation_schema"]["state_metric"] == "eef_position_cm"
        assert "source_episode_key" in record["source_a"]
        for side in ("source_a", "source_b"):
            source = record[side]
            for video in source["videos"].values():
                images = media.decode_frames(video["path"], [0, source["length"] - 1], source["length"])
                assert images.shape == (2, 256, 256, 3)
    metadata = json.loads((args.output_dir / "metadata.json").read_text())
    assert metadata["status"] == "complete" and metadata["training_fold"] == "A"


def test_libero_mem_viewer_navigation(inputs, monkeypatch):
    import sys

    AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
    args = SimpleNamespace(
        dataset_kind="libero_mem",
        dataset_path=inputs.datasets_root / "libero_mem_fold_a_train",
        training_fold="A",
        auxiliary_root=None,
        task_ids=None,
        tasks_per_suite=0,
        pairs_per_task=1,
        num_frames=2,
        seed=42,
        output_dir=inputs.retriever_path.parent / "viewer_pairs",
        dry_run=False,
    )
    mining.export(args)
    monkeypatch.setattr(sys, "argv", ["dtw_pairs_viewer.py", "--pairs-dir", str(args.output_dir)])
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "scripts/rag/dtw_pairs_viewer.py")).run(
        timeout=60
    )

    def widget(kind, label):
        return next(item for item in getattr(app, kind) if item.label == label)

    assert not app.exception and not app.error
    assert any("LIBERO-Mem T" in item.value for item in app.caption)
    widget("button", "Next →").click().run()
    assert not app.exception and app.session_state["pair_index"] == 1
    widget("radio", "Camera").set_value("Wrist").run()
    target = next(
        task.instruction
        for task in TASKS
        if task.fold == "A" and task.instruction != widget("selectbox", "Task").value
    )
    widget("selectbox", "Task").select(target).run()
    assert not app.exception and not app.error and app.session_state["pair_index"] == 0
    assert len(widget("selectbox", "Action dimension").options) == 7
    assert any(item.label == "DTW end-effector distance" for item in app.metric)
