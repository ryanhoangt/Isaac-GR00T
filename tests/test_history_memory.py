"""Causal selected-demo banks, strict payload reuse and history checkpoint binding."""

import copy
import importlib
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gr00t.rag.history import bank_history_config
from gr00t.rag.memory import (
    file_fingerprint,
    memory_inputs,
    rekey_memory_bank,
    select_reused_bank,
    validate_reuse_manifest,
    verify_payload,
)
from examples.Libero_Mem.feature_cache import cache_plan, build_feature_cache
from test_libero_mem_history_data import (  # noqa: F401 -- shared real MP4/cache fixtures
    Encoder,
    canonical_template,
    template,
    prepared,
    dataset,
)


def test_partial_support_cache_binds_only_selected_episodes_and_never_future(prepared):  # noqa: F811
    config = json.loads((prepared / "config.json").read_text())
    build_feature_cache(
        cache_plan(prepared / "auxiliary", config, episode_indices=[0]),
        prepared / "selected",
        Encoder(),
        batch_size=2,
    )
    data = dataset(prepared, "auxiliary", "selected", memory_episode_indices=[0])
    try:
        assert set(data._episode_bindings) == {0}
        first = data.get_memory_data(0, 0)
        assert first["static_mask"].sum() == 16
        source_id, _ = data._episode_bindings[0]
        features = data._get_memory_features(source_id)
        before = data.get_memory_data(0, 1)
        np.testing.assert_array_equal(before["static_image_emb"], features[[0, 1]].reshape(32, 4))
        assert not data._video_cache  # reading history did not decode current observations
        with pytest.raises(ValueError, match="outside the selected"):
            data.get_memory_data(1, 0)
    finally:
        data.close()
    with pytest.raises(ValueError, match="Missing cached episode"):
        dataset(prepared, "auxiliary", "selected")  # ordinary training still requires all episodes
    with pytest.raises(ValueError, match="episode_indices"):
        dataset(prepared, "auxiliary", "selected", memory_episode_indices=[0, 0])


def fixture_bank():
    demos = [{"episode_index": ep, "length": 4, "instruction": "task", "frame_indices": [0, 2]} for ep in (4, 7)]
    source = {"key": "task", "dataset_index": 0, "demos": demos, "num_candidates": 4}
    payload = {
        "keys": torch.zeros(4, 2),
        "pixel_values": torch.randn(4, 2, 3, 8, 8),
        "action": torch.randn(4, 16, 32),
        "action_mask": torch.ones(4, 16, 32, dtype=torch.bool),
        "backbone_features": torch.randn(4, 3, 8),
        "backbone_attention_mask": torch.ones(4, 3),
        "episode_ids": torch.tensor([4, 4, 7, 7]),
        "frame_ids": torch.tensor([0, 2, 0, 2]),
    }
    target = copy.deepcopy(source)
    for demo in target["demos"]:
        demo["frame_indices"] = [2]
    target["num_candidates"] = 2
    return source, target, payload


def test_reuse_selection_preserves_identity_and_rejects_missing_or_reordered_candidates():
    source, target, payload = fixture_bank()
    selected = select_reused_bank(payload, source, target)
    assert selected["episode_ids"].tolist() == [4, 7] and selected["frame_ids"].tolist() == [2, 2]
    torch.testing.assert_close(selected["action"], payload["action"][[1, 3]])
    wrong = {**payload, "frame_ids": torch.tensor([2, 0, 0, 2])}
    with pytest.raises(ValueError, match="row identities"):
        select_reused_bank(wrong, source, target)
    bad = copy.deepcopy(target)
    bad["demos"][0]["frame_indices"] = [1]
    with pytest.raises(ValueError, match="missing or duplicated"):
        select_reused_bank(payload, source, bad)
    bad = copy.deepcopy(target)
    bad["demos"][0]["instruction"] = "other task"
    with pytest.raises(ValueError, match="identity/instruction"):
        select_reused_bank(payload, source, bad)


def test_rekey_uses_each_candidates_prefix_without_running_backbone_or_raw_decoder():
    source, target, payload = fixture_bank()
    calls = []

    def forbidden(*args):
        pytest.fail("Rekey must reuse current pixels/actions and backbone context")

    def history(ep, frame):
        calls.append((ep, frame))
        return {"marker": np.array([ep, frame], dtype=np.float32)}

    data = SimpleNamespace(
        get_step_data=forbidden, get_memory_data=history, transforms=SimpleNamespace(transforms=[lambda x: x])
    )

    def collate(rows):
        return {
            "eagle_pixel_values": torch.zeros(2 * len(rows), 3, 8, 8),
            "marker": torch.from_numpy(np.stack([r["marker"] for r in rows])),
        }

    def retriever(vla, inputs):
        return torch.nn.functional.normalize(inputs["marker"], dim=-1)

    result = rekey_memory_bank(
        data, source, payload, collate, SimpleNamespace(backbone=forbidden), retriever, batch_size=3
    )
    assert calls == [(4, 0), (4, 2), (7, 0), (7, 2)]
    assert not torch.equal(result["keys"], payload["keys"])
    assert verify_payload({"task": payload}, {"task": result}) > 0
    with pytest.raises(ValueError, match="one causal history"):
        memory_inputs("task", payload["pixel_values"], lambda x: x, collate, history=[{}])


def test_reuse_manifest_compares_semantic_normalization_and_source_provenance(tmp_path):
    old, new = tmp_path / "old", tmp_path / "new"
    old.mkdir()
    new.mkdir()
    values = {"new_embodiment": {"statistics": {"action": {"mean": [1.0, 2.0]}}}}
    torch.save(values, old / "metadata.pt")
    torch.save(values, new / "normalization.pt")
    assert file_fingerprint(old / "metadata.pt")["sha256"] != file_fingerprint(new / "normalization.pt")["sha256"]
    memory = old / "memory.pt"
    memory.write_bytes(b"fixture bank")
    plan = {
        "version": 1,
        "key_type": "instruction",
        "seed": 42,
        "num_trajs_per_task": 3,
        "frame_stride": 4,
        "datasets": [],
    }
    sources = [{"dataset_index": 0, "episode_index": 4, "parquet": {"sha256": "source"}}]
    manifest = {
        "status": "complete",
        "output": {"bytes": memory.stat().st_size},
        "plan": plan,
        "config": {
            "data_config": "examples.Libero.custom_data_config:LiberoDataConfig",
            "pretrained_model_path": str(tmp_path / "base"),
            "retriever_path": str(old),
        },
        "retriever": [file_fingerprint(old / "metadata.pt")],
        "sources": sources,
        "normalization_source": str(old / "metadata.pt"),
    }
    memory.with_suffix(".json").write_text(json.dumps(manifest))
    kwargs = dict(metadata_path=new / "normalization.pt", pretrained_model_path=tmp_path / "base")
    assert validate_reuse_manifest(memory, plan, sources, **kwargs) == manifest
    with pytest.raises(ValueError, match="source files changed"):
        validate_reuse_manifest(memory, plan, [{**sources[0], "parquet": {"sha256": "changed"}}], **kwargs)
    torch.save({"new_embodiment": {"statistics": {}}}, new / "normalization.pt")
    with pytest.raises(ValueError, match="normalization differs"):
        validate_reuse_manifest(memory, plan, sources, **kwargs)


def test_checkpoint_history_geometry_is_authoritative_and_dry_run_writes_nothing(prepared, monkeypatch):  # noqa: F811
    root = prepared / "retriever"
    root.mkdir()
    config = json.loads((prepared / "config.json").read_text())
    trained = {"mode": "framesamp_concat_v1", "config": config, "encoder": {"tiny": True}}
    (root / "config.json").write_text(json.dumps({"history_config": config}))
    (root / "history_training.json").write_text(json.dumps(trained))
    (root / "training_config.json").write_text(
        json.dumps({"data_config": "examples.Libero_Mem.memory_data_config:LiberoMemMemoryDataConfig"})
    )
    with pytest.raises(ValueError, match="one history cache"):
        bank_history_config(root, None, dataset_count=1)
    assert bank_history_config(root, ["missing"], dataset_count=1) == trained
    module = importlib.import_module("scripts.rag.2_build_memory")
    monkeypatch.setattr(module.torch.cuda, "is_available", lambda: pytest.fail("No CUDA calls in dry-run"))
    out = module.main(
        module.ArgsConfig(
            retriever_path=str(root),
            dataset_paths=[str(prepared / "B")],
            num_trajs_per_task=1,
            history_caches=[str(prepared / "missing")],
            build_missing_history_cache=True,
            dry_run=True,
        )
    )
    assert len(out["history"]["selected_episode_indices"][0]) == 5
    assert not (prepared / "missing").exists() and not (root / "memory.json").exists()
    bad = copy.deepcopy(trained)
    bad["config"]["budget"] = 64
    (root / "history_training.json").write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="configuration differ"):
        bank_history_config(root, ["missing"], dataset_count=1)
