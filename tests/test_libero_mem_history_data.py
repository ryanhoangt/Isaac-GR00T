"""Real video/cache/fold bindings and causal FrameSamp memory-only inputs."""

import json
import pickle
import shutil

import numpy as np
import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader

from examples.Libero.custom_data_config import LiberoDataConfig
from examples.Libero_Mem.feature_cache import build_feature_cache, cache_plan, load_cached_episode, VideoEpisode
from examples.Libero_Mem.memory_dataset import LiberoMemMemoryDataset
from examples.Libero_Mem.splits import extract_fold
from gr00t.data.memory_config import load_memory_config
from gr00t.data.dataset import LeRobotSingleDataset, LeRobotMixtureDataset
from gr00t.experiment.trainer import BaseSampler
from gr00t.model.transforms import DefaultDataCollator
from test_libero_mem_splits import canonical_template as canonical_template


class Encoder:
    def __init__(self, fail=None):
        self.signature = {"pool_type": "mean", "token_per_image": 16, "image_dim": 4, "weights": "tiny"}
        self.calls = 0
        self.fail = fail

    def encode(self, images):
        self.calls += 1
        if self.calls == self.fail:
            raise RuntimeError("interrupted")
        return (
            np.broadcast_to(images[:, :1, :1, :1].reshape(-1, 1, 1), (len(images), 16, 4))
            .astype(np.float32)
            .copy()
        )


@pytest.fixture(scope="module")
def template(canonical_template, tmp_path_factory):  # noqa: F811 -- imported fixture
    root = tmp_path_factory.mktemp("libero_mem_memory")
    source = root / "source"
    shutil.copytree(canonical_template, source)
    config = load_memory_config()
    config["memory_feature"]["img"]["input_dim"] = 4
    config["budget"] = 32
    for fold in ("A", "B"):
        extract_fold(source, root / fold, training_fold=fold)
    auxiliary = root / "auxiliary"
    shutil.copytree(source, auxiliary)
    path = auxiliary / "meta/info.json"
    info = json.loads(path.read_text())
    info["features"] = {key: value for key, value in info["features"].items() if not key.startswith("source_")}
    path.write_text(json.dumps(info))
    for name in ("source", "auxiliary"):
        build_feature_cache(cache_plan(root / name, config), root / (name + "_cache"), Encoder(), batch_size=2)
    (root / "config.json").write_text(json.dumps(config))
    return root


@pytest.fixture
def prepared(template, tmp_path):
    root = tmp_path / "prepared"
    shutil.copytree(template, root)
    return root


def dataset(root, name="A", cache="source_cache", **kwargs):
    return LiberoMemMemoryDataset(
        root / name,
        memory_cache=root / cache,
        memory_config=json.loads((root / "config.json").read_text()),
        video_backend="torchvision_av",
        **kwargs,
    )


def test_one_canonical_cache_binds_both_reindexed_folds_without_source_dependency(prepared):
    for name in ("A", "B"):
        data = dataset(prepared, name)
        vanilla = LeRobotSingleDataset(
            prepared / name,
            modality_configs=LiberoDataConfig().modality_config(),
            embodiment_tag="new_embodiment",
            transforms=LiberoDataConfig().transform(),
            video_backend="torchvision_av",
        )
        assert len(data) == len(vanilla)
        np.testing.assert_allclose(
            data.metadata.statistics.action["x"].model_dump()["mean"],
            vanilla.metadata.statistics.action["x"].model_dump()["mean"],
        )
        local = int(data.trajectory_ids[0])
        source_id, frames = data._episode_bindings[local]
        if name == "B":
            assert source_id != local
        before = data.get_step_data(local, 0)
        assert before["static_mask"].sum() == 16
        assert not any("adherence" in key for key in before)
        last = data.get_step_data(local, 2)
        assert last["static_mask"].sum() == 32
        # Capacity two picks first/current frames, never the future middle/final.
        features, _ = load_cached_episode(prepared / "source_cache", source_id)
        np.testing.assert_array_equal(last["static_image_emb"], features[[0, 2]].reshape(32, 4))
        features._mmap.close()
        sample = data[0]
        assert sample["static_image_emb"].shape == (32, 4)
        assert sample["static_pos_emb"].shape == (32, 768)
        assert sample["static_mask"].dtype == np.bool_
        assert sample["action"].shape == (16, 32)
        data.close()
    # Cache-source locations are provenance only; copied folds stay standalone.
    shutil.rmtree(prepared / "source")
    data = dataset(prepared, "B")
    assert data[0]["static_mask"].sum() == 16
    data.close()


def test_auxiliary_libero_gets_memory_but_no_extra_loss_fields(prepared):
    data = dataset(prepared, "auxiliary", "auxiliary_cache")
    sample = data[0]
    assert data.dataset_kind == "libero" and sample["static_mask"].sum() == 16
    assert not any("adherence" in key for key in sample)
    with pytest.raises(ValueError, match="Missing cached episode"):
        dataset(prepared, "auxiliary", "source_cache")
    data.close()


def test_resume_does_not_reencode_verified_episodes(prepared):
    config = json.loads((prepared / "config.json").read_text())
    # Copied cache identity contains its original source path; use a fresh cache
    # at this source, then resume the exact same selection.
    output = prepared / "new_cache"
    plan = cache_plan(prepared / "source", config, episode_indices=[0])
    build_feature_cache(plan, output, Encoder(), batch_size=2)
    encoder = Encoder(fail=1)
    build_feature_cache(plan, output, encoder, resume=True, batch_size=1)
    assert encoder.calls == 0
    with pytest.raises(FileExistsError):
        build_feature_cache(plan, output, Encoder())


def test_interrupt_and_verification_only_publish_complete_episodes(prepared):
    config = json.loads((prepared / "config.json").read_text())
    plan = cache_plan(prepared / "source", config, episode_indices=[0, 1])
    output = prepared / "interrupted"
    with pytest.raises(RuntimeError, match="interrupted"):
        build_feature_cache(plan, output, Encoder(fail=5), batch_size=2)
    assert (output / "episode_000000/record.json").is_file()
    assert not (output / "episode_000001").exists()
    result = build_feature_cache(plan, output, Encoder(), resume=True, batch_size=2)
    assert result["status"] == "complete"


@pytest.mark.parametrize("defect", ["state", "frame", "video", "key", "initial_state"])
def test_changed_training_source_cannot_reuse_cached_features(prepared, defect):
    root = prepared / "A"
    info = json.loads((root / "meta/info.json").read_text())
    path = root / info["data_path"].format(episode_index=0, episode_chunk=0)
    if defect == "initial_state":
        mapping_path = root / "meta/episode_mapping.json"
        value = json.loads(mapping_path.read_text())
        value = value["episodes"] if isinstance(value, dict) else value
        value[0]["initial_state_sha256"] = "wrong"
        mapping_path.write_text(json.dumps(value))
    elif defect == "video":
        video = root / info["video_path"].format(
            episode_index=0, episode_chunk=0, video_key="observation.images.image"
        )
        with video.open("ab") as handle:
            handle.write(b"changed")
    else:
        data = pd.read_parquet(path)
        if defect == "state":
            data.at[0, "observation.state"] = np.full(8, 100, np.float32)
        elif defect == "frame":
            data["source_frame_index"] = [0, 0, 2]
        else:
            data["source_episode_key"] = "other/demo_1"
        data.to_parquet(path, index=False)
    with pytest.raises(ValueError):
        dataset(prepared)


def test_corrupt_features_rejected_on_first_read_and_maps_are_bounded(prepared):
    data = dataset(prepared, max_open_episodes=1)
    _ = data[0]
    _ = data[3]
    assert len(data._feature_maps) == 1
    restored = pickle.loads(pickle.dumps(data))
    assert not restored._feature_maps and not restored._video_cache
    np.testing.assert_array_equal(restored[0]["static_mask"], data[0]["static_mask"])
    restored.close()
    data.close()
    path = prepared / "source_cache/episode_000000/features.npy"
    with path.open("r+b") as handle:
        handle.seek(-1, 2)
        handle.write(b"x")
    with pytest.raises(ValueError, match="checksum"):
        dataset(prepared)[0]


def test_vanilla_transform_cannot_silently_drop_memory(prepared):
    with pytest.raises(ValueError, match="preserve memory"):
        dataset(prepared, transforms=LiberoDataConfig().transform())


def test_spawned_loader_and_bc_primary_mixture_keep_memory(prepared):
    primary = dataset(prepared, "A")
    auxiliary = dataset(prepared, "auxiliary", "auxiliary_cache")
    mixture = LeRobotMixtureDataset(
        [(primary, 1.0)] + [(auxiliary, 0.25)] * 4,
        mode="train",
        balance_dataset_weights=False,
        balanced_primary_batches=True,
        primary_sampling="epoch",
    )
    loader = DataLoader(
        mixture,
        batch_size=2,
        sampler=list(BaseSampler(mixture, shuffle=True, seed=42))[:8],
        num_workers=2,
        multiprocessing_context="spawn",
        collate_fn=DefaultDataCollator(),
    )
    batches = list(loader)
    assert len(batches) == 4
    batch = batches[0]
    assert tuple(batch["static_image_emb"].shape) == (2, 32, 4)
    assert tuple(batch["static_pos_emb"].shape) == (2, 32, 768)
    assert batch["static_mask"].dtype == torch.bool
    primary.close()
    auxiliary.close()


def test_metadata_only_plan_and_decoder_source_change(prepared, monkeypatch):
    import examples.Libero_Mem.feature_cache as module

    config = json.loads((prepared / "config.json").read_text())
    monkeypatch.setattr(VideoEpisode, "read", lambda *args: pytest.fail("Dry run decoded video"))
    plan = cache_plan(prepared / "source", config, episode_indices=[0])
    assert plan["total_frames"] == 3 and plan["feature_bytes"] == 3 * 16 * 4 * 2
    job = plan["source_episodes"][0]
    with open(job["video"], "ab") as handle:
        handle.write(b"changed")
    with pytest.raises(ValueError, match="changed"):
        module._read_episode(job)


def test_current_video_cache_is_bounded_and_not_serialized(prepared):
    data = dataset(prepared, video_cache_size=1)
    for index in (0, 3, 6):
        sample = data[index]
        assert sample["static_mask"].shape == (32,) and sample["static_mask"].any()
        assert len(data._video_cache) == 1
    restored = pickle.loads(pickle.dumps(data))
    assert not restored._video_cache and not restored._feature_maps
    restored.close()
    data.close()
    assert not data._video_cache
    assert not (prepared / "A/frames.pt").exists()


def test_cache_cli_dry_run_only_reads_metadata(prepared, monkeypatch, capsys):
    from scripts import cache_libero_mem_visual_features as entry
    import examples.Libero_Mem.feature_cache as module
    import gr00t.data.visual_features as vision

    monkeypatch.setattr(module, "read_vectors", lambda *args: pytest.fail("Dry run read source vectors"))
    monkeypatch.setattr(VideoEpisode, "read", lambda *args: pytest.fail("Dry run decoded video"))
    monkeypatch.setattr(vision, "load_frozen_eagle_vision", lambda *args: pytest.fail("Dry run loaded weights"))
    output = prepared / "dry_run_cache"
    assert (
        entry.main(
            [
                "--source",
                str(prepared / "source"),
                "--output",
                str(output),
                "--memory-config",
                str(prepared / "config.json"),
                "--episode-indices",
                "0",
                "--dry-run",
            ]
        )
        == 0
    )
    assert not output.exists()
    assert "episode_indices: [0]" in capsys.readouterr().out
