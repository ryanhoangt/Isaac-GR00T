"""BC frame coverage, policy-bank provenance, and optimizer/RNG resume."""

from dataclasses import replace
import json
from pathlib import Path
import random

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from examples.Libero_Mem.policy_training import PolicyTrainingConfig, policy_training_plan
from gr00t.data.dataset import LeRobotMixtureDataset
from gr00t.rag.data import PolicyFrameMixtureDataset
from gr00t.rag.memory import file_fingerprint
from gr00t.rag.policy_checkpoint import ResumableSampler, resume_metrics
from gr00t.rag.training import resolve_training_history
import test_libero_mem_retrieval as retrieval_tests
from test_primary_epoch_sampling import IndexedDataset, anchors
import test_ravla_training_logging as logging_tests

training_template = retrieval_tests.training_template
canonical_template = retrieval_tests.canonical_template
config = retrieval_tests.config
inputs = retrieval_tests.inputs
trainer = logging_tests.trainer
REAL_TORCH_LOAD = torch.load


@pytest.mark.parametrize("workers", [0, 2])
def test_policy_bc_coverage_partial_batch_and_resume_suffix(monkeypatch, workers):
    monkeypatch.setattr(LeRobotMixtureDataset, "update_metadata", lambda *args: None)

    class Augmented(IndexedDataset):
        task_groups = {"instruction": [0, 1]}

        def transforms(self, sample):
            return {**sample, "aug": random.random() + np.random.rand() + torch.rand(()).item()}

    sources = [Augmented(0, [5, 8]), Augmented(1, [3, 7]), Augmented(2, [9])]
    data = PolicyFrameMixtureDataset(
        [(sources[0], 1.0), (sources[1], 0.5), (sources[2], 0.5)],
        mode="train",
        seed=42,
        balance_dataset_weights=False,
        balanced_primary_batches=True,
        primary_sampling="epoch",
    )
    before = torch.get_rng_state().clone()
    data[(0, 0)]
    assert torch.equal(before, torch.get_rng_state())
    sampler = ResumableSampler(data, shuffle=True, seed=42)
    loader = DataLoader(
        data, batch_size=4, sampler=sampler, num_workers=workers, generator=torch.Generator().manual_seed(42)
    )
    sampler.set_epoch(2)
    batches = list(loader)
    assert sorted(anchors(batches)) == list(range(13))
    assert len(batches[-1]["dataset"]) == 2
    assert all((batch["dataset"] == 0).sum() == len(batch["dataset"]) // 2 for batch in batches)
    sampler.offset = 8
    suffix = list(loader)
    for expected, actual in zip(batches[2:], suffix):
        for key in expected:
            assert torch.equal(expected[key], actual[key])
    sampler.offset = 0
    sampler.set_epoch(3)
    assert anchors(list(loader)) != anchors(batches)


def policy_inputs(inputs, fold):
    inputs = replace(inputs, fold=fold)
    retrieval_tests.mock_trained(inputs)
    root = inputs.retriever_path
    protocol = json.loads((root / "libero_mem_protocol.json").read_text())
    memory = root / "libero_mem_train.pt"
    memory.write_bytes(b"fixture bank")
    manifest = {
        "status": "complete",
        "output": {"bytes": memory.stat().st_size},
        "candidate_counts": {task: 3 for source in protocol["datasets"] for task in source["tasks"]},
        "retriever": [
            file_fingerprint(root / name) for name in ("model.safetensors", "metadata.pt", "config.json")
        ],
        "plan": {
            "key_type": "instruction",
            "is_smoke_sample": False,
            "datasets": [
                {
                    "metadata": [
                        file_fingerprint(Path(source["path"]) / "meta" / name)
                        for name in ("info.json", "episodes.jsonl", "tasks.jsonl", "modality.json")
                    ]
                }
                for source in protocol["datasets"]
            ],
        },
    }
    memory.with_suffix(".json").write_text(json.dumps(manifest))
    return PolicyTrainingConfig(
        fold=fold,
        retriever_path=root,
        output_dir=root.parent / "policy",
        auxiliary_root=inputs.auxiliary_root,
        datasets_root=inputs.datasets_root,
        base_model=inputs.base_model,
        dry_run=True,
    ), manifest


def history_policy_inputs(inputs):
    from gr00t.data.memory_cache import CACHE_VERSION, json_fingerprint
    from types import SimpleNamespace

    caches = inputs.retriever_path.parent / "features"
    encoder = {"pool_type": "mean", "image_dim": 2048, "token_per_image": 16}
    record = {
        "status": "complete",
        "cache_version": CACHE_VERSION,
        "encoder": encoder,
        "encoder_sha256": json_fingerprint(encoder),
        "feature_spec": {"camera": "image", "num_views": 1, "storage_dtype": "float16", **encoder},
    }
    for name in ("fold_a", "spatial", "object", "goal", "long"):
        path = caches / name
        path.mkdir(parents=True)
        (path / "manifest.json").write_text(json.dumps(record))
    config, manifest = policy_inputs(replace(inputs, history_cache_root=caches), "A")
    protocol = json.loads((config.retriever_path / "libero_mem_protocol.json").read_text())
    manifest.update(history=protocol["history"], libero_mem_protocol=protocol)
    (config.retriever_path / "libero_mem_train.json").write_text(json.dumps(manifest))
    direct = SimpleNamespace(
        retriever_path=str(config.retriever_path),
        history_caches=None,
        dataset_paths=[s["path"] for s in protocol["datasets"]],
        cache_video=False,
        mask_padding=None,
    )
    return config, manifest, direct


def test_history_policy_recipe_and_cache_inference(inputs):
    config, manifest, direct = history_policy_inputs(inputs)
    plan = policy_training_plan(config)
    assert plan["protocol"]["version"] == 2
    assert plan["protocol"]["history_policy"]["mode"] == "framesamp_context_concat_v1"
    assert "--history-caches" in plan["command"] and "--primary-sampling" in plan["command"]
    spec = resolve_training_history(direct, manifest)
    assert direct.mask_padding is True and len(direct.history_caches) == 5
    assert spec == manifest["history"] and not config.output_dir.exists()


@pytest.mark.parametrize("bad", ["bank", "cache", "padding", "video"])
def test_history_training_rejects_incompatible_inputs(inputs, bad):
    config, manifest, direct = history_policy_inputs(inputs)
    if bad == "bank":
        manifest.pop("history")
    elif bad == "cache":
        path = Path(manifest["history"]["caches"][0]["path"]) / "manifest.json"
        cache = json.loads(path.read_text())
        cache["feature_spec"]["storage_dtype"] = "float32"
        path.write_text(json.dumps(cache))
    elif bad == "padding":
        direct.mask_padding = False
    else:
        direct.cache_video = True
    with pytest.raises(ValueError):
        resolve_training_history(direct, manifest)


@pytest.mark.parametrize("fold", ["A", "B"])
def test_policy_recipe_reuses_retriever_and_bc_protocol(inputs, fold):
    config, _ = policy_inputs(inputs, fold)
    plan = policy_training_plan(config)
    assert plan["protocol"]["retriever_protocol"]["training_fold"] == fold
    assert plan["protocol"]["primary_sampling"] == "epoch"
    assert plan["protocol"]["max_steps"] == 40000
    assert plan["command"][plan["command"].index("--save-steps") + 1] == "10000"
    assert "--balanced-primary-batches" in plan["command"]
    assert not config.output_dir.exists()
    with pytest.raises(ValueError, match="even"):
        policy_training_plan(replace(config, batch_size=3))


@pytest.mark.parametrize("problem", ["capped", "held_out", "metadata", "weights", "size"])
def test_policy_recipe_rejects_incompatible_banks(inputs, problem):
    config, manifest = policy_inputs(inputs, "A")
    memory = config.retriever_path / "libero_mem_train.pt"
    if problem == "capped":
        manifest["plan"]["is_smoke_sample"] = True
    elif problem == "held_out":
        manifest["candidate_counts"].pop(next(iter(manifest["candidate_counts"])))
    elif problem == "metadata":
        manifest["plan"]["datasets"][0]["metadata"][0]["sha256"] = "changed"
    elif problem == "weights":
        (config.retriever_path / "model.safetensors").write_bytes(b"changed retriever")
    else:
        manifest["output"]["bytes"] += 1
    memory.with_suffix(".json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        policy_training_plan(config)
    if problem == "capped":
        assert policy_training_plan(replace(config, allow_smoke_memory=True, max_steps=3))
        with pytest.raises(ValueError, match="max_steps"):
            policy_training_plan(replace(config, allow_smoke_memory=True))


@pytest.mark.parametrize("resume_step", [2, 3])
def test_resume_restores_weights_optimizer_scheduler_and_rng(trainer, monkeypatch, tmp_path, resume_step):
    monkeypatch.setattr(torch, "load", REAL_TORCH_LOAD)
    tiny_model = trainer.RAVLA
    original_forward = tiny_model.forward

    @classmethod
    def load(cls, path, **kwargs):
        model = cls()
        weights = Path(path) / "pytorch_model.bin"
        if weights.is_file():
            model.load_state_dict(torch.load(weights, weights_only=True))
        return model

    def save(model, path):
        torch.save(model.state_dict(), Path(path) / "pytorch_model.bin")
        (Path(path) / "config.json").write_text("{}")

    def noisy_forward(model, inputs):
        return original_forward(model, inputs + torch.randn_like(inputs) * 0.05)

    class TinyMixture:
        memory_key_type = "instruction"

        def __init__(self, **kwargs):
            pass

        def __len__(self):
            return 6

        def __getitem__(self, index):
            return torch.tensor([float(index + 1)])

        def save_metadata(self, path):
            Path(path).mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(tiny_model, "from_pretrained", load)
    monkeypatch.setattr(tiny_model, "save_pretrained", save)
    monkeypatch.setattr(tiny_model, "forward", noisy_forward)
    monkeypatch.setattr(trainer, "FramePathsMixtureDataset", TinyMixture)
    monkeypatch.setattr(trainer, "DataLoader", DataLoader)
    first = logging_tests.config(
        trainer, tmp_path / "first", wandb_enable=False, max_steps=5, save_steps=1, batch_size=2
    )
    trainer.main(first)
    expected = torch.load(tmp_path / "first/checkpoint-5/pytorch_model.bin", weights_only=True)
    resumed = logging_tests.config(
        trainer,
        tmp_path / "resumed",
        wandb_enable=False,
        max_steps=5,
        save_steps=1,
        batch_size=2,
        resume_from_checkpoint=str(tmp_path / f"first/checkpoint-{resume_step}"),
    )
    report = trainer.main(resumed)
    actual = torch.load(tmp_path / "resumed/checkpoint-5/pytorch_model.bin", weights_only=True)
    for name in expected:
        assert torch.equal(expected[name], actual[name]), name
    original_metrics = [json.loads(row) for row in (tmp_path / "first/metrics.jsonl").read_text().splitlines()]
    resumed_metrics = [json.loads(row) for row in (tmp_path / "resumed/metrics.jsonl").read_text().splitlines()]
    assert resumed_metrics == original_metrics[resume_step:]
    assert report["optimizer_steps"] == 5 and report["completed_epochs"] == 1
    changed = replace(resumed, vla_path=str(tmp_path / "changed"), seed=43)
    with pytest.raises(ValueError, match="seed"):
        trainer.main(changed)
    with pytest.raises(ValueError, match="horizon"):
        trainer.main(replace(resumed, vla_path=str(tmp_path / "changed"), max_steps=6))


def test_preempted_metrics_are_archived_before_resuming(tmp_path):
    path = tmp_path / "metrics.jsonl"
    original = b'{"step":1}\n{"step":2}\n{"step":3}\n{"step":4,'
    path.write_bytes(original)
    resume_metrics(path, 2)
    assert path.read_bytes() == b'{"step":1}\n{"step":2}\n'
    archives = list(tmp_path.glob("metrics_before_resume_2_*.jsonl"))
    assert len(archives) == 1 and archives[0].read_bytes() == original
    resume_metrics(path, 2)
    assert len(list(tmp_path.glob("metrics_before_resume_2_*.jsonl"))) == 1
