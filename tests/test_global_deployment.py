"""Check checkpoint/bank binding, component loading and frozen token caching."""

from copy import deepcopy
import hashlib
import json
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest
from safetensors.torch import save_file
import torch

from gr00t.rag.deployment import (
    INFERENCE_PRECISION,
    TOKEN_CACHE_VERSION,
    checkpoint_identity,
    component_state,
    encode_global_tokens,
    load_deployment_bank,
    load_global_perceiver,
    save_token_cache,
    support_identity,
    validate_token_cache,
)
from gr00t.rag.global_context import GlobalTaskPerceiver
from gr00t.rag.policy import VLAPolicy
from gr00t.rag.support_memory import SCHEMA_VERSION, VIEW_KEYS, frame_progress, local_provenance
from scripts.rag.eval_libero import global_eval_paths


@pytest.fixture
def assets(tmp_path):
    checkpoint, support, base, retriever = [
        tmp_path / name for name in ("checkpoint", "support", "base", "retriever")
    ]
    for path in (checkpoint, support, base, retriever):
        path.mkdir()
    config = {
        "perceiver_config": {"input_dim": 6, "dim": 16, "num_latents": 3, "depth": 1, "heads": 2},
        "attention_dim": 16,
        "attention_heads": 2,
    }
    (checkpoint / "config.json").write_text(
        json.dumps(
            {"global_context_cfg": config, "training_initialization": {"kind": "gr00t_base", "path": str(base)}}
        )
    )
    encoder = GlobalTaskPerceiver(**config["perceiver_config"])
    state = {f"action_head.global_perceiver.{key}": value for key, value in encoder.state_dict().items()}
    state["unrelated.weight"] = torch.zeros(2)
    save_file(state, checkpoint / "model.safetensors")
    for path in (checkpoint, support):
        (path / "metadata.pt").write_bytes(b"shared ID normalization")
    (retriever / "config.json").write_text("{}")
    record = dict(demo_id=4, dataset_id=0, trajectory_id=7, task="task", num_frames=3)
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "datasets": [{"dataset_id": 0, "path": str(tmp_path / "libero_10")}],
        "tasks": {"task": {"dataset_id": 0, "support_demo_ids": [4], "query_trajectory_ids": [8, 9]}},
        "demonstrations": [record],
        "extraction": {
            "checkpoint": {"path": str(base), "files": []},
            "retriever": {"path": str(retriever), "files": []},
            "metadata_sha256": hashlib.sha256(b"shared ID normalization").hexdigest(),
            "frame_stride": 1,
            "global_frame_stride": 1,
        },
    }
    (support / "support_manifest.json").write_text(json.dumps(manifest))
    memory = {
        "task": {
            **local_provenance(record, [0, 1, 2]),
            "keys": torch.zeros(3, 2),
            "action": torch.zeros(3, 4, 3),
            "pixel_values": torch.zeros(3, 2, 3, 1, 1),
            "backbone_features": torch.zeros(3, 5, 6),
            "backbone_attention_mask": torch.ones(3, 5),
        }
    }
    features = {
        "schema_version": SCHEMA_VERSION,
        "view_keys": list(VIEW_KEYS),
        "demonstrations": {
            4: {
                **record,
                "features": torch.randn(3, 2, 6),
                "frame_ids": torch.arange(3),
                "frame_progress": frame_progress([0, 1, 2], 3),
            }
        },
    }
    torch.save(memory, support / "memory.pt")
    torch.save(features, support / "global_features.pt")
    return SimpleNamespace(
        checkpoint=checkpoint,
        support=support,
        retriever=retriever,
        manifest=manifest,
        features=features,
        encoder=encoder,
        config=config,
        tmp_path=tmp_path,
    )


def encoded_cache(assets):
    return {
        "schema_version": TOKEN_CACHE_VERSION,
        "kind": "gl_vla_global_tokens",
        "checkpoint": checkpoint_identity(assets.checkpoint),
        "support": support_identity(assets.support),
        "precision": INFERENCE_PRECISION,
        "global_context_cfg": assets.config,
        "view_keys": list(VIEW_KEYS),
        "demonstrations": encode_global_tokens(assets.encoder.eval(), assets.features),
    }


@pytest.mark.parametrize("sharded", [False, True])
def test_loads_only_perceiver_component_with_exact_saved_weights(assets, sharded):
    if sharded:
        full = component_state(assets.checkpoint, "action_head.global_perceiver.")
        items = list(full.items())
        (assets.checkpoint / "model.safetensors").unlink()
        weight_map = {}
        for number, subset in enumerate((items[::2], items[1::2])):
            filename = f"model-{number}.safetensors"
            named = {f"action_head.global_perceiver.{name}": value for name, value in subset}
            save_file(named, assets.checkpoint / filename)
            weight_map.update({name: filename for name in named})
        (assets.checkpoint / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    restored = load_global_perceiver(assets.checkpoint, "cpu")
    assert not restored.training and not any(p.requires_grad for p in restored.parameters())
    for name, value in assets.encoder.state_dict().items():
        assert torch.equal(value, restored.state_dict()[name]), name


def test_precompute_round_trip_and_atomic_no_overwrite(assets):
    manifest, memory, features = load_deployment_bank(assets.support, assets.checkpoint, assets.retriever)
    assert set(memory) == {"task"} and set(features["demonstrations"]) == {4}
    cache = encoded_cache(assets)
    tokens = cache["demonstrations"][4]["tokens"]
    assert tokens.shape == (3, 16) and tokens.dtype == torch.bfloat16
    assert not tokens.requires_grad
    output = assets.tmp_path / "tokens.pt"
    save_token_cache(output, cache)
    restored = torch.load(output, weights_only=True)
    validate_token_cache(restored, assets.checkpoint, assets.support, manifest)
    original = output.read_bytes()
    with pytest.raises(FileExistsError):
        save_token_cache(output, cache)
    assert output.read_bytes() == original
    assert not list(assets.tmp_path.glob(".pending_tokens_*"))


def test_wrong_or_changed_checkpoint_and_bank_are_rejected(assets):
    cache = encoded_cache(assets)
    other = assets.tmp_path / "other_checkpoint"
    shutil.copytree(assets.checkpoint, other)
    with pytest.raises(ValueError, match="checkpoint"):
        validate_token_cache(cache, other, assets.support, assets.manifest)
    (assets.support / "support_manifest.json").write_text(json.dumps({**assets.manifest, "selection_seed": 99}))
    with pytest.raises(ValueError, match="support bank"):
        validate_token_cache(cache, assets.checkpoint, assets.support, assets.manifest)


def test_token_shape_and_provenance_are_checked(assets):
    cache = encoded_cache(assets)
    bad = deepcopy(cache)
    bad["demonstrations"][4]["trajectory_id"] = 99
    with pytest.raises(ValueError, match="provenance"):
        validate_token_cache(bad, assets.checkpoint, assets.support, assets.manifest)
    bad = deepcopy(cache)
    bad["demonstrations"][4]["tokens"] = torch.zeros(1, 16)
    with pytest.raises(ValueError, match="shape"):
        validate_token_cache(bad, assets.checkpoint, assets.support, assets.manifest)
    (assets.checkpoint / "metadata.pt").write_bytes(b"different normalization")
    with pytest.raises(ValueError, match="normalization"):
        load_deployment_bank(assets.support, assets.checkpoint, assets.retriever)


def test_eval_paths_require_global_inputs_and_matching_suite(assets):
    output = assets.tmp_path / "tokens.pt"
    save_token_cache(output, encoded_cache(assets))
    result = global_eval_paths(assets.checkpoint, assets.support, output, assets.tmp_path, "libero_10")
    assert result == (assets.support, output, assets.retriever)
    with pytest.raises(ValueError, match="requires"):
        global_eval_paths(assets.checkpoint, None, None, assets.tmp_path, "libero_10")
    with pytest.raises(ValueError, match="evaluation suite"):
        global_eval_paths(assets.checkpoint, assets.support, output, assets.tmp_path, "libero_goal")


@pytest.mark.parametrize("module", ["scripts.rag.eval_libero", "scripts.rag.eval_libero_parallel"])
def test_both_eval_runners_forward_global_flags_in_dry_run(assets, module):
    output = assets.tmp_path / "tokens.pt"
    save_token_cache(output, encoded_cache(assets))
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            module,
            "--checkpoint-path",
            str(assets.checkpoint),
            "--support-dir",
            str(assets.support),
            "--global-tokens-path",
            str(output),
            "--subset",
            "long",
            "--policy-python",
            sys.executable,
            "--libero-python",
            sys.executable,
            "--dry-run",
        ],
        text=True,
        capture_output=True,
        check=True,
    )
    assert "--support-dir" in result.stdout and str(assets.support) in result.stdout
    assert "--global-tokens-path" in result.stdout and str(output) in result.stdout
    assert str(assets.retriever) in result.stdout


@pytest.mark.parametrize("use_amp", [False, True])
def test_policy_wraps_global_inference_in_autocast_without_changing_legacy_default(use_amp):
    observed = []

    class Model:
        device = torch.device("cpu")

        def get_action(self, inputs):
            observed.append(torch.is_autocast_enabled("cpu"))
            return SimpleNamespace(action_pred=torch.ones(1, 2, 3))

    class Transform:
        def __call__(self, inputs):
            return inputs

        def unapply(self, inputs):
            return inputs

    policy = VLAPolicy({}, Transform(), None, lambda rows: {}, Model(), use_amp=use_amp)
    result = policy.get_action({})
    assert observed == [use_amp]
    assert result["action"].dtype == torch.float32 and result["action"].shape == (2, 3)
