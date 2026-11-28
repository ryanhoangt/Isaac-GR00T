"""Memory-only LIBERO mixtures, real optimizer updates, resume and checkpoint serving."""

import copy
from dataclasses import replace
import json
from pathlib import Path
import shutil

import numpy as np
import pytest
import torch
from transformers import TrainingArguments
import tyro
import yaml

from examples.Libero.adapter import to_gr00t_observation
from examples.Libero_Mem.feature_cache import build_feature_cache, cache_plan
from examples.Libero_Mem import training
from examples.Libero_Mem.serve_memory import LiberoMemMemoryActionPolicy, make_controller
from examples.RoboMME.memory_config import load_memory_config
from examples.RoboMME.memory_policy import MemoryActionPolicy
from examples.RoboMME.visual_features import FrozenMemoryVisionEncoder
from gr00t.experiment.memory_training import (
    LIBERO_DATA_CONFIG,
    LIBERO_MEMORY_DATA_CONFIG,
    effective_data_config,
    memory_cache_paths,
)
from gr00t.model.gr00t_n1 import GR00T_N1_5, GR00T_N1_5_Config
from scripts import gr00t_finetune as finetune
from test_libero_mem_splits import canonical_template as canonical_template
from test_libero_mem_training import training_template as training_template
from test_robomme_memory_training import TinyTrainingBackbone, tiny_head_config


@pytest.mark.parametrize("caches", [[], ["one"], ["one", "two", "three"]])
def test_memory_cache_paths_reject_wrong_component_counts(caches):
    args = finetune.ArgsConfig(dataset_path=["a", "b"], memory_config="cfg", memory_cache_paths=caches)
    with pytest.raises(ValueError, match="per dataset"):
        effective_data_config(args)


def test_cli_selects_libero_memory_and_rejects_ambiguous_or_missing_caches():
    args = finetune.ArgsConfig(
        dataset_path=["a", "b"],
        data_config=LIBERO_DATA_CONFIG,
        memory_config="cfg",
        memory_cache_paths=["ca", "cb"],
    )
    assert effective_data_config(args) == LIBERO_MEMORY_DATA_CONFIG
    assert memory_cache_paths(args) == ["ca", "cb"]
    with pytest.raises(ValueError):
        effective_data_config(replace(args, memory_cache="ambiguous"))
    with pytest.raises(ValueError):
        effective_data_config(replace(args, memory_config=None))
    with pytest.raises(ValueError):
        effective_data_config(
            replace(args, memory_config=None, memory_cache_paths=None, data_config=LIBERO_MEMORY_DATA_CONFIG)
        )


@pytest.fixture
def memory_setup(training_template, canonical_template, tmp_path, monkeypatch):  # noqa: F811
    import gr00t.model.gr00t_n1 as model_module

    monkeypatch.setattr(model_module, "EagleBackbone", TinyTrainingBackbone)
    root = tmp_path / "inputs"
    shutil.copytree(training_template, root)
    torch.manual_seed(31)
    model = GR00T_N1_5(
        GR00T_N1_5_Config(backbone_cfg={}, action_head_cfg=tiny_head_config(), action_horizon=16, action_dim=32),
        local_model_path=str(root),
    )
    model.save_pretrained(root / "base")
    memory = copy.deepcopy(load_memory_config())
    memory.update(budget=32, memory_token_dim=8)
    memory["memory_feature"]["img"]["input_dim"] = 4
    memory["memory_feature"]["pos"]["hidden_dim"] = 6
    memory["attention"].update(num_heads=2, head_dim=4)
    memory_path = root / "memory.yaml"
    memory_path.write_text(yaml.safe_dump(memory))
    encoder = FrozenMemoryVisionEncoder(model.backbone.eagle_model, memory, device="cpu", compute_dtype="float32")
    caches = root / "caches"
    build_feature_cache(cache_plan(canonical_template, memory), caches / "fold_a", encoder, batch_size=2)
    shutil.copytree(caches / "fold_a", caches / "fold_b")
    build_feature_cache(cache_plan(root / "aux/spatial", memory), caches / "spatial", encoder, batch_size=2)
    for name in ("object", "goal", "long"):
        shutil.copytree(caches / "spatial", caches / name)
    config = training.TrainingConfig(
        output_root=tmp_path / "training",
        datasets_root=root / "data",
        auxiliary_root=root / "aux",
        base_model=root / "base",
        memory_cache_root=caches,
        memory_config=memory_path,
        max_steps=2,
        save_steps=1,
        batch_size=2,
        dataloader_num_workers=2,
        warmup_ratio=0,
    )
    return config, model, memory


def test_memory_training_plan_preserves_recipe_and_binds_all_component_caches(memory_setup):
    config, _, memory = memory_setup
    for plan in training.training_plan(config):
        args = tyro.cli(finetune.ArgsConfig, args=plan["command"][2:])
        assert plan["method"] == "framesamp_modul" and plan["loss"] == "action_flow_matching"
        assert plan["memory_config"] == memory
        assert effective_data_config(args) == LIBERO_MEMORY_DATA_CONFIG
        assert len(args.memory_cache_paths) == len(args.dataset_path) == 5
        assert Path(args.memory_cache_paths[0]).name == f"fold_{plan['training_fold'].lower()}"
        assert args.primary_sampling == "epoch" and args.balanced_primary_batches
        assert args.dataset_weights == [1, 0.25, 0.25, 0.25, 0.25]
        assert not args.tune_visual and not args.tune_llm and args.tune_diffusion_model
    single = training.training_plan(replace(config, mode="mem-only", folds=("A",)))[0]
    parsed = tyro.cli(finetune.ArgsConfig, args=single["command"][2:])
    assert len(parsed.memory_cache_paths) == 1 and not parsed.balanced_primary_batches
    assert not config.output_root.exists()


def test_plan_rejects_mixed_cache_encoders(memory_setup):
    config, _, _ = memory_setup
    path = config.memory_cache_root / "object/manifest.json"
    record = json.loads(path.read_text())
    record["feature_spec"]["storage_dtype"] = "float32"
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="same encoder"):
        training.training_plan(config)


def test_plan_rejects_partial_episode_cache_before_creating_output(memory_setup):
    config, _, _ = memory_setup
    path = config.memory_cache_root / "fold_a/manifest.json"
    record = json.loads(path.read_text())
    record["episodes"] = record["episodes"][:1]
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="cover the selected"):
        training.training_plan(config)
    assert not config.output_root.exists()


def test_main_trains_memory_mixture_resumes_and_serves_without_training_caches(memory_setup, monkeypatch):
    config, _, memory = memory_setup
    plan = training.training_plan(replace(config, folds=("A",)))[0]
    args = tyro.cli(finetune.ArgsConfig, args=plan["command"][2:])
    original_runner = finetune.TrainRunner
    runs = []

    class RecordingRunner(original_runner):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.before = {
                name: value.detach().clone()
                for name, value in self.trainer.model.named_parameters()
                if "memory" in name or name.startswith("backbone.")
            }
            components = self.trainer.train_dataset.datasets
            assert len(components) == 5 and all(
                item.memory_encoder_sha256 == components[0].memory_encoder_sha256 for item in components
            )
            assert self.trainer.train_dataset.primary_sampling == "epoch"
            assert self.trainer.dataloader_multiprocessing_context == "spawn"
            runs.append(self)

    def cpu_args(**kwargs):
        kwargs.update(use_cpu=True, bf16=False, tf32=False, report_to=[], disable_tqdm=True)
        return TrainingArguments(**kwargs)

    monkeypatch.setattr(finetune, "TrainRunner", RecordingRunner)
    monkeypatch.setattr(finetune, "TrainingArguments", cpu_args)
    finetune.main(args)
    parameters = dict(runs[0].trainer.model.named_parameters())
    changes = {
        name: float((parameters[name].detach() - before).abs().max()) for name, before in runs[0].before.items()
    }
    assert any(delta > 0 for name, delta in changes.items() if "memory_encoder" in name)
    assert any(delta > 0 for name, delta in changes.items() if "memory_modulation" in name)
    assert all(delta == 0 for name, delta in changes.items() if name.startswith("backbone."))
    first = Path(args.output_dir) / "checkpoint-2"
    state = json.loads((first / "config.json").read_text())
    assert state["action_head_cfg"]["memory_config"] == memory
    provenance = json.loads((first / "experiment_cfg/memory_training.json").read_text())
    assert len(provenance["cache_specs"]) == 5
    assert training._checkpoints(Path(args.output_dir), 2)[-1]["global_step"] == 2
    assert not any("adherence" in key for key in state["action_head_cfg"])
    finetune.main(replace(args, resume=True, max_steps=3))
    checkpoint = Path(args.output_dir) / "checkpoint-3"
    optimizer = torch.load(checkpoint / "optimizer.pt", map_location="cpu", weights_only=False)
    assert all(int(value["step"]) == 3 for value in optimizer["state"].values())
    with pytest.raises(ValueError, match="data config"):
        MemoryActionPolicy(checkpoint, device="cpu")
    shutil.rmtree(config.memory_cache_root)
    policy = LiberoMemMemoryActionPolicy(checkpoint, device="cpu", denoising_steps=2)
    controller = make_controller(policy, max_frames=10)
    obs = {
        "agentview_image": np.full((256, 256, 3), 73, np.uint8),
        "robot0_eye_in_hand_image": np.full((256, 256, 3), 52, np.uint8),
        "robot0_eef_pos": np.zeros(3),
        "robot0_eef_quat": np.array([0, 0, 0, 1]),
        "robot0_gripper_qpos": np.zeros(2),
    }
    current = to_gr00t_observation(obs, "pick bowl")
    reset = controller.reset()
    actions = controller.infer(
        {
            "episode_id": reset["episode_id"],
            "request_id": 0,
            "start_frame_index": 0,
            "is_first_step": True,
            "observation": current,
            "front_frames": current["video.image"],
        }
    )["actions"]
    assert actions.shape == (16, 7) and np.isfinite(actions).all()
    assert not any(value.requires_grad for value in policy.model.parameters())
