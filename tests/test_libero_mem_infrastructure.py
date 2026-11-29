"""Checkpoint/CLI compatibility and actual generic training after the cherry-pick."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn
from transformers import TrainingArguments
from transformers.feature_extraction_utils import BatchFeature

from examples.Libero_Mem import training
from gr00t.model.gr00t_n1 import GR00T_N1_5, GR00T_N1_5_Config
from gr00t.utils.checkpoint import complete_checkpoint
from scripts import gr00t_finetune as finetune
import test_libero_mem_training as launcher_tests


training_template = launcher_tests.training_template
canonical_template = launcher_tests.canonical_template
config = launcher_tests.config


@pytest.mark.parametrize("defect", ["missing_shard", "empty_shard", "empty_map", "bad_json", "absolute", "parent"])
def test_partial_or_invalid_shard_index_rejected(tmp_path, defect):
    (tmp_path / "config.json").write_text("{}")
    shard = tmp_path / "model-1.safetensors"
    shard.write_bytes(b"weight payload")
    index = tmp_path / "model.safetensors.index.json"
    value = {"weight_map": {"layer": shard.name}}
    index.write_text(json.dumps(value))
    assert complete_checkpoint(tmp_path)
    if defect == "missing_shard":
        shard.unlink()
    elif defect == "empty_shard":
        shard.write_bytes(b"")
    elif defect == "empty_map":
        value["weight_map"] = {}
    elif defect == "absolute":
        value["weight_map"]["layer"] = str(shard)
    elif defect == "parent":
        value["weight_map"]["layer"] = "../model-1.safetensors"
    if defect == "bad_json":
        index.write_text("unfinished {")
    else:
        index.write_text(json.dumps(value))
    assert not complete_checkpoint(tmp_path)


def test_checkpoint_publication_needs_state_but_base_snapshot_does_not(tmp_path):
    checkpoint = tmp_path / "checkpoint-2"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text("{}")
    (checkpoint / "model.safetensors").write_bytes(b"weights")
    assert not complete_checkpoint(checkpoint)
    (checkpoint / "trainer_state.json").write_text('{"global_step": 2}')
    assert complete_checkpoint(checkpoint)
    (checkpoint / "config.json").write_text("unfinished {")
    assert not complete_checkpoint(checkpoint)
    base = tmp_path / "base"
    base.mkdir()
    (base / "config.json").write_text("{}")
    (base / "pytorch_model.bin").write_bytes(b"weights")
    assert complete_checkpoint(base)


def test_new_cli_controls_preserve_legacy_defaults():
    args = finetune.ArgsConfig(dataset_path=["unused"])
    assert args.save_strategy == "steps" and args.save_total_limit == 5
    assert args.save_final_model and args.num_train_epochs == 300
    assert args.dataloader_multiprocessing_context is None


class TinyBackbone(nn.Module):
    """A tiny frozen vision stub; data transforms, action head and Trainer are real."""

    def __init__(self, **kwargs):
        super().__init__()
        self.projection = nn.Linear(3, 4)
        self.set_trainable_parameters(**kwargs)

    def set_trainable_parameters(self, tune_visual=False, tune_llm=False):
        self.requires_grad_(tune_visual or tune_llm)

    def prepare_input(self, inputs):
        return BatchFeature(data=inputs)

    def forward(self, inputs):
        pixels = inputs["eagle_pixel_values"].mean(dim=(-2, -1))
        features = self.projection(pixels).reshape(inputs["state"].shape[0], -1, 4)
        return BatchFeature(
            data={
                "backbone_features": features,
                "backbone_attention_mask": torch.ones(
                    features.shape[:2], dtype=torch.bool, device=features.device
                ),
            }
        )


def tiny_head_config():
    return {
        "hidden_size": 8,
        "input_embedding_dim": 8,
        "backbone_embedding_dim": 4,
        "max_state_dim": 64,
        "action_dim": 32,
        "action_horizon": 16,
        "max_num_embodiments": 32,
        "num_target_vision_tokens": 2,
        "num_inference_timesteps": 2,
        "max_seq_len": 32,
        "use_vlln": False,
        "add_pos_embed": True,
        "diffusion_model_cfg": {
            "num_attention_heads": 2,
            "attention_head_dim": 4,
            "output_dim": 8,
            "num_layers": 2,
            "cross_attention_dim": 4,
            "dropout": 0,
            "final_dropout": False,
            "positional_embeddings": None,
            "interleave_self_attention": True,
            "norm_type": "ada_norm",
        },
    }


@pytest.mark.parametrize("device,workers", [("cpu", 0), ("cpu", 2), ("cuda", 2)])
def test_real_generic_train_save_and_reload(config, monkeypatch, device, workers):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    import gr00t.model.gr00t_n1 as model_module

    monkeypatch.setattr(model_module, "EagleBackbone", TinyBackbone)
    torch.manual_seed(42)
    base = GR00T_N1_5(
        GR00T_N1_5_Config(backbone_cfg={}, action_head_cfg=tiny_head_config(), action_horizon=16, action_dim=32),
        local_model_path=str(config.base_model),
    )
    base.save_pretrained(config.base_model)
    plan = training.training_plan(replace(config, dataloader_num_workers=workers))[0]
    import tyro

    args = tyro.cli(finetune.ArgsConfig, args=plan["command"][2:])
    args.dataloader_num_workers = workers
    args.save_steps = 1
    args.save_total_limit = 1
    original_args = TrainingArguments

    def bounded_args(**kwargs):
        kwargs.update(
            use_cpu=device == "cpu", bf16=device == "cuda", tf32=device == "cuda", report_to=[], disable_tqdm=True
        )
        return original_args(**kwargs)

    monkeypatch.setattr(finetune, "TrainingArguments", bounded_args)
    original_runner = finetune.TrainRunner
    runs = []

    class RecordingRunner(original_runner):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.before = {
                name: value.detach().cpu().clone() for name, value in self.trainer.model.named_parameters()
            }
            assert self.trainer.args.report_to == []
            assert self.trainer.dataloader_multiprocessing_context == ("spawn" if workers else None)
            runs.append(self)

    monkeypatch.setattr(finetune, "TrainRunner", RecordingRunner)
    finetune.main(args)
    output = Path(args.output_dir)
    checkpoint = output / "checkpoint-2"
    assert complete_checkpoint(checkpoint)
    assert not (output / "checkpoint-1").exists()
    assert not (output / "model.safetensors").exists()
    assert training._checkpoints(output, 2)[0]["global_step"] == 2
    assert (checkpoint / "experiment_cfg/metadata.json").read_bytes() == (
        output / "experiment_cfg/metadata.json"
    ).read_bytes()
    current = dict(runs[0].trainer.model.named_parameters())
    changes = {
        name: (current[name].detach().cpu() - before).abs().max().item() for name, before in runs[0].before.items()
    }
    assert any(delta > 0 for name, delta in changes.items() if name.startswith("action_head."))
    assert all(delta == 0 for name, delta in changes.items() if name.startswith("backbone."))
    loaded = GR00T_N1_5.from_pretrained(str(checkpoint))
    for name, value in loaded.named_parameters():
        torch.testing.assert_close(value.detach().cpu(), current[name].detach().cpu(), rtol=0, atol=0)
    assert np.isfinite(json.loads((output / "trainer_state.json").read_text())["log_history"][-1]["train_loss"])
