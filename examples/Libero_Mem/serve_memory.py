"""Serve LIBERO-Mem FrameSamp+Modul using RoboMME's model and stateful service."""

import argparse
from collections.abc import Mapping
import json
from pathlib import Path

import numpy as np
from transformers import set_seed
import uvicorn

from examples.Libero.adapter import ACTION_KEYS, to_libero_actions
from examples.Libero_Mem.memory_data_config import LiberoMemMemoryDataConfig
from examples.Libero_Mem.memory_policy import PROTOCOL
from examples.RoboMME.adapter import _float32_array, _rgb_frame
from examples.RoboMME.memory_policy import MemoryActionPolicy, MemoryEpisodeController
from examples.RoboMME.memory_server import create_memory_app
from examples.RoboMME.serve_memory import DEFAULT_CONFIG, load_runtime_config, validate_runtime_config
from gr00t.data.memory_cache import file_sha256


class LiberoMemMemoryActionPolicy(MemoryActionPolicy):
    data_config_type = LiberoMemMemoryDataConfig
    data_config_name = "examples.Libero_Mem.memory_data_config:LiberoMemMemoryDataConfig"


def validate_observation(observation, frames):
    state_shapes = {f"state.{name}": (1, 1) for name in ACTION_KEYS[:6]}
    state_shapes["state.gripper"] = (1, 2)
    cameras = ("video.image", "video.wrist_image")
    goal_key = "annotation.human.action.task_description"
    if not isinstance(observation, Mapping) or set(observation) != {*state_shapes, *cameras, goal_key}:
        raise ValueError("Expected current LIBERO RGB, EEF pose, finger positions and instruction")
    result = {}
    for key in cameras:
        value = np.asarray(observation[key])
        if value.ndim != 4 or value.shape[0] != 1:
            raise ValueError("Current camera observations require a single frame")
        result[key] = _rgb_frame(value[0], key)
    for key, shape in state_shapes.items():
        result[key] = _float32_array(observation[key], key)
        if result[key].shape != shape:
            raise ValueError(f"{key} must have shape {shape}")
    goal = np.asarray(observation[goal_key])
    if goal.shape != (1,) or not isinstance(goal[0], str) or not goal[0].strip():
        raise ValueError("Expected one nonempty task instruction")
    result[goal_key] = goal.copy()
    if (
        not isinstance(frames, np.ndarray)
        or frames.dtype != np.uint8
        or frames.ndim != 4
        or not len(frames)
        or frames.shape[-1] != 3
        or min(frames.shape[1:3]) < 1
    ):
        raise ValueError("front_frames must be nonempty uint8 [frames,height,width,3]")
    if not np.array_equal(frames[-1], result["video.image"][0]):
        raise ValueError("Final new front frame must equal the current front observation")
    return result


def make_controller(policy, *, batch_size=16, max_frames=4096):
    return MemoryEpisodeController(
        policy,
        policy,
        policy.memory_config,
        policy.cache_spec["feature_spec"],
        batch_size=batch_size,
        max_frames=max_frames,
        checkpoint=str(policy.model_path),
        observation_validator=validate_observation,
        action_adapter=to_libero_actions,
        protocol=PROTOCOL,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    for name in ("host", "device"):
        parser.add_argument(f"--{name}")
    for name in ("port", "seed", "denoising-steps", "encode-batch-size", "max-episode-frames"):
        parser.add_argument(f"--{name}", type=int)
    args = parser.parse_args(argv)
    config = load_runtime_config(args.config)
    if args.config == str(DEFAULT_CONFIG):
        config["port"] = 5556
    config.update({key: getattr(args, key) for key in config if getattr(args, key) is not None})
    validate_runtime_config(config)
    set_seed(config["seed"])
    policy = LiberoMemMemoryActionPolicy(
        args.model_path, device=config["device"], denoising_steps=config["denoising_steps"]
    )
    controller = make_controller(
        policy, batch_size=config["encode_batch_size"], max_frames=config["max_episode_frames"]
    )
    root = Path(policy.model_path)
    record = json.loads((root / "experiment_cfg/memory_training.json").read_text())
    metadata = {
        "runtime": config,
        "method": "framesamp_modul",
        "loss": "action_flow_matching",
        "training_identity_sha256": record["identity_sha256"],
        "checkpoint_config_sha256": file_sha256(root / "config.json"),
        "memory_training_sha256": file_sha256(root / "experiment_cfg/memory_training.json"),
        "normalization_metadata_sha256": file_sha256(root / "experiment_cfg/metadata.json"),
    }
    uvicorn.run(
        create_memory_app(controller, server_metadata=metadata),
        host=config["host"],
        port=config["port"],
        workers=1,
    )


if __name__ == "__main__":
    main()
