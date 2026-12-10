from dataclasses import dataclass
from pathlib import Path
from typing import Optional
import os
import json
import tyro
import torch

from gr00t.experiment.data_config import load_data_config
from gr00t.data.schema import EmbodimentTag
from gr00t.eval.robot import RobotInferenceServer

from gr00t.rag.utils import seed_everything
from gr00t.rag.ravla import RAVLADataCollator, RAVLA
from gr00t.rag.retriever import RetrieverWrapperWithHead
from gr00t.rag.policy import VLAPolicy
from gr00t.rag.deployment import load_deployment_bank, load_gl_vla_for_inference, validate_token_cache

DATA_CONFIG = "examples.Libero.custom_data_config:LiberoDataConfig"
EMBODIMENT_TAG = "new_embodiment"


@dataclass
class ArgsConfig:
    seed: int = 0
    cuda: int = 0

    retriever_path: str = "models/retriever/default"
    memory_name: str = "memory"
    memory_path: Optional[str] = None
    checkpoint_path: str = "models/ravla/default/checkpoint_3"
    support_dir: Optional[str] = None
    global_tokens_path: Optional[str] = None

    denoising_steps: int = 4
    k: int = 1

    host: str = "0.0.0.0"
    port: int = 8071
    server_id: Optional[str] = None


def main(config: ArgsConfig):
    seed_everything(config.seed)
    device = torch.device(f"cuda:{config.cuda}" if torch.cuda.is_available() else "cpu")
    checkpoint = Path(config.checkpoint_path)
    checkpoint_config = json.loads((checkpoint / "config.json").read_text())
    is_global = bool(checkpoint_config.get("global_context_cfg"))
    if is_global and (config.support_dir is None or config.global_tokens_path is None):
        raise ValueError("GL-VLA requires --support-dir and --global-tokens-path; precompute tokens first")
    if not is_global and (config.support_dir is not None or config.global_tokens_path is not None):
        raise ValueError("Global deployment options require a GL-VLA checkpoint")
    if is_global:
        if config.k != 1:
            raise ValueError("GL-VLA currently requires top-k=1")
        support_dir = Path(config.support_dir)
        if (
            config.memory_path is not None
            and Path(config.memory_path).resolve() != (support_dir / "memory.pt").resolve()
        ):
            raise ValueError("GL-VLA memory-path must be support-dir/memory.pt")
        manifest, cpu_memory, _ = load_deployment_bank(support_dir, checkpoint, config.retriever_path)
        tokens = torch.load(config.global_tokens_path, map_location="cpu", weights_only=True)
        validate_token_cache(tokens, checkpoint, support_dir, manifest)

    data_config_cls = load_data_config(DATA_CONFIG)
    modality_configs = data_config_cls.modality_config()
    transforms = data_config_cls.transform()
    embodiment_tag = EmbodimentTag(EMBODIMENT_TAG)

    metadata = torch.load(checkpoint / "metadata.pt", map_location="cpu", weights_only=False)
    transforms.set_metadata(metadata[embodiment_tag.value])
    transforms.eval()

    collator = RAVLADataCollator()

    retriever = RetrieverWrapperWithHead.from_pretrained(
        config.retriever_path,
        torch_dtype=torch.bfloat16,
        device_map=device,
    ).eval()
    memory_path = (
        Path(config.memory_path)
        if config.memory_path is not None
        else Path(config.retriever_path) / f"{config.memory_name}.pt"
    )
    if is_global:
        memory = {
            task: {name: value.to(device) for name, value in local.items()} for task, local in cpu_memory.items()
        }
        del cpu_memory
        vla = load_gl_vla_for_inference(checkpoint, device)
        for record in tokens["demonstrations"].values():
            record["tokens"] = record["tokens"].to(device)
    else:
        memory = torch.load(memory_path, map_location=device, weights_only=True)
        vla = RAVLA.from_pretrained(
            config.checkpoint_path,
            torch_dtype=torch.bfloat16,
            device_map=device,
        ).eval()
    vla.set_retrieval_components(retriever, memory, config.k)
    if is_global:
        vla.set_global_token_memory(tokens)

    vla.action_head.num_inference_timesteps = config.denoising_steps
    vla.compute_dtype = "bfloat16"
    vla.config.compute_dtype = "bfloat16"

    policy = VLAPolicy(
        modality_configs=modality_configs,
        transforms=transforms,
        embodiment_tag=embodiment_tag,
        collator=collator,
        vla=vla,
        use_amp=is_global,
    )

    server = RobotInferenceServer(policy, config.host, config.port)
    server.register_endpoint(
        "server_info",
        lambda: {
            "server_id": config.server_id,
            "pid": os.getpid(),
            "checkpoint_path": str(Path(config.checkpoint_path).resolve()),
            "global_tokens_path": config.global_tokens_path,
        },
        requires_input=False,
    )
    server.run()


if __name__ == "__main__":
    config = tyro.cli(ArgsConfig)
    main(config)
