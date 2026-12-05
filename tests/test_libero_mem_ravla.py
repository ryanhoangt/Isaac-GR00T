"""Audited support contracts and real ZeroMQ LIBERO-Mem policy requests."""

from dataclasses import replace
import importlib
import json
import multiprocessing
from pathlib import Path
import socket

import numpy as np
import pytest
import torch

from examples.Libero.adapter import ACTION_KEYS
from examples.Libero_Mem.policy import LiberoMemPolicy, LiberoMemRAVLAClient
from examples.Libero_Mem.ravla_protocol import support_contract
from examples.Libero_Mem.tasks import TASKS
from examples.Libero_Mem.retrieval import DATA_CONFIG, _mapping, retrieval_plan
from gr00t.rag.memory import file_fingerprint
from gr00t.rag.serving import load_serving_memory, resolve_serving_config
import test_libero_mem_retrieval as retrieval_tests
import test_libero_mem_evaluation as eval_tests

training_template = retrieval_tests.training_template
canonical_template = retrieval_tests.canonical_template
config = retrieval_tests.config
inputs = retrieval_tests.inputs
observation = eval_tests.observation


def support_inputs(inputs, fold):
    inputs = replace(inputs, fold=fold)
    retrieval_tests.mock_trained(inputs)
    root = inputs.retriever_path
    plan = retrieval_plan(replace(inputs, stage="support-memory"))
    source = plan["protocol"]["support_dataset"]
    mappings = _mapping(source["path"])
    checkpoint = root.parent / "policy/checkpoint-2"
    checkpoint.mkdir(parents=True)
    (checkpoint / "config.json").write_text(
        json.dumps(
            {"ravla_data_config": DATA_CONFIG, "ravla_memory_key_type": "instruction", "ravla_mask_padding": True}
        )
    )
    (checkpoint / "model.safetensors").write_bytes(b"policy weights")
    (checkpoint / "trainer_state.json").write_text('{"global_step":2}')
    (checkpoint.parent / "policy_protocol.json").write_text(
        json.dumps(
            {
                "retriever_protocol": json.loads((root / "libero_mem_protocol.json").read_text()),
                "memory_path": str(root / "libero_mem_train.pt"),
                "is_smoke_run": False,
            }
        )
    )
    metadata = {"new_embodiment": {"normalization": "train stats"}}
    torch.save(metadata, root / "metadata.pt")
    torch.save(metadata, checkpoint / "metadata.pt")
    banks, memory, selected = [], {}, []
    for instruction in source["tasks"]:
        name = next(task.name for task in TASKS if task.instruction == instruction)
        rows = [row for row in mappings if row["task"] == name][:2]
        assert len(rows) == 2
        selected.extend(rows)
        banks.append(
            {
                "key": instruction,
                "dataset_index": 0,
                "demos": [{"episode_index": row["episode_index"]} for row in rows],
            }
        )
        memory[instruction] = {
            "keys": torch.ones(2, 8),
            "action": torch.zeros(2, 16, 32),
            "pixel_values": torch.zeros(2, 2, 3, 2, 2),
            "backbone_features": torch.zeros(2, 3, 8),
            "backbone_attention_mask": torch.ones(2, 3, dtype=torch.long),
        }
    path = root / "libero_mem_support.pt"
    torch.save(memory, path)
    manifest = {
        "status": "complete",
        "config": {"data_config": DATA_CONFIG},
        "output": {"bytes": path.stat().st_size},
        "candidate_counts": {key: 2 for key in memory},
        "libero_mem_protocol": plan["protocol"],
        "selected_libero_mem_demonstrations": selected,
        "retriever": [
            file_fingerprint(root / name) for name in ("metadata.pt", "config.json", "model.safetensors")
        ],
        "plan": {
            "key_type": "instruction",
            "is_smoke_sample": False,
            "banks": banks,
            "datasets": [
                {
                    "metadata": [
                        file_fingerprint(Path(source["path"]) / "meta" / name)
                        for name in ("info.json", "episodes.jsonl", "tasks.jsonl", "modality.json")
                    ]
                }
            ],
        },
    }
    path.with_suffix(".json").write_text(json.dumps(manifest))
    module = importlib.import_module("scripts.rag.4_serve_ravla")
    cfg = module.ArgsConfig(
        checkpoint_path=str(checkpoint),
        retriever_path=str(root),
        memory_path=str(path),
        libero_mem_fold=fold,
        source_audit=str(inputs.source_audit),
        support_demos_per_task=2,
    )
    return cfg, metadata, manifest


def contract(cfg):
    return support_contract(
        cfg.checkpoint_path,
        cfg.retriever_path,
        cfg.memory_path,
        cfg.libero_mem_fold,
        cfg.source_audit,
        support_demos_per_task=cfg.support_demos_per_task,
    )


@pytest.mark.parametrize("fold", ["A", "B"])
def test_support_protocol_and_instruction_serving_require_training_normalization(inputs, fold):
    cfg, metadata, _ = support_inputs(inputs, fold)
    expected = contract(cfg)
    assert expected["training_fold"] == fold and len(expected["memory_tasks"]) == 5
    resolve_serving_config(cfg)
    memory, info = load_serving_memory(cfg, "instruction", metadata, "cpu")
    assert set(memory) == set(expected["memory_tasks"]) and info["libero_mem"] == expected
    metadata["new_embodiment"]["normalization"] = "support refit"
    with pytest.raises(ValueError, match="normalization"):
        load_serving_memory(cfg, "instruction", metadata, "cpu")


@pytest.mark.parametrize(
    "saved_mode,protocol_mode", [("gaussian", "gaussian"), ("gaussian", None), ("bad", "bad")]
)
def test_support_contract_binds_gaussian_checkpoint_mode(inputs, saved_mode, protocol_mode):
    cfg, _, _ = support_inputs(inputs, "A")
    path = Path(cfg.checkpoint_path) / "config.json"
    saved = json.loads(path.read_text())
    saved["ravla_flow_init"] = saved_mode
    path.write_text(json.dumps(saved))
    path = Path(cfg.checkpoint_path).parent / "policy_protocol.json"
    protocol = json.loads(path.read_text())
    if protocol_mode is not None:
        protocol["flow_init"] = protocol_mode
    path.write_text(json.dumps(protocol))
    if saved_mode == protocol_mode == "gaussian":
        assert contract(cfg)["flow_init"] == "gaussian"
    else:
        with pytest.raises(ValueError, match="initialization differ"):
            contract(cfg)


@pytest.mark.parametrize(
    "problem",
    ["training_bank", "budget", "audit_overlap", "dataset", "weights", "selected", "capped", "fold", "padding"],
)
def test_support_preflight_rejects_incompatible_inputs(inputs, problem):
    cfg, _, manifest = support_inputs(inputs, "A")
    if problem == "training_bank":
        manifest["libero_mem_protocol"].pop("support_dataset")
    elif problem == "budget":
        cfg.support_demos_per_task = 3
    elif problem == "audit_overlap":
        audit = json.loads(Path(cfg.source_audit).read_text())
        name = manifest["selected_libero_mem_demonstrations"][0]["task"]
        row = next(row for row in audit["tasks"] if row["name"] == name)
        row["raw_demos"][-1]["initial_state_sha256"] = row["full_demos"][0]["initial_state_sha256"]
        Path(cfg.source_audit).write_text(json.dumps(audit))
        manifest["libero_mem_protocol"]["source_audit_sha256"] = file_fingerprint(cfg.source_audit)["sha256"]
    elif problem == "dataset":
        Path(manifest["libero_mem_protocol"]["support_dataset"]["path"], "meta/modality.json").write_text("{}")
    elif problem == "weights":
        Path(cfg.retriever_path, "model.safetensors").write_bytes(b"different retriever")
    elif problem == "selected":
        manifest["selected_libero_mem_demonstrations"][0]["source_episode_key"] = "wrong"
    elif problem == "capped":
        manifest["plan"]["is_smoke_sample"] = True
    elif problem == "fold":
        cfg.libero_mem_fold = "B"
    else:
        path = Path(cfg.checkpoint_path, "config.json")
        saved = json.loads(path.read_text())
        saved["ravla_mask_padding"] = False
        path.write_text(json.dumps(saved))
    Path(cfg.memory_path).with_suffix(".json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError):
        contract(cfg)


def fake_server(port, ready, expected):
    from gr00t.eval.service import BaseInferenceServer

    server = BaseInferenceServer("127.0.0.1", port)
    calls = 0
    info = {
        "protocol": "ravla",
        "memory_key_type": "instruction",
        "libero_mem": expected,
        "memory_tasks": expected["memory_tasks"],
        "memory_demo_counts": {"task": 3},
        "action_horizon": 16,
        "padded_action_dim": 32,
        "action_keys": [f"action.{key}" for key in ACTION_KEYS],
        "padding_mask_enabled": True,
        "k": 1,
        "denoising_steps": 4,
        "source_fingerprint": "a" * 64,
    }

    def action(obs):
        nonlocal calls
        calls += 1
        assert "oracle_subgoal" not in obs and "memory_key" not in obs
        x = float(obs["state.x"][0, 0])
        if x < 0:
            raise ValueError("injected inference error")
        result = eval_tests.prediction(16)
        result["action.x"] = x + np.arange(16, dtype=np.float32)[:, None]
        return result

    def change():
        info["source_fingerprint"] = "b" * 64
        return {"changed": True}

    server.register_endpoint("server_info", lambda: info, requires_input=False)
    server.register_endpoint("get_action", action)
    server.register_endpoint("count", lambda: {"calls": calls}, requires_input=False)
    server.register_endpoint("change", change, requires_input=False)
    ready.set()
    try:
        server.run()
    finally:
        server.socket.close(linger=0)
        server.context.term()


@pytest.fixture
def endpoint():
    from gr00t.eval.service import BaseInferenceClient

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    expected = {
        "memory_tasks": ["task"],
        "support_demos_per_task": 3,
        "k": 1,
        "denoising_steps": 4,
        "fingerprint": "x" * 64,
    }
    context = multiprocessing.get_context("spawn")
    ready = context.Event()
    process = context.Process(target=fake_server, args=(port, ready, expected))
    process.start()
    assert ready.wait(20)
    url = f"tcp://127.0.0.1:{port}"
    try:
        yield url, expected
    finally:
        transport = BaseInferenceClient.from_url(url, timeout=1)
        try:
            transport.call_endpoint("kill", requires_input=False)
        finally:
            transport.close()
            process.join(5)
            if process.is_alive():
                process.terminate()
                process.join(5)


def test_real_zmq_mapping_queue_reset_error_recovery_and_source_guard(endpoint, observation):
    url, expected = endpoint
    client = LiberoMemRAVLAClient(url, contract=expected, timeout=5)
    policy = LiberoMemPolicy(n_action_steps=2, client=client)
    try:
        actions = [policy.get_action(observation, "task"), policy.get_action(observation, "task")]
        np.testing.assert_allclose([row[0] for row in actions], [0.1, 1.1])
        assert actions[0][-1] == 1 and client._transport.call_endpoint("count", requires_input=False)["calls"] == 1
        policy.reset()
        observation["robot0_eef_pos"][0] = 5
        assert policy.get_action(observation, "task")[0] == 5
        policy.reset()
        observation["robot0_eef_pos"][0] = -1
        with pytest.raises(RuntimeError, match="injected"):
            policy.get_action(observation, "task")
        observation["robot0_eef_pos"][0] = 2
        assert policy.get_action(observation, "task")[0] == 2
        assert client._transport.call_endpoint("count", requires_input=False)["calls"] == 4
        client._transport.call_endpoint("change", requires_input=False)
        with pytest.raises(ValueError, match="sources changed"):
            client.validate_server()
    finally:
        policy.close()
        client.close()


def test_wrong_server_contract_fails_before_inference(endpoint):
    url, expected = endpoint
    with pytest.raises(ValueError, match="protocol differs"):
        LiberoMemRAVLAClient(url, contract={**expected, "k": 4}, timeout=5)


@pytest.mark.parametrize(
    "url",
    ["http://localhost:8094", "tcp://localhost", "tcp://host:0", "tcp://host:8094/path", "tcp://user@host:8094"],
)
def test_invalid_zmq_url_fails_without_connection(url):
    from gr00t.eval.service import BaseInferenceClient

    with pytest.raises(ValueError):
        BaseInferenceClient.from_url(url)
