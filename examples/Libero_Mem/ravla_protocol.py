"""Lightweight provenance contract for LIBERO-Mem RA-VLA support serving."""

import hashlib
import json
from pathlib import Path

from examples.Libero_Mem.retrieval import DATA_CONFIG, _mapping
from examples.Libero_Mem.selection import file_hash
from examples.Libero_Mem.source import AUDIT_VERSION
from examples.Libero_Mem.tasks import TASKS, get_fold
from examples.Libero_Mem.training import _dataset
from gr00t.utils.checkpoint import complete_checkpoint
from gr00t.rag.history import history_rpc_contract, serving_history_spec
from gr00t.rag.prior_guidance import prior_guidance_spec


def support_contract(
    checkpoint_path,
    retriever_path,
    memory_path,
    training_fold,
    source_audit,
    *,
    support_demos_per_task=3,
    k=1,
    denoising_steps=4,
    prior_guidance="none",
    prior_strength=0.5,
    prior_sim_low=0.0,
    prior_sim_high=1.0,
):
    if training_fold not in ("A", "B") or source_audit is None:
        raise ValueError("LIBERO-Mem serving requires training fold A/B and source_audit")
    if type(support_demos_per_task) is not int or support_demos_per_task < 1:
        raise ValueError("support_demos_per_task must be positive")
    if not 1 <= k <= 8 or denoising_steps < 1:
        raise ValueError("Invalid retrieval/denoising budget")
    checkpoint = Path(checkpoint_path).expanduser().resolve(strict=True)
    root = Path(retriever_path).expanduser().resolve(strict=True)
    memory = Path(memory_path).expanduser().resolve(strict=True)
    audit_path = Path(source_audit).expanduser().resolve(strict=True)
    if not complete_checkpoint(checkpoint) or not complete_checkpoint(root):
        raise ValueError("Incomplete policy/retriever checkpoint")
    if not (root / "completed.json").is_file():
        raise ValueError("Retriever training has not completed")
    saved = json.loads((checkpoint / "config.json").read_text())
    data_config = (
        "examples.Libero_Mem.memory_data_config:LiberoMemMemoryDataConfig"
        if saved.get("ravla_history_config") is not None
        else DATA_CONFIG
    )
    if saved.get("ravla_data_config") != data_config or saved.get("ravla_memory_key_type") != "instruction":
        raise ValueError("Expected a LIBERO instruction-keyed RA-VLA checkpoint")
    if not saved.get("ravla_mask_padding", False):
        raise ValueError("LIBERO-Mem checkpoint must preserve context padding masks")
    trained = json.loads((root / "libero_mem_protocol.json").read_text())
    policy = json.loads((checkpoint.parent / "policy_protocol.json").read_text())
    flow_init = saved.get("ravla_flow_init", "retrieved")
    if flow_init not in ("retrieved", "gaussian") or flow_init != policy.get("flow_init", "retrieved"):
        raise ValueError("Policy protocol and checkpoint flow initialization differ")
    guidance = prior_guidance_spec(
        prior_guidance, prior_strength, prior_sim_low, prior_sim_high, flow_init=flow_init
    )
    if trained.get("training_fold") != training_fold or trained != policy["retriever_protocol"]:
        raise ValueError("Policy/retriever training fold or protocol changed")
    if Path(policy["memory_path"]).resolve().parent != root:
        raise ValueError("Policy was trained with a different retriever directory")
    for dataset in trained["datasets"]:
        if any(
            file_hash(Path(dataset["path"]) / name) != value for name, value in dataset["metadata_sha256"].items()
        ):
            raise ValueError("Retriever training dataset metadata changed")
    manifest_path = memory.with_suffix(".json")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("status") != "complete" or manifest["plan"]["is_smoke_sample"]:
        raise ValueError("LIBERO-Mem evaluation requires complete, uncapped support banks")
    if manifest["plan"]["key_type"] != "instruction" or memory.stat().st_size != manifest["output"]["bytes"]:
        raise ValueError("Support bank key type or file size changed")
    support = manifest.get("libero_mem_protocol", {})
    extras = {"support_dataset", "source_audit_sha256", "support_query_initial_states_disjoint"}
    if (
        not extras.issubset(support)
        or {key: value for key, value in support.items() if key not in extras} != trained
    ):
        raise ValueError("Missing or mismatched LIBERO-Mem support protocol")
    if not support.get("support_query_initial_states_disjoint") or support.get("source_audit_sha256") != file_hash(
        audit_path
    ):
        raise ValueError("Support source audit changed or initial-state separation is missing")
    other = "B" if training_fold == "A" else "A"
    source = _dataset(Path(support["support_dataset"]["path"]), fold=other)
    if source != support["support_dataset"]:
        raise ValueError("Support dataset metadata changed")
    expected_metadata = {
        Path(name).name: value
        for name, value in source["metadata_sha256"].items()
        if Path(name).name in ("info.json", "episodes.jsonl", "tasks.jsonl", "modality.json")
    }
    datasets = manifest["plan"]["datasets"]
    if (
        len(datasets) != 1
        or {Path(item["path"]).name: item["sha256"] for item in datasets[0]["metadata"]} != expected_metadata
    ):
        raise ValueError("Support bank belongs to a different dataset")
    tasks = {task.instruction: task for task in TASKS if task.fold == other}
    banks = manifest["plan"]["banks"]
    if (
        len(banks) != 5
        or {bank["key"] for bank in banks} != set(tasks)
        or set(manifest["candidate_counts"]) != set(tasks)
    ):
        raise ValueError("Support banks must cover exactly the five held-out tasks")
    if any(count < k for count in manifest["candidate_counts"].values()):
        raise ValueError("Support banks have fewer than k candidates")
    audit = json.loads(audit_path.read_text())
    if audit.get("status") != "complete" or audit.get("audit_version") != AUDIT_VERSION:
        raise ValueError("Expected a completed source audit")
    records = {row["name"]: row for row in audit["tasks"]}
    mappings = {row["episode_index"]: row for row in _mapping(source["path"])}
    selected = []
    for bank in banks:
        demos = bank["demos"]
        if (
            bank["dataset_index"] != 0
            or len(demos) != support_demos_per_task
            or len({d["episode_index"] for d in demos}) != len(demos)
        ):
            raise ValueError("Support demonstration count/identity differs from the requested budget")
        task = tasks[bank["key"]]
        record = records[task.name]
        raw = sorted(record["raw_demos"], key=lambda row: int(row["demo_id"].removeprefix("demo_")))
        full = {row["initial_state_sha256"] for row in record["full_demos"]}
        unseen = {row["initial_state_sha256"] for row in raw[-20:]}
        for demo in demos:
            row = mappings[demo["episode_index"]]
            if (
                row["task"] != task.name
                or len(raw) < 20
                or row["initial_state_sha256"] not in full
                or row["initial_state_sha256"] in unseen
            ):
                raise ValueError("Support overlaps query initial states or belongs to another task")
            selected.append(row)

    def sort_key(row):
        return row["task"], row["episode_index"]

    if sorted(selected, key=sort_key) != sorted(
        manifest.get("selected_libero_mem_demonstrations", []), key=sort_key
    ):
        raise ValueError("Selected support provenance disagrees with the bank plan")
    for source_file in manifest["retriever"]:
        if file_hash(root / Path(source_file["path"]).name) != source_file["sha256"]:
            raise ValueError("Support bank was encoded with a different retriever/normalization")
    weights = []
    for path in sorted([*checkpoint.glob("*.safetensors"), *checkpoint.glob("pytorch_model*.bin")]):
        stat = path.stat()
        weights.append({"name": path.name, "bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns})
    contract = {
        "version": 1,
        "training_fold": training_fold,
        **get_fold(training_fold),
        "checkpoint_path": str(checkpoint),
        "retriever_path": str(root),
        "memory_path": str(memory),
        "support_demos_per_task": support_demos_per_task,
        "k": k,
        "denoising_steps": denoising_steps,
        "memory_tasks": sorted(tasks),
        "support_initial_states": sorted({row["initial_state_sha256"] for row in selected}),
        "source_audit_sha256": file_hash(audit_path),
        "support_manifest_sha256": file_hash(manifest_path),
        "checkpoint_config_sha256": file_hash(checkpoint / "config.json"),
        "checkpoint_metadata_sha256": file_hash(checkpoint / "metadata.pt"),
        "checkpoint_weights": weights,
        "policy_is_smoke_run": policy.get("is_smoke_run", False),
    }
    history = serving_history_spec(checkpoint, root, memory)
    if flow_init != "retrieved":
        contract["flow_init"] = flow_init
    if guidance is not None:
        from gr00t.rag import prior_guidance as guidance_module

        directory = Path(guidance_module.__file__).parent
        contract["prior_guidance"] = guidance
        contract["prior_guidance_implementation_sha256"] = hashlib.sha256(
            b"".join((directory / name).read_bytes() for name in ("prior_guidance.py", "ravla.py", "retriever.py"))
        ).hexdigest()
    if history is not None:
        contract.update(version=2, history=history_rpc_contract(history))
    contract["fingerprint"] = hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()
    return contract
