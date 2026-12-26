"""Published-checkpoint discovery, exact eval commands, resume and child ownership."""

from dataclasses import replace
import fcntl
import json
import os
import socket
import sys

import pytest

from examples.Libero_Mem import watch_checkpoints as monitor


def publish(root, step):
    checkpoint = root / f"checkpoint-{step}"
    checkpoint.mkdir(parents=True, exist_ok=True)
    for name, value in {"config.json": {}, "trainer_state.json": {"global_step": step}}.items():
        (checkpoint / name).write_text(json.dumps(value))
    for name in ("model.safetensors", "metadata.pt", "training_state.pt"):
        (checkpoint / name).write_bytes(b"fixture")
    return checkpoint


@pytest.fixture
def config(tmp_path):
    retriever = tmp_path / "retriever"
    retriever.mkdir()
    for name in ("config.json", "metadata.pt", "libero_mem_support.pt", "libero_mem_support.json"):
        (retriever / name).write_bytes(b"fixture")
    audit = tmp_path / "audit.json"
    audit.write_text("{}")
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    return monitor.WatchConfig(
        tmp_path / "policy",
        retriever,
        tmp_path / "eval",
        audit=audit,
        port=port,
        steps=(5000, 10000),
        poll_seconds=0.01,
        startup_timeout=15,
    )


def test_waits_for_complete_published_checkpoints_and_normalization(config):
    checkpoint = publish(config.policy_dir, 5000)
    (checkpoint / "metadata.pt").unlink()
    assert not monitor.checkpoint_ready(checkpoint, 5000)
    (checkpoint / "metadata.pt").write_bytes(b"normalization")
    assert monitor.checkpoint_ready(checkpoint, 5000)
    assert not monitor.checkpoint_ready(checkpoint, 10000)
    (checkpoint / "trainer_state.json").write_text("{")
    assert not monitor.checkpoint_ready(checkpoint, 5000)


def test_commands_match_full_heldout_protocol_and_resume_is_explicit(config):
    server, evaluator = monitor.commands(config, 5000, "identity")
    for flag, value in [
        ("--num-episodes", "20"),
        ("--n-action-steps", "16"),
        ("--selection", "unseen"),
        ("--task-group", "held-out"),
        ("--training-fold", "A"),
        ("--prior-guidance", "none"),
        ("--support-demos-per-task", "3"),
        ("--k", "1"),
        ("--denoising-steps", "4"),
        ("--seed", "0"),
    ]:
        assert evaluator[evaluator.index(flag) + 1] == value
    assert "--save-videos" in evaluator and "--max-steps" not in evaluator and "--resume" not in evaluator
    assert server[server.index("--server-id") + 1] == "identity"
    _, resumed = monitor.commands(config, 5000, "new-identity", resume=True)
    assert resumed == [*evaluator, "--resume"]
    result = monitor.watch(replace(config, dry_run=True))
    assert not config.output_dir.exists() and not any(row["ready"] for row in result["checkpoints"])


@pytest.fixture
def fake_children(config, monkeypatch, tmp_path):
    """Real subprocesses and ZeroMQ; only replace expensive policy/simulator commands."""
    server = tmp_path / "server.py"
    server.write_text("""
import os,sys
from gr00t.eval.service import BaseInferenceServer
s=BaseInferenceServer(host="127.0.0.1", port=int(sys.argv[1]))
s.register_endpoint("server_info", lambda: {"server_id":sys.argv[2], "checkpoint_path":sys.argv[3],
    "retriever_path":sys.argv[4], "pid":os.getpid()}, requires_input=False)
s.run()
""")
    evaluator = tmp_path / "evaluator.py"
    evaluator.write_text("""
import json,sys
from pathlib import Path
from gr00t.eval.service import BaseInferenceClient
port,destination,declared,checkpoint,retriever=sys.argv[1:6]
p=Path(destination);p.mkdir(exist_ok=True)
c=BaseInferenceClient(host="127.0.0.1",port=int(port))
info=c.call_endpoint("server_info",requires_input=False);c.close()
(p.parent/"pid.json").write_text(json.dumps(info))
if "--fail" in sys.argv:
    (p/"summary.json").write_text(json.dumps({"status":"failed"}))
    sys.exit(1)
if (p/"summary.json").exists():
    assert "--resume" in sys.argv
summary={"status":"completed","config":json.loads(declared),"policy_server":info,
    "episodes":[{"task_number":t,"raw_demo_id":f"demo_{i}"} for t in [2,4,6,8,10] for i in range(20)]}
(p/"summary.json").write_text(json.dumps(summary))
""")
    settings = {"fail": False, "wrong_server": False}

    def commands(cfg, step, identity, *, resume=False):
        checkpoint = str(cfg.policy_dir / f"checkpoint-{step}")
        server_cmd = [
            sys.executable,
            str(server),
            str(cfg.port),
            "wrong" if settings["wrong_server"] else identity,
            checkpoint,
            str(cfg.retriever_path),
        ]
        eval_cmd = [
            sys.executable,
            str(evaluator),
            str(cfg.port),
            str(cfg.output_dir / f"checkpoint-{step}/rollouts"),
            json.dumps(monitor.experiment_identity(cfg)),
            checkpoint,
            str(cfg.retriever_path),
        ]
        if resume:
            eval_cmd.append("--resume")
        if settings["fail"]:
            eval_cmd.append("--fail")
        return server_cmd, eval_cmd

    monkeypatch.setattr(monitor, "commands", commands)
    return settings


def assert_server_gone(config, step):
    info = json.loads((config.output_dir / f"checkpoint-{step}/server_info.json").read_text())
    with pytest.raises(ProcessLookupError):
        os.kill(info["pid"], 0)


def test_discovers_later_publication_evaluates_once_and_preserves_completed_results(
    config, fake_children, monkeypatch
):
    publish(config.policy_dir, 5000)
    real_sleep = monitor.time.sleep

    def publish_later(seconds):
        if seconds == config.poll_seconds and not (config.policy_dir / "checkpoint-10000").exists():
            publish(config.policy_dir, 10000)
        real_sleep(seconds)

    monkeypatch.setattr(monitor.time, "sleep", publish_later)
    state = monitor.watch(config)
    assert state["status"] == "completed" and state["completed_steps"] == [5000, 10000]
    for step in config.steps:
        assert_server_gone(config, step)
    summary = config.output_dir / "checkpoint-5000/rollouts/summary.json"
    stamp = summary.stat().st_mtime_ns
    assert monitor.watch(config)["status"] == "completed"
    assert summary.stat().st_mtime_ns == stamp
    (config.retriever_path / "metadata.pt").write_bytes(b"changed stats")
    with pytest.raises(ValueError, match="sources changed"):
        monitor.watch(config)


def test_failure_cleans_up_then_restart_resumes(config, fake_children):
    config = replace(config, steps=(5000,))
    publish(config.policy_dir, 5000)
    fake_children["fail"] = True
    with pytest.raises(RuntimeError, match="Evaluation failed"):
        monitor.watch(config)
    assert_server_gone(config, 5000)
    assert json.loads((config.output_dir / "progress.json").read_text())["status"] == "failed"
    fake_children["fail"] = False
    assert monitor.watch(config)["status"] == "completed"
    cmd = json.loads((config.output_dir / "checkpoint-5000/commands.json").read_text())
    assert "--resume" in cmd["evaluator"]
    assert_server_gone(config, 5000)


def test_wrong_server_never_launches_rollouts(config, fake_children):
    publish(config.policy_dir, 5000)
    fake_children["wrong_server"] = True
    with pytest.raises(RuntimeError, match="identity mismatch"):
        monitor.watch(config)
    assert not (config.output_dir / "checkpoint-5000/rollouts").exists()


def test_occupied_port_and_duplicate_watcher_leave_external_owners_untouched(config):
    publish(config.policy_dir, 5000)
    with socket.socket() as external:
        external.bind(("127.0.0.1", config.port))
        with pytest.raises(OSError):
            monitor.watch(config)
        assert external.fileno() >= 0
    with (config.output_dir / ".watch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(RuntimeError, match="Another watcher"):
            monitor.watch(config)


def test_interruption_cleans_up_owned_server(config, fake_children, monkeypatch):
    publish(config.policy_dir, 5000)
    original = monitor.wait_for_server

    def interrupt(*args):
        original(*args)
        raise KeyboardInterrupt

    monkeypatch.setattr(monitor, "wait_for_server", interrupt)
    with pytest.raises(KeyboardInterrupt):
        monitor.watch(config)
    state = json.loads((config.output_dir / "progress.json").read_text())
    assert state["status"] == "interrupted"
    assert not (config.output_dir / "checkpoint-5000/rollouts").exists()


def test_changed_protocol_and_unowned_outputs_are_rejected(config):
    monitor.watch(replace(config, once=True))
    with pytest.raises(ValueError, match="Watcher experiment changed"):
        monitor.watch(replace(config, smoke=True))
    publish(config.policy_dir, 5000)
    job = config.output_dir / "checkpoint-5000"
    job.mkdir()
    (job / "sentinel").write_text("original")
    with pytest.raises(FileExistsError, match="Refusing to adopt"):
        monitor.watch(config)
    assert (job / "sentinel").read_text() == "original"
