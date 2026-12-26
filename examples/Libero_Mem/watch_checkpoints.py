"""Watch published RA-VLA checkpoints and evaluate them sequentially on LIBERO-Mem.

Run inside one GPU allocation. Child server and simulator processes share that
node; this module does not submit Slurm jobs or launch full policy training.
"""

import argparse
from dataclasses import dataclass
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import uuid

from gr00t.utils.checkpoint import complete_checkpoint
from scripts.rag.eval_libero_parallel import atomic_json, stop_processes


REPO = Path(__file__).resolve().parents[2]
BASE = REPO.parent / "Isaac-GR00T"


@dataclass(frozen=True)
class WatchConfig:
    policy_dir: Path
    retriever_path: Path
    output_dir: Path
    audit: Path = BASE / "outputs/libero_mem_source_audit_unit1_verified.json"
    raw_root: Path = Path("/mnt/data/vhoangth2/datasets/LIBERO-Mem-Raw")
    mujoco_overlay: Path = BASE / "outputs/libero_mem_mujoco322"
    steps: tuple[int, ...] = (5000, 10000, 15000, 20000)
    fold: str = "A"
    port: int = 8136
    poll_seconds: float = 30
    startup_timeout: float = 600
    gpu_memory_fraction: float = 0.18
    smoke: bool = False
    once: bool = False
    dry_run: bool = False


def checkpoint_ready(path, step):
    # The policy trainer atomically renames .pending_policy_* only after weights,
    # normalization and optimizer/RNG state have all been written.
    if not complete_checkpoint(path):
        return False
    try:
        return (
            all((path / name).stat().st_size > 0 for name in ("metadata.pt", "training_state.pt"))
            and json.loads((path / "trainer_state.json").read_text())["global_step"] == step
        )
    except (OSError, ValueError, KeyError):
        return False


def experiment_identity(config):
    return {
        "version": 1,
        "policy_dir": str(config.policy_dir),
        "retriever_path": str(config.retriever_path),
        "raw_root": str(config.raw_root),
        "audit_sha256": hashlib.sha256(config.audit.read_bytes()).hexdigest(),
        "training_fold": config.fold,
        "task_group": "held-out",
        "selection": "unseen",
        "num_episodes": 1 if config.smoke else 20,
        "n_action_steps": 16,
        "seed": 0,
        "support_demos_per_task": 3,
        "k": 1,
        "denoising_steps": 4,
        "prior_guidance": "none",
        "save_videos": True,
        "budget_mode": "fixed" if config.smoke else "benchmark",
        "max_steps": 33 if config.smoke else None,
    }


def job_identity(config, step):
    checkpoint = config.policy_dir / f"checkpoint-{step}"
    files = [checkpoint / name for name in ("config.json", "metadata.pt", "trainer_state.json")]
    files += sorted(checkpoint.glob("*.safetensors")) + sorted(checkpoint.glob("*.bin"))
    files += [
        config.retriever_path / name
        for name in ("config.json", "metadata.pt", "libero_mem_support.pt", "libero_mem_support.json")
    ]
    files += sorted(config.retriever_path.glob("*.safetensors"))
    return {
        "experiment": experiment_identity(config),
        "step": step,
        "checkpoint_files": {
            str(path): {"bytes": path.stat().st_size, "mtime_ns": path.stat().st_mtime_ns} for path in files
        },
    }


def commands(config, step, server_id, *, resume=False):
    checkpoint = config.policy_dir / f"checkpoint-{step}"
    output = config.output_dir / f"checkpoint-{step}" / "rollouts"
    common = [
        "--checkpoint-path",
        str(checkpoint),
        "--retriever-path",
        str(config.retriever_path),
        "--support-demos-per-task",
        "3",
        "--k",
        "1",
        "--denoising-steps",
        "4",
        "--prior-guidance",
        "none",
        "--seed",
        "0",
    ]
    server = [
        sys.executable,
        "-u",
        "-m",
        "scripts.rag.4_serve_ravla",
        *common,
        "--memory-name",
        "libero_mem_support",
        "--libero-mem-fold",
        config.fold,
        "--source-audit",
        str(config.audit),
        "--host",
        "127.0.0.1",
        "--port",
        str(config.port),
        "--server-id",
        server_id,
        "--gpu-memory-fraction",
        str(config.gpu_memory_fraction),
    ]
    evaluator = [
        sys.executable,
        "-u",
        "scripts/eval_libero_mem.py",
        *common,
        "--backend",
        "ravla",
        "--server-url",
        f"tcp://127.0.0.1:{config.port}",
        "--raw-root",
        str(config.raw_root),
        "--audit",
        str(config.audit),
        "--output-dir",
        str(output),
        "--training-fold",
        config.fold,
        "--task-group",
        "held-out",
        "--selection",
        "unseen",
        "--num-episodes",
        "1" if config.smoke else "20",
        "--n-action-steps",
        "16",
        "--renderer",
        "osmesa",
        "--save-videos",
        "--policy-label",
        f"{config.policy_dir.name}_ckpt{step}_exec16",
    ]
    if config.smoke:
        evaluator += ["--budget-mode", "fixed", "--max-steps", "33"]
    if resume:
        evaluator += ["--resume"]
    return server, evaluator


def completed_result(config, step):
    path = config.output_dir / f"checkpoint-{step}" / "rollouts/summary.json"
    if not path.exists():
        return False
    summary = json.loads(path.read_text())
    if summary.get("status") != "completed":
        return False
    tasks = {2, 4, 6, 8, 10} if config.fold == "A" else {1, 3, 5, 7, 9}
    trials = 1 if config.smoke else 20
    episodes = summary["episodes"]
    expected = experiment_identity(config)
    for key in (
        "training_fold",
        "task_group",
        "selection",
        "num_episodes",
        "n_action_steps",
        "seed",
        "support_demos_per_task",
        "k",
        "denoising_steps",
        "prior_guidance",
        "budget_mode",
        "max_steps",
        "save_videos",
    ):
        if summary["config"].get(key, "none" if key == "prior_guidance" else None) != expected[key]:
            raise ValueError(f"Completed evaluation protocol differs: {key}")
    info = summary["policy_server"]
    if (
        Path(info["checkpoint_path"]).resolve() != config.policy_dir / f"checkpoint-{step}"
        or Path(info["retriever_path"]).resolve() != config.retriever_path
    ):
        raise ValueError("Completed evaluation checkpoint/retriever differs")
    if (
        len(episodes) != 5 * trials
        or len({(e["task_number"], e["raw_demo_id"]) for e in episodes}) != len(episodes)
        or any(sum(e["task_number"] == t for e in episodes) != trials for t in tasks)
    ):
        raise ValueError("Completed evaluation has an incomplete or duplicate episode cohort")
    return True


def wait_for_server(server, config, server_id, checkpoint):
    from gr00t.eval.service import BaseInferenceClient

    client = BaseInferenceClient(host="127.0.0.1", port=config.port, timeout_ms=1000)
    try:
        deadline = time.monotonic() + config.startup_timeout
        while time.monotonic() < deadline:
            if server.poll() is not None:
                raise RuntimeError("Policy server exited; see server.log")
            try:
                info = client.call_endpoint("server_info", requires_input=False)
            except RuntimeError:
                raise
            except Exception:
                client._init_socket()
                time.sleep(0.5)
                continue
            if (
                info.get("server_id") != server_id
                or Path(info.get("checkpoint_path", "")).resolve() != checkpoint
                or Path(info.get("retriever_path", "")).resolve() != config.retriever_path
            ):
                raise RuntimeError("Policy server identity mismatch")
            return info
        raise TimeoutError("Policy server startup timed out; see server.log")
    finally:
        client.close()


def run_checkpoint(config, step):
    job = config.output_dir / f"checkpoint-{step}"
    rollouts = job / "rollouts"
    if rollouts.exists() and not (rollouts / "summary.json").exists():
        raise FileExistsError(f"Unrecognized rollout output: {rollouts}")
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", config.port))  # Never reuse or stop someone else's server.
    job.mkdir(parents=True, exist_ok=True)
    server_id = f"watch_{step}_{uuid.uuid4().hex}"
    server_cmd, eval_cmd = commands(config, step, server_id, resume=(rollouts / "summary.json").exists())
    atomic_json(job / "commands.json", {"server": server_cmd, "evaluator": eval_cmd})
    env = os.environ.copy()
    env.update(
        PYTHONPATH=os.pathsep.join((str(REPO), str(config.mujoco_overlay), env.get("PYTHONPATH", ""))),
        PYTHONDONTWRITEBYTECODE="1",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        USE_TF="0",
        USE_FLAX="0",
        HF_HUB_OFFLINE="1",
        NO_ALBUMENTATIONS_UPDATE="1",
        TOKENIZERS_PARALLELISM="false",
        MPLCONFIGDIR=str(job / "mpl_cache"),
    )
    children = []
    try:
        with (job / "server.log").open("a") as server_log, (job / "eval.log").open("a") as eval_log:
            server = subprocess.Popen(
                server_cmd, cwd=REPO, env=env, stdout=server_log, stderr=subprocess.STDOUT, start_new_session=True
            )
            children.append(server)
            info = wait_for_server(server, config, server_id, config.policy_dir / f"checkpoint-{step}")
            atomic_json(job / "server_info.json", info)
            worker = subprocess.Popen(
                eval_cmd, cwd=REPO, env=env, stdout=eval_log, stderr=subprocess.STDOUT, start_new_session=True
            )
            children.append(worker)
            while worker.poll() is None:
                if server.poll() is not None:
                    raise RuntimeError("Policy server died during evaluation; see server.log")
                time.sleep(0.5)
            if worker.returncode or not completed_result(config, step):
                raise RuntimeError(f"Evaluation failed for checkpoint-{step}; see {job / 'eval.log'}")
    finally:
        stop_processes(children)


def watch(config):
    if config.dry_run:
        return {
            "protocol": experiment_identity(config),
            "checkpoints": [
                {
                    "step": step,
                    "ready": checkpoint_ready(config.policy_dir / f"checkpoint-{step}", step),
                    "commands": commands(config, step, f"dry_run_{step}"),
                }
                for step in config.steps
            ],
        }
    config.output_dir.mkdir(parents=True, exist_ok=True)
    with (config.output_dir / ".watch.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("Another watcher already owns this output directory") from error
        identity_path = config.output_dir / "watch_config.json"
        identity = experiment_identity(config)
        if identity_path.exists():
            if json.loads(identity_path.read_text()) != identity:
                raise ValueError("Watcher experiment changed; use a separate output directory")
        elif any(p.name != ".watch.lock" for p in config.output_dir.iterdir()):
            raise FileExistsError("Refusing to adopt an existing output directory")
        else:
            atomic_json(identity_path, identity)
        done = set()
        state = {"status": "waiting", "steps": list(config.steps), "completed_steps": [], "active_step": None}
        progress = config.output_dir / "progress.json"
        try:
            while True:
                for step in config.steps:
                    if step in done or not checkpoint_ready(config.policy_dir / f"checkpoint-{step}", step):
                        continue
                    job = config.output_dir / f"checkpoint-{step}"
                    job.mkdir(exist_ok=True)
                    path = job / "job.json"
                    identity = job_identity(config, step)
                    if not path.exists() and any(job.iterdir()):
                        raise FileExistsError(f"Refusing to adopt an existing checkpoint output: {job}")
                    if path.exists() and json.loads(path.read_text()) != identity:
                        raise ValueError(f"checkpoint-{step} sources changed; refusing to reuse results")
                    atomic_json(path, identity)
                    if not completed_result(config, step):
                        state.update(status="evaluating", active_step=step)
                        atomic_json(progress, state)
                        print(f"Evaluating checkpoint-{step}; logs: {job}", flush=True)
                        run_checkpoint(config, step)
                    done.add(step)
                    state.update(completed_steps=sorted(done), active_step=None)
                    print(f"Completed checkpoint-{step}", flush=True)
                remaining = sorted(set(config.steps) - done)
                state.update(status="waiting" if remaining else "completed", waiting_steps=remaining)
                atomic_json(progress, state)
                if not remaining or config.once:
                    return state
                print(f"Waiting for checkpoints: {remaining}", flush=True)
                time.sleep(config.poll_seconds)
        except BaseException as error:
            state.update(
                status="interrupted" if isinstance(error, (KeyboardInterrupt, SystemExit)) else "failed",
                error=f"{type(error).__name__}: {error}",
            )
            atomic_json(progress, state)
            raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("policy_dir", "retriever_path", "output_dir"):
        parser.add_argument("--" + name.replace("_", "-"), type=Path, required=True)
    for name in ("raw_root", "audit", "mujoco_overlay"):
        parser.add_argument("--" + name.replace("_", "-"), type=Path, default=getattr(WatchConfig, name))
    parser.add_argument("--steps", type=int, nargs="+", default=WatchConfig.steps)
    parser.add_argument("--fold", choices=("A", "B"), default="A")
    parser.add_argument("--port", type=int, default=WatchConfig.port)
    for name in ("poll_seconds", "startup_timeout", "gpu_memory_fraction"):
        parser.add_argument("--" + name.replace("_", "-"), type=float, default=getattr(WatchConfig, name))
    for name in ("once", "dry_run", "smoke"):
        parser.add_argument("--" + name.replace("_", "-"), action="store_true")
    values = vars(parser.parse_args(argv))
    for name in ("policy_dir", "retriever_path", "output_dir", "raw_root", "audit", "mujoco_overlay"):
        values[name] = values[name].expanduser().resolve()
    values["steps"] = tuple(sorted(set(values["steps"])))
    config = WatchConfig(**values)
    if (
        not config.steps
        or min(config.steps) < 1
        or not 1 <= config.port <= 65535
        or any(
            not math.isfinite(v) or v <= 0
            for v in (config.poll_seconds, config.startup_timeout, config.gpu_memory_fraction)
        )
        or config.gpu_memory_fraction > 1
    ):
        parser.error("Use positive steps/timeouts, a valid port, and GPU fraction in (0,1]")
    if not config.retriever_path.is_dir() or not config.raw_root.is_dir() or not config.audit.is_file():
        parser.error("Retriever, Raw data and source audit must exist")
    if not config.mujoco_overlay.is_dir():
        parser.error("MuJoCo 3.2.2 overlay must exist")
    if config.output_dir == config.policy_dir or config.output_dir.is_relative_to(config.raw_root):
        parser.error("Use a separate output directory outside Raw data")

    def interrupted(signum, frame):
        raise KeyboardInterrupt(f"Received signal {signum}")

    signal.signal(signal.SIGTERM, interrupted)
    print(json.dumps(watch(config), indent=2))


if __name__ == "__main__":
    main()
