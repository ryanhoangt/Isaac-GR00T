# LIBERO-Mem RA-VLA serving and evaluation

Adaptation unit 4 connects the existing ZeroMQ RA-VLA server to the shared
LIBERO-Mem evaluator. Observation/action conversion, action queues, compiled-XML
reset, sequence-aware success accounting and grouped metrics reuse the existing
LIBERO-Mem/LIBERO helpers. The HTTP backend remains the evaluator default.

## Inputs and evaluation protocol

For a fold-A policy, evaluation uses T2/4/6/8/10 and the last twenty audited Raw
initial states per task. Fold B reverses the direction. Each held-out task has
three Full support demonstrations, encoded by the frozen retriever with its
saved training normalization. No held-out fitting or policy updates occur.

The support contract checks the policy/retriever training fold, current source
metadata, bank coverage, demo identities, normalization, retriever fingerprints
and source audit. Selected support initial states must belong to Full and be
absent from the task's unseen Raw tail. Training banks, capped smoke banks,
wrong support budgets and changed metadata are rejected before serving.

Evaluation additionally checks `server_info` against the declared local
checkpoint/support contract, exact task banks, action schema, K, denoising
steps and stable source fingerprint. Server identity is checked before each
episode. Instructions remain part of the model input; no canonical lookup key,
Raw action sequence or ground-truth phase is sent to the policy.

Defaults for comparison with the existing vanilla/memory baselines:

- 20 rollouts per task: 100 episodes in one held-out direction.
- `n_action_steps=1`: replan every environment action, prediction horizon 16.
- K=1, four denoising steps, evaluator seed 0, server seed 0.
- Benchmark action budget; execute the entire budget and score the complete
  ordered sequence/final goal without stopping at a transient early success.
- MuJoCo 3.2.2, the audited LIBERO-Mem fork, OSMesa rendering.

The query action budget matches the benchmark's maximum of its task horizon and
trimmed expert length plus twenty tail steps. Expert actions are used only to
derive this horizon; they never reach inference. This is the same accounting as
the existing baseline evaluator.

## Full support banks

Fold A's full support banks have already been built locally at
`outputs/retriever/libero_mem_fold_a_s42/libero_mem_support.pt` with the companion
`.json` manifest: 5 banks / 15 demonstrations / 1,341 candidates. They are
reusable across the policy's 10k/20k/30k/40k
checkpoints, since backbone/retriever/normalization stay fixed.

On a fresh run, build them once using the [support-memory command](RETRIEVAL.md).
Use the matching fold's retriever; do not substitute the training bank. Existing
support files are refused rather than overwritten.

## Start a server

Run the server and evaluator on the same compute node. The example uses
allocation `67919` and checkpoint 10k; replace the allocation when it expires
and select a fully published checkpoint.

```bash
cd /mnt/data/vhoangth2/repos/Isaac-GR00T-RA-VLA

srun --jobid=67919 --overlap --ntasks=1 --cpus-per-task=2 --mem=16G \
  env PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 \
      OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 USE_TF=0 USE_FLAX=0 \
      HF_HUB_OFFLINE=1 NO_ALBUMENTATIONS_UPDATE=1 \
  /home/vhoangth2/miniconda3/envs/gr00t/bin/python -u \
    -m scripts.rag.4_serve_ravla \
    --checkpoint-path outputs/ravla/libero_mem_fold_a_s42/checkpoint-10000 \
    --retriever-path outputs/retriever/libero_mem_fold_a_s42 \
    --memory-name libero_mem_support --libero-mem-fold A \
    --source-audit /mnt/data/vhoangth2/repos/Isaac-GR00T/outputs/libero_mem_source_audit_unit1_verified.json \
    --support-demos-per-task 3 --k 1 --denoising-steps 4 --seed 0 \
    --host 127.0.0.1 --port 8094 --server-id libero_mem_a_10000 \
    --gpu-memory-fraction 0.25
```

Wait for `Server is ready and listening on tcp://127.0.0.1:8094`.
The optional VRAM fraction caps this server at 25% of the visible GPU, useful
while sharing the H100 with training. The full-support smoke server used about
10 GiB; actual peak depends on the checkpoint, context and K. Remove or adjust
the fraction for a dedicated GPU if needed. Run one evaluator per server to
keep stochastic request ordering unambiguous.

## Evaluate checkpoint 10k

In a second terminal, from the same checkout:

```bash
cd /mnt/data/vhoangth2/repos/Isaac-GR00T-RA-VLA

srun --jobid=67919 --overlap --ntasks=1 --cpus-per-task=2 --mem=10G \
  env PYTHONPATH="$PWD:/mnt/data/vhoangth2/repos/Isaac-GR00T/outputs/libero_mem_mujoco322" \
      PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
      USE_TF=0 USE_FLAX=0 NO_ALBUMENTATIONS_UPDATE=1 \
  /home/vhoangth2/miniconda3/envs/gr00t/bin/python -u scripts/eval_libero_mem.py \
    --backend ravla --server-url tcp://127.0.0.1:8094 \
    --checkpoint-path outputs/ravla/libero_mem_fold_a_s42/checkpoint-10000 \
    --retriever-path outputs/retriever/libero_mem_fold_a_s42 \
    --raw-root /mnt/data/vhoangth2/datasets/LIBERO-Mem-Raw \
    --audit /mnt/data/vhoangth2/repos/Isaac-GR00T/outputs/libero_mem_source_audit_unit1_verified.json \
    --output-dir outputs/libero_mem_ravla_fold_a_ckpt10000_unseen_eval_s0 \
    --training-fold A --task-group held-out --selection unseen \
    --num-episodes 20 --n-action-steps 1 --support-demos-per-task 3 \
    --k 1 --denoising-steps 4 --seed 0 --renderer osmesa --save-videos \
    --policy-label ravla_fold_a_ckpt10000
```

Append `--dry-run` to validate local inputs/query selection without opening a
server connection, importing the simulator or creating output. The server must
use the same declared checkpoint, support count, K and denoising budget.

For 20k/30k/40k, stop/restart your dedicated server with the corresponding
checkpoint and server ID, and change the evaluator's checkpoint path, output
directory and policy label. The support bank stays the same. A separate output
directory is required for every checkpoint.

## Resume and outputs

To continue an interrupted evaluation, rerun its command with `--resume` and
the same output directory, query selection and policy settings. Completed
episodes are validated and skipped. The interrupted episode starts again from
its audited initial state; its incomplete JSONL is retained as
`T*_demo_*.partial_<N>.jsonl`. It does not resume inside an action chunk.

Changing scientific settings, query identities, checkpoint/support files or
server provenance is rejected. Server host/port and RPC timeout may change when
restarting the same model. Resuming a completed run is a no-op. The server's
sampling RNG is not restored/reseeded per episode, so resumed stochastic actions
are not guaranteed to match an uninterrupted run bit for bit.

The output contains per-episode action/sequence JSONL, optional videos, and
`summary.json` with success/subgoal metrics per task, category, memory type and
train/held-out group. It also records the evaluation fingerprint, simulator
versions, and `policy_server` provenance (checkpoint, full support banks,
normalization, K, denoising and source fingerprints).

A fold-A average covers only T2/4/6/8/10. The proposal's ten-task two-fold result
requires the reverse direction as well. Five-step smoke rollouts explicitly
set `truncated: true` and are not full benchmark results.

## Validation

Allocation `67919` ran a real ZeroMQ server with the unit-3 smoke policy and
full support banks from the completed 1,000-step retriever. Five short rollouts
covered all held-out tasks with physical 7D actions, horizon 16, one request per
environment action, videos and grouped summaries. A separate T2 rollout
executed all 285 benchmark actions with no truncation. A prepared interruption fixture retained
three completed episodes, reran the final two through the real server and
verified partial-log archival and completed-run no-op behavior. The private
server peaked at 9.69 GiB allocated CUDA memory and was shut down after testing.
Regression coverage passed 121 unique cases across the base and viewer
environments; lint passed. An additional test checks reconnecting after an
initial RPC timeout before any episode was completed.

These checks validate the pipeline, not the learned policy's success rate.
They leave the full 40k training job and its outputs untouched. Artifacts are
`outputs/libero_mem_ravla_unit4_{all_tasks_smoke,full_episode_smoke,resume_smoke}`
and `outputs/libero_mem_ravla_unit4_validation.json`.

Tests cover both support folds, source/normalization/budget mismatches, unseen
state exclusion, real CPU ZeroMQ transport, action mapping and queue resets,
non-retried failures, legacy RoboMME serving, sequence scoring and episode resume.
