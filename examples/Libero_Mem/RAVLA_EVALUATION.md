# LIBERO-Mem RA-VLA serving and evaluation

Adaptation unit 4 connects the existing ZeroMQ RA-VLA server to the shared
LIBERO-Mem evaluator. Observation/action conversion, action queues, compiled-XML
reset, sequence-aware success accounting and grouped metrics reuse the existing
LIBERO-Mem/LIBERO helpers. The HTTP backend remains the evaluator default.

History fusion (`concat`, `modulation`, or `staged`) is reconstructed from the
checkpoint; no new serving/evaluation flag is needed. Staged checkpoints keep
the same history retriever/support bank and online FrameSamp buffer as concat,
but route current+history to the first four cross-attention blocks and
current+retrieved context to the last four. Their history RPC contract binds
this routing, so output directories/resume signatures remain specific to the
trained policy mode. Use separate evaluation directories for each checkpoint.

## Automatic checkpoint evaluation

Run the watcher inside a GPU allocation alongside training. It waits for fully
published checkpoints, starts the matching policy server, verifies its identity,
runs the existing evaluator, then stops only its own child processes. One
checkpoint is evaluated at a time, in ascending order among available targets.
Defaults match the full protocol: fold A held-out tasks 2/4/6/8/10, 20 unseen
Raw trials per task, seed 0, support budget 3, top-k 1, four denoising steps,
execute 16 actions, benchmark action budgets, no guidance, and saved videos.

```bash
cd /mnt/data/vhoangth2/repos/Isaac-GR00T-RA-VLA
srun --jobid=70972 --overlap --ntasks=1 --cpus-per-task=3 --mem=24G \
  env PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  /home/vhoangth2/miniconda3/envs/gr00t/bin/python -u -m examples.Libero_Mem.watch_checkpoints \
    --policy-dir outputs/ravla/libero_mem_staged_history_gr00t_gaussian_init_fold_a_s42 \
    --retriever-path outputs/retriever/libero_mem_history_fold_a_s42 \
    --output-dir outputs/libero_mem_staged_history_auto_eval_s0 \
    --steps 5000 10000 15000 20000 --port 8136
```

The watcher polls every 30 seconds and exits after all requested checkpoints
have completed. `progress.json` records waiting/completed steps and errors.
Each `checkpoint-N/` contains `server.log`, `eval.log`, `commands.json` and
`rollouts/summary.json` plus videos. A directory lock prevents duplicate
watchers. Existing completed results are preserved; interrupted rollouts use
the evaluator's `--resume` and its normal source/protocol checks. Errors stop
the watcher; inspect the logs, then rerun the same command to continue. Ctrl-C
or SIGTERM cleans up the owned server/evaluator; it does not stop training.

Use a distinct output directory per policy/retriever/protocol. Checkpoint and
retriever source stamps are checked before reusing a job. `--dry-run` prints
commands/readiness without launching processes or writing outputs. `--once`
processes currently available targets and exits. The separate `--smoke` option
uses one trial per held-out task with a 33-action cap, for plumbing tests only;
it must use a separate output directory and is not a benchmark result.

## Offline contextual sensitivity

`python -m examples.Libero_Mem.context_sensitivity` measures RA-VLA Eq. 8:
the per-query action-chunk L2/Frobenius difference after replacing retrieved
context, divided by the original predicted chunk's norm, then averaged over
queries. Reference: <https://arxiv.org/html/2608.25585v2#S5.SS3>.
This measures dependence on context, not whether the changed action is better.

The audit reuses the original retrieval-audit cohort and feature cache read-only:
25 held-out Full demonstrations with support identities/initial states excluded.
It samples 40 distinct evenly spaced complete-chunk timesteps per demo (1,000
queries, 200 per task). These are teacher-forced expert states, not Raw rollout
states. Progress annotations are not fed to the policy or used to pick frames.
The paper does not fully specify the random-context pool, action units or
coupling of stochastic inference; these are explicit choices in this adaptation:

- `other_task`: choose a different task uniformly, then a random support row.
- `same_task`: a random row of the same support bank, excluding retrieved rows.
  This control is not guaranteed to be behaviorally irrelevant.
- Keep current observation, instruction, proprioception and history fixed.
  Replace retrieved features and action chunk together; recompute similarity
  for the replacement when raw-sim guidance is active. Keep Gaussian noise
  identical in paired predictions.
- `total` includes changes to retrieved initialization/guidance. `fixed_source`
  also holds the original source action and guidance starting time fixed, to
  isolate conditioning from direct action-prior injection. For unguided
  Gaussian policies these two interventions are identical by construction.
- Main scores use the 7 valid normalized action dimensions, all 16 steps,
  excluding padding. Also report physical action units before gripper
  binarization (with continuous `1-2*g` gripper conversion). Report difference
  and reference norms, p95, and denominator-clamp counts (`epsilon=1e-8`), since
  relative scores can be inflated by near-zero original action norms.

Example, from this checkout inside a GPU allocation:

```bash
python -m examples.Libero_Mem.context_sensitivity \
  --checkpoint-path outputs/ravla/libero_mem_gr00t_gaussian_init_fold_a_s42/checkpoint-10000 \
  --retriever-path outputs/retriever/libero_mem_fold_a_s42 \
  --reference-audit outputs/libero_mem_retrieval_audit_fold_a_s42 \
  --source-audit /mnt/data/vhoangth2/repos/Isaac-GR00T/outputs/libero_mem_source_audit_unit1_verified.json \
  --output-dir outputs/context_sensitivity/gaussian_10k \
  --seed 0 --gpu-memory-fraction .35
```

Use `--prior-guidance fixed|raw_sim --prior-strength .5` for inference ablations.
`--max-queries 15` selects a balanced smoke subset and is marked as such.
`--resume` requires the same query plan, source/weight stamps and implementation;
completed demo records are reused. `--dry-run` writes only the provenance plan.
All weights are frozen, and results live outside the source checkpoints/banks.

## Policy memory placement

Serving automatically keeps the bank's source images on CPU and retrieves only
the cached features/actions needed by the policy. Keys, features, actions and
masks remain on the policy device; candidate ranking, dtypes and predictions
are unchanged. Existing banks/checkpoints need no conversion. For the fold-A
evaluation support bank this removes about 1.50 GiB of GPU-resident images.
The process VRAM cap still needs room for the model and inference activations.

## Inference-only action-prior guidance

Use a Gaussian-trained checkpoint (`ravla_flow_init=gaussian`). Policy/retriever
weights stay frozen and the existing support bank is reused. The sampler starts
at `x_tau=(1-tau)*epsilon + tau*a_ret`, then integrates from `tau` to 1. Four
denoising steps remain four model evaluations, with step size `(1-tau)/4` and
matching timestep embeddings. Time 0 is noise; time 1 is the target action.

| Mode | Starting time tau |
| --- | --- |
| `none` | 0; existing Gaussian baseline |
| `fixed` | `prior_strength` |
| `raw_sim` | `prior_strength * clip((s-low)/(high-low), 0, 1)` |

Defaults: strength 0.5, low 0 and high 1. Thus raw-sim gating uses
`tau=0.5*clip(s,0,1)` without fitting confidence. At `k=1`, `s` is the raw cosine
of the selected top-1 candidate, computed and retained in FP32 rather than BF16.
Candidate ranking is unchanged. For larger k, both prior actions and selected
similarities are averaged. Strength is in `[0,1)`; zero strength recovers Gaussian
sampling while retaining retrieved context. Retrieved-init checkpoints are rejected.

Run this setup in **both** server and evaluator terminals:

~~~bash
cd /mnt/data/vhoangth2/repos/Isaac-GR00T-RA-VLA
export PYTHONPATH="$PWD:/mnt/data/vhoangth2/repos/Isaac-GR00T/outputs/libero_mem_mujoco322"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 USE_TF=0 USE_FLAX=0 HF_HUB_OFFLINE=1
export NO_ALBUMENTATIONS_UPDATE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
PY=/home/vhoangth2/miniconda3/envs/gr00t/bin/python
BASE=/mnt/data/vhoangth2/repos/Isaac-GR00T
ALLOC=68690
POLICY=outputs/ravla/libero_mem_gr00t_gaussian_init_fold_a_s42
RETRIEVER=outputs/retriever/libero_mem_fold_a_s42
STEP=10000
STRENGTH=0.5
~~~

Choose the same profile in both terminals. Fixed guidance:

~~~bash
MODE=fixed
PORT=8125
~~~

Raw-sim guidance:

~~~bash
MODE=raw_sim
PORT=8126
~~~

Server terminal:

~~~bash
srun --jobid="$ALLOC" --overlap --ntasks=1 --cpus-per-task=3 --mem=32G \
  "$PY" -u -m scripts.rag.4_serve_ravla \
    --checkpoint-path "$POLICY/checkpoint-$STEP" --retriever-path "$RETRIEVER" \
    --memory-name libero_mem_support --libero-mem-fold A \
    --source-audit "$BASE/outputs/libero_mem_source_audit_unit1_verified.json" \
    --support-demos-per-task 3 --k 1 --denoising-steps 4 --seed 0 \
    --prior-guidance "$MODE" --prior-strength "$STRENGTH" \
    --host 127.0.0.1 --port "$PORT" --gpu-memory-fraction .18
~~~

Evaluator terminal, after server startup:

~~~bash
srun --jobid="$ALLOC" --overlap --ntasks=1 --cpus-per-task=2 --mem=12G \
  "$PY" -u scripts/eval_libero_mem.py \
    --backend ravla --server-url "tcp://127.0.0.1:$PORT" \
    --checkpoint-path "$POLICY/checkpoint-$STEP" --retriever-path "$RETRIEVER" \
    --raw-root /mnt/data/vhoangth2/datasets/LIBERO-Mem-Raw \
    --audit "$BASE/outputs/libero_mem_source_audit_unit1_verified.json" \
    --output-dir "outputs/libero_mem_ravla_gaussian_${MODE}_strength${STRENGTH}_fold_a_ckpt${STEP}_exec16_unseen_eval_s0" \
    --training-fold A --task-group held-out --selection unseen --num-episodes 20 \
    --n-action-steps 16 --support-demos-per-task 3 --k 1 --denoising-steps 4 \
    --prior-guidance "$MODE" --prior-strength "$STRENGTH" \
    --seed 0 --renderer osmesa --save-videos \
    --policy-label "ravla_gaussian_${MODE}_strength${STRENGTH}_fold_a_ckpt${STEP}_exec16"
~~~

Run modes sequentially while sharing the GPU with training; stop the first server
before starting the other. Each mode has a separate output directory. `--resume`
requires identical checkpoint/mode/strength/bounds. Optional `--prior-sim-low` /
`--prior-sim-high` must match on both sides. The sampler implementation and mode
are bound into the server/eval contract and source fingerprint; existing `none`
evaluations retain their resume signatures.

`summary.json` records the spec and latest per-server cumulative telemetry under
`policy_server.prior_guidance_status`: similarity and starting-time mean/std/min/max,
request counts and last-batch values. Counters cover requests since server startup,
including earlier use; they reset on server restart. Inspect score variation before
introducing tighter bounds, and choose bounds using training-fold validation queries.

Confidence zero removes the action prior only. Retrieved context remains, so the
fallback is Gaussian-init RA-VLA, not vanilla GR00T.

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

## Execute complete 16-action chunks

The existing evaluator supports the original RA-VLA controller's full-chunk
execution through **--n-action-steps 16**. The server still predicts horizon 16
with four denoising steps; the client executes the entire chunk before making
another request. This is separate from the number of denoising steps.
No model changes, rekeying or new launcher are required.

For history checkpoints, every intermediate observation is retained while the
action queue runs. Requests contain the causal prefixes through frames
0, 16, 32, ...; the two streams receive the same history. An episode can stop
partway through its last chunk, and unused actions are discarded at reset.

The examples below compare the **20k** current-only RA-VLA, naive history and
proposed VTA+modulation policies. In **both terminals**, change to the RA-VLA
repository and choose exactly one of these configurations:

~~~bash
cd /mnt/data/vhoangth2/repos/Isaac-GR00T-RA-VLA

# Current-only RA-VLA:
POLICY_RUN=libero_mem_fold_a_s42
RETRIEVER_RUN=libero_mem_fold_a_s42
TAG=ravla
PORT=8120

# Or naive history:
# POLICY_RUN=libero_mem_history_fold_a_s42
# RETRIEVER_RUN=libero_mem_history_fold_a_s42
# TAG=naive_history
# PORT=8121

# Or proposed VTA + modulation:
# POLICY_RUN=libero_mem_hn_vta_modulation_fold_a_s42
# RETRIEVER_RUN=libero_mem_hn_vta_fold_a_s42
# TAG=hn_vta_modulation
# PORT=8122

STEP=20000
CHECKPOINT="outputs/ravla/$POLICY_RUN/checkpoint-$STEP"
RETRIEVER="outputs/retriever/$RETRIEVER_RUN"
EVAL_OUTPUT="outputs/libero_mem_${TAG}_fold_a_ckpt${STEP}_exec16_unseen_eval_s0"
~~~

Terminal 1 starts the matching server. All three use their own complete
libero_mem_support bank; history fusion is read from the checkpoint.

~~~bash
srun --jobid=68509 --overlap --ntasks=1 --cpus-per-task=3 --mem=48G \
  --chdir="$PWD" \
  env PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 \
      OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 USE_TF=0 USE_FLAX=0 \
      HF_HUB_OFFLINE=1 NO_ALBUMENTATIONS_UPDATE=1 TOKENIZERS_PARALLELISM=false \
  /home/vhoangth2/miniconda3/envs/gr00t/bin/python -u \
    -m scripts.rag.4_serve_ravla \
    --checkpoint-path "$CHECKPOINT" --retriever-path "$RETRIEVER" \
    --memory-name libero_mem_support --libero-mem-fold A \
    --source-audit /mnt/data/vhoangth2/repos/Isaac-GR00T/outputs/libero_mem_source_audit_unit1_verified.json \
    --support-demos-per-task 3 --k 1 --denoising-steps 4 --seed 0 \
    --host 127.0.0.1 --port "$PORT" --server-id "${TAG}_a_${STEP}_exec16" \
    --gpu-memory-fraction .22
~~~

After the ready message, terminal 2 runs the evaluator on the same allocation:

~~~bash
srun --jobid=68509 --overlap --ntasks=1 --cpus-per-task=2 --mem=12G \
  --chdir="$PWD" \
  env PYTHONPATH="$PWD:/mnt/data/vhoangth2/repos/Isaac-GR00T/outputs/libero_mem_mujoco322" \
      PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
      USE_TF=0 USE_FLAX=0 HF_HUB_OFFLINE=1 \
      NO_ALBUMENTATIONS_UPDATE=1 TOKENIZERS_PARALLELISM=false \
  /home/vhoangth2/miniconda3/envs/gr00t/bin/python -u scripts/eval_libero_mem.py \
    --backend ravla --server-url "tcp://127.0.0.1:$PORT" \
    --checkpoint-path "$CHECKPOINT" --retriever-path "$RETRIEVER" \
    --raw-root /mnt/data/vhoangth2/datasets/LIBERO-Mem-Raw \
    --audit /mnt/data/vhoangth2/repos/Isaac-GR00T/outputs/libero_mem_source_audit_unit1_verified.json \
    --output-dir "$EVAL_OUTPUT" --training-fold A --task-group held-out \
    --selection unseen --num-episodes 20 --n-action-steps 16 \
    --support-demos-per-task 3 --k 1 --denoising-steps 4 \
    --seed 0 --renderer osmesa --save-videos \
    --policy-label "${TAG}_fold_a_ckpt${STEP}_exec16"
~~~

These commands preserve the 100-episode unseen Raw cohort, action budgets and
scoring used by the execute-one runs. Only the number of actions executed per
request changes. Use the new _exec16_ output directories. Append **--resume**
only when continuing the same execute-16 evaluation; an execute-one directory
cannot be reused. The GPU cap is a fraction of the visible GPU per server,
not a reservation; running the three configurations sequentially avoids
holding three policy servers unnecessarily.

CPU regression coverage checks full action order, a 33-action budget ending
after one action from the third chunk, fresh queues on episode reset, and
online/offline history parity for chunk sizes 1/3/16. GPU validation artifacts
for all three real 20k checkpoints are under
outputs/libero_mem_chunk16_validation_20261202/: short 33-action rollouts on
all five tasks plus a complete T6 episode per checkpoint, with captured returned
chunks checked against every executed action.

Validation on allocation 68509 passed 61 CPU/ZeroMQ regression tests and all
three real-model simulator checks: 18 episodes, 2,445 executed actions and
168 policy requests. Returned chunks matched executed actions exactly, and
history prefixes matched every observed frame through the final request.
These bounded checks validate the controller, not benchmark success rates.
