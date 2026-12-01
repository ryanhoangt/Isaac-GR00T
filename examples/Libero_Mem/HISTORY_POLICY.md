# Naive history policy training and evaluation

For the alternative memory-as-modulator policy using the same history data,
retriever/banks and loss, see [history modulation](HISTORY_MODULATION.md).

Unit 4 connects [FrameSamp history](HISTORY_DATA.md), the frozen
[history retriever](HISTORY_RETRIEVER.md) and
[history-key demonstration banks](HISTORY_BANKS.md) to policy training.
The existing RA-VLA loop, original loss, primary-epoch BC sampler, normalization,
checkpointing and W&B offline logging are reused.

## Action context

Current two-camera images and the instruction follow the existing frozen Eagle
backbone and trainable VL context processing. `FrameSampContext` separately
projects cached history images and temporal/spatial position features to the
DiT's cross-attention width (2048 for N1.5), applies LayerNorm and a learned
history-type vector, and concatenates the history tokens to the query context.

Concatenation happens **after** the existing VL self-attention and before the
DiT's cross-attention. History therefore does not run through the frozen language
model or add a separate history transformer. Padding is masked in every DiT
context, and padded image/position values are sanitized before projection.
The shared module is `gr00t/model/history_context.py`.

Both training and `get_action` use this same context path. The current state
still enters the original state encoder. Historical states/actions are not
history inputs. The observed prefix includes the current frame, retaining the
baseline convention. Current tokens are preserved when history is appended.

The frozen history retriever uses each query's prefix to select from the new
banks. Retrieved policy context/action chunks remain the cached payload from
the existing bank recipe; candidate prefixes are represented in the retrieval
keys. History appended to the action head is the **query** history.

Training updates the action head and its new history projection/position/norm
parameters. The vision/language backbone and retriever remain frozen. The
original flow-matching BC and RA-VLA margin loss are unchanged, including their
normalization, padding mask, margin and lambda settings. This is the naive
concatenation baseline; proposed hard negatives, dual adherence losses and
history modulation remain later method work.

## Data, checkpoints and compatibility

The trainer uses `LiberoMemMemoryDataset` for all five training sources. It
reads the complete FrameSamp configuration from the frozen retriever and reuses
the same full training feature caches. No new extraction is required. Source
bindings, cache manifests, encoder signatures and training-bank provenance are
validated, including agreement with the policy's frozen vision weights.

History is inferred from the selected retriever checkpoint. The fold launcher
passes its five cache paths explicitly. Current-only retrievers/checkpoints
retain the original path without added history weights. History checkpoints
require matching history inputs, a matching retriever and padding-aware
attention; incompatible or current-only banks/caches are rejected.

The model checkpoint stores `ravla_history_config` and the projection weights;
loading it reconstructs the history module. Optimizer/RNG checkpoints also
bind the complete history spec and cache paths. Resume retains the original
batch size, sampling, loss settings and total scheduler horizon. The GPU memory
fraction can change with the available allocation.

## Full fold-A training

Both full banks have already been built. A two-step batch-32 smoke with the full
6,245-candidate training bank measured **52.90 GiB allocated / 55.18 GiB reserved**
on H100. Use an allocation with enough free GPU memory for the full
recipe below.
Replace the allocation variable before running:

```bash
cd /mnt/data/vhoangth2/repos/Isaac-GR00T-RA-VLA
export PYTHONPATH="$PWD"
NAIVE_GPU_JOB_ID=YOUR_NEW_ALLOCATION_ID
GR00T_PY=/home/vhoangth2/miniconda3/envs/gr00t/bin/python
AUX_ROOT=/mnt/data/vhoangth2/repos/Isaac-GR00T/demo_data/libero_loso_clean
RETRIEVER=outputs/retriever/libero_mem_history_fold_a_s42
POLICY=outputs/ravla/libero_mem_history_fold_a_s42

srun --jobid="$NAIVE_GPU_JOB_ID" --overlap --ntasks=1 --cpus-per-task=4 --mem=48G \
  env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
      USE_TF=0 USE_FLAX=0 HF_HUB_OFFLINE=1 NO_ALBUMENTATIONS_UPDATE=1 \
      TOKENIZERS_PARALLELISM=false \
  "$GR00T_PY" -u -m examples.Libero_Mem.policy_training \
    --fold A --retriever-path "$RETRIEVER" \
    --auxiliary-root "$AUX_ROOT" --output-dir "$POLICY" \
    --max-steps 40000 --save-steps 10000 --batch-size 32 \
    --num-workers 2 --seed 42 --k 1 --margin 0.01 --lambda 0.1 \
    --wandb-mode offline
```

Append `--dry-run` for metadata-only validation without loading models or
creating the policy output directory. The full recipe was validated locally.
The mixture stays 50% LIBERO-Mem / 50% auxiliary LIBERO: primary frames are
visited once per shuffled primary epoch; auxiliary sampling is unchanged.
The policy starts from the same pretrained N1.5 base as the original RA-VLA
baseline, with fresh retrieval-action and history projection weights.

The launcher writes `policy.log`, `policy_protocol.json`, resolved
`training_config.json`, `history_training.json`, `memory_validation.json`,
`first_batch.json`, `metrics.jsonl`, W&B offline files and complete
`checkpoint-10000/20000/30000/40000` directories. Use `tail -f "$POLICY/policy.log"`
from another terminal. The first-batch record includes history shapes and valid
token counts. `completed.json` records history-weight updates and frozen-module
checks alongside measured peak allocated/reserved CUDA memory.

To resume, rerun the same recipe with
`--resume-from-checkpoint "$POLICY/checkpoint-10000"` (or another complete
checkpoint). Keep `--max-steps 40000`; this is the total budget, not additional
steps. The full training run has not been started by the implementation smoke.

## Validation on allocation 67919

The real GPU smoke used batch **2**, all five source bindings, two spawned
workers, and the explicitly capped 45-bank / 270-candidate training artifact.
It ran two optimizer steps and published complete checkpoints at steps 1/2.
Both the original retrieval-action encoder and history image projection updated;
the backbone and retriever stayed frozen with no gradients. History inputs had
shapes `[2,512,2048]` and `[2,512,768]`. Peak allocated CUDA memory was **14.11 GiB**
(reserved 14.81 GiB). These are small-batch/capped-bank measurements, not full
batch-32 memory estimates.

Resuming checkpoint 1 into a separate output reproduced step 2's loss, learning
rate and logged gradient norm exactly. GPU/BF16 checkpoint weights were
numerically close but not bitwise identical: largest observed tensor-value
difference was `2.44e-4`. Exact GPU training continuation is not guaranteed.
CPU optimizer/RNG resume regression tests remain exact.

Standalone model inference checks include a short 16-token prefix and a full
512-token prefix, finite action output, checkpoint reload, masked NaN padding,
and history ablation with retrieved context/actions held fixed. This verifies
that the action head uses history independently of retrieval selection.
It is not a simulator or success-rate evaluation. Detailed evidence is in
`outputs/libero_mem_history_policy_unit4/validation.json`.

CPU regressions cover history projection gradients, cache detachment,
padding invariance, inference sensitivity, strict reload, legacy checkpoints,
cache/bank provenance and the original BC sampler/checkpoint contracts.
The combined suite passed 207 tests; one pre-existing Streamlit UI case was
skipped because its optional dependency is absent in the training environment.

## Online history serving and evaluation (unit 5)

The existing ZeroMQ server detects `ravla_history_config` in the policy
checkpoint and constructs `HistoryVLAPolicy`, reusing `VLAPolicy`, the shared
`OnlineFrameMemory` and `FrozenMemoryVisionEncoder`. No new feature extraction
job or training is needed. The live frozen vision/connector signature must match
the training and support-key caches; storage dtype and FrameSamp geometry must
also match. Current-only checkpoints keep the stateless serving path.

Each episode starts with `reset_episode` and a fresh client-generated episode
ID. Every inference sends only previously unsent canonical front-view RGB
frames, a contiguous start index and the current observation. The last new frame
must equal the current front image. History includes the current frame, encodes
each observed frame with batch size one, and uniformly samples the complete
observed prefix using the training configuration. The resulting image/position
tokens and mask enter both the frozen query retriever and the policy action head.
Language, current two-camera observations and physical state retain the existing
adapter path. Support prefixes are already represented in the bank keys.

The LIBERO-Mem client records frames even while executing queued actions, so
`--n-action-steps 4` retains all intermediate observations before the next
inference. Frames collected after the final inference of an episode need not be
encoded: no later prediction consumes them. The default remains reactive
`--n-action-steps 1`. Episode IDs/offsets reject duplicates, gaps and stale clients;
an inference/transport failure requires explicit reset rather than automatic
retry. The server supports **one active episode at a time**; use a separate
server/port per concurrent rollout worker. The buffer limit is 4,096 observed
frames, while policy input stays capped at 512 history tokens.

Serving checks policy/retriever history specs, support-key provenance and source
cache manifests; keep the referenced manifests available at their recorded
paths. Runtime history settings and controller implementation contribute to the
server source fingerprint. Evaluation records this provenance and uses
`libero_mem_ravla_history_policy_v1` for history checkpoints. Completed episodes
are skipped by `--resume`; an interrupted episode restarts with a new empty
history and archives the partial trajectory log. Changing the checkpoint/bank
or history implementation requires a new evaluation output directory.

### Commands

Initialize these variables in both terminals. Choose a **published, complete**
checkpoint; training saves its first full-run checkpoint at step 10,000.

```bash
cd /mnt/data/vhoangth2/repos/Isaac-GR00T-RA-VLA
HISTORY_GPU_JOB_ID=67919
GR00T_PY=/home/vhoangth2/miniconda3/envs/gr00t/bin/python
RETRIEVER=outputs/retriever/libero_mem_history_fold_a_s42
CHECKPOINT=outputs/ravla/libero_mem_history_fold_a_s42/checkpoint-10000
SOURCE_AUDIT=/mnt/data/vhoangth2/repos/Isaac-GR00T/outputs/libero_mem_source_audit_unit1_verified.json
RAW_ROOT=/mnt/data/vhoangth2/datasets/LIBERO-Mem-Raw
MUJOCO322=/mnt/data/vhoangth2/repos/Isaac-GR00T/outputs/libero_mem_mujoco322
EVAL_OUTPUT=outputs/libero_mem_naive_history_fold_a_ckpt10000_unseen_eval_s0
```

Start the server in terminal 1. It uses the full held-out support bank, not the
training bank. Adjust the allocation/port/VRAM cap for available resources.

```bash
srun --jobid="$HISTORY_GPU_JOB_ID" --overlap --ntasks=1 --cpus-per-task=3 --mem=48G \
  --chdir="$PWD" \
  env PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 \
      OPENBLAS_NUM_THREADS=1 USE_TF=0 USE_FLAX=0 HF_HUB_OFFLINE=1 \
      NO_ALBUMENTATIONS_UPDATE=1 TOKENIZERS_PARALLELISM=false \
  "$GR00T_PY" -u -m scripts.rag.4_serve_ravla \
    --checkpoint-path "$CHECKPOINT" --retriever-path "$RETRIEVER" \
    --memory-name libero_mem_support --libero-mem-fold A \
    --source-audit "$SOURCE_AUDIT" --support-demos-per-task 3 \
    --k 1 --denoising-steps 4 --seed 0 --host 127.0.0.1 --port 8097 \
    --server-id naive_history_a_10000 --gpu-memory-fraction .22
```

After the ready message, run terminal 2 on the same allocated node. The command
evaluates all five held-out tasks, 20 unseen Raw initial states per task, with
the existing benchmark action budgets. For a short smoke use a fresh output,
`--num-episodes 1 --max-steps 40`; these truncated runs are not benchmark SR.

```bash
srun --jobid="$HISTORY_GPU_JOB_ID" --overlap --ntasks=1 --cpus-per-task=2 --mem=24G \
  --chdir="$PWD" \
  env PYTHONPATH="$PWD:$MUJOCO322" PYTHONDONTWRITEBYTECODE=1 \
      OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 USE_TF=0 USE_FLAX=0 \
      HF_HUB_OFFLINE=1 NO_ALBUMENTATIONS_UPDATE=1 TOKENIZERS_PARALLELISM=false \
  "$GR00T_PY" -u scripts/eval_libero_mem.py \
    --backend ravla --server-url tcp://127.0.0.1:8097 \
    --checkpoint-path "$CHECKPOINT" --retriever-path "$RETRIEVER" \
    --raw-root "$RAW_ROOT" --audit "$SOURCE_AUDIT" \
    --output-dir "$EVAL_OUTPUT" --training-fold A --task-group held-out \
    --selection unseen --num-episodes 20 --n-action-steps 1 \
    --support-demos-per-task 3 --k 1 --denoising-steps 4 \
    --seed 0 --renderer osmesa --save-videos --policy-label naive_history_fold_a_ckpt10000
```

Append `--dry-run` for source/provenance planning without simulator or model
inference. Append `--resume` to continue the exact same evaluation. The RPC
`history_status` endpoint exposes observed-frame/request counts for diagnostics.

### Unit-5 validation

The real-model smoke uses the existing two-step, full-batch unit-4 checkpoint
and the full five-bank / 1,341-candidate held-out support artifact. It checks
prefixes through frame 127, exact online/offline sampling positions and masks,
the history inputs received by both branches, direct-vs-online action equality,
and reset isolation for repeated instructions. Online batch-one image features
are compared numerically with the offline batch-16 feature cache; BF16 batch
layout differences remain expected and do not imply a different sampler.
Detailed reports and truncated rollout results live under
`outputs/libero_mem_history_eval_unit5/`. These tests establish pipeline behavior,
not task success of a trained full-run policy.

On allocation 67919, the unit passed 68 CPU/ZeroMQ regression tests. Eleven
real-model prefix checks through frame 127 produced bitwise-equal physical
actions between online control and direct inference using the same live prefix;
both retriever and policy received exactly the expected history fields. Positions
and masks matched offline sampling exactly. Live batch-one vs cached batch-16
image-feature relative L2 differences were 0.90--1.26%. Five real MuJoCo rollouts
completed 40 reactive steps each (200 total). An additional interrupted two-task,
eight-step/chunk-four run verified archive/restart, completed-episode preservation
and idempotent completed resume. Peak CUDA memory over these tests was
**9.71 GiB allocated / 9.92 GiB reserved**, including the full support bank.
See `validation.json`, `resume_validation.json`, `summary.json` and
`rollouts/summary.json` beneath that output directory.
