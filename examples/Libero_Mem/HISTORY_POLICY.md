# Naive history policy training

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

Both full banks have already been built. Use a free GPU allocation for the full
recipe below. Batch 32 with the full 6,245-candidate bank has **not yet been
profiled**; the current allocation is shared with other training/evaluation.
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

Unit 5 will connect online frame accumulation/reset, the shared frozen vision
encoder and the history-aware policy to serving/evaluation. Existing current-only
RA-VLA servers/evaluation retain their original behavior.
