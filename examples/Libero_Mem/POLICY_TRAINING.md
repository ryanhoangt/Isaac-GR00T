# LIBERO-Mem RA-VLA policy training

For RA-VLA ZeroMQ serving, audited held-out support banks and resumable
rollouts, see [RA-VLA evaluation](RAVLA_EVALUATION.md).

RA-VLA adaptation unit 3 reuses `scripts/rag/3_train_ravla.py`, the existing
GR00T BC sampler, the trained retriever and its demo banks. Unit 2's
[retriever/bank commands](RETRIEVAL.md) remain the prerequisite. This trains the
RA-VLA action policy; [ZeroMQ rollout/evaluation](RAVLA_EVALUATION.md) is unit 4.

## Recipe

- Training fold A uses T1/3/5/7/9 and all four auxiliary LIBERO suites. Fold B
  reverses the LIBERO-Mem tasks. A policy query retrieves only from that task's
  training bank. Held-out support banks are not read during policy training.
- Every batch contains equal primary and auxiliary frames. Each primary frame
  appears once per shuffled primary epoch; auxiliary frames remain sampled,
  with equal suite probability. The partial final batch is retained. This uses
  the baseline's `LeRobotMixtureDataset` / `BaseSampler` behavior, with a small
  policy adapter instead of the retriever's aligned-pair sampler.
- Sample-local augmentation RNG makes policy frames reproducible across worker
  prefetch and resume. It does not consume the model RNG in zero-worker mode.
- Training uses the saved retriever normalization, not newly fitted statistics.
  Bank source metadata, task coverage, retriever weights, normalization and fold
  must match. A held-out support bank cannot substitute for training banks.
- Retriever and GR00T backbone stay frozen. The existing RA-VLA action head and
  retrieval adapter train with the existing flow-matching and adherence losses
  (`margin=.01`, `lambda=.1`, `k=1`). This adds no proposed-method loss. Optional
  `--lambda 0` disables the existing RA-VLA adherence term.
- Attention padding masks are enabled for variable instruction/context lengths;
  the flag survives checkpoint reload. Actions still use the existing seven
  valid dimensions in the padded `[16,32]` action chunk.
- Defaults: batch 32, 40,000 optimizer steps, save every 10,000, seed 42,
  two spawned video workers, existing AdamW/cosine settings, W&B offline.
  Fold A has 9,247 batches per primary epoch at batch 32; fold B has 10,842.

## Build full training banks first

The completed retriever is `outputs/retriever/libero_mem_fold_a_s42`. If it only
contains retriever weights and smoke banks, build **full** training banks with
this command. Do not use a capped smoke bank for full policy training.

```bash
cd /mnt/data/vhoangth2/repos/Isaac-GR00T-RA-VLA
export PYTHONPATH="$PWD"
GR00T_PY=/home/vhoangth2/miniconda3/envs/gr00t/bin/python
AUX_ROOT=/mnt/data/vhoangth2/repos/Isaac-GR00T/demo_data/libero_loso_clean
RETRIEVER=outputs/retriever/libero_mem_fold_a_s42
POLICY=outputs/ravla/libero_mem_fold_a_s42

srun --jobid=67919 --overlap --ntasks=1 --cpus-per-task=4 --mem=48G \
  env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
  "$GR00T_PY" -u -m scripts.rag.libero_mem \
    --stage training-memory --fold A --retriever-path "$RETRIEVER" \
    --auxiliary-root "$AUX_ROOT" --seed 42 \
    --num-trajs-per-task 3 --frame-stride 4 --batch-size 4
```

This creates `libero_mem_train.pt` and `.json`, with 45 banks and three selected
demonstrations per task. Omit this step if those full banks already exist. The
held-out `support-memory` stage is needed before evaluation, not before training.
Replace allocation `67919` when it expires. Bank encoding logs go to
`$RETRIEVER/training-memory.log`.

## Train fold A

```bash
srun --jobid=67919 --overlap --ntasks=1 --cpus-per-task=4 --mem=48G \
  env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
  "$GR00T_PY" -u -m examples.Libero_Mem.policy_training \
    --fold A --retriever-path "$RETRIEVER" \
    --auxiliary-root "$AUX_ROOT" --output-dir "$POLICY" \
    --max-steps 40000 --save-steps 10000 --batch-size 32 \
    --num-workers 2 --seed 42 --wandb-mode offline
```

Append `--dry-run` to verify sources/bank provenance and print the exact trainer
command without loading weights or creating outputs. Existing runs require an
explicit resume. Policy output must be outside the retriever and dataset roots.
Follow progress from another terminal:

```bash
tail -f "$POLICY/policy.log"
```

W&B files stay under `$POLICY/wandb/offline-run-*`; nothing is uploaded in
offline mode. Metrics also append to `$POLICY/metrics.jsonl`.

Outputs include the auditable `policy_protocol.json`, `training_config.json`,
`memory_validation.json`, training `metadata.pt`, `first_batch.json`, and
`completed.json`. Checkpoints are `checkpoint-10000`, `checkpoint-20000`,
`checkpoint-30000` and `checkpoint-40000`; the final step is saved even when it
does not coincide with the interval. Each checkpoint has policy weights/config,
normalization, `trainer_state.json` and optimizer/scheduler/RNG
`training_state.pt`. Checkpoints publish atomically after all files are written.

## Resume after interruption

Use the same command, original total budget and data/retrieval settings, adding
the latest complete checkpoint:

```bash
srun --jobid=67919 --overlap --ntasks=1 --cpus-per-task=4 --mem=48G \
  env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
  "$GR00T_PY" -u -m examples.Libero_Mem.policy_training \
    --fold A --retriever-path "$RETRIEVER" \
    --auxiliary-root "$AUX_ROOT" --output-dir "$POLICY" \
    --max-steps 40000 --save-steps 10000 --batch-size 32 \
    --num-workers 2 --seed 42 --wandb-mode offline \
    --resume-from-checkpoint "$POLICY/checkpoint-20000"
```

The model, optimizer, scheduler and RNG restore from the checkpoint. The sampler
skips consumed indices before reading videos. Resume keeps the scheduler's
original horizon; changing `max-steps`, batch size, seed, sources or retrieval
settings is rejected. Only trusted local optimizer/RNG checkpoints should be
loaded. Old policy-only checkpoints without `training_state.pt` cannot resume.

When preemption left metrics beyond the saved checkpoint, the original metrics
file is archived as `metrics_before_resume_<step>_*.jsonl` before those steps are
replayed. Existing later checkpoints are never overwritten; use a fresh
`--output-dir` when deliberately branching from an older checkpoint. Resuming
into a fresh directory also works. Each invocation creates its own offline W&B
run; the local JSONL is the continuous history when resuming in the same folder.

For fold B, first train its own retriever and build its training banks, then use
`--fold B` and corresponding retriever/policy output paths. Auxiliary datasets
remain shared. The policy seed can differ from the frozen retriever seed.

## Smoke validation

GPU allocation `67919` ran three real policy steps with batch four, a fresh
process resuming checkpoint-2 to step three, and a separate batch-32 optimizer
step with offline W&B. Losses were finite, retrieval adapter weights changed,
and retriever/backbone remained frozen without gradients. Reloaded inference
returned finite `[2,16,32]` actions with the saved padding mode and unchanged
normalization. Resume metrics matched exactly; comparing all 902 checkpoint
tensors found a maximum CUDA/BF16 weight difference of `7.63e-5` (tolerance
`1e-4`), with an identical frozen backbone. The tiny CPU resume test matched
weights and metrics exactly, both within an epoch and at the epoch boundary.
Batch 32 peaked at
**26.51 GiB allocated / 27.70 GiB reserved CUDA memory**, using the small bank.
Full banks occupy additional GPU memory; these values are not a full-bank peak.

The smoke bank has all 45 task banks / three demos each but only two frames per
demo (270 candidates). It is stored separately as
`libero_mem_train_unit3_smoke.pt`. Capped banks require explicit
`--allow-smoke-memory` and a budget of at most ten steps; production defaults
reject them. Smoke policy outputs live under `outputs/ravla/*unit3*smoke` and
are separate from full training output paths. The validation report is
`outputs/libero_mem_policy_unit3_validation.json`.

The regression run passed 63 tests in the base environment; its one UI test
was run separately and passed in the viewer environment. Lint also passed.
Focused tests cover primary-frame coverage including partial batches, worker
independence, exact optimizer/RNG resume both within and across epochs, archived
preemption metrics, both fold recipes, bank mismatches, and legacy RoboMME paths.

```bash
srun --jobid=67919 --overlap --ntasks=1 --cpus-per-task=2 --mem=16G \
  env PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
      USE_TF=0 USE_FLAX=0 NO_ALBUMENTATIONS_UPDATE=1 \
  "$GR00T_PY" -m pytest -q tests/test_libero_mem_policy_training.py \
    tests/test_ravla_training_logging.py tests/test_ravla_training_inputs.py \
    tests/test_primary_epoch_sampling.py tests/test_ravla_robomme.py
```
