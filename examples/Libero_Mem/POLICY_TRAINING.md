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

## Policy memory placement

Training loads source `pixel_values` on CPU and keeps retrieval keys, cached
backbone features, actions and masks on the policy device. Policy retrieval
does not gather images because the DiT uses the cached backbone features.
This is automatic: existing commands, bank files, batch size, history budget,
candidate selection and training objective stay the same. No bank rebuild is
needed. The full fold-A training bank contains about 7.00 GiB of source images
that no longer reside on the GPU. Actual peak VRAM still depends on activations
and the optimizer; measure it with the intended concurrent evaluation server.

For larger modulation runs, add `--offload-bank-features` to keep cached
backbone features/masks on CPU too. Keys/actions remain on GPU. Retrieval ranks
the same candidates; `prepare_input` transfers only selected context rows with
the original serving dtype. This saves another approximately 13.27 GiB for the
full fold-A training bank, at the cost of CPU gathering and per-batch transfers.
It changes memory placement only: batch size, objective, bank contents and LR
schedule are preserved. It can also be enabled when resuming an existing run.
The selected placement is recorded in `training_config.json` and
`memory_validation.json`; checkpoints use the same serving path as before.

## History context routing

`--history-integration` selects policy fusion independently of the trained
history retriever, bank and feature caches:

| Mode | First four cross-attention blocks | Last four cross-attention blocks |
| --- | --- | --- |
| `concat` | Current + history + retrieved context | Current + history + retrieved context |
| `modulation` | Current + retrieved context | Current + retrieved context |
| `staged` | Current + history | Current + retrieved context |

Current context includes the observation/instruction. Retrieved context includes
demo visual/instruction features and projected action tokens. `modulation`
additionally modulates the pre-FFN stream with history in all 16 blocks.
`staged` uses the same history projection/parameters as `concat`, with no
memory modulation. All eight self-attention blocks stay in place; history can
still influence the late blocks through hidden states/residuals. The split is
half of the cross-attention blocks (4+4 for the pretrained 16-block N1.5 model).
Interleaved attention and a layer count divisible by four are required.

For a matched comparison with the existing naive baseline, use the original
`libero_mem_history_fold_a_s42` retriever and banks, Gaussian initialization,
the GR00T recipe, and train from the same pretrained base. A retrieved action
initializer would also expose retrieved actions to the early blocks through
the noisy action input. Changing fusion requires a fresh training run; resuming
or serving a checkpoint with a different mode is rejected. Existing checkpoints
without a mode remain `concat`. The new staged mode is saved in checkpoint
config, policy protocol and online-history contract, and inferred on reload.

```bash
srun --jobid=70972 --overlap --ntasks=1 --cpus-per-task=8 --mem=48G \
  env PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 USE_TF=0 USE_FLAX=0 HF_HUB_OFFLINE=1 \
    NO_ALBUMENTATIONS_UPDATE=1 TOKENIZERS_PARALLELISM=false \
  /home/vhoangth2/miniconda3/envs/gr00t/bin/python -u -m examples.Libero_Mem.policy_training \
    --fold A --retriever-path outputs/retriever/libero_mem_history_fold_a_s42 \
    --auxiliary-root /mnt/data/vhoangth2/repos/Isaac-GR00T/demo_data/libero_loso_clean \
    --output-dir outputs/ravla/libero_mem_staged_history_gr00t_gaussian_init_fold_a_s42 \
    --training-recipe gr00t --flow-init gaussian --history-integration staged --lambda 0.1 \
    --max-steps 30000 --save-steps 5000 --scheduler-steps 40000 --warmup-steps 2000 \
    --batch-size 32 --num-workers 6 --offload-bank-features \
    --gpu-memory-fraction .85 --seed 42 --wandb-mode offline
```

## GR00T-matched diagnostic run

Use `--training-recipe gr00t` for new policy runs. This changes policy
optimization only; reuse existing retrievers, training banks and support banks.
The default `legacy` recipe and older checkpoint resume remain supported.

| Setting | GR00T recipe |
| --- | --- |
| Peak LR / weight decay | `1e-4` / `1e-5` |
| AdamW betas / epsilon | `(0.95, 0.999)` / `1e-8` |
| Gradient clipping | `1.0` |
| Trainable weights and Adam moments | FP32 |
| Forward compute | BF16 autocast; TF32 enabled |
| Cosine scheduler horizon / warm-up | 40,000 / 2,000 steps |

The frozen backbone remains BF16 to preserve the encoder used by the existing
banks and history caches. Thus this matches the optimization recipe while
retaining the retrieval system's existing encoder precision. Data sampling,
normalization and RA-VLA losses are unchanged.

Start with current-only RA-VLA, train from the original pretrained GR00T model
and evaluate at 5k/10k. Do not resume legacy weights for this comparison.
Stopping at 10k keeps the first 10k steps of the original 40k LR schedule;
`max_steps` controls stopping separately from `scheduler_steps`.

~~~bash
cd /mnt/data/vhoangth2/repos/Isaac-GR00T-RA-VLA
export PYTHONPATH="$PWD"
GR00T_PY=/home/vhoangth2/miniconda3/envs/gr00t/bin/python
ALLOC=68690
RETRIEVER=outputs/retriever/libero_mem_fold_a_s42
POLICY=outputs/ravla/libero_mem_gr00t_recipe_fold_a_s42
AUX_ROOT=/mnt/data/vhoangth2/repos/Isaac-GR00T/demo_data/libero_loso_clean

srun --jobid="$ALLOC" --overlap --ntasks=1 --cpus-per-task=4 --mem=48G \
  env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
  "$GR00T_PY" -u -m examples.Libero_Mem.policy_training \
    --fold A --retriever-path "$RETRIEVER" --auxiliary-root "$AUX_ROOT" \
    --output-dir "$POLICY" --training-recipe gr00t \
    --max-steps 10000 --save-steps 5000 --scheduler-steps 40000 --warmup-steps 2000 \
    --batch-size 32 --num-workers 2 --seed 42 --wandb-mode offline
~~~

The run writes `checkpoint-5000` and `checkpoint-10000`. Recipe settings are
recorded in `policy_protocol.json` and `training_config.json`; resume rejects
recipe/schedule changes. For interrupted runs keep the same command and add
`--resume-from-checkpoint "$POLICY/checkpoint-5000"`. FP32 trainable parameters
and moments use more VRAM than legacy pure BF16 training.

The same recipe flag works for naive history and history modulation. Use the
corresponding retriever and a fresh policy directory; modulation additionally
needs `--history-integration modulation`. No bank rebuild is necessary.

Evaluate with the existing two-terminal flow. Run this setup in **both** terminals,
choosing `STEP=5000` or `10000`:

~~~bash
cd /mnt/data/vhoangth2/repos/Isaac-GR00T-RA-VLA
export PYTHONPATH="$PWD:/mnt/data/vhoangth2/repos/Isaac-GR00T/outputs/libero_mem_mujoco322"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 USE_TF=0 USE_FLAX=0 HF_HUB_OFFLINE=1
export NO_ALBUMENTATIONS_UPDATE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
GR00T_PY=/home/vhoangth2/miniconda3/envs/gr00t/bin/python
ALLOC=68690
BASE=/mnt/data/vhoangth2/repos/Isaac-GR00T
RETRIEVER=outputs/retriever/libero_mem_fold_a_s42
POLICY=outputs/ravla/libero_mem_gr00t_recipe_fold_a_s42
STEP=5000
CHECKPOINT="$POLICY/checkpoint-$STEP"
PORT=8120
~~~

Terminal 1:

~~~bash
srun --jobid="$ALLOC" --overlap --ntasks=1 --cpus-per-task=3 --mem=48G \
  "$GR00T_PY" -u -m scripts.rag.4_serve_ravla \
    --checkpoint-path "$CHECKPOINT" --retriever-path "$RETRIEVER" \
    --memory-name libero_mem_support --libero-mem-fold A \
    --source-audit "$BASE/outputs/libero_mem_source_audit_unit1_verified.json" \
    --support-demos-per-task 3 --k 1 --denoising-steps 4 --seed 0 \
    --host 127.0.0.1 --port "$PORT" --gpu-memory-fraction .22
~~~

Terminal 2, after server startup:

~~~bash
srun --jobid="$ALLOC" --overlap --ntasks=1 --cpus-per-task=2 --mem=12G \
  "$GR00T_PY" -u scripts/eval_libero_mem.py \
    --backend ravla --server-url "tcp://127.0.0.1:$PORT" \
    --checkpoint-path "$CHECKPOINT" --retriever-path "$RETRIEVER" \
    --raw-root /mnt/data/vhoangth2/datasets/LIBERO-Mem-Raw \
    --audit "$BASE/outputs/libero_mem_source_audit_unit1_verified.json" \
    --output-dir "outputs/libero_mem_ravla_gr00t_recipe_fold_a_ckpt${STEP}_exec16_unseen_eval_s0" \
    --training-fold A --task-group held-out --selection unseen --num-episodes 20 \
    --n-action-steps 16 --support-demos-per-task 3 --k 1 --denoising-steps 4 \
    --seed 0 --renderer osmesa --save-videos \
    --policy-label "ravla_gr00t_recipe_fold_a_ckpt${STEP}_exec16"
~~~

Keep action chunk execution fixed when comparing recipes: these commands use
16 actions per request, matching the recent legacy `exec16` evaluations.

## Gaussian flow initialization ablation

`--flow-init gaussian` changes the flow source to standard Gaussian noise in
both training and inference. Retrieved images and action tokens remain DiT
conditioning; the retriever, bank, history integration and losses are unchanged.
Training uses `x_t = t * action + (1-t) * noise` and target `action - noise`.
Both correct-context and random-context adherence passes share that same noise,
time and noisy input. The default `retrieved` mode retains the original behavior.

Run this separately from the retrieved-init GR00T recipe, from the same original
pretrained model. Reuse the existing full bank; no retriever training or bank
rebuild is needed.

~~~bash
cd /mnt/data/vhoangth2/repos/Isaac-GR00T-RA-VLA
export PYTHONPATH="$PWD"
GR00T_PY=/home/vhoangth2/miniconda3/envs/gr00t/bin/python
ALLOC=68690
RETRIEVER=outputs/retriever/libero_mem_fold_a_s42
POLICY=outputs/ravla/libero_mem_gr00t_gaussian_init_fold_a_s42
AUX_ROOT=/mnt/data/vhoangth2/repos/Isaac-GR00T/demo_data/libero_loso_clean

srun --jobid="$ALLOC" --overlap --ntasks=1 --cpus-per-task=4 --mem=48G \
  env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
  "$GR00T_PY" -u -m examples.Libero_Mem.policy_training \
    --fold A --retriever-path "$RETRIEVER" --auxiliary-root "$AUX_ROOT" \
    --output-dir "$POLICY" --training-recipe gr00t --flow-init gaussian \
    --max-steps 10000 --save-steps 5000 --scheduler-steps 40000 --warmup-steps 2000 \
    --batch-size 32 --num-workers 2 --seed 42 --wandb-mode offline
~~~

The mode is saved in `policy_protocol.json`, `training_config.json` and each
checkpoint's `config.json` (`ravla_flow_init`). Resume requires the same mode;
older checkpoints without the field load as `retrieved`.

For evaluation, use the two-terminal commands above with
`POLICY=outputs/ravla/libero_mem_gr00t_gaussian_init_fold_a_s42` and a distinct
output directory/policy label, for example
`outputs/libero_mem_ravla_gr00t_gaussian_init_fold_a_ckpt${STEP}_exec16_unseen_eval_s0`.
Keep the same retriever/support bank, chunk 16 and four denoising steps.
The server automatically reads the flow mode from the checkpoint: **no eval
flag or manual initialization override is needed**. Gaussian support contracts
bind the saved mode, preventing a mismatched policy protocol from being served.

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

## Extend a completed run without restarting its LR schedule

`--extend-training` permits a larger stopping budget when the original recipe
has a fixed scheduler horizon. The optimizer, scheduler, model/data RNG and
sampler position are restored from the selected checkpoint. Warm-up is not
repeated. Changing the recipe, LR horizon, warm-up, loss weights, data or bank
is still rejected. An implicit legacy cosine horizon cannot be extended.

Write the continuation into a separate output directory. The original 5k/10k
checkpoints, training config, policy protocol, metrics and completion report stay
intact. New metrics begin at step 10001; previous metrics remain in the source
directory. The new training config records the source checkpoint, and the new
completion report records `previous_step_budget`.

Gaussian-init, lambda 0.1, 10k to 20k:

~~~bash
cd /mnt/data/vhoangth2/repos/Isaac-GR00T-RA-VLA
export PYTHONPATH="$PWD"
export USE_TF=0 USE_FLAX=0 HF_HUB_OFFLINE=1
PY=/home/vhoangth2/miniconda3/envs/gr00t/bin/python
SOURCE=outputs/ravla/libero_mem_gr00t_gaussian_init_fold_a_s42
POLICY=outputs/ravla/libero_mem_gr00t_gaussian_init_fold_a_s42_20k
RETRIEVER=outputs/retriever/libero_mem_fold_a_s42
AUX_ROOT=/mnt/data/vhoangth2/repos/Isaac-GR00T/demo_data/libero_loso_clean

srun --jobid=68690 --overlap --ntasks=1 --cpus-per-task=4 --mem=48G \
  env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
  "$PY" -u -m examples.Libero_Mem.policy_training \
    --fold A --retriever-path "$RETRIEVER" \
    --auxiliary-root "$AUX_ROOT" --output-dir "$POLICY" \
    --resume-from-checkpoint "$SOURCE/checkpoint-10000" --extend-training \
    --training-recipe gr00t --flow-init gaussian --lambda 0.1 \
    --max-steps 20000 --save-steps 5000 \
    --scheduler-steps 40000 --warmup-steps 2000 \
    --batch-size 32 --num-workers 2 --seed 42 --wandb-mode offline
~~~

This executes another 10k optimizer updates and writes `checkpoint-15000` and
`checkpoint-20000` under `$POLICY`. The first resumed update uses the checkpoint's
LR, approximately `8.95e-5`; by step 20k the LR is approximately `5.41e-5`.
The checkpoint list also retains paths to its earlier checkpoints for lineage.

After an interruption, keep the target budget 20k and output directory, and
replace the resume source with `$POLICY/checkpoint-15000` (or the latest complete
checkpoint in the continuation). Keeping `--extend-training` in that command is
allowed; an equal-budget resume retains its usual behavior. For evaluation, use
the continuation's policy directory and choose `STEP=15000` or `20000`.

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
