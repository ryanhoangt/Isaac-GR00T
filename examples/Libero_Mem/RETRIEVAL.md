# LIBERO-Mem RA-VLA retriever and demonstration banks

For RA-VLA ZeroMQ serving, audited held-out support banks and resumable
rollouts, see [RA-VLA evaluation](RAVLA_EVALUATION.md).

This is RA-VLA adaptation unit 2. It reuses `1_train_retriever.py`,
`2_build_memory.py`, the existing action-DTW sampler, and the existing DTW
exporter/viewer. [Policy co-training](POLICY_TRAINING.md) is adaptation unit 3;
the [ZeroMQ rollout backend](RAVLA_EVALUATION.md) is adaptation unit 4. The commands on this page
train the retriever, not the action policy.

## Data protocol

For training fold A, the retriever sees T1/3/5/7/9 and all four auxiliary LIBERO
suites (`spatial`, `object`, `goal`, `long`). Fold B reverses the LIBERO-Mem
tasks. The legacy directory name `libero_loso_clean` does not imply leaving a
suite out here.

- Every batch has exactly 50% LIBERO-Mem and 50% auxiliary demo-pair groups.
  Auxiliary suites have equal expected probability. A positive pair always
  comes from two different demonstrations of the same task/instruction.
- `--num-trajs 10 --num-frames 20` means ten demo-pair groups, twenty aligned
  frame pairs per group, and **400 observations per optimizer step**. Five
  groups are primary; five are auxiliary. `num-trajs` must be even and at most
  ten because a fold has five primary task groups.
- The sampler calls the existing **raw-action DTW** implementation online.
  Retriever contrastive sampling is separate from the policy BC sampler.
- Normalization uses only the training mixture, with weights
  `[1, .25, .25, .25, .25]`, matching the GR00T baseline. The pretrained GR00T
  backbone stays frozen; only the existing RA-VLA retriever is optimized.
- Training memory has **45 instruction-keyed banks**: five LIBERO-Mem plus forty
  auxiliary tasks. Held-out support memory has **five banks**, by default three
  Full demonstrations per held-out task. Support extraction uses the frozen
  retriever and saved training normalization; it performs no fitting.
- Support provenance is checked against the source audit: initial states must
  belong to Full and be disjoint from the final twenty Raw query initial states.
  `source_episode_key`, raw demo ID and initial-state hashes survive in the bank
  manifest. Raw query trajectories are never a retriever training source.

These are RA-VLA retrieval banks containing encoded features and action context,
separate from the FrameSamp+Modul baseline's memory feature caches.

## Train the retriever

Run from the RA-VLA checkout. Replace allocation `67919` when it expires. The
paths below use the existing shared datasets without copying them.

```bash
cd /mnt/data/vhoangth2/repos/Isaac-GR00T-RA-VLA
export PYTHONPATH="$PWD"
GR00T_PY=/home/vhoangth2/miniconda3/envs/gr00t/bin/python
AUX_ROOT=/mnt/data/vhoangth2/repos/Isaac-GR00T/demo_data/libero_loso_clean
RETRIEVER=outputs/retriever/libero_mem_fold_a_s42

srun --jobid=67919 --overlap --ntasks=1 --cpus-per-task=4 --mem=32G \
  env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
  "$GR00T_PY" -u -m scripts.rag.libero_mem \
    --stage retriever --fold A --retriever-path "$RETRIEVER" \
    --auxiliary-root "$AUX_ROOT" --seed 42 \
    --num-trajs 10 --num-frames 20 --num-iterations 1000 --num-workers 2
```

Append `--dry-run` to inspect the command and source fingerprints without
creating outputs or loading the model. Use a fresh output directory: the existing
retriever trainer saves at the end and does not resume optimizer state. The
wrapper captures child output in `$RETRIEVER/retriever.log`; use `tail -f` in
another terminal to follow progress. `1000` is an initial retriever budget,
configurable with `--num-iterations`, rather than the 40k action-policy budget.

Outputs include `libero_mem_protocol.json`, `mixture_recipe.json`,
`sampling_report.json`, `training_config.json`, normalization `metadata.pt`, retriever
weights and `completed.json`. The latter records actual group totals, parameter
updates, frozen-backbone checks and peak allocated CUDA memory.

For fold B, use `--fold B` and a fresh path such as
`outputs/retriever/libero_mem_fold_b_s42`. It needs its own retriever and banks;
features encoded by different retriever weights are not interchangeable.

## Build full training and held-out support banks

After retriever training completes, run these **sequentially**, using the same
variables and seed. These commands process every stride-selected frame in the
chosen demonstrations. Do not pass `--max-frames-per-demo` for full banks.

```bash
srun --jobid=67919 --overlap --ntasks=1 --cpus-per-task=4 --mem=32G \
  env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
  "$GR00T_PY" -u -m scripts.rag.libero_mem \
    --stage training-memory --fold A --retriever-path "$RETRIEVER" \
    --auxiliary-root "$AUX_ROOT" --seed 42 \
    --num-trajs-per-task 3 --frame-stride 4 --batch-size 4

srun --jobid=67919 --overlap --ntasks=1 --cpus-per-task=4 --mem=32G \
  env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
  "$GR00T_PY" -u -m scripts.rag.libero_mem \
    --stage support-memory --fold A --retriever-path "$RETRIEVER" \
    --auxiliary-root "$AUX_ROOT" --seed 42 \
    --source-audit /mnt/data/vhoangth2/repos/Isaac-GR00T/outputs/libero_mem_source_audit_unit1_verified.json \
    --num-trajs-per-task 3 --frame-stride 4 --batch-size 4
```

Outputs are `$RETRIEVER/libero_mem_train.pt` / `.json` and
`$RETRIEVER/libero_mem_support.pt` / `.json`. Logs are `training-memory.log` and
`support-memory.log`. Existing bank outputs are refused. Source fingerprints,
base model, fold and seed must match the saved retriever protocol.

## Export and inspect DTW pairs offline

No model or GPU is needed for export or visualization. The export is a finite
inspection sample; retriever training does not consume this file. At ten demo
pairs per task, the five primary and forty auxiliary tasks produce 450 records
and 9,000 frame-pair candidates. Without `--auxiliary-root`, only the five primary
tasks are exported. `--task-ids` selects local LeRobot instruction IDs, not the
canonical T1–T10 numbers.

```bash
srun --jobid=67919 --overlap --ntasks=1 --cpus-per-task=2 --mem=16G \
  env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 USE_TF=0 USE_FLAX=0 \
  "$GR00T_PY" -u -m scripts.rag.mine_dtw_pairs \
    --dataset-kind libero_mem \
    --dataset-path /mnt/data/vhoangth2/datasets/libero_mem_fold_a_train \
    --training-fold A --auxiliary-root "$AUX_ROOT" \
    --pairs-per-task 10 --num-frames 20 --seed 42 \
    --output-dir outputs/dtw_pairs/libero_mem_fold_a_s42

srun --jobid=67919 --overlap --ntasks=1 --cpus-per-task=2 --mem=16G \
  bash scripts/visualize_dtw_pairs.sh --server.port 8502 -- \
    --pairs-dir outputs/dtw_pairs/libero_mem_fold_a_s42
```

Rerun the same export command to resume; changed inputs/settings require a fresh
output directory. The viewer's existing `.venv-visualizer` has the required UI
dependencies. Forward port 8502 from the compute node, following the SSH example
in [DTW_PAIRS.md](../../scripts/rag/DTW_PAIRS.md). It displays canonical LIBERO-Mem
task names/numbers, external and wrist images, raw seven-dimensional actions and
EEF-position distance in cm. Raw-action DTW can alias repeated motions in counting
tasks; these candidates are for inspection, not human-verified memory labels.

## Validation on allocation 67919

Real GR00T N1.5 smoke runs completed for two retriever optimizer steps, a separate
full-size 400-observation batch, and both bank types. The full-size batch peaked
at **13.26 GiB allocated CUDA memory**. This measures the process's allocated
memory, not total GPU reservation or a guarantee for every sequence length.
Training normalization matched the vanilla fold-A baseline exactly. All 45
training banks and five support banks passed finite-feature/action-mask checks
and top-1 retrieval. Bank smoke runs capped each demonstration at one frame:
their outputs are smoke artifacts, unsuitable for full policy training.

Offline export produced 45 demo pairs / 900 frame candidates from real data;
resume and viewer navigation are covered by focused tests. Local artifacts are
under `outputs/retriever/libero_mem_a_unit2_smoke`,
`outputs/retriever/libero_mem_a_unit2_recipe_smoke`, and
`outputs/dtw_pairs/libero_mem_fold_a_unit2_smoke`. The machine-readable report is
`outputs/libero_mem_retrieval_unit2_validation.json`.

```bash
srun --jobid=67919 --overlap --ntasks=1 --cpus-per-task=2 --mem=16G \
  env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 USE_TF=0 USE_FLAX=0 \
      NO_ALBUMENTATIONS_UPDATE=1 PYTHONDONTWRITEBYTECODE=1 \
  .venv-visualizer/bin/python -m pytest -q \
    tests/test_libero_mem_retrieval.py tests/test_retriever_sampling.py \
    tests/test_dtw_pairs.py tests/test_memory_builder.py
```
