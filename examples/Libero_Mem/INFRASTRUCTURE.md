# LIBERO-Mem infrastructure in RA-VLA

The eight GR00T data/protocol commits are preserved individually on `ra-vla-mem`.
This first adaptation unit makes their common infrastructure usable here.
The next adaptation unit now provides [retriever/demo banks and DTW
inspection](RETRIEVAL.md). [RA-VLA policy training](POLICY_TRAINING.md) is now
adaptation unit 3; [RA-VLA serving/evaluation](RAVLA_EVALUATION.md) is unit 4.
The imported `train_libero_mem.py` remains a plain GR00T compatibility tool.
The shared evaluator defaults to HTTP; unit 4 adds its explicit RA-VLA backend.
FrameSamp + Modul and its visual-history caches are not part of this port.

## Shared inputs

Use the existing files directly, with explicit paths. No dataset conversion,
copying, hard links or new normalization pass is needed.

| Input | Local path |
| --- | --- |
| Copied training folds | `/mnt/data/vhoangth2/datasets/libero_mem_fold_{a,b}_train` |
| Auxiliary Spatial/Object/Goal/Long | `/mnt/data/vhoangth2/repos/Isaac-GR00T/demo_data/libero_loso_clean/{spatial,object,goal,long}` |
| Raw initial states and expert actions | `/mnt/data/vhoangth2/datasets/LIBERO-Mem-Raw` |
| Completed source audit | `/mnt/data/vhoangth2/repos/Isaac-GR00T/outputs/libero_mem_source_audit_unit1_verified.json` |
| Benchmark fork | `/mnt/data/vhoangth2/repos/libero-mem` |
| Isolated upstream MuJoCo 3.2.2 | `/mnt/data/vhoangth2/repos/Isaac-GR00T/outputs/libero_mem_mujoco322` |

The auxiliary directory name comes from previous LIBERO LOSO experiments; this
co-training recipe reads all four suites. Its cleaned Goal data excludes the
known damaged-video demo. Fold A has 483 episodes / 147,948 frames; fold B has
478 / 173,457. Each fold contributes its own statistics; the opposite fold never
contributes to training normalization. Both use LeRobot v2.1 / 20 FPS, state 8D,
physical action 7D and GR00T's padded action horizon/dimension 16/32.

## Preflight from this checkout

The auxiliary root is outside RA-VLA's `demo_data`; pass it explicitly rather
than relying on the original launcher's checkout-local default.

```bash
cd /mnt/data/vhoangth2/repos/Isaac-GR00T-RA-VLA

srun --jobid=67919 --overlap --ntasks=1 --cpus-per-task=1 --mem=3G \
  env PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  /home/vhoangth2/miniconda3/envs/gr00t/bin/python scripts/train_libero_mem.py \
  --auxiliary-root /mnt/data/vhoangth2/repos/Isaac-GR00T/demo_data/libero_loso_clean \
  --output-root outputs/libero_mem_gr00t_compatibility_check \
  --folds A B --max-steps 40000 --save-steps 10000 \
  --dataloader-num-workers 2 --dry-run
```

This verifies the fold manifests, metadata, input assets and complete base
checkpoint, and prints exact generic fine-tuner commands. It does not create a
training output, load model weights or probe CUDA. The default base remains the
local pretrained N1.5 snapshot; `--base-model` overrides it.

Check the held-out query protocol separately:

```bash
srun --jobid=67919 --overlap --ntasks=1 --cpus-per-task=1 --mem=3G \
  env PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 \
  /home/vhoangth2/miniconda3/envs/gr00t/bin/python scripts/eval_libero_mem.py \
  --raw-root /mnt/data/vhoangth2/datasets/LIBERO-Mem-Raw \
  --audit /mnt/data/vhoangth2/repos/Isaac-GR00T/outputs/libero_mem_source_audit_unit1_verified.json \
  --output-dir outputs/libero_mem_query_preflight \
  --training-fold A --task-group held-out --selection unseen --num-episodes 20 \
  --dry-run
```

The result selects T2/4/6/8/10, twenty audited Raw initial states per task.
Reversing to fold B selects T1/3/5/7/9. This initial-state exclusion is separate
from the task fold. It does not create or select RA-VLA support banks; that is
part of the retriever/memory unit. The evaluator keeps its sequence-aware
protocol; [unit 4](RAVLA_EVALUATION.md) adds the validated RA-VLA ZeroMQ backend.

## Compatibility fixes

- `gr00t/utils/checkpoint.py` replaces the dependency on a GR00T-only evaluation
  script. Completeness checks require config, nonempty weight files/all indexed
  shards and Trainer state for `checkpoint-N`. This is a publication check,
  not a validation of every tensor value.
- The generic fine-tuner accepts the imported launcher's save strategy,
  retention limit, optional final export and epoch controls. Legacy defaults
  remain five retained checkpoints and a final export. Slurm's visible-device
  assignment is preserved.
- Worker context is optional for legacy users. The LIBERO-Mem launcher selects
  `spawn` when workers are enabled, to isolate native video decoder state.
  Zero-worker loading omits prefetch/context settings. Primary-epoch sampling
  retains partial final batches without Accelerate duplicating primary samples.
- The runner forwards these settings, uses the correct BF16 compute tag, and
  handles the list form of `TrainingArguments.report_to` without replacing
  disabled logging with TensorBoard or mislabelling W&B.
- The legacy RA-VLA LIBERO evaluator retains full action-chunk execution,
  `ignore_done=True`, and its `log_dir` video API. LIBERO-Mem adds horizon/env
  kwargs and optional `output_dir`/FPS. The RoboMME ZeroMQ client remains available.

The custom `scripts.rag.3_train_ravla` loop retains its legacy defaults.
[Adaptation unit 3](POLICY_TRAINING.md) adds opt-in 50/50 BC epoch sampling,
step-based checkpoints and optimizer/RNG resume for the LIBERO-Mem policy recipe.

## Validation

Focused launcher/sampler tests pass on allocation `67919`. Additional tests
exercise partial/corrupt checkpoint indexes, legacy defaults, and two actual
optimizer updates with the generic GR00T model/action head on CPU (zero/two
workers) and CUDA (two spawned workers). Those bounded training tests use a
**tiny frozen vision stub and a real small DiT**, then verify action-head updates,
frozen backbone, checkpoint retention, normalization sidecars and exact reload.
They do not train the full 3B model or RA-VLA policy.

The production-data preflight is recorded in
`outputs/libero_mem_infrastructure_unit1/preflight.json`. It validates both folds
and the 100 unseen held-out query episodes for each direction. A complete T7 seen-demo expert replay passed 3/3 subgoals with no overshoot;
its 425-frame video was independently decoded and checked. The replay
report/video lives under `outputs/libero_mem_infrastructure_unit1/expert/`, and
`validation.json` in the parent directory combines preflight and replay results.
There were 34 launcher/sampler, 11 infrastructure CPU/CUDA, and 92 existing
RA-VLA/RoboMME regression tests passing (137 total). All generated artifacts
stay outside Git.
