# Train GL-VLA from GR00T N1.5 base

`train_gl_vla.py` starts from **GR00T N1.5 base**, not a trained RA-VLA policy.
It initializes new local retrieval-conditioning layers, Perceiver, gated global
attention and a feature-delta decoder. The VLM backbone and authors' retriever
are frozen; the action head and new modules are trained. The original RA-VLA
baseline runner is unchanged.

## Prepare support data

Use the same base backbone for extraction and training, with frozen GOS
normalization (here from our existing baseline). Earlier caches extracted
from RA-VLA checkpoints are not assumed interchangeable.

```bash
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
export NO_ALBUMENTATIONS_UPDATE=1 HF_HUB_OFFLINE=1 USE_TF=0
data_root="$PWD/ra-vla-official-assets/ravla_code/ravla_code_no_model/datasets"
base="/mnt/data/vhoangth2/pretrained-weights/GR00T-N1.5-3B"
retriever="$PWD/ra-vla-official-assets/libero_gos"
metadata="$PWD/outputs/ravla_train/gos_seed42_20261026T211436Z/metadata.pt"

python -m scripts.rag.build_support_memory \
  --dataset-paths "$data_root/libero_goal" "$data_root/libero_object" "$data_root/libero_spatial" \
  --checkpoint-path "$base" --retriever-path "$retriever" \
  --metadata-path "$metadata" --output-dir outputs/gl_vla/support_gos_base --seed 0
```

Use the `gr00t` environment on a GPU node. From the login node, prefix each
Python command with
`srun --jobid=69764 --overlap --ntasks=1 --cpus-per-task=4 --gres=gpu:1`.
Choose a fresh output directory for every build/run.

## Training

For a first full run:

```bash
python -m scripts.rag.train_gl_vla \
  --support-dir outputs/gl_vla/support_gos_base --retriever-path "$retriever" \
  --output-dir outputs/gl_vla/gos_base_seed42 \
  --seed 42 --num-epochs 3 --batch-size 32 --num-workers 2 \
  --learning-rate 2e-4 --adherence-weight 0.1 --delta-weight 0.1 \
  --wandb-name gl_vla_gos_base_seed42
```

The base path defaults to the bank's recorded checkpoint. Optional
`--pretrained-model-path` must name that same local base. The new delta weight
`0.1` is an initial setting, not an authors' default; choose it using ID
validation and loss scales before evaluating on Long.

To repeat a short check with the small base cache already generated here:

```bash
python -m scripts.rag.train_gl_vla \
  --support-dir outputs/gl_vla/step4_base_support_smoke_20261210 \
  --retriever-path "$retriever" --output-dir outputs/gl_vla/my_training_check \
  --max-steps 2 --batch-size 2 --num-workers 1 \
  --max-validation-batches 1 --log-freq 1 --no-wandb-enable
```

Support trajectories are excluded from queries. One remaining trajectory per
task is reserved for ID validation by default; the rest supply training frames.
The split is by trajectory, recorded in `training_split.json`.
`--validation-trajs-per-task 0` disables validation. Long is not accepted for
training. Normalization is loaded from the bank without fitting new statistics.
Video loading uses the bounded per-worker cache from the baseline code.

A single top-1 retrieval supplies both local tensors and their source demo ID.
Its full frozen descriptors are looked up automatically, and the Perceiver
recomputes global tokens with gradients. Delta targets are adjacent sampled
feature differences within each demo/camera; padding affects neither targets
nor the denominator. The decoder conditions on global tokens, the previous
descriptor, target position and view.

Trainable master parameters/Adam states use FP32 with BF16 autocast. The frozen
backbone and retriever remain BF16. Our old seed42 baseline used its older
runner/precision and authors' buffer; it is a reference for runs using this
new support bank and split.

## Artifacts

- Config, source manifest, trajectory split and copied ID normalization.
- `metrics.jsonl`: action, adherence, delta/weighted delta, total losses,
  gate magnitude, Perceiver gradient norm and ID validation metrics.
  `delta_target_mse` measures the error of predicting zero feature change.
- `summary.json`: steps, frozen modules, query counts, GPU peak allocation
  and final checkpoint path.
- `checkpoint_<epoch>` every epoch; an early `--max-steps` run instead ends
  with `checkpoint_step_<step>`. Weights, model config, metadata and provenance
  are saved. Optimizer resume is not implemented.

W&B defaults to `icl-vla-uncertainty`. Use `--wandb-mode offline` or
`--no-wandb-enable` as needed. Checkpoint files are not uploaded to W&B.
Validation uses fixed noise and restores the training RNG afterward.

Deployment token caching and the LIBERO serving launcher are the next step;
the existing serving script does not attach global memory yet. Short training
checks establish functionality, not rollout success.
