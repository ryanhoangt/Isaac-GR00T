# Prepare GL-VLA support data

For training from GR00T base, use the base-checkpoint bank recipe in
[TRAIN_GL_VLA.md](TRAIN_GL_VLA.md). The builder supports both base and RA-VLA
checkpoints; the examples below use the released RA-VLA checkpoint.

`build_support_memory.py` implements data preparation only. It builds a new
local RA-VLA buffer and frozen full-demonstration visual descriptors. It does
not add a Perceiver, train a policy, or change the existing evaluation path.
Released buffers have no demo/frame IDs, so their provenance cannot be
recovered by splitting their rows into equal-sized groups.

Run from the repo root in the `gr00t` environment on a GPU node. To run from
the login node, prefix each Python command below with:

```bash
srun --jobid=69764 --overlap --ntasks=1 --cpus-per-task=4 --gres=gpu:1
```

Use a fresh output directory for each build. For G/O/S training support:

```bash
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
export NO_ALBUMENTATIONS_UPDATE=1 HF_HUB_OFFLINE=1 USE_TF=0
data_root="$PWD/ra-vla-official-assets/ravla_code/ravla_code_no_model/datasets"
checkpoint="$PWD/ra-vla-official-assets/ravla/ravla/libero_gos/checkpoint_3"
retriever="$PWD/ra-vla-official-assets/libero_gos"

python -m scripts.rag.build_support_memory \
  --dataset-paths "$data_root/libero_goal" "$data_root/libero_object" "$data_root/libero_spatial" \
  --checkpoint-path "$checkpoint" --retriever-path "$retriever" \
  --metadata-path "$checkpoint/metadata.pt" \
  --output-dir outputs/gl_vla/support_gos --seed 0
```

Prepare held-out Long support separately, with the **same GOS normalization**:

```bash
python -m scripts.rag.build_support_memory \
  --dataset-paths "$data_root/libero_10" \
  --checkpoint-path "$checkpoint" --retriever-path "$retriever" \
  --metadata-path "$checkpoint/metadata.pt" \
  --output-dir outputs/gl_vla/support_long --seed 0
```

Defaults are three support demos per task, local stride 4, global stride 4,
and batch size 8. Global sampling covers the entire demo and always includes
its first and final frames; `--global-frame-stride 1` extracts every frame.
Local segments retain the existing horizon and end-of-demo action padding.
`--max-tasks 1` limits selection for development. It limits the total number
of tasks across the supplied datasets, not the number per suite.

## Output

- `support_manifest.json`: dataset paths, bank-wide demo IDs, original
  trajectory IDs, demo lengths and task membership. It records support IDs
  and the remaining query trajectory IDs, as well as model/normalization
  sources and extraction settings. Future training must use these query IDs
  to exclude support trajectories; the GL-VLA runner enforces this partition.
- `memory.pt`: the original task-indexed local-buffer format, with
  `pixel_values`, `action`, `keys`, `backbone_features`, and
  `backbone_attention_mask`. Additional row-aligned tensors are `demo_ids`,
  `dataset_ids`, `trajectory_ids`, `frame_ids`, `demo_lengths`, and
  `frame_progress`. The original retrieval function ignores these extra fields.
- `global_features.pt`: `schema_version`, `view_keys`, and a `demonstrations`
  dictionary keyed by integer `demo_id`. Each record has `features` of shape
  `[sampled_frames, 2, feature_dim]`, original `frame_ids`, `frame_progress`,
  and source identity. All tensors are saved on CPU. For the released GOS
  checkpoint, `feature_dim=2048` and descriptors use BF16.
- `metadata.pt`: an exact copy of the supplied ID normalization metadata.

Camera order is `video.image`, then `video.wrist_image`. Each descriptor is
the mean of the corresponding image-token positions in the frozen VLM output,
before any action-head processing. Text and padding are excluded from pooling.
The two views remain separate, as do demos of different lengths. Temporal and
view encodings are added by [GlobalTaskPerceiver](GLOBAL_CONTEXT.md); this cache
contains only frozen descriptors. Progress is `frame_id / (demo_length - 1)` (zero for a
single-frame demo), not the progress of the live rollout.

Join a local row to its complete global sequence with:

```python
demo_id = int(memory[task]["demo_ids"][local_index])
global_demo = global_cache["demonstrations"][demo_id]
```

To reproduce the support selection, pass
`--support-manifest outputs/gl_vla/support_gos/support_manifest.json` to a new
build with the same dataset paths/order and a new output directory. The saved
selection overrides `--seed` and `--num-trajs-per-task`; extraction strides
can still be chosen independently. Preserve the selection for matched baseline
and GL-VLA runs. A complete build has both tensor files, not just a manifest.
