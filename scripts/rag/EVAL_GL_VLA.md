# Evaluate GL-VLA on held-out LIBERO-Long

Serving uses the trained policy with a cache of global tokens. Encode **each
of the three support demos separately**, once. At each action query, top-1
retrieval selects a local segment and the tokens of that segment's source demo.
There is no Perceiver forward during rollout, and the delta decoder is unused.

Wait until the selected checkpoint has finished saving. The examples below
use the full run's `checkpoint_3`; another completed checkpoint also works,
but needs its own global token cache.

## Prepare Long support features

Use the same frozen base backbone/retriever and GOS normalization as training.
Long demos are support context only: no fitting, optimizer updates or checkpoint
selection uses Long here.

```bash
cd /mnt/data/vhoangth2/repos/Isaac-GR00T-RA-VLA
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false NO_ALBUMENTATIONS_UPDATE=1
export HF_HUB_OFFLINE=1 USE_TF=0
policy_python="$HOME/miniconda3/envs/gr00t/bin/python"
data_root="$PWD/ra-vla-official-assets/ravla_code/ravla_code_no_model/datasets"
base="/mnt/data/vhoangth2/pretrained-weights/GR00T-N1.5-3B"
retriever="$PWD/ra-vla-official-assets/libero_gos"
checkpoint="$PWD/outputs/gl_vla/gos_base_seed42/checkpoint_3"
support="$PWD/outputs/gl_vla/support_long_base"
tokens="$PWD/outputs/gl_vla/global_tokens/gos_base_seed42_checkpoint3_long.pt"

srun --jobid=69764 --overlap --ntasks=1 --cpus-per-task=4 --gres=gpu:1 \
  "$policy_python" -u -m scripts.rag.build_support_memory \
  --dataset-paths "$data_root/libero_10" \
  --checkpoint-path "$base" --retriever-path "$retriever" \
  --metadata-path "$checkpoint/metadata.pt" --output-dir "$support" \
  --num-trajs-per-task 3 --frame-stride 4 --global-frame-stride 4 --seed 0
```

This bank can be reused across checkpoints that share the frozen sources and
normalization. The builder refuses to overwrite existing output.

## Precompute learned global tokens

```bash
srun --jobid=69764 --overlap --ntasks=1 --cpus-per-task=4 --gres=gpu:1 \
  "$policy_python" -u -m scripts.rag.precompute_global_tokens \
  --checkpoint-path "$checkpoint" --support-dir "$support" \
  --output-path "$tokens" --device cuda:0 --batch-size 1
```

Only the Perceiver component is loaded, not the full VLA. The output contains
per-demo `[16, 512]` tokens, source IDs and checkpoint/bank identity metadata.
Existing token files are preserved. Generate a fresh file for a different
checkpoint. Serving rejects a cache whose checkpoint, support bank, source
IDs, camera order or normalization does not match.

Encoding/serving use FP32 head weights with BF16 autocast, matching training.
The loader restores saved FP32 head weights directly from safetensors instead
of first rounding them through BF16. The frozen backbone retains its BF16
initialization, including the original buffer precision. Single and sharded
safetensors checkpoints are supported. `--device cpu` is also available for
precompute; use the deployment GPU/backend for closest numeric agreement.

## Run LIBERO rollouts

```bash
srun --jobid=69764 --overlap --ntasks=1 --cpus-per-task=4 --gres=gpu:1 \
  bash scripts/eval_ravla_libero.sh \
  --subset long --checkpoint-path "$checkpoint" \
  --support-dir "$support" --global-tokens-path "$tokens" \
  --retriever-path "$retriever" --trials 20 --port 8197 \
  --startup-timeout 600 --inference-timeout-ms 120000 \
  --run-name gl_vla_gos_base_seed42_long20
```

`support-dir` selects its `memory.pt`; do not mix it with a released memory or
`--memory-name`. Use `--task-ids 0 --trials 1` for one task/trial when the bank
covers that task. GL-VLA currently requires `--k 1`. The retriever defaults to
the bank's recorded source when omitted. Local RA-VLA commands remain valid
without the two global options.

The shared-server parallel runner accepts the same flags:

```bash
srun --jobid=69764 --overlap --ntasks=1 --cpus-per-task=4 --gres=gpu:1 \
  "$policy_python" -u -m scripts.rag.eval_libero_parallel \
  --subset long --checkpoint-path "$checkpoint" \
  --support-dir "$support" --global-tokens-path "$tokens" \
  --trials 20 --workers 5 --port 8198 \
  --startup-timeout 600 --run-name gl_vla_gos_base_seed42_long20_parallel
```

Both runners save the launched commands, server/eval logs, rollout videos and
`rollouts/summary.json`. Use a new run name/output directory for each evaluation.
`--dry-run` checks paths and prints commands without launching models or LIBERO;
the server performs checkpoint/cache content validation at startup.

For direct serving, `scripts.rag.4_serve_ravla` takes `--checkpoint-path`,
`--retriever-path`, `--support-dir` and `--global-tokens-path`. Its `server_info`
endpoint reports the checkpoint and token cache used. Cached tokens are
inference-only; training continues to use raw frozen descriptors with gradients
through the Perceiver.
