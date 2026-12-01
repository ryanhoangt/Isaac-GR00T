# History modulation for RA-VLA

## Unit 1: reusable model core

Unit 1 ported `gr00t/model/action_head/memory.py` byte-for-byte from the
Isaac-GR00T memory-only `FrameSamp+Modul` baseline. It reuses
`MemoryFeatureEncoder`, split-half RoPE, one-KV-head memory attention and
RMSNorm-based scale/shift modulation. It does not introduce a separate encoder
per benchmark or change frozen feature extraction.

Each DiT block first performs its original attention/residual operation. Its
hidden tokens then query the encoded visual history. The attended history
produces per-token scale and shift, modulating the FFN input:

```text
history_tokens = MemoryFeatureEncoder(cached_images, position_features)
context = MemoryAttention(hidden_states, history_tokens, valid_mask)
scale, shift = Projection(context)
ff_input = RMSNorm(hidden_states) * (1 + scale) + shift
hidden_states += original_FFN(original_LayerNorm(ff_input))
```

The existing timestep-conditioned normalization and pretrained FFN LayerNorm
remain in place. The proposal's AdaLN-style integration is specifically this
RMSNorm-based implementation inherited from the memory-only baseline.

The same modules attach to both vanilla `DiT` and `RAVLADiT` using
`enable_memory(fusion_config)`. In RA-VLA, both the interleaved self-attention
blocks and the query/retrieval attention blocks receive the query history.
Retrieved feature/action routing, pairwise context assembly and retrieval
replacement remain the existing RA-VLA operations. `ret_random=True` replaces
retrieval while keeping query history unchanged and at the query batch size,
independently of the number of retrieved segments K.

The shared DiT entry validates geometry, device/dtype, boolean masks, nonempty
prefixes and finite valid tokens once per pass. Padded nonfinite memory tokens
are masked before attention. The caller must also sanitize raw padded image
and position features **before** running the feature encoder; high-level policy
wiring will reuse the existing history dataset and masking contract in unit 2.

With memory disabled, no new weights or random draws are introduced. Existing
current-only and naive-concat policies continue through the same path. Enabling
memory adds modules in place, preserves existing parameter objects/values and
is idempotent for an identical configuration. Diffusers config reconstruction
and weight save/load preserve late-enabled modulation.

## Configuration

`memory_config` here describes **policy fusion**, not a replacement for the
saved retriever/data-cache configuration. Use a deep copy of the history
configuration, set `integration_type: modulation`, and require
`memory_token_dim`/attention heads to match the DiT inner width. For N1.5 this
is 1,536, while the cached image width remains 2,048. Existing history caches,
retriever weights and bank keys are unchanged by this policy-fusion choice.

The model core accepts encoded `memory_tokens` and a boolean `memory_mask`.
Unit 2 adds the policy-level `--history-integration concat|modulation` option,
training/inference plumbing, checkpoint/resume bindings and online serving.
Fresh history runs default to concat; resume infers the saved mode when omitted.
Current-only policies cannot select modulation. Existing concat checkpoints
without an explicit mode field retain their original behavior.

The next policy experiment will keep the existing BC + retrieval-adherence
loss. Counterfactual history and memory-adherence loss are deferred. This
allows a matched-retriever/bank comparison of concat versus modulation before
adding another objective.

## Validation

CPU tests cover the reference attention/RoPE/RMSNorm formula, optional position
encoding, gradient flow into the encoder and every RA-VLA modulation block,
K=1/3, both retrieval-replacement settings, interleaved/noninterleaved blocks,
padding invariance, history sensitivity, source-input preservation, invalid
configs/inputs, unchanged pretrained parameters and strict config/weight reload.
The new core and existing history-policy/retriever/serving/training suites pass
81 tests; another 29 original RA-VLA training/serving cases also pass, for 110
tests total. Twelve independently captured pre-port cases have bitwise-equal
weights, outputs, losses and actions after the port for current-only/naive-concat
heads and memory-disabled vanilla/RA-VLA DiTs.

A GPU smoke on allocation 67919 loaded the trained 20k checkpoint's complete
16-layer DiT weights, then added the memory encoder/modulators. It used two real
cached causal prefixes through frames 0/127 (16/512 valid history tokens), K=3,
BF16 and two optimizer steps. Every modulation block received finite nonzero
gradients, encoder weights changed, padding was inert and strict reconstruction
reproduced outputs exactly. Peak memory was 3.827 GiB allocated / 4.194 GiB
reserved. The original DiT weights were frozen for this core smoke.

That GPU test used synthetic action hidden tokens and a synthetic objective;
these numbers are **not** full policy training VRAM or task-performance results.
Full policy train/inference validation belongs to unit 2. Runtime evidence is
in the ignored `outputs/libero_mem_modulation_unit1/` directory:
`legacy_parity.json` and `gpu_validation.json`.

## Unit 2: policy training, inference and serving

In modulation mode, `RAVLAActionHead` detaches cached history, sanitizes padding
before projection and runs `MemoryFeatureEncoder` once. Training reuses its
encoded memory for the normal and retrieval-replacement forwards; inference
reuses it across all denoising steps. Query history never enters the retrieved
candidate batch or changes when the retrieval-adherence counterfactual swaps
retrieved context. Current camera/language features retain their existing path.

The loss remains exactly the existing flow-matching BC plus RA-VLA retrieval
margin loss. There is no memory-adherence term. The action head, memory encoder
and all modulation blocks train; the VLM and retriever stay frozen. New memory
weights use the baseline initialization via explicit `reset_parameters` calls
after loading the base pretrained checkpoint. Reload/resume never resets them.

Checkpoints record `ravla_history_integration` and, for modulation,
`ravla_history_fusion_config`. `ravla_history_config` and the history-training
sidecar remain the original retriever/cache geometry. Policy protocol version 3
binds modulation separately; concat retains protocol version 2. Optimizer resume
rejects a changed mode and accepts older concat states without the new field.
Switching fusion requires a fresh policy run, while the same retriever/banks
can serve either architecture.

The existing serving command reconstructs the saved mode automatically. It
checks checkpoint fusion against policy protocol and original support-key
history, then supplies the same online causal prefix to both streams. The
modulation RPC/source contract records policy fusion and implementation hashes;
legacy concat contracts remain unchanged. Eval/resume uses the existing client.

### Prepare the full VT training bank

The completed retriever is `outputs/retriever/libero_mem_hn_vt_fold_a_s42`.
Unit-2 smoke validation created a **capped** training bank named
`libero_mem_train_modulation_unit2_smoke` (270 candidates); it is not the full
training bank. The full support bank `libero_mem_support.pt` / `.json` has
already been rebuilt with VT keys: five banks, 15 demos and 1,341 candidates.
Both reused the original frozen payload bitwise and the existing feature caches.

Before full training, build the uncapped 6,245-candidate training bank once:

```bash
cd /mnt/data/vhoangth2/repos/Isaac-GR00T-RA-VLA
MODULATION_GPU_JOB_ID=67919
GR00T_PY=/home/vhoangth2/miniconda3/envs/gr00t/bin/python
RETRIEVER=outputs/retriever/libero_mem_hn_vt_fold_a_s42
AUX_ROOT=/mnt/data/vhoangth2/repos/Isaac-GR00T/demo_data/libero_loso_clean

srun --jobid="$MODULATION_GPU_JOB_ID" --overlap --ntasks=1 --cpus-per-task=3 --mem=40G \
  --chdir="$PWD" \
  env PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 \
      OPENBLAS_NUM_THREADS=1 USE_TF=0 USE_FLAX=0 HF_HUB_OFFLINE=1 \
      NO_ALBUMENTATIONS_UPDATE=1 TOKENIZERS_PARALLELISM=false \
  "$GR00T_PY" -u -m scripts.rag.libero_mem \
    --stage training-memory --fold A --seed 42 \
    --retriever-path "$RETRIEVER" --auxiliary-root "$AUX_ROOT" \
    --reuse-memory outputs/retriever/libero_mem_history_fold_a_s42/libero_mem_train.pt \
    --num-trajs-per-task 3 --frame-stride 4 --batch-size 4 \
    --gpu-memory-fraction 0.15
```

This writes `$RETRIEVER/libero_mem_train.pt` / `.json`, copying about 21 GiB of
payload plus new learned keys. Do not rebuild an already completed bank. For a
different retriever, rebuild its training/support keys using the same recipes
and support selection; changing policy fusion alone needs no rekeying.

### Full fold-A modulation training

Initialize the variables above in the training terminal. Choose a GPU allocation
with sufficient free memory for the desired batch. Full-bank batch-32 VRAM has
not been measured in this unit; the validation below uses a capped bank/batch 2.

```bash
POLICY=outputs/ravla/libero_mem_hn_vt_modulation_fold_a_s42

srun --jobid="$MODULATION_GPU_JOB_ID" --overlap --ntasks=1 --cpus-per-task=4 --mem=48G \
  --chdir="$PWD" \
  env PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 \
      OPENBLAS_NUM_THREADS=1 USE_TF=0 USE_FLAX=0 HF_HUB_OFFLINE=1 \
      NO_ALBUMENTATIONS_UPDATE=1 TOKENIZERS_PARALLELISM=false \
  "$GR00T_PY" -u -m examples.Libero_Mem.policy_training \
    --fold A --retriever-path "$RETRIEVER" --auxiliary-root "$AUX_ROOT" \
    --history-integration modulation --output-dir "$POLICY" \
    --max-steps 40000 --save-steps 10000 --batch-size 32 \
    --num-workers 2 --seed 42 --k 1 --margin 0.01 --lambda 0.1 \
    --wandb-mode offline
```

The original 50/50 mixture and primary-epoch BC sampler are unchanged. To train
the matched VT+concat ablation, select `--history-integration concat` and a fresh
policy output directory, keeping all other settings and the same banks.

Append `--dry-run` for metadata/provenance planning. For resume, append
`--resume-from-checkpoint "$POLICY/checkpoint-10000"` (or another complete
checkpoint), retaining the original total 40k budget and recipe. The mode can
be omitted on resume and will be inferred; an explicit conflicting mode fails.
Logs, W&B offline files and 10k/20k/30k/40k checkpoints follow the existing policy
layout. `completed.json` records encoder/modulator updates and frozen-module checks.

Serve a complete modulation checkpoint using the same
[history-policy eval commands](HISTORY_POLICY.md#commands), replacing checkpoint,
retriever, server ID and eval output. Use this retriever's `libero_mem_support`
bank. No serving-mode flag is needed; geometry and fusion come from the checkpoint.

### Unit-2 validation

Regression tests cover both policy fusions, unchanged loss arithmetic, one-time
memory encoding, gradients and cache detachment, padded NaN/Inf invariance,
history sensitivity, full HF checkpoint roundtrip, legacy concat loading,
resume-mode rejection and serving-mode/cache provenance. The combined relevant
suite passes 143 tests; lint, formatting and scoped diff checks pass. Twelve pre-port
current-only/concat/DiT cases still match weights/outputs/loss/actions bitwise.

A real GPU run on allocation 67919 used the completed VT retriever, five training
datasets, two spawned workers, batch 2 and the explicit 270-candidate capped
bank. It completed two optimizer steps and checkpoints 1/2. Encoder and modulator
weights changed; VLM/retriever remained frozen with no gradients. Resume from
checkpoint 1 reproduced step 2's loss, learning rate and logged gradient norm
exactly. BF16 training generally need not be bitwise reproducible across hardware.
Peak memory was **15.669 GiB allocated / 16.649 GiB reserved**. These are small-batch
smoke measurements, not full-bank batch-32 estimates.

The serving entry point loaded checkpoint 2 and the full 1,341-candidate VT support
bank with mode auto-detection. Four real demonstration prefixes through frames
0/3/19/35 supplied 16/64/320/512 valid tokens. Instrumented query retrieval and
policy received the expected shared prefix; memory encoded once per request
and was reused for four denoising steps. Physical actions matched direct
inference with the same live prefix bitwise, and a new episode reset memory.
Peak allocated/reserved memory was **10.008/10.057 GiB**. These are teacher-forced
controller checks, not simulator success-rate measurements.

Artifacts are under `outputs/libero_mem_modulation_unit2/`, including
`training_validation.json` and `online_validation.json`. The helper runs are
bounded smoke jobs; full 40k training has not been launched.
