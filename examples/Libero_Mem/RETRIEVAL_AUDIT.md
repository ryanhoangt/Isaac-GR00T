# LIBERO-Mem retrieval audit

To browse saved queries and compare current/history/VT/VTA top-K observations
interactively on CPU, use the shared
[retrieval viewer](../../scripts/rag/RETRIEVAL_VIEWER.md#compare-libero-mem-retrievers):

```bash
bash scripts/visualize_ravla_retrieval.sh --server.port 8501 -- \
  --audit-dir outputs/libero_mem_retrieval_audit_hn_fold_a_s42
```

Compare frozen current-only and FrameSamp history retrievers without training a
policy or changing their checkpoints. The pilot trains on task fold A and probes
held-out task fold B using successful Full demonstrations, not Raw test rollouts.

`scripts/rag/audit_libero_mem_retrieval.py` reuses the production support banks:
three demos per task, stride four, 1,341 total candidates. Query selection is
deterministic (seed 42): five other demos per task, excluding every support
initial-state fingerprint. Up to six frames per completed-placement ordinal are
selected, excluding +/- two frames around progress changes and requiring a full
16-step future expert action chunk. This yields 25 demos and 563 query frames.
Labels select evaluation frames and score retrieval; they never enter the model.

## Label and source validation

The benchmark's `mem_3_refine_demonstration.py` records the robot's completed
subgoal annotation into both cameras' `metainfo.json` entries before each action.
We check exact initial-state identity, instruction, successful-demo status,
camera agreement, annotation lengths, and monotonic ordinal progression without
skips. Converted state/action vectors must equal source Full vectors after the
existing float32/gripper conversion. `validate-rgb` checks first/middle/last RGB
frames in both cameras for all 40 selected demos, applying the converter's
`canonical_rgb` orientation and allowing MP4 compression (MAE <=8/255).

These labels count completed placements. They do **not** identify lift/place
primitives, all object/goal roles, action equivalence, or every valid alternative
plan. Call the metric **Progress Hit**, not fine-grained Phase Hit. A progress
mismatch is not automatically a harmful policy retrieval or a hard negative.

## Metrics and controls

- Progress Hit@K: any retrieved top-K frame has the same completed-placement
  ordinal as the query. Multiple support frames can be acceptable. Oracle
  coverage measures whether any such candidate exists in the task bank.
- Wrong-cycle@1: ordinal mismatch on counting tasks T4/T6. A second version uses
  queries whose top-ten frozen visual neighbors contain both matching and
  different progress labels. This subset uses a fixed descriptor: concatenate
  the two camera-wise means of the frozen pre-LLM image tokens, then L2 normalize.
  It is a reproducible mixed-progress visual neighborhood, not human-certified
  perceptual aliasing.
- Action regret@1: seven-channel, 16-step action MSE minus the minimum MSE over
  full-chunk-valid candidates. Actions use the retriever's **training** min-max
  normalization. End-of-demo candidates remain in retrieval rankings; their
  action errors are unavailable. `action_valid_top1` records the denominator;
  the common-valid comparison uses the intersection across all compared rankings
  (five in the original pilot, eleven in the VT/VTA extension).
  This is an expert continuation proxy, not a success metric.
- Reversed past: reverse historical image-to-time assignments, preserving the
  latest observed frame, positions, masks, current image/text tokens and support
  keys. Reversing image and position tokens together would not test temporal
  association. This corruption is a sensitivity diagnostic, not a retrained
  ablation or physically plausible counterfactual.
- Repeated current: replace each historical pooled image with the latest
  observed pooled image, keeping the observed times/masks and candidate keys.
  This removes past visual content while retaining elapsed-time information.
- Elapsed time: nearest support frame by **absolute observed frame index**;
  stable bank-row ties. It never uses the query episode's future length. This
  diagnoses how much progress can be predicted from demonstration timing alone.

The primary diagnostic ranks normalized keys/queries with FP32 cosine scores and
stable bank-row ties. Separately record exact serving-style BF16 dot products
and GPU `topk(1)` (including tie behavior), plus unnormalized FP32 dot products.
These comparisons separate cosine normalization from score-precision effects.
`topk(5)` is diagnostic; the deployed policy uses K=1. Its tie behavior may differ
from `topk(1)`, so each is computed independently.

Compute query means within each demo, then demo means within each task, then a
task macro average. The 95% paired bootstrap resamples query demos within fixed
tasks (1,000 draws); frames from the same demo are not independent bootstrap
units. Intervals quantify demo variation on these five tasks, not uncertainty
over all possible tasks or retriever training seeds.

## Running

From the RA-VLA repository, with allocation 67919 available:

```bash
AUDIT=outputs/libero_mem_retrieval_audit_fold_a_s42
audit() {
  srun --jobid=67919 --overlap --ntasks=1 --cpus-per-task=2 --mem=32G \
    --chdir="$PWD" \
    env PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 USE_TF=0 USE_FLAX=0 \
    HF_HUB_OFFLINE=1 NO_ALBUMENTATIONS_UPDATE=1 TOKENIZERS_PARALLELISM=false \
    /home/vhoangth2/miniconda3/envs/gr00t/bin/python -u \
    -m scripts.rag.audit_libero_mem_retrieval "$@" --output "$AUDIT"
}

# Choose a fresh AUDIT directory for a new query selection.
audit prepare
audit validate-rgb
audit cache
audit infer --batch-size 4 --gpu-memory-fraction .18
audit report
```

`prepare` refuses existing output. `cache` resumes verified episode features;
`infer` resumes complete per-demo records with the same plan/version. Keep the
batch size fixed when resuming: BF16 feature extraction can be batch sensitive.
`report` requires every planned query/model and the RGB validation, and can run
again without GPU inference. Run one writer per audit output directory.

The plan fingerprints metadata and trained checkpoint files. Reports also hash
the support tensors and audit code. Existing support payloads are checked
bitwise between the two banks; current-key reconstruction is checked against
stored keys. Frozen query vision features use the existing cache implementation
and validate its encoder signature. No training caches, model weights, support
banks or policy training code are modified.

Outputs include `plan.json`, resumable `query_features/`, per-demo observations,
per-task candidate identities/descriptors and validation, `summary.json` with
task metrics/CIs/denominators, `RESULTS.md`, `retrieval_metrics.{png,pdf}`, and a
contact sheet of counting improvements and regressions. Results are preliminary:
one task fold, one retriever seed and teacher-forced demonstrations. On-policy
retrieval and the complementary task fold are separate experiments.

## Matched VT/VTA extension

Extend the completed pilot into a **fresh** output directory. This preserves its
25 query demonstrations, 563 query frames, 1,341 support candidates, visual
descriptors and frozen query features. The reference output is read-only;
`cache` reports reuse rather than copying or linking it. Keep the reference
directory available when reproducing the extension.

Each extra checkpoint must already have a complete `libero_mem_support.pt/json`
with the original three-demo, stride-four support identities and order. These
are held-out support banks, distinct from the policy training banks. All four
retrievers must use the same frozen backbone and training normalization; all
history retrievers must share the same history geometry. The extension verifies non-key support payloads bitwise and
reconstructs sample current/history keys against stored keys before scoring.

From the RA-VLA repository, reuse the `audit` function above:

```bash
AUDIT=outputs/libero_mem_retrieval_audit_hn_fold_a_s42
audit prepare \
  --reference-audit outputs/libero_mem_retrieval_audit_fold_a_s42 \
  --extra-history \
    hn_vt=outputs/retriever/libero_mem_hn_vt_fold_a_s42 \
    hn_vta=outputs/retriever/libero_mem_hn_vta_fold_a_s42
audit cache  # verifies and reuses the reference cache; no GPU extraction
audit infer --batch-size 4 --gpu-memory-fraction .13
audit report --bootstrap 1000
```

Both variants use 1,000 steps, seed 42 and 31,936 additional negative observations;
VT mines visual/temporal negatives and VTA additionally gates on expert action
continuation disagreement. The original DTW positives remain in training. No
progress/cycle annotation is used by either miner or retriever. The original
naive run used six data-loader workers versus four for both mined runs, so
training augmentation streams are not strictly paired against naive history.

The completed extension has eleven rankings: current-only, elapsed time and
three history retrievers, each evaluated with full history, repeated current
image and reversed past images. All 2,815 original query/ranking records were
reproduced exactly, including candidate identities and raw action metrics.
`validation.json` records this comparison. The all-ranking action-valid
intersection becomes **492** queries, versus 496 in the original five-ranking
audit. Every row's common-valid action regret is recomputed on 492 queries;
do not compare those regrets directly to the old 496-query values.

| Retriever | Progress Hit@1 | Progress Hit@5 | Wrong-cycle@1 | Action regret@1 (492 queries) |
|---|---:|---:|---:|---:|
| Current-only | 58.15% | 87.60% | 68.23% | 0.14323 |
| Naive history | 86.24% | 95.60% | 16.08% | 0.11744 |
| History + VT | 85.12% | 95.36% | 15.39% | 0.11450 |
| History + VTA | 85.69% | 95.36% | 15.39% | 0.11518 |

Neither mined variant establishes an overall gain over naive history on this
pilot. Paired Hit@1 differences are -1.11 percentage points for VT (95% interval
[-2.55, +0.50]) and -0.54 for VTA ([-1.62, +0.75]). The small action-regret
improvements also have difference intervals containing zero. T6/T8 improve
slightly while T10 regresses. VTA versus VT is +0.57 Hit@1 points ([-0.08, +1.23])
with slightly higher regret, so the action gate has no clear overall advantage.
Under serving-style BF16 ranking, naive/VT/VTA Hit@1 is 83.41/81.18/81.48%.

`summary.json` contains all paired differences, per-task metrics and denominators;
`RESULTS.md` includes ranking sensitivity and the paired intervals. The figures
are `retrieval_metrics.{png,pdf}`, `history_controls.{png,pdf}` and
`serving_ranking.png`. The extension's observed GPU peak was 5.25 GiB allocated
at batch four. The original audit remains unchanged.
