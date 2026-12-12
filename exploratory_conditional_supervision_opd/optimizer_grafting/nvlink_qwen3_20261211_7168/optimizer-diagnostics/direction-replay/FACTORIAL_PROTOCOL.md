# 2×2 frozen direction replay: momentum × coordinate preconditioning

Status: implementation and prospective protocol, not experimental results.
Purpose: separate the local directional effect of historical first-moment
aggregation from coordinate-wise second-moment division. Reuse the existing
Qwen3-1.7B / 4B-RL 7168 replay, without new rollouts or training runs.

## Four arms (same checkpoint and current clipped gradient)

Let m and v be the shared archived moments advanced once with the current
source-fold gradient g, and D = sqrt(v_hat) + eps. Each logical tensor uses
the same radius eta * ||m_hat / D||_2, with the same decoupled decay.

| Arm | History in numerator | Coordinate preconditioning | Direction |
|---|---|---|---|
| sgd | no | no | g |
| momentum | yes | no | m_hat |
| precond_grad | no | yes | g / D |
| adam | yes | yes | m_hat / D |

Norm matching removes the scalar bias correction from the direction. The
momentum arm equals the original Grafting replay. precond_grad is RMSProp-style
only in direction; this is NOT a standalone RMSProp history. No arm is a
standalone SGD training run. An absent current direction with nonzero Adam
radius makes strict matching impossible; fail rather than silently omit it.

## Inputs and outcomes

Reuse the exact fixed Base panel, frozen Top16 support and teacher signal,
FP32 weights/matmul/updates, FP64 objective reductions, two original length-balanced
16-question folds, FSDP layout and moments. At each anchor, compute gradients
once per fold, update and score the opposite fold, then swap. Base is a sanity
check only (no history). Primary anchors: AdamW and Grafting at 10 and 25.
No need to run step 50 unless a subsequent scientific question warrants it.

Report the four finite held-out gains, both folds separately, pre-decay
logical-tensor norm matching, actual FP32 displacement and adaptive descent
cosine to the held-out loss gradient (opposite fold gradient clipping
changes its scale only). Report the four simple paired contrasts and the
interaction (momentum effect without preconditioning minus with it).
Use token-weighted gains and 10,000 paired question bootstrap draws stratified
by fold. Intervals are conditional on the source-fold gradients, panel and
checkpoint; multiple comparisons are exploratory, not training-seed CIs.
The original two-arm results are checked per question before accepting a new
result. Base checks the equivalence of the no-history direction pairs.

## Run on the experiment server

In this directory, set RUN to the existing 7168 run directory, not the
new 2048 Momentum run, and PY to the original direction-replay Python.
The original layout.json, results.json, replay.py and preflight_replay.py are
reused. frozen.pt must be present; if absent regenerate it with the original
replay.py --freeze, which needs the local Base and teacher weights.

    $PY factorial_replay.py --self-test
    CUDA_VISIBLE_DEVICES=0 $PY factorial_replay.py "$RUN" --anchor base --checkpoint 0
    CUDA_VISIBLE_DEVICES=0 $PY factorial_replay.py "$RUN" --anchor adam --checkpoint 10
    CUDA_VISIBLE_DEVICES=0 $PY factorial_replay.py "$RUN" --anchor graft --checkpoint 10
    CUDA_VISIBLE_DEVICES=0 $PY factorial_replay.py "$RUN" --anchor adam --checkpoint 25
    CUDA_VISIBLE_DEVICES=0 $PY factorial_replay.py "$RUN" --anchor graft --checkpoint 25

These are intentionally serial commands. After Base passes, independent
anchors may be run on different idle GPUs only if CPU RAM and disk bandwidth
allow (each worker caches two full FP32 gradients on CPU and mmaps optimizer
shards). Do not interfere with ongoing AIME evaluations. Each result is
written atomically to factorial-results/{anchor}-{checkpoint}.json. Existing
training code, checkpoints and original replay results are unchanged.

## Decision rule

A positive momentum contrast supports a local benefit of using historical
first-moment information at that anchor and norm. A positive
remove-preconditioning contrast supports a local benefit of removing coordinate
division at that anchor. Both may hold, neither may hold, or effects may
depend on the history. A zero-crossing interval is inconclusive, not
equivalence. Do not force an ordering or infer long-term AIME gains from this
test. Do not initiate further experiments automatically based on the result.
