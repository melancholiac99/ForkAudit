# Pre-outcome implementation decisions

Use the published student-support ratio-loss branch. Keep identical native chat serialization for generation and both scorers. Retain the original DAPO instruction. Remove exact normalized duplicates, identifiable benchmark overlap (word/symbol 5-gram Jaccard ≥.65 or containment ≥.85 with at least 25 distinct shingles), and prompts longer than 1,024 tokens. Take the 100 held-out questions with NumPy seed 42 and use retained source order. Repeat that same order when 300 updates exceed one pass. This changes the prompt stream relative to the original release.

For project evaluation adopt the authors' evaluation temperature/top-p and the requested sample counts and token budgets, with paired per-question seeds. CPU flash/throughput predictions would not validate the four-card training stack. No GPU has been booked for the CPU stage.

## Metric naming in the running Top-16 baseline

The released logger copies the negative summed Top-16 advantage into a field named `distill/reverse_kl_full_vocab`. In this run its support is the student top 16. Use `distill/reverse_topk_surrogate` for the training curve and the separately measured fixed-prefix `student_teacher_RKL` for full-vocabulary reverse KL. Preserve the raw logs.
