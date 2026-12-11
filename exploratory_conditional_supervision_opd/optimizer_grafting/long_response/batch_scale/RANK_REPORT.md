# Does magnitude order transfer across prompts?

Two disjoint 64-question gradient batches swap rankings and share 32 held-out Base trajectories.
The contrasts below average swaps before paired question bootstrap. They are conditional on this split.

- Borrowed minus random: [0.02168259600593513, 0.019922424145981922, 0.023518240554342956] (estimate, 95% interval).
- Borrowed minus original: [-5.461094510729985e-06, -1.3705325524824707e-05, 3.4203853443649222e-06].
- Recovery of the original-minus-random gap: 0.9997481980757689.

[Protocol](PROTOCOL.md) · [Per-prompt outcomes and block audits](rank_transfer.json).
