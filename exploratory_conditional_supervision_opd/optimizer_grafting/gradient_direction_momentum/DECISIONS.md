# Run decisions

Two GPUs are available. Keep the global batch, native clipping and data/sampling settings from the four-GPU reference. Keep the original per-device token limit initially. Keep all checkpoints and one sequential temporary evaluation export on data5 after removing regenerable caches from finished experiments. The fixed-prefix pass uses the actor's native forward on a frozen diagnostic panel with Base and teacher reference values formed offline. The historical primary comparison retains the original Momentum scores and question pairing.
