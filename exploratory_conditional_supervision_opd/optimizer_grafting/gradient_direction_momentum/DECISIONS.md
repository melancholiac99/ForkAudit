# Run decisions

Two GPUs are available. Keep the global batch, native clipping and data/sampling settings from the four-GPU reference. Keep the original per-device token limit initially. Keep all checkpoints and one sequential temporary evaluation export on data5 after removing regenerable caches from finished experiments. The fixed-prefix pass uses the actor's native forward on a frozen diagnostic panel with Base and teacher reference values formed offline. The historical primary comparison retains the original Momentum scores and question pairing.

The two GPUs are connected through a PCIe host bridge. The live NCCL probe showed that the default shared-memory transport was slow on this instance. To reduce communication time, save the original vLLM rollout RNG and request counters at step 10, wait for its complete native checkpoint and then compare the candidate transports with the training GPUs idle. Resume from the same model, first moment, trainer RNG, scheduler, loader cursor and captured vLLM state. Record the chosen transport, the resume and the actual step timings in the experiment archive.

To return the preregistered endpoint sooner, evaluate the completed step-25 checkpoint first, then steps 10 and 50. Prefix any interim step-25 summaries with `primary-`. The complete archive requires all 24 original evaluation shards and keeps the original checkpoint order.
