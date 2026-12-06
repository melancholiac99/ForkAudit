# E checkpoint storage recovery

On 2026-12-06 the first E formal process exited at the final checkpoint preflight. The inherited preflight required 40 GiB free. The checkpoint directory was empty after exit. There were 49 completed optimizer-step log entries and 50 feedback entries. The failed attempt remains in conditional-mechanism/E/formal.failed-storage-step50 on the run disk and must be counted separately for resource accounting; its logs must not enter the successful run's task or training statistics.

The matching historical final checkpoint used 6.7 GiB and its export 3.4 GiB. The launcher now checks 12 GiB free before formal rollout and supplies the same storage floor to checkpoint saving. Available capacity at restart was 39.68 GiB. The verified E smoke and frozen diagnostics are reused. E formal restarts at the initial student with byte-identical argv.json. F remains ineligible under the registered match criterion.
