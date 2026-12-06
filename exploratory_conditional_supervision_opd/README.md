# Reproduction

Use the experiment server with the pinned short-prefix backend, models, diagnostic rollout and Gaussian basis. The original training and evaluation Python environments are recorded in train.py and run_sequence.py. The historical evaluation environment is stored in the read-only math-opsd/conda-env.sqfs image on the data disk. Validate the three inputs listed in input_hashes.txt. From the repository root run the following commands in the training environment.

```bash
python exploratory_conditional_supervision_opd/test_objective.py
python exploratory_selfrl_opd/test_objective.py
python exploratory_conditional_supervision_opd/frozen.py
python exploratory_conditional_supervision_opd/run_sequence.py
```

The sequencer verifies each smoke, launches fresh formal models, exports step 50, generates long-form benchmark shards and checks receipts before aggregation. Large run artifacts are stored under /mnt/data3/ForkAudit/fork-branched-opd/conditional-supervision. Short-prefix-opd/evaluation supplies the paired reference trajectories for Base and A. No earlier conditional-resampling or conditional-mean model is used.
