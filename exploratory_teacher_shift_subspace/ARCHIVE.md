# Experiment archive

REPORT.md contains the main results. The eval files contain the paired statewise KL data; states.json maps them to prompts, folds and trajectory positions. The oracle files contain the separate coefficient-fitting diagnostic. recovery.png shows Euclidean projection recovery.

The full-precision basis files are stored on the experiment volume at /mnt/data3/ForkAudit/teacher-shift-subspace/ and packaged in /mnt/data/teacher-shift-bases.zip. Per-file SHA-256 and size are in bases_manifest.json. Use the pinned parent experiment inputs and model revisions to reproduce them with run.sh. After extracting the earlier independent-rollouts archive to its experiment directory, run bash run.sh, then python oracle_gate.py and python summarize.py in the Transformers environment.
