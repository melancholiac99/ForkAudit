# Run BPM-FKL and Mass-FKL on two A100 40 GB GPUs

Use the parent directory's pinned models, DAPO source and BPM checkout. The training venv in the parent README supplies torch, Transformers and vLLM. Set BPM_MASS_ROOT to a fresh directory with at least 180 GiB for temporary and restart files. Set PYTHONPATH to the absolute parent bpm_mass directory for the vLLM worker. Copy engine/first.out.json and engine/Base-eval.out.json from the historical run to the same relative paths under the new root. fit.py checks both hashes before the first update. The historical Base suffixes and grades remain in /mnt/data4/ForkAudit/bpm-mass/long-budget.

Run the following commands from this directory with the training venv on PATH. Keep the engine active during the two arms. It shares the second card with the frozen teacher. GPU_PYTHON overrides the interpreter used by the shell scripts.

```bash
export BPM_MASS_ROOT=/mnt/data5/ForkAudit/bpm-mass-fkl
export PYTHONPATH="$(cd .. && pwd)${PYTHONPATH:+:$PYTHONPATH}"
python -m unittest -v test_fkl
CUDA_VISIBLE_DEVICES=1 python -u engine.py
```

After engine-ready.json appears, use a second shell with the same environment to run the following commands.

```bash
CUDA_VISIBLE_DEVICES=0,1 bash train_both.sh
python -m pip install --target "$BPM_MASS_ROOT/grader" --no-deps math-verify==0.8.0 latex2sympy2-extended==1.10.2 antlr4-python3-runtime==4.13.2
bash finish.sh
```

The initial run saved every tenth update. After the step-37 recovery, every fifth update saves resume.pt, which records all FP32 master weights, first and second moments and the step number. An interrupted arm can restart from that file. Request keys include the active BF16 weight digest. The engine verifies model parameters after transfers. Check engine logs and any request-specific error before retrying failed work. The first updated model has to pass the local gradient checks in fit.py before advancing. The Base regrade must reproduce both historical budgets on all 468 problems.

Long-budget evaluation uses both available cards, or runs the two arms sequentially on a single available card when another workload occupies the other device. Each inference engine uses the same memory fraction and sequence limit.
