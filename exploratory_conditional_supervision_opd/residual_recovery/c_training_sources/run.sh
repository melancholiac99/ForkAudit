#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
py=${PYTHON:-/root/ForkAudit/.runtime/venvs/verl-agent-20bd331b/bin/python}
export OMP_NUM_THREADS=1
if [[ -z ${OPD_SOURCE_SCRATCH:-} ]]; then
  OPD_SOURCE_SCRATCH=$(mktemp -d /dev/shm/opd-c-training-sources.XXXXXXXX)
  export OPD_SOURCE_SCRATCH
fi
"$py" data.py
"$py" -m torch.distributed.run --standalone --nproc_per_node=4 engine.py
pids=()
for rank in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$rank "$py" -u sources.py "$rank" > "/tmp/opd-ctrain-verified-$rank.log" 2>&1 &
  pids+=("$!")
done
ok=0
for pid in "${pids[@]}"; do wait "$pid" || ok=1; done
((ok==0))
"$py" summarize.py
"$py" validate.py
"$py" -m unittest -v test_sources
"$py" check_derivatives.py
"$py" sensitivity.py
"$py" provenance.py
