#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
root=/mnt/data5/ForkAudit/long-response
export HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1
# Each physical GPU owns one lane through the final checkpoint/year. A receipt
# for that last lane plus process exit is a release, unlike idle utilization.
# Reserve GPU3 for the separate fixed-prefix follow-up.
released() {
 local i state
 state=$(cat "$root/paired50-status")
 for i in 0 1 2; do
  if [[ "$state" != complete && ! -s "$root/graft50/evaluation/50/aime25/$i.jsonl.receipt.json" ]]; then continue; fi
  used=$(nvidia-smi -i "$i" --query-compute-apps=pid --format=csv,noheader) || continue
  [[ -z "$used" ]] && echo "$i"
 done
 return 0
}
if [[ ! -f "$root/batch-scale-v1/train.json" ]]; then
 while :; do mapfile -t cards < <(released); (("${#cards[@]}" >= 1)) && break; sleep 10; done
 echo "Generating 128 Base trajectories on released GPU ${cards[0]}"
 CUDA_VISIBLE_DEVICES="${cards[0]}" /mnt/data/ForkAudit/math-opsd/conda-env/bin/python panel.py generate
fi
while :; do mapfile -t cards < <(released); (("${#cards[@]}" >= 2)) && break; sleep 10; done
export CUDA_VISIBLE_DEVICES="${cards[0]},${cards[1]}"
echo "Replaying on released GPUs $CUDA_VISIBLE_DEVICES; rank transfer before batch128"
exec /root/ForkAudit/.runtime/venvs/verl-agent-20bd331b/bin/python replay.py
