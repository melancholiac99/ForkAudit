"""Measure FSDP-style NCCL collectives on the two training devices."""

import json
import os
from datetime import timedelta
from statistics import median

import torch
import torch.distributed as dist


def main():
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", timeout=timedelta(seconds=12))
    measurements = []
    for mib in (8, 32):
        count = mib * 1024**2 // 4
        send = torch.full((count,), rank + 1.0, device=rank)
        receive = torch.empty(2 * count, device=rank)
        reduce = torch.empty_like(send)
        collectives = (
            ("all_gather", lambda: dist.all_gather_into_tensor(receive, send)),
            ("reduce_scatter", lambda: dist.reduce_scatter_tensor(reduce, receive)),
        )
        for name, operation in collectives:
            for _ in range(3):
                operation()
            times = []
            for _ in range(7):
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                operation()
                end.record()
                end.synchronize()
                times.append(start.elapsed_time(end))
            measurements.append(dict(operation=name, shard_mib=mib, median_ms=median(times)))
        assert torch.all(receive[:count] == 1) and torch.all(receive[count:] == 2)
        assert torch.all(reduce == 2 * (rank + 1))
    if rank == 0:
        print(json.dumps(dict(transport=os.getenv("OPD_PROBE_TRANSPORT", "default"), measurements=measurements)), flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
