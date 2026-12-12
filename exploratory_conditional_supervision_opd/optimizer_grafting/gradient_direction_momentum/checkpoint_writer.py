"""Save native PyTorch shards with bounded dirty page cache and atomic publication."""

import os
from pathlib import Path

import torch


class CheckpointFile:
    def __init__(self, stream):
        self.stream = stream
        self.synced = 0
        self.chunk_bytes = 16 * 1024**2
        self.sync_bytes = 128 * 1024**2

    def write(self, data):
        view = memoryview(data).cast("B")
        total = len(view)
        while view:
            n = self.stream.write(view[:self.chunk_bytes])
            if not n:
                raise OSError("Checkpoint shard write made no progress")
            view = view[n:]
            if self.stream.tell() - self.synced >= self.sync_bytes:
                self.flush()
        return total

    def flush(self):
        offset = self.stream.tell()
        if offset == self.synced:
            return
        fd = self.stream.fileno()
        os.fdatasync(fd)
        os.posix_fadvise(fd, self.synced, offset - self.synced, os.POSIX_FADV_DONTNEED)
        self.synced = offset


def save_shard(state, filename):
    path = Path(filename)
    tmp = path.with_suffix(".pt.partial")
    with tmp.open("wb", buffering=0) as raw:
        writer = CheckpointFile(raw)
        torch.save(state, writer)
        writer.flush()
    tmp.replace(path)
