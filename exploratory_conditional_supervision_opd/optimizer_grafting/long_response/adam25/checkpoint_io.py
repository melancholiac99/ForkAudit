"""Bound peak host memory during local AdamW checkpoint serialization."""
from pathlib import Path


def patch(backend):
    path = Path(backend)/'verl/utils/checkpoint/fsdp_checkpoint_manager.py'
    source = path.read_text()
    start = '                    optimizer_state_dict = self.optimizer.state_dict()\n                    torch.save(optimizer_state_dict, optim_path)'
    updated = '''                    import gc
                    if self.should_save_model:
                        del model_state_dict
                    gc.collect()
                    # Model state extraction is collective. Local optimizer serialization
                    # can run one rank at a time after all model writes have finished.
                    for writing_rank in range(self.world_size):
                        torch.distributed.barrier()
                        if self.rank == writing_rank:
                            optimizer_state_dict = self.optimizer.state_dict()
                            with open(optim_path, "wb") as output:
                                torch.save(optimizer_state_dict, output)
                                output.flush()
                                os.fsync(output.fileno())
                                os.posix_fadvise(output.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
                            del optimizer_state_dict
                    torch.distributed.barrier()'''
    if updated not in source:
        assert source.count(start)==1
        path.write_text(source.replace(start,updated))
