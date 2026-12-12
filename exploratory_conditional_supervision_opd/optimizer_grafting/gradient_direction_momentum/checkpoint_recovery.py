"""Install the experiment-local checkpoint recovery changes."""

import shutil
import sys

from train import HERE, patch


def prepare(backend):
    shutil.copyfile(HERE / "checkpoint_writer.py", backend / "checkpoint_writer.py")
    sys.path.insert(0, str(HERE.parent / "long_response/adam25"))
    from checkpoint_io import patch as serialize_optimizer_writes

    path = backend / "verl/utils/checkpoint/fsdp_checkpoint_manager.py"
    if "from checkpoint_writer import save_shard" not in path.read_text():
        serialize_optimizer_writes(backend)
        patch(path, "import warnings", "import warnings\n\nfrom checkpoint_writer import save_shard")
        patch(path, "                    torch.save(model_state_dict, model_path)", """                    for writing_rank in range(self.world_size):
                        if self.rank == writing_rank:
                            save_shard(model_state_dict, model_path)
                        torch.distributed.barrier()""")
        patch(path, """                            with open(optim_path, "wb") as output:
                                torch.save(optimizer_state_dict, output)
                                output.flush()
                                os.fsync(output.fileno())
                                os.posix_fadvise(output.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)""",
              "                            save_shard(optimizer_state_dict, optim_path)")
    trainer = backend / "verl/trainer/ppo/ray_trainer.py"
    planned = "self.global_steps in (10, 20, 25, 50)"
    if planned not in trainer.read_text():
        patch(trainer, "self.global_steps in (10, 25, 50)", planned)
