"""Preserve the synchronous vLLM RNG and request counters at a planned resume."""

import argparse
import json
from pathlib import Path
import re
import time

def inspect_rollout(worker):
    actor, = [w for w in worker.worker_dict.values() if getattr(w, "_is_actor", False)]
    rollout = actor.rollout
    assert rollout.sampling_params.seed is None
    rng = actor.gen_random_states
    return {
        "rank": actor.rank,
        "requests": rollout.inference_engine.request_counter.counter,
        "rng": rng.tolist(),
    }


def capture(step):
    import sys
    from train import ROOT

    # Ray resolves remote worker signatures using the training backend.
    sys.path.insert(0, str(ROOT / "backend"))
    import ray
    from ray.core.generated.gcs_pb2 import ActorTableData

    session = ROOT / "ray/session_latest"
    node = json.loads((session / "node_ip_address.json").read_text())["node_ip_address"]
    gcs_log = (session / "logs/gcs_server.out").read_text()
    port = re.search(r"GcsServer server started, listening on port (\d+)", gcs_log)[1]
    ray.init(address=f"{node}:{port}", log_to_driver=False)
    try:
        accessor = ray._private.state.state.global_state_accessor
        actors = [ActorTableData.FromString(raw) for raw in accessor.get_actor_table(None, "ALIVE")]
        handles = [
            ray.get_actor(a.name, namespace=a.ray_namespace)
            for a in actors if a.class_name.endswith(".WorkerDict")
        ]
        assert len(handles) == 2
        expected = step * 32 if step else None
        while True:
            states = ray.get([h.execute_with_func_generator.remote(inspect_rollout) for h in handles], timeout=170)
            states.sort(key=lambda state: state["rank"])
            assert [s["rank"] for s in states] == [0, 1]
            seen = [s["requests"] for s in states]
            assert all(r % 32 == 0 for r in seen), seen
            print(f"Rollout requests by rank: {seen}", flush=True)
            if expected is None:
                return
            if seen == [expected, expected]:
                file = ROOT / f"rollout-state-{step}.json"
                temp = file.with_suffix(".tmp")
                temp.write_text(json.dumps({"step": step, "ranks": states}) + "\n")
                temp.replace(file)
                return
            assert max(seen) <= expected, "The target rollout RNG state has already advanced"
            time.sleep(10)
    finally:
        ray.shutdown()


def restore(worker, local_path, file):
    import torch

    state = json.loads(Path(file).read_text())
    assert Path(local_path).parent.name == f"global_step_{state['step']}"
    rank_state = state["ranks"][worker.rank]
    assert rank_state["rank"] == worker.rank and rank_state["requests"] == state["step"] * 32
    rng = torch.tensor(rank_state["rng"], dtype=torch.uint8)
    assert rng.shape == worker.gen_random_states.shape
    worker.gen_random_states = rng
    worker.rollout.inference_engine.request_counter.counter = rank_state["requests"]
    print(f"Restored rollout RNG and request counter at step {state['step']} on rank {worker.rank}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("step", type=int, nargs="?", default=0)
    capture(parser.parse_args().step)
