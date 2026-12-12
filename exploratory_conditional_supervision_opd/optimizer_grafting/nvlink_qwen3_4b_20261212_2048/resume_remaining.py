"""Complete the unfinished Grafting and teacher AIME evaluations."""
import fcntl
import time

import fast_eval as scheduler


def launch(job, gpu):
    arm, step, _ = job
    # Match the step 10 concurrency used for the existing journals.
    limit = "64" if arm == "graft" and step == 25 else "40"
    previous = scheduler.os.environ.get("FORKAUDIT_MAX_SEQS")
    scheduler.os.environ["FORKAUDIT_MAX_SEQS"] = limit
    try:
        return scheduler.run(job, gpu)
    finally:
        if previous is None:
            del scheduler.os.environ["FORKAUDIT_MAX_SEQS"]
        else:
            scheduler.os.environ["FORKAUDIT_MAX_SEQS"] = previous


def main():
    jobs = [("graft", step, str(lane)) for step in (10, 25) for lane in (0, 1)]
    if not scheduler.Path("teacher.paused").is_file():
        jobs.extend(("teacher", 0, f"{lane}:{block}") for lane in (0, 1) for block in (0, 10, 20))
    active = {}
    failures = {}
    while True:
        for gpu, (job, process) in list(active.items()):
            code = process.poll()
            if code is None:
                continue
            del active[gpu]
            if code or not scheduler.done(job):
                failures[job] = failures.get(job, 0) + 1
                print(time.ctime(), "FAILED", job, code, flush=True)
            else:
                print(time.ctime(), "DONE", job, flush=True)
        running = {job for job, _ in active.values()}
        pending = [job for job in jobs if not scheduler.done(job) and job not in running]
        if not pending and not active:
            break
        ready = [job for job in pending if (scheduler.Path(f"eval-step{job[1]}") / job[0] / ".complete").is_file() and failures.get(job, 0) < 2]
        if not ready and not active:
            raise RuntimeError(f"Jobs remain: {pending}")
        if ready:
            memory = scheduler.subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True
            )
            free = [str(i) for i, amount in enumerate(memory.split()) if int(amount) < 500 and str(i) not in active]
            if scheduler.Path("behavior/pending").is_file():
                free = [gpu for gpu in free if gpu not in ("0", "1")]
            for gpu, job in zip(free, ready):
                active[gpu] = job, launch(job, gpu)
        time.sleep(5)


if __name__ == "__main__":
    with open("eval.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()
