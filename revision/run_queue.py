"""Run a list of training commands concurrently on several GPUs (Phase B launcher).

Each line of the job file is ``<kind>\t<run_dir>\t<command>`` (``kind`` is a label).
Jobs run in file order, ``--per-gpu`` at a time on each GPU. With the fused SNOW-17 path
the runs are GPU-bound with many small kernels, and GPU time-slicing between processes
costs far more than it gains: 3 concurrent runs per GPU gave ~3x LOWER total throughput
than 1, so the default is 1.
A job is skipped if ``<run_dir>/args.json`` exists (written last by the core scripts; resumable).
``CUDA_VISIBLE_DEVICES`` is set per job; commands should use ``--device cuda:0``.
Logs go to ``<run_dir>.log``.

  python run_queue.py jobs.tsv --gpus 4 6 7 --per-gpu 1
"""
import argparse
import os
import subprocess
import threading
import time


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("jobs")
    ap.add_argument("--gpus", nargs="+", required=True)
    ap.add_argument("--per-gpu", type=int, default=1, help="concurrent jobs per GPU")
    ap.add_argument("--exclude", nargs="*", default=[], help="run dirs to leave alone (e.g. running elsewhere)")
    ap.add_argument("--wait-pid", nargs="*", default=[],
                    help="GPU:PID pairs; that GPU's workers start only after PID has exited")
    args = ap.parse_args()
    wait = {}
    for gp in args.wait_pid:
        g, pid = gp.split(":")
        wait.setdefault(g, []).append(int(pid))
    jobs = []
    for line in open(args.jobs):
        if line.strip() and not line.startswith("#"):
            kind, run_dir, cmd = line.rstrip("\n").split("\t")
            if run_dir in args.exclude or os.path.exists(os.path.join(run_dir, "args.json")):
                print(f"[skip] {run_dir}")
                continue
            jobs.append((kind, run_dir, cmd))
    lock = threading.Lock()
    pending = list(jobs)
    failed = []

    def alive(pid):
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False

    def worker(gpu):
        while any(alive(p) for p in wait.get(str(gpu), [])):
            time.sleep(20)
        while True:
            with lock:
                if not pending:
                    return
                kind, run_dir, cmd = pending.pop(0)
            if os.path.exists(os.path.join(run_dir, "args.json")):  # finished by another queue meanwhile
                print(f"[skip] {run_dir}", flush=True)
                continue
            os.makedirs(os.path.dirname(run_dir), exist_ok=True)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED="1")
            t0 = time.time()
            print(f"[start] gpu{gpu} {kind} {run_dir}", flush=True)
            with open(run_dir + ".log", "w") as log:
                rc = subprocess.run(cmd, shell=True, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
            print(f"[{'done' if rc == 0 else 'FAIL'}] gpu{gpu} {run_dir} rc={rc} {time.time() - t0:.0f}s", flush=True)
            if rc != 0:
                with lock:
                    failed.append(run_dir)

    threads = [threading.Thread(target=worker, args=(g,)) for g in args.gpus for _ in range(args.per_gpu)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    print(f"[queue] finished; {len(failed)} failed: {failed}", flush=True)


if __name__ == "__main__":
    main()
