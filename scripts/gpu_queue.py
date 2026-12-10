"""Run a file of commands across the GPUs of one node. Each line: `<gpus_needed> <command>`. Blank lines and lines
starting with # are skipped. A job gets CUDA_VISIBLE_DEVICES set to free GPUs; inside the job those GPUs are cuda:0..k-1
(model configs use cuda:0 for the host and cuda:1 for the donor, so 2-model jobs ask for 2 GPUs).

    python scripts/gpu_queue.py lab/spikes/probe-bank/queue_wave1.txt --gpus 0,1,2,3,4,5,6,7

Logs go to ignored/queue/<line number>.log. Exit code is non-zero if any job failed. The queue never retries a job.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs")
    ap.add_argument("--gpus", default=None, help="comma list; default = all visible")
    ap.add_argument("--log-dir", default="ignored/queue")
    a = ap.parse_args()
    if a.gpus:
        free = [g.strip() for g in a.gpus.split(",")]
    else:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"], text=True)
        free = out.split()
    jobs = []
    for i, line in enumerate(Path(a.jobs).read_text().splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        n, cmd = line.split(maxsplit=1)
        if int(n) > len(free):
            print(f"line {i} needs {n} GPUs, node has {len(free)}", file=sys.stderr)
            return 2
        jobs.append((i, int(n), cmd))
    Path(a.log_dir).mkdir(parents=True, exist_ok=True)
    running: list[tuple[int, subprocess.Popen, list[str], object]] = []
    failed = []
    while jobs or running:
        for r in running[:]:
            i, p, gs, log = r
            if p.poll() is not None:
                running.remove(r)
                log.close()
                free += gs
                status = "ok" if p.returncode == 0 else f"FAILED rc={p.returncode}"
                print(f"[{time.strftime('%H:%M:%S')}] line {i} {status}", flush=True)
                if p.returncode:
                    failed.append(i)
        while jobs and jobs[0][1] <= len(free):
            i, n, cmd = jobs.pop(0)
            gs, free = free[:n], free[n:]
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": ",".join(gs)}
            log = open(Path(a.log_dir) / f"{i:03d}.log", "w")  # noqa: SIM115  (closed when the job ends)
            print(f"[{time.strftime('%H:%M:%S')}] line {i} on GPUs {gs}: {cmd}", flush=True)
            proc = subprocess.Popen(cmd, shell=True, env=env, stdout=log, stderr=subprocess.STDOUT)
            running.append((i, proc, gs, log))
        time.sleep(5)
    if failed:
        print(f"failed lines: {failed}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
