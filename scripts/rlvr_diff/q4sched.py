"""Runs commands, one a GPU at a time, over the node's GPUs.    python q4sched.py JOBS_FILE LOG_DIR [N_GPUS=8]
JOBS_FILE: one ``name<TAB>command`` a line. Each command's output goes to LOG_DIR/name.log and its exit code to
LOG_DIR/name.rc. Exit: the largest exit code."""
import os
import subprocess
import sys
import time
from pathlib import Path

jobs = [l.rstrip("\n").split("\t", 1) for l in open(sys.argv[1]) if l.strip()]
logs = Path(sys.argv[2])
logs.mkdir(parents=True, exist_ok=True)
free, running, worst = list(range(int(sys.argv[3]) if len(sys.argv) > 3 else 8)), {}, 0
while jobs or running:
    while jobs and free:
        name, cmd = jobs.pop(0)
        g = free.pop(0)
        running[name] = (subprocess.Popen(cmd, shell=True, stdout=open(logs / f"{name}.log", "w"), stderr=subprocess.STDOUT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(g))), g)
        print(time.strftime("%H:%M:%S"), "start", name, "on GPU", g, flush=True)
    time.sleep(2)
    for name, (p, g) in list(running.items()):
        if p.poll() is not None:
            (logs / f"{name}.rc").write_text(str(p.returncode))
            print(time.strftime("%H:%M:%S"), "end", name, "exit", p.returncode, flush=True)
            worst = max(worst, abs(p.returncode))
            free.append(g)
            del running[name]
sys.exit(worst)
