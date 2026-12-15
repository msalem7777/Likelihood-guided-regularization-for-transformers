"""Run one training process at a time on each Slurm-assigned L40S.

Independent Slurm allocations share one atomic directory-based work queue.
Failed attempts remain on disk; recover stale claims only after checking their owners.
No GPU sharing, concurrent training processes per GPU, or automatic job cancellation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def completed(root, task):
    """Only canonical published run directories count as completed."""
    return (root / task['group'] / 'runs' / f"run_{task['index']:04d}").is_dir()


def claim(claim_root, task):
    """An atomic mkdir prevents two workers from taking the same run."""
    path = claim_root / task['key']
    try:
        path.mkdir()
    except FileExistsError:
        return None
    (path / 'owner.json').write_text(json.dumps({
        'job': os.environ.get('SLURM_JOB_ID'),
        'pid': os.getpid(), 'host': os.uname().nodename}))
    return path


def select_task(tasks, root, claim_root):
    """Pick the next unfinished, unclaimed task (longest estimated runs first)."""
    for t in tasks:
        if completed(root, t):
            continue
        path = claim(claim_root, t)
        if path is not None:
            return t, path
    return None


def run_attempt(task, root, attempt):
    """Blocking subprocess: no next run starts until this one exits."""
    logs = root / 'logs'
    logs.mkdir(exist_ok=True)
    log = logs / f"{task['key']}_{os.environ.get('SLURM_JOB_ID','manual')}_attempt{attempt}.log"
    command = [sys.executable, '-u', str(ROOT / 'examples/p3_outgoing_rerun.py'),
               '--output-root', str(root), '--run', task['key']]
    print(f"START {task['key']} attempt={attempt} log={log}", flush=True)
    with log.open('a') as handle:
        result = subprocess.run(command, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT)
    print(f"END {task['key']} rc={result.returncode}", flush=True)
    return result.returncode


def verify_sources(root):
    """Ensure all eight workers use the same preflight-checked source files."""
    expected = json.loads((root / 'source_sha256.json').read_text())
    for name, digest in expected.items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"Source changed after preflight: {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--no-hold', action='store_true', help='For local queue testing only')
    args = parser.parse_args()
    root = args.output_root.resolve()
    verify_sources(root)
    tasks = json.loads((root / 'plan.json').read_text())
    # Longest first, but interleave the matched signs at each historical index.
    tasks.sort(key=lambda t: (-t['runtime_hint_sec'], t['group'].split('__',1)[-1], t['index'], t['group']))
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Launch inside an allocated Slurm job')
    # A single queue namespace is shared by independent allocations.
    # Never reclaim a stale claim automatically: the old job could still run.
    claim_root = root / 'claims'
    claim_root.mkdir(parents=True, exist_ok=True)
    # Do not import torch in the persistent parent; only the training subprocess
    # creates a CUDA context. Slurm binds one GPU to each array task.
    if 'CUDA_VISIBLE_DEVICES' not in os.environ or len(os.environ['CUDA_VISIBLE_DEVICES'].split(',')) != 1:
        raise RuntimeError('Expected exactly one visible GPU from Slurm')
    pause = root / 'PAUSE_NEW_RUNS'
    last_report = 0.
    held = False
    while True:
        if not pause.exists():
            picked = select_task(tasks, root, claim_root)
            if picked is not None:
                held = False
                task, path = picked
                # Retry a failed unpublished run once. Do not overwrite an
                # existing output directory, even if its validation failed.
                rc = run_attempt(task, root, 1)
                if rc != 0 and not completed(root, task):
                    rc = run_attempt(task, root, 2)
                if rc == 0 and completed(root, task):
                    (path / 'DONE').touch()
                else:
                    (path / 'FAILED').write_text(f'rc={rc}; inspect logs\n')
                continue
        now = time.monotonic()
        if now - last_report >= 60 or not held:
            done = sum(completed(root,t) and not (claim_root / t['key'] / 'FAILED').exists() for t in tasks)
            unclaimed = sum(not completed(root,t) and not (claim_root / t['key']).exists() for t in tasks)
            failed = sum((claim_root / t['key'] / 'FAILED').exists() for t in tasks)
            print(f'STATUS published={done}/{len(tasks)} unclaimed={unclaimed} failed={failed} pause={pause.exists()}', flush=True)
            last_report = now
            if not pause.exists() and unclaimed == 0:
                if not held:
                    print('No unclaimed work; HOLDING GPU allocation for reuse.', flush=True)
                held = True
                if args.no_hold:
                    return
        time.sleep(15)


if __name__ == '__main__':
    main()
