"""Incoming control worker, one subprocess per GPU; no automatic cancellation."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.p3_outgoing_worker import completed, select_task, verify_sources


def is_pilot(row):
    # Keep the queue parent torch-free; same predicate as the incoming driver.
    return (row['group'].split('__', 1)[-1] == 'main'
            and row['dataset'] == 'cifar100' and int(row['train_samples']) == 15000)


def outgoing_drained(log, pause):
    """Require a fresh paused status from the actual outgoing worker.

    A worker prints STATUS only outside its blocking training subprocess.
    The pause marker must remain present throughout incoming work.
    """
    if not pause.is_file() or not log.is_file() or log.stat().st_mtime_ns <= pause.stat().st_mtime_ns:
        return False
    idle = False
    for line in log.read_text(errors='replace').splitlines():
        if line.startswith('START '):
            idle = False
        elif line.startswith('STATUS '):
            idle = line.rstrip().endswith('pause=True')
    return idle


def run_attempt(task, root, attempt):
    logs = root / 'logs'
    logs.mkdir(exist_ok=True)
    log = logs / f"{task['key']}_{os.environ['SLURM_JOB_ID']}_attempt{attempt}.log"
    command = [sys.executable, '-u', str(ROOT / 'examples/p3_incoming_rerun.py'),
               '--output-root', str(root), '--run', task['key']]
    print(f'START {task["key"]} attempt={attempt} log={log}', flush=True)
    with log.open('a') as handle:
        result = subprocess.run(command, cwd=ROOT, stdout=handle, stderr=subprocess.STDOUT)
    print(f'END {task["key"]} rc={result.returncode}', flush=True)
    return result.returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--handoff-from', type=Path)
    args = parser.parse_args()
    root = args.output_root.resolve()
    verify_sources(root)
    job = os.environ.get('SLURM_JOB_ID')
    devices = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if not job or not devices or len(devices.split(',')) != 1:
        raise RuntimeError('Require a Slurm allocation with one visible GPU')
    tasks = json.loads((root / 'plan.json').read_text())
    assert len(tasks) == 1012 and sum(is_pilot(t) for t in tasks) == 40
    assert all(t['structural_normalization'] == 'incoming' and t['final_layer_likelihood_mode'] == 'paired_gaussian' for t in tasks)
    tasks.sort(key=lambda t: (-t['runtime_hint_sec'], t['group'].split('__', 1)[-1], t['index'], t['group']))
    # In a reused job, wait until the outgoing parent has finished its current run.
    if args.handoff_from is not None:
        pause_old = args.handoff_from.resolve() / 'PAUSE_NEW_RUNS'
        log_old = ROOT / 'slurm_logs' / f'p3_outgoing_{job}.out'
        if not pause_old.is_file():
            raise RuntimeError(f'Create the outgoing pause marker first: {pause_old}')
        print(f'Waiting for outgoing worker {job} to drain; no GPU work yet.', flush=True)
        while not outgoing_drained(log_old, pause_old):
            time.sleep(15)
        print(f'Outgoing worker {job} drained; starting incoming CUDA checks.', flush=True)
    else:
        pause_old = None
    # CUDA checks only after the original worker has become idle.
    test = subprocess.run([sys.executable, '-u', str(ROOT / 'tests/smoke_p3_incoming.py'), '--device', 'cuda'], cwd=ROOT)
    if test.returncode:
        print('CUDA smoke FAILED; holding allocation for inspection.', flush=True)
        while True:
            time.sleep(60)
    claims = root / 'claims'
    claims.mkdir(exist_ok=True)
    last_report = 0.
    while True:
        # Gate further tasks until the initial matched control has been reviewed.
        full = (root / 'RUN_FULL_GRID').is_file()
        eligible = tasks if full else [t for t in tasks if is_pilot(t)]
        paused = (root / 'PAUSE_NEW_RUNS').exists()
        if pause_old is not None and not pause_old.is_file():
            paused = True  # Do not start another incoming run if the outgoing pause is removed.
        if not paused:
            picked = select_task(eligible, root, claims)
            if picked is not None:
                task, path = picked
                rc = run_attempt(task, root, 1)
                if rc != 0 and not completed(root, task):
                    rc = run_attempt(task, root, 2)
                if rc == 0 and completed(root, task):
                    (path / 'DONE').touch()
                else:
                    (path / 'FAILED').write_text(f'rc={rc}; inspect logs\n')
                continue
        now = time.monotonic()
        if now - last_report >= 60:
            done = sum(completed(root, t) for t in eligible)
            unclaimed = sum(not completed(root, t) and not (claims / t['key']).exists() for t in eligible)
            failed = sum((claims / t['key'] / 'FAILED').exists() for t in eligible)
            print(f'STATUS incoming published={done}/{len(eligible)} unclaimed={unclaimed} failed={failed} pause={paused} full_grid={full}; HOLDING if idle', flush=True)
            last_report = now
        time.sleep(15)


if __name__ == '__main__':
    main()
