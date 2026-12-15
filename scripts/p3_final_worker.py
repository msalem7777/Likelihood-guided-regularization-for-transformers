"""Persistent single-GPU queue, with atomic claims and no job cancellation."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]

def verify_sources(root):
    expected=json.loads((root/'source_sha256.json').read_text())
    for name,digest in expected.items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=digest:
            raise RuntimeError(f'Source changed: {name}')


def done(root,t):
    return (root/t['group']/'runs'/f"run_{t['index']:04d}").is_dir()


def attempt(root,t):
    logs=root/'logs';logs.mkdir(exist_ok=True)
    path=logs/f"{t['key']}_{os.environ['SLURM_JOB_ID']}_{time.time_ns()}.log"
    cmd=[sys.executable,'-u',str(ROOT/'examples/p3_final_rerun.py'),'--output-root',str(root),'--run',t['key']]
    print(f'START {t["key"]} log={path}',flush=True)
    with path.open('x') as f:
        rc=subprocess.run(cmd,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT).returncode
    print(f'END {t["key"]} rc={rc}',flush=True)
    return rc


def main():
    p=argparse.ArgumentParser();p.add_argument('--output-root',type=Path,required=True);p.add_argument('--old-root',type=Path);a=p.parse_args()
    root=a.output_root.resolve();old=a.old_root.resolve() if a.old_root else None
    pause_old=old/'p3_outgoing_paired_results'/'PAUSE_NEW_RUNS' if old else None
    job=os.environ.get('SLURM_JOB_ID'); devices=os.environ.get('CUDA_VISIBLE_DEVICES','')
    if not job or not devices or len(devices.split(','))!=1: raise RuntimeError('Expected one Slurm GPU')
    verify_sources(root)
    if pause_old is not None and not pause_old.is_file(): raise RuntimeError('Outgoing pause marker missing')
    # The handoff launcher checks a fresh paused status before launching this step.
    # Recheck within the allocation as well, before any CUDA work.
    log=old/'slurm_logs'/f'p3_outgoing_{job}.out' if old else None
    def drained():
        if not pause_old.is_file() or not log.is_file() or log.stat().st_mtime_ns<=pause_old.stat().st_mtime_ns:return False
        state=False
        for line in log.read_text(errors='replace').splitlines():
            if line.startswith('START '):state=False
            elif line.startswith('STATUS '):state=line.rstrip().endswith('pause=True')
        return state
    while old is not None and not drained():time.sleep(10)
    rc=subprocess.run([sys.executable,'-u',str(ROOT/'tests/smoke_p3_final.py'),'--device','cuda'],cwd=ROOT).returncode
    if rc:
        print('CUDA smoke FAILED; holding allocation; inspect log.',flush=True)
        while True:time.sleep(60)
    tasks=json.loads((root/'plan.json').read_text())
    # Longest estimated tasks first, but leave short jobs for nearly expired allocations.
    tasks.sort(key=lambda t:(-t['runtime_hint_sec'],t['key']))
    claims=root/'claims';claims.mkdir(exist_ok=True)
    last=0.; end=int(os.environ.get('SLURM_JOB_END_TIME','0') or '0')
    while True:
        picked=None
        paused=(root/'PAUSE_NEW_RUNS').exists() or (pause_old is not None and not pause_old.is_file())
        if not paused:
            for t in tasks:
                if done(root,t):continue
                # Runtime hints are not guarantees. Keep a conservative margin.
                if end and time.time()+max(600,1.5*t['runtime_hint_sec'])>=end:continue
                c=claims/t['key']
                try:c.mkdir()
                except FileExistsError:continue
                (c/'owner.json').write_text(json.dumps(dict(job=job,pid=os.getpid(),host=os.uname().nodename)))
                picked=t,c;break
        if picked:
            t,c=picked;rc=attempt(root,t)
            if rc==0 and done(root,t):(c/'DONE').touch()
            else:
                (c/'FAILED').write_text(f'rc={rc}; inspect log before requeueing\n')
            continue
        if time.monotonic()-last>=60:
            n=sum(done(root,t) for t in tasks)
            u=sum(not done(root,t) and not (claims/t['key']).exists() for t in tasks)
            print(f'STATUS final published={n}/{len(tasks)} unclaimed={u} pause={paused}; HOLDING allocation',flush=True);last=time.monotonic()
        time.sleep(15)

if __name__=='__main__':main()
