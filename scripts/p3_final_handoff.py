"""Run from Falcon login node. Wait for a specific old allocation, then reuse it.
Never cancel the batch job. No GPU work until the outgoing worker is idle.
"""
import argparse
import os
from pathlib import Path
import subprocess
import time

ROOT=Path(__file__).resolve().parents[1]

def squeue(*args):
    return subprocess.check_output(['squeue',*args],text=True).strip()


def drained(log,pause):
    if not pause.is_file() or not log.is_file() or log.stat().st_mtime_ns<=pause.stat().st_mtime_ns:return False
    state=False
    for line in log.read_text(errors='replace').splitlines():
        if line.startswith('START '):state=False
        elif line.startswith('STATUS '):state=line.rstrip().endswith('pause=True')
    return state


def main():
    p=argparse.ArgumentParser();p.add_argument('--job',required=True);p.add_argument('--old-root',type=Path,required=True);p.add_argument('--output-root',type=Path,required=True);a=p.parse_args()
    if not a.job.isdigit():p.error('numeric job ID required')
    old=a.old_root.resolve();out=a.output_root.resolve();pause=old/'p3_outgoing_paired_results'/'PAUSE_NEW_RUNS';log=old/'slurm_logs'/f'p3_outgoing_{a.job}.out'
    if not (out/'plan.json').is_file():raise RuntimeError('Run preflight first')
    while True:
        if not pause.is_file():raise RuntimeError('Outgoing pause marker missing')
        state=squeue('-h','-j',a.job,'-o','%T')
        if not state:raise RuntimeError(f'Parent allocation {a.job} no longer exists')
        if state=='RUNNING' and drained(log,pause):
            steps=squeue('--steps','-h','-j',a.job,'-o','%i').splitlines()
            if any(s.startswith(a.job+'.') and s.rsplit('.',1)[-1].isdigit() for s in steps):
                raise RuntimeError(f'Numbered step already active in {a.job}; inspect manually')
            break
        print(f'Waiting: job={a.job}, state={state}, outgoing_idle={drained(log,pause)}',flush=True)
        time.sleep(30)
    env=os.environ.copy();env.update(PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
    python=Path.home()/'.venvs/coldread/bin/python'
    cmd=['srun',f'--jobid={a.job}','--overlap','--exact','-N1','-n1','-c8','--gres=gpu:l40s:1',str(python),'-u',str(ROOT/'scripts/p3_final_worker.py'),'--output-root',str(out),'--old-root',str(old)]
    print('Launching numbered step:',cmd,flush=True)
    raise SystemExit(subprocess.run(cmd,cwd=ROOT,env=env).returncode)
if __name__=='__main__':main()
