"""Inspect claims; move only claims of allocations no longer in squeue.
Never cancel, delete or overwrite run artifacts. Use --apply after inspecting.
"""
import argparse,json,subprocess,time
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument('--output-root',type=Path,required=True);p.add_argument('--apply',action='store_true');a=p.parse_args()
    root=a.output_root.resolve();tasks={t['key']:t for t in json.loads((root/'plan.json').read_text())}
    # All jobs, not just current username: fail closed if squeue itself fails.
    active=set(subprocess.check_output(['squeue','-h','-o','%i'],text=True).splitlines())
    dest=root/'retired_claims'
    for c in sorted((root/'claims').glob('*')):
        t=tasks.get(c.name)
        if not t or not (c/'owner.json').is_file():continue
        if (root/t['group']/'runs'/f"run_{t['index']:04d}").exists():continue
        owner=json.loads((c/'owner.json').read_text());job=owner.get('job')
        if not job or str(job) in active:continue
        print('ENDED allocation claim:',c.name,job)
        if a.apply:
            dest.mkdir(exist_ok=True);c.rename(dest/f'{c.name}_{job}_{time.time_ns()}')
if __name__=='__main__':main()
