#!/usr/bin/env python3
"""Run the follow-up experiments on two existing exclusive GPU allocations."""
import argparse,json,csv
from pathlib import Path
import numpy as np
import torch
from common import OUT,guard,unlock,csv_write,source_check
import likelihood,token_tasks,benchmark

def summarize():
    print('Completed runs (atomic COMPLETE marker):')
    for group,total in [('likelihood',len(likelihood.plan())),('tokens',len(token_tasks.plan())),('benchmark',3)]:
        runs=sorted(p for p in (OUT/group).glob('*') if (p/'COMPLETE').is_file());print(f'{group}: {len(runs)}/{total}')
        if not runs:continue
        rows=[]
        for p in runs:
            with (p/('contrasts.csv' if group=='likelihood' else 'metrics.csv')).open() as f:
                rows.extend({'run':p.name,**r} for r in csv.DictReader(f))
        csv_write(OUT/f'{group}_summary.csv',rows)
        if group=='likelihood':
            # Uniform sample only; top-proxy stress cases reported separately.
            for label in ('uniform','high_proxy'):
                r=[x for x in rows if x['selection']==label and np.isfinite(float(x['proxy'])) and np.isfinite(float(x['reference']))]
                if r:
                    err=np.array([float(x['abs_error']) for x in r]);pe=np.array([float(x['probability_abs_error']) for x in r]);se=np.array([float(x['mc_se']) for x in r])
                    print(f'  {label}: n={len(r)} median abs contrast error={np.median(err):.5g}, p90={np.quantile(err,.9):.5g}, median MC SE={np.median(se):.5g}, median keep-prob error={np.median(pe):.5g}')
            bad=sum(not np.isfinite(float(x['proxy'])) for x in rows)
            print(f'  Nonfinite sampled LM scores: {bad}/{len(rows)}')
            for key in sorted({(r['arm'],r['delta'],r['epoch']) for r in rows}):
                rs=[r for r in rows if (r['arm'],r['delta'],r['epoch'])==key and r['selection']=='uniform' and np.isfinite(float(r['proxy']))]
                if rs:
                    p=np.array([float(r['proxy']) for r in rs]);ref=np.array([float(r['reference']) for r in rs]);se=np.array([float(r['mc_se']) for r in rs]);pe=np.array([float(r['probability_abs_error']) for r in rs]);certain=np.abs(ref)>1.96*se
                    agree=np.mean(np.sign(p[certain])==np.sign(ref[certain])) if certain.any() else float('nan')
                    print(f'    {key}: n={len(rs)} MAE={np.mean(np.abs(p-ref)):.5g}, median={np.median(np.abs(p-ref)):.5g}, median p-error={np.median(pe):.5g}, sign agreement on resolved MC contrasts={agree:.3f} (n={certain.sum()})')
        elif group=='tokens':
            grouped={}
            for r in rows:
                if r['condition']=='baseline':grouped.setdefault((float(r['alpha']),r['treatment']),[]).append(r)
            print('  alpha | treatment | seeds | accuracy% | ECE | NLL | attn0 drop% | attn1 drop% | P(both zero)')
            for (a,t),rs in sorted(grouped.items()):
                avg=lambda k:np.mean([float(r[k]) for r in rs])
                print(f'  {a:g} | {t} | {len(rs)} | {100*avg("accuracy"):.2f} | {avg("ece"):.4f} | {avg("nll"):.4f} | {avg("encoder.0.self_attn.out_projection_drop_pct"):.2f} | {avg("encoder.1.self_attn.out_projection_drop_pct"):.2f} | {avg("prob_both_attention_outputs_all_dropped"):.6g}')
        else:
            grouped={}
            for r in rows:grouped.setdefault((r['seed'],int(r['tokens']),int(r['batch'])),{})[r['mode']]=float(r['median_device_ms'])
            for k,m in sorted(grouped.items()):print(f'  seed={k[0]} tokens={k[1]} batch={k[2]} speedup={m["dense_zero"]/m["bypass"]:.3f}x')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('mode',choices=['plan','audit','tokens','benchmark','audit-and-benchmark','summarize']);a=p.parse_args()
    if a.mode=='plan':print(json.dumps(dict(likelihood=likelihood.plan(),tokens=token_tasks.plan(),benchmark=dict(seeds=[0,1,2],sizes=benchmark.SIZES,batches=benchmark.BATCHES)),indent=2));return
    if a.mode=='summarize':summarize();return
    torch.set_num_threads(1);lock=guard()
    try:
        device=torch.device('cuda:0')
        # Benchmark first: ensures the quick reviewer-facing result is available.
        if a.mode in ('benchmark','audit-and-benchmark'):benchmark.run_all(device)
        if a.mode in ('audit','audit-and-benchmark'):likelihood.run_all()
        if a.mode=='tokens':token_tasks.run_all(device)
    finally:unlock(lock)
if __name__=='__main__':main()
