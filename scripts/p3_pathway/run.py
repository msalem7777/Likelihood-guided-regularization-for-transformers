#!/usr/bin/env python3
"""New, validation-only pathway experiments. Original result trees are read-only.

Run from the Falcon repository root. The trainer clone has three exact,
source-hash-checked amendments and exists only inside this Python process.
"""
from __future__ import annotations
import argparse
import csv
import gc
import hashlib
import json
import os
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import torch
from examples.reviewer_experiments import RunSpec, build_args, seed_everything
from diagnostics import load_model, validation_data, evaluate, write_evaluation
from isolated_trainer import make_trainer_module, EXPECTED_SHA256

PILOT = ROOT/'ising_structural_ablation_cifar10_n5000'/'runs'
OUT = ROOT/'p3_pathway_results'
QUEUE = ROOT/'p3_corrected_fullcxd_results'

@dataclass(frozen=True)
class PathwaySpec(RunSpec):
    structural_arm: str = 'legacy'
    pathway_mlp_ratio: int = 16
    pathway_normalize: bool = False
    pathway_force_attention_drop: bool = False
    pathway_treatment: str = 'control'


def training_plan():
    """Seven new fixed treatments x three historical seeds, at delta=0.1.

    Existing ratio-16 legacy/corrected/independent controls are in PILOT.
    The ratio experiments change capacity as well as structural magnitude;
    normalization at fixed ratio is the cleaner mechanism intervention.
    """
    cells=[('independent_forced_drop','independent',16,False,True),
           ('normalized_original','legacy',16,True,False),
           ('normalized_reinforcing','corrected',16,True,False),
           ('ratio4_original','legacy',4,False,False),
           ('ratio4_reinforcing','corrected',4,False,False),
           ('ratio1_original','legacy',1,False,False),
           ('ratio1_reinforcing','corrected',1,False,False)]
    return [PathwaySpec(study='p3_pathway',dataset='cifar10',train_samples=5000,
               seed=seed,dropconnect_delta=.1,posterior_log_std=-4.,pilot_epochs=1,
               ising_epochs=70,mc_samples=128,calibration_mc=100,calibration_bins=15,
               structural_arm=arm,pathway_mlp_ratio=ratio,pathway_normalize=norm,
               pathway_force_attention_drop=forced,pathway_treatment=name)
            for name,arm,ratio,norm,forced in cells for seed in range(3)]


def training_args(spec, stage):
    args = build_args(spec, stage)
    args.ising_structural_arm=spec.structural_arm
    args.final_layer_mask_mode='full'
    args.pathway_mlp_ratio=spec.pathway_mlp_ratio
    args.pathway_normalize=spec.pathway_normalize
    args.pathway_force_attention_drop=spec.pathway_force_attention_drop
    args.path=str(stage/'trainer_artifacts')
    args.data_path=str(ROOT/spec.dataset)
    return args


def gpu_guard():
    """Only run in a paused, fully completed queue with one allocated GPU."""
    if hashlib.sha256((ROOT/'main/VisionTransformer_Trainer.py').read_bytes()).hexdigest()!=EXPECTED_SHA256:
        raise RuntimeError('Trainer source differs from the supplied archive.')
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Launch in a Slurm job step, not on the login node.')
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:
        raise RuntimeError('Expected exactly one visible GPU.')
    if 'L40S' not in torch.cuda.get_device_name(0):
        raise RuntimeError(f'Expected L40S: {torch.cuda.get_device_name(0)}')
    status=json.loads((QUEUE/'status.json').read_text())
    if status['completed']!=506 or status['pending']!=0 or status['invalid'] or not (QUEUE/'PAUSE_NEW_RUNS').is_file():
        raise RuntimeError('Original reproduction must be validated 506/506 and paused first.')
    # A user can also run one extra step per GPU; refuse another copy of this
    # diagnostic process on the same Slurm allocation via an exclusive directory.
    # This is not a replacement for nvidia-smi / Slurm step inspection.
    locks=OUT/'active_job_locks'; locks.mkdir(parents=True,exist_ok=True)
    lock=locks/os.environ['SLURM_JOB_ID']; lock.mkdir()
    (lock/'owner.json').write_text(json.dumps({'pid':os.getpid(),'step':os.environ.get('SLURM_STEP_ID')}))
    return lock


def metadata(spec, source, n, n_mc, checkpoint):
    return {'source':source,'dataset':spec['dataset'],'train_samples':spec['train_samples'],
            'seed':spec['seed'],'delta':spec['dropconnect_delta'],'structural_arm':spec['structural_arm'],
            'treatment':spec.get('pathway_treatment','historical_control'),
            'mlp_ratio':spec.get('pathway_mlp_ratio',16),'normalized':spec.get('pathway_normalize',False),
            'forced_drop_training':spec.get('pathway_force_attention_drop',False),
            'validation_requested':n,'mc_requested':n_mc,'subset_seed':61006,
            'checkpoint_sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            'archived_trainer_sha256':EXPECTED_SHA256}


def evaluate_run(run, out, device, n, n_mc, chunk, conditions, source):
    model,spec,args,checkpoint=load_model(run,device)
    args.data_path=str(ROOT/spec['dataset'])
    x,y,indices=validation_data(args,n)
    print(f'EVALUATE {run.name}: {spec["structural_arm"]}, seed {spec["seed"]}, delta {spec["dropconnect_delta"]}',flush=True)
    rows,probs,votes=evaluate(model,x,y,n_mc,chunk,91000+spec['seed'],conditions)
    write_evaluation(out,rows,probs,votes,y,indices,metadata(spec,source,n,n_mc,checkpoint))
    for row in rows:
        print(json.dumps(row,sort_keys=True),flush=True)


def atomic_dir(parent, name, work):
    final=parent/name
    if final.is_dir():
        if not (final/'COMPLETE').is_file(): raise RuntimeError(f'Unexpected non-complete final directory {final}')
        print(f'SKIP completed {final}',flush=True); return
    stage=parent/'incomplete'/f'{name}_{os.getpid()}_{time.time_ns()}'
    stage.mkdir(parents=True)
    work(stage)
    (stage/'COMPLETE').touch()
    final.parent.mkdir(parents=True,exist_ok=True)
    stage.rename(final)


def run_interventions(cli, device):
    runs=[]
    for run in sorted(PILOT.glob('run_*')):
        spec=json.loads((run/'spec.json').read_text())
        if float(spec['dropconnect_delta']) == cli.delta:
            runs.append(run)
    if len(runs)!=9:
        raise RuntimeError(f'Expected 9 pilot runs at delta={cli.delta}, found {len(runs)}')
    parent=OUT/'interventions'/f'delta_{cli.delta:g}_n{cli.validation_n}_mc{cli.n_mc}'
    for run in runs:
        atomic_dir(parent,run.name,lambda stage: evaluate_run(run,stage/'evaluation',device,
                  cli.validation_n,cli.n_mc,cli.chunk_size,('baseline','attention_off','matched_elsewhere'),'pilot'))


def train_one(module, spec, stage, cli, device):
    seed_everything(spec.seed)
    args=training_args(spec,stage)
    trainer=module.VisionTransformerTrainer(args)
    start=time.perf_counter()
    trainer.train()
    # Preserve full original training schedule; no validation-based stopping.
    stats=trainer.get_run_stats()
    # New study reports validation metrics only. The unchanged trainer internally
    # also computes monitoring losses; none of them determines our fixed grid.
    clean={k:v for k,v in stats.items() if not k.startswith('test_')}
    clean['train_wall_sec']=time.perf_counter()-start
    (stage/'training_stats.json').write_text(json.dumps(clean,indent=2,default=lambda x:x.item() if hasattr(x,'item') else str(x)))
    (stage/'spec.json').write_text(json.dumps(asdict(spec),indent=2,sort_keys=True)+'\n')
    if spec.pathway_force_attention_drop:
        for name,mod in trainer.models[0].named_modules():
            if name.endswith('.self_attn.out_projection'):
                assert torch.all(mod.avg_dropout_mask==1), name
    del trainer
    gc.collect()
    torch.cuda.empty_cache()
    evaluate_run(stage,stage/'evaluation',device,cli.validation_n,cli.n_mc,cli.chunk_size,
                 ('baseline',),'new_training')


def run_training(cli,device):
    module=make_trainer_module()
    for i,spec in enumerate(training_plan()):
        if i%cli.shards != cli.shard: continue
        name=f'{i:02d}_{spec.pathway_treatment}_seed{spec.seed}'
        print('TRAIN',name,flush=True)
        atomic_dir(OUT/'training'/f'n{cli.validation_n}_mc{cli.n_mc}',name,lambda stage: train_one(module,spec,stage,cli,device))


def summarize():
    rows=[]
    for path in sorted(OUT.rglob('metrics.csv')):
        if 'incomplete' in path.relative_to(OUT).parts or path.parent.name!='evaluation' or not (path.parent.parent/'COMPLETE').is_file(): continue
        with path.open(newline='') as f: rows.extend(csv.DictReader(f))
    if not rows:
        print('No completed diagnostic results yet.');return
    fields=list(dict.fromkeys(k for r in rows for k in r))
    temp=OUT/f'summary.csv.tmp.{os.getpid()}'
    with temp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    temp.replace(OUT/'summary.csv')
    print(f'Published {len(rows)} validation metric rows to {OUT}/summary.csv')
    groups={}
    for row in rows:
        key=tuple(row[k] for k in ('source','delta','structural_arm','treatment','condition','validation_n','n_mc'))
        groups.setdefault(key,[]).append(row)
    print('source | delta | arm | treatment | condition | Nval | MC | seeds | accuracy% | ECE | Brier | NLL | dropped%')
    for key,group in sorted(groups.items()):
        if len({g['seed'] for g in group})!=len(group): raise RuntimeError(f'Duplicate seed in summary {key}')
        avg=lambda col:np.mean([float(g[col]) for g in group])
        print(' | '.join(key)+f' | {len(group)} | {100*avg("accuracy"):.2f} | {avg("ece"):.4f} | {avg("brier"):.4f} | {avg("nll"):.4f} | {avg("expected_dropped_pct"):.2f}')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['plan','intervene','train','summarize'])
    p.add_argument('--delta',type=float,choices=[.1,.5],default=.1)
    p.add_argument('--validation-n',type=int,default=2048)
    p.add_argument('--n-mc',type=int,default=100)
    p.add_argument('--chunk-size',type=int,default=256)
    p.add_argument('--shard',type=int,default=0)
    p.add_argument('--shards',type=int,default=2)
    cli=p.parse_args()
    if min(cli.validation_n,cli.n_mc,cli.chunk_size,cli.shards)<1 or not 0<=cli.shard<cli.shards: p.error('Invalid count or shard')
    if cli.mode=='plan':
        print(json.dumps([{'index':i,**asdict(s)} for i,s in enumerate(training_plan())],indent=2));return
    if cli.mode=='summarize': summarize();return
    torch.set_num_threads(1)
    lock=gpu_guard()
    try:
        device=torch.device('cuda:0')
        if cli.mode=='intervene': run_interventions(cli,device)
        else: run_training(cli,device)
    finally:
        (lock/'owner.json').unlink();lock.rmdir()

if __name__=='__main__':main()
