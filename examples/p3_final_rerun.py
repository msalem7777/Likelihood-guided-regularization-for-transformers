"""Final, fixed-budget P3 campaign with two inference checkpoints per fit."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from dataclasses import asdict, replace
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from examples import p3_outgoing_rerun as shared
from examples import paper_full_reproduction as paper
from examples import reviewer_experiments as reviewer
from examples import paper_sensitivity_all_sizes as sensitivity
from main.VisionTransformer_Trainer import VisionTransformerTrainer
from utils.dual_checkpoint import restore_snapshot
from utils.ising_structure import expected_mask_sparsity, structural_multiplier
from transformer_layers.sparse_vd_linear import SparseVDLinear
from utils.metrics import multiclass_calibration_metrics


def build_tasks(arms):
    """Preserve all historic Ising cells; comparators occur exactly once."""
    if arms not in ('counteracting', 'reinforcing', 'both'):
        raise ValueError('Explicitly choose counteracting, reinforcing or both')
    # Shared archived grid already names groups by their physical interaction.
    # Canonicalize the spec too; never emit archived sign labels in this campaign.
    tasks = []
    for t in shared.build_tasks():
        sign = t.group.split('__', 1)[0]
        assert structural_multiplier(sign) == structural_multiplier(t.spec.structural_arm)
        if arms == 'both' or sign == arms:
            tasks.append(replace(t, spec=replace(t.spec, structural_arm=sign,
                                               structural_normalization='incoming')))
    for i, spec in enumerate(paper.build_paper_matrix()):
        if spec.method != 'ising_lm':
            tasks.append(shared.Task('comparators__main', i, shared.convert(spec,
                structural_arm='counteracting', structural_normalization='incoming')))
    assert len(tasks) == (1612 if arms == 'both' else 1106)
    assert len({t.key for t in tasks}) == len(tasks)
    assert Counter(t.spec.method for t in tasks if t.spec.method != 'ising_lm') == {
        'dropout':240, 'dropconnect':240, 'sparse_vd':120}
    return tasks


def build_args(task, stage, data_root):
    # Use the exact-count split builder for every cell, not just sensitivity.
    # Its only changes to base args are numerical representations of fractions.
    spec = task.spec
    args = sensitivity.build_sensitivity_args(spec, stage)
    args.ising_structural_arm = spec.structural_arm
    args.ising_structural_normalization = 'incoming'
    args.final_layer_likelihood_mode = 'paired_gaussian'
    args.final_layer_mask_mode = 'full'
    args.disable_early_stopping = True
    args.data_path = str(data_root / spec.dataset)
    args.path = str(stage / 'trainer_artifacts')
    args.checkpoints = str(stage / 'checkpoints')
    assert args.split_seed == args.sim_seed == spec.seed
    assert args.train_epochs + args.ising_epochs + args.addtl_ft == spec.pilot_epochs + spec.ising_epochs + spec.fine_tune_epochs
    return args


def source_hashes():
    # The independent source tree is frozen at preflight. Do not touch old trees.
    files = [p for folder in ('main','transformer_layers','utils','data_loader','examples','scripts','tests')
             for p in (ROOT / folder).rglob('*.py')]
    return {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)}


def preflight(tasks, root, data_root, arms):
    assert structural_multiplier('counteracting') == 1 and structural_multiplier('reinforcing') == -1
    for dataset in paper.PAPER_DATASET_SIZES:
        if not (data_root / dataset).is_dir():
            raise FileNotFoundError(data_root / dataset)
    for t in tasks:
        a = build_args(t, root/'unused', data_root)
        n = reviewer.DATASET_TOTALS[t.spec.dataset]
        assert int(n*a.test_split)==n//10
        assert n-int(n*a.val_split)-int(n*a.test_split)==t.spec.train_samples
    root.mkdir(parents=True, exist_ok=True)
    artifacts = {'plan.json':shared.plan_rows(tasks), 'source_sha256.json':source_hashes(),
                 'config.json':dict(arms=arms, data_root=str(data_root),
                    mask_policy='last_100_minibatches_at_epoch_end',
                    validation='deterministic_unpenalized_cross_entropy_mean_of_batches',
                    ising_eligible='post_warmstart', checkpoint_tie='latest',
                    test_during_training=False)}
    for filename, value in artifacts.items():
        path = root/filename
        if path.exists() and json.loads(path.read_text()) != value:
            raise RuntimeError(f'Existing campaign differs: {path}')
    for filename,value in artifacts.items():
        shared.save_json_atomic(root/filename,value)
    for t in tasks:
        if t.directory(root).exists():
            validate(t,t.directory(root), full=True)
    print(json.dumps(dict(Counter(t.group for t in tasks)),indent=2))
    print(f'PREFLIGHT PASS: {len(tasks)} tasks, both checkpoints, exact splits and seeds')


def evaluate_snapshot(trainer, task, path, output, train_sec):
    """Restore the scored fitted state before any test evaluation."""
    spec=task.spec
    meta=restore_snapshot(trainer,path)
    # Common random numbers for the two predictions, without changing training.
    reviewer.seed_everything(spec.seed + 100000)
    started=time.perf_counter()
    det=trainer.predict_with_probs()[0]
    det_sec=time.perf_counter()-started
    started=time.perf_counter()
    mc=trainer.predict_mc_posterior_weight_sampling_quantiles(n_mc=spec.calibration_mc,n_quantiles=2,chunk_size=512)[0]
    mc_sec=time.perf_counter()-started
    c=trainer.args.num_classes
    y=det['true_label'].to_numpy(dtype=np.int64)
    assert np.array_equal(y,mc['true_label'].to_numpy(dtype=np.int64))
    dp=det['pred_label'].to_numpy(dtype=np.int64)
    probs=det[[f'prob_class_{k}' for k in range(c)]].to_numpy(dtype=float)
    mp=mc['mc_pred_mode'].to_numpy(dtype=np.int64)
    mprobs=mc[[f'mc_prob_mean_class_{k}' for k in range(c)]].to_numpy(dtype=float)
    votes=mc['mc_pred_entropy'].to_numpy(dtype=float)
    calibration=multiclass_calibration_metrics(mprobs,y,n_bins=spec.calibration_bins)
    modal=paper.macro_one_vs_rest_metrics(mp,y,c)
    # Preserve historical warm-start accuracy definition; expose both everywhere.
    deterministic=float(np.mean(dp==y))
    accuracy=modal['accuracy'] if spec.evaluation_protocol=='paper' else deterministic
    output.mkdir()
    paper._save_prediction_artifact(output/'predictions.npz',true=y,deterministic_predicted=dp,
        deterministic_probabilities=probs,mc_predicted=mp,mc_mean_probabilities=mprobs,mc_vote_entropy_bits=votes)
    stats={k:v for k,v in trainer.get_run_stats().items() if v is not None}
    assert stats["train_samples"]==spec.train_samples
    row={'global_index':task.index,'group':task.group,'checkpoint':output.name,
         **asdict(spec),**stats,**modal,**calibration,
         'accuracy':accuracy,'mc_accuracy':modal['accuracy'],'deterministic_accuracy':deterministic,
         'final_test_accuracy':100*accuracy,'checkpoint_epoch':meta['epoch'],
         'checkpoint_phase':meta['phase'],'val_error':meta['validation_loss'],
         'train_wall_sec':train_sec,'deterministic_test_sec':det_sec,'mc_test_sec':mc_sec,
         'split_seed':trainer.args.split_seed,'paper_regularization':paper.paper_regularization(spec),
         'num_parameters':sum(p.numel() for p in trainer.models[0].parameters()),
         **reviewer.hardware_metadata()}
    if spec.ising_epochs:
        expected,total,layers=expected_mask_sparsity(trainer.models[0])
        row.update(posterior_expected_dropped=expected,total_potential=total,
                   posterior_expected_dropped_pct=100*expected/total,
                   posterior_layer_sparsity_json=json.dumps(layers,sort_keys=True),
                   structural_multiplier=structural_multiplier(spec.structural_arm))
    if spec.method=='sparse_vd':
        counts=[m.sparsity_stats() for m in trainer.models[0].modules() if isinstance(m,SparseVDLinear)]
        dropped=sum(x[0] for x in counts); total=sum(x[1] for x in counts)
        row.update(sparse_vd_dropped=dropped,total_potential=total,sparse_vd_sparsity=dropped/total)
    shared.write_rows(output/'metrics.csv',[row])
    return row


def validate(task, directory, full=False):
    """Reject incomplete or mismatched artifacts before publishing or resuming."""
    saved=json.loads((directory/'spec.json').read_text())
    assert saved=={'key':task.key,'global_index':task.index,**asdict(task.spec)}
    with (directory/'trajectory.csv').open() as f: h=list(csv.DictReader(f))
    s=task.spec; T=s.pilot_epochs+s.ising_epochs+s.fine_tune_epochs
    assert [int(r['epoch']) for r in h]==list(range(1,T+1))
    eligible=[r for r in h if r['eligible']=='True']
    assert [int(r['epoch']) for r in eligible]==list(range(s.pilot_epochs+1 if s.ising_epochs else 1,T+1))
    assert all(math.isfinite(float(r['validation_loss'])) and math.isfinite(float(r['train_loss'])) for r in h)
    best=min(eligible,key=lambda r:(float(r['validation_loss']),-int(r['epoch'])))
    assert [int(r['epoch']) for r in h if r['saved_best']=='True'][-1]==int(best['epoch'])
    rows=[]; labels=None
    for label, ref in [('best_validation',best),('final_epoch',h[-1])]:
        ckpt=directory/'checkpoints'/f'{label}.pth'
        assert ckpt.stat().st_size>0
        with (directory/label/'metrics.csv').open() as f: rr=list(csv.DictReader(f))
        assert len(rr)==1; r=rr[0]
        assert r['checkpoint']==label and int(r['checkpoint_epoch'])==int(ref['epoch'])
        assert float(r['val_error'])==float(ref['validation_loss'])
        assert int(r['global_index'])==task.index and int(r['split_seed'])==s.seed
        for k,v in asdict(s).items(): assert str(r[k])==str(v),(task.key,k,r[k],v)
        n=reviewer.DATASET_TOTALS[s.dataset]
        assert int(r['train_samples'])==s.train_samples and int(r['val_samples'])==n-n//10-s.train_samples and int(r['test_samples'])==n//10
        for k in ('accuracy','mc_accuracy','deterministic_accuracy','ece','mce','brier'):
            assert math.isfinite(float(r[k])) and 0<=float(r[k])<=(2.000001 if k=='brier' else 1)
        if s.ising_epochs:
            assert 0<=float(r['posterior_expected_dropped_pct'])<=100
            assert int(r['structural_multiplier'])==structural_multiplier(s.structural_arm)
        pred=directory/label/'predictions.npz'; assert pred.stat().st_size>0
        if full:
            with np.load(pred) as a:
                y=a['true_label']; assert len(y)==n//10
                if labels is not None: assert np.array_equal(labels,y)
                labels=y.copy()
                for key in a.files: assert a[key].shape[0]==len(y) and np.all(np.isfinite(a[key]))
                for key in ('deterministic_probabilities','mc_mean_probabilities'):
                    p=a[key]; assert np.allclose(p.sum(1),1,atol=1e-5)
        rows.append(r)
    return rows


def run_task(task, root, data_root):
    final=task.directory(root)
    if final.exists():
        validate(task,final,True); print(f'SKIP validated {task.key}'); return
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:
        raise RuntimeError('Require exactly one CUDA GPU')
    final.parent.mkdir(parents=True,exist_ok=True)
    incomplete=task.output_root(root)/'incomplete'; incomplete.mkdir(exist_ok=True)
    stage=incomplete/f'run_{task.index:04d}_{os.environ.get("SLURM_JOB_ID","manual")}_{os.getpid()}_{time.time_ns()}'
    stage.mkdir()
    reviewer.seed_everything(task.spec.seed)
    args=build_args(task,stage,data_root)
    trainer=VisionTransformerTrainer(args)
    t0=time.perf_counter(); trainer.train(); train_sec=time.perf_counter()-t0
    shared.write_rows(stage/'trajectory.csv',trainer.dual_checkpoint.history)
    shared.save_json_atomic(stage/'spec.json',{'key':task.key,'global_index':task.index,**asdict(task.spec)})
    for label in ('best_validation','final_epoch'):
        evaluate_snapshot(trainer,task,stage/'checkpoints'/f'{label}.pth',stage/label,train_sec)
    validate(task,stage,True)
    stage.rename(final)
    print(f'PUBLISHED {task.key}',flush=True)


def summarize(tasks,root,full=False):
    rows=[]; invalid=[]; pending=[]; counts=Counter()
    for t in tasks:
        d=t.directory(root)
        if not d.exists(): pending.append(t.key); continue
        try: pair=validate(t,d,full)
        except Exception as e: invalid.append({'key':t.key,'error':repr(e)}); continue
        rows.extend(pair); counts[t.group]+=1
    shared.write_rows(root/'all_metrics.csv',rows)
    pairs=[]
    for i in range(0,len(rows),2):
        b,f=rows[i:i+2]
        pair={k:b[k] for k in ('group','global_index','dataset','method','train_samples','seed','paper_regularization','dropconnect_delta','posterior_log_std','pilot_epochs','ising_epochs','structural_arm')}
        pair.update(best_epoch=b['checkpoint_epoch'],final_epoch=f['checkpoint_epoch'],
                    best_validation_loss=b['val_error'],final_validation_loss=f['val_error'],
                    validation_gap=float(f['val_error'])-float(b['val_error']))
        for m in ('accuracy','mc_accuracy','deterministic_accuracy','ece','mce','brier'):
            pair['best_'+m]=b[m];pair['final_'+m]=f[m];pair['best_minus_final_'+m]=float(b[m])-float(f[m])
        pairs.append(pair)
    shared.write_rows(root/'checkpoint_pairs.csv',pairs)
    status=dict(total=len(tasks),completed=len(pairs),pending=len(pending),by_group_completed=dict(counts),invalid=invalid,pending_keys=pending)
    shared.save_json_atomic(root/'status.json',status)
    print(json.dumps({k:v for k,v in status.items() if k!='pending_keys'},indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-root',type=Path,required=True)
    p.add_argument('--arms',choices=['counteracting','reinforcing','both'])
    p.add_argument('--data-root',type=Path)
    modes=p.add_mutually_exclusive_group(required=True)
    modes.add_argument('--preflight',action='store_true');modes.add_argument('--run');modes.add_argument('--summarize',action='store_true')
    p.add_argument('--full-validation',action='store_true')
    a=p.parse_args(); root=a.output_root.resolve()
    if a.preflight:
        if a.arms is None or a.data_root is None: p.error('preflight requires --arms and --data-root')
        preflight(build_tasks(a.arms),root,a.data_root.resolve(),a.arms);return
    config=json.loads((root/'config.json').read_text()); tasks=build_tasks(config['arms'])
    assert json.loads((root/'plan.json').read_text())==shared.plan_rows(tasks)
    if a.run:
        run_task({t.key:t for t in tasks}[a.run],root,Path(config['data_root']))
    else: summarize(tasks,root,a.full_validation)

if __name__=='__main__': main()
