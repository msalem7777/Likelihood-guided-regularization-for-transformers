"""Shared read-only source verification, output publication and GPU guards."""
from __future__ import annotations
import sys, json, hashlib, csv, os
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'scripts/p3_pathway'))
from run import gpu_guard, atomic_dir, training_args, PathwaySpec, PILOT
from isolated_trainer import EXPECTED_SHA256, make_trainer_module, replace_once
from diagnostics import linear_layers, evaluate, load_model, validation_data, mc_forward, bias_only_forward
from examples.reviewer_experiments import seed_everything
import numpy as np
import torch
OUT=ROOT/'p3_followup_results'

def csv_write(path,rows):
    rows=list(rows)
    if not rows: raise ValueError(f'No rows for {path}')
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)

def json_write(path,obj):
    path.write_text(json.dumps(obj,indent=2,sort_keys=True,default=lambda x:x.item() if hasattr(x,'item') else str(x))+'\n')

def source_check():
    if hashlib.sha256((ROOT/'main/VisionTransformer_Trainer.py').read_bytes()).hexdigest()!=EXPECTED_SHA256:
        raise RuntimeError('Archived trainer differs; do not modify the expected hash.')
    manifest=Path(__file__).with_name('source_manifest.json')
    for name,digest in json.loads(manifest.read_text()).items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=digest:
            raise RuntimeError(f'Source mismatch: {name}')

def guard():
    source_check()
    # Reuse the previous experiment lock so these two suites cannot overlap.
    return gpu_guard()

def unlock(lock):
    (lock/'owner.json').unlink();lock.rmdir()

def cleanup():
    import gc
    gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()
