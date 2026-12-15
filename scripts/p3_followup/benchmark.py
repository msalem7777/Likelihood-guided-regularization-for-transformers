"""Paired forward-only benchmark of an exactly zero sampled attention branch.

Uses frozen predictive weights from three real original CIFAR-10 checkpoints.
No weight sampling or input transfer is included in latency. Measures full
model forward, including patch embedding, MLP, pooling and classification.
"""
from __future__ import annotations
import time,types,statistics
import numpy as np
import torch
from common import PILOT,OUT,load_model,linear_layers,mc_forward,bias_only_forward,atomic_dir,csv_write,json_write
import json

SIZES=(32,64,128)  # patch size 4 => 64,256,1024 tokens; synthetic scaling
BATCHES=(1,8)

def synchronize(device):
    if device.type=='cuda':torch.cuda.synchronize(device)

@torch.inference_mode()
def compare(model,x,device,repeats=30,warmup=5):
    layers=linear_layers(model);att=[b.self_attn for b in model.encoder]
    linear_original={n:m.forward for n,m in layers};att_original=[m.forward for m in att]
    gen=torch.Generator(device=device).manual_seed(82001)
    original_patches=model.num_patches
    model.num_patches=(x.shape[-1]//model.patch_size)**2
    try:
        for name,m in layers:
            m.forward=types.MethodType(mc_forward,m)
            sw,_=m._get_stds();keep=1-m.avg_dropout_mask
            m._pathway_weight=(m.mean_weight+sw*torch.randn(m.mean_weight.shape,device=device,generator=gen))*(torch.rand(m.mean_weight.shape,device=device,generator=gen)<keep)
            # Condition on the overwhelmingly probable zero-projection event.
            if name.endswith('.self_attn.out_projection'):m._pathway_weight.zero_()
        def set_mode(mode):
            for m,f in zip(att,att_original):m.forward=f if mode=='dense_zero' else types.MethodType(bias_only_forward,m)
        set_mode('dense_zero');dense=model(x);set_mode('bypass');small=model(x)
        err=float((dense-small).abs().max());torch.testing.assert_close(dense,small,atol=1e-6,rtol=1e-5)
        del dense,small
        # Alternate order across paired repeats to reduce clock/warmup bias.
        times={k:[] for k in ('dense_zero','bypass')};peaks={k:[] for k in times}
        for mode in times:
            set_mode(mode)
            for _ in range(warmup):model(x)
            synchronize(device)
        for i in range(repeats):
            for mode in (('dense_zero','bypass') if i%2==0 else ('bypass','dense_zero')):
                set_mode(mode);synchronize(device)
                if device.type=='cuda':
                    torch.cuda.reset_peak_memory_stats(device);mem0=torch.cuda.memory_allocated(device)
                    start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True);start.record()
                t=time.perf_counter();out=model(x)
                if device.type=='cuda':end.record()
                synchronize(device);wall=(time.perf_counter()-t)*1000
                elapsed=start.elapsed_time(end) if device.type=='cuda' else wall
                peak=torch.cuda.max_memory_allocated(device)-mem0 if device.type=='cuda' else 0
                times[mode].append((elapsed,wall));peaks[mode].append(peak);del out
        rows=[]
        for mode in times:
            a=np.asarray(times[mode]);rows.append(dict(mode=mode,batch=len(x),tokens=model.num_patches,img_size=x.shape[-1],repeats=repeats,
              median_device_ms=float(np.median(a[:,0])),median_wall_ms=float(np.median(a[:,1])),p10_device_ms=float(np.quantile(a[:,0],.1)),p90_device_ms=float(np.quantile(a[:,0],.9)),
              max_incremental_allocated_bytes=max(peaks[mode]),max_abs_logit_error=err))
        return rows,times
    finally:
        model.num_patches=original_patches
        for m,f in zip(att,att_original):m.forward=f
        for name,m in layers:
            m.forward=linear_original[name]
            if hasattr(m,'_pathway_weight'):del m._pathway_weight

def run_one(run,stage,device):
    model,spec,args,checkpoint=load_model(run,device);rows=[];raw=[]
    for size in SIZES:
        for b in BATCHES:
            # Timings isolate actual architecture execution, not data loading.
            x=torch.randn(b,3,size,size,generator=torch.Generator().manual_seed(9812+size+b)).to(device)
            result,times=compare(model,x,device)
            rows.extend({'seed':spec['seed'],**r} for r in result)
            for mode,values in times.items():raw.extend(dict(seed=spec['seed'],img_size=size,batch=b,mode=mode,repeat=i,device_ms=v[0],wall_ms=v[1]) for i,v in enumerate(values))
            print(f'BENCH seed={spec["seed"]} size={size} batch={b} speedup={result[0]["median_device_ms"]/result[1]["median_device_ms"]:.3f}',flush=True)
    csv_write(stage/'metrics.csv',rows);csv_write(stage/'raw_timings.csv',raw)
    json_write(stage/'metadata.json',dict(checkpoint=str(checkpoint),gpu=torch.cuda.get_device_name(0) if device.type=='cuda' else 'CPU',torch=torch.__version__,synthetic_inputs=True,conditional_zero_outputs=True))

def run_all(device):
    runs=[]
    for run in sorted(PILOT.glob('run_*')):
        s=json.loads((run/'spec.json').read_text())
        if s['structural_arm']=='legacy' and s['dropconnect_delta']==.1:runs.append(run)
    assert len(runs)==3
    for run in runs:atomic_dir(OUT/'benchmark',run.name,lambda stage:run_one(run,stage,device))
