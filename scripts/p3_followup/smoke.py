"""CPU smoke tests of actual trainer instrumentation, task null and exact bypass."""
from __future__ import annotations
import contextlib,io,tempfile
from pathlib import Path
import torch
import numpy as np
from common import ROOT,PathwaySpec,training_args,seed_everything,source_check,linear_layers
from likelihood import Audit,instrument,plan as audit_plan
from token_tasks import Tokens,loader_factory,DesignatedViT,train_one,plan as token_plan
from benchmark import compare
from diagnostics import load_model
from main.VisionTransformer_Trainer import VisionTransformerTrainer

def main():
    torch.set_num_threads(1);source_check()
    assert len(audit_plan())==9 and len(token_plan())==45
    assert len({(c['alpha'],c['treatment'],c['seed']) for c in token_plan()})==45
    print('PASS source manifest and fixed grids')
    ds0=Tokens(128,0,123);ds1=Tokens(128,1,123)
    torch.testing.assert_close(ds0.images,ds1.images);torch.testing.assert_close(ds1.local_prob,torch.full((128,),.5))
    torch.testing.assert_close(ds0.local_prob,ds0.prob)
    print('PASS common synthetic covariates and exact local-only Bayes null')
    # Prove that the implementation does not accidentally leak remote tokens
    # into the readout through patch extraction or normalization.
    model=DesignatedViT(img_size=2,patch_size=1,num_classes=2,embed_dim=8,depth=2,num_heads=2,device=torch.device('cpu')).eval()
    for name,mod in linear_layers(model):
        if name.endswith('.self_attn.out_projection'):mod.apply_custom_dropout_prob(torch.ones_like(mod.mean_weight))
    x=ds1.images[:8].clone();changed=x.clone();changed[:,:,0,1]*=-1;changed[:,:,1,:]+=3
    with torch.no_grad():torch.testing.assert_close(model(x),model(changed),atol=0,rtol=0)
    print('PASS designated readout is exactly insensitive to non-readout tokens when attention is off')
    # The final-layer estimator is not an LM proxy: verify the separate
    # archived mean-weight/no-bias estimator against brute-force paired masks.
    from main.VisionTransformer_Trainer import fast_compute_weight_dropout
    from transformer_layers.bbb_linear import BBBLinear
    import torch.nn.functional as F
    layer=BBBLinear(3,2,device=torch.device('cpu'))
    g=torch.Generator().manual_seed(441);act=torch.randn(4,3,generator=g);y=torch.tensor([0,1,1,0]);masks=torch.randint(0,2,(5,2,3),generator=g).float()
    d=fast_compute_weight_dropout(layer,act,y,dropconnect_delta=.1,full_masks=masks,prior_variance=2.,train_len=10)
    W=layer.mean_weight.detach();expected=torch.zeros_like(W)
    for c in range(2):
        for j in range(3):
            diffs=[]
            for mask in masks:
                k=mask.clone();q=mask.clone();k[c,j]=1;q[c,j]=0
                diffs.append(F.cross_entropy(act@(W*q).T,y)-F.cross_entropy(act@(W*k).T,y))
            expected[c,j]=torch.sigmoid(-torch.stack(diffs).mean()+np.log(.1/.9)+W[c,j].square()/40.)
    torch.testing.assert_close(d,expected,atol=1e-6,rtol=1e-5)
    print('PASS archived final-layer direct contrast against brute-force paired masks')
    with tempfile.TemporaryDirectory() as tmp:
        tmp=Path(tmp);ds=Tokens(24,1,271)
        # Same image-based architecture and RNG, with/without live instrumentation.
        # Small synthetic images let the real trainer exercise every layer on CPU.
        audit=Audit(tmp,0,epochs=(2,),draws=3,random_coords=1,high_coords=0)
        m=instrument(audit)
        import main.VisionTransformer_Trainer as base
        loader=loader_factory(ds,8,8,4);old=base.get_vit_dataloaders;base.get_vit_dataloaders=loader;m.get_vit_dataloaders=loader
        states=[]
        try:
            for i,cls in enumerate((base.VisionTransformerTrainer,m.VisionTransformerTrainer)):
                seed_everything(123)
                spec=PathwaySpec(study='smoke',dataset='cifar10',train_samples=8,seed=0,dropconnect_delta=.1,ising_epochs=2,mc_samples=4,calibration_mc=3)
                args=training_args(spec,tmp/str(i));args.use_gpu=False;args.device=torch.device('cpu');args.img_size=2;args.patch_size=1;args.embed_dim=8;args.num_heads=2;args.num_classes=2;args.batch_size=4;args.num_workers=0
                cap=io.StringIO()
                try:
                    with contextlib.redirect_stdout(cap):
                        trainer=cls(args);trainer.train()
                    states.append({k:v.clone() for k,v in trainer.models[0].state_dict().items()})
                except Exception:print(cap.getvalue());raise
        finally:base.get_vit_dataloaders=old
        assert len(audit.rows)==14 and all(np.isfinite(r['reference']) for r in audit.rows)
        for key in states[0]:torch.testing.assert_close(states[0][key],states[1][key],atol=0,rtol=0)
        for r in audit.rows:
            if np.isfinite(r['proxy']):assert abs(r['actual_keep']-r['reconstructed_proxy_keep'])<1e-6
        print('PASS live audit: 14 earlier layers; identical final state with/without instrumentation')
        for treatment in ('original','reinforcing','independent','normalized_original','forced_off'):
            cell=next(c for c in token_plan() if c['treatment']==treatment and c['alpha']==1 and c['seed']==0)
            stage=tmp/treatment;stage.mkdir();cap=io.StringIO()
            try:
                with contextlib.redirect_stdout(cap):rows=train_one(cell,stage,torch.device('cpu'),ntrain=32,nval=16,nmonitor=8,epochs=2,width=8,n_mc=3)
                assert len(rows)==2 and all(np.isfinite(r['nll']) for r in rows)
                if treatment=='forced_off':assert rows[0]['prob_both_attention_outputs_all_dropped']==1
                print('PASS actual designated-token trainer:',treatment)
            except Exception:print(cap.getvalue());raise
    # Real saved checkpoints, same sampled weights, exact branch bypass.
    for run in sorted((ROOT/'ising_structural_ablation_cifar10_n5000/runs').glob('run_*')):
        import json
        spec=json.loads((run/'spec.json').read_text())
        if spec['structural_arm']=='legacy' and spec['dropconnect_delta']==.1:
            model,_,_,_=load_model(run,torch.device('cpu'))
            rows,_=compare(model,torch.randn(1,3,32,32),torch.device('cpu'),repeats=2,warmup=1)
            assert rows[0]['max_abs_logit_error']<1e-5 and rows[1]['max_abs_logit_error']<1e-5
    print('PASS real checkpoint exact bypass timing harness (CPU, not GPU evidence)')
    print('ALL FOLLOWUP SMOKE TESTS PASSED')
if __name__=='__main__':main()
