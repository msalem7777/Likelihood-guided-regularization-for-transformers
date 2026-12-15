"""Live, paired Monte Carlo audit of the actual LM likelihood score.

Reference: minibatch CE(drop)-CE(keep), under the training Gaussian law,
with weights, batch, and other Bernoulli probabilities frozen at each local
update. Common Gaussian noise couples the two conditional distributions.
No claim that finite Monte Carlo draws give an exact expectation.
"""
from __future__ import annotations
import types,time
import numpy as np
import torch
import torch.nn.functional as F
from common import (ROOT,OUT,PathwaySpec,training_args,seed_everything,EXPECTED_SHA256,
                    replace_once,linear_layers,atomic_dir,csv_write,json_write,cleanup)

AUDIT_EPOCHS=(2,10,35,70)  # one-based; before final mask averaging at epoch 71
DRAWS=32
RANDOM_COORDS=4
HIGH_COORDS=1

def plan():
    return [dict(arm=arm,delta=delta,seed=s) for s in range(3) for arm,delta in
            [('legacy',.1),('legacy',.5),('corrected',.1)]]

def audit_forward(self,x):
    return F.linear(x,self._audit_weight,self._audit_bias)

def nll(model,x,y):
    return F.cross_entropy(model(x).double(),y.long()).item()

class Audit:
    def __init__(self,stage,seed,epochs=AUDIT_EPOCHS,draws=DRAWS,random_coords=RANDOM_COORDS,high_coords=HIGH_COORDS):
        self.stage=stage;self.seed=seed;self.epochs=set(epochs);self.draws=draws
        self.random_coords=random_coords;self.high_coords=high_coords;self.active=False;self.rows=[]
    def begin(self,trainer,model,x,y,epoch,batch):
        self.active=(epoch+1 in self.epochs and batch==0)
        if self.active:
            self.epoch=epoch+1;self.batch=batch;self.records=[]
    @torch.no_grad()
    def record(self,model,name,score,field,drop):
        if not self.active:return
        # Capture current sequential background BEFORE this layer is updated.
        # apply_custom_dropout_prob replaces the tensor rather than modifying it.
        masks={n:(m.custom_mask_prob.detach().clone() if m.custom_mask_prob is not None
                  else torch.full_like(m.mean_weight,float(m.p))) for n,m in linear_layers(model)}
        self.records.append((name,score.detach().clone(),field.detach().clone(),drop.detach().clone(),masks))
    @torch.no_grad()
    def finish(self,trainer,model,x,y):
        if not self.active:return
        self.active=False
        start=time.perf_counter()
        layers=dict(linear_layers(model));device=x.device
        # Never disturb the training RNG or cached activations/gradient tensors.
        old_inputs=trainer.layer_inputs.copy()
        old_modes={m:m.training for m in model.modules()}
        forwards={n:m.forward for n,m in layers.items()}
        rng=np.random.default_rng(78131+self.seed*1000+self.epoch)
        gen=torch.Generator(device=device).manual_seed(123701+self.seed*1000+self.epoch)
        rows=[];raw=[]
        try:
            model.eval()
            for m in layers.values():m.forward=types.MethodType(audit_forward,m)
            for name,score,field,newdrop,masks in self.records:
                m=layers[name];flat=score.double().cpu().numpy().reshape(-1)
                random_idx=rng.choice(len(flat),min(self.random_coords,len(flat)),replace=False).tolist()
                # High-score stress cases are intentionally not a random sample.
                ranked=np.argsort(np.where(np.isfinite(flat),flat,-np.inf))[::-1]
                high=[]
                for j in ranked:
                    if len(high)>=self.high_coords:break
                    if int(j) not in random_idx and np.isfinite(flat[j]):high.append(int(j))
                indices=random_idx+high
                values=np.empty((self.draws,len(indices)),dtype=np.float64)
                # Same background, noise and mask uniforms for all candidates in
                # a layer/draw; reuse the baseline loss and flip only one mean.
                for draw in range(self.draws):
                    for n,mod in layers.items():
                        sw,sb=mod._get_stds()
                        keep=torch.rand(mod.mean_weight.shape,device=device,generator=gen)>=masks[n]
                        noise=sw*torch.randn(mod.mean_weight.shape,device=device,generator=gen)
                        mod._audit_weight=noise+mod.mean_weight*keep
                        mod._audit_bias=None if mod.mean_bias is None else mod.mean_bias+sb*torch.randn(mod.mean_bias.shape,device=device,generator=gen)
                        if n==name: target_keep=keep;target_noise=noise
                    base=nll(model,x,y)
                    for c,j in enumerate(indices):
                        ij=np.unravel_index(j,tuple(m.mean_weight.shape));was_kept=bool(target_keep[ij].item())
                        saved=m._audit_weight[ij].clone()
                        m._audit_weight[ij]=target_noise[ij]+(0 if was_kept else m.mean_weight[ij])
                        flipped=nll(model,x,y)
                        m._audit_weight[ij]=saved
                        values[draw,c]=(flipped-base) if was_kept else (base-flipped)
                for c,j in enumerate(indices):
                    ij=np.unravel_index(j,tuple(m.mean_weight.shape));ref=float(values[:,c].mean())
                    se=float(values[:,c].std(ddof=1)/np.sqrt(self.draws)) if self.draws>1 else float('nan')
                    proxy=float(score[ij]);sf=float(field[ij]);b=float(np.log((1-trainer.args.dropconnect_delta)/trainer.args.dropconnect_delta));kl=float(m.mean_weight[ij].square()/(2*trainer._ising_prior_variance()*trainer.train_len))
                    # Direct likelihood-only substitution in the actual earlier-layer logit.
                    p_ref=float(torch.sigmoid(torch.tensor(b+2*sf+ref-1e-9,dtype=torch.float64)))
                    p_proxy=float(torch.sigmoid(torch.tensor(b+2*sf+proxy-1e-9,dtype=torch.float64)))
                    row=dict(epoch=self.epoch,batch=self.batch,layer=name,row=int(ij[0]),col=int(ij[1]),selection='uniform' if c<len(random_idx) else 'high_proxy',
                        proxy=proxy,reference=ref,mc_se=se,abs_error=abs(proxy-ref),signed_error=proxy-ref,
                        old_drop=float(masks[name][ij]),actual_keep=1-float(newdrop[ij]),reconstructed_proxy_keep=p_proxy,reference_keep=p_ref,
                        probability_abs_error=abs(p_ref-(1-float(newdrop[ij]))),structural_field=sf,mean_weight=float(m.mean_weight[ij]),kl_contrast=kl,
                        reference_keep_with_kl=float(torch.sigmoid(torch.tensor(b+2*sf+ref-kl-1e-9,dtype=torch.float64))),
                        nonfinite_proxy_count=int((~np.isfinite(flat)).sum()),layer_size=len(flat),draws=self.draws)
                    rows.append(row);raw.append(values[:,c])
                if not np.isfinite(values).all():raise FloatingPointError(f'Nonfinite reference: {name}')
        finally:
            for n,m in layers.items():
                m.forward=forwards[n]
                for attr in ('_audit_weight','_audit_bias'):
                    if hasattr(m,attr):delattr(m,attr)
            for m,mode in old_modes.items():m.training=mode
            trainer.layer_inputs.clear();trainer.layer_inputs.update(old_inputs)
        csv_write(self.stage/f'epoch_{self.epoch:02d}.csv',rows)
        np.savez_compressed(self.stage/f'epoch_{self.epoch:02d}_draws.npz',contrasts=np.stack(raw))
        self.rows.extend(rows);self.records=[]
        print(f'AUDIT epoch={self.epoch} candidates={len(rows)} draws={self.draws} seconds={time.perf_counter()-start:.1f}',flush=True)

def instrument(audit):
    """Three exact source insertions; execute a private trainer module."""
    import hashlib
    path=ROOT/'main/VisionTransformer_Trainer.py';raw=path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=EXPECTED_SHA256:raise RuntimeError('Source hash mismatch')
    text=raw.decode()
    text=replace_once(text,'                    model = self.models[0] # Forward pass with the weight dropped\n                    pred = model(batch_x)',
        '                    model = self.models[0] # Forward pass with the weight dropped\n                    likelihood_audit.begin(self, model, batch_x, batch_y, epoch, i)\n                    pred = model(batch_x)')
    text=replace_once(text,'                                mask_list.append(L_minus_1_dropout_probs.t())  # Save masks for the current layer in the current batch',
        '                                likelihood_audit.record(model, next_layer_name, saliency_score, structural_field.t(), L_minus_1_dropout_probs.t())\n                                mask_list.append(L_minus_1_dropout_probs.t())  # Save masks for the current layer in the current batch')
    text=replace_once(text,'                    for lname, lmask in zip(captured_layers, mask_list):',
        '                    likelihood_audit.finish(self, model, batch_x, batch_y)\n                    for lname, lmask in zip(captured_layers, mask_list):')
    module=types.ModuleType('p3_live_likelihood_trainer');module.__file__=str(path);module.likelihood_audit=audit
    exec(compile(text,str(path),'exec'),module.__dict__);return module

def run_one(cell,stage):
    seed_everything(cell['seed'])
    spec=PathwaySpec(study='p3_live_likelihood',dataset='cifar10',train_samples=5000,seed=cell['seed'],dropconnect_delta=cell['delta'],structural_arm=cell['arm'],mc_samples=128,calibration_mc=100)
    args=training_args(spec,stage)
    audit=Audit(stage,cell['seed']);module=instrument(audit)
    trainer=module.VisionTransformerTrainer(args);trainer.train()
    assert {r['epoch'] for r in audit.rows}==set(AUDIT_EPOCHS)
    csv_write(stage/'contrasts.csv',[{**cell,**row} for row in audit.rows]);json_write(stage/'spec.json',cell)
    del trainer;cleanup()

def run_all():
    for cell in plan():
        name=f"{cell['arm']}_d{cell['delta']:g}_seed{cell['seed']}"
        print('LIKELIHOOD',name,flush=True)
        atomic_dir(OUT/'likelihood',name,lambda stage:run_one(cell,stage))
