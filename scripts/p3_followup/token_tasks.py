"""Controlled tasks requiring access to a remote token, using the actual trainer.

A designated-token readout (not pooling) makes the no-communication null exact.
Other tokens are independent nuisance. Roles are encoded explicitly, not inferred
from unprovided positional embeddings. Same inputs/uniforms across alpha.
"""
from __future__ import annotations
import numpy as np
import torch
from torch.utils.data import Dataset,Subset,DataLoader
from transformer_layers.bbb_ViT import VisionTransformerWithBBB
from common import (OUT,PathwaySpec,training_args,seed_everything,make_trainer_module,
                    evaluate,atomic_dir,csv_write,json_write,cleanup,linear_layers)

NTRAIN,NVAL,NMONITOR=2048,2048,512
EPOCHS=40
ALPHAS=(0.,.5,1.)
CELLS=[('original','legacy',False,False),('reinforcing','corrected',False,False),
       ('independent','independent',False,False),('normalized_original','legacy',True,False),
       ('forced_off','independent',False,True)]

def plan():
    return [dict(treatment=t,arm=a,normalized=n,forced=f,alpha=alpha,seed=s)
            for s in range(3) for alpha in ALPHAS for t,a,n,f in CELLS]

class Tokens(Dataset):
    def __init__(self,n,alpha,seed):
        g=torch.Generator().manual_seed(seed)
        bits=torch.randint(0,2,(n,2),generator=g).float()*2-1
        a,b=bits[:,0],bits[:,1]
        # 4 tokens with three channels. Channel 1 denotes token role; the
        # designated token is always first. Neither B nor label leaks into it.
        tokens=torch.zeros(n,4,3)
        tokens[:,:,0]=torch.randn(n,4,generator=g)*.3
        tokens[:,:,2]=torch.randn(n,4,generator=g)*.3
        tokens[:,0,0]=a;tokens[:,1,0]=b
        tokens[:,0,1]=1;tokens[:,1,1]=-1
        tokens[:,2:,1]=0
        self.images=tokens.transpose(1,2).reshape(n,3,2,2).contiguous()
        self.prob=torch.sigmoid(4*((1-alpha)*a+alpha*a*b))
        self.targets=(torch.rand(n,generator=g)<self.prob).long()
        self.a=a;self.b=b
        # P(Y=1|A) averages the two equally likely values of B.
        self.local_prob=.5*(torch.sigmoid(4*a)+torch.sigmoid(4*(1-2*alpha)*a))
    def __len__(self):return len(self.targets)
    def __getitem__(self,i):return self.images[i],self.targets[i]

class DesignatedViT(VisionTransformerWithBBB):
    def forward(self,x):
        # Exactly the archived patch-embedding and encoder path, followed by
        # a first-token readout instead of mean pooling.
        b=x.shape[0]
        patches=x.unfold(2,self.patch_size,self.patch_size).unfold(3,self.patch_size,self.patch_size)
        patches=patches.reshape(b,3,-1,self.patch_size,self.patch_size)
        patches=patches.permute(0,2,1,3,4).reshape(b,self.num_patches,-1)
        x=self.patch_embedding(patches)
        for layer in self.encoder:x=layer(x)
        return self.classification_head(x[:,0,:])

def loader_factory(ds,ntrain,nval,batch_size=32):
    # Nonoverlapping ranges of one IID synthetic sample; fixed across treatments.
    def factory(**kw):
        subsets=[Subset(ds,list(range(0,ntrain))),Subset(ds,list(range(ntrain,ntrain+nval))),Subset(ds,list(range(ntrain+nval,len(ds))))]
        return {k:DataLoader(s,batch_size=kw.get('batch_size',batch_size) if k=='train' else 256,shuffle=k=='train',num_workers=0)
                for k,s in zip(('train','val','test'),subsets)}
    return factory

def oracle_metrics(prob,y):
    p=prob.double();y=y.double();return dict(accuracy=float(((p>=.5)==y.bool()).double().mean()),nll=float(-(y*p.log()+(1-y)*torch.log1p(-p)).mean()),
        expected_accuracy=float(torch.maximum(p,1-p).mean()))

def train_one(cell,stage,device,ntrain=NTRAIN,nval=NVAL,nmonitor=NMONITOR,epochs=EPOCHS,width=32,n_mc=100):
    seed_everything(cell['seed']);ds=Tokens(ntrain+nval+nmonitor,cell['alpha'],61200+cell['seed'])
    module=make_trainer_module();module.VisionTransformerWithBBB=DesignatedViT
    module.get_vit_dataloaders=loader_factory(ds,ntrain,nval)
    spec=PathwaySpec(study='p3_token_tasks',dataset='cifar10',train_samples=ntrain,seed=cell['seed'],dropconnect_delta=.1,
          posterior_log_std=-4.,pilot_epochs=1,ising_epochs=epochs,mc_samples=128,calibration_mc=n_mc,
          structural_arm=cell['arm'],pathway_mlp_ratio=16,pathway_normalize=cell['normalized'],pathway_force_attention_drop=cell['forced'],pathway_treatment=cell['treatment'])
    args=training_args(spec,stage);args.dataset='synthetic_tokens';args.use_gpu=device.type=='cuda';args.device=device
    args.img_size=2;args.patch_size=1;args.embed_dim=width;args.num_heads=4 if width>=4 else 1;args.depth=2;args.num_classes=2;args.batch_size=32;args.num_workers=0
    trainer=module.VisionTransformerTrainer(args);trainer.train();model=trainer.models[0].eval()
    if cell['forced']:
        assert all(torch.all(m.avg_dropout_mask==1) for n,m in linear_layers(model) if n.endswith('.self_attn.out_projection'))
    x=ds.images[ntrain:ntrain+nval];y=ds.targets[ntrain:ntrain+nval]
    rows,probs,votes=evaluate(model,x,y,n_mc,256,99100+cell['seed'],('baseline','attention_off'))
    oracle=oracle_metrics(ds.prob[ntrain:ntrain+nval],y);local=oracle_metrics(ds.local_prob[ntrain:ntrain+nval],y)
    rows=[{**cell,**row,**{'bayes_'+k:v for k,v in oracle.items()},**{'local_'+k:v for k,v in local.items()}} for row in rows]
    csv_write(stage/'metrics.csv',rows);json_write(stage/'spec.json',{**cell,'train_n':ntrain,'validation_n':nval,'monitor_n':nmonitor,'pilot_epochs':1,'ising_epochs':epochs,'width':width,'data_seed':61200+cell['seed']})
    np.savez_compressed(stage/'predictions.npz',labels=y.numpy(),bayes_prob=ds.prob[ntrain:ntrain+nval].numpy(),local_prob=ds.local_prob[ntrain:ntrain+nval].numpy(),**{'prob_'+k:v for k,v in probs.items()},**{'votes_'+k:v for k,v in votes.items()})
    del trainer,model;cleanup()
    return rows

def run_all(device):
    for cell in plan():
        name=f"alpha{cell['alpha']:g}_{cell['treatment']}_seed{cell['seed']}"
        print('TOKEN',name,flush=True)
        atomic_dir(OUT/'tokens',name,lambda stage:train_one(cell,stage,device))
