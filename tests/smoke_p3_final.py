"""Real miniature fits for all four methods; no dataset download or test in training."""
import argparse
from dataclasses import replace, asdict
from unittest.mock import patch
import math
import sys
import tempfile
from pathlib import Path
import torch
from torch.utils.data import TensorDataset,DataLoader,Subset
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from examples import p3_final_rerun as final
from examples import reviewer_experiments as reviewer
from main.VisionTransformer_Trainer import VisionTransformerTrainer
from utils.dual_checkpoint import restore_snapshot
from utils.ising_structure import expected_mask_sparsity

class TinyData(TensorDataset):
    @property
    def targets(self): return self.tensors[1]

class GuardedLoader:
    def __init__(self,loader,owner): self.loader=loader;self.owner=owner
    def __iter__(self):
        assert self.owner.training_finished, 'Test partition accessed during training'
        return iter(self.loader)
    def __len__(self): return len(self.loader)

class TinyTrainer(VisionTransformerTrainer):
    def __init__(self,args):
        super().__init__(args);self.training_finished=False
        g=torch.Generator().manual_seed(42)
        base=TinyData(torch.randn(80,3,8,8,generator=g),torch.arange(80)%2)
        self.ds={k:Subset(base,inds) for k,inds in [('train',range(12)),('val',range(12,72)),('test',range(72,80))]}
        self.loaders={k:DataLoader(v,batch_size=4,shuffle=k=='train') for k,v in self.ds.items()}
        self.loaders['test']=GuardedLoader(self.loaders['test'],self)
    def _get_data(self,flag):
        if flag=='train': self.train_len=len(self.ds['train']);self.train_pos=6
        return self.ds[flag],self.loaders[flag]


def smoke_likelihood(device):
    from main.VisionTransformer_Trainer import fast_compute_weight_dropout
    from transformer_layers.bbb_linear import BBBLinear
    import torch.nn.functional as F
    from utils.p3_outgoing import sample_final_layer_noise, normalization_axis
    assert normalization_axis('incoming')==0 and normalization_axis('outgoing')==1
    layer=BBBLinear(3,2,posterior_log_std=-4).to(device)
    with torch.no_grad():
        layer.mean_weight.copy_(torch.tensor([[.5,-.7,.2],[-.1,.3,.8]],device=device))
        layer.mean_bias.copy_(torch.tensor([1.2,-.9],device=device))
    x=torch.tensor([[.4,.8,-.2],[-.6,.2,.9]],device=device);y=torch.tensor([0,1],device=device)
    masks=torch.tensor([[[1.,0.,1.],[0.,1.,0.]],[[0.,1.,0.],[1.,0.,1.]]],device=device)
    # Share EXACT noise for the vectorized calculation and independent reference.
    torch.manual_seed(119)
    if device=='cuda': torch.cuda.manual_seed_all(119)
    noise=sample_final_layer_noise(layer,2)
    with patch('main.VisionTransformer_Trainer.sample_final_layer_noise',return_value=noise):
        got=fast_compute_weight_dropout(layer,x,y,dropconnect_delta=.25,full_masks=masks,
                  prior_variance=10.,train_len=12,likelihood_mode='paired_gaussian',candidate_chunk_size=2)
    w=layer.mean_weight.detach();b=layer.mean_bias.detach();ref=torch.empty_like(w)
    for c in range(2):
        for d in range(3):
            ds=[]
            for i in range(2):
                keep=masks[i].clone();drop=masks[i].clone();keep[c,d]=1.;drop[c,d]=0.
                z1=x@(w*keep+noise[i]).T+b;z0=x@(w*drop+noise[i]).T+b
                ds.append(F.cross_entropy(z0,y)-F.cross_entropy(z1,y))
            contrast=torch.stack(ds).mean()
            ref[c,d]=torch.sigmoid(-contrast+math.log(.25/.75)+w[c,d]**2/(2*10*12))
    torch.testing.assert_close(got,ref,atol=1e-6,rtol=1e-5)
    print('PASS: paired Gaussian + fitted bias vs brute-force retained/dropped reference')


def smoke(device):
    torch.set_num_threads(1)
    smoke_likelihood(device)
    assert len(final.build_tasks('counteracting'))==1106
    assert len(final.build_tasks('both'))==1612
    assert len(final.build_tasks('reinforcing'))==1106
    from utils.ising_structure import structural_multiplier, scale_structural_field
    field = torch.tensor([1., -2.], device=device)
    for sign, multiplier in [('counteracting', 1), ('reinforcing', -1), ('independent', 0)]:
        assert structural_multiplier(sign) == multiplier
        torch.testing.assert_close(scale_structural_field(field, sign), field * multiplier)
    for selection in ('counteracting', 'reinforcing', 'both'):
        grid = final.build_tasks(selection)
        assert all(t.spec.structural_arm == t.group.split('__', 1)[0]
                   for t in grid if t.spec.method == 'ising_lm')
        assert {t.spec.structural_arm for t in grid if t.spec.method == 'ising_lm'} == (
            {'counteracting', 'reinforcing'} if selection == 'both' else {selection})
        assert all(t.spec.structural_normalization == 'incoming' for t in grid)
    print('PASS: explicit sign names and three selectable grids')
    with tempfile.TemporaryDirectory() as tmp:
        for method in ('ising_lm','dropout','dropconnect','sparse_vd'):
            reviewer.seed_everything(0)
            t=next(t for t in final.build_tasks('counteracting') if t.spec.method==method)
            stage=Path(tmp)/method;stage.mkdir()
            a=final.build_args(t,stage,Path(tmp));a.use_gpu=device=='cuda';a.device=torch.device(device)
            a.img_size=8;a.patch_size=4;a.embed_dim=8;a.num_heads=2;a.depth=1;a.num_classes=2
            a.train_epochs=1 if method=='ising_lm' else 3;a.ising_epochs=2 if method=='ising_lm' else 0
            a.addtl_ft=0;a.num_workers=0;a.mc_samples=2;a.batch_size=4
            # Mirror the production evaluator and file checks on a small complete
            # synthetic dataset with the same 10% test convention.
            t=replace(t,spec=replace(t.spec,train_samples=12,pilot_epochs=a.train_epochs,
                                    ising_epochs=a.ising_epochs,calibration_mc=2,mc_samples=2))
            trainer=TinyTrainer(a);trainer.train();trainer.training_finished=True
            final.shared.write_rows(stage/'trajectory.csv',trainer.dual_checkpoint.history)
            final.shared.save_json_atomic(stage/'spec.json',{'key':t.key,'global_index':t.index,**asdict(t.spec)})
            h=trainer.dual_checkpoint.history;assert len(h)==3
            eligible=[r for r in h if r['eligible']];best=min(eligible,key=lambda r:(r['validation_loss'],-r['epoch']))
            for label,ref in [('best_validation',best),('final_epoch',h[-1])]:
                p=stage/'checkpoints'/f'{label}.pth'; meta=restore_snapshot(trainer,p)
                assert meta['epoch']==ref['epoch']
                val=trainer.vali(trainer.loaders['val'],trainer._select_criterion(),trainer.models[0])
                assert math.isclose(val,ref['validation_loss'],rel_tol=1e-6,abs_tol=1e-6),(method,label,val,ref)
                if method=='ising_lm':
                    expected,total,_=expected_mask_sparsity(trainer.models[0]);assert 0<=expected<=total
                x=trainer.predict_mc_posterior_weight_sampling_quantiles(n_mc=2,n_quantiles=2,chunk_size=4)[0]
                assert len(x)==8
                final.evaluate_snapshot(trainer,t,p,stage/label,0.0)
            with patch.dict(reviewer.DATASET_TOTALS,{t.spec.dataset:80}):
                rows=final.validate(t,stage,full=True)
                assert len(rows)==2
            print('PASS:',method,'fixed budget, checkpoint restoration, no test during fit, MC prediction, artifact validation')
    print('PASS: final campaign smoke')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--device',choices=['cpu','cuda'],default='cpu');a=p.parse_args();smoke(a.device)
