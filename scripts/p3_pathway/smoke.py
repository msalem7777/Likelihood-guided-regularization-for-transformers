"""Small CPU checks: real cloned trainer, real checkpoint restore, common-mask pairing."""
from __future__ import annotations
import contextlib
import io
import json
import sys
import tempfile
from pathlib import Path
import torch
from torch.utils.data import Dataset,DataLoader,random_split
from run import ROOT, training_plan, training_args
from isolated_trainer import make_trainer_module, normalize_field
from diagnostics import load_model, evaluate, intervention_masks, linear_layers
from dataclasses import replace

class TinyImages(Dataset):
    def __init__(self):
        self.images=torch.randn(20,3,8,8,generator=torch.Generator().manual_seed(17))
        self.targets=torch.arange(20)%2
    def __len__(self):return 20
    def __getitem__(self,i):return self.images[i],self.targets[i]

def tiny_loaders(dataset_name,data_dir,batch_size=32,val_split=.2,test_split=.1,image_size=224,num_workers=0,split_seed=42):
    sets=random_split(TinyImages(),[8,10,2],generator=torch.Generator().manual_seed(split_seed))
    return {k:DataLoader(s,batch_size=4,shuffle=k=='train',num_workers=0) for k,s in zip(('train','val','test'),sets)}

def main():
    torch.set_num_threads(1)
    grid=training_plan();assert len(grid)==21
    assert len({(s.pathway_treatment,s.seed) for s in grid})==21
    print('PASS 21 fixed treatment/seed combinations')
    sq=torch.ones(2,32);field=torch.full((3,2),12.8)
    torch.testing.assert_close(normalize_field(field,sq,1e-9),torch.full((3,2),.8))
    torch.testing.assert_close(normalize_field(torch.zeros_like(field),torch.zeros_like(sq),1e-9),torch.zeros_like(field))
    print('PASS aggregate normalization and zero-coupling behavior')
    module=make_trainer_module();module.get_vit_dataloaders=tiny_loaders
    # Run one actual tiny fit for each distinct new intervention. Widths small
    # enough for CPU; the original full trainer remains in use.
    with tempfile.TemporaryDirectory() as temp:
        for i in [0,3,6,9,12,15,18]:
            spec=replace(grid[i],train_samples=8,ising_epochs=2,mc_samples=4,calibration_mc=4)
            args=training_args(spec,Path(temp)/str(i))
            args.use_gpu=False;args.device=torch.device('cpu');args.img_size=8;args.patch_size=4
            args.embed_dim=8;args.num_heads=2;args.depth=2;args.num_classes=2;args.batch_size=4;args.num_workers=0
            capture=io.StringIO()
            try:
                with contextlib.redirect_stdout(capture):
                    trainer=module.VisionTransformerTrainer(args);trainer.train()
                model=trainer.models[0].eval()
                assert model.encoder[0].mlp[0].mean_weight.shape==(8*spec.pathway_mlp_ratio,8)
                if spec.pathway_force_attention_drop:
                    assert all(torch.all(m.avg_dropout_mask==1) for n,m in linear_layers(model) if n.endswith('.self_attn.out_projection'))
                x=TinyImages().images[:4];y=TinyImages().targets[:4]
                rows,prob,votes=evaluate(model,x,y,3,2,123)
                assert abs(rows[1]['expected_dropped_pct']-rows[2]['expected_dropped_pct'])<1e-4
                assert rows[1]['exact_bypass_max_abs_logit_error']<1e-5
                print('PASS actual trainer, paired intervention and exact bypass:',spec.pathway_treatment)
            except Exception:
                print(capture.getvalue());raise
    pilot=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'ising_structural_ablation_cifar10_n5000'/'runs'
    if pilot.is_dir():
        runs=sorted(pilot.glob('run_*'));assert len(runs)==18
        for run in runs:
            model,spec,args,path=load_model(run,torch.device('cpu'))
            base=intervention_masks(model)[0]['baseline']
            assert len(base)==15
            if spec['seed']==0 and spec['dropconnect_delta']==.1:
                x=torch.randn(2,3,args.img_size,args.img_size,generator=torch.Generator().manual_seed(23))
                rows,_,_=evaluate(model,x,torch.tensor([0,1]),2,2,123)
                print('PASS real checkpoint synthetic-input forward:',spec['structural_arm'])
        print('PASS strict checkpoint restore for all 18 pilot models')
    else:print('SKIP real checkpoint check: pilot directory not present')
    print('ALL PATHWAY SMOKE TESTS PASSED')
if __name__=='__main__':main()
