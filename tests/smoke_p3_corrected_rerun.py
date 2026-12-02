"""Check historical grid, all partition counts, atomic claims, and real CPU fits.
No downloads, GPU allocation, or benchmark training required.
"""
from __future__ import annotations
import contextlib
import io
import multiprocessing as mp
import tempfile
from pathlib import Path
from unittest.mock import patch
import sys
import torch
from torch.utils.data import Dataset, DataLoader, random_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from examples import p3_corrected_rerun as rerun
from scripts import p3_rerun_worker as worker
import main.VisionTransformer_Trainer as trainer_module


def claim_once(path, task, q):
    q.put(worker.claim(Path(path), task) is not None)


def test_grid_and_queue():
    tasks = rerun.build_tasks()
    assert len(tasks) == 506
    for t in tasks:
        args = rerun.build_args(t, t.spec, Path('/tmp/p3-unused'))
        assert args.split_seed == t.spec.seed
        assert args.final_layer_mask_mode == t.spec.final_layer_mask_mode
        assert args.ising_structural_arm == t.spec.structural_arm
    assert len({(t.spec.dataset,t.spec.train_samples,t.spec.seed,t.spec.dropconnect_delta)
                for t in tasks if t.group == 'main'}) == 240
    assert all(t.exclusive_gpu for t in tasks)
    assert all(t.spec.structural_arm == 'corrected' and t.spec.method == 'ising_lm' for t in tasks)
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        claims = root / 'claims'; claims.mkdir()
        plans = rerun.plan_rows(tasks)
        selected = plans[0]
        q = mp.Queue()
        children = [mp.Process(target=claim_once,args=(claims,selected,q)) for _ in range(8)]
        for child in children: child.start()
        outcomes = [q.get(timeout=10) for child in children]
        for child in children: child.join(10); assert child.exitcode == 0
        assert sum(outcomes) == 1
        picked = worker.select_task(plans, root, claims)
        assert picked and picked[0]['key'] != selected['key']
    print('PASS 506-task historical grid, exact split counts, atomic claims')


class TinyImages(Dataset):
    def __init__(self):
        self.images = torch.randn(20,3,8,8,generator=torch.Generator().manual_seed(17))
        self.targets = torch.arange(20) % 2
    def __len__(self): return 20
    def __getitem__(self,i): return self.images[i],self.targets[i]


def tiny_loaders(dataset_name, data_dir, batch_size=32, val_split=.2,
                 test_split=.1, image_size=224, num_workers=0, split_seed=42):
    subsets = random_split(TinyImages(), [8,10,2], generator=torch.Generator().manual_seed(split_seed))
    return {k:DataLoader(s,batch_size=4,shuffle=k=='train',num_workers=0)
            for k,s in zip(('train','val','test'),subsets)}


def test_real_training_paths():
    original = rerun.build_args
    def tiny_args(t,s,d):
        a = original(t,s,d)
        a.use_gpu=False; a.device=torch.device('cpu'); a.img_size=8; a.patch_size=4
        a.embed_dim=8; a.num_heads=2; a.depth=2; a.num_classes=2; a.batch_size=4; a.num_workers=0
        return a
    with tempfile.TemporaryDirectory() as temp, patch.dict(rerun.reviewer.DATASET_TOTALS, {'cifar10':20}), patch.object(rerun,'build_args',tiny_args), patch.object(trainer_module,'get_vit_dataloaders',tiny_loaders):
        root=Path(temp)
        tasks=[]
        for i,(mode,protocol,method,arm,ising) in enumerate([
            ('full','paper','ising_lm','corrected',2),
            ('full','reviewer','ising_lm','corrected',2),
        ]):
            spec=rerun.RerunSpec('smoke','cifar10',8,0,method=method,pilot_epochs=1,
                                  ising_epochs=ising,mc_samples=4,calibration_mc=4,
                                  final_layer_mask_mode=mode,evaluation_protocol=protocol,
                                  structural_arm=arm)
            t=rerun.Task('smoke',i,spec); tasks.append(t)
            capture=io.StringIO()
            try:
                with contextlib.redirect_stdout(capture):
                    if protocol=='paper':
                        rerun.paper.run_one(i,spec,t.output_root(root),args_builder=lambda s,d:tiny_args(t,s,d))
                    else:
                        rerun.reviewer_run(t,root)
                row=rerun.read_completed(t,root,True)
                assert int(row['global_index'])==i
                if ising: assert int(row['structural_multiplier'])==-1
                print('PASS actual CPU trainer and artifacts:',mode,protocol,method)
            except Exception:
                print(capture.getvalue()); raise
        with contextlib.redirect_stdout(io.StringIO()):
            status=rerun.summarize(tasks,root,True)
        assert status['completed']==2 and not status['invalid']
        assert (root/'corrected_summary.csv').is_file()
    print('PASS corrected result aggregation')


if __name__=='__main__':
    torch.set_num_threads(1)
    test_grid_and_queue()
    test_real_training_paths()
    print('ALL P3 RERUN SMOKE TESTS PASSED')
