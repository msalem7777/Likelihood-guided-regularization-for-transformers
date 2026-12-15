"""Small synthetic tests of arbitrary depth and name-independent propagation."""
from pathlib import Path
import random
import sys
import tempfile

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from examples.train_vit import parser, build_args
from main.VisionTransformer_Trainer import VisionTransformerTrainer
from transformer_layers.bbb_linear import BBBLinear
from utils.dual_checkpoint import restore_snapshot
from utils.ising_traversal import backward_ising_groups, validate_depth, pooled_structural_connections


class TinyTrainer(VisionTransformerTrainer):
    def __init__(self, args, model=None):
        super().__init__(args, model=model)
        g = torch.Generator().manual_seed(9)
        base = TensorDataset(torch.randn(24, 3, 8, 8, generator=g), torch.arange(24)%2)
        self.parts = {k: Subset(base, ids) for k, ids in (
            ("train", range(12)), ("val", range(12,20)), ("test", range(20,24)))}

    def _get_data(self, flag):
        part = self.parts[flag]
        if flag == "train":
            self.train_len = len(part)
            self.train_pos = 6
        return part, DataLoader(part, batch_size=4, shuffle=False)


class CustomModel(nn.Module):
    """Different names AND deliberately different registration/forward order."""
    def __init__(self):
        super().__init__()
        self.answer = BBBLinear(8,2)
        self.right = BBBLinear(8,8)
        self.begin = BBBLinear(192,8)
        self.left = BBBLinear(8,8)
        self.middle = BBBLinear(8,8)

    def forward(self, x):
        h = self.begin(x.flatten(1))
        return self.answer((self.left(h)+self.middle(h)+self.right(h))/3)

    def ising_groups(self):
        return ((self.begin,), (self.left,self.middle,self.right), (self.answer,))


def check_fit(stage, depth, model=None):
    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    options = parser().parse_args(["--output", str(stage), "--device", "cpu", "--depth", str(depth)])
    args = build_args(options)
    args.img_size=8; args.patch_size=4; args.embed_dim=8; args.num_heads=2; args.num_classes=2
    args.batch_size=4; args.mc_samples=2
    trainer = TinyTrainer(args, model=model)
    model = trainer.models[0]
    groups = backward_ising_groups(model)
    actual = {name: layer for name,layer in model.named_modules() if isinstance(layer,BBBLinear)}
    if not isinstance(model, CustomModel):
        assert len(actual) == 6*depth+3
    else:
        assert groups[0][0] is model.answer and groups[-1][0] is model.begin
        assert list(reversed([m for m in model.modules() if isinstance(m,BBBLinear)])) != [m for g in groups for m in g]
    trainer.train()
    assert set(trainer._mask_history) == set(actual)
    for name,layer in actual.items():
        for mask in trainer._mask_history[name]:
            assert mask.shape == layer.mean_weight.shape
            assert torch.isfinite(mask).all() and ((mask>=0)&(mask<=1)).all()
    for label in ("best_validation","final_epoch"):
        restore_snapshot(trainer, Path(args.checkpoints)/f"{label}.pth")
        assert all(hasattr(layer,"avg_dropout_mask") for layer in actual.values())
        result=trainer.predict_mc_posterior_weight_sampling_quantiles(n_mc=2,n_quantiles=2,chunk_size=4)[0]
        assert len(result)==4
    print(f"PASS: {type(model).__name__}, depth={depth}, all masks and checkpoints")


def main():
    torch.set_num_threads(1)
    for invalid in (-1,True,1.5,"2",None):
        try: validate_depth(invalid)
        except ValueError: pass
        else: raise AssertionError(f"Invalid depth accepted: {invalid!r}")
    model = CustomModel()
    groups=backward_ising_groups(model)
    assert groups[1] == (model.left, model.middle, model.right)
    # Verify pooled field against the original explicit triplet expression.
    g=groups[1]; masks={m:torch.rand_like(m.mean_weight) for m in g}
    for axis in (0,1):
        v,k,q=g
        ref=((2*masks[v].t()-1)*(v.mean_weight**2).t()+(2*masks[k].t()-1)*(k.mean_weight**2).t()+(2*masks[q].t()-1)*(q.mean_weight**2).t())/(torch.sum((v.mean_weight**2).t(),dim=axis,keepdim=True)+torch.sum((k.mean_weight**2).t(),dim=axis,keepdim=True)+torch.sum((q.mean_weight**2).t(),dim=axis,keepdim=True)+1e-9)
        torch.testing.assert_close(pooled_structural_connections(g,masks,axis,1e-9),ref,rtol=0,atol=0)
    # A bad declaration must fail before training.
    original=model.ising_groups
    model.ising_groups=lambda: ((model.begin,), (model.answer,))
    try: backward_ising_groups(model)
    except ValueError: pass
    else: raise AssertionError("Incomplete topology accepted")
    model.ising_groups=original
    with tempfile.TemporaryDirectory(prefix="lgr_module_smoke_") as temporary:
        root=Path(temporary)
        for depth in (0,1,2,3,6,12):
            check_fit(root/f"depth_{depth}",depth)
        check_fit(root/"renamed_custom",0,model=CustomModel())
    print("PASS: module-based Ising traversal")


if __name__ == "__main__":
    main()
