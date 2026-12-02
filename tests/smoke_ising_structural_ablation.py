"""CPU-only smoke tests: actual trainer equations, BBBLinear, and tiny full runs.

No download, real benchmark data, or GPU allocation is required.  The synthetic
training runs exercise the real ViT, including Q/K/V projections, and the real
paper runner's artifact writing/validation. They do not measure performance.
"""
from __future__ import annotations

import ast
import contextlib
import io
import math
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, random_split

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from examples.ising_structural_ablation import (
    ARMS, AblationSpec, ablation_args, build_matrix, read_completed, summarize,
)
from examples.paper_full_reproduction import run_one
from transformer_layers.bbb_linear import BBBLinear
from utils.ising_structure import scale_structural_field, structural_multiplier
import main.VisionTransformer_Trainer as trainer_module


def test_actual_equations():
    """Extract the actual assignment expressions, not a reimplementation."""
    tree = ast.parse((ROOT / "main/VisionTransformer_Trainer.py").read_text())
    def assignments(name):
        return [n for n in ast.walk(tree) if isinstance(n, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == name for t in n.targets)]
    structural = assignments("L_minus_1_connec")
    assert len(structural) == 2, "Expected ordinary and Q/K/V structural branches"
    ordinary = next(n for n in structural if "layer.mean_weight" in ast.unparse(n))
    attention = next(n for n in structural if "attention_triplet" in ast.unparse(n))
    nodes = [assignments("structural_field"), assignments("a_i_tensor"),
             assignments("L_minus_1_dropout_probs")]
    field_nodes = sorted(nodes[0], key=lambda n: n.lineno)
    a_node = next(n for n in nodes[1] if "structural_field" in ast.unparse(n))
    prob_node = next(n for n in nodes[2] if "torch.exp" in ast.unparse(n))
    assert len(field_nodes) == 2
    downstream = BBBLinear(2, 2, bias=False)
    upstream = BBBLinear(1, 2, bias=False)
    with torch.no_grad():
        downstream.mean_weight.copy_(torch.tensor([[3., 1.], [1., 3.]]))
        upstream.mean_weight.fill_(1.)
    # A is 90% retained; B is 90% dropped. Equal input saliency isolates structure.
    mask = torch.tensor([[.1, .1], [.9, .9]])
    eps = 1e-9
    env_base = dict(torch=torch, np=np, layer=downstream, mask=mask,
                    mask_Q=mask, mask_K=mask, mask_V=mask,
                    attention_triplet={k: downstream.mean_weight for k in ("query", "key", "value")},
                    epsilon=eps, num_rows=1, saliency_score=torch.zeros(2, 1),
                    delta_term=0., scale_structural_field=scale_structural_field)
    for branch in (ordinary, attention):
        outputs = {}
        for arm in ARMS:
            env = dict(env_base, structural_arm=arm)
            for n in [branch, *field_nodes, a_node, prob_node]:
                exec(compile(ast.Module(body=[n], type_ignores=[]), "trainer_assignment", "exec"), env)
            p = env["L_minus_1_dropout_probs"].t().detach()
            upstream.apply_custom_dropout_prob(p)
            upstream.eval()
            with torch.no_grad():
                output = upstream(torch.ones(1, 1)).squeeze()
            assert torch.allclose(output, (1-p).squeeze(), atol=1e-7)
            outputs[arm] = output
        expected = torch.sigmoid(torch.tensor([-1.28, 1.28]))
        assert torch.allclose(outputs["legacy"], expected, atol=1e-6)
        assert torch.allclose(outputs["corrected"], expected.flip(0), atol=1e-6)
        assert torch.allclose(outputs["independent"], torch.full((2,), .5))
        print(f"PASS {('ordinary' if branch is ordinary else 'Q/K/V')}: "
              f"legacy={outputs['legacy'].tolist()}, corrected={outputs['corrected'].tolist()}, "
              f"independent={outputs['independent'].tolist()}")
    # With nonzero saliency, legacy must exactly reproduce the old expression.
    generator = torch.Generator().manual_seed(42)
    raw = torch.randn(4, 3, generator=generator)
    saliency = torch.rand(4, 3, generator=generator)
    old = raw + 0.5 * saliency
    assert torch.equal(scale_structural_field(raw, "legacy") + 0.5 * saliency, old)
    assert torch.equal(scale_structural_field(raw, "corrected") + 0.5 * saliency, -raw + 0.5 * saliency)
    assert torch.equal(scale_structural_field(raw, "independent") + 0.5 * saliency, 0.5 * saliency)
    print("PASS unchanged legacy arithmetic; saliency unchanged in all arms")
    # Ensure an invalid treatment cannot silently fall back to the control.
    try:
        structural_multiplier("typo")
    except ValueError:
        pass
    else:
        raise AssertionError("Invalid treatment was accepted")


def test_matched_grid():
    specs = build_matrix()
    assert len(specs) == 18
    for i in range(0, 18, 3):
        triplet = specs[i:i+3]
        assert tuple(s.structural_arm for s in triplet) == ARMS
        assert len({(s.dataset, s.train_samples, s.seed, s.dropconnect_delta,
                     s.mc_samples, s.calibration_mc, s.ising_epochs) for s in triplet}) == 1
    print("PASS 18-run matched grid")


class SyntheticImages(Dataset):
    def __init__(self):
        generator = torch.Generator().manual_seed(987)
        self.images = torch.randn(16, 3, 8, 8, generator=generator)
        self.targets = torch.arange(16) % 2
    def __len__(self):
        return len(self.targets)
    def __getitem__(self, i):
        return self.images[i], self.targets[i]


def synthetic_loaders(dataset_name, data_dir, batch_size=32, val_split=.2,
                      test_split=.1, image_size=224, num_workers=0, split_seed=42):
    subsets = random_split(SyntheticImages(), [8, 4, 4],
                           generator=torch.Generator().manual_seed(split_seed))
    return {key: DataLoader(subset, batch_size=4, shuffle=key == "train", num_workers=0)
            for key, subset in zip(("train", "val", "test"), subsets)}


def test_tiny_end_to_end():
    """Run the real training loop and paper artifact pipeline for each arm."""
    with tempfile.TemporaryDirectory(prefix="ising_ablation_smoke_") as tmp:
        root = Path(tmp)
        specs = []
        for index, arm in enumerate(ARMS):
            spec = AblationSpec(study="synthetic_smoke", dataset="cifar10", train_samples=8,
                                seed=0, structural_arm=arm, pilot_epochs=1, ising_epochs=2,
                                mc_samples=4, calibration_mc=4)
            specs.append(spec)
            def tiny_args(s, d):
                args = ablation_args(s, d)
                args.use_gpu = False
                args.device = torch.device("cpu")
                args.img_size = 8
                args.patch_size = 4
                args.embed_dim = 8
                args.num_heads = 2
                args.depth = 2
                args.num_classes = 2
                args.batch_size = 4
                args.num_workers = 0
                return args
            capture = io.StringIO()
            try:
                with patch.object(trainer_module, "get_vit_dataloaders", synthetic_loaders), contextlib.redirect_stdout(capture):
                    run_one(index, spec, root, args_builder=tiny_args)
                row = read_completed(index, spec, root)
                assert 0 <= float(row["posterior_expected_dropped_pct"]) <= 100
                import json
                layer_stats = json.loads(row["posterior_layer_sparsity_json"])
                assert any("query" in name for name in layer_stats)
                assert any("key" in name for name in layer_stats)
                assert any("value" in name for name in layer_stats)
                print(f"PASS synthetic full trainer + paper artifacts: {arm}")
            except Exception:
                print(capture.getvalue())
                raise
        with contextlib.redirect_stdout(io.StringIO()):
            summarize(specs, root)
        assert (root / "matched_arm_summary.csv").is_file()
        assert (root / "paired_differences.csv").is_file()
        assert (root / "paired_difference_summary.csv").is_file()
        print("PASS matched summary and paired differences")


if __name__ == "__main__":
    torch.set_num_threads(1)
    test_actual_equations()
    test_matched_grid()
    test_tiny_end_to_end()
    print("ALL STRUCTURAL ABLATION SMOKE TESTS PASSED")
