"""Matched incoming-normalization control; reuse the tested outgoing driver.

Only structural_normalization changes. The full plan is immutable; workers
initially execute its 40-run CIFAR-100 control and hold until RUN_FULL_GRID.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from examples import p3_outgoing_rerun as shared
from scripts.p3_incoming_worker import is_pilot, verify_sources


def build_tasks():
    """Keep both signs and all other settings exactly as in the outgoing plan."""
    return [replace(t, spec=replace(t.spec, structural_normalization="incoming"))
            for t in shared.build_tasks()]


def preflight(tasks, root, outgoing_root):
    """Require the exact source and experiment plan already used by outgoing."""
    verify_sources(outgoing_root)
    old = json.loads((outgoing_root / "plan.json").read_text())
    new = shared.plan_rows(tasks)
    assert len(old) == len(new) == 1012
    assert len({r['key'] for r in new}) == len(new)
    assert sum(is_pilot(r) for r in new) == 40
    for a, b in zip(old, new):
        assert a['structural_normalization'] == 'outgoing'
        assert b == (a | {'structural_normalization': 'incoming'}), b['key']
    for t in tasks:
        args = shared.build_args(t, t.spec, root / 'preflight_unused')
        assert args.ising_structural_normalization == 'incoming'
        assert args.final_layer_likelihood_mode == 'paired_gaussian'
        assert args.final_layer_mask_mode == 'full'
        assert args.ising_structural_arm == t.spec.structural_arm
        assert (ROOT / t.spec.dataset).is_dir(), t.spec.dataset
    if root.resolve() == outgoing_root.resolve():
        raise ValueError('Incoming and outgoing result roots must differ')
    # Reuse and extend outgoing hashes; never modify an existing source or plan.
    hashes = json.loads((outgoing_root / 'source_sha256.json').read_text())
    for name in ('examples/p3_incoming_rerun.py', 'scripts/p3_incoming_worker.py',
                 'scripts/p3_incoming_single.sbatch', 'tests/smoke_p3_incoming.py'):
        hashes[name] = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
    root.mkdir(parents=True, exist_ok=True)
    for name, value in [('plan.json', new), ('source_sha256.json', hashes)]:
        p = root / name
        if p.exists() and json.loads(p.read_text()) != value:
            raise RuntimeError(f'Incompatible existing control: {p}')
    shared.save_json_atomic(root / 'plan.json', new)
    shared.save_json_atomic(root / 'source_sha256.json', hashes)
    for t in tasks:
        if t.directory(root).exists():
            shared.read_completed(t, root, True)
    print(json.dumps(dict(Counter(t.group for t in tasks)), indent=2))
    print('PREFLIGHT PASS: 1012 matched incoming tasks; 40 pilot tasks prioritized')


def compare_normalization(tasks, root, outgoing_root):
    """Compare only matched, validated rows under identical signs and seeds."""
    outgoing = {t.key: t for t in shared.build_tasks()}
    rows = []
    for t in tasks:
        old = outgoing[t.key]
        assert asdict(t.spec) == (asdict(old.spec) | {'structural_normalization': 'incoming'})
        if not t.directory(root).is_dir() or not old.directory(outgoing_root).is_dir():
            continue
        a = shared.read_completed(t, root)
        b = shared.read_completed(old, outgoing_root)
        row = {'key': t.key, 'group': t.group, 'global_index': t.index,
               **{k: a[k] for k in ('dataset', 'train_samples', 'seed', 'dropconnect_delta',
                                     'posterior_log_std', 'pilot_epochs', 'ising_epochs')}}
        for metric in ('val_acc', 'val_error'):
            row['incoming_' + metric] = float(a[metric])
            row['outgoing_' + metric] = float(b[metric])
            row['incoming_minus_outgoing_' + metric] = float(a[metric]) - float(b[metric])
        rows.append(row)
    path = root / 'normalization_comparison.csv'
    if rows:
        shared.write_rows(path, rows)
    elif path.exists():
        path.unlink()
    print(f'Matched validation-only normalization comparisons: {len(rows)}')
    return rows


def summarize(tasks, root, outgoing_root, full_validation=False):
    status = shared.summarize(tasks, root, full_validation)
    # Shared summarizer retains its historical filename within this NEW root.
    # Keep it unchanged to avoid altering the existing driver or its hashes.
    pilot = [r for r in shared.plan_rows(tasks) if is_pilot(r)]
    pending = set(status['pending_keys'])
    invalid = {r['key'] for r in status['invalid']}
    print(f'Pilot validated: {sum(r["key"] not in pending | invalid for r in pilot)}/{len(pilot)}')
    compare_normalization(tasks, root, outgoing_root)
    return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-root', type=Path, default=ROOT / 'p3_incoming_paired_results')
    parser.add_argument('--outgoing-root', type=Path, default=ROOT / 'p3_outgoing_paired_results')
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--preflight', action='store_true')
    modes.add_argument('--plan', action='store_true')
    modes.add_argument('--run', metavar='TASK_KEY')
    modes.add_argument('--summarize', action='store_true')
    parser.add_argument('--full-validation', action='store_true')
    args = parser.parse_args()
    root, outgoing = args.output_root.resolve(), args.outgoing_root.resolve()
    if root == outgoing:
        raise ValueError('Incoming and outgoing roots must differ')
    tasks = build_tasks()
    if args.preflight:
        preflight(tasks, root, outgoing)
    elif args.plan:
        print(json.dumps(shared.plan_rows(tasks), indent=2))
    elif args.run:
        shared.run_task({t.key: t for t in tasks}[args.run], root)
    else:
        summarize(tasks, root, outgoing, args.full_validation)


if __name__ == '__main__':
    main()
