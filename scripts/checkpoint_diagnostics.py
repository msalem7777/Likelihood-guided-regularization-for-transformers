"""Read-only posterior diagnostics for published Ising run directories."""
import argparse
import csv
import json
from pathlib import Path
import torch


def effective_count(a, dim):
    """Inverse concentration; zero-energy vectors have undefined count."""
    total = a.sum(dim=dim)
    denominator = a.square().sum(dim=dim)
    return torch.where(denominator > 0, total.square() / denominator, float('nan'))


def effective_rank(w):
    """Entropy-based effective rank, based on singular values, not their squares."""
    s = torch.linalg.svdvals(w)
    if s.sum() == 0:
        return float('nan')
    p = s / s.sum()
    return float(torch.exp(-torch.special.xlogy(p, p).sum()))


def layers(state):
    """Extract and validate only actual saved Bayesian mask tensors."""
    out = {}
    for key in state:
        if not key.endswith('.avg_dropout_mask'):
            continue
        name = key.removesuffix('.avg_dropout_mask')
        d, m, logstd = [state[name + '.' + suffix].double() for suffix in
                         ('avg_dropout_mask', 'mean_weight', 'log_std_weight')]
        if d.ndim != 2 or d.shape != m.shape or d.shape != logstd.shape:
            raise ValueError(f'Invalid tensor shapes: {name}')
        if not all(torch.isfinite(x).all() for x in (d,m,logstd)) or not ((d>=0)&(d<=1)).all():
            raise ValueError(f'Invalid tensor values: {name}')
        out[name] = (1-d, m, logstd.exp().square())
    expected = {k.removesuffix('.mean_weight') for k in state if k.endswith('.mean_weight')}
    if not out or set(out) != expected:
        raise ValueError('Missing Bayesian masks')
    return out


def layer_stats(p,m,v):
    a = p*(m.square()+v)
    u = p*(1-p)*m.square()
    h = -torch.special.xlogy(p,p)-torch.special.xlogy(1-p,1-p)
    return dict(n=p.numel(), dropped_pct=float(100*(1-p).mean()), entropy=float(h.mean()),
                connectivity_variance=float(u.mean()), gaussian_variance=float((p*v).mean()),
                effective_fanin_fraction=float(torch.nanmean(effective_count(a,1))/p.shape[1]),
                effective_fanout_fraction=float(torch.nanmean(effective_count(a,0))/p.shape[0]),
                rank_fraction=effective_rank(p*m)/min(p.shape))


def node_stats(p_in, p_out, m_out):
    """Ordinary MLP/head pairs only; incoming weights are rows, outgoing columns."""
    if p_in.shape[0] != p_out.shape[1]:
        raise ValueError('Incompatible pair')
    # Match trainer normalization over inputs of each destination node.
    omega = m_out.square()/(m_out.square().sum(dim=1,keepdim=True)+1e-8)
    kappa = omega.sum(dim=0)
    field = (omega*(2*p_out-1)).sum(dim=0)
    incoming = p_in.mean(dim=1)
    weighted_out = torch.where(kappa>0,(omega*p_out).sum(dim=0)/kappa,float('nan'))
    return incoming, weighted_out, kappa, field


def corr(x,y):
    ok = torch.isfinite(x)&torch.isfinite(y)
    x,y=x[ok],y[ok]
    if x.numel()<2 or x.std()==0 or y.std()==0:
        return float('nan')
    return float(torch.corrcoef(torch.stack((x,y)))[0,1])


def write_csv(path, rows):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def run(root, output, default_arm=None):
    layer_rows,node_rows,run_rows=[],[],[]
    for directory in sorted(root.glob('run_*')):
        spec=json.loads((directory/'spec.json').read_text())
        if spec['method']!='ising_lm':
            continue
        arm=spec.get('structural_arm',default_arm)
        if arm not in ('legacy','corrected','independent'):
            raise ValueError(f'Unknown structural arm: {directory}')
        ckpts=list(directory.rglob('*.pth'))
        if len(ckpts)!=1:
            raise ValueError(f'Expected one checkpoint: {directory}')
        state=torch.load(ckpts[0],map_location='cpu',weights_only=True)
        ls=layers(state)
        ident=dict(run=directory.name,arm=arm,dataset=spec['dataset'],N=spec['train_samples'],delta=spec['dropconnect_delta'],seed=spec['seed'],logstd=spec['posterior_log_std'])
        local=[]
        for name,(p,m,v) in ls.items():
            stats=layer_stats(p,m,v); local.append(stats); layer_rows.append(dict(**ident,layer=name,**stats))
        # Aggregate per-weight metrics, not equal weighting of differently sized layers.
        n=sum(x['n'] for x in local)
        aggregate={key:sum(x[key]*x['n'] for x in local)/n for key in ('dropped_pct','entropy','connectivity_variance','gaussian_variance')}
        with (directory/'metrics.csv').open() as f:
            metrics=next(csv.DictReader(f))
        if metrics.get('posterior_expected_dropped_pct'):
            assert abs(float(metrics['posterior_expected_dropped_pct'])-aggregate['dropped_pct'])<1e-4, directory
        run_rows.append(dict(**ident,**aggregate,accuracy=metrics.get('accuracy',''),ece=metrics.get('ece',''),brier=metrics.get('brier','')))
        for name in ls:
            if name.endswith('.mlp.0') or name=='classification_head.0':
                following=name[:-1]+'3'
                if following not in ls: raise ValueError(f'Missing pair: {name}')
                x,y,k,f=node_stats(ls[name][0],ls[following][0],ls[following][1])
                node_rows.append(dict(**ident,layer=name,correlation_out=corr(x,y),correlation_field=corr(x,f),mean_kappa=float(k.mean()),max_kappa=float(k.max())))
    if not run_rows: raise ValueError('No published Ising runs found')
    output.mkdir(parents=True,exist_ok=True)
    for name,rows in [('layers',layer_rows),('node_pairs',node_rows),('runs',run_rows)]:
        if rows: write_csv(output/(name+'.csv'),rows)
    print(f'Analyzed {len(run_rows)} models, {len(layer_rows)} layers, {len(node_rows)} node pairs')


def smoke():
    p=torch.tensor([[.5,.5],[1.,0.]],dtype=torch.float64); m=torch.ones_like(p); v=torch.zeros_like(p)
    assert torch.allclose(effective_count(p,1),torch.tensor([2.,1.],dtype=p.dtype))
    assert abs(effective_rank(torch.eye(2,dtype=p.dtype))-2)<1e-12
    assert abs(layer_stats(p,m,v)['connectivity_variance']-.125)<1e-12
    x,y,k,f=node_stats(p,p,m)
    assert torch.allclose(k,torch.ones_like(k),atol=1e-7)
    assert torch.allclose(f,k*(2*y-1))
    print('PASS: effective count, rank, variance and coupling normalization')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs',type=Path); parser.add_argument('--output',type=Path)
    parser.add_argument('--default-arm',choices=['legacy','corrected','independent'])
    parser.add_argument('--smoke',action='store_true'); args=parser.parse_args()
    torch.set_num_threads(2)
    if args.smoke: smoke()
    else:
        if args.runs is None or args.output is None: parser.error('--runs and --output are required')
        run(args.runs,args.output,args.default_arm)
