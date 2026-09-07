#!/usr/bin/env python3
"""Reproduce v3 paper diagnostics from trusted local checkpoints, without CUDA.

Inputs are read-only. Outputs are JSON, LaTeX tables/macros, and PDF figures.
Cluster bootstrap resamples retained images, not correlated proposals; its
intervals describe this checkpoint/sample only, not training-seed uncertainty.
"""
import argparse
import ast
import hashlib
import json
import math
import platform
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.special import logsumexp
from scipy.stats import rankdata


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(2**20), b''):
            h.update(chunk)
    return h.hexdigest()


def load(path):
    # Only use artifacts produced by the trusted experiment run (pickle format).
    return torch.load(path, map_location='cpu', weights_only=False)


def effective_head(checkpoint):
    m = checkpoint['model']; p = 'roi_heads.box_predictor.cls_score.'
    w, u, v = (m[p+n].double() for n in ('weight_orig', 'weight_u', 'weight_v'))
    sigma = float(u @ w @ v)
    assert sigma > 0
    effective = w / sigma
    return effective, float(torch.linalg.matrix_norm(effective, 2)), sigma


def read_features(path, source):
    d = load(path)
    assert d['source'] == source and d['anchor_class_specific']
    records = d['records']
    x = torch.cat([r['logits'] for r in records]).double().numpy()
    y = torch.cat([r['gt_label'] for r in records]).numpy()
    lengths = np.array([len(r['gt_label']) for r in records])
    assert np.isfinite(x).all() and x.shape[1] == 82
    assert ((y >= 0) & (y < 20)).all() if source == 'known' else (y >= 20).all()
    expected = 10*np.eye(82)-5
    np.testing.assert_allclose(d['anchors'].numpy(), expected)
    return x, y, lengths


def distances(x, labels=None, centered=False):
    # ||L-A_y||^2 = ||L+v*1||^2 - 4v L_y. Center both L and A.
    if centered:
        x = x-x.mean(axis=1, keepdims=True)
        base = (x*x).sum(axis=1) + 100*(1-1/82)
    else:
        base = ((x+5)**2).sum(axis=1)
    chosen = x[np.arange(len(x)), labels] if labels is not None else x[:, :20].max(axis=1)
    return np.sqrt(np.maximum(base-20*chosen, 0))


def auc(known, unknown):
    # Larger distance predicts unknown; ties receive half credit.
    ranks = rankdata(np.concatenate([known, unknown]))
    n, m = len(known), len(unknown)
    return float((ranks[n:].sum()-m*(m+1)/2)/(n*m))


def bootstrap_quantile(values, lengths, q, repeats, rng):
    groups = np.repeat(np.arange(len(lengths)), lengths)
    order = np.argsort(values)
    sorted_v, groups = values[order], groups[order]
    estimates = []
    for _ in range(repeats):
        counts = rng.multinomial(len(lengths), np.full(len(lengths), 1/len(lengths)))
        w = counts[groups]; c = w.cumsum()
        estimates.append(sorted_v[np.searchsorted(c, q*c[-1])])
    return np.quantile(estimates, [.025, .975]).tolist()


def bootstrap_rate(events, lengths, repeats, rng):
    totals = np.add.reduceat(events.astype(float), np.r_[0, lengths.cumsum()[:-1]])
    estimates = []
    for _ in range(repeats):
        c = rng.multinomial(len(lengths), np.full(len(lengths), 1/len(lengths)))
        estimates.append(float(c@totals/(c@lengths)))
    return np.quantile(estimates, [.025, .975]).tolist()


def ce_check(x, y, outputs):
    scores = x[:, :outputs]
    truth = scores[np.arange(len(y)), y]
    gaps = (scores.sum(axis=1)-outputs*truth)/(outputs-1)
    loss = logsumexp(scores, axis=1)-truth
    lower = float(np.logaddexp(0, math.log(outputs-1)+gaps.mean()))
    assert loss.mean()+1e-10 >= lower
    return dict(outputs=outputs, ce=float(loss.mean()), jensen_lower=lower,
                slack=float(loss.mean()-lower), mean_competitor_gap=float(gaps.mean()))


def head_test(root, checkpoint):
    tree = ast.parse((root/'opendet2/modeling/roi_heads/fast_rcnn.py').read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'OpenDetFastRCNNOutputLayers')
    forward = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'forward')
    ns = {'torch': torch}
    exec(compile(ast.Module(body=[forward], type_ignores=[]), '<actual-head-forward>', 'exec'), ns)
    layer = torch.nn.utils.spectral_norm(torch.nn.Linear(1024, 82, bias=False)).double()
    prefix = 'roi_heads.box_predictor.cls_score.'
    layer.load_state_dict({k[len(prefix):]:v.double() for k,v in checkpoint['model'].items() if k.startswith(prefix)})
    layer.eval()
    dummy = SimpleNamespace(cls_score=layer, scale=20., bbox_pred=torch.nn.Identity(), encoder=torch.nn.Identity(), use_spectral_norm=True)
    torch.manual_seed(20260907)
    f = torch.randn(64, 1024, dtype=torch.float64)
    actual = ns['forward'](dummy, f)[0]
    e, _, _ = effective_head(checkpoint)
    expected = 20*(f/(f.norm(dim=1,keepdim=True)+1e-5))@e.T
    err = float((actual-expected).abs().max())
    assert err < 1e-10
    return err


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results', type=Path, default=Path('vastai-results'))
    p.add_argument('--out', type=Path, default=Path('Theoretical_Analysis/results'))
    p.add_argument('--bootstrap', type=int, default=500)
    a = p.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    root = Path(__file__).resolve().parents[2]
    train = a.results/'faster-rcnn-class-specific'
    feats = a.results/'theory-validation/faster_rcnn_class_specific'
    ck = load(train/'model_final.pth'); effective, s, sigma = effective_head(ck)
    k, ky, kl = read_features(feats/'known.pt','known')
    u, uy, ul = read_features(feats/'unknown.pt','unknown')
    own = distances(k, ky); knear = distances(k); unear = distances(u)
    cown = distances(k, ky, True); cknear = distances(k, centered=True); cunear = distances(u, centered=True)
    # Validate analytical distance implementation against independent direct norm.
    anch = 10*np.eye(82)-5
    np.testing.assert_allclose(own[:100], np.linalg.norm(k[:100]-anch[ky[:100]],axis=1), rtol=1e-12)
    proj = np.eye(82)-np.ones((82,82))/82
    np.testing.assert_allclose(cown[:100], np.linalg.norm((k[:100]-anch[ky[:100]])@proj,axis=1), rtol=1e-12)
    delta = 10*math.sqrt(2); r95 = float(np.quantile(own,.95))
    rng = np.random.default_rng(20260907)
    rows = [json.loads(line) for line in (train/'metrics.json').read_text().splitlines()]
    evaluation = next(r for r in reversed(rows) if 'voc_coco_20000_test/AP@K' in r)
    training = [r for r in rows if 'loss_anchor' in r]
    trajectory = []
    for path in sorted(train.glob('model_*.pth')):
        c = load(path); _, sn, sig = effective_head(c)
        trajectory.append(dict(checkpoint=path.name, iteration=int(c['iteration'])+1, spectral_norm=sn,
                               radius_lower=max(0,5*math.sqrt(82)-20*sn)))
    summary = dict(
        provenance=dict(python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
                        analysis_seed=20260907, bootstrap_repeats=a.bootstrap,
                        hashes={str(p.relative_to(a.results)):sha256(p) for p in [train/'model_final.pth',train/'config.yaml',train/'metrics.json',feats/'known.pt',feats/'unknown.pt']},
                        code_hashes={str(p.relative_to(root)):sha256(p) for p in [Path(__file__).resolve(),root/'opendet2/modeling/roi_heads/fast_rcnn.py',root/'opendet2/modeling/losses/anchor_loss.py',root/'tools/theory_validation/extract_features.py']}),
        head=dict(effective_spectral_norm=s, sigma_estimate=sigma, anchor_norm=5*math.sqrt(82),
                  radius_lower=max(0,5*math.sqrt(82)-20*s), feasibility_s_threshold=(5*math.sqrt(82)-delta/2)/20,
                  forward_max_error=head_test(root,ck), row_norm_range=[float(effective.norm(dim=1).min()),float(effective.norm(dim=1).max())]),
        sample=dict(known_images=len(kl),unknown_images=len(ul),known_proposals=len(k),unknown_proposals=len(u),
                    known_class_counts=np.bincount(ky,minlength=20).tolist()),
        raw=dict(r95=r95, r95_image_bootstrap_ci=bootstrap_quantile(own,kl,.95,a.bootstrap,rng),
                 delta=delta, gap=delta-2*r95, own_min=float(own.min()), own_max=float(own.max()),
                 unknown_acceptance=float((unear<=r95).mean()),
                 unknown_acceptance_fixed_threshold_image_bootstrap_ci=bootstrap_rate(unear<=r95,ul,a.bootstrap,rng),
                 nearest_anchor_auroc=auc(knear,unear), known_argmax_accuracy=float((k[:,:20].argmax(axis=1)==ky).mean()),
                 known_norm_quantiles=np.quantile(np.linalg.norm(k,axis=1),[0,.5,.95,1]).tolist(),
                 unknown_norm_quantiles=np.quantile(np.linalg.norm(u,axis=1),[0,.5,.95,1]).tolist(),
                 common_offset_energy_fraction_mean=float((82*(k.mean(axis=1)+5-10/82)**2/(own**2)).mean())),
        centered=dict(r95=float(np.quantile(cown,.95)),gap=delta-2*float(np.quantile(cown,.95)),
                      nearest_anchor_auroc=auc(cknear,cunear),
                      unknown_acceptance=float((cunear<=np.quantile(cown,.95)).mean())),
        ce=[ce_check(k,ky,n) for n in (20,82)],
        quantiles=[dict(q=q,raw_radius=float(np.quantile(own,q)),raw_gap=delta-2*float(np.quantile(own,q)),
                        centered_radius=float(np.quantile(cown,q)),centered_gap=delta-2*float(np.quantile(cown,q))) for q in (.5,.9,.95,.99,1.)],
        per_class=[dict(label=y,n=int((ky==y).sum()),r95=float(np.quantile(own[ky==y],.95))) for y in range(20)],
        checkpoint_trajectory=trajectory,evaluation=evaluation,
        final_training={key:training[-1][key] for key in ('iteration','loss_anchor','loss_cls_ce','loss_cls_up','loss_cls_ic','total_loss')})
    assert np.linalg.norm(k,axis=1).max() <= 20*s+1e-3
    assert np.linalg.norm(u,axis=1).max() <= 20*s+1e-3
    assert own.min() >= summary['head']['radius_lower']-1e-3
    (a.out/'paper_results.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    macros = dict(EffectiveSN=f'{s:.6f}',RadiusLower=f"{summary['head']['radius_lower']:.3f}",RawRadius=f'{r95:.3f}',
                  RawGap=f'{delta-2*r95:.3f}',RadiusCILow=f"{summary['raw']['r95_image_bootstrap_ci'][0]:.3f}",RadiusCIHigh=f"{summary['raw']['r95_image_bootstrap_ci'][1]:.3f}",
                  AcceptRate=f"{100*summary['raw']['unknown_acceptance']:.2f}",AcceptCILow=f"{100*summary['raw']['unknown_acceptance_fixed_threshold_image_bootstrap_ci'][0]:.2f}",AcceptCIHigh=f"{100*summary['raw']['unknown_acceptance_fixed_threshold_image_bootstrap_ci'][1]:.2f}",
                  RawAUC=f"{summary['raw']['nearest_anchor_auroc']:.4f}",CenteredAUC=f"{summary['centered']['nearest_anchor_auroc']:.4f}",CenteredRadius=f"{summary['centered']['r95']:.3f}",
                  OffsetEnergy=f"{100*summary['raw']['common_offset_energy_fraction_mean']:.2f}",KnownAccuracy=f"{100*summary['raw']['known_argmax_accuracy']:.2f}")
    (a.out/'macros.tex').write_text('% Generated by build_paper_results.py; do not edit.\n'+''.join('\\newcommand{\\'+key+'}{'+value+'}\n' for key,value in macros.items()))
    names=[('voc_2007_test','VOC 2007'),('voc_coco_20_40_test','T1: 20 / 40'),('voc_coco_20_60_test','T1: 20 / 60'),('voc_coco_20_80_test','T1: 20 / 80'),('voc_coco_2500_test','T2: 2,500'),('voc_coco_5000_test','T2: 5,000'),('voc_coco_10000_test','T2: 10,000'),('voc_coco_20000_test','T2: 20,000')]
    lines=[]
    for key,label in names:
        au='---' if key=='voc_2007_test' else f"{evaluation[key+'/AP@U']:.2f}"
        lines.append(f"{label} & {evaluation[key+'/AP@K']:.2f} & {au} & {evaluation[key+'/AOSE']:,.0f} & {evaluation[key+'/WI']:.2f} \\\\")
    (a.out/'detection_rows.tex').write_text('\n'.join(lines)+'\n')
    (a.out/'radius_rows.tex').write_text('\n'.join(f"{100*r['q']:g} & {r['raw_radius']:.3f} & {r['raw_gap']:.3f} & {r['centered_radius']:.3f} & {r['centered_gap']:.3f} \\\\" for r in summary['quantiles'])+'\n')
    (a.out/'ce_rows.tex').write_text('\n'.join(f"{r['outputs']} & {r['ce']:.4f} & {r['jensen_lower']:.4f} & {r['slack']:.4f} \\\\" for r in summary['ce'])+'\n')
    plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    fig,ax=plt.subplots(1,2,figsize=(8,2.65),layout='constrained')
    for values,label,color in [(own,'Known: own anchor','#167d8d'),(unear,'Unknown: nearest known anchor','#bd4a35')]:
        v=np.sort(values); ids=np.linspace(0,len(v)-1,2000).astype(int)
        ax[0].plot(v[ids],(ids+1)/len(v),label=label,color=color)
    ax[0].axvline(r95,color='#555555',ls='--',lw=1,label='Known 95th percentile')
    ax[0].set(xlabel='Raw Euclidean logit distance',ylabel='Empirical cumulative fraction',title='(a) Measured distance distributions')
    ax[0].legend(fontsize=6.5,loc='upper left')
    iterations=[r['iteration'] for r in trajectory]
    ax[1].plot(iterations,[r['radius_lower'] for r in trajectory],color='#167d8d',label='Necessary radius lower bound')
    ax[1].axhline(delta/2,color='#bd4a35',ls='--',label='Separation requires radius below this')
    ax[1].set(xlabel='Training iteration',ylabel='Radius',title='(b) Checkpoint feasibility audit',ylim=(0,29))
    ax[1].ticklabel_format(axis='x',style='sci',scilimits=(3,3)); ax[1].legend(fontsize=6.5)
    fig.savefig(a.out/'geometry_audit.pdf'); plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(8,2.35),layout='constrained')
    it=np.array([r['iteration'] for r in training]); win=100
    for key,label in [('loss_cls_ce','Cross entropy'),('loss_cls_up','Unknown probability'),('loss_anchor','Weighted anchor')]:
        values=np.array([r[key] for r in training]); smooth=np.convolve(values,np.ones(win)/win,mode='valid')
        ax[0].plot(it[win-1:],smooth,label=label,lw=1)
    ax[0].set(yscale='log',xlabel='Training iteration',ylabel='Logged loss (100-record mean)',title='(a) Loss scales'); ax[0].legend(fontsize=7)
    ax[0].set_xticks([0, 40000, 80000, 120000, 160000])
    ax[0].ticklabel_format(axis='x',style='sci',scilimits=(3,3))
    q=summary['quantiles']; ax[1].plot([100*r['q'] for r in q],[r['raw_radius'] for r in q],marker='o',label='Raw anchors')
    ax[1].plot([100*r['q'] for r in q],[r['centered_radius'] for r in q],marker='s',label='Centered diagnostic')
    ax[1].axhline(delta/2,ls='--',color='#bd4a35',label='Separation threshold')
    ax[1].set(xlabel='Known-distance percentile',ylabel='Radius',title='(b) Radius sensitivity'); ax[1].legend(fontsize=7)
    fig.savefig(a.out/'training_sensitivity.pdf');plt.close(fig)
    print(json.dumps({k:summary[k] for k in ('head','raw','centered','ce','sample')},indent=2))


if __name__ == '__main__':
    main()
