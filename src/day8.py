"""Exploratory Day 8 analysis. Run with the project Python from the repository root.
No MRI, lockbox outcomes, training, network access or private output. Requires NumPy.
"""
import json
import hashlib
import sys
from pathlib import Path
import numpy as np

ARMS = ('current', 'convgru', 'convgru_dt_input')
SEEDS = (11, 22)
REGIONS = ('combined', 'ET')
METHODS = ('fixed', 'size', 'size+seed', 'size+history', 'size+both')
NBOOT = 10000
ALPHA = .10


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(path):
    return json.loads(path.read_text())


def load(base):
    """Check held-out fold membership against the frozen manifest for all 30 runs."""
    split = read(base/'split.json')
    folds = [set(f) for f in split['folds']]
    dev = set.union(*folds)
    check(len(folds)==5 and len(dev)==sum(map(len, folds))==125 and
          dev.isdisjoint(split['lockbox']), 'Unexpected fold counts or patient overlap')
    expected = {}
    for p in read(base/'pairs.json'):
        if p['patient'] in dev and p['time_eligible']:
            key = (p['patient'], f"{p['previous_timepoint']}->{p['current_timepoint']}")
            check(key not in expected and p['elapsed_days']>0, 'Invalid manifest')
            expected[key] = p['elapsed_days']
    check(len(expected)==314 and {k[0] for k in expected}==dev, 'Expected 314 pairs, 125 patients')
    keys = sorted(expected)
    membership = np.array([next(i for i,f in enumerate(folds) if k[0] in f) for k in keys])
    pid = np.unique([k[0] for k in keys],return_inverse=True)[1].ravel()
    cases = {}
    for arm in ARMS:
        for seed in SEEDS:
            pool = {}
            for i,f in enumerate(folds):
                run = read(base/'runs'/f'{arm}_fold{i}_seed{seed}.json')
                held = {k for k in expected if k[0] in f}
                check((run['arm'],run['seed'],run['fold'],run['fit_pairs']) ==
                      (arm,seed,i,len(keys)-len(held)), 'Wrong run or fit size')
                rows = {(c['patient'],c['pair_id']):c for c in run['cases']}
                check(len(rows)==len(run['cases']) and set(rows)==held,'Duplicate or mismatched pairs')
                check(all(v['elapsed_days']==expected[k] for k,v in rows.items()),'Gap mismatch')
                pool.update(rows)
            cases[arm,seed] = [pool[k] for k in keys]
    return membership, pid, cases


def extract(c, region):
    ks = '123' if region=='combined' else '3'
    comp = c['independent_change']['compartments']
    t,p = [sum(comp[k][field] for k in ks) for field in ('true_cm3','predicted_cm3')]
    v = sum(c['classes'][k]['predicted_volume_cm3'] for k in ks)
    if region=='combined':
        check(np.allclose([t,p],[c['true_change_cm3'],c['predicted_change_independent_cm3']],
                          atol=1e-5,rtol=1e-6),'Inconsistent volume total')
    check(np.isfinite([t,p,v]).all() and v>=0,'Invalid volume')
    return t,p,v


def signals(cases,region):
    q = np.array([[[extract(c,region) for c in cases[a,s]] for s in SEEDS] for a in ARMS])
    check(np.allclose(q[:,:,:,0],q[0,0,:,0],rtol=0,atol=1e-5),'Reference changes disagree')
    t = q[0,0,:,0]
    p = q[0,:,:,1].mean(0)
    v = q[0,:,:,2].mean(0)
    # One common point prediction. No reference value enters the scale predictors.
    size = np.sqrt(v+5.)
    seed = np.abs(q[0,0,:,1]-q[0,1,:,1])
    hist = np.abs(p-q[1,:,:,1].mean(0))
    return t,p,size,seed,hist


def scales(size,seed,hist,cal):
    # Use only other patients in this held fold to get typical magnitudes.
    # Root mean square gives scale components equal typical weight.
    a,b,c = [x/max(np.sqrt(np.mean(x[cal]**2)),1e-8) for x in (size,seed,hist)]
    return np.array([np.ones_like(size),a,np.hypot(a,b),np.hypot(a,c),
                     np.sqrt(a*a+b*b+c*c)])


def weighted90(score, ids):
    # Empirical patient-balanced percentile, no split-conformal guarantee.
    _,inv,n = np.unique(ids,return_inverse=True,return_counts=True)
    w = 1/n[inv.ravel()]
    j = np.argsort(score)
    return score[j[np.searchsorted(w[j].cumsum(),(1-ALPHA)*w.sum())]]


def intervals(fold,pid,t,p,size,seed,hist):
    h = np.full((len(METHODS),len(p)),np.nan)
    for person in np.unique(pid):
        test = pid==person
        check(np.unique(fold[test]).size==1,'Patient straddles folds')
        cal = (fold==fold[test][0]) & ~test
        check(np.unique(pid[cal]).size>=10,'Too few other patients in fold')
        for k,s in enumerate(scales(size,seed,hist,cal)):
            q = weighted90(np.abs(t[cal]-p[cal])/s[cal],pid[cal])
            h[k,test] = q*s[test]
    check(np.isfinite(h).all(),'Invalid half width')
    return h


def outcomes(t,p,h):
    err = np.abs(t-p)
    call = np.abs(p)>h
    right = call & (np.sign(p)==np.sign(t))
    return np.column_stack([err<=h,2*h,call,right,call & ~right,
                            2*h+2/ALPHA*np.maximum(0,err-h)])


def bypatient(x,pid):
    return np.stack([x[pid==i].mean(axis=0) for i in np.unique(pid)])


def stats(x,w):
    x = np.asarray(x,float)
    return (x.mean(),*np.percentile(w@x,[2.5,97.5]))


def fmt(r):
    return '%.3f [%.3f, %.3f]'%r


def matched_calls(score,pid,fraction=.40):
    """Patient-weighted selection, allocating exact ties fractionally for all methods."""
    weights = 1/np.bincount(pid)[pid]
    target = fraction*weights.sum()
    j = np.argsort(-score)
    cutoff = score[j[np.searchsorted(np.cumsum(weights[j]),target)]]
    above = score>cutoff
    tied = score==cutoff
    return above.astype(float)+tied*np.clip((target-weights[above].sum())/weights[tied].sum(),0,1)


def report(fold,pid,cases):
    n = len(np.unique(pid))
    w = np.random.default_rng(20261223).multinomial(n,np.ones(n)/n,size=NBOOT)/n
    lines = ['# Day 8 | Exploratory analysis of development predictions','',
             f'{n} patients, {len(pid)} pairs, {len(np.unique(fold))} folds, two seeds. No test outcomes used.',
             'Protocol SHA-256: '+hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'',
             'Primary: combined labels 1–3. Compare size+history against size using mean 90% interval score (lower is better).',
             'All methods use the same mean current-only change from two seeds. Each patient has equal weight.',
             'Calibration uses all other patients in the same held fold. This estimates empirical intervals, without a coverage guarantee.',
             'CIs condition on fitted networks and interval widths. They omit refitting and shared calibration uncertainty.',
             'Other contrasts and ET are sensitivity checks. Positive values for wrong calls are undesirable.','']
    for region in REGIONS:
        t,p,size,seed,hist = signals(cases,region)
        h = intervals(fold,pid,t,p,size,seed,hist)
        a = np.stack([bypatient(outcomes(t,p,row),pid) for row in h])
        lines += [f'## {region}', '', 'Average absolute error %.3f cm³'%bypatient(abs(t-p),pid).mean(),
                  '| Method | Covered % | Mean width cm³ | Called % | Right per 100 | Wrong per 100 | Correct among called % | Score cm³ |',
                  '|---|---:|---:|---:|---:|---:|---:|---:|']
        for name,mat in zip(METHODS,a):
            cov,width,call,yes,no,score = mat.mean(0)
            acc = 'undefined' if not call else f'{100*yes/call:.2f}'
            lines.append(f'| {name} | {100*cov:.2f} | {width:.2f} | {100*call:.2f} | {100*yes:.2f} | {100*no:.2f} | {acc} | {score:.3f} |')
        lines += ['','Paired differences for size+history minus size, with 95% patient bootstrap intervals','']
        delta = a[3]-a[1]
        for k,desc in enumerate(['Coverage (pp)','Mean width (cm³)','Call rate (pp)','Correct per 100','Wrong per 100','Interval score (cm³)']):
            lines.append('- '+desc+' '+fmt(stats(delta[:,k]*(1 if k in (1,5) else 100),w)))
        lines += ['','Score difference by fold (cm³): '+', '.join('%.3f'%delta[np.unique(pid[fold==j]),5].mean() for j in np.unique(fold)),
                  '','Comparison with seed disagreement alone (size+history minus size+seed), score: '+fmt(stats(a[3,:,5]-a[2,:,5],w)),
                  '','Nominal 90% coverage, size+history observed (%): '+fmt(stats(100*a[3,:,0],w)),
                  '','Conditional accuracy (%), size+history:']
        denom = w@a[3,:,2]
        if a[3,:,2].sum():
            acc = 100*(w@a[3,:,3])[denom>0]/denom[denom>0]
            lines += ['%.2f [%.2f, %.2f] (%d bootstrap draws with calls)'%(100*a[3,:,3].sum()/a[3,:,2].sum(),*np.percentile(acc,[2.5,97.5]),len(acc))]
        else:
            lines += ['Undefined: no calls']
        lines += ['','Sensitivity at equal 40% patient-weighted selection. Rank by absolute predicted change divided by scale.',
                  'Exact ties are allocated fractionally. This checks ranking, not prospective decision performance.',
                  'The paired bootstrap conditions on these selected records.',
                  '| Ranking | Incorrect directions per 100 opportunities | Correct among selected % |',
                  '|---|---:|---:|']
        ranks = np.zeros_like(h)
        for person in np.unique(pid):
            test = pid==person
            cal = (fold==fold[test][0]) & ~test
            ranks[:,test] = np.abs(p[test])/scales(size,seed,hist,cal)[:,test]
        losses = []
        for name,rank in zip(METHODS,ranks):
            choice = matched_calls(rank,pid)
            loss = bypatient(choice*((np.sign(t)!=np.sign(p)) | (p==0)),pid)
            losses.append(loss)
            lines.append(f'| {name} | {100*loss.mean():.2f} | {100*(1-loss.mean()/.40):.2f} |')
        lines += ['','Wrong per 100, size+history minus size at equal selection: '+fmt(stats(100*(losses[3]-losses[1]),w))]
        lines += ['','Seed-specific score differences (size+history minus size, cm³):']
        for s in SEEDS:
            _,ps,vs = np.array([extract(c,region) for c in cases['current',s]]).T
            ph = np.array([extract(c,region)[1] for c in cases['convgru',s]])
            hs = intervals(fold,pid,t,ps,np.sqrt(vs+5),seed,abs(ps-ph))
            d = outcomes(t,ps,hs[3])[:,5]-outcomes(t,ps,hs[1])[:,5]
            lines.append(f'- Seed {s}: '+fmt(stats(bypatient(d,pid),w)))
        lines += ['']
    lines += ['## Empty-class audit','', 'Counts are scan-pair × seed observations, not independent patients.',
              '| Arm | Label | Reference absent | False positives | Mean FP cm³ per absent case | Reference present | Completely missed |',
              '|---|---|---:|---:|---:|---:|---:|']
    for arm in ARMS:
        for k in '1234':
            data = [c['classes'][k] for s in SEEDS for c in cases[arm,s]]
            absent = [d['predicted_volume_cm3'] for d in data if d['true_volume_cm3']==0]
            missed = sum(d['predicted_volume_cm3']==0 and d['true_volume_cm3']>0 for d in data)
            vol = '%.4f'%np.mean(absent) if absent else 'NA'
            lines.append(f'| {arm} | {k} | {len(absent)} | {np.count_nonzero(absent)} | {vol} | {len(data)-len(absent)} | {missed} |')
    return '\n'.join(lines)+'\n'


if __name__=='__main__':
    try:
        args = load(Path('reports/day6_private'))
        out = report(*args)
    except (OSError,ValueError,KeyError,TypeError) as e:
        sys.exit('No report created. Check the original Day 6 files. '+str(e))
    path = Path('reports/day8_aggregate.md')
    if path.exists() and path.read_text()!=out:
        sys.exit('Different report exists. Move it before running again.')
    path.write_text(out)
    print('Finished. Share only reports/day8_aggregate.md after review.')
