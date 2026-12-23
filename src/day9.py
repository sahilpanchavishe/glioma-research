"""Exploratory Day 9 analysis. Run with the project Python from the repository root.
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


def fold_calibrate(fold, pid, truth, pred, scale, budget):
    """Leave a patient out. Bound-target loss is ANY wrong call in one trajectory.
    The scale must be fixed independently of patient outcomes and the calibrating sample.
    Uses the worst wrong confidence in each other patient. Zero means no error.
    """
    assert np.isfinite(scale).all() and (scale>0).all()
    confidence = abs(pred)/scale
    wrong = (np.sign(pred)!=np.sign(truth)) & (pred!=0)
    threshold = np.full(len(pid),np.inf)
    for k in np.unique(fold):
        ix = fold==k
        ids = np.unique(pid[ix])
        worst = np.array([np.max(confidence[(pid==j)&wrong],initial=0.) for j in ids])
        for j,person in enumerate(ids):
            if not (fold[pid==person]==k).all():
                raise ValueError("Patient crosses folds")
            other = np.delete(worst,j)
            # (1 + number of other patients with an error)/(n_cal+1) <= budget
            allowed = int(np.floor(len(ids)*budget+1e-10))-1
            if allowed >= 0:
                threshold[pid==person] = np.sort(other)[::-1][allowed]
    return (confidence>threshold)&(pred!=0), threshold


def loss_rows(t,p,call,pid):
    bad = call & (np.sign(t)!=np.sign(p))
    a = np.stack([call,call & ~bad,bad],axis=1)
    return np.array([[*a[pid==j].mean(0),bad[pid==j].any(),call[pid==j].any()]
                     for j in np.unique(pid)],float)


def interval_scores(fold,pid,t,p,size,seed,hist):
    # Reconstruct Day 8 identically. Leave-one-patient-out empirical quantiles.
    out = np.empty((5,len(pid),3))
    for j in np.unique(pid):
        ix = pid==j
        cal = (fold==fold[ix][0]) & ~ix
        _,inv,n = np.unique(pid[cal],return_inverse=True,return_counts=True)
        w = 1/n[inv.ravel()]
        for m,s in enumerate(scales(size,seed,hist,cal)):
            e = abs(t[cal]-p[cal])/s[cal]
            order = np.argsort(e)
            q = e[order[np.searchsorted(w[order].cumsum(),.90*w.sum())]]
            h = q*s[ix]
            err = abs(t[ix]-p[ix])
            out[m,ix,:] = np.column_stack([2*h+20*np.maximum(err-h,0),err<=h,2*h])
    return np.stack([out[:,pid==j,:].mean(axis=1) for j in np.unique(pid)],axis=1)


def ci(x,w,factor=1):
    x = np.asarray(x)*factor
    return '%.3f [%.3f, %.3f]'%(x.mean(), *np.percentile(w@x,[2.5,97.5]))


def loo_range(d,fold):
    means = [d[fold!=k].mean() for k in np.unique(fold)]
    return '%.3f to %.3f'%(min(means),max(means))


def report(fold,pid,cases,verify=True):
    people = np.unique(pid)
    pf = np.array([fold[pid==j][0] for j in people])
    w = np.random.default_rng(20261224).multinomial(len(people),np.ones(len(people))/len(people),size=NBOOT)/len(people)
    lines = ['# Day 9 | Development analysis only','',
        'Script SHA256 '+hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        f'{len(people)} patients, {len(pid)} pairs. Models held out entire folds. No lockbox outcomes used.',
        'Post hoc following Day 8. Conditional 95% patient bootstrap ranges keep predictions and cutoffs fixed. Shared training and calibration uncertainty are excluded.',
        'Primary diagnostic contrast: combined labels 1–3, size+both minus size+seed. ET and all other comparisons are exploratory.',
        'The original Day 8 primary comparison remains unchanged. No formal equivalence, clinical or error guarantee is claimed.','']
    for region in REGIONS:
        t,p,size,seed,hist = signals(cases,region)
        scores = interval_scores(fold,pid,t,p,size,seed,hist)
        expected = [81.949,70.552,66.189,70.491,63.642] if region=='combined' else [29.802,25.544,22.069,21.247,21.505]
        if verify:
            check(np.allclose(scores[:,:,0].mean(1),expected,rtol=0,atol=.00051),
                  'Day 8 score mismatch. Check original prediction versions.')
        lines += ['## '+region,'','### Incremental value of history for 90% intervals',
                  'Lower score is better. Differences are paired by patient. Negative coverage differences mean fewer covered changes.',
                  '| Contrast | Score difference cm³ | Coverage difference pp | Mean width difference cm³ | Folds improved | Score range dropping one fold |',
                  '|---|---:|---:|---:|---:|---:|']
        for a,b in [(4,2),(4,1),(3,2),(3,1)]:
            d = scores[a]-scores[b]
            wins = sum(d[pf==k,0].mean()<0 for k in np.unique(pf))
            lines.append(f'| {METHODS[a]} minus {METHODS[b]} | {ci(d[:,0],w)} | {ci(d[:,1],w,100)} | {ci(d[:,2],w)} | {wins}/5 | {loo_range(d[:,0],pf)} |')
        delta = scores[4,:,0]-scores[2,:,0]
        lines += ['','Size+both minus size+seed by fold: '+', '.join('%.3f'%delta[pf==k].mean() for k in np.unique(pf)),
                  'Median patient score difference %.3f. Patients improved %d/%d.'%(np.median(delta),(delta<0).sum(),len(delta)),
                  '', '### Direction of reference-mask volume change',
                  'Budget targets the share of patients with ANY wrong call over their observed pairs. Wrong among calls is a separate descriptive quantity.',
                  'Call, correct and wrong per 100 are patient-balanced pair rates. Zero reference change counts as wrong for a nonzero call. A tie at the threshold abstains.',
                  'Fixed decision scales differ from Day 8. V is predicted current volume. S=sqrt(V+5), D=absolute seed disagreement, H=absolute current versus ConvGRU disagreement. Numerical units are cm³.',
                  'Ranks use absolute predicted change divided by 1, S, hypot(S,D), hypot(S,H), or sqrt(S²+D²+H²). No outcome-based scale tuning.',
                  'Within each held fold, the other patients set the cutoff from their largest incorrectly signed confidence. Insufficient calibration patients produce no calls.',
                  'These are research directions of mask change, not clinical progression or treatment recommendations.','',
                  '| Budget | Scale | Patients called | Patients with error | Call % | Correct/100 | Wrong/100 | Wrong among called % | Raw wrong / calls |',
                  '|---|---|---:|---:|---:|---:|---:|---:|---:|']
        comparisons=[]
        for budget in (.05,.10):
            rows=[]
            for name,scale in zip(METHODS,[np.ones_like(p),size,np.hypot(size,seed),np.hypot(size,hist),np.sqrt(size**2+seed**2+hist**2)]):
                call,_=fold_calibrate(fold,pid,t,p,scale,budget)
                r=loss_rows(t,p,call,pid)
                rows.append(r)
                calls,right,bad,anybad,anycall=r.mean(0)
                rate='NA' if calls==0 else f'{100*bad/calls:.2f}'
                errors=int((call & (np.sign(t)!=np.sign(p))).sum())
                lines.append(f'| {budget:.0%} | {name} | {int(r[:,4].sum())}/{len(people)} | {int(r[:,3].sum())}/{len(people)} | {100*calls:.2f} | {100*right:.2f} | {100*bad:.2f} | {rate} | {errors}/{call.sum()} |')
            d=rows[4]-rows[2]
            comparisons.append(f'- {budget:.0%} target, both minus seed: correct per 100 {ci(d[:,1],w,100)}, patients with error (pp) {ci(d[:,3],w,100)}.')
        lines += ['',*comparisons,'']
    lines += ['## Limits','The calibration target concerns all opportunities, including abstentions. It is not a bound conditional on selection. This analysis reuses development data and has no independent confirmation. The interval and decision experiments are distinct. A new patient cohort is needed for independent evaluation.']
    return '\n'.join(lines)+'\n'


if __name__=='__main__':
    try:
        result=report(*load(Path('reports/day6_private')))
        dest=Path('reports/day9_aggregate.md')
        if dest.exists():
            check(dest.read_text()==result,'Existing Day 9 report differs. Preserve it before running again.')
        else:
            with dest.open('x') as f:
                f.write(result)
        print('Day 8 scores reproduced. Finished:',dest)
    except (ValueError,KeyError,OSError,TypeError) as e:
        sys.exit('Stopped: '+str(e))
