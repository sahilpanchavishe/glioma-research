"""Enumerate all compatible counts from the rounded current-only Day 7 tables."""
import sys
from pathlib import Path

def check(path):
    report=Path(path).read_text()
    n=73*3
    assert '73 pairs from 28' in report and '3 final models' in report
    names=['current, labels 1-3, 90%', 'current, Labels 1-3 (all tumour)', 'current, ET (active tumour)']
    rows=[r.split('|') for r in report.splitlines() if r.startswith('| ') and r.split('|')[1].strip() in names]
    assert len(rows)==5
    print('# Day 7 | What the rounded numbers imply')
    print('\n73 pairs x 3 seeds = 219 pair-seed evaluations from 28 patients. These are repeated predictions. Counts are inferred, not raw observations. No pairing of errors can be recovered from this summary.\n')
    print('| Target and rule | Covered | Correct calls | Wrong calls | No call |')
    print('|---|---:|---:|---:|---:|')
    for name,r in zip(['Combined fixed','ET fixed','Combined size-scaled','ET size-scaled'],[rows[0],rows[2],rows[3],rows[4]]):
        cov=r[2].strip().split('%')[0]
        a,b=[x.strip().strip('%') for x in r[6:8]]
        feasible=[(i,j,i-j,n-i) for i in range(1,n+1) if f'{100*i/n:.0f}'==a for j in range(i+1) if f'{100*j/i:.0f}'==b]
        cover=[i for i in range(n+1) if f'{100*i/n:.1f}'==cov]
        def span(x):
            return str(min(x)) if min(x)==max(x) else f'{min(x)}–{max(x)}'
        print('| '+name+' | '+' | '.join([span(cover)]+[span([row[k] for row in feasible]) for k in [1,2,3]])+' |')
    print('\nCombined = labels 1–3, including FLAIR abnormality. ET = enhancing tissue. Wrong includes nonzero calls against a zero reference change. Coverage concerns the full numeric change. A wrong direction is a separate outcome. Both rules targeted 90% coverage. Inference assumes complete outputs as described in the report and the rounding in src/day7_conformal.py.')
if __name__=='__main__':
    check(sys.argv[1] if len(sys.argv)>1 else 'reports/day7_conformal.md')
