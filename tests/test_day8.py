from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import day8 as d
import unittest, tempfile, json
import numpy as np


class Audit(unittest.TestCase):
    def test_rule(self):
        r=d.outcomes(np.array([2.,0.,-2.,5.]),np.array([1.,2.,-3.,-2.]),np.ones(4))
        np.testing.assert_array_equal(r[:,2:5],[[0,0,0],[1,0,1],[1,1,0],[1,0,1]])
        np.testing.assert_allclose(r[:,5],[2,22,2,122])

    def test_equal_patients(self):
        self.assertEqual(d.weighted90(np.array([0]*99+[3]),np.array([0]*99+[1])),3)
        self.assertEqual(d.bypatient(np.array([0]*99+[4]),np.array([0]*99+[1])).mean(),2)

    def test_held_out(self):
        ids=np.repeat(np.arange(24),2)
        fold=ids//12
        t=np.arange(48,dtype=float)
        x=np.ones_like(t)
        a=d.intervals(fold,ids,t,x,x,x,x)
        t[(ids==0)|(fold==1)]+=900
        b=d.intervals(fold,ids,t,x,x,x,x)
        np.testing.assert_allclose(a[:,ids==0],b[:,ids==0])

    def test_signal(self):
        ids=np.arange(50)
        fold=ids//25
        x=np.ones(50)
        r=np.where(ids%2==0,1,15)
        h=d.intervals(fold,ids,r,0*x,x,x,r)
        self.assertLess(d.outcomes(r,x*0,h[3])[:,5].mean(),d.outcomes(r,x*0,h[1])[:,5].mean())
        h=d.intervals(fold,ids,x,0*x,x,x,r)
        self.assertGreater(d.outcomes(x,x*0,h[3])[:,5].mean(),d.outcomes(x,x*0,h[1])[:,5].mean())

    def test_equal_selection(self):
        pid=np.array([0,1,1,2,2,2])
        for score in (np.ones(6),np.arange(6),np.array([1,2,2,2,0,0])):
            selected=d.matched_calls(score,pid)
            self.assertAlmostEqual(d.bypatient(selected,pid).mean(),0.4)
            self.assertTrue(((selected>=0)&(selected<=1)).all())

    def test_compatible_files(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            (root/'runs').mkdir()
            ids=['example_'+str(j) for j in range(125)]
            split=dict(folds=[ids[k::5] for k in range(5)],lockbox=['unused'])
            (root/'split.json').write_text(json.dumps(split))
            pairs=[dict(patient=p,previous_timepoint=i,current_timepoint=i+1,time_eligible=True,elapsed_days=30) for j,p in enumerate(ids) for i in range(2+int(j<64))]
            (root/'pairs.json').write_text(json.dumps(pairs))
            for a in d.ARMS:
                for s in d.SEEDS:
                    for k,f in enumerate(split['folds']):
                        cases=[]
                        for row in pairs:
                            if row['patient'] not in f: continue
                            i=row['previous_timepoint']
                            classes={c:dict(predicted_volume_cm3=2.,true_volume_cm3=1.) for c in '1234'}
                            parts={c:dict(true_cm3=1.,predicted_cm3=2.) for c in '1234'}
                            cases.append(dict(patient=row['patient'],pair_id=f'{i}->{i+1}',elapsed_days=30,classes=classes,
                                              independent_change=dict(compartments=parts),true_change_cm3=3.,predicted_change_independent_cm3=6.))
                        path=root/'runs'/f'{a}_fold{k}_seed{s}.json'
                        path.write_text(json.dumps(dict(arm=a,seed=s,fold=k,fit_pairs=314-len(cases),cases=cases)))
            m=d.report(*d.load(root))
            self.assertIn('125 patients, 314 pairs',m)
            self.assertNotIn('example_',m)
            self.assertIn('Average absolute error 3.000',m)
            row=json.loads(path.read_text())
            row['cases'].append(row['cases'][0])
            path.write_text(json.dumps(row))
            with self.assertRaises(ValueError): d.load(root)
            split['lockbox'].append(ids[0])
            (root/'split.json').write_text(json.dumps(split))
            with self.assertRaises(ValueError): d.load(root)

if __name__=='__main__': unittest.main()
