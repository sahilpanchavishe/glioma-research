from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import tempfile,json
import unittest
import numpy as np
import day9 as d

class TestDay9(unittest.TestCase):
    def test_no_leakage(self):
        pid=np.repeat(np.arange(50),2)
        fold=pid//25
        p=np.arange(100.)+1
        t=-p.copy()
        x=np.ones(100)
        _,a=d.fold_calibrate(fold,pid,t,p,x,.05)
        self.assertTrue((a[:2]==50).all())
        t[(pid==0)|(fold==1)]=1
        _,b=d.fold_calibrate(fold,pid,t,p,x,.05)
        np.testing.assert_equal(a[:2],b[:2])

    def test_budget_and_tie(self):
        pid=np.arange(25)
        v=np.ones(25)
        truth=v.copy()
        truth[1:3]=-1
        pred=v.copy()
        pred[1]=3
        a,t=d.fold_calibrate(pid*0,pid,truth,pred,v,.1)
        self.assertEqual(t[0],1)
        self.assertFalse(a[0])
        _,t=d.fold_calibrate(pid*0,pid,truth,pred,v,.05)
        self.assertEqual(t[0],3)

    def test_small_sample(self):
        ids=np.arange(18)
        x=np.ones(18)
        a,t=d.fold_calibrate(ids*0,ids,x,x,x,.05)
        self.assertFalse(a.any())
        self.assertTrue(np.isinf(t).all())

    def test_patient_error(self):
        t=np.array([1,0,0,-1])
        p=np.array([1,1,0,1])
        a=d.loss_rows(t,p,p!=0,np.array([0,0,1,1]))
        np.testing.assert_allclose(a,[[1,.5,.5,1,1],[.5,0,.5,1,1]])

    def test_fold_logic(self):
        ids=np.repeat(np.arange(25),2)
        f=ids*0
        f[0]=1
        x=np.ones(50)
        with self.assertRaises(ValueError): d.fold_calibrate(f,ids,x,x,x,.1)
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
            m=d.report(*d.load(root),verify=False)
            self.assertIn('125 patients, 314 pairs',m)
            self.assertNotIn('example_',m)
            self.assertIn('Patients with error',m)
            with self.assertRaises(ValueError): d.report(*d.load(root))
            row=json.loads(path.read_text())
            row['cases'].append(row['cases'][0])
            path.write_text(json.dumps(row))
            with self.assertRaises(ValueError): d.load(root)
            split['lockbox'].append(ids[0])
            (root/'split.json').write_text(json.dumps(split))
            with self.assertRaises(ValueError): d.load(root)

if __name__=='__main__': unittest.main()
