import unittest, json
from study.common import np,OUT,MODELS,CFG,read_params,dataset,views,forward
from study.train import initialize, gradient, mask
from study.quant import calibrate,pack,infer,costs

class Pipeline(unittest.TestCase):
    def test_split(self):
        x,y,tr,va,te=dataset()
        self.assertEqual([len(tr),len(va),len(te)],[1077,360,360])
        self.assertEqual(len(np.unique(x,axis=0)),1797)
        self.assertEqual(json.loads((OUT/'splits.json').read_text())['test'],te.tolist())

    def test_masks(self):
        for kind in ['column','pixels']:
            arr=np.ones((32,64))
            mask(arr,kind,np.arange(32),np.random.default_rng(7))
            self.assertTrue(np.all(arr.sum(1)==56))
            if kind=='column':
                self.assertTrue(np.all(arr.reshape(-1,8,8).sum(1).min(1)==0))
        self.assertTrue(np.all(views(np.ones((1,64)))[1:].sum(1)==56))

    def test_gradient(self):
        rng=np.random.default_rng(13)
        x,y=rng.random((9,64)),np.arange(9)
        p=[v.astype(float) for v in initialize([20,16],7)]
        _,g=gradient(p,x,y)
        eps=1e-6
        for w,grad in zip(p,g):
            ij=np.unravel_index(abs(grad).argmax(),w.shape)
            w[ij]+=eps
            a=gradient(p,x,y)[0]
            w[ij]-=2*eps
            b=gradient(p,x,y)[0]
            w[ij]+=eps
            self.assertAlmostEqual((a-b)/(2*eps),grad[ij],places=6)

    def test_budget_and_storage(self):
        for name,fmt in CFG['primary'].items():
            self.assertEqual(costs(CFG['architectures'][name],fmt)[0],1952)
            path=MODELS/f'{name}_column_11_{fmt}.bin'
            self.assertEqual(path.stat().st_size,1952)
        w=np.array([[-7],[7],[-1]],dtype=np.int8)
        blob=pack([(w,np.array([-2],dtype=np.int32),None)],'4')
        self.assertEqual(blob,bytes([0x79,0x0f,254,255,255,255]))

    def test_predictions(self):
        x,y,tr,va,te=dataset()
        p=read_params(MODELS/'mixed_column_11.npz')
        layers=calibrate(p,x[tr],'488')
        self.assertEqual(pack(layers,'488'),(MODELS/'mixed_column_11_488.bin').read_bytes())
        with np.load(OUT/'predictions.npz') as data:
            self.assertEqual(len(data.files),360)
            np.testing.assert_array_equal(infer(layers,views(x[te])).argmax(1).reshape(9,-1),
                                          data['mixed_column_488_11'])
        sample=x[[1424,743,1602]].copy()
        sample[:,2::8]=0
        np.testing.assert_array_equal(infer(layers,sample).argmax(1),[9,7,8])

if __name__=='__main__': unittest.main()

