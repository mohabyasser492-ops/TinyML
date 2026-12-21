"""Build the C99 runner and compare every integer logit against NumPy."""
import os, subprocess, time
os.environ['OPENBLAS_NUM_THREADS']='1'
from .common import ROOT,MODELS,CFG,OUT,np,dataset,views,read_params,write_json
from .quant import calibrate,infer,pack

def main():
    start=time.perf_counter()
    path=ROOT/'build'
    path.mkdir(exist_ok=True)
    runner=path/('check.exe' if os.name=='nt' else 'check')
    cmd=[os.environ.get('CC','gcc'),'-std=c99','-Wall','-Wextra','-Werror','-O2',
            str(ROOT/'firmware/check.c'),'-o',str(runner)]
    subprocess.run(cmd,check=True)
    x,y,tr,va,te=dataset()
    batch=views(x[te])
    count=0
    with np.load(OUT/'predictions.npz') as pred:
        for a,width in CFG['architectures'].items():
            for k in CFG['augmentation']:
                for s in CFG['seeds']:
                    stem=f'{a}_{k}_{s}'
                    params=read_params(MODELS/f'{stem}.npz')
                    for fmt in [CFG['primary'][a],*CFG['controls'][a]]:
                        if fmt=='fp': continue
                        blob=MODELS/f'{stem}_{fmt}.bin'
                        layers=calibrate(params,x[tr],fmt)
                        assert pack(layers,fmt)==blob.read_bytes()
                        z=infer(layers,batch)
                        data=subprocess.check_output([str(runner),str(blob),*map(str,width),fmt],
                                                     input=batch.tobytes())
                        c=np.frombuffer(data,dtype=np.int32).reshape(-1,10)
                        np.testing.assert_array_equal(c,z)
                        np.testing.assert_array_equal(c.argmax(1).reshape(9,-1),pred[f'{a}_{k}_{fmt}_{s}'])
                        count+=1
    report=dict(models=count,inputs_per_model=len(batch),predictions=count*len(batch),
                logits=count*len(batch)*10,disagreements=0,seconds=time.perf_counter()-start)
    write_json(OUT/'parity.json',report)
    print(report)

if __name__=='__main__': main()
