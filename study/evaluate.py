"""Evaluate every fixed condition and retain per-image predictions and packed files."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import csv, time
from .common import CFG, MODELS, OUT, dataset, views, forward, read_params, np, write_json
from .quant import calibrate, infer, pack, costs

def main():
    start=time.perf_counter()
    x,y,tr,va,te=dataset()
    batch=views(x[te])
    pred={}
    rows=[]
    for arch,width in CFG['architectures'].items():
        formats=[CFG['primary'][arch]]+CFG['controls'][arch]
        assert costs(width,formats[0])[0]==CFG['bytes']
        for aug in CFG['augmentation']:
            for seed in CFG['seeds']:
                stem=f'{arch}_{aug}_{seed}'
                p=read_params(MODELS/f'{stem}.npz')
                for bits in formats:
                    size,macs=costs(width,bits)
                    if bits=='fp':
                        logits=forward(p,batch.astype('f')/16)[2]
                    else:
                        layers=calibrate(p,x[tr],bits)
                        data=pack(layers,bits)
                        assert len(data)==size
                        (MODELS/f'{stem}_{bits}.bin').write_bytes(data)
                        logits=infer(layers,batch)
                    out=logits.argmax(1).reshape(9,-1).astype(np.uint8)
                    pred[f'{arch}_{aug}_{bits}_{seed}']=out
                    acc=100*(out==y[te]).mean(axis=1)
                    rows.append([arch,aug,bits,seed,size,macs,acc[0],acc[1:].mean(),*acc[1:]])
    np.savez_compressed(OUT/'predictions.npz',**pred)
    with (OUT/'metrics.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['arch','training','bits','seed','bytes','macs','clean','masked']+
                   [f'column{i+1}' for i in range(8)])
        w.writerows(rows)
    write_json(OUT/'evaluation.json',dict(seconds=time.perf_counter()-start,conditions=len(rows),
                                           inputs_per_condition=len(batch)))
    print(len(rows),'evaluations written to',OUT)

if __name__=='__main__': main()
