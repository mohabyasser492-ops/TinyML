"""Fit two-hidden-layer MLPs with explicit backpropagation and Adam."""
import os
for name in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:
    os.environ[name]='1'
import csv, platform, time, argparse
from concurrent.futures import ProcessPoolExecutor
from .common import np, CFG, OUT, MODELS, forward, dataset, write_json, score

def initialize(width,seed):
    rng=np.random.default_rng(seed)
    params=[]
    for i,j in zip([64,*width],[*width,10]):
        params.extend([(rng.normal(size=(i,j))*np.sqrt(2/i)).astype('f'), np.zeros(j,'f')])
    return params

def gradient(params,x,y):
    a,b,z=forward(params,x)
    z-=z.max(axis=1,keepdims=True)
    prob=np.exp(z)
    prob/=prob.sum(axis=1,keepdims=True)
    rows=np.arange(len(x))
    loss=-np.log(np.maximum(prob[rows,y],1e-30)).mean()
    prob[rows,y]-=1
    dz=prob/len(x)
    db=(dz @ params[4].T)*(b>0)
    da=(db @ params[2].T)*(a>0)
    return loss,[x.T@da,da.sum(0),a.T@db,db.sum(0),b.T@dz,dz.sum(0)]

def mask(x,kind,rows,rng):
    if kind=='column':
        col=rng.integers(8,size=(len(rows),1))
        indices=col+np.arange(0,64,8)
    elif kind=='pixels':
        indices=np.argpartition(rng.random((len(rows),64)),7,axis=1)[:,:8]
    else:
        return
    x[rows[:,None],indices]=0

def fit(task):
    arch,kind,lr,seed=task
    x,y,train,val,_=dataset()
    xtrain=x[train].astype('f')/16
    labels=y[train]
    start=time.perf_counter()
    p=initialize(CFG['architectures'][arch],seed)
    m,v=([np.zeros_like(a) for a in p] for _ in range(2))
    order,choose,noise=[np.random.default_rng([seed,i]) for i in (1,2,3)]
    step=0
    batch=CFG['batch']
    curve=[]
    for epoch in range(1,CFG['epochs']+1):
        perm=order.permutation(len(train))
        total_loss=0.
        for start_idx in range(0,len(train),batch):
            ids=perm[start_idx:start_idx+batch]
            inputs=xtrain[ids]
            rows=np.flatnonzero(choose.random(len(ids)) < CFG['mask_probability'])
            mask(inputs,kind,rows,noise)
            loss,g=gradient(p,inputs,labels[ids])
            total_loss+=float(loss)*len(ids)
            step+=1
            for i,grad in enumerate(g):
                m[i]=.9*m[i]+.1*grad
                v[i]=.999*v[i]+.001*grad*grad
                p[i]-=lr*(m[i]/(1-.9**step))/(np.sqrt(v[i]/(1-.999**step))+1e-8)
        curve.append(total_loss/len(train))
    seconds=time.perf_counter()-start
    val_score=score(p,x[val],y[val])
    return task,p,seconds,val_score,curve

def main(workers):
    start=time.perf_counter()
    x,y,tr,va,te=dataset()
    write_json(OUT/'splits.json',dict(train=tr.tolist(),validation=va.tolist(),test=te.tolist()))
    tasks=[(a,k,lr,s) for a in CFG['architectures'] for k in CFG['augmentation']
           for lr in CFG['rates'] for s in CFG['seeds']]
    runs={}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for key,p,sec,acc,curve in pool.map(fit,tasks):
            runs[key]=(p,sec,acc,curve)
            if len(runs)%10==0: print(len(runs),'/',len(tasks),key[:3],flush=True)
    chosen={}
    for a in CFG['architectures']:
        for k in CFG['augmentation']:
            def mean_val(lr):
                return np.mean([runs[a,k,lr,s][2] for s in CFG['seeds']])
            rate=max(sorted(CFG['rates']),key=mean_val)
            chosen[a+'_'+k]=rate
            for s in CFG['seeds']:
                np.savez(MODELS/f'{a}_{k}_{s}.npz',*runs[a,k,rate,s][0])
    write_json(OUT/'selected.json',chosen)
    with (OUT/'training.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['arch','training','lr','seed','seconds','validation_score','selected']+
                   [f'loss_{e+1}' for e in range(CFG['epochs'])])
        for (a,k,lr,s),(_,sec,acc,curve) in runs.items():
            w.writerow([a,k,lr,s,sec,acc,int(lr==chosen[a+'_'+k]),*curve])
    times=[r[1] for r in runs.values()]
    write_json(OUT/'compute.json',dict(platform=platform.platform(),python=platform.python_version(),
        workers=workers, runs=len(times),mean_fit_s=float(np.mean(times)),sd_fit_s=float(np.std(times,ddof=1)),
        summed_fit_s=sum(times),train_command_wall_s=time.perf_counter()-start))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=4)
    main(parser.parse_args().workers)
