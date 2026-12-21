"""Recreate all paper tables and figures from the archived checkpoints' predictions."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import itertools, json, csv, argparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .common import ROOT,CFG,OUT,dataset,np,write_json
from .quant import costs

T=ROOT/'paper/tables'
F=ROOT/'paper/figures'
T.mkdir(exist_ok=True,parents=True)
F.mkdir(exist_ok=True,parents=True)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                     'pdf.fonttype':42,'font.family':'DejaVu Sans'})
X,Y,TR,VA,TE=dataset()
y=Y[TE]
bits=CFG['primary']
conditions=CFG['augmentation']
modes={'clean':'None','pixels':'Scattered','column':'Column'}
colors=['#B45309','#5662A4','#007D74']
nets=['narrow','mixed','wide']
with np.load(OUT/'predictions.npz') as src:
    P={(a,k,f):np.stack([src[f'{a}_{k}_{f}_{s}'] for s in CFG['seeds']])
       for a in nets for k in conditions for f in [bits[a],*CFG['controls'][a]]}

def correct(a,k='column',f=None):
    return (P[a,k,f or bits[a]]==y).astype(float)*100

def scores(a,k='column',f=None):
    c=correct(a,k,f)
    return np.stack([c[:,0,:].mean(1),c[:,1:,:].mean((1,2))],axis=1)

def pm(arr):
    return f'${arr.mean():.2f}\\pm{arr.std(ddof=1):.2f}$'

def fmt(f): return 'FP32' if f=='fp' else '/'.join(f)
def rows(name,data):
    (T/(name+'.tex')).write_text(''.join(' & '.join(map(str,r))+r' \\'+'\n' for r in data))

def table1():
    tab=[]
    for a in nets:
        width=CFG['architectures'][a]
        v=scores(a)
        tab.append([a.title(),r'$%d\!\times\!%d$'%tuple(width),fmt(bits[a]),
                    f'{costs(width,bits[a])[1]:,}',pm(v[:,0]),pm(v[:,1])])
    rows('matched',tab)

def table2():
    rows('training',[[a.title(),modes[k],*map(pm,scores(a,k).T)] for a in nets for k in conditions])

def table3():
    tab=[]
    for f in ['444','448','484','488','888','fp']:
        size,n=costs(CFG['architectures']['mixed'],f)
        tab.append([fmt(f),f'{size:,}',*map(pm,scores('mixed','column',f).T)])
    rows('precision',tab)

def table4():
    rng=np.random.default_rng(CFG['bootstrap_seed'])
    idx=rng.integers(0,len(TE),size=(CFG['bootstrap_samples'],len(TE)))
    signs=np.array(list(itertools.product([-1,1],repeat=len(CFG['seeds']))))
    pairs=[]
    for a,b in [('wide','narrow'),('mixed','narrow'),('mixed','wide')]:
        for metric in ['Clean','Masked']:
            pairs.append((a.title()+' - '+b.title(),metric,correct(a)-correct(b)))
    for k in ['clean','pixels']:
        pairs.append(('Column - '+modes[k],'Masked',correct('mixed')-correct('mixed',k)))
    results=[]
    for label,metric,diff in pairs:
        d=diff[:,0] if metric=='Clean' else diff[:,1:].mean(1)
        per_seed=d.mean(1)
        lo,hi=np.percentile(d.mean(0)[idx].mean(1),[2.5,97.5])
        p=(np.abs(signs@per_seed)>=abs(per_seed.sum())-1e-10).mean()
        results.append(dict(label=label,metric=metric,delta=float(d.mean()),sd=float(per_seed.std(ddof=1)),
                            low=float(lo),high=float(hi),p=float(p)))
    adjusted=0
    for i,r in enumerate(sorted(results,key=lambda item:item['p'])):
        adjusted=min(1,max(adjusted,(len(results)-i)*r['p']))
        r['holm']=adjusted
    write_json(OUT/'contrasts.json',results)
    rows('contrasts',[[r['label'].replace(' - ',' $-$ '),r['metric'],
                       f"${r['delta']:+.2f}$",f"$[{r['low']:+.2f}, {r['high']:+.2f}]$",
                       f"{r['holm']:.4f}"] for r in results])

def table5():
    sel=json.loads((OUT/'selected.json').read_text())
    rows('hyper',[[a.title(),r'$64\to %d\to %d\to10$'%tuple(CFG['architectures'][a]),
                   *[sel[a+'_'+k] for k in conditions]] for a in nets])

def table6():
    tab=[]
    for a in nets:
        for f in [bits[a],*CFG['controls'][a]]:
            tab.append([a.title(),fmt(f),costs(CFG['architectures'][a],f)[0],
                       *[pm(scores(a,k,f)[:,1]) for k in conditions]])
    rows('extended',tab)

def save(fig,name):
    fig.savefig(F/(name+'.pdf'),bbox_inches='tight',pad_inches=.025)
    fig.savefig(OUT/(name+'.png'),bbox_inches='tight',pad_inches=.04,dpi=185)
    plt.close(fig)

def figure1():
    fig,ax=plt.subplots(figsize=(6.25,2.65))
    ax.set(xlim=(.7,8.3),ylim=(64,100),xticks=range(1,9),yticks=[65,75,85,95,100],
           ylabel='Accuracy (%)',xlabel='Missing column (left to right)')
    ax.grid(axis='y',color='#dce1e6')
    for j,k in enumerate(conditions):
        vals=correct('mixed',k)[:,1:].mean(-1)
        ax.errorbar(np.arange(1,9)+.055*(j-1),vals.mean(0),vals.std(0,ddof=1),color=colors[j],
                    fmt=['o-','s--','D-'][j],lw=1.75,ms=4,capsize=2,label=modes[k])
    ax.legend(ncol=3,loc='lower right',frameon=False,fontsize=9)
    save(fig,'columns')

def diagnostics():
    p=P['mixed','column','488']
    old=P['mixed','clean','488']
    c=p==y
    col=int(np.argmin(c[:,1:].mean((0,2))))+1
    lost=(c[:,0]&~c[:,col]).sum(1)
    gained=(~c[:,0]&c[:,col]).sum(1)
    m=np.zeros((10,10),int)
    np.add.at(m,(np.broadcast_to(y,p[:,col].shape),p[:,col]),1)
    np.savetxt(OUT/'confusion.csv',m,fmt='%d',delimiter=',')
    off=m.copy()
    np.fill_diagonal(off,0)
    i,j=np.unravel_index(off.argmax(),off.shape)
    # All examples use seed 11. Match on clean correctness in both training arms.
    both=(p[0,0]==y)&(old[0,0]==y)
    roles=[(True,False),(False,False),(False,True)]
    selected=[]
    for new_ok,old_ok in roles:
        cand=np.flatnonzero(both&((p[0,col]==y)==new_ok)&((old[0,col]==y)==old_ok))
        if len(cand): selected.append(int(cand[0]))
    info=dict(worst_column=col,clean_to_wrong=[int(i) for i in lost],wrong_to_right=gained.tolist(),
              common_pair=[int(i),int(j)],common_count=int(m[i,j]),class_total=int(m[i].sum()),
              distinct_images=int((((p[:,col]==j)&(y==i)).any(0)).sum()),
              examples=[dict(index=int(TE[v]),truth=int(y[v]),unaugmented=int(old[0,col,v]),
                       augmented=int(p[0,col,v])) for v in selected])
    write_json(OUT/'diagnostics.json',info)
    return info

def figure2():
    info=diagnostics()
    j=info['worst_column']-1
    n=len(info['examples'])
    fig,axes=plt.subplots(2,n,figsize=(5.7,2.7),squeeze=False)
    for i,item in enumerate(info['examples']):
        x=X[item['index']].reshape(8,8).copy()
        axes[0,i].set_title("Digit %d   /   ID %d"%(item['truth'],item['index']),fontsize=10)
        for row in [0,1]:
            ax=axes[row,i]
            if row:
                x[:,j]=0
                ax.add_patch(plt.Rectangle((j-.48,-.48),.96,7.96,fill=False,lw=1.3,color='#FFB457'))
            ax.imshow(x,cmap='gray',interpolation='nearest',vmin=0,vmax=16)
            ax.set_xticks([]); ax.set_yticks([])
            for spine in ax.spines.values(): spine.set_visible(False)
        axes[1,i].set_xlabel(f"None: {item['unaugmented']}    Column: {item['augmented']}",fontsize=9)
    axes[0,0].set_ylabel('Clean')
    axes[1,0].set_ylabel('Masked')
    fig.subplots_adjust(wspace=.65,hspace=.13)
    save(fig,'examples')

def figure3():
    diagnostics()
    m=np.loadtxt(OUT/'confusion.csv',delimiter=',')
    m=m/m.sum(axis=1)[:,None]*100
    fig,ax=plt.subplots(figsize=(4.1,3.95))
    ax.imshow(m,cmap='Blues',vmin=0,vmax=100)
    for i in range(10):
        for j in range(10):
            if m[i,j]>=.5:
                ax.text(j,i,f'{m[i,j]:.0f}',va='center',ha='center',fontsize=8.5,
                        color='white' if m[i,j]>50 else '#10213b')
    ax.set(xticks=np.arange(10),yticks=np.arange(10),xlabel='Prediction',ylabel='True digit')
    save(fig,'confusion')

if __name__=='__main__':
    jobs={f.__name__:f for f in (table1,table2,table3,table4,table5,table6,figure1,figure2,figure3)}
    parser=argparse.ArgumentParser()
    parser.add_argument('item',choices=['all',*jobs],nargs='?',default='all')
    choice=parser.parse_args().item
    for name,fun in jobs.items():
        if choice in (name,'all'): fun()
