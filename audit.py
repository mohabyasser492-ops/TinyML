"""Check the saved evidence without compiling or retraining."""
from pathlib import Path
import json
import csv
import re
import base64
import numpy as np
P=Path(__file__).resolve().parent
E=P/'evidence/current'
C=E/'cortex_m4'
R=E/'results'
def rows(p):
    with p.open(newline='') as f:return list(csv.DictReader(f))
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def nums(s):return re.findall(r'[+-]?\d+(?:\.\d+)?',s.replace(',','').replace('pm',' '))
assert len(rows(R/'training.csv'))==180
s=read(C/'summary.json')
h=read(R/'parity.json')
assert (s['models'],s['predictions'],s['scores'],s['disagreements'])==(90,291600,2916000,0)
assert (h['models'],h['logits'],h['disagreements'])==(270,8748000,0)
models=rows(C/'per_model.csv')
assert len(models)==90 and sum(int(x['differences']) for x in models)==0
assert sum(int(r['scores']) for r in models)==2916000
assert sum(int(r['inputs']) for r in models)==291600
assert len(rows(C/'traces.csv'))==9
config=read(E/'experiment.json')
with np.load(C/'arm_predictions.npz') as a,np.load(R/'predictions.npz') as b:
    assert len(a.files)==90 and sum(a[k].size for k in a.files)==291600
    for k in a.files:
        layout,policy,seed=k.split('_')
        fmt=config['primary'][layout]
        name=f'{layout}_{policy}_{fmt}_{seed}'
        assert np.array_equal(a[k],b[name]),name
for r in rows(C/'memory.csv'):
    name=r['Layout'].lower()
    n=int(r['Flash B'])
    assert (C/f'{name}_seed11_column.bin').stat().st_size==n
    assert n==1952+int(r['Other flash B'])
    assert int(r['RAM obs. B'])==int(r['Static B'])+int(r['Stack obs. B'])
files=[R/f'table_{i}.csv' for i in range(1,7)]+[C/'memory.csv',C/'traces.csv']
for p,t in zip(files,['matched','training','precision','contrasts','hyper','extended','memory','traces'],strict=True):
    tex=(P/'paper/tables'/(t+'.tex')).read_text().splitlines()
    assert [nums(x) for x in tex]==[nums(' '.join(x.values())) for x in rows(p)],p
for x in ['serial_host','first_emulation']:
    for p in files[:6]:
        assert (P/'evidence'/x/p.name).read_text()==p.read_text()
for x in ['metrics.csv','confusion.csv']:
    assert (P/'results'/x).read_text()==(R/x).read_text()
book=read(P/'TinyML_Cortex_M4.ipynb')
codes=[c for c in book['cells'] if c['cell_type']=='code']
assert [c['execution_count'] for c in codes]==list(range(1,len(codes)+1))
assert all(c['outputs'] and all(o['output_type']!='error' for o in c['outputs']) for c in codes)
images=[base64.b64decode(o['data']['image/png']) for c in codes for o in c['outputs'] if 'image/png' in o.get('data',{})]
figs=list((P/'paper/figures').glob('*.pdf'))
assert len(figs)==8
for f in figs:
    assert (E/'figures'/f.name).read_bytes()==f.read_bytes()
    assert (E/'figures'/(f.stem+'.png')).read_bytes() in images,f
source=''.join(''.join(c['source']) for c in codes)
for f in list((P/'paper/sections').glob('*.tex'))+[P/'paper/team.tex',P/'paper/references.bib',P/'paper/main.tex']:
    assert f.read_text().strip() in source,f
keys={r['Key'] for r in rows(P/'docs/Literature_28.csv')}
assert len(keys)==28 and keys=={r['Key'] for r in rows(P/'docs/comparison.csv')}
print('Checked 180 fits, 8 experimental tables, 8 figures, 28 sources and',len(codes),'executed code cells.')
print('All 291,600 Arm labels match host integer predictions. Logs record zero score differences.')
