"""Shared paths, fixed split, normalized forward pass and predeclared stress test."""
from pathlib import Path
import json
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT/'config/experiment.json').read_text())
OUT, MODELS = ROOT/'results', ROOT/'models'
for folder in (OUT, MODELS):
    folder.mkdir(exist_ok=True)

def dataset():
    x, y = load_digits(return_X_y=True)
    x = x.astype(np.uint8)
    assert x.shape == (1797,64) and x.max() == 16
    remaining, test = train_test_split(np.arange(len(y)), test_size=CFG['test_size'],
        stratify=y, random_state=CFG['test_split_seed'])
    train, val = train_test_split(remaining, test_size=CFG['validation_size'],
        stratify=y[remaining], random_state=CFG['validation_split_seed'])
    assert len(np.unique(np.r_[train,val,test])) == len(y)
    return x,y,train,val,test

def views(x):
    # View 0 is clean. Views 1 through 8 remove a whole feature column.
    v = np.repeat(x[None],9,axis=0)
    for j in range(8):
        v[j+1,:,j::8] = 0
    return v.reshape(-1,64)

def forward(p,x):
    a = np.maximum(x @ p[0] + p[1],0)
    b = np.maximum(a @ p[2] + p[3],0)
    return a,b,b @ p[4] + p[5]

def score(p,x,y):
    pred = forward(p,views(x).astype(np.float32)/16)[2].argmax(1)
    acc = (pred.reshape(9,-1)==y).mean(axis=1)
    return float((acc[0]+acc[1:].mean())/2)

def write_json(path,data):
    path.write_text(json.dumps(data, indent=2)+'\n',encoding='utf8')

def read_params(path):
    with np.load(path,allow_pickle=False) as f:
        return [f[f'arr_{i}'] for i in range(6)]
