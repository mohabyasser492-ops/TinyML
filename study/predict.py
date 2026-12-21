"""Small CLI for a held-out digit or a 64-value, comma-separated sensor input."""
import argparse
from .common import CFG,MODELS,dataset,read_params,np
from .quant import calibrate,infer

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--arch',choices=CFG['architectures'],default='mixed')
    parser.add_argument('--training',choices=CFG['augmentation'],default='column')
    parser.add_argument('--seed',type=int,choices=CFG['seeds'],default=11)
    parser.add_argument('--column',type=int,choices=range(9),default=3,help='0 means intact')
    parser.add_argument('--serial',action='store_true',help='Print a 64-character serial line and exit')
    source=parser.add_mutually_exclusive_group()
    source.add_argument('--index',type=int,default=1424)
    source.add_argument('--csv',help='File with 8 rows of 8 comma-separated integers, 0 to 16')
    args=parser.parse_args()
    x,y,tr,va,te=dataset()
    if args.csv:
        values=np.loadtxt(args.csv,delimiter=',').reshape(-1)
        if len(values)!=64 or not np.all(np.isin(values,np.arange(17))):
            parser.error('Expected 64 integer counts in [0,16]')
        values=values.astype(np.uint8)
    else:
        if args.index not in te: parser.error('Use a test-set row ID listed in results/splits.json')
        values=x[args.index].copy()
        if not args.serial: print('True digit',y[args.index])
    if args.column: values[args.column-1::8]=0
    if args.serial:
        print(''.join('0123456789ABCDEFG'[i] for i in values))
        return
    p=read_params(MODELS/f'{args.arch}_{args.training}_{args.seed}.npz')
    q=calibrate(p,x[tr],CFG['primary'][args.arch])
    z=infer(q,values[None])[0]
    print(values.reshape(8,8))
    print('Integer scores',z)
    print('Predicted digit',z.argmax())
if __name__=='__main__': main()

