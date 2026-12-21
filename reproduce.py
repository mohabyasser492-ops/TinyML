"""Run each phase in a clean Python process, in protocol order."""
import argparse,subprocess,sys
from pathlib import Path
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--saved',action='store_true',help='Reuse supplied float checkpoints.')
    p.add_argument('--verify-c',action='store_true',help='Also compile C with GCC or CC.')
    p.add_argument('--workers',type=int,default=4)
    opt=p.parse_args()
    root=Path(__file__).resolve().parent
    def run(*args):
        subprocess.run([sys.executable,'-m',*args],cwd=root,check=True)
    if not opt.saved: run('study.train','--workers',str(opt.workers))
    run('study.evaluate')
    run('study.report','all')
    run('study.export')
    run('unittest','discover','-s','tests','-v')
    if opt.verify_c: run('study.verify_c')

