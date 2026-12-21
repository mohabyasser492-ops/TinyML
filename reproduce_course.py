"""Execute the course notebook in a fresh working directory, with no saved weights."""
import argparse
import contextlib
import json
import os
from pathlib import Path
import tempfile
import shutil
import sys

HOME = Path(__file__).resolve().parent
ITEMS = {f'table{i}':f'results/table_{i}.csv' for i in range(1,7)}
ITEMS.update(table7='cortex_m4/memory.csv',table8='cortex_m4/traces.csv')
for key, stem in zip(['m1','m2','1','2','3','4','5','6'],
                     ['architecture','pipeline','columns','examples','confusion','learning_curves','weight_rounding','arm_memory']):
    ITEMS['figure'+key]='figures/'+stem+'.pdf'
for k in range(1,5):
    ITEMS['review'+str(k)]=f'review/table_R{k}.csv'

def review(out):
    import csv
    author_file=out/'paper/sections/comparison.tex'
    import re
    source=author_file.read_text()
    (out/'review').mkdir(exist_ok=True)
    for i,part in enumerate(source.split(r'\begin{tabular}')[1:],1):
        rows=[]
        for line in part.splitlines():
            if not line.startswith(r'\textbf{\citet{'):continue
            key,rest=line.split(r'}\par ',1)
            row=rest.split(r'\\')[0].replace(r'\%','%').split(' & ')
            rows.append([key.split('{')[-1][:-1],*row])
        assert len(rows)==7
        with (out/f'review/table_R{i}.csv').open('w',newline='') as f:
            csv.writer(f).writerows([['Citation key','Method','Evidence','Scope']]+rows)

def execute():
    from IPython.core.interactiveshell import InteractiveShell
    from IPython.utils.capture import capture_output
    book = json.loads((HOME/'TinyML_Cortex_M4.ipynb').read_text(encoding='utf-8'))
    shell=InteractiveShell.instance()
    root=HOME/'build'
    root.mkdir(exist_ok=True)
    work=Path(tempfile.mkdtemp(prefix='course_',dir=root))
    with contextlib.chdir(work), (work/'run.log').open('w') as log:
        for c in book['cells']:
            if c['cell_type']!='code': continue
            print(c['id'],flush=True)
            with capture_output() as output:
                state=shell.run_cell(''.join(c['source']),store_history=True)
            log.write(output.stdout+output.stderr)
            log.flush()
            if state.error_before_exec or state.error_in_exec:
                print(output.stdout[-1200:],output.stderr[-1200:])
                state.raise_error()
        ns=shell.user_ns
        out=ns['ROOT']
        review(out)
        assert all((out/f).is_file() for f in ITEMS.values())
        if not ns['agrees']:
            raise ValueError('Results differ from the recorded run. Review the CSV files and the manuscript.')
        if not ns['paper_outputs']:print('Use TinyML_LaTeX.zip to compile in Overleaf.')
        (root/'last-run.txt').write_text(str(out.relative_to(root)))
        return out
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('item',nargs='?',default='all',choices=['all',*ITEMS])
    parser.add_argument('--last',action='store_true',help='Use only a previous successful local run.')
    args=parser.parse_args()
    if args.last:
        pointer=HOME/'build/last-run.txt'
        if not pointer.exists():parser.error('Run python reproduce_course.py all first.')
        directory=pointer.parent/pointer.read_text().strip()
    else:directory=execute()
    print('Run folder',directory)
    if args.item!='all':print('Exhibit',directory/ITEMS[args.item])
    else:print('Archive',directory.with_suffix('.zip'))
