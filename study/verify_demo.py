"""Run the exact JavaScript predictor embedded in the local demo using Node.js."""
import json,subprocess
from .common import ROOT,OUT,np,CFG

def main():
    js=(ROOT/'TinyML_Demo.html').read_text(encoding='utf8').split('<script>')[1].split('let index=0')[0]
    js+="""
    const output={};
    for(const [k,n] of Object.entries(data.nets)){
      output[k]=Array.from({length:9},(_,j)=>data.samples.map(s=>predict(n,s.x.map((v,i)=>i%8===j-1?0:v))));
    }
    console.log(JSON.stringify(output));
    """
    answers=json.loads(subprocess.check_output(['node','-'],input=js.encode()))
    with np.load(OUT/'predictions.npz') as pred:
        assert len(answers)==9
        for key,values in answers.items():
            arch=key.split('_')[0]
            np.testing.assert_array_equal(values,pred[key+'_'+CFG['primary'][arch]+'_11'])
    print('All 29,160 demo predictions matched the Python run.')
if __name__=='__main__': main()

