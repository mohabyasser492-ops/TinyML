"""Prepare a fixed firmware checkpoint, platform-independent parity vectors and web demo."""
import base64,json,shutil
from .common import ROOT,OUT,MODELS,dataset,CFG,read_params,np
from .quant import infer,calibrate

def main():
    folder=ROOT/'firmware/TinyDigit'
    folder.mkdir(exist_ok=True)
    shutil.copyfile(folder.parent/'tiny.h',folder/'tiny.h')
    x,y,tr,va,te=dataset()
    test=np.array([v['index'] for v in json.loads((OUT/'diagnostics.json').read_text())['examples']])
    examples=x[test].copy()
    examples[:,2::8]=0
    def array(s):
        return ',\n'.join('  '+','.join(str(i) for i in s[j:j+16]) for j in range(0,len(s),16))
    stem='mixed_column_11'
    blob=(MODELS/(stem+'_488.bin')).read_bytes()
    assert len(blob)==1952
    expected=infer(calibrate(read_params(MODELS/(stem+'.npz')),x[tr],'488'),examples).argmax(1)
    text='#pragma once\n#include <stdint.h>\n'
    text+='static const uint8_t model[1952]={\n'+array(blob)+'\n};\n'
    text+=f'static const int sample_count={len(test)};\n'
    text+='static const uint8_t sample[][64]={\n'+',\n'.join('{\n'+array(v)+'}' for v in examples)+'};\n'
    text+='static const uint8_t expected[]={'+array(expected)+'};\n'
    (folder/'model.h').write_text(text)
    data={'samples':[{'id':int(j),'label':int(y[j]),'x':x[j].tolist()} for j in te],
          'nets':{},'cases':test.tolist()}
    for a,bits in CFG['primary'].items():
        for k in CFG['augmentation']:
            blob=(MODELS/f'{a}_{k}_11_{bits}.bin').read_bytes()
            data['nets'][a+'_'+k]=dict(width=CFG['architectures'][a],bits=bits,
                b64=base64.b64encode(blob).decode('ascii'))
    html=(ROOT/'study/demo_template.html').read_text(encoding='utf8')
    (ROOT/'TinyML_Demo.html').write_text(html.replace('__DATA__',json.dumps(data,separators=(',',':'))),encoding='utf8')
    print('Embedded example expected outputs:',expected,' / true labels:',y[test])

if __name__=='__main__': main()

