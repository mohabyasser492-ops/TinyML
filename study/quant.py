"""Post-training conversion to a packed, little-endian integer network."""
import struct
from .common import np, forward

SHIFT=24

def calibrate(params,train,bits):
    activations=forward(params,train.astype('f')/16)[:2]
    scales=[1/16]+[max(float(a.max()),1e-10)/255 for a in activations]
    layers=[]
    for i,nbits in enumerate(map(int,bits)):
        w,b=params[2*i:2*i+2]
        limit=2**(nbits-1)-1
        scale=float(np.abs(w).max())/limit
        unit=scale*scales[i]
        weight=np.rint(w.astype('d')/scale).clip(-limit,limit).astype(np.int8)
        bias=np.rint(b.astype('d')/unit).astype(np.int64)
        bound=int(np.abs(bias).max())+w.shape[0]*255*limit
        assert bound < 2**31
        mul=None if i==2 else round(unit/scales[i+1]*(1<<SHIFT))
        if mul is not None:
            assert 0 < mul < 2**31 and bound*mul+(1<<(SHIFT-1)) < 2**63
        layers.append((weight,bias.astype(np.int32),mul))
    return layers

def pack(layers,bits):
    buf=bytearray()
    for (w,b,mul),precision in zip(layers,bits):
        data=w.T.copy().reshape(-1).view(np.uint8)
        if precision=='4':
            if data.size%2: data=np.append(data,np.uint8(0))
            data=(data[::2]&15)|((data[1::2]&15)<<4)
        buf.extend(data.tobytes())
        buf.extend(b.astype('<i4').tobytes())
        if mul is not None:
            buf.extend(struct.pack('<I',mul))
    return bytes(buf)

def infer(layers,x):
    a=x.astype(np.int32)
    for w,b,mul in layers:
        z=a@w.astype(np.int32)+b
        if mul is None: return z
        t=np.maximum(z.astype(np.int64),0)*mul
        a=np.minimum((t+(1<<(SHIFT-1)))>>SHIFT,255).astype(np.int32)
    raise ValueError('No output layer')

def costs(width,bits):
    sizes=[64,*width,10]
    counts=[a*b for a,b in zip(sizes,sizes[1:])]
    n=sum(counts)
    if bits=='fp':
        return 4*(n+sum(sizes[1:])),n
    weights=sum((w*int(k)+7)//8 for w,k in zip(counts,bits))
    return weights+4*sum(sizes[1:])+8,n
