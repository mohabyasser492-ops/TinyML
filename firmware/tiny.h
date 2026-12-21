#ifndef TINY_DIGIT_H
#define TINY_DIGIT_H
#include <stdint.h>

/* For trusted model blobs exported by study.quant. No aligned loads required. */
static inline uint32_t tiny_u32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1]<<8) |
           ((uint32_t)p[2]<<16) | ((uint32_t)p[3]<<24);
}
static inline int32_t tiny_bias(const uint8_t *p) {
    uint32_t u=tiny_u32(p);
    return u<=INT32_MAX ? (int32_t)u : -1-(int32_t)(UINT32_MAX-u);
}
static inline int32_t tiny_weight(const uint8_t *w, int index, int bits) {
    if (bits==4) {
        int v=(w[index/2]>>(4*(index&1)))&15;
        return v>=8 ? v-16 : v;
    }
    return w[index]>=128 ? (int)w[index]-256 : w[index];
}
static inline const uint8_t *tiny_dense(const uint8_t *w, const uint8_t *x,
        int n, int m, int bits, uint8_t *hidden, int32_t *logits) {
    const uint8_t *bias=w+(n*m*bits+7)/8;
    const uint8_t *end=bias+4*m;
    uint32_t factor=hidden ? tiny_u32(end) : 0;
    for(int j=0;j<m;++j) {
        int32_t s=tiny_bias(bias+4*j);
        for(int i=0;i<n;++i) s+=(int32_t)x[i]*tiny_weight(w,j*n+i,bits);
        if(hidden) {
            int64_t t=s>0 ? ((int64_t)s*factor+((int64_t)1<<23))>>24 : 0;
            hidden[j]=(uint8_t)(t>255 ? 255 : t);
        } else logits[j]=s;
    }
    return end+(hidden ? 4 : 0);
}
/* scratch must hold h1+h2 bytes, logits ten int32_t values. */
static inline int tiny_predict(const uint8_t *model,const uint8_t *x,
        int h1,int h2,int bits,uint8_t *scratch,int32_t *logits) {
    const uint8_t *p=tiny_dense(model,x,64,h1,bits/100,scratch,0);
    p=tiny_dense(p,scratch,h1,h2,(bits/10)%10,scratch+h1,0);
    tiny_dense(p,scratch+h1,h2,10,bits%10,0,logits);
    int best=0;
    for(int j=1;j<10;++j) if(logits[j]>logits[best]) best=j;
    return best;
}
#endif
