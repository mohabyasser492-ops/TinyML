#include "tiny.h"
#include <stdio.h>
#include <stdlib.h>
#ifdef _WIN32
#include <io.h>
#include <fcntl.h>
#endif
int main(int argc,char **argv) {
    if(argc!=5) return 2;
    int a=atoi(argv[2]),b=atoi(argv[3]),bits=atoi(argv[4]);
    if(a<1 || b<1 || a>64 || b>64) return 3;
    int widths[]={64,a,b,10}, prec[]={bits/100,(bits/10)%10,bits%10};
    int expected=8;
    for(int i=0;i<3;++i) {
        if(prec[i]!=4 && prec[i]!=8) return 4;
        expected+=(widths[i]*widths[i+1]*prec[i]+7)/8+4*widths[i+1];
    }
    FILE *f=fopen(argv[1],"rb");
    uint8_t model[10000],x[64],scratch[128];
    if(!f || fread(model,1,sizeof model,f)!=(size_t)expected) return 5;
    fclose(f);
#ifdef _WIN32
    _setmode(_fileno(stdin),_O_BINARY);
    _setmode(_fileno(stdout),_O_BINARY);
#endif
    int32_t z[10];
    while(fread(x,1,64,stdin)==64) {
        tiny_predict(model,x,a,b,bits,scratch,z);
        if(fwrite(z,sizeof(int32_t),10,stdout)!=10) return 6;
    }
    return 0;
}
