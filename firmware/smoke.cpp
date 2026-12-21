#include <cstdio>
#include "TinyDigit/tiny.h"
#include "TinyDigit/model.h"
int main() {
    uint8_t scratch[49];
    int32_t scores[10];
    for (int j=0; j<sample_count; ++j) {
        int digit=tiny_predict(model,sample[j],29,20,488,scratch,scores);
        std::printf("%d ",digit);
        if (digit!=expected[j]) return 1;
    }
    std::puts("PASS");
}

