// Host-only Serial stand-in to exercise the actual Arduino sketch.
// Synthetic clock values must never be interpreted as hardware measurements.
#include <cstdint>
#include <string>
#include <sstream>
#include <iostream>
#include <cassert>
struct Console {
    std::stringstream input, output;
    void begin(int speed) { assert(speed == 115200); }
    int available() { return input.peek() != EOF; }
    int read() { return input.get(); }
    template<class T> void print(T text) { output << text; }
    template<class T> void println(T text) { output << text << '\n'; }
} Serial;
void delay(int) {}
uint32_t micros() { return 0; }
#include "TinyDigit/TinyDigit.ino"
int main() {
    setup();
    assert(Serial.output.str().find("MISMATCH") == std::string::npos);
    Serial.output.str("");
    Serial.input << "?\r\n" << "1\n" << std::string(65,'0') << "\nZ\n";
    for (int i=0;i<sample_count;++i) {
        for (auto x : sample[i]) Serial.input << "0123456789ABCDEFG"[x];
        Serial.input << "\r\n";
    }
    while (Serial.available()) loop();
    std::string row;
    for(int i=0;i<sample_count;++i) {
        std::getline(Serial.output,row);
        assert(row.find(" MATCH")!=std::string::npos);
    }
    for (int j=0;j<3;++j) {
        std::getline(Serial.output,row);
        assert(row.find("Invalid")==0);
    }
    for (int i=0;i<sample_count;++i) {
        std::getline(Serial.output,row);
        assert(row.find("Digit "+std::to_string(expected[i])+" ")==0);
    }
    std::cout << "Sketch serial parser and prediction checks passed on the host.\n";
}
