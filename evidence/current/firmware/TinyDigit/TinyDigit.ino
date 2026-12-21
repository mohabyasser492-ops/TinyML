// Use a 32-bit Arduino-compatible board with memory-mapped flash.
// A serial line contains 64 row-major values. Characters 0..9,A..G encode 0..16.
#include "tiny.h"
#include "model.h"

static uint8_t scratch[49], pixel[64];
static int32_t scores[10];
static unsigned used = 0;
static bool invalid = false;

static void run_examples() {
  for (int i = 0; i < sample_count; ++i) {
    int result = tiny_predict(model, sample[i], 29, 20, 488, scratch, scores);
    Serial.print("Example ");
    Serial.print(i+1);
    Serial.print(" predicts ");
    Serial.print(result);
    Serial.println(result == expected[i] ? " MATCH" : " MISMATCH");
  }
}

void setup() {
  Serial.begin(115200);
  delay(1500);
  Serial.println("TinyML mixed 4/8/8, seed 11");
  run_examples();
  Serial.println("Send ? to repeat or send a 64-character image ending with LF.");
}

void loop() {
  if (Serial.available() <= 0) return;
  int ch = Serial.read();
  if (ch == '\r') return;
  if (ch == '\n') {
    if (invalid || (used && used != 64)) {
      Serial.println("Invalid input. Use 64 characters from 0-9 or A-G.");
    } else if (used == 64) {
      uint32_t started = micros();
      int result = tiny_predict(model, pixel, 29, 20, 488, scratch, scores);
      uint32_t elapsed = micros() - started;
      Serial.print("Digit ");
      Serial.print(result);
      Serial.print("  kernel time (us) ");
      Serial.println(elapsed);
    }
    used = 0;
    invalid = false;
    return;
  }
  if (ch == '?' && !used && !invalid) { run_examples(); return; }
  if (used >= 64) { invalid = true; return; }
  if (ch >= '0' && ch <= '9') pixel[used++] = ch-'0';
  else if (ch >= 'A' && ch <= 'G') pixel[used++] = ch-'A'+10;
  else invalid = true;
}
