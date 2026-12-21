# Test the embedded classifier

The portable header `tiny.h` implements three dense layers without a runtime, heap allocation or floating-point inference. Its inputs must be trusted exports and 64 unsigned pixel counts. The included sketch uses the mixed 4/8/8, column-trained, seed-11 model. The hidden widths are 29 and 20. A model occupies 1,952 bytes. The sketch has explicit buffers of 64 input bytes, 49 hidden bytes and 40 score bytes. Stack, serial buffers, example data, program and runtime add other costs.

## Computer tests

From the project root with GCC and G++ installed, run

```sh
python -m study.verify_c
g++ -std=c++11 -O2 firmware/smoke.cpp -o smoke
./smoke
g++ -std=c++11 -O2 firmware/serial_test.cpp -o serial_test
./serial_test
```

In a Windows Command Prompt use `smoke.exe` and `serial_test.exe` to run the compiled programs. The first command tests all exported binary variants. The smoke executable prints `9 7 8 PASS`. These are predicted digits for images 1424, 743 and 1602 with column 3 missing. Their true labels are 9, 4 and 3. A match means that the embedded code reproduced the saved prediction. The second C++ test compiles the actual sketch with a simulated Serial interface and a dummy clock. It checks repeat, short, overlong, invalid and valid messages. It cannot time a device.

## Arduino-compatible board

1. Use a 32-bit target with standard memory-mapped read-only data. In the Arduino IDE install the board support package for your exact device and choose the board and port. Open `firmware/TinyDigit/TinyDigit.ino`. Leave `tiny.h` and `model.h` in the same folder.
2. Compile and upload to a development board you are ready to reprogram. Open Serial Monitor at 115200 baud and set the line ending to Newline or Both NL & CR. Send `?` to repeat the three tests. Expect 9, 7, 8 and three MATCH messages.
3. On your computer run `python -m study.predict --index 1424 --column 3 --serial`. Copy the 64 characters on one line into Serial Monitor. The expected digit is 9. Repeating with `--index 743 --column 0` should produce 4. The default sketch always uses the same model. The serial line carries the image alone.
4. For custom data, create a CSV containing 8 rows of 8 integers between 0 and 16. Run `python -m study.predict --csv digit.csv --column 0 --serial`. Each character represents one count, in row order, using 0–9 then A–G for 10–16. The sketch rejects invalid characters and wrong lengths. A real sensor needs an adapter that produces the same 8 × 8 counts and orientation.

The device prints a single elapsed kernel time for each valid serial image, excluding serial output. Real timing depends on clock resolution, interrupts, compiler and board. For a report, document the board, toolchain, frequency, warm-up and repeated timing distribution. Record the board build's flash and static RAM totals separately and measure stack use before claiming a peak. The supplied results contain no physical board measurements.

## Format

In each layer, the file stores weights in output-major order. For 4-bit layers the first signed value is in the low four bits. Biases follow as little-endian signed 32-bit integers. Each hidden layer ends with a little-endian 32-bit multiplier with 24 fractional bits. The final ten signed scores share a scale. The lowest index wins ties. Widths and precision are supplied by code. The representation has no header. Use the matching dimensions and precision for each file.
