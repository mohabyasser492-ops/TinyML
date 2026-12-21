# Twelve-minute talk and five minutes of questions

## Mohab   /   Slides 1–3   0:00–3:00

What does a missing column cost?

Start with the difference between a nine and a three. Explain why a fixed number of parameter bytes matters for an offline reader. Prior work changes bit width or hides regions. Our comparison fixes storage and tests all eight positions.

Show the split of 1,077 training, 360 validation and 360 test images. Ask Fares how three different networks can use exactly the same storage.

## Fares   /   Slides 4–7   3:00–6:00

How do the networks fit?

Follow the mixed network from 64 input counts to 29 units, 20 units and ten scores. The weights use 1,708 bytes, biases use 236 and two multipliers use eight. Explain the three training policies and how the two learning rates were compared.

The narrow model performs 1,760 multiply-accumulates. Hand over to Ethar to test whether the training policy changes accuracy more than width.

## Ethar   /   Slides 8–10   6:00–9:00

Which change helps the most?

For the mixed model, compare 87.05% with 94.54% on damaged images. Scattered training reaches 89.33%. Explain the 5.21-point difference. Use column three to show why averages hide failures.

Show how four extra bits for each of 200 output weights cost 100 bytes. Ask Mayar whether the compiled program fits in the same space.

## Mayar   /   Slides 11–14   9:00–12:00

What does the emulator establish?

Try image 1424 with column three missing. Then use 1602 to show an error. Explain why identical scores can still give a wrong prediction. The narrow program takes 2,408 flash bytes and 172 observed working bytes.

Recommend the narrow design for a board test. Close with new writers, physical sensor faults, latency and energy as the next experiments.

**Mohab / What did this study add?**

It compares three networks at exactly 1,952 bytes, matches the number of erased pixels across policies and tests all column positions. The contribution is the controlled experiment.

**Mohab / Why do 2,880 damaged views count as 360 test images?**

Each digit produces eight correlated views. Resampling whole digits keeps those views together. Writers can still overlap across the image-level split.

**Fares / How do you know backpropagation works?**

Section 4.3 changes a parameter slightly in both directions. The central difference in loss should match the analytic derivative. This checks selected coordinates in each weight and bias array.

**Fares / Why divide by 16 during training?**

Raw counts run from 0 to 16. Division maps them into the unit interval. The integer model can accept the raw counts directly because its input scale is 1/16.

**Ethar / Why use 7.49 percentage points?**

Subtract 87.05% from 94.54%. The gain over scattered erasure is 5.21 points. Both comparisons have Holm-adjusted p = 0.0156. The effect is specific to the tested split and fault.

**Ethar / Did narrow clearly beat mixed?**

The masked means differ by 0.26 points. The adjusted p-value is 0.2402, so we cannot establish a difference at 0.05. This also leaves equivalence unproven.

**Mayar / Why does a 1,952-byte model exceed 2 KiB?**

The narrow program adds 456 bytes of code and metadata. Its 2,408-byte image exceeds 2,048 bytes by 360. Its separate working memory is 144 static bytes plus 28 observed stack bytes.

**Mayar / Can the emulator prove speed or battery life?**

No. It checks numerical results and records instruction visits and observed memory use. Physical timing, current and energy require a real target, drivers and instrumentation.
