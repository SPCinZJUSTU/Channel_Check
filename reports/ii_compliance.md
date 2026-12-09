# Compliance Report: ii

- **Source File:** `C:\Users\Zombies\Mygits\Channel_Check\usb3.s4p`
- **Target Frequency:** `2.500 GHz`
- **Linear Floor / dB Floor:** `1e-12` / `-240.0 dB`

**Overall Status:** FAIL

| type      | check                              | band_or_freq                     |   measured | limit    |   margin | status   |
|:----------|:-----------------------------------|:---------------------------------|-----------:|:---------|---------:|:---------|
| point     | USB3 Insertion Loss at Target Freq | @ 2.5 GHz                        |     -1.762 | >= -6.0  |    4.238 | PASS     |
| band_mask | USB3 Insertion Loss Band Mask      | 0.0-10.0 GHz (worst @ 9.547 GHz) |    -31.427 | >= -10.0 |  -21.427 | FAIL     |

*CSV artifact:* `ii_compliance.csv`