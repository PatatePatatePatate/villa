# CPU composite overlap check

Companion to [ScrollPrize/villa #3190](https://github.com/ScrollPrize/villa/pull/3190). The native regression and the real data comparison use the same test and input on both revisions. Only `reduce.cpp` changes between runs.

![Terminal replay showing the regression failing before the fix and all 42 layouts matching after it](overlap-terminal.png)

## Reproduce

Use a clean Villa checkout at [c918354a0](https://github.com/ScrollPrize/villa/commit/c918354a085539d8a4911d00b7a5feaf95911d4a) with its parent [29b5eab1d](https://github.com/ScrollPrize/villa/commit/29b5eab1dac24567e29a1057c57993c98b928210) available. Set `VILLA` to that checkout's absolute path. Run the following in a separate checkout of this evidence branch.

```sh
export VILLA=/path/to/villa-at-c918354a0
export Q="$(mktemp -d)"
bash replay.sh
```

This uses bash, Git, curl, a C++20 compiler, NumPy and the reader's development headers including concurrentqueue. The script accepts `CXX` and `PYTHON`. The two captures were made on macOS with Apple silicon. The terminal image shows the second run, replayed in xterm.js. The first run used separate builds per revision and separately linked the new regression against the old implementation.

## What to check

- The patched native test fails on the previous code at an output offset of +513 floats, then passes on the new code.
- Against scalar evaluation of the untouched input, separate buffers agree for all seven methods on both versions.
- The previous implementation can overwrite unread input in shifted layouts. Thread scheduling affects the exact count. The first run had 175,394 different pixels for median at +513 floats, and the replay had 172,117. These are maxima over three runs on 524,288 output pixels.
- The revised implementation produced zero bit differences in all 42 pairs of methods and layouts in both runs. Exact in-place output and output starting at the second layer were included. The timings are incidental and unsuitable for speed claims on this shared machine.

| Run | Before | After |
|---|---|---|
| Initial | [CSV](before.csv) | [CSV](after.csv) |
| Terminal replay | [CSV](before-replay.csv) | [CSV](after-replay.csv) |

The [loader](fetch.py) assembles 32 public chunks at rows 26–29 and columns 24–31 of the [PHerc0139 w027 surface volume](https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0139/segments/20250108000002-w027_2025010845/surface-volumes/9.362um-1.2m-113keV-volume-20250728140407-t2.zarr/0/.zarray). The [C++ comparison](compare.cpp) converts the 28 × 512 × 1024 stack to float32. Input data courtesy of Angelotti et al., [Vesuvius Challenge – CT Scans of Herculaneum Papyri](https://scrollprize.org/data). No scan data is included.

Villa’s review bot identified the overlap risk. OpenAI Codex wrote and ran this reproduction and assembled these results.
