# Faster CPU lattice queries for sheet growth

This opt-in experiment makes two changes inside the [bounded normal field](chunk-bounded-sheet-normals.md). It locates the median from the original gradient magnitudes and shares a Gaussian between opposite sites. Both switches default to off. Keep them off on configurations that have not passed differential tests.

On 78 locations in two scrolls the complete `vc_extend_edge` command with both kernels took **59.38 s**, down from **96.30 s** for bounded reads alone and **272.97 s** for the original build. Against the cached version, elapsed time fell 38.13% and mean peak RSS fell 30.15%. Every output coordinate and deterministic growth field matched across all four builds. This measures the cost of the same reconstruction. Interactive latency and surface accuracy require different tests.

## How it works

The cache prepares 35,937 magnitudes for a 33³ lattice. [BucketMedian.hpp](../../core/src/BucketMedian.hpp) handles a majority of zeros directly. Otherwise it counts nonnegative binary32 values by their leading exponent and fraction bits. These buckets preserve order. It finds the bucket containing zero-based rank 17,968, copies the original floats from that bucket to the beginning of disposable scratch, and uses exact selection on the residual rank. No bin representative enters the computation. A sign bit triggers the comparison-based fallback. The existing magnitude floor still applies.

For a centered query the displacement at site `35936 - i` is the negative of that at `i`. The anisotropic Gaussian depends on squared distance and squared projection onto a fixed normal. [OpposedLattice.hpp](../../core/src/OpposedLattice.hpp) fills 17,969 kernel entries per refinement, down from 35,937 exponentials. Each site keeps its own gradient and divisor. The six tensor entries and weight sum accumulate in the original order. Three refinement passes reuse the divisors. A worker that reaches refinement retains 287,504 bytes of scratch. Continuous queries take the original evaluation path. The opposed kernel falls back for unsupported compiler arithmetic, non-nearest rounding and unsupported patch centers or floors.

A preliminary rewrite produced a one-weight mismatch under GCC on x86-64 with host-specific instructions. Interleaving weight calculation and accumulation also failed a comparison in an earlier Apple build. This revision uses the reference Gaussian expression and separate loops. Algebraic symmetry alone cannot guarantee identical compiled code. Compare the prefix sums **and the actual executable** with the compiler, target, floating-point options and libraries you intend to use. Do not enable fast math. No CUDA evaluation changed.

## Measurements

| Schedule | Sites | Build | Wall s | CPU s | Mean peak MiB |
| --- | ---: | --- | ---: | ---: | ---: |
| 1 × 20 | 78 | Original | 272.97 | 271.88 | 89.00 |
| 1 × 20 | 78 | Cached | 95.98 | 97.65 | 133.34 |
| 1 × 20 | 78 | Bounded | 96.30 | 96.24 | 92.98 |
| 1 × 20 | 78 | Bounded + both kernels | 59.38 | 59.80 | 93.13 |
| 2 × 10 | 8 | Original | 27.29 | 27.34 | 87.68 |
| 2 × 10 | 8 | Cached | 9.58 | 9.95 | 146.02 |
| 2 × 10 | 8 | Bounded | 9.55 | 9.70 | 91.93 |
| 2 × 10 | 8 | Bounded + both kernels | 6.09 | 5.97 | 92.05 |

For the primary one-round comparison, both kernels reduced wall time and CPU time at all 78 locations relative to bounded reads. Total CPU fell 37.86%. The median site wall ratio was 0.614. Omitting any one site gave ratios between 0.613 and 0.619. Mean peak memory rose by 0.16% versus bounded reads, and by 4.64% versus the original. Against the cached version it fell at 64 sites and rose at 14, with a worst increase of 6.53%.

Eight sites were in a previous pilot. On the other 70, original, cached, bounded and paired elapsed times were 243.05, 85.50, 85.67 and 52.66 seconds. The two-round comparison reuses the eight pilot sites. It adds no independent locations.

The 86 groups of four processes covered 51,600 saved XYZ positions per build, including 41,280 new ones and repeat locations. Decoded float32 planes matched byte for byte. The check included the old vertices, per-step counts, skips, missing normals, rejected vertices and input hashes. Paths and runtime were excluded from report equality. Process order rotated and reversed over an eight-group cycle. All timings were retained.

Separate one-millisecond samples of the main threads at five positions in the run order gave the following leaf counts. Sample totals differ because the commands finished at different times. Inlining can move work between symbols. Samples include process startup. These ten instrumented runs are excluded from the timing table.

| Leaf symbol group | Bounded | Both kernels |
| --- | ---: | ---: |
| Normal evaluation | 1,651 | 904 |
| exp and its stub | 1,111 | 528 |
| Rank selection | 826 | 4 |
| Memory copies | 578 | 529 |
| Patch assembly | 316 | 432 |
| All main-thread samples | 5,057 | 3,033 |

## Reproduce the checks

The full command used Apple Silicon, Apple Clang, release optimization (`-O3 -std=gnu++23`) and one walk thread. The staged command and original field were from `9adb258d71716921549a73e20a0c6a15cc195cf9`. The other field revisions were `68febc250b21e51927e78717f2800ffc1fc862aa`, `fe8e0cd28550ff99c35e9a654d69e2f4b463e9b6` and this change with both definitions enabled. The harness linked the same support objects and reader into each command. The reader header `normal.hpp` had SHA-256 `3b41b8758f7b0d682e92ee60113e39786036cd9674621c21474733f03d4fc260`.

From the repository root, the following standalone checks require only a C++20 compiler and the checked-out headers. Use matching target flags in a second pass if your build adds any.

```sh
set -eu
scratch=$(mktemp -d .kernels.XXXXXXXX)
trap 'rm -f "$scratch/check" "$scratch/opposed" "$scratch/include/vc_reader/native"; rmdir "$scratch/include/vc_reader" "$scratch/include" "$scratch"' EXIT
mkdir -p "$scratch/include/vc_reader"
ln -s "$PWD/vc_reader/src/cpp" "$scratch/include/vc_reader/native"
for file in check opposed
do
  "${CXX:-c++}" -std=c++20 -O3 -I"$scratch/include" \
    -Ivolume-cartographer/core/src \
    "volume-cartographer/scripts/check_sheet_normal_kernels/$file.cpp" \
    -o "$scratch/$file"
  "$scratch/$file"
done
```

The Apple tests covered 3,755 small arrays, a full counter, 48 generated and four native-workspace median patches. The extended opposition check compared 69 fixtures, 28 fallbacks and 8,481,132 site prefixes. An x86-64 Linux worker ran the extended check on GCC 14.2 at `-O3` with the default target, then `-march=native` with default, on and off contraction. All four passed. A fifth run repeated the shorter test. Linux covered generated kernel fixtures only.

With the project's normal prerequisites already configured, use two clean builds for the integrated check. Use `VC_NORMAL_OPPOSED_CPU` and `VC_NORMAL_BUCKET_MEDIAN` as compiler definitions. They are independent. Repeat with either definition alone to isolate its contribution.

```sh
cmake -S volume-cartographer -B build-bounded -DCMAKE_BUILD_TYPE=Release -DVC_TESTING=ON
cmake -S volume-cartographer -B build-paired -DCMAKE_BUILD_TYPE=Release -DVC_TESTING=ON \
  -DCMAKE_CXX_FLAGS="-DVC_NORMAL_OPPOSED_CPU=1 -DVC_NORMAL_BUCKET_MEDIAN=1"
for tree in build-bounded build-paired
do
  cmake --build "$tree" --target vc_extend_edge test_sheet_normal_field_blocks
  ctest --test-dir "$tree" -R '^test_sheet_normal_field_blocks$' --output-on-failure
done
python3 volume-cartographer/scripts/check_sheet_normal_extension.py \
  build-bounded/bin/vc_extend_edge build-paired/bin/vc_extend_edge
```

All four switch combinations passed the seven native tests and 12 generated command comparisons each in the staged build. See the [bounded comparison](chunk-bounded-sheet-normals.md) for the full input convention and dependencies. For local measurements, run the following with a new output directory and report per invocation.

```sh
"$EXE" -i "$INPUT" -n "$ZARR" -o "$NEW_SEGMENT" \
  --sides right --cells 20 --rounds 1 --threads 1 \
  --walk-mode projection --report "$NEW_REPORT"
```

The input comprised 24 × 5 XYZ crops and aligned level-zero 192³ uint8 M7 chunks from PHerc0814 and PHerc0841. Of 96 candidate locations, 78 had complete local data boxes. The second schedule used ten cells and two rounds. Each command ran in a new low-priority process on a shared machine without flushing the system cache. Wall time includes input and output. CPU is user plus system. RSS is the mean of per-process peaks. Data staging and comparison ran outside the measured process. No scan blocks, coordinates or surfaces are included.

Codex contributed substantially to the implementation, tests, measurements and documentation under Gueorgui Maissouradze’s direction. Independent human review is pending.
