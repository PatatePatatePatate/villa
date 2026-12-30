#!/usr/bin/env bash
# Run the same overlap test and real-stack comparison against both implementations.
set -euo pipefail
: "${VILLA:?set VILLA to a local Villa checkout containing c918354a0 and its parent}"
: "${Q:?set Q to an absolute scratch directory}"
cd "$(dirname "$0")"
before=29b5eab1dac24567e29a1057c57993c98b928210
after=c918354a085539d8a4911d00b7a5feaf95911d4a
test "$(git -C "$VILLA" rev-parse "$after^")" = "$before"
test "$(git -C "$VILLA" rev-parse HEAD)" = "$after"
git -C "$VILLA" diff --quiet "$after" -- vc_reader
cc="${CXX:-c++}"
lib="$VILLA/vc_reader/src/cpp"
dest="$Q/combo"
mkdir -p "$dest"
"${PYTHON:-python3}" fetch.py > "$dest/input.log"
flags=(-std=c++20 -ffp-contract=off -pthread -O3 -DNDEBUG -I"$VILLA/vc_reader/include" -I"$lib/composite" -I"$lib" -I/opt/homebrew/include -I/opt/homebrew/include/concurrentqueue -I/usr/include/concurrentqueue)
printf 'ScrollPrize/villa #3190   |   CPU compositing   |   PHerc0139 w027\n'
printf '28 x 512 x 1024 float32  |   7 methods x 6 buffer layouts\n'
printf 'Each run starts from an unchanged copy of the input stack.\n'
for run in before after; do
    if [ "$run" = before ]; then rev="$before"; else rev="$after"; fi
    printf '\n%s   %s\n' "$run" "${rev:0:9}"
    git -C "$VILLA" show "$rev:vc_reader/src/cpp/composite/reduce.cpp" > "$dest/$run-replay.cpp"
    "$cc" "${flags[@]}" -c "$dest/$run-replay.cpp" -o "$dest/$run-replay.o"
    "$cc" "${flags[@]}" "$VILLA/vc_reader/tests/cpp/test_native_composite.cpp" "$dest/$run-replay.o" -o "$dest/$run-regression"
    rc=0
    "$dest/$run-regression" || rc=$?
    printf 'Native test exit code    %s\n' "$rc"
    "$cc" "${flags[@]}" compare.cpp "$dest/$run-replay.o" -o "$dest/$run-stack"
    "$dest/$run-stack" "$dest/stack.u8" > "$dest/$run-replay.csv"
    awk -F, '
      NR>1 { count++; if ($4>0) bad++; if ($2=="separate" && $4) separate++ }
      END {
        printf "Real stack               %d/%d layouts with mismatches\n", bad, count
        printf "Separate buffers         %d/7 methods with mismatches\n", separate
        if (count != 42) exit 2
      }' "$dest/$run-replay.csv"
    awk -F, '$1=="Median" && $2=="513" {printf "Median, +513 floats      %d/524288 incorrect pixels (worst of 3)\n",$4}' "$dest/$run-replay.csv"
    if [ "$run" = before ]; then
        test "$rc" -eq 1
        awk -F, 'NR>1 && $4>0 {bad++} END {exit bad==0}' "$dest/$run-replay.csv"
    else
        test "$rc" -eq 0
        awk -F, 'NR>1 && $4>0 {bad++} END {exit bad>0}' "$dest/$run-replay.csv"
    fi
done
printf '\nVerified the regression and all 42 corrected layouts.\n'
