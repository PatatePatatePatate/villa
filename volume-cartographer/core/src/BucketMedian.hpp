#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace vc::sheet_normal_detail {

// Scratch contains N finite magnitudes. Its contents are disposable on return.
// Use a histogram only to narrow the search. Select the original float at rank
// N / 2, including ties. No bin representative is substituted for that value.
template<std::size_t N>
inline float upperMedian(float* scratch)
{
    static_assert(N > 0 && N <= std::numeric_limits<std::uint16_t>::max());
    static_assert(std::numeric_limits<float>::is_iec559 && sizeof(float) == 4);
    static_assert(std::bit_cast<std::uint32_t>(1.0f) == 0x3f800000u);

    // Eight exponent bits and four leading fraction bits. Mask off the sign
    // while counting so even an unexpected negative has a valid subscript.
    constexpr auto bucket = [](std::uint32_t bits) { return (bits >> 19) & 0xfffu; };
    // When over half the magnitudes vanish, the median is exactly +0.
    // Count with independent lanes before the histogram to avoid contending
    // for the same counter on blank or nearly empty predictions.
    std::size_t zeroCount = 0;
    std::uint32_t seen = 0;
    for (std::size_t i = 0; i < N; ++i) {
        const auto bits = std::bit_cast<std::uint32_t>(scratch[i]);
        zeroCount += (bits == 0);
        seen |= bits;
    }
    if (seen & 0x80000000u) {
        std::nth_element(scratch, scratch + N / 2, scratch + N);
        return scratch[N / 2];
    }
    if (zeroCount > N / 2) return 0.0f;

    std::array<std::uint16_t, 4096> counts{};
    for (std::size_t i = 0; i < N; ++i) {
        ++counts[bucket(std::bit_cast<std::uint32_t>(scratch[i]))];
    }

    // Subtract entire lower buckets. The residual rank is local to this bin.
    std::size_t rank = N / 2;
    std::uint32_t b = 0;
    while (rank >= counts[b])
        rank -= counts[b++];

    const std::size_t size = counts[b];
    if (size < N) {
        std::size_t next = 0;
        for (std::size_t i = 0; i < N; ++i) {
            // next <= i, so the speculative store cannot erase a future load.
            const float value = scratch[i];
            scratch[next] = value;
            next += bucket(std::bit_cast<std::uint32_t>(value)) == b;
        }
    }
    std::nth_element(scratch, scratch + rank, scratch + size);
    return scratch[rank];
}

} // namespace vc::sheet_normal_detail
