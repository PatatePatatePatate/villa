#pragma once

#include "CornerDepths.hpp"

#include <nlohmann/json.hpp>
#include <vc_reader/sources.hpp>
#include <algorithm>
#include <cstdint>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace vc::snap::edit {

using Json = nlohmann::json;

inline int axis(const Json& value)
{
    if (!value.is_number_integer() || value < 16 || value > 64)
        throw std::invalid_argument("correction row and column must be integers in [16,64]");
    return value.get<int>();
}

// This file carries just the active constraints. No paths, XYZ, point
// collection IDs, CT samples or previously fitted coordinates are imported.
struct Request {
    bool assisted = false;
    std::vector<DepthClick> clicks;
};

inline Request read(const Json& receipt)
{
    if (!receipt.is_object() || receipt.size() != 4 ||
        receipt.value("format", "") != "vc-corner-edits-v1" ||
        !receipt.contains("mode") || !receipt.contains("base_sha256") || !receipt.contains("clicks"))
        throw std::invalid_argument("expected a vc-corner-edits-v1 receipt");
    const auto& mode = receipt.at("mode");
    if (mode != "fixed" && mode != "assisted")
        throw std::invalid_argument("correction mode must be fixed or assisted");
    const auto hash = receipt.at("base_sha256").get<std::string>();
    if (hash.size() != 64 || hash.find_first_not_of("0123456789abcdef") != std::string::npos)
        throw std::invalid_argument("invalid base_sha256 in correction receipt");
    const auto& clicks = receipt.at("clicks");
    if (!clicks.is_array() || clicks.size() > 5)
        throw std::invalid_argument("expected an array of up to five corrections");
    std::set<std::string> ids;
    Request result;
    result.assisted = mode == "assisted";
    for (const auto& point : clicks) {
        if (!point.is_object() || point.size() != 4 || !point.at("depth").is_number())
            throw std::invalid_argument("expected id, row, col and absolute depth");
        const auto id = point.at("id").get<std::string>();
        const auto letter = [](char c) { return ('a' <= c && c <= 'z') || ('A' <= c && c <= 'Z'); };
        if (id.empty() || id.size() > 24 || !letter(id.front()) ||
            !std::all_of(id.begin(), id.end(), [&](char c) {
                return letter(c) || ('0' <= c && c <= '9') || c == '_' || c == '-';
            }) || !ids.insert(id).second)
            throw std::invalid_argument("expected unique correction names of up to 24 ASCII characters");
        result.clicks.push_back({axis(point.at("row")), axis(point.at("col")), point.at("depth").get<double>()});
    }
    return result;
}

// Recreate the unedited chart and both channels before accepting any edits.
// Bind to the actual profile display values and full original offset field.
// This identity is local and stable across new surface UUIDs and filenames.
inline std::string identity(const std::string& volume, const Json& anchors, bool sparse,
                            const std::vector<float>& original,
                            const std::vector<std::uint8_t>& m7, const std::vector<std::uint8_t>& ct)
{
    Json snapshot = {{"format", "vc-corner-base-v1"}, {"volume", volume}, {"anchors", anchors},
                     {"allow_sparse", sparse}, {"original", original}};
    snapshot["m7_u8"] = m7;
    snapshot["ct_u8"] = ct;
    return vcr::sources::snapshotSha256(snapshot);
}

inline constexpr double warning = 6.0;

} // namespace vc::snap::edit
