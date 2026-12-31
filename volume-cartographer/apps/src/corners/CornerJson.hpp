#pragma once

#include <nlohmann/json.hpp>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace vc::snap {

inline nlohmann::json readUniqueJson(const std::filesystem::path& input, const std::string& label,
                                     std::size_t limit = 0)
{
    using Json = nlohmann::json;
    std::ifstream stream(input);
    if (!stream) throw std::runtime_error("cannot open " + label + ": " + input.string());

    // Default JSON parsing silently keeps the last of two identical keys.
    std::vector<std::set<std::string>> keys;
    const auto unique = [&](int, Json::parse_event_t event, Json& value) {
        using Event = Json::parse_event_t;
        if (event == Event::object_start) keys.emplace_back();
        if (event == Event::object_end) keys.pop_back();
        if (event == Event::key && !keys.back().insert(value.get<std::string>()).second)
            throw std::invalid_argument("duplicate JSON key: " + value.get<std::string>());
        return true;
    };
    if (!limit) return Json::parse(stream, unique);
    std::string bytes(limit + 1, '\0');
    stream.read(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    bytes.resize(static_cast<std::size_t>(stream.gcount()));
    if (stream.bad() || bytes.size() > limit || bytes.find('\0') != std::string::npos)
        throw std::invalid_argument("invalid or oversized " + label);
    return Json::parse(bytes, unique);
}

} // namespace vc::snap
