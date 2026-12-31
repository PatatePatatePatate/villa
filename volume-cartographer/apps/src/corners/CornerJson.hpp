#pragma once

#include <nlohmann/json.hpp>
#include <filesystem>
#include <fstream>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace vc::snap {

inline nlohmann::json readUniqueJson(const std::filesystem::path& input, const std::string& label)
{
    using Json = nlohmann::json;
    std::ifstream stream(input);
    if (!stream) throw std::runtime_error("cannot open " + label + ": " + input.string());

    // Default JSON parsing silently keeps the last of two identical keys.
    std::vector<std::set<std::string>> keys;
    return Json::parse(stream, [&](int, Json::parse_event_t event, Json& value) {
        using Event = Json::parse_event_t;
        if (event == Event::object_start) keys.emplace_back();
        if (event == Event::object_end) keys.pop_back();
        if (event == Event::key && !keys.back().insert(value.get<std::string>()).second)
            throw std::invalid_argument("duplicate JSON key: " + value.get<std::string>());
        return true;
    });
}

} // namespace vc::snap
