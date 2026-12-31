#include "CornerPoints.hpp"

#include <vc_object_store/geometry/PointMap.hpp>
#include <vc_object_store/objects/GeometryCoordinates.hpp>
#include <nlohmann/json.hpp>

#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <set>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace vc::snap {
namespace {
using Json = nlohmann::json;

Json readPoints(const std::filesystem::path& input)
{
    std::ifstream stream(input);
    if (!stream) throw std::runtime_error("cannot open point collections: " + input.string());

    // Default JSON parsing silently keeps the last of two identical point keys.
    std::vector<std::set<std::string>> keys;
    auto doc = Json::parse(stream, [&](int, Json::parse_event_t event, Json& value) {
        using Event = Json::parse_event_t;
        if (event == Event::object_start) keys.emplace_back();
        if (event == Event::object_end) keys.pop_back();
        if (event == Event::key && !keys.back().insert(value.get<std::string>()).second)
            throw std::invalid_argument("duplicate JSON key: " + value.get<std::string>());
        return true;
    });
    if (doc.value("vc_pointcollections_json_version", "") != "1" ||
        !doc.contains("collections") || !doc.at("collections").is_object())
        throw std::invalid_argument("expected VC3D point collections JSON version 1");
    return doc;
}

std::uint64_t collectionId(std::string_view text)
{
    std::uint64_t value;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (error != std::errc{} || end != text.data() + text.size())
        throw std::invalid_argument("invalid numeric collection ID");
    return value;
}

// This command accepts only global XYZ in a single volume. Never silently
// discard a registration or offset when resolving the caller's scale.
bool declaresFrame(const Json& source)
{
    return source.contains("volume_uuid") || source.contains("scale_factor") ||
           source.contains("coordinates");
}

void rejectLocalFrame(const Json& source)
{
    for (const auto* field : {"coordinate_binding", "origin", "xyz_origin", "origin_xyz",
                              "offset", "transform", "affine", "axes", "level", "scale", "spacing"})
        if (source.contains(field))
            throw std::invalid_argument(std::string("unsupported coordinate field: ") + field);
}

void requireGlobalFrame(const Json& source)
{
    rejectLocalFrame(source);
    // Metadata can accompany a document, collection or individual point.
    // None of these containers is an additional coordinate frame.
    if (source.contains("metadata")) {
        const auto& meta = source.at("metadata");
        rejectLocalFrame(meta);
        if (declaresFrame(meta))
            throw std::invalid_argument("coordinate declarations belong on the document or collection");
    }
}

template<std::size_t N>
std::array<geometry::Point, N> loadPoints(
    const std::filesystem::path& input, const std::array<std::string, N>& ids,
    const std::string& volumeUuid, std::optional<double> sourceScale)
{
    static_assert(N == 4 || N == 9);
    const bool scoped = ids.front().contains('/');
    std::array<std::uint64_t, N> collections{};
    std::array<geometry::PointId, N> points{};
    for (std::size_t i = 0; i < ids.size(); ++i) {
        std::string_view id = ids[i];
        if (id.contains('/') != scoped)
            throw std::invalid_argument(N == 4 ? "use four point IDs or four collection/point pairs"
                                               : "use nine point IDs or nine collection/point pairs");
        if (scoped) {
            const auto slash = id.find('/');
            collections[i] = collectionId(id.substr(0, slash));
            id.remove_prefix(slash + 1);
        }
        points[i] = geometry::pointIdFromString(id);
    }

    const auto doc = readPoints(input);
    requireGlobalFrame(doc);
    const auto root = objects::sourceGeometryCoordinates(doc);
    Json requested = {{"volume_uuid", volumeUuid}};
    if (sourceScale) requested["scale_factor"] = *sourceScale;

    std::set<std::uint64_t> collectionIds;
    std::set<geometry::PointId> bareIds;
    std::array<geometry::Point, N> result{};
    std::array<bool, N> found{};
    for (const auto& [key, collection] : doc.at("collections").items()) {
        const auto cid = collectionId(key);
        if (!collectionIds.insert(cid).second)
            throw std::invalid_argument("duplicate numeric collection ID");
        requireGlobalFrame(collection);
        const auto frame = objects::mergeGeometryCoordinates(
            root, objects::sourceGeometryCoordinates(collection));
        const auto decoded = geometry::decodePointMap(collection.at("points"));

        // VC3D permits point IDs to repeat across collections. Bare IDs require
        // document-wide uniqueness, as in the object-store importer's default.
        if (!scoped) {
            for (const auto id : decoded.points.ids)
                if (!bareIds.insert(id).second)
                    throw std::invalid_argument("ambiguous point IDs, use collection/point pairs");
        }
        for (std::size_t i = 0; i < ids.size(); ++i) {
            if (scoped && collections[i] != cid) continue;
            const auto index = decoded.points.indexOf(points[i]);
            if (!index) continue;
            const auto& attrs = decoded.annotations.at(*index);
            requireGlobalFrame(attrs);
            if (declaresFrame(attrs))
                throw std::invalid_argument("unsupported per-point frame: " + ids[i]);

            const auto coordinates = objects::mergeGeometryCoordinates(frame, requested);
            if (coordinates.at("scale_factor").is_null())
                throw std::invalid_argument("missing scale for " + ids[i] + ", supply --source-scale");
            const double scale = objects::geometryScaleToFrame({{"coordinates", coordinates}}, volumeUuid);
            result[i] = decoded.points.points.at(*index);
            for (double& value : result[i]) {
                value *= scale;
                if (!std::isfinite(value) || value < 0)
                    throw std::invalid_argument("invalid level-zero coordinates for " + ids[i]);
            }
            found[i] = true;
        }
    }

    std::set<geometry::Point> distinct;
    for (std::size_t i = 0; i < ids.size(); ++i) {
        if (!found[i]) throw std::invalid_argument("unknown point: " + ids[i]);
        if (!distinct.insert(result[i]).second)
            throw std::invalid_argument(N == 4 ? "choose four distinct corner positions"
                                               : "choose nine distinct guide positions");
    }
    return result;
}
} // namespace

std::array<geometry::Point, 4> loadCornerPoints(
    const std::filesystem::path& input, const std::array<std::string, 4>& ids,
    const std::string& volumeUuid, std::optional<double> sourceScale)
{
    return loadPoints(input, ids, volumeUuid, sourceScale);
}

std::array<geometry::Point, 9> loadGuidePoints(
    const std::filesystem::path& input, const std::array<std::string, 9>& ids,
    const std::string& volumeUuid, std::optional<double> sourceScale)
{
    return loadPoints(input, ids, volumeUuid, sourceScale);
}

} // namespace vc::snap
