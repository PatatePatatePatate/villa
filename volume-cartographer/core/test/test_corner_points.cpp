#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "CornerPoints.hpp"
#include "support/TempDir.hpp"

#include <nlohmann/json.hpp>

#include <fstream>
#include <limits>
#include <stdexcept>

namespace {
using Ids = std::array<std::string, 4>;
using Corners = std::array<std::array<double, 3>, 4>;

const Ids ids{"41", "13", "77", "5"};
const Corners expected{{{25, 25, 92}, {185, 25, 92}, {25, 185, 92}, {185, 185, 92}}};

struct Export {
    vc::test::TempDir tmp{"corner_points"};
    std::filesystem::path file = tmp.path / "points.json";
    nlohmann::json doc = nlohmann::json::parse(R"({
        "vc_pointcollections_json_version":"1",
        "coordinates":{"volume_uuid":"007","scale_factor":0.5},
        "collections":{
            "26":{"name":"bottom","points":{
                "5":{"p":[92.5,92.5,46]}, "77":{"p":[12.5,92.5,46]}}},
            "8":{"name":"top","scale_factor":0.5,"points":{
                "4":{"p":[52.5,12.5,46],"wind_a":null},
                "41":{"p":[12.5,12.5,46],"creation_time":3},
                "13":{"p":[92.5,12.5,46],"creation_time":2}}}
        }
    })");

    Corners load(const Ids& selection = ids, std::optional<double> scale = std::nullopt)
    {
        std::ofstream(file) << doc;
        return vc::snap::loadCornerPoints(file, selection, "007", scale);
    }
};
} // namespace

TEST_CASE("VC3D input preserves the supplied order and scales XYZ to level zero")
{
    Export ex;
    CHECK(ex.load() == expected);
    CHECK(ex.load({"8/41", "8/13", "26/77", "26/5"}, 0.5) == expected);
    const auto rotated = ex.load({"77", "41", "5", "13"});
    CHECK(rotated[0] == expected[2]);
    CHECK(rotated[3] == expected[1]);
    CHECK_THROWS_AS(vc::snap::loadCornerPoints(ex.file, ids, "7", 0.5), std::invalid_argument);
    CHECK_THROWS_AS(ex.load(ids, 1), std::invalid_argument);

    ex.doc.erase("coordinates"); // VC3D may omit the frame on save.
    CHECK_THROWS_AS(ex.load(), std::invalid_argument);
    CHECK(ex.load(ids, 0.5) == expected);
    CHECK_THROWS_AS(ex.load(ids, 0), std::invalid_argument);
    CHECK_THROWS_AS(ex.load(ids, std::numeric_limits<double>::infinity()), std::invalid_argument);
    auto& bottom = ex.doc["collections"]["26"];
    bottom["coordinates"] = {{"scale_factor", 1}, {"volume_uuid", "007"}};
    bottom["points"]["77"]["p"] = expected[2];
    bottom["points"]["5"]["p"] = expected[3];
    CHECK(ex.load() == expected);
    bottom["volume_uuid"] = "other";
    CHECK_THROWS_AS(ex.load(), std::invalid_argument);
}

TEST_CASE("collection-local IDs require unambiguous selection")
{
    Export ex;
    auto& bottom = ex.doc["collections"]["26"]["points"];
    bottom["41"] = bottom.at("77");
    bottom.erase("77");
    CHECK_THROWS_AS(ex.load({"41", "13", "41", "5"}), std::invalid_argument);
    CHECK(ex.load({"8/41", "8/13", "26/41", "26/5"}) == expected);
    CHECK_THROWS_AS(ex.load({"8/41", "8/13", "26/41", "5"}), std::invalid_argument);
    CHECK_THROWS_AS(ex.load({"8/41", "8/13", "26/41", "26/5x"}), std::invalid_argument);
    bottom["041"] = bottom.at("5");
    CHECK_THROWS_AS(ex.load({"8/41", "8/13", "26/41", "26/5"}), std::invalid_argument);
}

TEST_CASE("level-zero conversion preserves double precision and rejects overflow")
{
    Export ex;
    constexpr double x = 12.500000000000002;
    auto& p = ex.doc["collections"]["8"]["points"]["41"]["p"];
    p[0] = x;
    CHECK(ex.load()[0][0] == 2 * x);
    p[0] = std::numeric_limits<double>::max();
    CHECK_THROWS_AS(ex.load(), std::invalid_argument);
}

TEST_CASE("bad selections, contradictory frames and malformed XYZ fail before fitting")
{
    Export ex;
    CHECK_THROWS_AS(ex.load({"41", "13", "77", "99"}), std::invalid_argument);
    CHECK_THROWS_AS(ex.load({"41", "13", "77", "041"}), std::invalid_argument);
    ex.doc["scale_factor"] = 1;
    CHECK_THROWS_AS(ex.load(), std::invalid_argument);
    ex.doc.erase("scale_factor");
    auto& top = ex.doc["collections"]["8"];
    top["metadata"] = {{"volume_uuid", "other"}};
    CHECK_THROWS_AS(ex.load(), std::invalid_argument);
    top.erase("metadata");
    top["origin_xyz"] = {5, 6, 12};
    CHECK_THROWS_AS(ex.load(), std::invalid_argument);
    top.erase("origin_xyz");
    auto& point = top["points"]["41"];
    point["coordinates"] = {{"scale_factor", 1}};
    CHECK_THROWS_AS(ex.load(), std::invalid_argument);
    point.erase("coordinates");
    point["p"] = {1, 2, -1};
    CHECK_THROWS_AS(ex.load(), std::invalid_argument);
    point["p"] = {1, 2};
    CHECK_THROWS_AS(ex.load(), std::invalid_argument);
}

TEST_CASE("repeated JSON keys cannot silently change selected points")
{
    Export ex;
    const auto text = ex.doc.dump();
    std::ofstream(ex.file) << R"({"collections":{},)" << text.substr(1);
    CHECK_THROWS_AS(vc::snap::loadCornerPoints(ex.file, ids, "007", 0.5), std::invalid_argument);
}
