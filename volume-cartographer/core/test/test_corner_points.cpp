#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest/doctest.h>

#include "CornerPoints.hpp"
#include "support/TempDir.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstddef>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <vector>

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

using GuideIds = std::array<std::string, 9>;
using Guides = std::array<std::array<double, 3>, 9>;
const GuideIds guideIds{"41", "4", "13", "91", "7", "46", "77", "33", "5"};
const GuideIds scopedIds{"8/41", "8/4", "8/13", "11/91", "11/7", "11/46", "26/77", "26/33", "26/5"};
const Guides guides{{
    {25, 25, 92},  {105, 25, 92},     {185, 25, 92},
    {25, 105, 93}, {105, 105, 95.5},  {185, 105, 94},
    {25, 185, 92}, {105, 185, 93.5},  {185, 185, 92}
}};

struct GuideExport : Export {
    GuideExport()
    {
        auto& middle = doc["collections"]["11"]["points"];
        middle["91"]["p"] = {12.5, 52.5, 46.5};
        middle["7"]["p"] = {52.5, 52.5, 47.75};
        middle["46"]["p"] = {92.5, 52.5, 47};
        doc["collections"]["26"]["points"]["33"]["p"] = {52.5, 92.5, 46.75};
    }

    Guides loadGuides(const GuideIds& selection = guideIds, std::optional<double> scale = std::nullopt)
    {
        std::ofstream(file) << doc;
        return vc::snap::loadGuidePoints(file, selection, "007", scale);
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

TEST_CASE("Metadata does not silently override a point, collection or document frame")
{
    Export ex;
    auto& top = ex.doc["collections"]["8"];
    auto& point = top["points"]["41"];
    for (auto* object : {&ex.doc, &top, &point}) {
        for (const auto* key : {"offset", "level", "origin_xyz", "coordinate_binding", "coordinates"}) {
            (*object)["metadata"] = {{key, {0, 0, 9}}};
            CHECK_THROWS_AS(ex.load(), std::invalid_argument);
        }
        (*object)["metadata"] = {{"label", "two"}};
        CHECK(ex.load() == expected);
    }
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

TEST_CASE("a nine-guide chart uses the supplied row order and the same frame as the four corners")
{
    GuideExport ex;
    CHECK(ex.load() == expected);
    CHECK(ex.loadGuides() == guides);
    CHECK(ex.loadGuides(scopedIds, 0.5) == guides);
    auto reversed = guideIds;
    std::reverse(reversed.begin(), reversed.end());
    const auto rotated = ex.loadGuides(reversed);
    for (std::size_t i = 0; i < guides.size(); ++i)
        CHECK(rotated[i] == guides[guides.size() - 1 - i]);

    CHECK_THROWS_AS(vc::snap::loadGuidePoints(ex.file, guideIds, "7", 0.5), std::invalid_argument);
    CHECK_THROWS_AS(ex.loadGuides(guideIds, 1), std::invalid_argument);
    ex.doc.erase("coordinates");
    CHECK_THROWS_AS(ex.loadGuides(), std::invalid_argument);
    CHECK(ex.loadGuides(guideIds, 0.5) == guides);
}

TEST_CASE("nine-guide selections reject duplicate positions, ambiguous IDs and malformed pairs")
{
    GuideExport ex;
    auto selection = guideIds;
    selection[8] = "041";
    CHECK_THROWS_AS(ex.loadGuides(selection), std::invalid_argument);
    selection[8] = "26/5";
    CHECK_THROWS_AS(ex.loadGuides(selection), std::invalid_argument);
    selection = scopedIds;
    for (const auto* bad : {"26/999", "26/", "/5", "26/-5", "26/5x", "26/5/7"}) {
        selection[8] = bad;
        CHECK_THROWS_AS(ex.loadGuides(selection), std::invalid_argument);
    }
    auto& middle = ex.doc["collections"]["11"]["points"];
    middle["4"] = middle.at("7");
    middle.erase("7");
    CHECK_THROWS_AS(ex.loadGuides(), std::invalid_argument);
    selection = scopedIds;
    selection[4] = "11/4";
    CHECK(ex.loadGuides(selection) == guides);
    middle["04"] = middle.at("4");
    CHECK_THROWS_AS(ex.loadGuides(selection), std::invalid_argument);
}

TEST_CASE("the center guide must have a distinct XYZ position in the declared frame")
{
    GuideExport ex;
    auto& center = ex.doc["collections"]["11"]["points"]["7"];
    center["p"] = {12.5, 12.5, 46};
    CHECK_THROWS_AS(ex.loadGuides(), std::invalid_argument);
    center["p"] = {52.5, 52.5};
    CHECK_THROWS_AS(ex.loadGuides(), std::invalid_argument);
    center["p"] = {52.5, 52.5, 47.75};
    center["coordinates"] = {{"scale_factor", 0.5}};
    CHECK_THROWS_AS(ex.loadGuides(), std::invalid_argument);
}

TEST_CASE("Rectangular guide IDs follow the same coordinate rules as a three by three export")
{
    GuideExport ex;
    const auto nine = ex.loadGuides();
    std::vector<std::string> ids(guideIds.begin(), guideIds.begin() + 6);
    const auto points = vc::snap::loadPatchPoints(ex.file, ids, "007", .5);
    REQUIRE(points.size() == 6);
    CHECK(std::equal(points.begin(), points.end(), nine.begin()));
    ids.back() = ids.front();
    CHECK_THROWS_AS((void)vc::snap::loadPatchPoints(ex.file, ids, "007", .5), std::invalid_argument);
    ids.resize(3);
    CHECK_THROWS_AS((void)vc::snap::loadPatchPoints(ex.file, ids, "007", .5), std::invalid_argument);
    ids.resize(82);
    CHECK_THROWS_AS((void)vc::snap::loadPatchPoints(ex.file, ids, "007", .5), std::invalid_argument);
}
