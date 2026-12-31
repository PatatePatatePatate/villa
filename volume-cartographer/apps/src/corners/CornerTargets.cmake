# Shared by Volume Cartographer and the stand-alone command build.
include_guard(GLOBAL)

function(vc_add_corner_app)
    set(src "${CMAKE_CURRENT_FUNCTION_LIST_DIR}")
    add_executable(vc_surface_from_corners
        "${src}/../vc_surface_from_corners.cpp" "${src}/CornerPoints.cpp" "${src}/GuidePatchReslice.cpp"
        "${src}/CornerPhase.cpp" "${src}/CornerSurface.cpp" "${src}/CornerSections.cpp"
        "${src}/GuidePatchSections.cpp" "${src}/GuidePatchFit.cpp" "${src}/CornerStitch.cpp"
        "${src}/CornerBlend.cpp" "${src}/CornerAnchor.cpp" "${src}/GuideAdjustment.cpp")
    target_link_libraries(vc_surface_from_corners PRIVATE
        vc_reader::reader vc_reader::catalog vc_object_store::vc_geometry opencv_core Boost::program_options)
endfunction()

function(vc_add_corner_tests)
    set(src "${CMAKE_CURRENT_FUNCTION_LIST_DIR}")
    set(tests "${src}/../../../core/test")
    vc_add_test(NAME test_corner_points
        SOURCES "${tests}/test_corner_points.cpp" "${src}/CornerPoints.cpp"
        INCLUDES "${src}"
        LIBS doctest::doctest vc_object_store::vc_geometry)
    foreach(target test_corner_depths test_corner_assisted)
        vc_add_test(NAME ${target}
            SOURCES "${tests}/${target}.cpp"
            INCLUDES "${src}"
            LIBS doctest::doctest)
    endforeach()
    vc_add_test(NAME test_pinned_grid
        SOURCES "${tests}/test_pinned_grid.cpp"
        INCLUDES "${src}"
        LIBS doctest::doctest opencv_core)
    foreach(target test_corner_phase test_wide_phase)
        vc_add_test(NAME ${target}
            SOURCES "${tests}/${target}.cpp" "${src}/CornerPhase.cpp"
            INCLUDES "${src}"
            LIBS doctest::doctest opencv_core)
    endforeach()
    foreach(kernel Stitch Blend Anchor)
        string(TOLOWER "${kernel}" name)
        vc_add_test(NAME test_corner_${name}
            SOURCES "${tests}/test_corner_${name}.cpp" "${src}/Corner${kernel}.cpp"
            INCLUDES "${src}"
            LIBS doctest::doctest opencv_core)
    endforeach()
    vc_add_test(NAME test_guide_adjustment
        SOURCES "${tests}/test_guide_adjustment.cpp" "${src}/GuideAdjustment.cpp"
        INCLUDES "${src}"
        LIBS doctest::doctest opencv_core)
    foreach(target test_corner_surface test_corner_sections)
        vc_add_test(NAME ${target}
            SOURCES "${tests}/${target}.cpp" "${src}/CornerSurface.cpp" "${src}/CornerPhase.cpp" "${src}/CornerSections.cpp"
                    "${src}/GuidePatchSections.cpp" "${src}/GuidePatchFit.cpp" "${src}/CornerStitch.cpp"
                    "${src}/CornerBlend.cpp" "${src}/CornerAnchor.cpp" "${src}/GuideAdjustment.cpp"
            INCLUDES "${src}"
            LIBS doctest::doctest vc_reader::reader vc_reader::catalog vc_object_store::vc_geometry opencv_core)
    endforeach()
    target_sources(test_corner_sections PRIVATE "${src}/GuidePatchReslice.cpp")
endfunction()
