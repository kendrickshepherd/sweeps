function(add_my_test arg)
    add_executable(${arg} ${arg}.cpp)
    target_link_libraries(${arg} PRIVATE Catch2::Catch2WithMain reparam basis eval )

    target_include_directories( ${arg} PUBLIC ${CMAKE_CURRENT_SOURCE_DIR} )
    if(${CMAKE_SYSTEM_NAME} MATCHES "Darwin")
      catch_discover_tests(${arg})
    else()
      catch_discover_tests(${arg} TEST_SPEC "~[no_ubuntu]")
    endif()
endfunction()

FetchContent_Declare(
  Catch2
  GIT_REPOSITORY https://github.com/catchorg/Catch2.git
  GIT_TAG        v3.5.0
)

FetchContent_MakeAvailable(Catch2)

include(CTest)
include(Catch)

add_my_test(CustomEigen_test)
add_my_test(tet_map_tests)
add_my_test(tri_map_tests)
add_my_test(boundary_map_tests)
add_my_test(levelset_map_tests)
add_my_test(simplex_utility_tests)
add_my_test(laplace_tests)
add_my_test(tracing_tests)
add_my_test(macaroni_vertex_tracing_test)
add_my_test(macaroni_cell_tracing_test)
add_my_test(macaroni_interior_face_tracing_test)
add_my_test(TriangleMeshCircleMapping_test)
add_my_test(TriangleMeshMapping_test)
add_my_test(Foliation_test)
add_my_test(TPCombinatorialMap_test)
add_my_test(MultiPatchCombinatorialMap_test)
add_my_test(TPParametricAtlas_test)
add_my_test(SplineSpace1d_test)
add_my_test(BezierTransfer_test)
add_my_test(TraceExtraction_test)
add_my_test(TraceMesh_test)
add_my_test(Phase0_Characterization_test)
add_my_test(Stage1_InterfaceTransform_test)
add_my_test(RowD_Diagnostics_test)
add_my_test(DegreeElevation_test)
add_my_test(MultiPatchSplineSpace_test)
add_my_test(MultiPatchSplineFactory_test)
add_my_test(VectorConformingHierarchicalMultiPatchSplineSpace_test)
add_my_test(SharedInterfaceRefinement_test)
add_my_test(DivConfTPSplineSpace_test)
add_my_test(ReducedContinuityTPSplineSpace_test)
add_my_test(SplineSpaceEvaluator_test)
add_my_test(CoonsPatch_test)
target_link_libraries( CoonsPatch_test PUBLIC fitting)
add_my_test(IndexOperations_test)
add_my_test(HierarchicalTPCMap_test)
add_my_test(HierarchicalTPPAtlas_test)
add_my_test(HierarchicalTPSplineSpace_test)
add_my_test(ThbActivityReference_test)
add_my_test(ThbActivityQueries_test)
add_my_test(ThbActivityWorkspace_test)

# Explicitly built and run on demand, never registered with ctest or included in the default build.
add_executable( thb_activity_benchmark EXCLUDE_FROM_ALL ../benchmarks/ThbActivity_benchmark.cpp )
target_include_directories( thb_activity_benchmark PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} )
target_link_libraries( thb_activity_benchmark PRIVATE discretization )
target_compile_definitions( thb_activity_benchmark PRIVATE
    THB_BENCH_COMPILER="${CMAKE_CXX_COMPILER}"
    THB_BENCH_BUILD_TYPE="${CMAKE_BUILD_TYPE}" )
add_my_test(HierarchicalAmrQueries_test)
target_link_libraries( HierarchicalAmrQueries_test PRIVATE discretization )
add_my_test(HierarchicalMultiPatchAmr_test)
target_link_libraries( HierarchicalMultiPatchAmr_test PRIVATE discretization )
add_my_test(GeometryOrientation_test)
target_link_libraries( GeometryOrientation_test PRIVATE discretization )
add_my_test(PatchSideEdges_test)
target_link_libraries( PatchSideEdges_test PRIVATE discretization )
add_my_test(NFormSupportPolicy_test)
target_link_libraries( NFormSupportPolicy_test PRIVATE discretization )
add_my_test(HierarchicalMultiPatchCMap_test)
add_my_test(HierarchicalMultiPatchSplineSpace_test)
add_my_test(FitToFoliation_test)
target_link_libraries( FitToFoliation_test PUBLIC fitting)
add_my_test(Dijkstra_test)
add_my_test(CutCombinatorialMap_test)
add_my_test(NonDiskFoliation_test)
target_link_libraries(NonDiskFoliation_test PUBLIC fitting)
add_my_test(CriticalPoints_test)
add_my_test(SphereFoliation_test)
target_link_libraries(SphereFoliation_test PUBLIC fitting)
add_my_test(MultiPatchDecomposition_test)
add_my_test(UnionFind_test)
add_my_test(ParametricAtlas_test)
add_my_test(VectorConformingMultiPatchSplineSpace_test)

add_test(
    NAME python_import_test
    COMMAND ${Python_EXECUTABLE} -c "import sweeps; import splines; print('Import successful')"
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/src/api
)

add_test(
    NAME python_amr_queries_smoke_test
    COMMAND ${Python_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/HierarchicalAmrQueries_smoke.py
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/src/api
)
set_tests_properties( python_amr_queries_smoke_test PROPERTIES
    ENVIRONMENT PYTHONPATH=${CMAKE_BINARY_DIR}/src/api
    SKIP_RETURN_CODE 77 )

add_test(
    NAME python_multipatch_amr_smoke_test
    COMMAND ${Python_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/HierarchicalMultiPatchAmr_smoke.py
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/src/api
)
set_tests_properties( python_multipatch_amr_smoke_test PROPERTIES
    ENVIRONMENT PYTHONPATH=${CMAKE_BINARY_DIR}/src/api
    SKIP_RETURN_CODE 77 )

add_test(
    NAME python_multipatch_stokes_queries_smoke_test
    COMMAND ${Python_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/MultiPatchStokesQueries_smoke.py
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/src/api
)
set_tests_properties( python_multipatch_stokes_queries_smoke_test PROPERTIES
    ENVIRONMENT PYTHONPATH=${CMAKE_BINARY_DIR}/src/api
    SKIP_RETURN_CODE 77 )

add_test(
    NAME python_multipatch_stokes_example_test
    COMMAND ${Python_EXECUTABLE} ${PROJECT_SOURCE_DIR}/docs/multipatch_stokes_example.py
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/src/api
)
set_tests_properties( python_multipatch_stokes_example_test PROPERTIES
    ENVIRONMENT PYTHONPATH=${CMAKE_BINARY_DIR}/src/api
    SKIP_RETURN_CODE 77 )

add_test(
    NAME python_patch_side_bindings_smoke_test
    COMMAND ${Python_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/PatchSideBindings_smoke.py
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/src/api
)
set_tests_properties( python_patch_side_bindings_smoke_test PROPERTIES
    ENVIRONMENT PYTHONPATH=${CMAKE_BINARY_DIR}/src/api
    SKIP_RETURN_CODE 77 )

add_test(
    NAME python_refinement_policy_smoke_test
    COMMAND ${Python_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/RefinementPolicyBindings_smoke.py
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/src/api
)
set_tests_properties( python_refinement_policy_smoke_test PROPERTIES
    ENVIRONMENT PYTHONPATH=${CMAKE_BINARY_DIR}/src/api
    SKIP_RETURN_CODE 77 )

add_test(
    NAME python_knot_multiplicity_smoke_test
    COMMAND ${Python_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/KnotMultiplicity_smoke.py
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/src/api
)
set_tests_properties( python_knot_multiplicity_smoke_test PROPERTIES
    ENVIRONMENT PYTHONPATH=${CMAKE_BINARY_DIR}/src/api
    SKIP_RETURN_CODE 77 )

add_test( NAME python_thb_benchmark_runner_test
    COMMAND ${Python_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/ThbActivityBenchmarkRunner_test.py )
