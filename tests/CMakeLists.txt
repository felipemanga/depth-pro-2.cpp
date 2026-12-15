add_executable(test_pipeline test_pipeline.cpp)
target_link_libraries(test_pipeline PRIVATE depth-pro-2)

add_test(NAME pipeline COMMAND test_pipeline)
