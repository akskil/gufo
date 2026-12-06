# Model-neutral looped-trunk helpers (src/runtime/loop, part of gufo_core):
# the schedule, pass tables and low-rank deltas, and the FP32 operators
# against loop_ops_golden.py.
add_executable(loop_schedule_test loop_schedule_test.cpp)
target_link_libraries(loop_schedule_test PRIVATE gufo_core)
add_test(NAME loop_schedule_test COMMAND loop_schedule_test)
set_tests_properties(loop_schedule_test PROPERTIES LABELS "cpu;loop" TIMEOUT 30)

add_executable(loop_ops_test loop_ops_test.cpp)
target_link_libraries(loop_ops_test PRIVATE gufo_core)
add_test(NAME loop_ops_test COMMAND loop_ops_test)
set_tests_properties(loop_ops_test PROPERTIES LABELS "cpu;loop" TIMEOUT 30)
