# Build the CLI and workflow coordinator into the executable. The application
# keeps its scientific libraries beside it, even when moved after installation.
find_package(Python3 3.11 EXACT REQUIRED COMPONENTS Interpreter Development.Embed)
set(app_sources)
foreach(module IN ITEMS cli runner)
  set(source "${PROJECT_SOURCE_DIR}/src/cube/workflow/${module}.py")
  set(output "${CMAKE_CURRENT_BINARY_DIR}/cube_${module}.c")
  add_custom_command(OUTPUT "${output}"
    COMMAND "${Python3_EXECUTABLE}" -I -m cython -3 --module-name "cube.workflow.${module}"
      -X annotation_typing=False -o "${output}" "${source}"
    DEPENDS "${source}" VERBATIM)
  list(APPEND app_sources "${output}")
endforeach()
add_executable(cube cmake/cube_main.c ${app_sources})
target_link_libraries(cube PRIVATE Python3::Python)
set(private_lib "$ORIGIN/../libexec/cube/lib")
set(runtime_paths "${private_lib}")
get_filename_component(venv_bin "${Python3_EXECUTABLE}" DIRECTORY)
set(site "python3.11/site-packages")
file(GLOB cuda_libs RELATIVE "${venv_bin}/../lib"
  "${venv_bin}/../lib/${site}/nvidia/*/lib" "${venv_bin}/../lib/${site}/cutensor/lib")
foreach(dir IN LISTS cuda_libs)
  list(APPEND runtime_paths "${private_lib}/${dir}")
endforeach()
# Apply the private search path to libraries loaded recursively by CuPy.
target_link_options(cube PRIVATE "LINKER:--disable-new-dtags")
set_target_properties(cube PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${PROJECT_BINARY_DIR}/bin"
    INSTALL_RPATH "${runtime_paths}")
install(TARGETS cube RUNTIME DESTINATION bin)
install(CODE "
  execute_process(COMMAND \"${Python3_EXECUTABLE}\" -I \"${PROJECT_SOURCE_DIR}/cmake/install_runtime.py\"
    \"\$ENV{DESTDIR}\${CMAKE_INSTALL_PREFIX}\" COMMAND_ERROR_IS_FATAL ANY)
")
