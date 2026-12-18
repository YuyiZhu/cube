find_program(UV_EXECUTABLE uv REQUIRED)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${PROJECT_SOURCE_DIR}/pyproject.toml")
execute_process(COMMAND "${Python3_EXECUTABLE}" -c
  "import sys,tomllib; p=tomllib.load(open(sys.argv[1],'rb'))['project']; print(';'.join([p['version'],*p['scripts']]))"
  "${PROJECT_SOURCE_DIR}/pyproject.toml" OUTPUT_VARIABLE cube_entry_points
  OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
list(POP_FRONT cube_entry_points cube_python_version)
if(NOT cube_python_version STREQUAL PROJECT_VERSION)
  message(FATAL_ERROR "Cube CMake version ${PROJECT_VERSION} differs from pyproject.toml ${cube_python_version}")
endif()
set(cube_dist "${CMAKE_CURRENT_BINARY_DIR}/dist")
set(cube_wheel "${cube_dist}/cube-${PROJECT_VERSION}-py3-none-any.whl")
set(cube_stage "${CMAKE_CURRENT_BINARY_DIR}/python-package")
file(GLOB_RECURSE cube_python_sources CONFIGURE_DEPENDS
  "${PROJECT_SOURCE_DIR}/src/cube/*.py"
  "${PROJECT_SOURCE_DIR}/src/wren/*.py"
  "${PROJECT_SOURCE_DIR}/src/cube/*.cu"
  "${PROJECT_SOURCE_DIR}/src/cube/assets/*.svg")
add_custom_command(OUTPUT "${cube_wheel}" "${cube_stage}/cube/__init__.py"
  COMMAND "${UV_EXECUTABLE}" build --wheel --out-dir "${cube_dist}" "${PROJECT_SOURCE_DIR}"
  COMMAND ${CMAKE_COMMAND} -E rm -rf "${cube_stage}"
  COMMAND ${CMAKE_COMMAND} -E make_directory "${cube_stage}"
  COMMAND "${Python3_EXECUTABLE}" -m zipfile -e "${cube_wheel}" "${cube_stage}"
  DEPENDS pyproject.toml README.md LICENSE uv.lock ${cube_python_sources}
  COMMENT "Building the Cube Python wheel with uv" VERBATIM)
add_custom_target(cube_python ALL DEPENDS "${cube_wheel}" "${cube_stage}/cube/__init__.py")
add_custom_target(cube_sdist
  COMMAND "${UV_EXECUTABLE}" build --sdist --out-dir "${cube_dist}" "${PROJECT_SOURCE_DIR}"
  COMMENT "Building the Cube source distribution with uv" VERBATIM)
add_custom_target(cube_package DEPENDS cube_python cube_sdist)

# Install the wheel for uv users and a relocatable unpacked copy for the CLI.
# Unpacked files are needed for the runtime's source/provenance hashes.
install(FILES "${cube_wheel}" DESTINATION "${CMAKE_INSTALL_DATADIR}/cube/wheels")
install(DIRECTORY "${cube_stage}/" DESTINATION "${CMAKE_INSTALL_DATADIR}/cube/python")
file(RELATIVE_PATH CUBE_PYTHON_FROM_BIN "${CMAKE_INSTALL_FULL_BINDIR}" "${CMAKE_INSTALL_FULL_DATADIR}/cube/python")
option(CUBE_PIN_PYTHON "Use the configured Python interpreter in installed commands" OFF)
set(CUBE_LAUNCHER_PYTHON "/usr/bin/env python3")
if(CUBE_PIN_PYTHON)
  if(NOT IS_ABSOLUTE "${Python3_EXECUTABLE}" OR "${Python3_EXECUTABLE}" MATCHES "[ \t]")
    message(FATAL_ERROR "CUBE_PIN_PYTHON requires an absolute interpreter path without whitespace")
  endif()
  set(CUBE_LAUNCHER_PYTHON "${Python3_EXECUTABLE}")
endif()
configure_file("${PROJECT_SOURCE_DIR}/cmake/cube-launcher.py.in" "${CMAKE_CURRENT_BINARY_DIR}/cube-launcher" @ONLY)
foreach(entry IN LISTS cube_entry_points)
  install(PROGRAMS "${CMAKE_CURRENT_BINARY_DIR}/cube-launcher" DESTINATION "${CMAKE_INSTALL_BINDIR}" RENAME "${entry}")
endforeach()
