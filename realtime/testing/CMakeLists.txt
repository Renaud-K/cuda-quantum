# ============================================================================ #
# Copyright (c) 2026 NVIDIA Corporation & Affiliates.                          #
# All rights reserved.                                                         #
#                                                                              #
# This source code and the accompanying materials are made available under     #
# the terms of the Apache License 2.0 which accompanies this distribution.     #
# ============================================================================ #

# In-tree test utilities, gtest-free: not installed, unlike include/.
# Headers are included as "cudaq/realtime/testing/<name>.h".
add_library(cudaq-realtime-testing INTERFACE)
target_include_directories(cudaq-realtime-testing INTERFACE
  ${CMAKE_CURRENT_SOURCE_DIR}/include)

# yaml-cpp and reflect-cpp for the test server's YAML config, at the commits
# CUDA-Q pins.  An integrated build has fetched them already (cudaq/ is added
# before realtime/).
if (NOT TARGET reflectcpp)
  include(${CUDAQ_REALTIME_SOURCE_DIR}/../cudaq/lib/Target/cmake/FetchDependencies.cmake)
endif()
