/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

/// @file test_udp_server_config.cpp
/// @brief The test server's YAML config on its own, over the udp provider:
///        several dispatchers in one server, and configs it must refuse,
///        each for its own reason.  No caller connects.

#include "cudaq/realtime/testing/service_link.h"
#include <chrono>
#include <gtest/gtest.h>
#include <string>

#ifndef CUDAQ_REALTIME_TEST_SERVER_PATH
#error "CUDAQ_REALTIME_TEST_SERVER_PATH must be defined (path to the server)"
#endif

using cudaq::realtime::testing::ServiceLink;

namespace {

/// Whether `text` holds every item of `in_order`, in that order.
bool contains_in_order(const std::string &text,
                       std::initializer_list<const char *> in_order) {
  std::size_t at = 0;
  for (const char *item : in_order) {
    at = text.find(item, at);
    if (at == std::string::npos)
      return false;
    at += std::char_traits<char>::length(item);
  }
  return true;
}

/// Starts the server on `config`, which it must refuse, and expects `message`
/// in what it printed.
void expectRefused(const std::string &config, const std::string &message) {
  ServiceLink link;
  std::string error;
  ASSERT_FALSE(link.start_server(CUDAQ_REALTIME_TEST_SERVER_PATH, config,
                                 std::chrono::seconds(15), error));
  EXPECT_NE(error.find(message), std::string::npos) << error;
}

TEST(UdpServerConfig, ServesTwoDispatchers) {
  // One server, one dispatcher per shape, each with its own udp bridge.
  const std::string config = R"(
timeout: 30
dispatchers:
  - transport: udp
    dispatch: ring
    bridges:
      - args: ["--port=0"]
  - transport: udp
    dispatch: unified
    handlers: [rpc_increment]
    bridges:
      - args: ["--port=0", "--unified"]
)";
  ServiceLink link;
  std::string error;
  ASSERT_TRUE(link.start_server(CUDAQ_REALTIME_TEST_SERVER_PATH, config,
                                std::chrono::seconds(15), error))
      << error;
  // The signal handler is installed before the first dispatcher, so the
  // second one is still launched and both report on the way out.
  link.stop();
  const std::string &output = link.server().output();
  EXPECT_TRUE(contains_in_order(
      output, {"SERVER_READY", "dispatch=ring", "id=d0", "SERVER_READY",
               "dispatch=unified", "id=d1", "PROCESSED count=0 id=d0",
               "PROCESSED count=0 id=d1"}))
      << output;
}

TEST(UdpServerConfig, RefusesTwoBridges) {
  // A dispatcher serves one bridge until it can serve several.
  expectRefused(R"(
dispatchers:
  - transport: udp
    bridges:
      - args: ["--port=0"]
      - args: ["--port=0"]
)",
                "lists 2 bridges");
}

TEST(UdpServerConfig, RefusesBadPath) {
  expectRefused(R"(
dispatchers:
  - transport: udp
    path: gpu
    bridges:
      - args: ["--port=0"]
)",
                "Literal does not support string 'gpu'");
}

TEST(UdpServerConfig, RefusesDuplicateId) {
  // Ids tag the READY and PROCESSED lines, so they must be unique.
  expectRefused(R"(
dispatchers:
  - id: same
    transport: udp
    bridges:
      - args: ["--port=0"]
  - id: same
    transport: udp
    bridges:
      - args: ["--port=0"]
)",
                "duplicate id");
}

TEST(UdpServerConfig, RefusesUnknownKey) {
  // A misspelled key is an error, not a silently served default.
  expectRefused(R"(
dispatchers:
  - transport: udp
    dispatsh: unified
    bridges:
      - args: ["--port=0"]
)",
                "Value named 'dispatsh' not used");
}

} // namespace
