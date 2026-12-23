/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

/// @file udp_link.h
/// @brief Bring up one link over UDP loopback: a test server on the `udp`
///        provider and a `UdpCaller` connected to it.

#include "cudaq/realtime/testing/callers/udp_caller.h"
#include "cudaq/realtime/testing/links/link_config.h"
#include "cudaq/realtime/testing/service_link.h"
#include "cudaq/realtime/testing/test_server.h"
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace cudaq::realtime::testing {

/// Start the server and connect a caller to it, as `config` asks.  Returns
/// false, with `error` set, at the first step that fails.
inline bool bring_up_udp(ServiceLink &link, const LinkConfig &config,
                         std::string &error) {
  std::uint32_t num_slots = 0;
  std::size_t stride = 0;
  if (!detail::start_server(link, config, {}, std::chrono::seconds(15),
                            error) ||
      !detail::check_ready(link, "udp", error) ||
      !detail::ready_geometry(link, num_slots, stride, error))
    return false;
  const std::string slots = std::to_string(num_slots);
  const std::string slot_size = std::to_string(stride);
  if (link.server().port() == 0) {
    error = "READY reports no port; server output:\n" + link.server().output();
    return false;
  }

  auto caller = UdpCaller::create(
      {"--num-slots=" + slots, "--slot-size=" + slot_size}, error);
  if (!caller)
    return false;
  return link.connect(
      std::move(caller),
      {"--host=127.0.0.1", "--port=" + std::to_string(link.server().port())},
      std::nullopt, error);
}

} // namespace cudaq::realtime::testing
