/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

/// @file link_config.h
/// @brief What a bring-up function (`udp_link.h`, `cpu_roce_link.h`,
///        `gpu_roce_link.h`) is asked for: one service and one caller,
///        connected, on the server config the test wrote.
///
/// A bring-up function is the one place that knows both sides of a link: it
/// starts the server on the test's YAML config and translates its `READY` line
/// into the caller's arguments, ring geometry included.  Everything else about
/// the server -- shape, handlers, dispatch kernel -- is in the YAML, and the
/// server enforces it.  Tests, replay engines and tools call it once per link
/// instead of repeating the recipe.

#include "cudaq/realtime/testing/service_link.h"
#include "cudaq/realtime/testing/test_server.h"
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <map>
#include <string>

namespace cudaq::realtime::testing {

struct LinkConfig {
  /// Path to the test server: a build of the server source with the handler
  /// files a test chose (`cudaq_realtime_add_test_server`).
  std::string server_binary;
  /// The server's YAML config, finished but for the `${name}` placeholders only
  /// the bring-up knows (gpu_roce's `${remote_qp}`).
  std::string server_config;
};

namespace detail {

/// Start the server on `config.server_config`, its remaining placeholders
/// filled with `values`.
inline bool start_server(ServiceLink &link, const LinkConfig &config,
                         const std::map<std::string, std::string> &values,
                         std::chrono::milliseconds ready_timeout,
                         std::string &error) {
  const auto filled = fill_config(config.server_config, values, error);
  return filled &&
         link.start_server(config.server_binary, *filled, ready_timeout, error);
}

/// Whether `READY` reports `key=expected`; sets `error` when it does not.
inline bool check_field(const ServiceLink &link, const std::string &key,
                        const std::string &expected, std::string &error) {
  const std::string actual = link.field(key);
  if (actual == expected)
    return true;
  error = "READY reports " + key + "='" + actual + "', expected '" + expected +
          "'; server output:\n" + link.server().output();
  return false;
}

/// Whether `READY` is the first dispatcher's, on the `transport` this bring-up
/// talks to.  The rest of the line is what the test's YAML asked for, which
/// the server refuses to start without.
inline bool check_ready(const ServiceLink &link, const std::string &transport,
                        std::string &error) {
  return check_field(link, "id", "d0", error) &&
         check_field(link, "transport", transport, error);
}

/// The ring geometry `READY` reports.  The server's config is the one place
/// it is stated, and the caller's ring is sized from it: both ends must agree
/// on the slot stride or every datagram is dropped as too large.
inline bool ready_geometry(const ServiceLink &link, std::uint32_t &num_slots,
                           std::size_t &slot_size, std::string &error) {
  std::uint64_t slots = 0, stride = 0;
  if (!parse_caller_number(link.field("slots"), UINT32_MAX, slots) ||
      !parse_caller_number(link.field("slot_size"), UINT32_MAX, stride) ||
      slots == 0 || stride == 0) {
    error = "READY reports no usable slots/slot_size; server output:\n" +
            link.server().output();
    return false;
  }
  num_slots = static_cast<std::uint32_t>(slots);
  slot_size = static_cast<std::size_t>(stride);
  return true;
}

} // namespace detail
} // namespace cudaq::realtime::testing
