/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

/// @file test_server.h
/// @brief What a test needs to know about the test server
///        (`unittests/test_server/`): its YAML config and the two lines it
///        prints.
///
/// The server takes one argument, `--config=FILE`.  The file lists its
/// dispatchers, each with the bridge's own arguments, forwarded verbatim.
/// A test writes it as a template; `fill_config` puts in the values only known
/// at run time.
///
/// The `READY` line describes the endpoint in `key=value` fields, which
/// `ServerProcess` (`server_process.h`) parses, among them the handlers the
/// server serves (`handlers_field`).  The `PROCESSED` line is printed at
/// shutdown, once the dispatcher's count is final.

#include "cudaq/realtime/daemon/dispatcher/cudaq_realtime.h"
#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace cudaq::realtime::testing {

inline constexpr const char *kServerReadyPrefix = "CUDAQ_REALTIME_SERVER_READY";
inline constexpr const char *kServerProcessedPrefix =
    "CUDAQ_REALTIME_SERVER_PROCESSED";

/// The server's name for a dispatch kernel type: the value of `dispatch:` in
/// its config and of the `READY` line's `dispatch=`.  `ring` for
/// `CUDAQ_KERNEL_REGULAR`, `unified` for `CUDAQ_KERNEL_UNIFIED`.
inline const char *dispatch_name(cudaq_kernel_type_t kernel_type) {
  return kernel_type == CUDAQ_KERNEL_UNIFIED ? "unified" : "ring";
}

/// The value of the `READY` line's `handlers=` for the handler names `names`:
/// sorted, so it does not depend on the order the server registered them in,
/// and comma-separated.
inline std::string handlers_field(std::vector<std::string> names) {
  std::sort(names.begin(), names.end());
  std::string field;
  for (const std::string &name : names)
    field += (field.empty() ? "" : ",") + name;
  return field;
}

/// `tmpl` with every `${name}` replaced by `values.at(name)`.  `std::nullopt`,
/// with `error` set, when a placeholder has no value or is not closed, so a
/// misspelled placeholder fails here rather than reaching the server.
inline std::optional<std::string>
fill_config(const std::string &tmpl,
            const std::map<std::string, std::string> &values,
            std::string &error) {
  std::string filled;
  std::size_t from = 0;
  for (std::size_t open; (open = tmpl.find("${", from)) != std::string::npos;) {
    const std::size_t close = tmpl.find('}', open);
    if (close == std::string::npos) {
      error = "unclosed placeholder in the server config at offset " +
              std::to_string(open);
      return std::nullopt;
    }
    const std::string name = tmpl.substr(open + 2, close - open - 2);
    const auto value = values.find(name);
    if (value == values.end()) {
      error = "no value for ${" + name + "} in the server config";
      return std::nullopt;
    }
    filled += tmpl.substr(from, open - from) + value->second;
    from = close + 1;
  }
  return filled + tmpl.substr(from);
}

/// The count in a `PROCESSED` line, or `std::nullopt` when `line` is not one.
inline std::optional<unsigned long long>
parse_processed_count(const std::string &line) {
  const std::string format =
      std::string(kServerProcessedPrefix) + " count=%llu";
  unsigned long long count = 0;
  if (std::sscanf(line.c_str(), format.c_str(), &count) != 1)
    return std::nullopt;
  return count;
}

} // namespace cudaq::realtime::testing
