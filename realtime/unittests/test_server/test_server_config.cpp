/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

/// @file test_server_config.cpp
/// @brief The test server's YAML config, read with reflect-cpp:
///
///     timeout: 60                     # seconds, optional
///     dispatchers:
///       - id: d0                      # optional, default d<index>
///         transport: udp              # provider name or .so path
///         path: host                  # host | device, optional
///         dispatch: unified           # ring | unified, optional
///         custom_dispatch_kernel: NAME  # optional, device unified only
///         handlers: [rpc_increment]   # optional, default: all registered
///         bridges:                    # exactly one for now
///           - args: ["--port=0", "--unified"]
///
/// Unknown keys are errors, so a misspelled one is not silently ignored.

#include "cudaq/realtime/testing/test_server_wiring.h"
#include <fstream>
#include <optional>
#include <rfl.hpp>
#include <rfl/yaml.hpp>
#include <set>
#include <sstream>
#include <string>
#include <vector>

namespace {

struct BridgeSchema {
  std::optional<std::vector<std::string>> args;
};

struct DispatcherSchema {
  std::optional<std::string> id;
  std::string transport;
  std::optional<rfl::Literal<"host", "device">> path;
  std::optional<rfl::Literal<"ring", "unified">> dispatch;
  std::optional<std::string> custom_dispatch_kernel;
  std::optional<std::vector<std::string>> handlers;
  std::vector<BridgeSchema> bridges;
};

struct ServerSchema {
  std::optional<int> timeout;
  std::vector<DispatcherSchema> dispatchers;
};

} // namespace

bool cudaq::realtime::testing::load_server_config(const std::string &path,
                                                  ServerConfig &cfg,
                                                  std::string &error) {
  std::ifstream file(path);
  if (!file) {
    error = "cannot read config '" + path + "'";
    return false;
  }
  std::stringstream text;
  text << file.rdbuf();
  const auto parsed =
      rfl::yaml::read<ServerSchema, rfl::NoExtraFields>(text.str());
  if (!parsed) {
    error = "config '" + path + "': " + parsed.error().what();
    return false;
  }
  const ServerSchema &schema = parsed.value();

  cfg = ServerConfig{};
  if (schema.timeout)
    cfg.timeout_sec = *schema.timeout;
  if (cfg.timeout_sec <= 0) {
    error = "config '" + path + "': timeout must be positive";
    return false;
  }
  if (schema.dispatchers.empty()) {
    error = "config '" + path + "': no dispatchers";
    return false;
  }

  std::set<std::string> ids;
  for (std::size_t i = 0; i < schema.dispatchers.size(); ++i) {
    const DispatcherSchema &entry = schema.dispatchers[i];
    DispatcherConfig d;
    d.id = entry.id.value_or("d" + std::to_string(i));
    d.transport = entry.transport;
    d.device = entry.path && entry.path->name() == "device";
    d.unified = entry.dispatch && entry.dispatch->name() == "unified";
    d.custom_dispatch_kernel = entry.custom_dispatch_kernel.value_or("");
    d.handlers = entry.handlers.value_or(std::vector<std::string>{});
    for (const BridgeSchema &bridge : entry.bridges)
      d.bridges.push_back(
          BridgeConfig{bridge.args.value_or(std::vector<std::string>{})});

    const std::string where =
        "config '" + path + "', dispatcher '" + d.id + "'";
    if (!ids.insert(d.id).second) {
      error = where + ": duplicate id";
      return false;
    }
    if (d.bridges.size() != 1) {
      error = where + ": lists " + std::to_string(d.bridges.size()) +
              " bridges; a dispatcher serves exactly one bridge until it can "
              "serve several";
      return false;
    }
    if (!d.custom_dispatch_kernel.empty() && !(d.device && d.unified)) {
      error = where + ": custom_dispatch_kernel: needs path: device and "
                      "dispatch: unified";
      return false;
    }
    cfg.dispatchers.push_back(std::move(d));
  }
  return true;
}
