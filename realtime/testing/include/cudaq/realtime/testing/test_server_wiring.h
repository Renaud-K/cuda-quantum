/****************************************************************-*- C++ -*-****
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

#pragma once

/// @file test_server_wiring.h
/// @brief The test server's wiring of bridge providers to dispatchers
///        (`unittests/test_server/cudaq_realtime_test_server.cpp`), as its
///        YAML config describes them: per dispatcher create_bridge,
///        create_dispatcher and launch_dispatcher, then wait_for_shutdown once
///        and stop_dispatcher for each.

#include "cudaq/realtime/daemon/bridge/bridge_interface.h"
#include "cudaq/realtime/daemon/dispatcher/cudaq_realtime.h"
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace cudaq::realtime::testing {

/// One bridge instance.
struct BridgeConfig {
  // The provider's own command line, forwarded verbatim and never interpreted
  // here.
  std::vector<std::string> args;
};

/// One dispatcher and the instances of its bridge library it serves.
struct DispatcherConfig {
  // Tags this dispatcher's READY and PROCESSED lines.
  std::string id;
  // A bare provider name or a path to a provider .so.
  std::string transport = "udp";
  bool device = false;
  bool unified = false;
  // custom_dispatch_kernel: this binary's own dispatch kernel, run in place of
  // the dispatcher's (DEVICE unified only).  Empty for the dispatcher's own.
  std::string custom_dispatch_kernel;
  // What cudaq_dispatcher_start calls to launch `custom_dispatch_kernel`.
  // Set by the application: a config file cannot name a function.
  cudaq_unified_launch_fn_t custom_dispatch_launch = nullptr;
  // Empty for every handler this binary registered.
  std::vector<std::string> handlers;
  // Exactly one until a dispatcher can serve several bridges.
  std::vector<BridgeConfig> bridges;
};

struct ServerConfig {
  int timeout_sec = 60;
  std::vector<DispatcherConfig> dispatchers;
};

/// Reads and checks the YAML config at `path` into `cfg`.  `false`, with
/// `error` set, when the file cannot be read or describes no valid server.
bool load_server_config(const std::string &path, ServerConfig &cfg,
                        std::string &error);

// Reverse-order teardown, so any early `return 1` releases the transport too.
// The dispatcher goes first: its loop reads the provider's rings (and under
// the unified shape calls straight into the provider), so it must be stopped
// before the bridge is disconnected.  Every call is idempotent, which lets the
// normal shutdown path stop the dispatcher, read its final count, and then
// leave the rest to this destructor.
struct Bridge {
  cudaq_realtime_bridge_handle_t bridge = nullptr;
  std::string library;
  std::uint32_t num_slots = 0, slot_size = 0;
  char endpoint[512] = {0};

  ~Bridge();
};

struct Dispatcher {
  // Set by launch_dispatcher.  The destructor tears it down once the
  // dispatcher is stopped and destroyed.
  std::unique_ptr<Bridge> bridge;
  std::string id;
  cudaq_dispatch_manager_t *manager = nullptr;
  cudaq_dispatcher_t *dispatcher = nullptr;
  cudaq_dispatcher_config_t config{};
  // The function table points into these; the host dispatch loop reads them.
  std::vector<cudaq_function_entry_t> entries;
  // Device path only, freed last: the dispatch kernel reads it.
  cudaq_function_entry_t *d_entries = nullptr;

  ~Dispatcher();
};

/// Steps [1]-[2]: load `cfg.transport` with `bridge.args` and query its ring
/// geometry and endpoint.  `nullptr` on failure, after printing why.
std::unique_ptr<Bridge> create_bridge(const DispatcherConfig &cfg,
                                      const BridgeConfig &bridge);

/// Step [3]: a dispatcher for the path and shape in `cfg`.  `nullptr` on
/// failure, after printing why.
std::unique_ptr<Dispatcher> create_dispatcher(const DispatcherConfig &cfg);

/// Steps [4]-[9]: wire `bridge` to `dispatcher`, which takes ownership of it,
/// set the function table to the handlers in `handler_names` (each must be
/// registered in handler_registry.h for the dispatcher's mode), start the
/// dispatcher, print the READY line, then connect and launch the bridge.
/// `false` on failure, after printing why.
bool launch_dispatcher(const DispatcherConfig &cfg,
                       std::unique_ptr<Bridge> bridge,
                       const std::vector<std::string> &handler_names,
                       Dispatcher &dispatcher);

/// Step [10]: block until SIGINT/SIGTERM or `cfg.timeout_sec`.  Once per
/// process, whatever the number of dispatchers.
void wait_for_shutdown(const ServerConfig &cfg);

/// Step [11]: stop `dispatcher` and print its PROCESSED line.  Its count.
std::uint64_t stop_dispatcher(Dispatcher &dispatcher);

} // namespace cudaq::realtime::testing
