/*******************************************************************************
 * Copyright (c) 2026 NVIDIA Corporation & Affiliates.                         *
 * All rights reserved.                                                        *
 *                                                                             *
 * This source code and the accompanying materials are made available under    *
 * the terms of the Apache License 2.0 which accompanies this distribution.    *
 ******************************************************************************/

/// @file cudaq_realtime_test_server.cpp
/// @brief Service half of the realtime two-process tests: dispatchers serving
///        the handlers built into this binary over any bridge provider, on
///        the host (HOST_CALL) or on the GPU (DEVICE_CALL), as a YAML config
///        describes them.
///
/// Also meant to be read.  This is the shortest complete path from "I have a
/// bridge provider" to "I am serving RPCs", so the numbered steps are the
/// reference: they are the whole API sequence, in order, across the functions
/// `main` calls -- create_bridge, create_dispatcher and launch_dispatcher per
/// dispatcher, then wait_for_shutdown and stop_dispatcher.  Copy them.
///
/// ONE SOURCE, ONE BINARY PER APPLICATION
///
/// Wiring a bridge to a dispatcher is an application's job, and each test
/// stands for an application with handlers of its own.  So this file is
/// built once per test, together with the host or device handler files that
/// test chose (cudaq_realtime_add_test_server in CMakeLists.txt), and the
/// wiring stays here, in one place.  A handler file registers its
/// function-table entry in handler_registry.h from a static initializer;
/// step [5] serves every entry registered, and the READY line names them.
///
/// Transport-agnostic by construction.  Every transport is reached through the
/// same bridge vtable (bridge_interface.h), and each provider owns its own
/// bring-up -- udp binds a socket in create(), cpu_roce does the full TCP
/// rendezvous plus QP/rkey swap across create()/connect() -- so there is no
/// per-transport code here.
///
/// USAGE: <test server> --config=FILE  (every key: test_server_config.cpp)
///
///     timeout: 60
///     dispatchers:
///       - transport: udp                      # provider name or .so path
///         path: host                          # host | device
///         dispatch: unified                   # ring | unified
///         bridges:
///           - args: ["--port=0", "--unified"] # the provider's, verbatim
///
/// - `dispatch:` wires this server only; the provider needs its own flag for
///   the same shape (`--unified` in its args).
/// - `path: device` runs the dispatch loop in a GPU kernel with DEVICE_CALL
///   handlers; only builds with the gpu_roce tooling have it.
/// - `custom_dispatch_kernel: NAME` (device, unified) runs this binary's own
///   dispatch kernel in place of the dispatcher's; see step [5k].
/// - READY is printed before cudaq_bridge_connect(): a rendezvous transport
///   blocks there until the caller, which waits for READY, dials in.
///   Dispatchers are launched in file order, so callers dial in that order.
///
/// Per dispatcher, on stdout (parsed by ServerProcess):
///   CUDAQ_REALTIME_SERVER_READY <provider key=value...> path= dispatch=
///       [custom_dispatch_kernel=] handlers= slots= slot_size= id=
///   CUDAQ_REALTIME_SERVER_PROCESSED count=<K> id=<id>  (after shutdown, once
///       the count is final)

#include "handlers/handler_registry.h"
#include "cudaq/realtime/daemon/bridge/bridge_interface.h"
#include "cudaq/realtime/daemon/dispatcher/cudaq_realtime.h"
#include "cudaq/realtime/testing/test_server.h"
#include "cudaq/realtime/testing/test_server_wiring.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#ifdef CUDAQ_REALTIME_TEST_SERVER_DEVICE_PATH
#include "driver_launch.h"
#include <cuda_runtime.h>
#endif

namespace {

using cudaq::realtime::testing::handler_registry;
using cudaq::realtime::testing::HandlerRegistry;
using cudaq::realtime::testing::handlers_field;

using cudaq::realtime::testing::Bridge;
using cudaq::realtime::testing::BridgeConfig;
using cudaq::realtime::testing::create_bridge;
using cudaq::realtime::testing::create_dispatcher;
using cudaq::realtime::testing::Dispatcher;
using cudaq::realtime::testing::DispatcherConfig;
using cudaq::realtime::testing::launch_dispatcher;
using cudaq::realtime::testing::load_server_config;
using cudaq::realtime::testing::ServerConfig;
using cudaq::realtime::testing::stop_dispatcher;
using cudaq::realtime::testing::wait_for_shutdown;

std::atomic<int> g_shutdown{0};
void on_signal(int) { g_shutdown.store(1, std::memory_order_release); }

bool starts_with(const std::string &s, const char *prefix) {
  const std::size_t n = std::strlen(prefix);
  return s.size() >= n && std::memcmp(s.data(), prefix, n) == 0;
}

void print_usage(const char *program) {
  std::cout
      << "Usage: " << program << " --config=FILE\n\n"
      << "Serves the handlers built into this binary over any bridge "
         "provider,\nwith the dispatchers and bridges FILE describes:\n\n"
      << "  timeout: 60                   # seconds, optional\n"
      << "  dispatchers:\n"
      << "    - id: d0                    # optional, default d<index>\n"
      << "      transport: udp            # libcudaq-realtime-bridge-<name>.so"
         " or a .so path\n"
      << "      path: host                # host | device, default host\n"
#ifndef CUDAQ_REALTIME_TEST_SERVER_DEVICE_PATH
      << "                                # (device: not built into this "
         "binary)\n"
#endif
      << "      dispatch: unified         # ring | unified, default ring;\n"
      << "                                # the bridge needs its own flag for"
         " the\n"
      << "                                # same shape (udp: --unified)\n"
      << "      custom_dispatch_kernel: NAME  # optional, device unified only\n"
      << "      handlers: [rpc_increment] # optional, default all registered\n"
      << "      bridges:                  # exactly one for now\n"
      << "        - args: [\"--port=0\", \"--unified\"]\n\n"
      << "A bridge's args are forwarded verbatim and never read here, e.g.\n"
      << "--port=N, --num-slots=N, --slot-size=N, --unified, --pinned-rings,\n"
      << "--device=NAME, --local-ip=ADDR, --qp_config=MODE, --peer-ip=ADDR,\n"
      << "--remote-qp=N, --num-pages=N, --page-size=N, --payload-size=N.\n";
}

// Ring geometry is queried from the provider rather than parsed here, so the
// dispatcher and the transport cannot disagree about slot count or stride.
bool parse_args(int argc, char **argv, ServerConfig &cfg, bool &help) {
  std::string config;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i] ? argv[i] : "";
    if (a == "--help" || a == "-h") {
      help = true;
      return false;
    }
    if (starts_with(a, "--config=") && config.empty())
      config = a.substr(9);
    else {
      std::cerr << "ERROR: unexpected argument '" << a
                << "'; the server takes --config=FILE only" << std::endl;
      return false;
    }
  }
  if (config.empty()) {
    std::cerr << "ERROR: no --config=FILE given" << std::endl;
    return false;
  }
  std::string error;
  if (!load_server_config(config, cfg, error)) {
    std::cerr << "ERROR: " << error << std::endl;
    return false;
  }
#ifndef CUDAQ_REALTIME_TEST_SERVER_DEVICE_PATH
  for (const DispatcherConfig &d : cfg.dispatchers)
    if (d.device) {
      std::cerr << "ERROR: dispatcher '" << d.id
                << "': path: device: this server was not built with device "
                   "support (it needs the gpu_roce tooling, "
                   "CUDAQ_REALTIME_ENABLE_HSB_TOOLS=ON)"
                << std::endl;
      return false;
    }
#endif
  return true;
}

// Resolve a `transport:` value to the provider library to dlopen: anything with
// a '/' is a caller-supplied path, a bare name maps to the shipped soname.
// Provider names are snake_case (udp, cpu_roce) while the sonames are
// hyphenated, so '_' maps to '-'; the literal spelling is probed too so an
// out-of-tree provider whose soname really contains an underscore resolves.
// The build directory is probed first so the tests run without an install.
std::string resolve_provider_lib(const std::string &transport) {
  if (transport.find('/') != std::string::npos)
    return transport;
  std::string hyphenated = transport;
  std::replace(hyphenated.begin(), hyphenated.end(), '_', '-');
  const std::string soname = "libcudaq-realtime-bridge-" + hyphenated + ".so";
#ifdef CUDAQ_REALTIME_BRIDGE_PROVIDER_DIR
  const std::string literal = "libcudaq-realtime-bridge-" + transport + ".so";
  for (const auto &name : {soname, literal}) {
    const std::string candidate =
        std::string(CUDAQ_REALTIME_BRIDGE_PROVIDER_DIR) + "/" + name;
    if (std::ifstream(candidate).good())
      return candidate;
  }
#endif
  return soname; // fall back to the dynamic loader's search path
}

// Every handler this binary registered (handler_registry.h), once per name.
std::vector<std::string> registered_handler_names() {
  std::vector<std::string> names;
  for (const auto &[key, registration] : handler_registry().handlers)
    if (std::find(names.begin(), names.end(), registration.name) == names.end())
      names.push_back(registration.name);
  return names;
}

#ifdef CUDAQ_REALTIME_TEST_SERVER_DEVICE_PATH
// What cudaq_dispatcher_start calls in place of launching its own kernel when
// `custom_dispatch_kernel:` is given: the application picks the grid and launch
// form, and launches through the driver API, the same on CUDA 12 and 13.
// `kernel` is the `custom_dispatch_kernel:` kernel [5k] looked up in this
// dispatcher's module and handed over with the launcher.
// single_thread_dispatcher works on one thread, so one block of one thread,
// where the block-partitioned increment handler does all of its bytes.  The
// arguments are the kernel's parameters, in order.  Launched on `stream`, which
// cudaq_dispatcher_stop waits on; a failure fails start().
cudaq_status_t launch_own_dispatcher(void *transport_ctx, size_t tx_stride_sz,
                                     cudaq_function_entry_t *function_table,
                                     size_t func_count,
                                     volatile int *shutdown_flag,
                                     std::uint64_t *stats,
                                     std::uint32_t /*threads_per_block*/,
                                     cudaStream_t stream, cudaKernel_t kernel) {
  void *args[] = {&transport_ctx,  &tx_stride_sz, &shutdown_flag,
                  &function_table, &func_count,   &stats};
  CUlaunchConfig launch{};
  launch.gridDimX = launch.gridDimY = launch.gridDimZ = 1;
  launch.blockDimX = launch.blockDimY = launch.blockDimZ = 1;
  launch.hStream = stream;
  return cudaq::realtime::testing::launch_kernel_ex(&launch, kernel, args);
}
#endif

} // namespace

int main(int argc, char **argv) {
  ServerConfig cfg;
  bool help = false;
  if (!parse_args(argc, argv, cfg, help)) {
    if (help) {
      print_usage(argv[0]);
      return 0;
    }
    return 1;
  }

  std::signal(SIGINT, on_signal);
  std::signal(SIGTERM, on_signal);
#ifdef CUDAQ_REALTIME_TEST_SERVER_DEVICE_PATH
  for (DispatcherConfig &d : cfg.dispatchers)
    if (!d.custom_dispatch_kernel.empty())
      d.custom_dispatch_launch = launch_own_dispatcher;
#endif

  std::vector<std::unique_ptr<Dispatcher>> dispatchers;
  for (const DispatcherConfig &d : cfg.dispatchers) {
    auto bridge = create_bridge(d, d.bridges.front());
    auto dispatcher = bridge ? create_dispatcher(d) : nullptr;
    if (!dispatcher ||
        !launch_dispatcher(d, std::move(bridge),
                           d.handlers.empty() ? registered_handler_names()
                                              : d.handlers,
                           *dispatcher))
      return 1;
    dispatchers.push_back(std::move(dispatcher));
  }
  wait_for_shutdown(cfg);
  for (auto &dispatcher : dispatchers)
    stop_dispatcher(*dispatcher);
  return 0;
}

cudaq::realtime::testing::Bridge::~Bridge() {
  if (bridge) {
    cudaq_bridge_disconnect(bridge);
    cudaq_bridge_destroy(bridge);
  }
}

cudaq::realtime::testing::Dispatcher::~Dispatcher() {
  if (dispatcher) {
    cudaq_dispatcher_stop(dispatcher);
    cudaq_dispatcher_destroy(dispatcher);
  }
  if (manager)
    cudaq_dispatch_manager_destroy(manager);
  bridge.reset();
#ifdef CUDAQ_REALTIME_TEST_SERVER_DEVICE_PATH
  if (d_entries)
    cudaFree(d_entries);
#endif
}

std::unique_ptr<Bridge>
cudaq::realtime::testing::create_bridge(const DispatcherConfig &cfg,
                                        const BridgeConfig &bridge_cfg) {
  auto ptr = std::make_unique<Bridge>();
  Bridge &bridge = *ptr;

  // [1] Load the provider and hand it its own command line -- its `args`,
  //     verbatim, and nothing of ours.  The provider reads them in create()
  //     only.
  const std::string library = resolve_provider_lib(cfg.transport);
  bridge.library = library;
  std::vector<std::string> args = bridge_cfg.args;
  std::vector<char *> argv;
  for (std::string &arg : args)
    argv.push_back(arg.data());
  argv.push_back(nullptr);
  if (cudaq_bridge_create_from_library(&bridge.bridge, library.c_str(),
                                       static_cast<int>(args.size()),
                                       argv.data()) != CUDAQ_OK) {
    std::cerr << "ERROR: cannot create a bridge from '" << library
              << "' (transport: " << cfg.transport << ")" << std::endl;
    return nullptr;
  }

  // [2] Take the dispatcher's ring geometry and the endpoint to publish from
  //     the provider.  Both are interface-version-2 queries; a provider
  //     without them cannot be served or advertised.
  if (cudaq_bridge_get_ring_geometry(bridge.bridge, &bridge.num_slots,
                                     &bridge.slot_size) != CUDAQ_OK ||
      bridge.num_slots == 0 || bridge.slot_size == 0) {
    std::cerr << "ERROR: provider '" << library
              << "' did not report a usable ring geometry" << std::endl;
    return nullptr;
  }
  if (cudaq_bridge_get_endpoint_info(bridge.bridge, bridge.endpoint,
                                     sizeof(bridge.endpoint)) != CUDAQ_OK) {
    std::cerr << "ERROR: provider '" << library
              << "' does not report endpoint info; the caller would have "
                 "nothing to dial"
              << std::endl;
    return nullptr;
  }
  return ptr;
}

std::unique_ptr<Dispatcher>
cudaq::realtime::testing::create_dispatcher(const DispatcherConfig &cfg) {
  auto ptr = std::make_unique<Dispatcher>();
  Dispatcher &dispatcher = *ptr;
  dispatcher.id = cfg.id;

  // [3] Dispatcher: the path, its handler mode, and the shape -- the one place
  //     it appears.  Geometry is left at 0 for the bridge to supply.
  if (cudaq_dispatch_manager_create(&dispatcher.manager) != CUDAQ_OK) {
    std::cerr << "ERROR: cudaq_dispatch_manager_create failed" << std::endl;
    return nullptr;
  }
  cudaq_dispatcher_config_t &dcfg = dispatcher.config;
  dcfg.kernel_type = cfg.unified ? CUDAQ_KERNEL_UNIFIED : CUDAQ_KERNEL_REGULAR;
  if (!cfg.device) {
    dcfg.dispatch_path = CUDAQ_DISPATCH_PATH_HOST;
    dcfg.dispatch_mode = CUDAQ_DISPATCH_HOST_CALL;
  } else {
    // [3d] DEVICE path, DEVICE_CALL mode.  Both dispatch kernels run one
    //      block of threads_per_block threads, which every DEVICE_CALL
    //      handler runs on.
    dcfg.dispatch_path = CUDAQ_DISPATCH_PATH_DEVICE;
    dcfg.dispatch_mode = CUDAQ_DISPATCH_DEVICE_CALL;
    dcfg.num_blocks = 1;
    dcfg.threads_per_block = 32;
  }
  if (cudaq_dispatcher_create(dispatcher.manager, &dcfg,
                              &dispatcher.dispatcher) != CUDAQ_OK) {
    std::cerr << "ERROR: cudaq_dispatcher_create failed" << std::endl;
    return nullptr;
  }
  return ptr;
}

bool cudaq::realtime::testing::launch_dispatcher(
    const DispatcherConfig &cfg, std::unique_ptr<Bridge> owned,
    const std::vector<std::string> &handler_names, Dispatcher &dispatcher) {
  dispatcher.bridge = std::move(owned);
  Bridge &bridge = *dispatcher.bridge;
  const char *path = cfg.device ? "device" : "host";
  const char *shape = cfg.unified ? "unified" : "ring";
  const std::string &library = bridge.library;
  const char *endpoint = bridge.endpoint;
  const std::uint32_t num_slots = bridge.num_slots,
                      slot_size = bridge.slot_size;
  const cudaq_dispatcher_config_t &dcfg = dispatcher.config;

  // [4] Wire the transport to the dispatcher.  The dispatcher asks the bridge
  //     for the data plane the shape needs -- a ring it polls, or the two hooks
  //     it drives itself -- and fails here if the provider serves the other.
  if (cudaq_dispatcher_set_bridge(dispatcher.dispatcher, bridge.bridge) !=
      CUDAQ_OK) {
    std::cerr << "ERROR: provider '" << library << "' cannot serve the "
              << shape << " shape (start it with matching options)"
              << std::endl;
    return false;
  }

  // [5] Function table: one entry per name in `handler_names`, from this
  //     binary's registry (handler_registry.h).  A name registered only for
  //     the other mode means the wrong path.  Device entries are resolved
  //     against the dispatcher's module and copied to device memory.
  const HandlerRegistry &registry = handler_registry();
  for (const std::string &problem : registry.errors)
    std::cerr << "ERROR: " << problem << std::endl;
  if (!registry.errors.empty())
    return false;
  const cudaq_dispatch_mode_t mode = dcfg.dispatch_mode;
  std::vector<cudaq_function_entry_t> &entries = dispatcher.entries;
  const cudaq_dispatch_mode_t other_mode = mode == CUDAQ_DISPATCH_HOST_CALL
                                               ? CUDAQ_DISPATCH_DEVICE_CALL
                                               : CUDAQ_DISPATCH_HOST_CALL;
  for (const std::string &name : handler_names) {
    const std::uint32_t function_id = fnv1a_hash(name.c_str());
    const auto found = registry.handlers.find(
        HandlerKey{function_id, static_cast<std::uint8_t>(mode)});
    if (found == registry.handlers.end()) {
      if (registry.handlers.count(
              HandlerKey{function_id, static_cast<std::uint8_t>(other_mode)}))
        std::cerr << "ERROR: handler '" << name << "' is built for "
                  << (other_mode == CUDAQ_DISPATCH_HOST_CALL ? "HOST_CALL"
                                                             : "DEVICE_CALL")
                  << "; dispatcher '" << cfg.id << "' runs path: " << path
                  << std::endl;
      else
        std::cerr << "ERROR: no handler '" << name
                  << "' is registered in this server" << std::endl;
      return false;
    }
    const HandlerRegistration &registration = found->second;
    cudaq_function_entry_t entry = registration.entry;
    if (registration.resolve &&
        registration.resolve(entry, dispatcher.dispatcher, dcfg.kernel_type) !=
            CUDAQ_OK) {
      std::cerr << "ERROR: cannot resolve handler '" << registration.name
                << "' for the " << shape << " shape" << std::endl;
      return false;
    }
    entries.push_back(entry);
  }
  if (entries.empty()) {
    std::cerr << "ERROR: no handler registered; build the server with the "
                 "handlers the test uses"
              << std::endl;
    return false;
  }
  cudaq_function_table_t table{};
  table.entries = entries.data();
  table.count = static_cast<std::uint32_t>(entries.size());
#ifdef CUDAQ_REALTIME_TEST_SERVER_DEVICE_PATH
  if (cfg.device) {
    // [5d] The same entries, copied to a device table.
    const std::size_t bytes = entries.size() * sizeof(cudaq_function_entry_t);
    if (cudaMalloc(&dispatcher.d_entries, bytes) != cudaSuccess ||
        cudaMemcpy(dispatcher.d_entries, entries.data(), bytes,
                   cudaMemcpyHostToDevice) != cudaSuccess) {
      std::cerr << "ERROR: cannot build the device function table" << std::endl;
      return false;
    }
    table.entries = dispatcher.d_entries;
  }
#endif
  if (cudaq_dispatcher_set_function_table(dispatcher.dispatcher, &table) !=
      CUDAQ_OK) {
    std::cerr << "ERROR: cudaq_dispatcher_set_function_table failed"
              << std::endl;
    return false;
  }

#ifdef CUDAQ_REALTIME_TEST_SERVER_DEVICE_PATH
  // [5k] `custom_dispatch_kernel:` only: this binary's own dispatch kernel in
  //      place of the dispatcher's.  The handler lookups in [5] linked the
  //      module from this binary's device code, which holds the kernel too
  //      (embedded by the build), so the kernel is looked up the same way.  The
  //      launcher takes the kernel, which the dispatcher hands back to it.
  cudaKernel_t own_kernel = nullptr;
  if (!cfg.custom_dispatch_kernel.empty() &&
      (!cfg.custom_dispatch_launch ||
       cudaq_dispatcher_get_device_kernel(dispatcher.dispatcher,
                                          cfg.custom_dispatch_kernel.c_str(),
                                          &own_kernel) != CUDAQ_OK ||
       cudaq_dispatcher_set_unified_launch(dispatcher.dispatcher,
                                           cfg.custom_dispatch_launch,
                                           own_kernel) != CUDAQ_OK)) {
    std::cerr << "ERROR: cannot run dispatch kernel '"
              << cfg.custom_dispatch_kernel << "'"
              << (cfg.custom_dispatch_launch ? "" : " (no launcher set)")
              << std::endl;
    return false;
  }
#endif

  // [6] Start polling.  A HOST_CALL-only table needs no graph engine and
  //     therefore no GPU.  On either path the dispatcher owns the shutdown
  //     flag its loop polls and the counter it adds processed requests to.
  if (cudaq_dispatcher_start(dispatcher.dispatcher) != CUDAQ_OK) {
    std::cerr << "ERROR: cudaq_dispatcher_start failed" << std::endl;
    return false;
  }

  // [7] Announce BEFORE connecting: see the ORDERING RULE at the top.  The
  //     endpoint string is the provider's own key=value description, passed
  //     through so the harness needs no per-transport parsing.  std::endl
  //     flushes, which matters because stdout is a pipe here.
  std::cout << "CUDAQ_REALTIME_SERVER_READY " << endpoint << " path=" << path
            << " dispatch=" << shape;
  if (!cfg.custom_dispatch_kernel.empty())
    std::cout << " custom_dispatch_kernel=" << cfg.custom_dispatch_kernel;
  std::cout << " handlers=" << handlers_field(handler_names)
            << " slots=" << num_slots << " slot_size=" << slot_size
            << " id=" << cfg.id << std::endl;

  // [8] Connect: a no-op for connectionless transports, a blocking wait for
  //     the caller on a rendezvous transport.
  if (cudaq_bridge_connect(bridge.bridge) != CUDAQ_OK) {
    std::cerr << "ERROR: cudaq_bridge_connect failed" << std::endl;
    return false;
  }

  // [9] Hand the provider its go-ahead, last, once the dispatcher is already
  //     polling.  Unconditional: a transport with nothing to start under this
  //     shape (udp under unified, whose loop is ours) does nothing here,
  //     which is its business rather than ours to predict.
  if (cudaq_bridge_launch(bridge.bridge) != CUDAQ_OK) {
    std::cerr << "ERROR: cudaq_bridge_launch failed" << std::endl;
    return false;
  }
  return true;
}

void cudaq::realtime::testing::wait_for_shutdown(const ServerConfig &cfg) {
  // [10] Serve until SIGTERM/SIGINT or the timeout backstop.
  const auto started = std::chrono::steady_clock::now();
  while (g_shutdown.load(std::memory_order_acquire) == 0) {
    const auto elapsed = std::chrono::duration_cast<std::chrono::seconds>(
                             std::chrono::steady_clock::now() - started)
                             .count();
    if (elapsed >= cfg.timeout_sec) {
      std::cerr << "timeout reached (" << cfg.timeout_sec << "s)" << std::endl;
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  }
}

std::uint64_t
cudaq::realtime::testing::stop_dispatcher(Dispatcher &dispatcher) {
  // [11] Stop the dispatch loop, then report the count it accumulated (only
  //      final once the loop has exited).  The destructors unwind the rest.
  cudaq_dispatcher_stop(dispatcher.dispatcher);
  std::uint64_t processed = 0;
  cudaq_dispatcher_get_processed(dispatcher.dispatcher, &processed);
  std::cout << "CUDAQ_REALTIME_SERVER_PROCESSED count=" << processed
            << " id=" << dispatcher.id << std::endl;
  return processed;
}
