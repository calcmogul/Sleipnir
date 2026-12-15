// Copyright (c) Sleipnir contributors

#ifndef RUNNING_TESTS

#include <array>
#include <chrono>
#include <print>
#include <ratio>

#include "clock_simulation.hpp"
#include "timebase_estimator.hpp"

int main() {
  using namespace std::chrono_literals;
  using Microseconds = std::chrono::duration<double, std::micro>;

  // Node 0 is the main controller, nodes 1 and 2 are coprocessors, and node 3
  // is a camera that only streams to node 1
  constexpr std::array clocks{
      SimulatedClock{0ms, 0.0, 2.0, 60s, 0.0},
      SimulatedClock{-412'700ms, 35.0, 8.0, 40s, 0.3},
      SimulatedClock{1'234'500ms, -48.0, 12.0, 55s, 1.7},
      SimulatedClock{77'100ms, 20.0, 15.0, 30s, 4.0},
  };
  constexpr std::array streams{
      SimulatedStream{0, 1, 100.0, 40us}, SimulatedStream{1, 0, 100.0, 40us},
      SimulatedStream{0, 2, 50.0, 60us},  SimulatedStream{2, 0, 50.0, 60us},
      SimulatedStream{1, 2, 20.0, 90us},  SimulatedStream{2, 1, 20.0, 90us},
      SimulatedStream{3, 1, 60.0, 30us},
  };
  constexpr auto duration = 10s;
  auto messages = simulate_messages(clocks, streams, {}, duration, 1);

  // Each link keeps about one second of messages in each direction. The
  // camera's minimum latency is a guess, since one-way traffic can't
  // distinguish it from the clock offset.
  constexpr std::array links{
      Link{0, 1, 100, 100, 50us},
      Link{0, 2, 50, 50, 50us},
      Link{1, 2, 20, 20, 50us},
      Link{3, 1, 60, 0, 50us},
  };
  TimebaseEstimator estimator{static_cast<int>(clocks.size()), links};

  auto run =
      run_timebase_estimator(estimator, clocks, messages, duration, 20ms, 2s);

  std::println("{} updates, {} solver failures", run.updates, run.failures);
  std::println("Error mapping each node's time onto node 0's clock:");
  for (int node = 1; node < static_cast<int>(clocks.size()); ++node) {
    const auto& error = run.errors[node];
    std::println("  node {}: mean {:.1f} µs, RMS {:.1f} µs, max {:.1f} µs",
                 node, Microseconds{error.mean}.count(),
                 Microseconds{error.rms}.count(),
                 Microseconds{error.max}.count());
  }
  std::println("Final drift of node 0's clock relative to each node's clock:");
  for (int node = 1; node < static_cast<int>(clocks.size()); ++node) {
    std::println("  node {}: {:.1f} ppm (true {:.1f} ppm)", node,
                 run.final_drifts[node], run.true_final_drifts[node]);
  }
  std::println("Minimum latency of each link:");
  for (int link = 0; link < static_cast<int>(links.size()); ++link) {
    std::println("  {} ↔ {}: {:.1f} µs", links[link].a, links[link].b,
                 Microseconds{estimator.min_latency(link)}.count());
  }
}

#endif
