// Copyright (c) Sleipnir contributors

#include "timebase_estimator.hpp"

#include <array>
#include <chrono>
#include <stdexcept>

#include <catch2/catch_message.hpp>
#include <catch2/catch_test_macros.hpp>

#include "clock_simulation.hpp"

using namespace std::chrono_literals;

namespace {

constexpr std::array clocks{
    SimulatedClock{0ms, 0.0, 2.0, 60s, 0.0},
    SimulatedClock{-412'700ms, 35.0, 8.0, 40s, 0.3},
    SimulatedClock{1'234'500ms, -48.0, 12.0, 55s, 1.7},
};
constexpr auto duration = 10s;
constexpr auto update_period = 20ms;
constexpr auto warmup = 2s;

}  // namespace

TEST_CASE("TimebaseEstimator - Two-way links", "[TimebaseEstimator]") {
  constexpr std::array streams{
      SimulatedStream{0, 1, 100.0, 40us}, SimulatedStream{1, 0, 100.0, 40us},
      SimulatedStream{0, 2, 50.0, 60us},  SimulatedStream{2, 0, 50.0, 60us},
      SimulatedStream{1, 2, 20.0, 90us},  SimulatedStream{2, 1, 20.0, 90us},
  };
  auto messages = simulate_messages(clocks, streams, {}, duration, 1);

  constexpr std::array links{
      Link{0, 1, 100, 100, 50us},
      Link{0, 2, 50, 50, 50us},
      Link{1, 2, 20, 20, 50us},
  };
  TimebaseEstimator estimator{static_cast<int>(clocks.size()), links};

  auto run = run_timebase_estimator(estimator, clocks, messages, duration,
                                    update_period, warmup);

  CHECK(run.failures == 0);
  for (int node = 1; node < static_cast<int>(clocks.size()); ++node) {
    INFO("node " << node);
    CHECK(run.errors[node].rms < 10us);
    CHECK(run.errors[node].max < 40us);
  }
  for (int link = 0; link < static_cast<int>(links.size()); ++link) {
    INFO("link " << link);
    CHECK(estimator.min_latency(link) > streams[2 * link].min_latency - 5us);
    CHECK(estimator.min_latency(link) < streams[2 * link].min_latency + 15us);
  }
}

TEST_CASE("TimebaseEstimator - One-way link", "[TimebaseEstimator]") {
  constexpr std::array streams{
      SimulatedStream{0, 1, 100.0, 40us},
      SimulatedStream{1, 0, 100.0, 40us},
      SimulatedStream{2, 1, 60.0, 30us},
  };
  auto messages = simulate_messages(clocks, streams, {}, duration, 2);

  // Node 2's offset relies on the nominal minimum latency, so its error is
  // the nominal minimum latency's error plus the estimation error
  constexpr auto latency_error = 20us;
  constexpr std::array links{
      Link{0, 1, 100, 100, 50us},
      Link{2, 1, 60, 0, streams[2].min_latency + latency_error},
  };
  TimebaseEstimator estimator{static_cast<int>(clocks.size()), links};

  auto run = run_timebase_estimator(estimator, clocks, messages, duration,
                                    update_period, warmup);

  CHECK(run.failures == 0);
  CHECK(run.errors[1].rms < 10us);
  CHECK(run.errors[2].mean < -latency_error + 10us);
  CHECK(run.errors[2].mean > -latency_error - 10us);
}

TEST_CASE("TimebaseEstimator - Latency spikes", "[TimebaseEstimator]") {
  constexpr std::array streams{
      SimulatedStream{0, 1, 100.0, 40us},
      SimulatedStream{1, 0, 100.0, 40us},
      SimulatedStream{0, 2, 50.0, 60us},
      SimulatedStream{2, 0, 50.0, 60us},
  };
  auto messages = simulate_messages(
      clocks, streams, {.tail_mean = 150us, .spike_probability = 0.3}, duration,
      3);

  constexpr std::array links{
      Link{0, 1, 100, 100, 50us},
      Link{0, 2, 50, 50, 50us},
  };
  TimebaseEstimator estimator{static_cast<int>(clocks.size()), links};

  auto run = run_timebase_estimator(estimator, clocks, messages, duration,
                                    update_period, warmup);

  CHECK(run.failures == 0);
  for (int node = 1; node < static_cast<int>(clocks.size()); ++node) {
    INFO("node " << node);
    CHECK(run.errors[node].rms < 15us);
    CHECK(run.errors[node].max < 60us);
  }
}

TEST_CASE("TimebaseEstimator - Message without link", "[TimebaseEstimator]") {
  constexpr std::array links{Link{0, 1, 10, 0, 50us}};
  TimebaseEstimator estimator{2, links};

  CHECK_THROWS_AS(estimator.add_message(1, 0, 0ns, 0ns), std::invalid_argument);
}
