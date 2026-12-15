// Copyright (c) Sleipnir contributors

#include "clock_simulation.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <random>
#include <ratio>
#include <span>
#include <vector>

#include <sleipnir/optimization/solver/exit_status.hpp>

#include "timebase_estimator.hpp"

std::chrono::nanoseconds SimulatedClock::local_time(
    std::chrono::nanoseconds time) const {
  // Local time is the integral of 1 + 1e-6 (d + A sin(2πt/P + φ))
  std::chrono::duration<double> t = time;
  std::chrono::duration<double> period = drift_period;
  double angle = 2.0 * std::numbers::pi * (t / period) + drift_phase;
  auto drift_integral =
      drift * t + drift_amplitude * period / (2.0 * std::numbers::pi) *
                      (std::cos(drift_phase) - std::cos(angle));
  return std::chrono::round<std::chrono::nanoseconds>(t + offset +
                                                      1e-6 * drift_integral);
}

namespace {

/// Random number generator with the same output on every platform, unlike the
/// standard library's distributions.
class Random {
 public:
  explicit Random(uint64_t seed) : m_engine{seed} {}

  /// Returns a uniformly distributed number in [0, 1).
  double uniform() { return static_cast<double>(m_engine() >> 11) * 0x1p-53; }

  /// Returns a uniformly distributed number in [min, max).
  double uniform(double min, double max) {
    return min + (max - min) * uniform();
  }

  /// Returns an exponentially distributed number with unit mean.
  double exponential() { return -std::log1p(-uniform()); }

 private:
  std::mt19937_64 m_engine;
};

}  // namespace

std::vector<SimulatedMessage> simulate_messages(
    std::span<const SimulatedClock> clocks,
    std::span<const SimulatedStream> streams, const SimulatedLatency& latency,
    std::chrono::nanoseconds duration, uint64_t seed) {
  Random random{seed};
  std::vector<SimulatedMessage> messages;

  for (const auto& stream : streams) {
    int count = static_cast<int>(
        std::chrono::duration<double>{duration}.count() * stream.rate);
    double phase = random.uniform();

    // Send at the stream's rate with scheduling jitter
    std::vector<std::chrono::nanoseconds> send_times;
    for (int k = 0; k < count; ++k) {
      send_times.emplace_back(std::chrono::round<std::chrono::nanoseconds>(
          std::chrono::duration<double>{
              (k + phase + random.uniform(-0.2, 0.2)) / stream.rate}));
    }
    std::ranges::sort(send_times);

    for (auto send_time : send_times) {
      std::chrono::nanoseconds message_latency =
          stream.min_latency + std::chrono::round<std::chrono::nanoseconds>(
                                   latency.tail_mean * random.exponential());
      if (random.uniform() < latency.spike_probability) {
        message_latency += std::chrono::round<std::chrono::nanoseconds>(
            latency.spike_min +
            (latency.spike_max - latency.spike_min) * random.uniform());
      }
      auto arrival_time = send_time + message_latency;

      messages.push_back(
          {.arrival_time = arrival_time,
           .source = stream.source,
           .destination = stream.destination,
           .send_time = clocks[stream.source].local_time(send_time),
           .receive_time =
               clocks[stream.destination].local_time(arrival_time)});
    }
  }

  std::ranges::sort(messages, {}, &SimulatedMessage::arrival_time);
  return messages;
}

TimebaseEstimatorRun run_timebase_estimator(
    TimebaseEstimator& estimator, std::span<const SimulatedClock> clocks,
    std::span<const SimulatedMessage> messages,
    std::chrono::nanoseconds duration, std::chrono::nanoseconds update_period,
    std::chrono::nanoseconds warmup) {
  int num_nodes = static_cast<int>(clocks.size());

  TimebaseEstimatorRun run;
  run.errors.resize(num_nodes);
  // Sum of each node's squared errors in ns²
  std::vector<double> squared_error_sums(num_nodes, 0.0);
  int samples = 0;

  size_t next_message = 0;
  int num_updates = static_cast<int>(duration / update_period);
  for (int update = 1; update <= num_updates; ++update) {
    auto time = update * update_period;

    while (next_message < messages.size() &&
           messages[next_message].arrival_time <= time) {
      const auto& message = messages[next_message];
      estimator.add_message(message.source, message.destination,
                            message.send_time, message.receive_time);
      ++next_message;
    }

    ++run.updates;
    if (estimator.update(clocks[0].local_time(time)) !=
        slp::ExitStatus::SUCCESS) {
      ++run.failures;
    }

    if (time < warmup) {
      continue;
    }

    ++samples;
    for (int node = 0; node < num_nodes; ++node) {
      auto error = estimator.to_reference(node, clocks[node].local_time(time)) -
                   clocks[0].local_time(time);
      auto& stats = run.errors[node];
      stats.mean += error;
      squared_error_sums[node] +=
          static_cast<double>(error.count()) * error.count();
      stats.max = std::max(stats.max, std::chrono::abs(error));
    }
  }

  for (int node = 0; node < num_nodes; ++node) {
    auto& stats = run.errors[node];
    stats.mean /= samples;
    stats.rms = std::chrono::round<std::chrono::nanoseconds>(
        std::chrono::duration<double, std::nano>{
            std::sqrt(squared_error_sums[node] / samples)});
  }

  // The drift of node 0's clock relative to node i's clock at the last update
  // is dτ₀/dtᵢ − 1 = (1 + 1e-6 d₀(t))/(1 + 1e-6 dᵢ(t)) − 1
  std::chrono::duration<double> end_time = num_updates * update_period;
  auto clock_drift = [&](int node) {
    const auto& clock = clocks[node];
    return clock.drift + clock.drift_amplitude *
                             std::sin(2.0 * std::numbers::pi *
                                          (end_time / clock.drift_period) +
                                      clock.drift_phase);
  };
  for (int node = 0; node < num_nodes; ++node) {
    run.final_drifts.emplace_back(estimator.drift(node));
    run.true_final_drifts.emplace_back(
        1e6 *
        ((1.0 + 1e-6 * clock_drift(0)) / (1.0 + 1e-6 * clock_drift(node)) -
         1.0));
  }

  return run;
}
