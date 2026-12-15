// Copyright (c) Sleipnir contributors

#pragma once

#include <chrono>
#include <cstdint>
#include <span>
#include <vector>

#include "timebase_estimator.hpp"

/// A simulated free-running clock.
struct SimulatedClock {
  /// The local time at true time zero.
  std::chrono::nanoseconds offset;

  /// The mean drift relative to true time in ppm.
  double drift;

  /// The amplitude of the sinusoidal drift variation (e.g., from temperature)
  /// in ppm.
  double drift_amplitude;

  /// The period of the sinusoidal drift variation.
  std::chrono::nanoseconds drift_period;

  /// The phase of the sinusoidal drift variation in radians.
  double drift_phase;

  /// Returns the local time at a true time.
  ///
  /// @param time The true time.
  std::chrono::nanoseconds local_time(std::chrono::nanoseconds time) const;
};

/// A simulated one-way message stream between two nodes.
struct SimulatedStream {
  /// The node that sends the messages.
  int source;

  /// The node that receives the messages.
  int destination;

  /// The send rate in Hz.
  double rate;

  /// The true minimum latency.
  std::chrono::microseconds min_latency;
};

/// A simulated message.
struct SimulatedMessage {
  /// The true time the message arrived.
  std::chrono::nanoseconds arrival_time;

  /// The node that sent the message.
  int source;

  /// The node that received the message.
  int destination;

  /// The send time on the source's clock.
  std::chrono::nanoseconds send_time;

  /// The receive time on the destination's clock.
  std::chrono::nanoseconds receive_time;
};

/// Simulated network latency above each stream's minimum latency.
struct SimulatedLatency {
  /// The mean of the exponentially distributed latency.
  std::chrono::microseconds tail_mean{150};

  /// The probability of a latency spike.
  double spike_probability = 0.02;

  /// The minimum extra latency of a spike.
  std::chrono::microseconds spike_min{1000};

  /// The maximum extra latency of a spike.
  std::chrono::microseconds spike_max{10000};
};

/// Returns the messages sent by the streams over the duration, sorted by
/// arrival time.
///
/// @param clocks The node clocks.
/// @param streams The message streams.
/// @param latency The latency distribution.
/// @param duration The duration.
/// @param seed The random number generator seed.
std::vector<SimulatedMessage> simulate_messages(
    std::span<const SimulatedClock> clocks,
    std::span<const SimulatedStream> streams, const SimulatedLatency& latency,
    std::chrono::nanoseconds duration, uint64_t seed);

/// Error statistics of a node's mapping onto node 0's clock.
struct TimebaseError {
  /// The mean error.
  std::chrono::nanoseconds mean{0};

  /// The root mean square error.
  std::chrono::nanoseconds rms{0};

  /// The maximum absolute error.
  std::chrono::nanoseconds max{0};
};

/// The result of running a TimebaseEstimator on simulated messages.
struct TimebaseEstimatorRun {
  /// The error of each node's mapping onto node 0's clock, evaluated at the
  /// node's current time after every update past the warmup.
  std::vector<TimebaseError> errors;

  /// The estimated drift of node 0's clock relative to each node's clock at the
  /// end in ppm.
  std::vector<double> final_drifts;

  /// The true drift of node 0's clock relative to each node's clock at the end
  /// in ppm.
  std::vector<double> true_final_drifts;

  /// The number of updates.
  int updates = 0;

  /// The number of updates where the solver failed.
  int failures = 0;
};

/// Feeds simulated messages to a TimebaseEstimator as they arrive and updates
/// it at a fixed period.
///
/// @param estimator The estimator.
/// @param clocks The node clocks.
/// @param messages The messages, sorted by arrival time.
/// @param duration The duration.
/// @param update_period The time between updates.
/// @param warmup The time before errors are recorded.
TimebaseEstimatorRun run_timebase_estimator(
    TimebaseEstimator& estimator, std::span<const SimulatedClock> clocks,
    std::span<const SimulatedMessage> messages,
    std::chrono::nanoseconds duration, std::chrono::nanoseconds update_period,
    std::chrono::nanoseconds warmup);
