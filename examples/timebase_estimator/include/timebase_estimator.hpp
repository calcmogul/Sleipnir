// Copyright (c) Sleipnir contributors

#pragma once

#include <chrono>
#include <deque>
#include <span>
#include <utility>
#include <vector>

#include <sleipnir/autodiff/matrix.hpp>
#include <sleipnir/optimization/problem.hpp>
#include <sleipnir/optimization/solver/exit_status.hpp>

/// A network link between two nodes.
struct Link {
  /// The first node.
  int a;

  /// The second node.
  int b;

  /// The number of most recent a → b messages to estimate from.
  int a_to_b_capacity;

  /// The number of most recent b → a messages to estimate from.
  int b_to_a_capacity;

  /// The expected minimum one-way latency.
  std::chrono::microseconds nominal_min_latency;
};

/// TimebaseEstimator tuning.
struct TimebaseEstimatorConfig {
  /// Mean latency above the link's minimum latency.
  std::chrono::microseconds latency_tail_mean{150};

  /// Standard deviation of the offset change between updates.
  std::chrono::microseconds offset_stddev{50};

  /// Standard deviation of the drift change between updates in ppm.
  double drift_stddev = 5.0;

  /// Standard deviation of the minimum latency around its nominal value.
  std::chrono::microseconds min_latency_stddev{100};

  /// Maximum drift between any node's clock and node 0's clock in ppm.
  double max_drift = 500.0;
};

/// This class estimates the map from each node's local clock to node 0's clock
/// from timestamped network messages between nodes.
///
/// A message sent at local time s on its source and received at local time r on
/// its destination took at least the link's minimum latency to arrive, so once
/// both times are mapped onto node 0's clock, their difference bounds the
/// clock offset between the two nodes. Every update finds each node's offset
/// and drift relative to node 0 over a sliding window of recent messages, along
/// with each link's minimum latency.
///
/// Links with traffic in both directions determine the offset under the
/// assumption that both directions have the same minimum latency. Links with
/// traffic in one direction can't distinguish offset from latency, so they rely
/// on Link::nominal_min_latency, and its error becomes offset error.
class TimebaseEstimator {
 public:
  /// Constructs a TimebaseEstimator.
  ///
  /// @param num_nodes The number of nodes, including node 0.
  /// @param links The network links between nodes. Every node must be
  ///     connected to node 0 through links.
  /// @param config The estimator tuning.
  TimebaseEstimator(int num_nodes, std::span<const Link> links,
                    const TimebaseEstimatorConfig& config = {});

  /// Records a message.
  ///
  /// @param source The node that sent the message.
  /// @param destination The node that received the message.
  /// @param send_time The send time on the source's clock.
  /// @param receive_time The receive time on the destination's clock.
  /// @throws std::invalid_argument if no link connects source and destination.
  void add_message(int source, int destination,
                   std::chrono::nanoseconds send_time,
                   std::chrono::nanoseconds receive_time);

  /// Updates the estimate from the recorded messages.
  ///
  /// @param reference_time The current time on node 0's clock.
  /// @return The solver's exit status.
  slp::ExitStatus update(std::chrono::nanoseconds reference_time);

  /// Returns true if node has been connected to node 0 by messages.
  ///
  /// @param node The node.
  bool is_initialized(int node) const { return m_initialized[node]; }

  /// Maps a time on a node's clock onto node 0's clock.
  ///
  /// @param node The node.
  /// @param local_time The time on the node's clock.
  /// @return The time on node 0's clock.
  std::chrono::nanoseconds to_reference(
      int node, std::chrono::nanoseconds local_time) const;

  /// Returns the drift of node 0's clock relative to a node's clock in ppm.
  ///
  /// @param node The node.
  double drift(int node) const { return m_drift[node]; }

  /// Returns the estimated minimum latency of a link.
  ///
  /// @param link The index of the link in the constructor's list of links.
  std::chrono::nanoseconds min_latency(int link) const {
    return m_min_latency[link];
  }

 private:
  // Per-message parameters for one direction of a link
  struct MessageSlots {
    int source;
    int destination;
    int link;
    std::deque<std::pair<std::chrono::nanoseconds, std::chrono::nanoseconds>>
        messages;
    int capacity;

    // 1e6 (r + θ̄_destination − s − θ̄_source) in µs
    slp::RealMatrix<double> offset;

    // s − source anchor in seconds
    slp::RealMatrix<double> send_time;

    // r − destination anchor in seconds
    slp::RealMatrix<double> receive_time;

    // 1 for a slot holding a message, 0 for an empty slot
    slp::RealMatrix<double> weight;
  };

  slp::Problem<double> m_problem;

  // Offset correction at each node's anchor in µs (node 0 excluded)
  slp::RealMatrix<double> m_offset_correction_var;

  // Drift in ppm (node 0 excluded)
  slp::RealMatrix<double> m_drift_var;

  // Previous update's drift in ppm (node 0 excluded)
  slp::RealMatrix<double> m_prev_drift;

  // Minimum latency of each link in µs
  slp::RealMatrix<double> m_min_latency_var;

  std::vector<MessageSlots> m_slots;

  // Coarse offset from local time to node 0's time
  std::vector<std::chrono::nanoseconds> m_coarse_offset;

  // Local time each node's offset correction applies at
  std::vector<std::chrono::nanoseconds> m_anchor;

  std::vector<bool> m_initialized;

  // Estimates from the last update, indexed by node or link
  std::vector<std::chrono::nanoseconds> m_offset_correction;
  std::vector<double> m_drift;
  std::vector<std::chrono::nanoseconds> m_min_latency;
};
