// Copyright (c) Sleipnir contributors

#include "timebase_estimator.hpp"

#include <chrono>
#include <initializer_list>
#include <ratio>
#include <span>
#include <stdexcept>
#include <tuple>

#include <sleipnir/autodiff/real.hpp>
#include <sleipnir/optimization/solver/exit_status.hpp>

namespace {

// The solver's unit of time
using Microseconds = std::chrono::duration<double, std::micro>;

}  // namespace

TimebaseEstimator::TimebaseEstimator(int num_nodes, std::span<const Link> links,
                                     const TimebaseEstimatorConfig& config)
    : m_offset_correction_var{m_problem.real_decision_variable(num_nodes - 1)},
      m_drift_var{m_problem.real_decision_variable(num_nodes - 1)},
      m_prev_drift{m_problem.real_parameter(num_nodes - 1)},
      m_min_latency_var{
          m_problem.real_decision_variable(static_cast<int>(links.size()))},
      m_coarse_offset(num_nodes),
      m_anchor(num_nodes),
      m_initialized(num_nodes, false),
      m_offset_correction(num_nodes),
      m_drift(num_nodes, 0.0),
      m_min_latency(links.size()) {
  m_initialized[0] = true;

  // Maps node's local time t to node 0's clock, relative to the coarse offset,
  // in µs:
  //
  //   1e6 (τ₀(t) − t − θ̄) = δθ + ω (t − c)
  //
  // where δθ is the offset correction, ω is the drift, and c is the anchor.
  // Node 0 is the reference, so its correction is zero.
  auto correction = [&](int node, const slp::Real<double>& time_from_anchor) {
    if (node == 0) {
      return slp::Real<double>{0.0};
    }
    return m_offset_correction_var[node - 1] +
           m_drift_var[node - 1] * time_from_anchor;
  };

  slp::Real J = 0.0;

  for (int link = 0; link < static_cast<int>(links.size()); ++link) {
    const auto& [a, b, a_to_b_capacity, b_to_a_capacity, nominal_min_latency] =
        links[link];

    for (auto [source, destination, capacity] :
         {std::tuple{a, b, a_to_b_capacity},
          std::tuple{b, a, b_to_a_capacity}}) {
      if (capacity == 0) {
        continue;
      }

      auto& slots = m_slots.emplace_back(
          MessageSlots{.source = source,
                       .destination = destination,
                       .link = link,
                       .messages = {},
                       .capacity = capacity,
                       .offset = m_problem.real_parameter(capacity),
                       .send_time = m_problem.real_parameter(capacity),
                       .receive_time = m_problem.real_parameter(capacity),
                       .weight = m_problem.real_parameter(capacity)});

      for (int k = 0; k < capacity; ++k) {
        // The latency beyond the link's minimum latency, which is the receive
        // time minus the send time on node 0's clock minus the minimum latency
        auto excess_latency =
            slots.offset[k] + correction(destination, slots.receive_time[k]) -
            correction(source, slots.send_time[k]) - m_min_latency_var[link];
        m_problem.subject_to(excess_latency >= 0.0);

        // Negative log-likelihood of exponentially distributed excess latency
        J += slots.weight[k] * excess_latency /
             Microseconds{config.latency_tail_mean}.count();
      }
    }

    // Prior on the minimum latency
    double nominal = Microseconds{nominal_min_latency}.count();
    double min_latency_stddev = Microseconds{config.min_latency_stddev}.count();
    auto latency_error = m_min_latency_var[link] - nominal;
    J += latency_error * latency_error /
         (min_latency_stddev * min_latency_stddev);
    m_problem.subject_to(m_min_latency_var[link] >= 0.0);
    m_min_latency_var[link].set_value(nominal);
  }

  // Arrival cost on the change since the previous update. Each update moves
  // the offset correction into the coarse offset, so the predicted correction
  // is zero.
  double offset_stddev = Microseconds{config.offset_stddev}.count();
  for (int i = 0; i < num_nodes - 1; ++i) {
    J += m_offset_correction_var[i] * m_offset_correction_var[i] /
         (offset_stddev * offset_stddev);

    auto drift_change = m_drift_var[i] - m_prev_drift[i];
    J += drift_change * drift_change /
         (config.drift_stddev * config.drift_stddev);

    m_problem.subject_to(-config.max_drift <= m_drift_var[i]);
    m_problem.subject_to(m_drift_var[i] <= config.max_drift);
  }

  m_problem.minimize(J);

  for (int link = 0; link < static_cast<int>(links.size()); ++link) {
    m_min_latency[link] = links[link].nominal_min_latency;
  }
}

void TimebaseEstimator::add_message(int source, int destination,
                                    std::chrono::nanoseconds send_time,
                                    std::chrono::nanoseconds receive_time) {
  for (auto& slots : m_slots) {
    if (slots.source != source || slots.destination != destination) {
      continue;
    }

    // The first message between a connected node and an unconnected node sets
    // the unconnected node's coarse offset as if the message had no latency
    if (m_initialized[source] && !m_initialized[destination]) {
      m_coarse_offset[destination] =
          (send_time - receive_time) + m_coarse_offset[source];
      m_anchor[destination] = receive_time;
      m_initialized[destination] = true;
    } else if (!m_initialized[source] && m_initialized[destination]) {
      m_coarse_offset[source] =
          (receive_time - send_time) + m_coarse_offset[destination];
      m_anchor[source] = send_time;
      m_initialized[source] = true;
    }

    if (static_cast<int>(slots.messages.size()) == slots.capacity) {
      slots.messages.pop_front();
    }
    slots.messages.emplace_back(send_time, receive_time);
    return;
  }

  throw std::invalid_argument("No link from source to destination.");
}

slp::ExitStatus TimebaseEstimator::update(
    std::chrono::nanoseconds reference_time) {
  // Move each node's anchor to the present and fold the offset correction
  // there into the coarse offset. This keeps the decision variables near zero
  // and the send and receive times near the anchors, so the problem stays
  // well-scaled no matter how far apart the clocks are.
  for (int i = 1; i < static_cast<int>(m_initialized.size()); ++i) {
    if (!m_initialized[i]) {
      continue;
    }

    // The node's current local time solves to_reference(i, t) = reference_time.
    // The offset barely changes with t, so evaluating it at the coarse guess
    // is accurate to well under a nanosecond.
    auto guess = reference_time - m_coarse_offset[i];
    auto local_time = reference_time - (to_reference(i, guess) - guess);
    m_coarse_offset[i] = to_reference(i, local_time) - local_time;
    m_anchor[i] = local_time;
    m_offset_correction[i] = std::chrono::nanoseconds{0};

    m_offset_correction_var[i - 1].set_value(0.0);
    m_prev_drift[i - 1].set_value(m_drift[i]);
  }

  for (auto& slots : m_slots) {
    // Messages are only informative once both nodes are connected to node 0
    bool active =
        m_initialized[slots.source] && m_initialized[slots.destination];
    auto coarse_offset_difference =
        m_coarse_offset[slots.destination] - m_coarse_offset[slots.source];

    for (int k = 0; k < slots.capacity; ++k) {
      if (active && k < static_cast<int>(slots.messages.size())) {
        auto [send_time, receive_time] = slots.messages[k];
        slots.offset[k].set_value(
            Microseconds{(receive_time - send_time) + coarse_offset_difference}
                .count());
        slots.send_time[k].set_value(
            std::chrono::duration<double>{send_time - m_anchor[slots.source]}
                .count());
        slots.receive_time[k].set_value(std::chrono::duration<double>{
            receive_time - m_anchor[slots.destination]}
                                            .count());
        slots.weight[k].set_value(1.0);
      } else {
        // An empty slot's constraint is far from active and has no cost
        slots.offset[k].set_value(1e6);
        slots.send_time[k].set_value(0.0);
        slots.receive_time[k].set_value(0.0);
        slots.weight[k].set_value(0.0);
      }
    }
  }

  auto status = m_problem.solve();

  for (int i = 1; i < static_cast<int>(m_initialized.size()); ++i) {
    m_offset_correction[i] = std::chrono::round<std::chrono::nanoseconds>(
        Microseconds{m_offset_correction_var.value(i - 1)});
    m_drift[i] = m_drift_var.value(i - 1);
  }
  for (int link = 0; link < static_cast<int>(m_min_latency.size()); ++link) {
    m_min_latency[link] = std::chrono::round<std::chrono::nanoseconds>(
        Microseconds{m_min_latency_var.value(link)});
  }

  return status;
}

std::chrono::nanoseconds TimebaseEstimator::to_reference(
    int node, std::chrono::nanoseconds local_time) const {
  return local_time + m_coarse_offset[node] + m_offset_correction[node] +
         std::chrono::round<std::chrono::nanoseconds>(
             1e-6 * m_drift[node] * (local_time - m_anchor[node]));
}
