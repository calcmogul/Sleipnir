// Copyright (c) Sleipnir contributors

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include <sleipnir/autodiff/real.hpp>
#include <sleipnir/optimization/problem.hpp>

#include "rust/cxx.h"

namespace sleipnir_rs {

struct NodeF64;
struct NodeF32;
struct OptionsF64;
struct OptionsF32;
struct CallbackF64;
struct CallbackF32;
struct ManifoldsF64;
struct ManifoldsF32;
struct ManifoldSegment;

/// Problem built from a Rust expression graph, with its leaves.
template <typename Scalar, typename Manifolds>
struct ProblemHandle {
  /// Manifolds the problem's manifold decision variables call back into.
  rust::Box<Manifolds> manifolds;

  slp::Problem<Scalar> problem;

  /// Decision variables in creation order.
  std::vector<slp::Real<Scalar>> decision_variables;

  /// Tangent variables of manifold decision variables in creation order.
  std::vector<slp::Real<Scalar>> tangent_variables;

  /// Parameters in creation order.
  std::vector<slp::Real<Scalar>> parameters;

  explicit ProblemHandle(rust::Box<Manifolds> manifolds);
  ~ProblemHandle();
};

class ProblemF64 : public ProblemHandle<double, ManifoldsF64> {
  using ProblemHandle::ProblemHandle;
};
class ProblemF32 : public ProblemHandle<float, ManifoldsF32> {
  using ProblemHandle::ProblemHandle;
};

std::unique_ptr<ProblemF64> build_problem_f64(
    rust::Slice<const NodeF64> nodes, rust::Box<ManifoldsF64> manifolds,
    rust::Slice<const ManifoldSegment> segments, rust::isize cost,
    rust::Slice<const size_t> equality_constraints,
    rust::Slice<const size_t> inequality_constraints);

std::unique_ptr<ProblemF32> build_problem_f32(
    rust::Slice<const NodeF32> nodes, rust::Box<ManifoldsF32> manifolds,
    rust::Slice<const ManifoldSegment> segments, rust::isize cost,
    rust::Slice<const size_t> equality_constraints,
    rust::Slice<const size_t> inequality_constraints);

int32_t solve_problem_f64(ProblemF64& problem,
                          rust::Slice<const double> decision_values,
                          rust::Slice<const double> parameter_values,
                          const OptionsF64& options, bool has_callback,
                          CallbackF64& callback, rust::Slice<double> values);

int32_t solve_problem_f32(ProblemF32& problem,
                          rust::Slice<const float> decision_values,
                          rust::Slice<const float> parameter_values,
                          const OptionsF32& options, bool has_callback,
                          CallbackF32& callback, rust::Slice<float> values);

bool problem_sensitivity_f64(ProblemF64& problem,
                             rust::Slice<const NodeF64> nodes,
                             rust::Slice<const size_t> outputs,
                             rust::Slice<const size_t> parameters,
                             rust::Slice<double> values);

bool problem_sensitivity_f32(ProblemF32& problem,
                             rust::Slice<const NodeF32> nodes,
                             rust::Slice<const size_t> outputs,
                             rust::Slice<const size_t> parameters,
                             rust::Slice<float> values);

}  // namespace sleipnir_rs
