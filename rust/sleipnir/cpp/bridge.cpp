// Copyright (c) Sleipnir contributors

#include "sleipnir/cpp/bridge.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include <Eigen/Core>
#include <Eigen/SparseCore>
#include <sleipnir/autodiff/manifold/manifold.hpp>
#include <sleipnir/autodiff/matrix.hpp>

#include "sleipnir/src/ffi.rs.h"

namespace sleipnir_rs {

// These are out-of-line because rust::Box needs Manifolds to be complete

template <typename Scalar, typename Manifolds>
ProblemHandle<Scalar, Manifolds>::ProblemHandle(rust::Box<Manifolds> manifolds)
    : manifolds{std::move(manifolds)} {}

template <typename Scalar, typename Manifolds>
ProblemHandle<Scalar, Manifolds>::~ProblemHandle() = default;

template struct ProblemHandle<double, ManifoldsF64>;
template struct ProblemHandle<float, ManifoldsF32>;

namespace {

/// The leaves of a manifold decision variable.
template <typename Scalar>
struct ManifoldLeaves {
  slp::RealMatrix<Scalar> x;
  slp::RealVector<Scalar> p;
};

/// Manifold whose operations are implemented in Rust.
template <typename Scalar, typename Manifolds>
class RustManifold final : public slp::Manifold<Scalar> {
 public:
  using typename slp::Manifold<Scalar>::DenseVector;
  using typename slp::Manifold<Scalar>::DenseMatrix;

  /// Constructs a RustManifold.
  ///
  /// @param manifolds The problem's manifolds, which must outlive this one.
  /// @param index The manifold's index in manifolds.
  /// @param segment The manifold's sizes.
  /// @param leaves Where to store the leaves of the decision variable being
  ///     created. It's only used during its creation.
  RustManifold(const Manifolds& manifolds, size_t index,
               const ManifoldSegment& segment,
               std::optional<ManifoldLeaves<Scalar>>& leaves)
      : slp::Manifold<Scalar>{DenseMatrix::Zero(segment.rows, segment.cols),
                              static_cast<int>(segment.tangent_size)},
        m_manifolds{&manifolds},
        m_index{index},
        m_leaves{&leaves} {}

  DenseMatrix projection(Eigen::Ref<const DenseMatrix> M) const override {
    // Rust projects values before passing them to C++
    return M;
  }

  DenseMatrix retraction(Eigen::Ref<const DenseMatrix> x, Scalar α,
                         Eigen::Ref<const DenseVector> p) const override {
    const DenseMatrix x_dense = x;
    const DenseVector p_dense = p;
    DenseMatrix result{this->rows(), this->cols()};
    check(m_manifolds->retraction(m_index, slice(x_dense), α, slice(p_dense),
                                  mut_slice(result)));
    return result;
  }

  DenseVector log(Eigen::Ref<const DenseMatrix> x,
                  Eigen::Ref<const DenseMatrix> y) const override {
    const DenseMatrix x_dense = x;
    const DenseMatrix y_dense = y;
    DenseVector result{this->tangent_size()};
    check(m_manifolds->log(m_index, slice(x_dense), slice(y_dense),
                           mut_slice(result)));
    return result;
  }

  slp::RealMatrix<Scalar> retraction_taylor(
      const slp::RealMatrix<Scalar>& x,
      const slp::RealVector<Scalar>& p) const override {
    // Creating a decision variable calls this with its leaves. The Rust
    // expression graph has the actual polynomial, so the return value is
    // unused.
    m_leaves->emplace(x, p);
    return x;
  }

 private:
  const Manifolds* m_manifolds;
  size_t m_index;
  std::optional<ManifoldLeaves<Scalar>>* m_leaves;

  static rust::Slice<const Scalar> slice(const auto& m) {
    return {m.data(), static_cast<size_t>(m.size())};
  }

  static rust::Slice<Scalar> mut_slice(auto& m) {
    return {m.data(), static_cast<size_t>(m.size())};
  }

  /// Unwinds the solver if a Rust operation panicked.
  static void check(bool succeeded) {
    if (!succeeded) {
      throw std::runtime_error{"manifold operation panicked"};
    }
  }
};

/// Returns t if the condition holds for a and b, otherwise f.
template <typename Scalar>
slp::Real<Scalar> if_else(ConditionKind condition, const slp::Real<Scalar>& a,
                          const slp::Real<Scalar>& b,
                          const slp::Real<Scalar>& t,
                          const slp::Real<Scalar>& f) {
  switch (condition) {
    case ConditionKind::Less:
      return slp::if_else(a < b, t, f);
    case ConditionKind::LessEqual:
      return slp::if_else(a <= b, t, f);
    case ConditionKind::Greater:
      return slp::if_else(a > b, t, f);
    case ConditionKind::GreaterEqual:
      return slp::if_else(a >= b, t, f);
    case ConditionKind::Equal:
      return slp::if_else(a == b, t, f);
    case ConditionKind::NotEqual:
      return slp::if_else(a == b, f, t);
  }

  throw std::invalid_argument{"unknown condition kind"};
}

/// Builds a node that isn't a leaf with a settable value.
template <typename Scalar, typename Node>
slp::Real<Scalar> build_operation(const std::vector<slp::Real<Scalar>>& v,
                                  const Node& node) {
  if (node.kind == NodeKind::Constant) {
    return slp::Real<Scalar>{node.value};
  }

  for (auto operand : node.operands) {
    if (operand >= v.size()) {
      throw std::out_of_range{"expression node operand out of range"};
    }
  }

  const auto& a = v[node.operands[0]];
  const auto& b = v[node.operands[1]];

  switch (node.kind) {
    case NodeKind::Neg:
      return -a;
    case NodeKind::Abs:
      return slp::abs(a);
    case NodeKind::Acos:
      return slp::acos(a);
    case NodeKind::Asin:
      return slp::asin(a);
    case NodeKind::Atan:
      return slp::atan(a);
    case NodeKind::Cbrt:
      return slp::cbrt(a);
    case NodeKind::Cos:
      return slp::cos(a);
    case NodeKind::Cosh:
      return slp::cosh(a);
    case NodeKind::Erf:
      return slp::erf(a);
    case NodeKind::Exp:
      return slp::exp(a);
    case NodeKind::Log:
      return slp::log(a);
    case NodeKind::Log10:
      return slp::log10(a);
    case NodeKind::Sign:
      return slp::sign(a);
    case NodeKind::Sin:
      return slp::sin(a);
    case NodeKind::Sinh:
      return slp::sinh(a);
    case NodeKind::Sqrt:
      return slp::sqrt(a);
    case NodeKind::Tan:
      return slp::tan(a);
    case NodeKind::Tanh:
      return slp::tanh(a);
    case NodeKind::Add:
      return a + b;
    case NodeKind::Sub:
      return a - b;
    case NodeKind::Mul:
      return a * b;
    case NodeKind::Div:
      return a / b;
    case NodeKind::Pow:
      return slp::pow(a, b);
    case NodeKind::Atan2:
      return slp::atan2(a, b);
    case NodeKind::Hypot:
      return slp::hypot(a, b);
    case NodeKind::Hypot3:
      return slp::hypot(a, b, v[node.operands[2]]);
    case NodeKind::Max:
      return slp::max(a, b);
    case NodeKind::Min:
      return slp::min(a, b);
    case NodeKind::IfElse:
      return if_else(node.condition, a, b, v[node.operands[2]],
                     v[node.operands[3]]);
    default:
      break;
  }

  throw std::invalid_argument{"unknown expression node kind"};
}

/// Creates a manifold decision variable and appends its leaves to v.
template <typename Scalar, typename Handle, typename Node>
void build_manifold_variable(Handle& handle, std::vector<slp::Real<Scalar>>& v,
                             rust::Slice<const Node> nodes, size_t index,
                             const ManifoldSegment& segment) {
  if (segment.rows * segment.cols + segment.tangent_size >
      nodes.size() - v.size()) {
    throw std::out_of_range{"manifold variable nodes out of range"};
  }

  std::optional<ManifoldLeaves<Scalar>> leaves;
  [[maybe_unused]]
  auto variable = handle.problem.manifold_decision_variable(
      RustManifold{*handle.manifolds, index, segment, leaves});

  auto& [x, p] = leaves.value();
  for (int col = 0; col < x.cols(); ++col) {
    for (int row = 0; row < x.rows(); ++row) {
      x[row, col].set_value(nodes[v.size()].value);
      handle.decision_variables.push_back(x[row, col]);
      v.push_back(x[row, col]);
    }
  }
  for (const auto& p_i : p) {
    handle.tangent_variables.push_back(p_i);
    v.push_back(p_i);
  }
}

template <typename Scalar, typename Handle, typename Node, typename Manifolds>
std::unique_ptr<Handle> build_problem(
    rust::Slice<const Node> nodes, rust::Box<Manifolds> manifolds,
    rust::Slice<const ManifoldSegment> segments, rust::isize cost,
    rust::Slice<const size_t> equality_constraints,
    rust::Slice<const size_t> inequality_constraints) {
  auto handle = std::make_unique<Handle>(std::move(manifolds));

  std::vector<slp::Real<Scalar>> v;
  v.reserve(nodes.size());
  size_t segment = 0;
  while (v.size() < nodes.size()) {
    if (segment < segments.size() && segments[segment].first_node == v.size()) {
      build_manifold_variable<Scalar>(*handle, v, nodes, segment,
                                      segments[segment]);
      ++segment;
      continue;
    }

    const auto& node = nodes[v.size()];
    if (node.kind == NodeKind::Decision) {
      auto x = handle->problem.real_decision_variable();
      x.set_value(node.value);
      handle->decision_variables.push_back(x);
      v.push_back(x);
    } else if (node.kind == NodeKind::Parameter) {
      auto p = handle->problem.real_parameter();
      p.set_value(node.value);
      handle->parameters.push_back(p);
      v.push_back(p);
    } else {
      v.push_back(build_operation(v, node));
    }
  }

  auto at = [&](size_t id) -> const slp::Real<Scalar>& {
    if (id >= v.size()) {
      throw std::out_of_range{"constraint node out of range"};
    }
    return v[id];
  };

  if (cost >= 0) {
    handle->problem.minimize(at(static_cast<size_t>(cost)));
  }
  for (auto id : equality_constraints) {
    handle->problem.subject_to(at(id) == Scalar(0));
  }
  for (auto id : inequality_constraints) {
    handle->problem.subject_to(at(id) >= Scalar(0));
  }

  return handle;
}

/// Appends a column's entries sorted by row.
template <typename Scalar, typename Sparse>
void append_column(Sparse& out,
                   std::vector<std::pair<size_t, Scalar>>& column) {
  std::ranges::sort(column, {}, &std::pair<size_t, Scalar>::first);
  for (const auto& [row, value] : column) {
    out.row_indices.push_back(row);
    out.values.push_back(value);
  }
  out.col_offsets.push_back(out.row_indices.size());
  column.clear();
}

template <typename Sparse, typename Scalar>
Sparse to_rust(const Eigen::SparseMatrix<Scalar>& m) {
  Sparse out;
  out.rows = static_cast<size_t>(m.rows());
  out.cols = static_cast<size_t>(m.cols());
  out.col_offsets.push_back(0);

  std::vector<std::pair<size_t, Scalar>> column;
  for (int col = 0; col < m.outerSize(); ++col) {
    for (typename Eigen::SparseMatrix<Scalar>::InnerIterator it{m, col}; it;
         ++it) {
      column.emplace_back(static_cast<size_t>(it.row()), it.value());
    }
    append_column(out, column);
  }

  return out;
}

template <typename Sparse, typename Scalar>
Sparse to_rust(const Eigen::SparseVector<Scalar>& g) {
  Sparse out;
  out.rows = static_cast<size_t>(g.size());
  out.cols = 1;
  out.col_offsets.push_back(0);

  std::vector<std::pair<size_t, Scalar>> column;
  for (typename Eigen::SparseVector<Scalar>::InnerIterator it{g}; it; ++it) {
    column.emplace_back(static_cast<size_t>(it.index()), it.value());
  }
  append_column(out, column);

  return out;
}

template <typename Scalar, typename Sparse, typename Handle, typename Options,
          typename Callback>
int32_t solve_problem(Handle& handle, rust::Slice<const Scalar> decision_values,
                      rust::Slice<const Scalar> parameter_values,
                      const Options& options, bool has_callback,
                      Callback& callback, rust::Slice<Scalar> values) {
  if (decision_values.size() != handle.decision_variables.size() ||
      values.size() != handle.decision_variables.size() ||
      parameter_values.size() != handle.parameters.size()) {
    throw std::invalid_argument{"leaf count mismatch"};
  }

  for (size_t i = 0; i < decision_values.size(); ++i) {
    handle.decision_variables[i].set_value(decision_values[i]);
  }
  for (size_t i = 0; i < parameter_values.size(); ++i) {
    handle.parameters[i].set_value(parameter_values[i]);
  }

  handle.problem.clear_callbacks();
  if (has_callback) {
    handle.problem.add_callback([&](const slp::IterationInfo<Scalar>& info) {
      auto slice = [](const Eigen::VectorX<Scalar>& v) {
        return rust::Slice<const Scalar>{v.data(),
                                         static_cast<size_t>(v.size())};
      };
      return callback.call(info.iteration, slice(info.x), slice(info.s),
                           slice(info.y), slice(info.z),
                           to_rust<Sparse>(info.g), to_rust<Sparse>(info.H),
                           to_rust<Sparse>(info.A_e), to_rust<Sparse>(info.A_i))
                 ? slp::ControlFlow::BREAK
                 : slp::ControlFlow::CONTINUE;
    });
  }

  auto status = handle.problem.solve(
      slp::Options<Scalar>{
          .tolerance = options.tolerance,
          .max_iterations = options.max_iterations,
          .timeout = std::chrono::duration<double>{options.timeout},
          .feasible_ipm = options.feasible_ipm,
          .diagnostics = options.diagnostics},
      options.spy);
  handle.problem.clear_callbacks();

  // Rust has its own stdout buffer, so flush C's to print the diagnostics
  // before whatever the caller prints next
  std::fflush(stdout);

  for (size_t i = 0; i < values.size(); ++i) {
    values[i] = handle.decision_variables[i].value();
  }

  return static_cast<int32_t>(status);
}

/// Writes the sensitivity of outputs to parameters to values in column-major
/// order. Returns false if there's no sensitivity.
///
/// The value of a leaf in nodes is ignored. Its first operand is its index
/// among the problem's leaves of that kind.
template <typename Scalar, typename Handle, typename Node>
bool problem_sensitivity(Handle& handle, rust::Slice<const Node> nodes,
                         rust::Slice<const size_t> outputs,
                         rust::Slice<const size_t> parameters,
                         rust::Slice<Scalar> values) {
  std::vector<slp::Real<Scalar>> v;
  v.reserve(nodes.size());
  for (const auto& node : nodes) {
    if (node.kind == NodeKind::Decision) {
      v.push_back(handle.decision_variables.at(node.operands[0]));
    } else if (node.kind == NodeKind::Tangent) {
      v.push_back(handle.tangent_variables.at(node.operands[0]));
    } else if (node.kind == NodeKind::Parameter) {
      v.push_back(handle.parameters.at(node.operands[0]));
    } else {
      v.push_back(build_operation(v, node));
    }
  }

  auto to_vector = [&](rust::Slice<const size_t> ids) {
    slp::RealVector<Scalar> result{slp::detail::empty,
                                   static_cast<int>(ids.size()), 1};
    for (size_t i = 0; i < ids.size(); ++i) {
      result[static_cast<int>(i)] = v.at(ids[i]);
    }
    return result;
  };

  const auto sensitivity =
      handle.problem.sensitivity(to_vector(outputs), to_vector(parameters));
  if (!sensitivity) {
    return false;
  }
  if (static_cast<size_t>(sensitivity->size()) != values.size()) {
    throw std::invalid_argument{"sensitivity size mismatch"};
  }
  std::copy_n(sensitivity->data(), values.size(), values.begin());
  return true;
}

}  // namespace

std::unique_ptr<ProblemF64> build_problem_f64(
    rust::Slice<const NodeF64> nodes, rust::Box<ManifoldsF64> manifolds,
    rust::Slice<const ManifoldSegment> segments, rust::isize cost,
    rust::Slice<const size_t> equality_constraints,
    rust::Slice<const size_t> inequality_constraints) {
  return build_problem<double, ProblemF64>(nodes, std::move(manifolds),
                                           segments, cost, equality_constraints,
                                           inequality_constraints);
}

std::unique_ptr<ProblemF32> build_problem_f32(
    rust::Slice<const NodeF32> nodes, rust::Box<ManifoldsF32> manifolds,
    rust::Slice<const ManifoldSegment> segments, rust::isize cost,
    rust::Slice<const size_t> equality_constraints,
    rust::Slice<const size_t> inequality_constraints) {
  return build_problem<float, ProblemF32>(nodes, std::move(manifolds), segments,
                                          cost, equality_constraints,
                                          inequality_constraints);
}

int32_t solve_problem_f64(ProblemF64& problem,
                          rust::Slice<const double> decision_values,
                          rust::Slice<const double> parameter_values,
                          const OptionsF64& options, bool has_callback,
                          CallbackF64& callback, rust::Slice<double> values) {
  return solve_problem<double, SparseF64>(problem, decision_values,
                                          parameter_values, options,
                                          has_callback, callback, values);
}

int32_t solve_problem_f32(ProblemF32& problem,
                          rust::Slice<const float> decision_values,
                          rust::Slice<const float> parameter_values,
                          const OptionsF32& options, bool has_callback,
                          CallbackF32& callback, rust::Slice<float> values) {
  return solve_problem<float, SparseF32>(problem, decision_values,
                                         parameter_values, options,
                                         has_callback, callback, values);
}

bool problem_sensitivity_f64(ProblemF64& problem,
                             rust::Slice<const NodeF64> nodes,
                             rust::Slice<const size_t> outputs,
                             rust::Slice<const size_t> parameters,
                             rust::Slice<double> values) {
  return problem_sensitivity<double>(problem, nodes, outputs, parameters,
                                     values);
}

bool problem_sensitivity_f32(ProblemF32& problem,
                             rust::Slice<const NodeF32> nodes,
                             rust::Slice<const size_t> outputs,
                             rust::Slice<const size_t> parameters,
                             rust::Slice<float> values) {
  return problem_sensitivity<float>(problem, nodes, outputs, parameters,
                                    values);
}

}  // namespace sleipnir_rs
