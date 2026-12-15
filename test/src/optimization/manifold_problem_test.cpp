// Copyright (c) Sleipnir contributors

// GCC reports the fixed-size 3x3 SelfAdjointEigenSolver's eigenvalues as
// maybe-uninitialized after construction, which computes them
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#endif

#include <array>
#include <cmath>
#include <limits>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <Eigen/Geometry>
#include <Eigen/SparseCore>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <sleipnir/autodiff/expression_type.hpp>
#include <sleipnir/autodiff/line2.hpp>
#include <sleipnir/autodiff/line3.hpp>
#include <sleipnir/autodiff/matrix.hpp>
#include <sleipnir/autodiff/pose2.hpp>
#include <sleipnir/autodiff/real.hpp>
#include <sleipnir/autodiff/rotation3.hpp>
#include <sleipnir/autodiff/similarity2.hpp>
#include <sleipnir/autodiff/unit_vector.hpp>
#include <sleipnir/optimization/manifold/direction_frame_manifold.hpp>
#include <sleipnir/optimization/manifold/so2_manifold.hpp>
#include <sleipnir/optimization/manifold/so3_manifold.hpp>
#include <sleipnir/optimization/manifold/sphere_manifold.hpp>
#include <sleipnir/optimization/problem.hpp>
#include <sleipnir/optimization/solver/control_flow.hpp>
#include <sleipnir/optimization/solver/exit_status.hpp>
#include <sleipnir/optimization/solver/iteration_info.hpp>
#include <sleipnir/optimization/solver/util/product_manifold.hpp>

#include "catch_matchers.hpp"
#include "catch_string_converters.hpp"
#include "scalar_types.hpp"
#include "tolerance.hpp"

namespace {

/// Returns a symmetric matrix with distinct eigenvalues.
///
/// @tparam T Scalar type.
/// @return The matrix.
template <typename T>
Eigen::Matrix3<T> rayleigh_matrix() {
  return Eigen::Matrix3<T>{
      {T(2), T(-1), T(0.5)}, {T(-1), T(3), T(0.25)}, {T(0.5), T(0.25), T(1)}};
}

/// Adds an iteration callback that checks a non-Euclidean segment of each
/// iterate stays unit-length.
///
/// @tparam T Scalar type.
/// @param problem The problem to add the callback to.
/// @param offset The index of the segment's first decision variable.
/// @param size The number of decision variables in the segment.
template <typename T>
void check_iterates_on_manifold(slp::Problem<T>& problem, int offset,
                                int size) {
  problem.add_callback([=](const slp::IterationInfo<T>& info) {
    CHECK_THAT(info.x.segment(offset, size).norm(),
               WithinAbs(T(1), rounding_tolerance<T>(10)));
  });
}

}  // namespace

TEMPLATE_TEST_CASE("Problem - Sphere Rayleigh quotient", "[Problem][Manifold]",
                   SCALAR_TYPES) {
  using T = TestType;

  const Eigen::Matrix3<T> A = rayleigh_matrix<T>();
  Eigen::SelfAdjointEigenSolver<Eigen::Matrix3<T>> eigensolver{A};
  const T λ_min = eigensolver.eigenvalues()[0];
  const Eigen::Vector3<T> v_min = eigensolver.eigenvectors().col(0);

  auto x0 = GENERATE(Eigen::Vector3<T>{T(1), T(0), T(0)},
                     Eigen::Vector3<T>{T(-1), T(0.2), T(0.1)},
                     Eigen::Vector3<T>{T(0.1), T(1), T(-0.3)},
                     Eigen::Vector3<T>{T(0.5), T(-0.5), T(0.7)});

  slp::Problem<T> problem;
  auto n = problem.unit_vector_decision_variable(3);
  n.set_value(x0);

  problem.minimize(n.T() * A * n);
  check_iterates_on_manifold(problem, 0, 3);

  CHECK(problem.equality_constraint_type() == slp::ExpressionType::NONE);
  CHECK(problem.inequality_constraint_type() == slp::ExpressionType::NONE);

  CHECK(problem.solve({.diagnostics = true}) == slp::ExitStatus::SUCCESS);

  Eigen::Vector3<T> n_value = n.value();
  CHECK_THAT(n_value.norm(), WithinAbs(T(1), rounding_tolerance<T>(10)));
  CHECK_THAT(n_value.dot(A * n_value),
             WithinAbs(λ_min, solution_tolerance<T>(1)));
  using std::abs;
  CHECK_THAT(abs(n_value.dot(v_min)),
             WithinAbs(T(1), solution_tolerance<T>(1)));
}

TEMPLATE_TEST_CASE(
    "Problem - Sphere with constraints matches unit-norm "
    "equality constraint",
    "[Problem][Manifold]", SCALAR_TYPES) {
  using T = TestType;

  const Eigen::Matrix3<T> A = rayleigh_matrix<T>();
  const Eigen::Vector3<T> x0 = Eigen::Vector3<T>{T(1), T(1), T(1)}.normalized();

  // Equality constraint (SQP) or inequality constraint (IPM)
  auto use_inequality = GENERATE(false, true);

  auto add_constraint = [&](slp::Problem<T>& problem, const auto& n) {
    if (use_inequality) {
      problem.subject_to(n[2] >= T(0.6));
    } else {
      problem.subject_to(n[0] == T(0.5));
    }
  };

  // Manifold formulation
  slp::Problem<T> manifold_problem;
  auto n = manifold_problem.unit_vector_decision_variable(3);
  n.set_value(x0);
  manifold_problem.minimize(n.T() * A * n);
  add_constraint(manifold_problem, n);
  check_iterates_on_manifold(manifold_problem, 0, 3);

  CHECK(manifold_problem.solve({.diagnostics = true}) ==
        slp::ExitStatus::SUCCESS);

  // Unit-norm equality constraint formulation
  slp::Problem<T> constrained_problem;
  auto m = constrained_problem.real_decision_variable(3);
  m.set_value(x0);
  constrained_problem.minimize(m.T() * A * m);
  constrained_problem.subject_to(m.squared_norm() == T(1));
  add_constraint(constrained_problem, m);

  CHECK(constrained_problem.solve({.diagnostics = true}) ==
        slp::ExitStatus::SUCCESS);

  CHECK_THAT(n.value(), WithinAbs(m.value(), solution_tolerance<T>(10)));
}

TEMPLATE_TEST_CASE("Problem - Wahba's problem", "[Problem][Manifold]",
                   SCALAR_TYPES) {
  using T = TestType;

  const Eigen::Quaternion<T> q_true{Eigen::AngleAxis<T>{
      T(2.5), Eigen::Vector3<T>{T(1), T(-2), T(0.5)}.normalized()}};

  const std::vector<Eigen::Vector3<T>> body_vectors{
      {T(1), T(0), T(0)}, {T(0), T(1), T(0)}, {T(0.5), T(0.5), T(0.7)}};

  // Initial guesses from the identity to nearly opposite the solution
  auto initial_angle = GENERATE(0.0, 1.0, 3.0);

  slp::Problem<T> problem;
  auto q = problem.rotation3_decision_variable();
  q.set_value(Eigen::Quaternion<T>{Eigen::AngleAxis<T>{
      T(initial_angle), Eigen::Vector3<T>{T(0.3), T(1), T(0)}.normalized()}});

  slp::Real cost{T(0)};
  for (const auto& v : body_vectors) {
    Eigen::Vector3<T> w = q_true * v;
    cost += (q * v - w).squared_norm();
  }
  problem.minimize(cost);
  check_iterates_on_manifold(problem, 0, 4);

  CHECK(problem.solve({.diagnostics = true}) == slp::ExitStatus::SUCCESS);

  // q and −q are the same rotation
  using std::abs;
  CHECK_THAT(abs(q.value().dot(q_true)),
             WithinAbs(T(1), solution_tolerance<T>(1)));
}

TEMPLATE_TEST_CASE("Problem - Rotation averaging", "[Problem][Manifold]",
                   SCALAR_TYPES) {
  using T = TestType;

  const std::vector<Eigen::Quaternion<T>> rotations{
      Eigen::Quaternion<T>{Eigen::AngleAxis<T>{
          T(0.3), Eigen::Vector3<T>{T(1), T(0), T(0)}.normalized()}},
      Eigen::Quaternion<T>{Eigen::AngleAxis<T>{
          T(0.5), Eigen::Vector3<T>{T(0), T(1), T(0.2)}.normalized()}},
      Eigen::Quaternion<T>{Eigen::AngleAxis<T>{
          T(-0.4), Eigen::Vector3<T>{T(0.3), T(0.3), T(1)}.normalized()}},
      Eigen::Quaternion<T>{Eigen::AngleAxis<T>{
          T(0.2), Eigen::Vector3<T>{T(-1), T(0.5), T(0.5)}.normalized()}}};

  slp::Problem<T> problem;
  auto q = problem.rotation3_decision_variable();

  std::vector<slp::RealMatrix<T>> residuals;
  slp::Real cost{T(0)};
  for (const auto& rotation : rotations) {
    auto r = (slp::Rotation3{rotation}.inverse() * q).to_vector();
    cost += r.squared_norm();
    residuals.push_back(r);
  }
  problem.minimize(cost);
  check_iterates_on_manifold(problem, 0, 4);

  CHECK(problem.solve({.diagnostics = true}) == slp::ExitStatus::SUCCESS);

  // The minimizer of Σᵢ ‖log(qᵢ⁻¹q)‖² is the Karcher mean, where
  // Σᵢ log(qᵢ⁻¹q) = 0
  Eigen::Vector3<T> sum = Eigen::Vector3<T>::Zero();
  for (auto& r : residuals) {
    sum += Eigen::Vector3<T>{r.value()};
  }
  CHECK_THAT(sum,
             WithinAbs(Eigen::Vector3<T>::Zero(), solution_tolerance<T>(10)));
}
TEMPLATE_TEST_CASE("Problem - 2D point set registration", "[Problem][Manifold]",
                   SCALAR_TYPES) {
  using T = TestType;

  using std::cos;
  using std::sin;

  // The true angle is near π, and the initial guess is on the other side of ±π,
  // where an angle decision variable would have to wrap
  const T θ_true(2.8);
  const Eigen::Matrix2<T> R_true{{cos(θ_true), -sin(θ_true)},
                                 {sin(θ_true), cos(θ_true)}};
  const Eigen::Vector2<T> t_true{T(1), T(-0.5)};

  const std::vector<Eigen::Vector2<T>> points{
      {T(1), T(0)}, {T(0), T(2)}, {T(-1), T(-1)}, {T(2), T(1)}};

  slp::Problem<T> problem;
  auto z = problem.rotation2_decision_variable();
  auto t = problem.real_decision_variable(2);
  z.set_value(T(-2.8));

  slp::Real cost{T(0)};
  for (const auto& p : points) {
    Eigen::Vector2<T> measured = R_true * p + t_true;
    cost += (z * p + t - measured).squared_norm();
  }
  problem.minimize(cost);
  check_iterates_on_manifold(problem, 0, 2);

  CHECK(problem.solve({.diagnostics = true}) == slp::ExitStatus::SUCCESS);

  CHECK_THAT(z.value(), WithinAbs(θ_true, solution_tolerance<T>(1)));
  CHECK_THAT(t[0].value(), WithinAbs(t_true[0], solution_tolerance<T>(1)));
  CHECK_THAT(t[1].value(), WithinAbs(t_true[1], solution_tolerance<T>(1)));
}

TEMPLATE_TEST_CASE("Problem - SE(2) point set registration",
                   "[Problem][Manifold]", SCALAR_TYPES) {
  using T = TestType;

  const slp::Pose2 pose_true{Eigen::Vector2<T>{T(1), T(-0.5)}, T(2.8)};

  const std::vector<Eigen::Vector2<T>> points{
      {T(1), T(0)}, {T(0), T(2)}, {T(-1), T(-1)}, {T(2), T(1)}};

  slp::Problem<T> problem;
  auto pose = problem.pose2_decision_variable();
  pose.rotation().set_value(T(-2.8));

  slp::Real cost{T(0)};
  for (const auto& p : points) {
    const Eigen::Vector2<T> measured = (pose_true * p).value();
    cost += (pose * p - measured).squared_norm();
  }
  problem.minimize(cost);
  check_iterates_on_manifold(problem, 2, 2);

  CHECK(problem.solve({.diagnostics = true}) == slp::ExitStatus::SUCCESS);

  CHECK_THAT(pose.rotation().value(),
             WithinAbs(T(2.8), solution_tolerance<T>(1)));
  CHECK_THAT(pose.translation()[0].value(),
             WithinAbs(T(1), solution_tolerance<T>(1)));
  CHECK_THAT(pose.translation()[1].value(),
             WithinAbs(T(-0.5), solution_tolerance<T>(1)));
}

TEMPLATE_TEST_CASE("Problem - SE(3) point set registration",
                   "[Problem][Manifold]", SCALAR_TYPES) {
  using T = TestType;

  const Eigen::Quaternion<T> q_true{Eigen::AngleAxis<T>{
      T(2.5), Eigen::Vector3<T>{T(0.2), T(1), T(-0.4)}.normalized()}};
  const Eigen::Vector3<T> t_true{T(1), T(-0.5), T(2)};

  const std::vector<Eigen::Vector3<T>> points{{T(1), T(0), T(0)},
                                              {T(0), T(2), T(0)},
                                              {T(0), T(0), T(-1)},
                                              {T(1), T(1), T(1)}};

  slp::Problem<T> problem;
  auto pose = problem.pose3_decision_variable();

  // The measurements are of the points in the pose's frame
  slp::Real cost{T(0)};
  for (const auto& p : points) {
    Eigen::Vector3<T> measured = q_true.inverse() * (p - t_true);
    cost += (pose.inverse() * p - measured).squared_norm();
  }
  problem.minimize(cost);
  check_iterates_on_manifold(problem, 3, 4);

  CHECK(problem.solve({.diagnostics = true}) == slp::ExitStatus::SUCCESS);

  Eigen::Vector3<T> t = pose.translation().value();
  Eigen::Quaternion<T> q = pose.rotation().value();
  for (int i = 0; i < 3; ++i) {
    CHECK_THAT(t[i], WithinAbs(t_true[i], solution_tolerance<T>(1)));
  }
  using std::abs;
  CHECK_THAT(abs(q.dot(q_true)), WithinAbs(T(1), solution_tolerance<T>(1)));
}

TEMPLATE_TEST_CASE("Problem - Sim(2) point set registration",
                   "[Problem][Manifold]", SCALAR_TYPES) {
  using T = TestType;

  const slp::Similarity2 similarity_true{Eigen::Vector2<T>{T(1), T(-0.5)},
                                         T(2.8), T(2.5)};

  const std::vector<Eigen::Vector2<T>> points{
      {T(1), T(0)}, {T(0), T(2)}, {T(-1), T(-1)}, {T(2), T(1)}};

  slp::Problem<T> problem;
  auto similarity = problem.similarity2_decision_variable();
  similarity.rotation().set_value(T(-2.8));

  slp::Real cost{T(0)};
  for (const auto& p : points) {
    const Eigen::Vector2<T> measured = (similarity_true * p).value();
    cost += (similarity * p - measured).squared_norm();
  }
  problem.minimize(cost);
  check_iterates_on_manifold(problem, 2, 2);

  CHECK(problem.solve({.diagnostics = true}) == slp::ExitStatus::SUCCESS);

  CHECK_THAT(similarity.rotation().value(),
             WithinAbs(T(2.8), solution_tolerance<T>(1)));
  CHECK_THAT(similarity.translation()[0].value(),
             WithinAbs(T(1), solution_tolerance<T>(1)));
  CHECK_THAT(similarity.translation()[1].value(),
             WithinAbs(T(-0.5), solution_tolerance<T>(1)));
  CHECK_THAT(similarity.scale().value(),
             WithinAbs(T(2.5), solution_tolerance<T>(1)));
}

TEMPLATE_TEST_CASE("Problem - Sim(3) point set registration",
                   "[Problem][Manifold]", SCALAR_TYPES) {
  using T = TestType;

  const Eigen::Quaternion<T> q_true{Eigen::AngleAxis<T>{
      T(2.5), Eigen::Vector3<T>{T(0.2), T(1), T(-0.4)}.normalized()}};
  const Eigen::Vector3<T> t_true{T(1), T(-0.5), T(2)};
  const T s_true(0.3);

  const std::vector<Eigen::Vector3<T>> points{{T(1), T(0), T(0)},
                                              {T(0), T(2), T(0)},
                                              {T(0), T(0), T(-1)},
                                              {T(1), T(1), T(1)}};

  slp::Problem<T> problem;
  auto similarity = problem.similarity3_decision_variable();

  slp::Real cost{T(0)};
  for (const auto& p : points) {
    Eigen::Vector3<T> measured = s_true * (q_true * p) + t_true;
    cost += (similarity * p - measured).squared_norm();
  }
  problem.minimize(cost);
  check_iterates_on_manifold(problem, 3, 4);

  CHECK(problem.solve({.diagnostics = true}) == slp::ExitStatus::SUCCESS);

  Eigen::Vector3<T> t = similarity.translation().value();
  Eigen::Quaternion<T> q = similarity.rotation().value();
  for (int i = 0; i < 3; ++i) {
    CHECK_THAT(t[i], WithinAbs(t_true[i], solution_tolerance<T>(1)));
  }
  using std::abs;
  CHECK_THAT(abs(q.dot(q_true)), WithinAbs(T(1), solution_tolerance<T>(1)));
  CHECK_THAT(similarity.scale().value(),
             WithinAbs(s_true, solution_tolerance<T>(1)));
}

TEMPLATE_TEST_CASE("Problem - 2D line fitting", "[Problem][Manifold]",
                   SCALAR_TYPES) {
  using T = TestType;

  // Points on the line y = x/2 + 1
  const Eigen::Vector2<T> point_true{T(0), T(1)};
  const Eigen::Vector2<T> direction_true =
      Eigen::Vector2<T>{T(2), T(1)}.normalized();

  slp::Problem<T> problem;
  auto line = problem.line2_decision_variable();

  // The squared distance from a point p to the line is (d × (p − o))², where d
  // is the line's direction and o is its closest point to the origin
  slp::Real cost{T(0)};
  for (T s : {T(-3), T(-1), T(0.5), T(2), T(4)}) {
    Eigen::Vector2<T> p = point_true + s * direction_true;
    slp::Real distance{slp::cross(slp::RealVector<T>{line.direction()},
                                  p - line.closest_point_to_origin())};
    cost += distance * distance;
  }
  problem.minimize(cost);
  check_iterates_on_manifold(problem, 0, 2);

  CHECK(problem.solve({.diagnostics = true}) == slp::ExitStatus::SUCCESS);

  using std::abs;
  CHECK_THAT(abs(line.direction().value().dot(direction_true)),
             WithinAbs(T(1), solution_tolerance<T>(1)));
  Eigen::Vector2<T> closest_true =
      point_true - point_true.dot(direction_true) * direction_true;
  CHECK_THAT(line.closest_point_to_origin().value(),
             WithinAbs(closest_true, solution_tolerance<T>(1)));
}

TEMPLATE_TEST_CASE("Problem - 3D line fitting through the origin",
                   "[Problem][Manifold]", SCALAR_TYPES) {
  using T = TestType;

  // Points on a line through the origin, where the line's closest point to the
  // origin is zero
  const Eigen::Vector3<T> direction_true =
      Eigen::Vector3<T>{T(1), T(-2), T(0.5)}.normalized();

  slp::Problem<T> problem;
  auto line = problem.line3_decision_variable();
  line.set_value(Eigen::Vector3<T>{T(0.5), T(0.2), T(-0.3)},
                 Eigen::Vector3<T>{T(1), T(-1), T(1)});

  // The squared distance from a point p to the line is ‖(p − o) × d‖², where d
  // is the line's direction and o is its closest point to the origin
  slp::Real cost{T(0)};
  for (T s : {T(-3), T(-1), T(0.5), T(2), T(4)}) {
    Eigen::Vector3<T> p = s * direction_true;
    cost += slp::cross(p - line.closest_point_to_origin(),
                       slp::RealVector<T>{line.direction()})
                .squared_norm();
  }
  problem.minimize(cost);
  check_iterates_on_manifold(problem, 0, 4);

  CHECK(problem.solve({.diagnostics = true}) == slp::ExitStatus::SUCCESS);

  using std::abs;
  CHECK_THAT(abs(line.direction().value().dot(direction_true)),
             WithinAbs(T(1), solution_tolerance<T>(1)));
  CHECK_THAT(line.closest_point_to_origin().value(),
             WithinAbs(Eigen::Vector3<T>::Zero(), solution_tolerance<T>(1)));
}

TEMPLATE_TEST_CASE("Problem - Pose estimation with inequality constraints",
                   "[Problem][Manifold]", SCALAR_TYPES) {
  using T = TestType;

  const Eigen::Quaternion<T> q_true{Eigen::AngleAxis<T>{
      T(1.2), Eigen::Vector3<T>{T(0.2), T(1), T(-0.4)}.normalized()}};
  const Eigen::Vector3<T> t_true{T(1), T(-0.5), T(2)};

  const std::vector<Eigen::Vector3<T>> points{{T(1), T(0), T(0)},
                                              {T(0), T(2), T(0)},
                                              {T(0), T(0), T(-1)},
                                              {T(1), T(1), T(1)}};

  slp::Problem<T> problem;
  auto q = problem.rotation3_decision_variable();
  auto t = problem.real_decision_variable(3);

  slp::Real cost{T(0)};
  for (const auto& p : points) {
    Eigen::Vector3<T> measured = q_true * p + t_true;
    cost += (q * p + t - measured).squared_norm();
  }
  problem.minimize(cost);

  // The translation bound is active, so the solution moves off the
  // unconstrained optimum
  problem.subject_to(t[2] <= T(1.5));
  problem.subject_to(t[0] >= T(-5));
  check_iterates_on_manifold(problem, 0, 4);

  CHECK(problem.inequality_constraint_type() == slp::ExpressionType::LINEAR);
  CHECK(problem.solve({.diagnostics = true}) == slp::ExitStatus::SUCCESS);

  CHECK_THAT(t[2].value(), WithinAbs(T(1.5), solution_tolerance<T>(1)));
  CHECK_THAT(q.value().norm(), WithinAbs(T(1), rounding_tolerance<T>(10)));
}

TEMPLATE_TEST_CASE("Problem - Manifold derivatives match finite differences",
                   "[Problem][Manifold]", SCALAR_TYPES) {
  using T = TestType;
  using std::cbrt;
  using std::sqrt;

  constexpr T ε = std::numeric_limits<T>::epsilon();

  // A cost in the decision variables' ambient coordinates (e₀, e₁, u₀, u₁, u₂,
  // cos θ, sin θ, q_w, q_x, q_y, q_z) whose gradient is small enough that the
  // problem isn't scaled
  auto cost = [](const auto& x) {
    return T(0.3) * x[0] - T(0.2) * x[1] * x[1] + T(0.5) * x[0] * x[3] +
           T(0.4) * x[2] * x[2] * x[2] - T(0.6) * x[4] + T(0.7) * x[5] * x[6] +
           T(0.2) * x[1] * x[7] + T(0.8) * x[8] * x[9] -
           T(0.5) * x[10] * x[10] * x[2];
  };

  slp::Problem<T> problem;
  auto e = problem.real_decision_variable(2);
  auto u = problem.unit_vector_decision_variable(3);
  auto r2 = problem.rotation2_decision_variable();
  auto r3 = problem.rotation3_decision_variable();
  e.set_value(Eigen::Vector2<T>{T(0.4), T(-0.7)});
  u.set_value(Eigen::Vector3<T>{T(0.3), T(-0.5), T(0.8)});
  r2.set_value(T(0.6));
  r3.set_value(Eigen::Quaternion<T>{T(0.7), T(0.2), T(-0.4), T(0.5)});

  problem.minimize(cost(std::array{e[0], e[1], u[0], u[1], u[2], r2.cos(),
                                   r2.sin(), r3.w(), r3.x(), r3.y(), r3.z()}));

  Eigen::VectorX<T> x;
  Eigen::VectorX<T> g;
  Eigen::MatrixX<T> H;
  problem.add_callback([&](const slp::IterationInfo<T>& info) {
    x = info.x;
    g = info.g;
    H = Eigen::SparseMatrix<T>{info.H.template selfadjointView<Eigen::Lower>()};
    return slp::ControlFlow::BREAK;
  });

  CHECK(problem.solve() == slp::ExitStatus::CALLBACK_REQUESTED_STOP);

  constexpr slp::SphereManifold<T> sphere;
  constexpr slp::SO2Manifold<T> so2;
  constexpr slp::SO3Manifold<T> so3;
  slp::ProductManifold<T> manifold;
  manifold.append_euclidean(2);
  manifold.append(sphere, 3);
  manifold.append(so2);
  manifold.append(so3);
  const int k = manifold.tangent_dimension();
  REQUIRE(g.rows() == k);
  REQUIRE(H.rows() == k);
  REQUIRE(H.cols() == k);

  // The cost at the retraction Rₓ(p)
  auto f = [&](const Eigen::VectorX<T>& p) {
    Eigen::VectorX<T> y = manifold.retraction(x, T(1), p);
    return cost(y);
  };

  // Central differences have O(h²) truncation plus O(ε/h) rounding error, which
  // h = ∛ε balances at O(ε^(2/3))
  const T h = cbrt(ε);
  for (int i = 0; i < k; ++i) {
    Eigen::VectorX<T> e_i = Eigen::VectorX<T>::Zero(k);
    e_i[i] = h;
    CHECK_THAT((f(e_i) - f(-e_i)) / (T(2) * h), WithinAbs(g[i], T(10) * h * h));
  }

  // Mixed second differences have O(h²) truncation plus O(ε/h²) rounding error,
  // which h = ∜ε balances at O(√ε)
  const T h2 = sqrt(sqrt(ε));
  for (int i = 0; i < k; ++i) {
    for (int j = 0; j < k; ++j) {
      Eigen::VectorX<T> e_i = Eigen::VectorX<T>::Zero(k);
      Eigen::VectorX<T> e_j = Eigen::VectorX<T>::Zero(k);
      e_i[i] = h2;
      e_j[j] = h2;
      T d2 = (f(e_i + e_j) - f(e_i - e_j) - f(-e_i + e_j) + f(-e_i - e_j)) /
             (T(4) * h2 * h2);
      CHECK_THAT(d2, WithinAbs(H(i, j), T(50) * sqrt(ε)));
    }
  }
}

TEMPLATE_TEST_CASE("Problem - Line3 derivatives match finite differences",
                   "[Problem][Manifold]", SCALAR_TYPES) {
  using T = TestType;
  using std::cbrt;
  using std::sqrt;

  constexpr T ε = std::numeric_limits<T>::epsilon();

  // A cost in the line's direction d and closest point o whose gradient is
  // small enough that the problem isn't scaled
  auto cost = [](const auto& d, const auto& o) {
    return T(0.3) * d[0] - T(0.2) * d[1] * o[2] + T(0.5) * o[0] * o[1] +
           T(0.4) * d[2] * d[2] * o[0] - T(0.6) * o[2] * o[2];
  };

  slp::Problem<T> problem;
  auto line = problem.line3_decision_variable();
  line.set_value(Eigen::Vector3<T>{T(0.4), T(-0.7), T(0.2)},
                 Eigen::Vector3<T>{T(0.3), T(-0.5), T(0.8)});

  problem.minimize(cost(slp::RealVector<T>{line.direction()},
                        line.closest_point_to_origin()));

  Eigen::VectorX<T> x;
  Eigen::VectorX<T> g;
  Eigen::MatrixX<T> H;
  problem.add_callback([&](const slp::IterationInfo<T>& info) {
    x = info.x;
    g = info.g;
    H = Eigen::SparseMatrix<T>{info.H.template selfadjointView<Eigen::Lower>()};
    return slp::ControlFlow::BREAK;
  });

  CHECK(problem.solve() == slp::ExitStatus::CALLBACK_REQUESTED_STOP);

  constexpr slp::DirectionFrameManifold<T> direction_frame;
  slp::ProductManifold<T> manifold;
  manifold.append(direction_frame);
  manifold.append_euclidean(2);
  const int k = manifold.tangent_dimension();
  REQUIRE(g.rows() == k);
  REQUIRE(H.rows() == k);
  REQUIRE(H.cols() == k);

  // The cost at the retraction Rₓ(p), whose ambient coordinates are the
  // frame's quaternion q and the offset (a, b)
  auto f = [&](const Eigen::VectorX<T>& p) {
    Eigen::VectorX<T> y = manifold.retraction(x, T(1), p);
    Eigen::Quaternion<T> q{y[0], y[1], y[2], y[3]};
    Eigen::Vector3<T> d = q * Eigen::Vector3<T>::UnitZ();
    Eigen::Vector3<T> o = q * Eigen::Vector3<T>{y[4], y[5], T(0)};
    return cost(d, o);
  };

  // Central differences have O(h²) truncation plus O(ε/h) rounding error, which
  // h = ∛ε balances at O(ε^(2/3))
  const T h = cbrt(ε);
  for (int i = 0; i < k; ++i) {
    Eigen::VectorX<T> e_i = Eigen::VectorX<T>::Zero(k);
    e_i[i] = h;
    CHECK_THAT((f(e_i) - f(-e_i)) / (T(2) * h), WithinAbs(g[i], T(10) * h * h));
  }

  // Mixed second differences have O(h²) truncation plus O(ε/h²) rounding error,
  // which h = ∜ε balances at O(√ε)
  const T h2 = sqrt(sqrt(ε));
  for (int i = 0; i < k; ++i) {
    for (int j = 0; j < k; ++j) {
      Eigen::VectorX<T> e_i = Eigen::VectorX<T>::Zero(k);
      Eigen::VectorX<T> e_j = Eigen::VectorX<T>::Zero(k);
      e_i[i] = h2;
      e_j[j] = h2;
      T d2 = (f(e_i + e_j) - f(e_i - e_j) - f(-e_i + e_j) + f(-e_i - e_j)) /
             (T(4) * h2 * h2);
      CHECK_THAT(d2, WithinAbs(H(i, j), T(50) * sqrt(ε)));
    }
  }
}
