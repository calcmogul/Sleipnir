// Copyright (c) Sleipnir contributors

#include <cmath>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <gch/small_vector.hpp>
#include <sleipnir/autodiff/matrix.hpp>
#include <sleipnir/autodiff/pose3.hpp>
#include <sleipnir/autodiff/real.hpp>
#include <sleipnir/autodiff/rotation3.hpp>
#include <sleipnir/autodiff/unit_vector.hpp>
#include <sleipnir/optimization/problem.hpp>
#include <sleipnir/optimization/solver/exit_status.hpp>

#include "catch_matchers.hpp"
#include "catch_string_converters.hpp"
#include "scalar_types.hpp"
#include "tolerance.hpp"

namespace {

// Returns the entries of a pose's homogeneous matrix above its last row
template <typename T>
slp::RealVector<T> pose_entries(const slp::RealMatrix<T>& matrix) {
  gch::small_vector<slp::Real<T>> entries;
  for (int row = 0; row < matrix.rows() - 1; ++row) {
    for (int col = 0; col < matrix.cols(); ++col) {
      entries.push_back(matrix[row, col]);
    }
  }
  return slp::RealVector<T>{entries};
}

// Returns the outputs' sensitivity to the parameters from central differences,
// re-solving the problem at each perturbed parameter value. The problem is
// re-solved at the original parameter values afterward.
template <typename T>
Eigen::MatrixX<T> finite_difference_sensitivity(slp::Problem<T>& problem,
                                                slp::RealVector<T>& outputs,
                                                slp::RealVector<T>& parameters,
                                                T h) {
  const Eigen::VectorX<T> p = parameters.value();
  Eigen::MatrixX<T> S(outputs.rows(), parameters.rows());
  for (int j = 0; j < parameters.rows(); ++j) {
    Eigen::VectorX<T> p_plus = p;
    p_plus[j] += h;
    parameters.set_value(p_plus);
    REQUIRE(problem.solve() == slp::ExitStatus::SUCCESS);
    const Eigen::VectorX<T> o_plus = outputs.value();

    Eigen::VectorX<T> p_minus = p;
    p_minus[j] -= h;
    parameters.set_value(p_minus);
    REQUIRE(problem.solve() == slp::ExitStatus::SUCCESS);
    const Eigen::VectorX<T> o_minus = outputs.value();

    S.col(j) = (o_plus - o_minus) / (T(2) * h);
  }
  parameters.set_value(p);
  REQUIRE(problem.solve() == slp::ExitStatus::SUCCESS);
  return S;
}

}  // namespace

TEMPLATE_TEST_CASE("Problem sensitivity - Unconstrained", "[Problem]",
                   SCALAR_TYPES) {
  using T = TestType;

  slp::Problem<T> problem;

  auto x = problem.real_decision_variable();
  auto y = problem.real_decision_variable();
  auto p = problem.real_parameter();
  p.set_value(T(1.5));

  // x = p and y = 2p
  problem.minimize((x - p) * (x - p) + (y - T(2) * p) * (y - T(2) * p));

  REQUIRE(problem.solve({.diagnostics = true}) == slp::ExitStatus::SUCCESS);

  const auto S = problem.sensitivity({{x}, {y}, {x - p}}, p);
  REQUIRE(S);
  CHECK(S->rows() == 3);
  CHECK(S->cols() == 1);
  CHECK_THAT((*S)(0, 0), WithinAbs(T(1), solution_tolerance<T>(1)));
  CHECK_THAT((*S)(1, 0), WithinAbs(T(2), solution_tolerance<T>(1)));
  CHECK_THAT((*S)(2, 0), WithinAbs(T(0), solution_tolerance<T>(1)));
}

TEMPLATE_TEST_CASE("Problem sensitivity - Linear equality constraint",
                   "[Problem]", SCALAR_TYPES) {
  using T = TestType;

  slp::Problem<T> problem;

  auto x = problem.real_decision_variable();
  auto y = problem.real_decision_variable();
  auto p = problem.real_parameter();
  p.set_value(T(2));

  // x = y = p/2
  problem.minimize(x * x + y * y);
  problem.subject_to(x + y == p);

  REQUIRE(problem.solve({.diagnostics = true}) == slp::ExitStatus::SUCCESS);

  const auto S = problem.sensitivity({{x}, {y}}, p);
  REQUIRE(S);
  CHECK_THAT((*S)(0, 0), WithinAbs(T(0.5), solution_tolerance<T>(1)));
  CHECK_THAT((*S)(1, 0), WithinAbs(T(0.5), solution_tolerance<T>(1)));
}

TEMPLATE_TEST_CASE("Problem sensitivity - Nonlinear equality constraint",
                   "[Problem]", SCALAR_TYPES) {
  using T = TestType;

  slp::Problem<T> problem;

  auto x = problem.real_decision_variable();
  auto y = problem.real_decision_variable();
  x.set_value(T(1));
  y.set_value(T(1));
  auto p = problem.real_parameter();
  p.set_value(T(4));

  // x = y = √p
  problem.minimize(x * x + y * y);
  problem.subject_to(x * y == p);

  REQUIRE(problem.solve({.diagnostics = true}) == slp::ExitStatus::SUCCESS);

  // d√p/dp = 1/(2√p)
  const auto S = problem.sensitivity({{x}, {y}, {x + y}}, p);
  REQUIRE(S);
  CHECK_THAT((*S)(0, 0), WithinAbs(T(0.25), solution_tolerance<T>(1)));
  CHECK_THAT((*S)(1, 0), WithinAbs(T(0.25), solution_tolerance<T>(1)));
  CHECK_THAT((*S)(2, 0), WithinAbs(T(0.5), solution_tolerance<T>(1)));
}

TEMPLATE_TEST_CASE("Problem sensitivity - Active inequality constraint",
                   "[Problem]", SCALAR_TYPES) {
  using T = TestType;

  slp::Problem<T> problem;

  auto x = problem.real_decision_variable();
  auto p = problem.real_parameter();
  p.set_value(T(1));

  // The bound is active, so x = p
  problem.minimize((x - T(2)) * (x - T(2)));
  problem.subject_to(x <= p);

  REQUIRE(problem.solve({.diagnostics = true}) == slp::ExitStatus::SUCCESS);

  const auto S = problem.sensitivity({{x}}, p);
  REQUIRE(S);
  CHECK_THAT((*S)(0, 0), WithinAbs(T(1), solution_tolerance<T>(1)));
}

TEMPLATE_TEST_CASE("Problem sensitivity - Inactive inequality constraint",
                   "[Problem]", SCALAR_TYPES) {
  using T = TestType;

  slp::Problem<T> problem;

  auto x = problem.real_decision_variable();
  auto p = problem.real_parameter();
  p.set_value(T(3));

  // The bound is inactive, so x = 2 regardless of p
  problem.minimize((x - T(2)) * (x - T(2)));
  problem.subject_to(x <= p);

  REQUIRE(problem.solve({.diagnostics = true}) == slp::ExitStatus::SUCCESS);

  const auto S = problem.sensitivity({{x}}, p);
  REQUIRE(S);
  CHECK_THAT((*S)(0, 0), WithinAbs(T(0), solution_tolerance<T>(1)));
}

TEMPLATE_TEST_CASE("Problem sensitivity - Nonlinear inequality constraint",
                   "[Problem]", SCALAR_TYPES) {
  using T = TestType;

  slp::Problem<T> problem;

  auto x = problem.real_decision_variable(2);
  auto p = problem.real_parameter(2);
  p.set_value(Eigen::Vector<T, 2>{T(2), T(1)});

  // The closest point to p in the unit disk is p/‖p‖ when ‖p‖ > 1
  problem.minimize((x - p).squared_norm());
  problem.subject_to(x.squared_norm() <= T(1));

  REQUIRE(problem.solve({.diagnostics = true}) == slp::ExitStatus::SUCCESS);

  // d(p/‖p‖)/dp = (I − uuᵀ)/‖p‖ where u = p/‖p‖
  const Eigen::Vector<T, 2> p_value{T(2), T(1)};
  const Eigen::Vector<T, 2> u = p_value.normalized();
  const Eigen::Matrix<T, 2, 2> expected =
      (Eigen::Matrix<T, 2, 2>::Identity() - u * u.transpose()) / p_value.norm();

  const auto S = problem.sensitivity(x, p);
  REQUIRE(S);
  for (int row = 0; row < 2; ++row) {
    for (int col = 0; col < 2; ++col) {
      CHECK_THAT((*S)(row, col),
                 WithinAbs(expected(row, col), solution_tolerance<T>(1)));
    }
  }
}

TEMPLATE_TEST_CASE("Problem sensitivity - Least squares", "[Problem]",
                   SCALAR_TYPES) {
  using T = TestType;

  slp::Problem<T> problem;

  // Fit the line y = at + b to measurements
  auto a = problem.real_decision_variable();
  auto b = problem.real_decision_variable();
  auto y = problem.real_parameter(4);
  y.set_value(Eigen::Vector<T, 4>{T(1), T(3), T(4), T(7)});

  Eigen::Matrix<T, 4, 2> A;
  A << T(0), T(1), T(1), T(1), T(2), T(1), T(3), T(1);

  slp::Real<T> J = T(0);
  for (int i = 0; i < 4; ++i) {
    auto r = A(i, 0) * a + A(i, 1) * b - y[i];
    J += r * r;
  }
  problem.minimize(J);

  REQUIRE(problem.solve({.diagnostics = true}) == slp::ExitStatus::SUCCESS);

  // The least squares solution is (AᵀA)⁻¹Aᵀy, so its sensitivity to the
  // measurements is (AᵀA)⁻¹Aᵀ. A measurement covariance Σ propagates to the
  // solution as SΣSᵀ.
  const Eigen::Matrix<T, 2, 4> expected =
      (A.transpose() * A).inverse() * A.transpose();

  const auto S = problem.sensitivity({{a}, {b}}, y);
  REQUIRE(S);
  for (int row = 0; row < 2; ++row) {
    for (int col = 0; col < 4; ++col) {
      CHECK_THAT((*S)(row, col),
                 WithinAbs(expected(row, col), solution_tolerance<T>(1)));
    }
  }
}

TEMPLATE_TEST_CASE("Problem sensitivity - Rotation2", "[Problem]",
                   SCALAR_TYPES) {
  using T = TestType;
  using std::cos;
  using std::sin;

  slp::Problem<T> problem;

  auto R = problem.rotation2_decision_variable();
  auto p = problem.real_parameter();
  p.set_value(T(0.5));

  // R is the rotation by p
  problem.minimize((R.cos() - slp::cos(p)) * (R.cos() - slp::cos(p)) +
                   (R.sin() - slp::sin(p)) * (R.sin() - slp::sin(p)));

  REQUIRE(problem.solve({.diagnostics = true}) == slp::ExitStatus::SUCCESS);

  const auto S = problem.sensitivity({{R.cos()}, {R.sin()}}, p);
  REQUIRE(S);
  CHECK_THAT((*S)(0, 0), WithinAbs(-sin(T(0.5)), solution_tolerance<T>(1)));
  CHECK_THAT((*S)(1, 0), WithinAbs(cos(T(0.5)), solution_tolerance<T>(1)));
}

TEMPLATE_TEST_CASE("Problem sensitivity - Pose2", "[Problem]", SCALAR_TYPES) {
  using T = TestType;

  slp::Problem<T> problem;

  auto pose = problem.pose2_decision_variable();

  // Landmarks in the body frame, and noisy measurements of them in the world
  // frame from the pose with translation (1, −0.5) and rotation 0.3 rad
  const Eigen::Matrix<T, 2, 3> landmarks{{T(1), T(0), T(-1)},
                                         {T(0), T(2), T(1)}};
  auto measurements = problem.real_parameter(6);
  measurements.set_value(Eigen::Vector<T, 6>{T(1.96), T(-0.19), T(0.39),
                                             T(1.42), T(-0.24), T(0.15)});

  slp::Real<T> J = T(0);
  for (int i = 0; i < 3; ++i) {
    slp::RealVector<T> measurement{{measurements[2 * i]},
                                   {measurements[2 * i + 1]}};
    J += (pose * slp::RealVector<T>{landmarks.col(i)} - measurement)
             .squared_norm();
  }
  problem.minimize(J);

  REQUIRE(problem.solve({.diagnostics = true}) == slp::ExitStatus::SUCCESS);

  auto outputs = pose_entries(pose.to_matrix());
  const auto S = problem.sensitivity(outputs, measurements);
  REQUIRE(S);

  // Central differences have the solver's error divided by h, plus O(h²)
  // truncation error
  constexpr T h(1e-3);
  const auto expected =
      finite_difference_sensitivity(problem, outputs, measurements, h);
  const T tolerance = solution_tolerance<T>(1) / h + h * h;
  for (int row = 0; row < expected.rows(); ++row) {
    for (int col = 0; col < expected.cols(); ++col) {
      CHECK_THAT((*S)(row, col), WithinAbs(expected(row, col), tolerance));
    }
  }
}

TEMPLATE_TEST_CASE("Problem sensitivity - Pose3", "[Problem]", SCALAR_TYPES) {
  using T = TestType;

  slp::Problem<T> problem;

  auto pose = problem.pose3_decision_variable();

  // Landmarks in the body frame, and noisy measurements of them in the world
  // frame
  const Eigen::Matrix<T, 3, 4> landmarks{{T(1), T(0), T(0), T(1)},
                                         {T(0), T(1), T(0), T(1)},
                                         {T(0), T(0), T(1), T(1)}};
  auto measurements = problem.real_parameter(12);
  measurements.set_value(Eigen::Vector<T, 12>{
      T(1.48), T(0.62), T(-0.31), T(0.83), T(1.29), T(-0.18), T(0.71), T(0.44),
      T(0.68), T(1.39), T(1.08), T(0.52)});

  slp::Real<T> J = T(0);
  for (int i = 0; i < 4; ++i) {
    slp::RealVector<T> measurement{{measurements[3 * i]},
                                   {measurements[3 * i + 1]},
                                   {measurements[3 * i + 2]}};
    J += (pose * slp::RealVector<T>{landmarks.col(i)} - measurement)
             .squared_norm();
  }
  problem.minimize(J);

  REQUIRE(problem.solve({.diagnostics = true}) == slp::ExitStatus::SUCCESS);

  auto outputs = pose_entries(pose.to_matrix());
  const auto S = problem.sensitivity(outputs, measurements);
  REQUIRE(S);

  // Central differences have the solver's error divided by h, plus O(h²)
  // truncation error
  constexpr T h(1e-3);
  const auto expected =
      finite_difference_sensitivity(problem, outputs, measurements, h);
  const T tolerance = solution_tolerance<T>(1) / h + h * h;
  for (int row = 0; row < expected.rows(); ++row) {
    for (int col = 0; col < expected.cols(); ++col) {
      CHECK_THAT((*S)(row, col), WithinAbs(expected(row, col), tolerance));
    }
  }

  // The pose's tangent coordinates are its translation, then its rotation
  // vector relative to the solution in its own frame. A measurement covariance
  // Σ propagates to the pose as SΣSᵀ in these coordinates.
  const auto S_pose = problem.sensitivity(pose, measurements);
  REQUIRE(S_pose);
  REQUIRE(S_pose->rows() == 6);

  const slp::Rotation3<T> solution{pose.rotation().value()};
  slp::RealVector<T> tangent_outputs =
      slp::block<T>({{pose.translation()},
                     {pose.rotation().relative_to(solution).to_vector()}});
  const auto expected_pose =
      finite_difference_sensitivity(problem, tangent_outputs, measurements, h);
  for (int row = 0; row < expected_pose.rows(); ++row) {
    for (int col = 0; col < expected_pose.cols(); ++col) {
      CHECK_THAT((*S_pose)(row, col),
                 WithinAbs(expected_pose(row, col), tolerance));
    }
  }

  // A pose computed from the solution, like a camera mounted on the body, has
  // the same coordinates relative to its value
  const slp::Pose3<T> camera_to_body{Eigen::Vector3<T>{T(0.2), T(0), T(0.5)},
                                     Eigen::Quaternion<T>{Eigen::AngleAxis<T>{
                                         T(0.3), Eigen::Vector3<T>::UnitY()}}};
  const auto camera = pose * camera_to_body;
  const auto S_camera = problem.sensitivity(camera, measurements);
  REQUIRE(S_camera);
  REQUIRE(S_camera->rows() == 6);

  const slp::Rotation3<T> camera_solution{
      slp::Rotation3<T>{camera.rotation()}.value()};
  slp::RealVector<T> camera_outputs = slp::block<T>(
      {{camera.translation()},
       {camera.rotation().relative_to(camera_solution).to_vector()}});
  const auto expected_camera =
      finite_difference_sensitivity(problem, camera_outputs, measurements, h);
  for (int row = 0; row < expected_camera.rows(); ++row) {
    for (int col = 0; col < expected_camera.cols(); ++col) {
      CHECK_THAT((*S_camera)(row, col),
                 WithinAbs(expected_camera(row, col), tolerance));
    }
  }
}

TEMPLATE_TEST_CASE("Problem sensitivity - Rotation3 parameter", "[Problem]",
                   SCALAR_TYPES) {
  using T = TestType;

  slp::Problem<T> problem;

  auto R = problem.rotation3_decision_variable();
  auto Q = problem.rotation3_parameter();
  Q.set_value(Eigen::Quaternion<T>{Eigen::AngleAxis<T>{
      T(0.5), Eigen::Vector3<T>{T(1), T(2), T(3)}.normalized()}});

  // R = Q
  problem.minimize(
      (R.w() - Q.w()) * (R.w() - Q.w()) + (R.x() - Q.x()) * (R.x() - Q.x()) +
      (R.y() - Q.y()) * (R.y() - Q.y()) + (R.z() - Q.z()) * (R.z() - Q.z()));

  REQUIRE(problem.solve({.diagnostics = true}) == slp::ExitStatus::SUCCESS);

  // R follows Q, so R's tangent coordinates move with Q's
  const auto S = problem.sensitivity(R, Q);
  REQUIRE(S);
  REQUIRE(S->rows() == 3);
  REQUIRE(S->cols() == 3);
  for (int row = 0; row < 3; ++row) {
    for (int col = 0; col < 3; ++col) {
      CHECK_THAT((*S)(row, col),
                 WithinAbs(row == col ? T(1) : T(0), solution_tolerance<T>(1)));
    }
  }
}

TEMPLATE_TEST_CASE("Problem sensitivity - Unit vector parameter", "[Problem]",
                   SCALAR_TYPES) {
  using T = TestType;

  slp::Problem<T> problem;

  auto u = problem.unit_vector_decision_variable(3);
  auto v = problem.unit_vector_parameter(3);
  const Eigen::Vector3<T> v_value{T(0), T(0.6), T(0.8)};
  v.set_value(v_value);

  // u = v
  problem.minimize(-u.dot(v));

  REQUIRE(problem.solve({.diagnostics = true}) == slp::ExitStatus::SUCCESS);

  // u follows v along the sphere, so the sensitivity's columns are v's tangent
  // basis: orthonormal and orthogonal to v
  const auto S = problem.sensitivity(slp::RealVector<T>{u}, v);
  REQUIRE(S);
  REQUIRE(S->rows() == 3);
  REQUIRE(S->cols() == 2);
  const Eigen::Matrix2<T> gram = S->transpose() * *S;
  CHECK_THAT(gram(0, 0), WithinAbs(T(1), solution_tolerance<T>(1)));
  CHECK_THAT(gram(0, 1), WithinAbs(T(0), solution_tolerance<T>(1)));
  CHECK_THAT(gram(1, 1), WithinAbs(T(1), solution_tolerance<T>(1)));
  const Eigen::RowVector2<T> v_dot_S = v_value.transpose() * *S;
  CHECK_THAT(v_dot_S[0], WithinAbs(T(0), solution_tolerance<T>(1)));
  CHECK_THAT(v_dot_S[1], WithinAbs(T(0), solution_tolerance<T>(1)));

  // In tangent coordinates, u's tangent basis and v's are both orthonormal, so
  // the sensitivity is orthogonal
  const auto S_local = problem.sensitivity(u, v);
  REQUIRE(S_local);
  REQUIRE(S_local->rows() == 2);
  REQUIRE(S_local->cols() == 2);
  const Eigen::Matrix2<T> local_gram = S_local->transpose() * *S_local;
  CHECK_THAT(local_gram(0, 0), WithinAbs(T(1), solution_tolerance<T>(1)));
  CHECK_THAT(local_gram(0, 1), WithinAbs(T(0), solution_tolerance<T>(1)));
  CHECK_THAT(local_gram(1, 1), WithinAbs(T(1), solution_tolerance<T>(1)));
}

TEMPLATE_TEST_CASE("Problem sensitivity - Output of only parameters",
                   "[Problem]", SCALAR_TYPES) {
  using T = TestType;

  slp::Problem<T> problem;

  auto x = problem.real_decision_variable();
  auto p = problem.real_parameter();
  p.set_value(T(2));

  problem.minimize((x - p) * (x - p));

  REQUIRE(problem.solve({.diagnostics = true}) == slp::ExitStatus::SUCCESS);

  // d(p³)/dp = 3p²
  const auto S =
      problem.sensitivity(slp::RealVector<T>{p * p * p}, slp::RealVector<T>{p});
  REQUIRE(S);
  CHECK((*S)(0, 0) == T(12));
}

TEMPLATE_TEST_CASE("Problem sensitivity - Line2 parameter", "[Problem]",
                   SCALAR_TYPES) {
  using T = TestType;

  slp::Problem<T> problem;

  auto x = problem.line2_decision_variable();
  auto y = problem.line2_parameter();
  y.set_value(Eigen::Vector2<T>{T(0.5), T(1)}, Eigen::Vector2<T>{T(2), T(1)});

  // x = y
  problem.minimize(
      (slp::RealVector<T>{x.direction()} - slp::RealVector<T>{y.direction()})
          .squared_norm() +
      (x.closest_point_to_origin() - y.closest_point_to_origin())
          .squared_norm());

  REQUIRE(problem.solve({.diagnostics = true}) == slp::ExitStatus::SUCCESS);

  // x follows y, so x's tangent coordinates move with y's
  const auto S = problem.sensitivity(x, y);
  REQUIRE(S);
  REQUIRE(S->rows() == 2);
  REQUIRE(S->cols() == 2);
  CHECK_THAT(*S, WithinAbs(Eigen::MatrixX<T>::Identity(2, 2),
                           solution_tolerance<T>(1)));
}

TEMPLATE_TEST_CASE("Problem sensitivity - Line3 parameter", "[Problem]",
                   SCALAR_TYPES) {
  using T = TestType;

  slp::Problem<T> problem;

  auto x = problem.line3_decision_variable();
  auto y = problem.line3_parameter();
  x.set_value(Eigen::Vector3<T>::Zero(), Eigen::Vector3<T>{T(-1), T(2), T(1)});
  y.set_value(Eigen::Vector3<T>{T(0.5), T(-1), T(0.3)},
              Eigen::Vector3<T>{T(1), T(1), T(2)});

  // x = y
  problem.minimize(
      (slp::RealVector<T>{x.direction()} - slp::RealVector<T>{y.direction()})
          .squared_norm() +
      (x.closest_point_to_origin() - y.closest_point_to_origin())
          .squared_norm());

  REQUIRE(problem.solve({.diagnostics = true}) == slp::ExitStatus::SUCCESS);

  // x follows y. Their tangent coordinates are in different orthonormal bases
  // of the same plane, so the sensitivity is orthogonal.
  const auto S = problem.sensitivity(x, y);
  REQUIRE(S);
  REQUIRE(S->rows() == 4);
  REQUIRE(S->cols() == 4);
  CHECK_THAT(
      Eigen::MatrixX<T>{S->transpose() * *S},
      WithinAbs(Eigen::MatrixX<T>::Identity(4, 4), solution_tolerance<T>(1)));
}

TEMPLATE_TEST_CASE("Problem sensitivity - No solution", "[Problem]",
                   SCALAR_TYPES) {
  using T = TestType;

  slp::Problem<T> problem;

  auto x = problem.real_decision_variable();
  auto p = problem.real_parameter();

  problem.minimize((x - p) * (x - p));

  CHECK_FALSE(problem.sensitivity({{x}}, p));
}

TEMPLATE_TEST_CASE("Problem sensitivity - Dependent constraints", "[Problem]",
                   SCALAR_TYPES) {
  using T = TestType;

  slp::Problem<T> problem;

  auto x = problem.real_decision_variable();
  auto y = problem.real_decision_variable();
  auto p = problem.real_parameter();
  p.set_value(T(2));

  // The constraint gradients are linearly dependent, so the duals and the
  // derivative aren't unique
  problem.minimize(x * x + y * y);
  problem.subject_to(x + y == p);
  problem.subject_to(T(2) * x + T(2) * y == T(2) * p);

  REQUIRE(problem.solve({.diagnostics = true}) == slp::ExitStatus::SUCCESS);

  CHECK_FALSE(problem.sensitivity({{x}, {y}}, p));
}

TEMPLATE_TEST_CASE("Problem sensitivity - Flat cost", "[Problem]",
                   SCALAR_TYPES) {
  using T = TestType;

  slp::Problem<T> problem;

  auto x = problem.real_decision_variable();
  auto y = problem.real_decision_variable();
  auto p = problem.real_parameter();
  p.set_value(T(2));

  // The cost only depends on x + y, so the second-order sufficient conditions
  // fail and the derivative isn't unique
  problem.minimize((x + y - p) * (x + y - p));

  REQUIRE(problem.solve({.diagnostics = true}) == slp::ExitStatus::SUCCESS);

  CHECK_FALSE(problem.sensitivity({{x}, {y}}, p));
}
