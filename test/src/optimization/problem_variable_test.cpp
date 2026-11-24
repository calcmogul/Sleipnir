// Copyright (c) Sleipnir contributors

#include <cmath>
#include <complex>
#include <limits>

#include <Eigen/Core>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers.hpp>
#include <sleipnir/autodiff/complex.hpp>
#include <sleipnir/autodiff/expression_type.hpp>
#include <sleipnir/autodiff/hessian.hpp>
#include <sleipnir/autodiff/jacobian.hpp>
#include <sleipnir/autodiff/matrix.hpp>
#include <sleipnir/autodiff/real.hpp>
#include <sleipnir/autodiff/slice.hpp>
#include <sleipnir/autodiff/unit_vector.hpp>
#include <sleipnir/optimization/problem.hpp>
#include <sleipnir/optimization/solver/exit_status.hpp>
#include <sleipnir/optimization/solver/iteration_info.hpp>

#include "catch_matchers.hpp"
#include "catch_string_converters.hpp"
#include "scalar_types.hpp"
#include "tolerance.hpp"

TEMPLATE_TEST_CASE("Problem decision variable - T init assign", "[Problem]",
                   SCALAR_TYPES) {
  using T = TestType;

  slp::Problem<T> problem;

  // T zero init
  auto x = problem.real_decision_variable();
  CHECK(x.value() == T(0));

  // T assignment
  x.set_value(T(1));
  CHECK(x.value() == T(1));
  x.set_value(T(2));
  CHECK(x.value() == T(2));
}

#ifdef FLOATING_POINT_SCALAR_TYPES
TEMPLATE_TEST_CASE("Problem decision variable - Complex init assign",
                   "[Problem]", FLOATING_POINT_SCALAR_TYPES) {
  using T = TestType;
  using C = std::complex<T>;

  slp::Problem<T> problem;

  // Complex zero init
  auto x = problem.complex_decision_variable();
  CHECK(x.value() == C{T(0), T(0)});

  // Complex assignment
  x.set_value(C{T(1), T(2)});
  CHECK(x.value() == C{T(1), T(2)});
  x.set_value(C{T(3), T(-4)});
  CHECK(x.value() == C{T(3), T(-4)});
}
#endif

TEMPLATE_TEST_CASE("Problem decision variable - Vector init assign",
                   "[Problem]", SCALAR_TYPES) {
  using T = TestType;

  slp::Problem<T> problem;

  // Vector zero init
  auto y = problem.real_decision_variable(2);
  CHECK(y.value(0) == T(0));
  CHECK(y.value(1) == T(0));

  // Vector assignment
  y[0].set_value(T(1));
  y[1].set_value(T(2));
  CHECK(y.value(0) == T(1));
  CHECK(y.value(1) == T(2));
  y[0].set_value(T(3));
  y[1].set_value(T(4));
  CHECK(y.value(0) == T(3));
  CHECK(y.value(1) == T(4));
}

#ifdef FLOATING_POINT_SCALAR_TYPES
TEMPLATE_TEST_CASE("Problem decision variable - Complex vector init assign",
                   "[Problem]", FLOATING_POINT_SCALAR_TYPES) {
  using T = TestType;
  using C = std::complex<T>;

  slp::Problem<T> problem;

  // ComplexVector zero init
  auto y = problem.complex_decision_variable(2);
  CHECK(y.value(0) == C{T(0), T(0)});
  CHECK(y.value(1) == C{T(0), T(0)});

  // ComplexVector assignment
  y[0].set_value(C{T(1), T(-1)});
  y[1].set_value(C{T(2), T(1)});
  CHECK(y.value(0) == C{T(1), T(-1)});
  CHECK(y.value(1) == C{T(2), T(1)});
  y[0].set_value(C{T(3), T(0)});
  y[1].set_value(C{T(0), T(4)});
  CHECK(y.value(0) == C{T(3), T(0)});
  CHECK(y.value(1) == C{T(0), T(4)});
}
#endif

TEMPLATE_TEST_CASE("Problem decision variable - Static matrix init assign",
                   "[Problem]", SCALAR_TYPES) {
  using T = TestType;

  slp::Problem<T> problem;

  // RealMatrix zero init
  auto z = problem.real_decision_variable(3, 2);
  CHECK(z.value(0, 0) == T(0));
  CHECK(z.value(0, 1) == T(0));
  CHECK(z.value(1, 0) == T(0));
  CHECK(z.value(1, 1) == T(0));
  CHECK(z.value(2, 0) == T(0));
  CHECK(z.value(2, 1) == T(0));

  // RealMatrix assignment; element comparison
  z.set_value(Eigen::Matrix<T, 3, 2>{{T(1), T(2)}, {T(3), T(4)}, {T(5), T(6)}});
  CHECK(z.value(0, 0) == T(1));
  CHECK(z.value(0, 1) == T(2));
  CHECK(z.value(1, 0) == T(3));
  CHECK(z.value(1, 1) == T(4));
  CHECK(z.value(2, 0) == T(5));
  CHECK(z.value(2, 1) == T(6));

  // RealMatrix assignment; matrix comparison
  {
    Eigen::Matrix<T, 3, 2> expected{
        {T(7), T(8)}, {T(9), T(10)}, {T(11), T(12)}};
    z.set_value(expected);
    CHECK(z.value() == expected);
  }

  // Block assignment
  z.block(0, 0, 2, 1).set_value(Eigen::Vector2<T>{{T(1)}, {T(1)}});
  CHECK(z.value() ==
        Eigen::Matrix<T, 3, 2>{{T(1), T(8)}, {T(1), T(10)}, {T(11), T(12)}});

  // Vector slice assignment
  z.col(0)[slp::first(2)].set_value(Eigen::Vector2<T>{{T(2)}, {T(2)}});
  CHECK(z.value() ==
        Eigen::Matrix<T, 3, 2>{{T(2), T(8)}, {T(2), T(10)}, {T(11), T(12)}});
}

#ifdef FLOATING_POINT_SCALAR_TYPES
TEMPLATE_TEST_CASE(
    "Problem decision variable - Complex static matrix init assign",
    "[Problem]", FLOATING_POINT_SCALAR_TYPES) {
  using T = TestType;
  using C = std::complex<T>;

  slp::Problem<T> problem;

  // ComplexMatrix zero init
  auto z = problem.complex_decision_variable(3, 2);
  CHECK(z.value(0, 0) == C{T(0), T(0)});
  CHECK(z.value(0, 1) == C{T(0), T(0)});
  CHECK(z.value(1, 0) == C{T(0), T(0)});
  CHECK(z.value(1, 1) == C{T(0), T(0)});
  CHECK(z.value(2, 0) == C{T(0), T(0)});
  CHECK(z.value(2, 1) == C{T(0), T(0)});

  // ComplexMatrix assignment; element comparison
  z.set_value(Eigen::Matrix<C, 3, 2>{{C{T(1), T(-1)}, C{T(2), T(0)}},
                                     {C{T(3), T(1)}, C{T(0), T(4)}},
                                     {C{T(5), T(5)}, C{T(6), T(-6)}}});
  CHECK(z.value(0, 0) == C{T(1), T(-1)});
  CHECK(z.value(0, 1) == C{T(2), T(0)});
  CHECK(z.value(1, 0) == C{T(3), T(1)});
  CHECK(z.value(1, 1) == C{T(0), T(4)});
  CHECK(z.value(2, 0) == C{T(5), T(5)});
  CHECK(z.value(2, 1) == C{T(6), T(-6)});

  // ComplexMatrix assignment; matrix comparison
  {
    Eigen::Matrix<C, 3, 2> expected{{C{T(7), T(0)}, C{T(8), T(1)}},
                                    {C{T(9), T(-2)}, C{T(10), T(0)}},
                                    {C{T(11), T(3)}, C{T(12), T(0)}}};
    z.set_value(expected);
    CHECK(z.value() == expected);
  }

  // Block assignment
  z.block(0, 0, 2, 1)
      .set_value(Eigen::Vector2<C>{{C{T(1), T(1)}}, {C{T(1), T(1)}}});
  CHECK(z.value() == Eigen::Matrix<C, 3, 2>{{C{T(1), T(1)}, C{T(8), T(1)}},
                                            {C{T(1), T(1)}, C{T(10), T(0)}},
                                            {C{T(11), T(3)}, C{T(12), T(0)}}});

  // Vector slice assignment
  z.col(0)[slp::first(2)].set_value(
      Eigen::Vector2<C>{{C{T(2), T(-2)}}, {C{T(2), T(-2)}}});
  CHECK(z.value() == Eigen::Matrix<C, 3, 2>{{C{T(2), T(-2)}, C{T(8), T(1)}},
                                            {C{T(2), T(-2)}, C{T(10), T(0)}},
                                            {C{T(11), T(3)}, C{T(12), T(0)}}});
}
#endif

TEMPLATE_TEST_CASE("Problem decision variable - Dynamic matrix init assign",
                   "[Problem]", SCALAR_TYPES) {
  using T = TestType;

  slp::Problem<T> problem;

  // RealMatrix zero init
  auto z = problem.real_decision_variable(3, 2);
  CHECK(z.value(0, 0) == T(0));
  CHECK(z.value(0, 1) == T(0));
  CHECK(z.value(1, 0) == T(0));
  CHECK(z.value(1, 1) == T(0));
  CHECK(z.value(2, 0) == T(0));
  CHECK(z.value(2, 1) == T(0));

  // RealMatrix assignment; element comparison
  z.set_value(Eigen::MatrixX<T>{{T(1), T(2)}, {T(3), T(4)}, {T(5), T(6)}});
  CHECK(z.value(0, 0) == T(1));
  CHECK(z.value(0, 1) == T(2));
  CHECK(z.value(1, 0) == T(3));
  CHECK(z.value(1, 1) == T(4));
  CHECK(z.value(2, 0) == T(5));
  CHECK(z.value(2, 1) == T(6));

  // RealMatrix assignment; matrix comparison
  Eigen::MatrixX<T> expected{{T(7), T(8)}, {T(9), T(10)}, {T(11), T(12)}};
  z.set_value(expected);
  CHECK(z.value() == expected);

  // Block assignment
  z.block(0, 0, 2, 1).set_value(Eigen::MatrixX<T>{{T(1)}, {T(1)}});
  CHECK(z.value() ==
        Eigen::MatrixX<T>{{T(1), T(8)}, {T(1), T(10)}, {T(11), T(12)}});

  // Vector slice assignment
  z.col(0)[slp::first(2)].set_value(Eigen::MatrixX<T>{{T(2)}, {T(2)}});
  CHECK(z.value() ==
        Eigen::MatrixX<T>{{T(2), T(8)}, {T(2), T(10)}, {T(11), T(12)}});
}

#ifdef FLOATING_POINT_SCALAR_TYPES
TEMPLATE_TEST_CASE(
    "Problem decision variable - Complex dynamic matrix init assign",
    "[Problem]", FLOATING_POINT_SCALAR_TYPES) {
  using T = TestType;
  using C = std::complex<T>;

  slp::Problem<T> problem;

  // ComplexMatrix zero init
  auto z = problem.complex_decision_variable(3, 2);
  CHECK(z.value(0, 0) == C{T(0), T(0)});
  CHECK(z.value(0, 1) == C{T(0), T(0)});
  CHECK(z.value(1, 0) == C{T(0), T(0)});
  CHECK(z.value(1, 1) == C{T(0), T(0)});
  CHECK(z.value(2, 0) == C{T(0), T(0)});
  CHECK(z.value(2, 1) == C{T(0), T(0)});

  // ComplexMatrix assignment; element comparison
  z.set_value(Eigen::MatrixX<C>{{C{T(1), T(-1)}, C{T(2), T(0)}},
                                {C{T(3), T(1)}, C{T(0), T(4)}},
                                {C{T(5), T(5)}, C{T(6), T(-6)}}});
  CHECK(z.value(0, 0) == C{T(1), T(-1)});
  CHECK(z.value(0, 1) == C{T(2), T(0)});
  CHECK(z.value(1, 0) == C{T(3), T(1)});
  CHECK(z.value(1, 1) == C{T(0), T(4)});
  CHECK(z.value(2, 0) == C{T(5), T(5)});
  CHECK(z.value(2, 1) == C{T(6), T(-6)});

  // ComplexMatrix assignment; matrix comparison
  Eigen::MatrixX<C> expected{{C{T(7), T(0)}, C{T(8), T(1)}},
                             {C{T(9), T(-2)}, C{T(10), T(0)}},
                             {C{T(11), T(3)}, C{T(12), T(0)}}};
  z.set_value(expected);
  CHECK(z.value() == expected);

  // Block assignment
  z.block(0, 0, 2, 1)
      .set_value(Eigen::MatrixX<C>{{C{T(1), T(1)}}, {C{T(1), T(1)}}});
  CHECK(z.value() == Eigen::MatrixX<C>{{C{T(1), T(1)}, C{T(8), T(1)}},
                                       {C{T(1), T(1)}, C{T(10), T(0)}},
                                       {C{T(11), T(3)}, C{T(12), T(0)}}});

  // Vector slice assignment
  z.col(0)[slp::first(2)].set_value(
      Eigen::MatrixX<C>{{C{T(2), T(-2)}}, {C{T(2), T(-2)}}});
  CHECK(z.value() == Eigen::MatrixX<C>{{C{T(2), T(-2)}, C{T(8), T(1)}},
                                       {C{T(2), T(-2)}, C{T(10), T(0)}},
                                       {C{T(11), T(3)}, C{T(12), T(0)}}});
}
#endif

TEMPLATE_TEST_CASE("Problem parameter - Init assign", "[Problem]",
                   SCALAR_TYPES) {
  using T = TestType;

  slp::Problem<T> problem;

  auto p = problem.real_parameter();
  CHECK(p.type() == slp::ExpressionType::PARAMETER);
  CHECK(p.value() == T(0));
  p.set_value(T(2));
  CHECK(p.value() == T(2));

  auto P = problem.real_parameter(2, 3);
  CHECK(P.rows() == 2);
  CHECK(P.cols() == 3);
  for (const auto& elem : P) {
    CHECK(elem.type() == slp::ExpressionType::PARAMETER);
  }
  P.set_value(Eigen::Matrix<T, 2, 3>{{T(1), T(2), T(3)}, {T(4), T(5), T(6)}});
  CHECK(P.value(1, 2) == T(6));
}

#ifdef FLOATING_POINT_SCALAR_TYPES
TEMPLATE_TEST_CASE("Problem parameter - Complex init assign", "[Problem]",
                   FLOATING_POINT_SCALAR_TYPES) {
  using T = TestType;
  using C = std::complex<T>;

  slp::Problem<T> problem;

  auto p = problem.complex_parameter();
  CHECK(p.type() == slp::ExpressionType::PARAMETER);
  CHECK(p.value() == C{T(0), T(0)});
  p.set_value(C{T(2), T(-1)});
  CHECK(p.value() == C{T(2), T(-1)});

  auto P = problem.complex_parameter(2, 3);
  CHECK(P.rows() == 2);
  CHECK(P.cols() == 3);
  for (const auto& elem : P) {
    CHECK(elem.type() == slp::ExpressionType::PARAMETER);
  }
  P.set_value(
      Eigen::Matrix<C, 2, 3>{{C{T(1), T(0)}, C{T(2), T(0)}, C{T(3), T(0)}},
                             {C{T(4), T(0)}, C{T(5), T(0)}, C{T(6), T(-6)}}});
  CHECK(P.value(1, 2) == C{T(6), T(-6)});
}
#endif

TEMPLATE_TEST_CASE("Problem parameter - Expression types", "[Problem]",
                   SCALAR_TYPES) {
  using T = TestType;
  using enum slp::ExpressionType;

  slp::Problem<T> problem;

  auto p = problem.real_parameter();
  auto x = problem.real_decision_variable();

  CHECK((T(2) * p).type() == PARAMETER);
  CHECK((p + T(1)).type() == PARAMETER);
  CHECK((p * p).type() == PARAMETER);
  CHECK((T(1) / p).type() == PARAMETER);
  CHECK((-p).type() == PARAMETER);
  CHECK(slp::pow(p, T(2)).type() == PARAMETER);
  CHECK(slp::pow(p, p).type() == PARAMETER);
  CHECK(slp::sin(p).type() == PARAMETER);
  CHECK(slp::sqrt(p).type() == PARAMETER);
  CHECK(slp::atan2(p, slp::Real{T(1)}).type() == PARAMETER);
  CHECK(slp::hypot(p, p, p).type() == PARAMETER);
  CHECK(slp::max(p, slp::Real{T(1)}).type() == PARAMETER);
  CHECK(slp::if_else(p < T(1), p, T(2)).type() == PARAMETER);
  CHECK((p * x).type() == LINEAR);
  CHECK((x / p).type() == LINEAR);
  CHECK((slp::sin(p) * x).type() == LINEAR);
  CHECK((p * x * x).type() == QUADRATIC);
  CHECK((p / x).type() == NONLINEAR);
  CHECK(slp::sin(x).type() == NONLINEAR);
  CHECK(slp::pow(p, x).type() == NONLINEAR);
  CHECK(slp::max(p, x).type() == NONLINEAR);
  CHECK(slp::if_else(p < T(1), x, T(2)).type() == NONLINEAR);
}

#ifdef FLOATING_POINT_SCALAR_TYPES
TEMPLATE_TEST_CASE("Problem parameter - Complex expression types", "[Problem]",
                   FLOATING_POINT_SCALAR_TYPES) {
  using T = TestType;
  using enum slp::ExpressionType;

  slp::Problem<T> problem;

  auto p = problem.complex_parameter();
  auto x = problem.complex_decision_variable();

  CHECK((T(2) * p).type() == PARAMETER);
  CHECK((p + T(1)).type() == PARAMETER);
  CHECK((p * p).type() == PARAMETER);
  CHECK((T(1) / p).type() == PARAMETER);
  CHECK((-p).type() == PARAMETER);
  CHECK(slp::pow(p, 2).type() == PARAMETER);
  CHECK(slp::pow(p, p).type() == PARAMETER);
  CHECK(slp::sin(p).type() == PARAMETER);
  CHECK(slp::sqrt(p).type() == PARAMETER);
  CHECK(slp::abs(p).type() == PARAMETER);
  CHECK(slp::arg(p).type() == PARAMETER);
  CHECK(slp::if_else(slp::real(p) < T(1), p, T(2)).type() == PARAMETER);
  CHECK((p * x).type() == LINEAR);
  CHECK((x / p).type() == LINEAR);
  CHECK((slp::sin(p) * x).type() == LINEAR);
  CHECK((p * x * x).type() == QUADRATIC);
  CHECK((p / x).type() == NONLINEAR);
  CHECK(slp::sin(x).type() == NONLINEAR);
  CHECK(slp::pow(p, x).type() == NONLINEAR);
  CHECK(slp::if_else(slp::real(p) < T(1), x, T(2)).type() == NONLINEAR);
}
#endif

TEMPLATE_TEST_CASE("Problem parameter - Not folded", "[Problem]",
                   SCALAR_TYPES) {
  using T = TestType;
  using std::sqrt;

  slp::Problem<T> problem;

  // Parameters start at zero and one here, which constants would fold
  auto p = problem.real_parameter();
  auto q = problem.real_parameter();
  q.set_value(T(1));
  auto x = problem.real_decision_variable();

  auto product = p * x;
  auto quotient = x / q;
  auto sum = p + T(3) * q;
  auto function = slp::sqrt(p) * x;

  p.set_value(T(2));
  q.set_value(T(4));
  x.set_value(T(3));

  CHECK(product.value() == T(6));
  CHECK(quotient.value() == T(0.75));
  CHECK(sum.value() == T(14));
  CHECK(function.value() == T(3) * sqrt(T(2)));
}

#ifdef FLOATING_POINT_SCALAR_TYPES
TEMPLATE_TEST_CASE("Problem parameter - Complex not folded", "[Problem]",
                   FLOATING_POINT_SCALAR_TYPES) {
  using T = TestType;
  using C = std::complex<T>;

  constexpr T ε = std::numeric_limits<T>::epsilon();

  slp::Problem<T> problem;

  // Parameters start at zero and one here, which constants would fold
  auto p = problem.complex_parameter();
  auto q = problem.complex_parameter();
  q.set_value(C{T(1), T(0)});
  auto x = problem.complex_decision_variable();

  auto product = p * x;
  auto quotient = x / q;
  auto sum = p + T(3) * q;
  auto function = slp::sqrt(p) * x;

  p.set_value(C{T(0), T(2)});
  q.set_value(C{T(4), T(0)});
  x.set_value(C{T(3), T(0)});

  CHECK(product.value() == C{T(0), T(6)});
  CHECK(quotient.value() == C{T(0.75), T(0)});
  CHECK(sum.value() == C{T(12), T(2)});
  // √(2i) = 1 + i
  CHECK_THAT(function.value(), WithinRel(C{T(3), T(3)}, T(4) * ε));
}
#endif

TEMPLATE_TEST_CASE("Problem parameter - Resolve with new values", "[Problem]",
                   SCALAR_TYPES) {
  using T = TestType;

  slp::Problem<T> problem;

  auto target = problem.real_parameter();
  auto upper_bound = problem.real_parameter();
  auto x = problem.real_decision_variable();

  problem.minimize((x - target) * (x - target));
  problem.subject_to(x <= upper_bound);

  CHECK(problem.cost_function_type() == slp::ExpressionType::QUADRATIC);
  CHECK(problem.equality_constraint_type() == slp::ExpressionType::NONE);
  CHECK(problem.inequality_constraint_type() == slp::ExpressionType::LINEAR);

  // Unconstrained minimum is feasible
  target.set_value(T(1));
  upper_bound.set_value(T(5));
  CHECK(problem.solve({.diagnostics = true}) == slp::ExitStatus::SUCCESS);
  CHECK_THAT(x.value(), WithinAbs(T(1), solution_tolerance<T>(1)));

  // Unconstrained minimum is infeasible, so the bound is active
  target.set_value(T(10));
  upper_bound.set_value(T(3));
  CHECK(problem.solve({.diagnostics = true}) == slp::ExitStatus::SUCCESS);
  CHECK_THAT(x.value(), WithinAbs(T(3), solution_tolerance<T>(1)));
}

#ifdef FLOATING_POINT_SCALAR_TYPES
TEMPLATE_TEST_CASE("Problem parameter - Complex resolve with new values",
                   "[Problem]", FLOATING_POINT_SCALAR_TYPES) {
  using T = TestType;
  using C = std::complex<T>;

  slp::Problem<T> problem;

  auto target = problem.complex_parameter();
  auto upper_bound = problem.real_parameter();
  auto x = problem.complex_decision_variable();

  auto error = x - target;
  problem.minimize(error.real() * error.real() + error.imag() * error.imag());
  problem.subject_to(slp::real(x) <= upper_bound);

  CHECK(problem.cost_function_type() == slp::ExpressionType::QUADRATIC);
  CHECK(problem.equality_constraint_type() == slp::ExpressionType::NONE);
  CHECK(problem.inequality_constraint_type() == slp::ExpressionType::LINEAR);

  // Unconstrained minimum is feasible
  target.set_value(C{T(1), T(2)});
  upper_bound.set_value(T(5));
  CHECK(problem.solve({.diagnostics = true}) == slp::ExitStatus::SUCCESS);
  CHECK_THAT(x.value(), WithinAbs(C{T(1), T(2)}, solution_tolerance<T>(1)));

  // Unconstrained minimum is infeasible, so the bound is active
  target.set_value(C{T(10), T(-1)});
  upper_bound.set_value(T(3));
  CHECK(problem.solve({.diagnostics = true}) == slp::ExitStatus::SUCCESS);
  CHECK_THAT(x.value(), WithinAbs(C{T(3), T(-1)}, solution_tolerance<T>(1)));
}
#endif

TEMPLATE_TEST_CASE("Problem parameter - Jacobian updates", "[Problem]",
                   SCALAR_TYPES) {
  using T = TestType;

  slp::Problem<T> problem;

  auto p = problem.real_parameter();
  auto x = problem.real_decision_variable(2);

  // Both rows are linear, but the first row's coefficients depend on p
  slp::RealVector<T> y{{p * x[0] + x[1]}, {T(3) * x[1]}};
  slp::Jacobian J{y, x};

  p.set_value(T(2));
  Eigen::Matrix<T, 2, 2> expected{{T(2), T(1)}, {T(0), T(3)}};
  CHECK(Eigen::Matrix<T, 2, 2>{J.value()} == expected);

  p.set_value(T(5));
  expected(0, 0) = T(5);
  CHECK(Eigen::Matrix<T, 2, 2>{J.value()} == expected);
}

#ifdef FLOATING_POINT_SCALAR_TYPES
TEMPLATE_TEST_CASE("Problem parameter - Complex Jacobian updates", "[Problem]",
                   FLOATING_POINT_SCALAR_TYPES) {
  using T = TestType;
  using C = std::complex<T>;

  slp::Problem<T> problem;

  auto p = problem.complex_parameter();
  auto x = problem.complex_decision_variable();

  // Both rows are linear, but their coefficients depend on p
  auto px = p * x;
  slp::RealVector<T> y{{slp::real(px)}, {slp::imag(px)}};
  slp::Jacobian J{y, slp::RealVector<T>{{slp::real(x)}, {slp::imag(x)}}};

  // Re(px) = Re(p) Re(x) − Im(p) Im(x)
  // Im(px) = Im(p) Re(x) + Re(p) Im(x)
  p.set_value(C{T(2), T(1)});
  Eigen::Matrix<T, 2, 2> expected{{T(2), T(-1)}, {T(1), T(2)}};
  CHECK(Eigen::Matrix<T, 2, 2>{J.value()} == expected);

  p.set_value(C{T(5), T(-3)});
  expected = Eigen::Matrix<T, 2, 2>{{T(5), T(3)}, {T(-3), T(5)}};
  CHECK(Eigen::Matrix<T, 2, 2>{J.value()} == expected);
}
#endif

TEMPLATE_TEST_CASE("Problem parameter - Hessian updates", "[Problem]",
                   SCALAR_TYPES) {
  using T = TestType;

  slp::Problem<T> problem;

  auto p = problem.real_parameter();
  auto x = problem.real_decision_variable(2);

  // The cost is quadratic, but its Hessian depends on p
  slp::Hessian<T> H{p * x[0] * x[0] + x[0] * x[1], x};

  p.set_value(T(2));
  Eigen::Matrix<T, 2, 2> expected{{T(4), T(1)}, {T(1), T(0)}};
  CHECK(Eigen::Matrix<T, 2, 2>{H.value()} == expected);

  p.set_value(T(5));
  expected(0, 0) = T(10);
  CHECK(Eigen::Matrix<T, 2, 2>{H.value()} == expected);
}

#ifdef FLOATING_POINT_SCALAR_TYPES
TEMPLATE_TEST_CASE("Problem parameter - Complex Hessian updates", "[Problem]",
                   FLOATING_POINT_SCALAR_TYPES) {
  using T = TestType;
  using C = std::complex<T>;

  slp::Problem<T> problem;

  auto p = problem.complex_parameter();
  auto x = problem.complex_decision_variable();

  // The cost is quadratic, but its Hessian depends on p
  //
  //   Re(px²) = Re(p) (Re(x)² − Im(x)²) − 2 Im(p) Re(x) Im(x)
  slp::Hessian<T> H{slp::real(p * x * x),
                    slp::RealVector<T>{{slp::real(x)}, {slp::imag(x)}}};

  p.set_value(C{T(2), T(1)});
  Eigen::Matrix<T, 2, 2> expected{{T(4), T(-2)}, {T(-2), T(-4)}};
  CHECK(Eigen::Matrix<T, 2, 2>{H.value()} == expected);

  p.set_value(C{T(5), T(-3)});
  expected = Eigen::Matrix<T, 2, 2>{{T(10), T(6)}, {T(6), T(-10)}};
  CHECK(Eigen::Matrix<T, 2, 2>{H.value()} == expected);
}
#endif

TEMPLATE_TEST_CASE("Problem parameter - Manifold types", "[Problem]",
                   SCALAR_TYPES) {
  using T = TestType;

  slp::Problem<T> problem;

  auto n = problem.unit_vector_parameter(3);
  auto pose = problem.pose3_parameter();
  auto similarity = problem.similarity2_parameter();
  auto x = problem.real_decision_variable();

  auto r = x - n[1] - pose.translation()[0] - similarity.rotation().sin();
  problem.minimize(r * r);

  // The iterate has only x
  problem.add_callback(
      [](const slp::IterationInfo<T>& info) { CHECK(info.x.size() == 1); });

  n.set_value(Eigen::Vector3<T>{T(0), T(1), T(0)});
  pose.translation().set_value(Eigen::Vector3<T>{T(2), T(0), T(0)});
  CHECK(problem.solve({.diagnostics = true}) == slp::ExitStatus::SUCCESS);
  CHECK_THAT(x.value(), WithinAbs(T(3), solution_tolerance<T>(1)));
}
