// Copyright (c) Sleipnir contributors

#pragma once

// IWYU pragma: always_keep

#include <functional>
#include <span>

#include <Eigen/Core>
#include <sleipnir/autodiff/complex.hpp>
#include <sleipnir/autodiff/gradient.hpp>
#include <sleipnir/autodiff/hessian.hpp>
#include <sleipnir/autodiff/jacobian.hpp>
#include <sleipnir/autodiff/matrix.hpp>
#include <sleipnir/autodiff/matrix_fwd.hpp>
#include <sleipnir/autodiff/real.hpp>
#include <sleipnir/optimization/control/ocp.hpp>
#include <sleipnir/optimization/problem.hpp>
#include <sleipnir/optimization/solver/control_flow.hpp>
#include <sleipnir/optimization/solver/exit_status.hpp>
#include <sleipnir/optimization/solver/ipm.hpp>  // IWYU pragma: keep
#include <sleipnir/optimization/solver/ipm_matrix_callbacks.hpp>
#include <sleipnir/optimization/solver/iterates.hpp>
#include <sleipnir/optimization/solver/iteration_info.hpp>
#include <sleipnir/optimization/solver/newton.hpp>  // IWYU pragma: keep
#include <sleipnir/optimization/solver/newton_matrix_callbacks.hpp>
#include <sleipnir/optimization/solver/options.hpp>
#include <sleipnir/optimization/solver/sqp.hpp>  // IWYU pragma: keep
#include <sleipnir/optimization/solver/sqp_matrix_callbacks.hpp>

#include "explicit_double.hpp"

// SCALAR_TYPES is defined by CMake from SLEIPNIR_TEST_SCALAR_TYPES

extern template class slp::Gradient<float>;

extern template class slp::Hessian<float, Eigen::Lower | Eigen::Upper>;

extern template class slp::Jacobian<float>;

extern template class slp::Matrix<slp::Real<float>>;
extern template class slp::Matrix<slp::Real<float>, slp::Dynamic, 1>;
extern template class slp::Matrix<slp::Real<float>, 1, slp::Dynamic>;
extern template class slp::Matrix<slp::Real<float>, 1, 1>;

extern template slp::RealMatrix<float> slp::solve(
    const slp::RealMatrix<float>& A, const slp::RealMatrix<float>& B);
extern template slp::RealVector<float> slp::solve(
    const slp::RealMatrix<float>& A, const slp::RealVector<float>& B);

extern template class slp::Matrix<slp::Complex<float>>;
extern template class slp::Matrix<slp::Complex<float>, slp::Dynamic, 1>;
extern template class slp::Matrix<slp::Complex<float>, 1, slp::Dynamic>;
extern template class slp::Matrix<slp::Complex<float>, 1, 1>;

extern template slp::ComplexMatrix<float> slp::solve(
    const slp::ComplexMatrix<float>& A, const slp::ComplexMatrix<float>& B);
extern template slp::ComplexVector<float> slp::solve(
    const slp::ComplexMatrix<float>& A, const slp::ComplexVector<float>& B);

extern template class slp::OCP<float>;

extern template slp::ExitStatus slp::ipm(
    const IPMMatrixCallbacks<float>& matrix_callbacks, bool is_nlp,
    std::span<std::function<ControlFlow(const IterationInfo<float>& info)>>
        iteration_callbacks,
    const Options<float>& options,
#ifdef SLEIPNIR_ENABLE_BOUND_PROJECTION
    const Eigen::ArrayX<bool>& bound_constraint_mask,
#endif
    Eigen::Vector<float, Eigen::Dynamic>& x);

extern template slp::ExitStatus slp::ipm(
    const IPMMatrixCallbacks<float>& matrix_callbacks, bool is_nlp,
    std::span<std::function<ControlFlow(const IterationInfo<float>& info)>>
        iteration_callbacks,
    const Options<float>& options, bool in_feasibility_restoration,
#ifdef SLEIPNIR_ENABLE_BOUND_PROJECTION
    const Eigen::ArrayX<bool>& bound_constraint_mask,
#endif
    IPMIterates<float>& iterates, float& sqrt_μ, int& iterations);

extern template slp::ExitStatus slp::newton(
    const NewtonMatrixCallbacks<float>& matrix_callbacks,
    std::span<std::function<ControlFlow(const IterationInfo<float>& info)>>
        iteration_callbacks,
    const Options<float>& options, Eigen::Vector<float, Eigen::Dynamic>& x);

extern template slp::ExitStatus slp::sqp(
    const SQPMatrixCallbacks<float>& matrix_callbacks,
    std::span<std::function<ControlFlow(const IterationInfo<float>& info)>>
        iteration_callbacks,
    const Options<float>& options, Eigen::Vector<float, Eigen::Dynamic>& x);

extern template slp::ExitStatus slp::sqp(
    const SQPMatrixCallbacks<float>& matrix_callbacks,
    std::span<std::function<ControlFlow(const IterationInfo<float>& info)>>
        iteration_callbacks,
    const Options<float>& options, SQPIterates<float>& iterates);

extern template class slp::Problem<float>;

extern template class slp::Gradient<ExplicitDouble>;

extern template class slp::Hessian<ExplicitDouble, Eigen::Lower | Eigen::Upper>;

extern template class slp::Jacobian<ExplicitDouble>;

extern template class slp::Matrix<slp::Real<ExplicitDouble>>;
extern template class slp::Matrix<slp::Real<ExplicitDouble>, slp::Dynamic, 1>;
extern template class slp::Matrix<slp::Real<ExplicitDouble>, 1, slp::Dynamic>;
extern template class slp::Matrix<slp::Real<ExplicitDouble>, 1, 1>;

extern template slp::RealMatrix<ExplicitDouble> slp::solve(
    const slp::RealMatrix<ExplicitDouble>& A,
    const slp::RealMatrix<ExplicitDouble>& B);
extern template slp::RealVector<ExplicitDouble> slp::solve(
    const slp::RealMatrix<ExplicitDouble>& A,
    const slp::RealVector<ExplicitDouble>& B);

extern template class slp::OCP<ExplicitDouble>;

extern template slp::ExitStatus slp::ipm(
    const IPMMatrixCallbacks<ExplicitDouble>& matrix_callbacks, bool is_nlp,
    std::span<
        std::function<ControlFlow(const IterationInfo<ExplicitDouble>& info)>>
        iteration_callbacks,
    const Options<ExplicitDouble>& options,
#ifdef SLEIPNIR_ENABLE_BOUND_PROJECTION
    const Eigen::ArrayX<bool>& bound_constraint_mask,
#endif
    Eigen::VectorX<ExplicitDouble>& x);

extern template slp::ExitStatus slp::ipm(
    const IPMMatrixCallbacks<ExplicitDouble>& matrix_callbacks, bool is_nlp,
    std::span<
        std::function<ControlFlow(const IterationInfo<ExplicitDouble>& info)>>
        iteration_callbacks,
    const Options<ExplicitDouble>& options, bool in_feasibility_restoration,
#ifdef SLEIPNIR_ENABLE_BOUND_PROJECTION
    const Eigen::ArrayX<bool>& bound_constraint_mask,
#endif
    IPMIterates<ExplicitDouble>& iterates, ExplicitDouble& sqrt_μ,
    int& iterations);

extern template slp::ExitStatus slp::newton(
    const NewtonMatrixCallbacks<ExplicitDouble>& matrix_callbacks,
    std::span<
        std::function<ControlFlow(const IterationInfo<ExplicitDouble>& info)>>
        iteration_callbacks,
    const Options<ExplicitDouble>& options, Eigen::VectorX<ExplicitDouble>& x);

extern template slp::ExitStatus slp::sqp(
    const SQPMatrixCallbacks<ExplicitDouble>& matrix_callbacks,
    std::span<
        std::function<ControlFlow(const IterationInfo<ExplicitDouble>& info)>>
        iteration_callbacks,
    const Options<ExplicitDouble>& options, Eigen::VectorX<ExplicitDouble>& x);

extern template slp::ExitStatus slp::sqp(
    const SQPMatrixCallbacks<ExplicitDouble>& matrix_callbacks,
    std::span<
        std::function<ControlFlow(const IterationInfo<ExplicitDouble>& info)>>
        iteration_callbacks,
    const Options<ExplicitDouble>& options,
    SQPIterates<ExplicitDouble>& iterates);

extern template class slp::Problem<ExplicitDouble>;
