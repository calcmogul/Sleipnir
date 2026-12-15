// Copyright (c) Sleipnir contributors

#pragma once

#include <nanobind/nanobind.h>

#include <sleipnir/autodiff/complex.hpp>
#include <sleipnir/autodiff/expression_type.hpp>
#include <sleipnir/autodiff/gradient.hpp>
#include <sleipnir/autodiff/hessian.hpp>
#include <sleipnir/autodiff/jacobian.hpp>
#include <sleipnir/autodiff/line2.hpp>
#include <sleipnir/autodiff/line3.hpp>
#include <sleipnir/autodiff/manifold/manifold.hpp>
#include <sleipnir/autodiff/manifold/manifold_point.hpp>
#include <sleipnir/autodiff/manifold/manifold_variable.hpp>
#include <sleipnir/autodiff/matrix.hpp>
#include <sleipnir/autodiff/pose2.hpp>
#include <sleipnir/autodiff/pose3.hpp>
#include <sleipnir/autodiff/real.hpp>
#include <sleipnir/autodiff/rotation2.hpp>
#include <sleipnir/autodiff/rotation3.hpp>
#include <sleipnir/autodiff/similarity2.hpp>
#include <sleipnir/autodiff/similarity3.hpp>
#include <sleipnir/autodiff/similarity_twist2.hpp>
#include <sleipnir/autodiff/similarity_twist3.hpp>
#include <sleipnir/autodiff/submatrix.hpp>
#include <sleipnir/autodiff/twist2.hpp>
#include <sleipnir/autodiff/twist3.hpp>
#include <sleipnir/autodiff/unit_vector.hpp>
#include <sleipnir/optimization/control/dynamics_type.hpp>
#include <sleipnir/optimization/control/ocp.hpp>
#include <sleipnir/optimization/control/timestep_method.hpp>
#include <sleipnir/optimization/control/transcription_method.hpp>
#include <sleipnir/optimization/problem.hpp>
#include <sleipnir/optimization/solver/exit_status.hpp>
#include <sleipnir/optimization/solver/iteration_info.hpp>

#include "py_manifold.hpp"

namespace nb = nanobind;

namespace slp {

void bind_expression_type(nb::enum_<ExpressionType>& e);

void bind_real(nb::module_& autodiff, nb::class_<Real<double>>& cls);
void bind_real_matrix(nb::module_& autodiff,
                      nb::class_<RealMatrix<double>>& cls);
void bind_real_submatrix(nb::module_& autodiff,
                         nb::class_<Submatrix<RealMatrix<double>>>& cls);
void bind_complex(nb::module_& autodiff, nb::class_<Complex<double>>& cls);
void bind_complex_matrix(nb::module_& autodiff,
                         nb::class_<ComplexMatrix<double>>& cls);
void bind_complex_submatrix(nb::module_& autodiff,
                            nb::class_<Submatrix<ComplexMatrix<double>>>& cls);
void bind_unit_vector(
    nb::module_& autodiff,
    nb::class_<UnitVector<double>, ManifoldPoint<double>>& cls);
void bind_rotation2(nb::class_<Rotation2<double>, ManifoldPoint<double>>& cls);
void bind_rotation3(nb::class_<Rotation3<double>, ManifoldPoint<double>>& cls);
void bind_pose2(nb::class_<Pose2<double>, ManifoldPoint<double>>& cls);
void bind_pose3(nb::class_<Pose3<double>, ManifoldPoint<double>>& cls);
void bind_similarity2(
    nb::class_<Similarity2<double>, ManifoldPoint<double>>& cls);
void bind_similarity3(
    nb::class_<Similarity3<double>, ManifoldPoint<double>>& cls);
void bind_line2(nb::class_<Line2<double>, ManifoldPoint<double>>& cls);
void bind_line3(nb::class_<Line3<double>, ManifoldPoint<double>>& cls);
void bind_twist2(nb::class_<Twist2<double>>& cls);
void bind_twist3(nb::class_<Twist3<double>>& cls);
void bind_similarity_twist2(nb::class_<SimilarityTwist2<double>>& cls);
void bind_similarity_twist3(nb::class_<SimilarityTwist3<double>>& cls);

void bind_gradient(nb::class_<Gradient<double>>& cls);
void bind_hessian(nb::class_<Hessian<double>>& cls);
void bind_jacobian(nb::class_<Jacobian<double>>& cls);

void bind_equality_constraints(nb::class_<EqualityConstraints<double>>& cls);
void bind_inequality_constraints(
    nb::class_<InequalityConstraints<double>>& cls);

void bind_exit_status(nb::enum_<ExitStatus>& e);
void bind_iteration_info(nb::class_<IterationInfo<double>>& cls);

void bind_manifold(nb::class_<Manifold<double>, PyManifold>& cls);
void bind_manifold_point(nb::class_<ManifoldPoint<double>>& cls);
void bind_manifold_variable(
    nb::class_<ManifoldVariable<PyManifoldRef>, ManifoldPoint<double>>& cls);

void bind_problem(nb::class_<Problem<double>>& cls);

void bind_dynamics_type(nb::enum_<DynamicsType>& e);
void bind_timestep_method(nb::enum_<TimestepMethod>& e);
void bind_transcription_method(nb::enum_<TranscriptionMethod>& e);

void bind_ocp(nb::class_<OCP<double, nb::object>, Problem<double>>& cls);
void bind_rk4(nb::module_& optimization);

}  // namespace slp
