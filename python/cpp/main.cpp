// Copyright (c) Sleipnir contributors

#include <nanobind/eigen/dense.h>
#include <nanobind/nanobind.h>
#include <nanobind/stl/complex.h>

#include <complex>

#include <Eigen/Core>
#include <sleipnir/autodiff/complex.hpp>
#include <sleipnir/autodiff/expression_type.hpp>
#include <sleipnir/autodiff/gradient.hpp>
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
#include <sleipnir/optimization/estimation/robust_loss.hpp>
#include <sleipnir/optimization/problem.hpp>
#include <sleipnir/optimization/solver/exit_status.hpp>
#include <sleipnir/optimization/solver/iteration_info.hpp>

#include "binders.hpp"
#include "docstrings.hpp"
#include "for_each_type.hpp"
#include "py_manifold.hpp"
#include "real_scalar.hpp"
#include "state_components.hpp"

namespace nb = nanobind;

namespace slp {

NB_MODULE(_sleipnir, m) {
  using namespace nb::literals;

  m.doc() =
      "Reverse mode autodiff library, interior-point method, and NLP solver "
      "DSL.";

  nb::module_ autodiff = m.def_submodule("autodiff");
  nb::module_ optimization = m.def_submodule("optimization");

  nb::enum_<ExpressionType> expression_type{autodiff, "ExpressionType",
                                            DOC(slp, ExpressionType)};

  nb::class_<Real<double>> real{autodiff, "Real", DOC(slp, Real)};
  nb::class_<RealMatrix<double>> real_matrix{autodiff, "RealMatrix",
                                             DOC(slp, Matrix)};
  nb::class_<Submatrix<RealMatrix<double>>> real_submatrix{
      autodiff, "RealSubmatrix", DOC(slp, Submatrix)};
  nb::class_<Complex<double>> complex{autodiff, "Complex", DOC(slp, Complex)};
  nb::class_<ComplexMatrix<double>> complex_matrix{autodiff, "ComplexMatrix",
                                                   DOC(slp, Matrix)};
  nb::class_<Submatrix<ComplexMatrix<double>>> complex_submatrix{
      autodiff, "ComplexSubmatrix", DOC(slp, Submatrix)};
  nb::class_<ManifoldPoint<double>> manifold_point{autodiff, "ManifoldPoint",
                                                   DOC(slp, ManifoldPoint)};
  nb::class_<UnitVector<double>, ManifoldPoint<double>> unit_vector{
      autodiff, "UnitVector", DOC(slp, UnitVector)};
  nb::class_<Rotation2<double>, ManifoldPoint<double>> rotation2{
      autodiff, "Rotation2", DOC(slp, Rotation2)};
  nb::class_<Rotation3<double>, ManifoldPoint<double>> rotation3{
      autodiff, "Rotation3", DOC(slp, Rotation3)};
  nb::class_<Pose2<double>, ManifoldPoint<double>> pose2{autodiff, "Pose2",
                                                         DOC(slp, Pose2)};
  nb::class_<Pose3<double>, ManifoldPoint<double>> pose3{autodiff, "Pose3",
                                                         DOC(slp, Pose3)};
  nb::class_<Similarity2<double>, ManifoldPoint<double>> similarity2{
      autodiff, "Similarity2", DOC(slp, Similarity2)};
  nb::class_<Similarity3<double>, ManifoldPoint<double>> similarity3{
      autodiff, "Similarity3", DOC(slp, Similarity3)};
  nb::class_<Line2<double>, ManifoldPoint<double>> line2{autodiff, "Line2",
                                                         DOC(slp, Line2)};
  nb::class_<Line3<double>, ManifoldPoint<double>> line3{autodiff, "Line3",
                                                         DOC(slp, Line3)};
  nb::class_<Twist2<double>> twist2{autodiff, "Twist2", DOC(slp, Twist2)};
  nb::class_<Twist3<double>> twist3{autodiff, "Twist3", DOC(slp, Twist3)};
  nb::class_<SimilarityTwist2<double>> similarity_twist2{
      autodiff, "SimilarityTwist2", DOC(slp, SimilarityTwist2)};
  nb::class_<SimilarityTwist3<double>> similarity_twist3{
      autodiff, "SimilarityTwist3", DOC(slp, SimilarityTwist3)};

  nb::class_<Gradient<double>> gradient{autodiff, "Gradient",
                                        DOC(slp, Gradient)};
  nb::class_<Hessian<double>> hessian{autodiff, "Hessian", DOC(slp, Hessian)};
  nb::class_<Jacobian<double>> jacobian{autodiff, "Jacobian",
                                        DOC(slp, Jacobian)};

  nb::class_<EqualityConstraints<double>> equality_constraints{
      optimization, "EqualityConstraints", DOC(slp, EqualityConstraints)};
  nb::class_<InequalityConstraints<double>> inequality_constraints{
      optimization, "InequalityConstraints", DOC(slp_InequalityConstraints)};

  // Bounds function
  using BoundTypes =
      type_list<RealScalar, int, const Real<double>&, const RealMatrix<double>&,
                const Submatrix<RealMatrix<double>>&,
                nb::DRef<Eigen::MatrixXd>>;
  using BoundedTypes = type_list<const Real<double>&, const RealMatrix<double>&,
                                 const Submatrix<RealMatrix<double>>&>;
  for_each_type_product<BoundTypes, BoundedTypes, BoundTypes>(
      [&]<typename L, typename X, typename U> {
        optimization.def(
            "bounds",
            [](L&& l, X&& x, U&& u) {
              return bounds(unwrap_scalar(l), x, unwrap_scalar(u));
            },
            "l"_a, "x"_a, "u"_a, DOC(slp, bounds));
      });

  optimization.def("cauchy_loss", &cauchy_loss<double>, "r_sq"_a, "c"_a,
                   DOC(slp, cauchy_loss));
  optimization.def("geman_mcclure_loss", &geman_mcclure_loss<double>, "r_sq"_a,
                   "c"_a, DOC(slp, geman_mcclure_loss));
  optimization.def("pseudo_huber_loss", &pseudo_huber_loss<double>, "r_sq"_a,
                   "δ"_a, DOC(slp, pseudo_huber_loss));

  nb::enum_<ExitStatus> exit_status{optimization, "ExitStatus",
                                    DOC(slp, ExitStatus)};
  nb::class_<IterationInfo<double>> iteration_info{
      optimization, "IterationInfo", DOC(slp, IterationInfo)};

  nb::class_<Manifold<double>, PyManifold> manifold{autodiff, "Manifold",
                                                    DOC(slp, Manifold)};
  nb::class_<ManifoldVariable<PyManifoldRef>, ManifoldPoint<double>>
      manifold_variable{autodiff, "ManifoldVariable",
                        DOC(slp, ManifoldVariable)};

  // The forward declarations in line2.hpp, line3.hpp, manifold_variable.hpp,
  // and real.hpp sort first, so they take the first four Problem docstrings
  nb::class_<Problem<double>> problem{optimization, "Problem",
                                      DOC(slp, Problem, 5)};

  nb::enum_<DynamicsType> dynamics_type{optimization, "DynamicsType",
                                        DOC(slp, DynamicsType)};
  nb::enum_<TimestepMethod> timestep_method{optimization, "TimestepMethod",
                                            DOC(slp, TimestepMethod)};
  nb::enum_<TranscriptionMethod> transcription_method{
      optimization, "TranscriptionMethod", DOC(slp, TranscriptionMethod)};

  nb::class_<OCP<double, nb::object>, Problem<double>> ocp{
      optimization, "OCP", nb::sig("class OCP[State](Problem)"), DOC(slp, OCP)};

  bind_expression_type(expression_type);

  bind_real(autodiff, real);
  bind_real_matrix(autodiff, real_matrix);
  bind_real_submatrix(autodiff, real_submatrix);
  bind_complex(autodiff, complex);
  bind_complex_matrix(autodiff, complex_matrix);
  bind_complex_submatrix(autodiff, complex_submatrix);
  bind_manifold_point(manifold_point);
  bind_unit_vector(autodiff, unit_vector);
  bind_rotation2(rotation2);
  bind_rotation3(rotation3);
  bind_pose2(pose2);
  bind_pose3(pose3);
  bind_similarity2(similarity2);
  bind_similarity3(similarity3);
  bind_line2(line2);
  bind_line3(line3);
  bind_twist2(twist2);
  bind_twist3(twist3);
  bind_similarity_twist2(similarity_twist2);
  bind_similarity_twist3(similarity_twist3);

  // Implicit conversions
  real_matrix.def(nb::init_implicit<Submatrix<RealMatrix<double>>>());
  nb::implicitly_convertible<std::complex<double>, Complex<double>>();
  nb::implicitly_convertible<Real<double>, Complex<double>>();
  complex_matrix.def(nb::init_implicit<Submatrix<ComplexMatrix<double>>>());
  real_matrix.def(nb::init_implicit<UnitVector<double>>());

  bind_gradient(gradient);
  bind_hessian(hessian);
  bind_jacobian(jacobian);

  bind_equality_constraints(equality_constraints);
  bind_inequality_constraints(inequality_constraints);

  bind_exit_status(exit_status);
  bind_iteration_info(iteration_info);

  bind_manifold(manifold);
  bind_manifold_variable(manifold_variable);
  bind_problem(problem);

  bind_dynamics_type(dynamics_type);
  bind_timestep_method(timestep_method);
  bind_transcription_method(transcription_method);

  bind_ocp(ocp);
  bind_rk4(optimization);
}

}  // namespace slp
