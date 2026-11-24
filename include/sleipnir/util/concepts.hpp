// Copyright (c) Sleipnir contributors

#pragma once

#include <complex>
#include <concepts>
#include <type_traits>

#include <Eigen/Core>

#include "sleipnir/autodiff/sleipnir_base.hpp"

namespace slp {

template <typename Scalar>
class Real;

template <std::floating_point Scalar>
class Complex;

namespace detail {

/// Whether T is complex-valued: a complex scalar, or a matrix of complex
/// entries.
///
/// @tparam T The type.
template <typename T>
inline constexpr bool is_complex = false;

/// Whether T is complex-valued: true for std::complex.
///
/// @tparam T The scalar type.
template <typename T>
inline constexpr bool is_complex<std::complex<T>> = true;

/// Whether T is complex-valued: true for Complex.
///
/// @tparam Scalar Scalar type.
template <std::floating_point Scalar>
inline constexpr bool is_complex<Complex<Scalar>> = true;

/// Whether T is complex-valued: true for an autodiff matrix with complex
/// elements.
///
/// @tparam T The matrix type.
template <typename T>
  requires requires { typename T::Element; }
inline constexpr bool is_complex<T> = is_complex<typename T::Element>;

/// Whether T is complex-valued: true for an Eigen matrix with complex entries.
///
/// @tparam T The matrix type.
template <typename T>
  requires std::derived_from<T, Eigen::EigenBase<T>> &&
               (!std::is_void_v<typename T::Scalar>)
inline constexpr bool is_complex<T> =
    Eigen::NumTraits<typename T::Scalar>::IsComplex;

/// Whether T is an Eigen sparse matrix with real or complex entries.
///
/// @tparam T The type.
template <typename T>
concept EigenSparseMatrix =
    std::derived_from<std::decay_t<T>,
                      Eigen::SparseMatrixBase<std::decay_t<T>>>;

}  // namespace detail

/// Whether T is a complex scalar or a matrix of complex entries: a
/// std::complex, a Complex, a Matrix or Submatrix of Complexes, or an Eigen
/// matrix with complex entries.
///
/// @tparam T The type.
template <typename T>
concept ComplexLike = detail::is_complex<std::decay_t<T>>;

/// Whether T is a Sleipnir autodiff type: one derived from SleipnirBase.
///
/// @tparam T The type.
template <typename T>
concept SleipnirType = std::derived_from<std::decay_t<T>, SleipnirBase>;

/// Whether T is a real matrix: a non-complex type with rows() and cols()
/// member functions.
///
/// @tparam T The type.
template <typename T>
concept MatrixLike = !ComplexLike<T> && requires(std::decay_t<T> t) {
  t.rows();
  t.cols();
};

/// Whether T is a real scalar: a non-matrix, non-complex type constructible
/// from an int.
///
/// @tparam T The type.
template <typename T>
concept ScalarLike = !MatrixLike<T> && !ComplexLike<T> &&
                     std::constructible_from<std::decay_t<T>, int>;

/// Whether T is an Eigen dense matrix.
///
/// @tparam T The type.
template <typename T>
concept EigenMatrixLike =
    std::derived_from<std::decay_t<T>, Eigen::MatrixBase<std::decay_t<T>>> &&
    MatrixLike<T>;

/// Whether T is a matrix of autodiff expressions with the given scalar type.
///
/// @tparam T The type.
/// @tparam Scalar Scalar type.
template <typename T, typename Scalar>
concept SleipnirMatrixLike =
    SleipnirType<T> && MatrixLike<T> &&
    std::same_as<typename std::decay_t<T>::Scalar, Scalar>;

/// Whether T is a scalar autodiff expression with the given scalar type.
///
/// @tparam T The type.
/// @tparam Scalar Scalar type.
template <typename T, typename Scalar>
concept SleipnirScalarLike =
    SleipnirType<T> && ScalarLike<T> &&
    std::same_as<typename std::decay_t<T>::Scalar, Scalar>;

template <typename Scalar>
class SPDMatrix;

template <typename Scalar>
class SymmetricView;

template <typename Scalar>
class UnitVector;

namespace detail {

template <typename T>
inline constexpr bool is_symmetric_matrix = false;

template <typename Scalar>
inline constexpr bool is_symmetric_matrix<SPDMatrix<Scalar>> = true;

template <typename Scalar>
inline constexpr bool is_symmetric_matrix<SymmetricView<Scalar>> = true;

template <typename T>
inline constexpr bool is_unit_vector = false;

template <typename Scalar>
inline constexpr bool is_unit_vector<UnitVector<Scalar>> = true;

}  // namespace detail

/// A matrix type whose entries are symmetric by construction or by the user's
/// assertion. Its comparisons constrain only the lower triangle, so the generic
/// elementwise comparison operators exclude it.
template <typename T>
concept SymmetricMatrixLike = detail::is_symmetric_matrix<std::decay_t<T>>;

/// A unit vector. Its equality constraints are on the sphere's tangent space,
/// so the generic elementwise equality operators exclude it. Elementwise
/// inequalities are componentwise bounds, which are still allowed.
template <typename T>
concept UnitVectorLike = detail::is_unit_vector<std::decay_t<T>>;

namespace detail {

/// The scalar type of a pair of operands: that of the first operand if it's a
/// Sleipnir type, and that of the second operand otherwise.
///
/// @tparam T1 First operand type.
/// @tparam T2 Second operand type.
template <typename T1, typename T2>
using operand_scalar_t =
    typename std::decay_t<std::conditional_t<SleipnirType<T1>, T1, T2>>::Scalar;

/// Whether T is an Eigen sparse matrix with the given scalar type.
///
/// @tparam T The operand type.
/// @tparam Scalar Scalar type.
template <typename T, typename Scalar>
concept EigenSparseMatrixOf =
    EigenSparseMatrix<T> &&
    std::same_as<typename std::decay_t<T>::Scalar, Scalar>;

/// Whether T is a scalar operand of real arithmetic with the given scalar type:
/// a real constant or a Real.
///
/// Real's binary operators take a Real on one side and a RealOperand on the
/// other. The overload with the RealOperand on the left-hand side excludes a
/// Real there, so Real-Real operands select the overload with the Real on the
/// left-hand side.
///
/// @tparam T The operand type.
/// @tparam Scalar Scalar type.
template <typename T, typename Scalar>
concept RealOperand =
    ScalarLike<T> && (!SleipnirType<T> || SleipnirScalarLike<T, Scalar>);

/// Whether T is a dense matrix operand of real matrix arithmetic with the given
/// scalar type: a matrix of autodiff expressions, or an Eigen matrix of
/// constants or Reals.
///
/// @tparam T The operand type.
/// @tparam Scalar Scalar type.
template <typename T, typename Scalar>
concept RealMatrixOperand =
    SleipnirMatrixLike<T, Scalar> ||
    (EigenMatrixLike<T> &&
     (std::same_as<typename std::decay_t<T>::Scalar, Scalar> ||
      std::same_as<typename std::decay_t<T>::Scalar, Real<Scalar>>));

/// Whether T is an operand of a real comparison with the given scalar type: a
/// scalar operand, a dense matrix operand, or a unit vector.
///
/// @tparam T The operand type.
/// @tparam Scalar Scalar type.
template <typename T, typename Scalar>
concept RealComparisonOperand =
    RealOperand<T, Scalar> || RealMatrixOperand<T, Scalar> ||
    (UnitVectorLike<T> &&
     std::same_as<typename std::decay_t<T>::Scalar, Scalar>);

/// Whether two dense matrix operands combine into a RealMatrix with the given
/// scalar type. At least one is a matrix of autodiff expressions.
///
/// @tparam LHS Left-hand side operand type.
/// @tparam RHS Right-hand side operand type.
/// @tparam Scalar Scalar type.
template <typename LHS, typename RHS, typename Scalar>
concept RealMatrixOperands =
    RealMatrixOperand<LHS, Scalar> && RealMatrixOperand<RHS, Scalar> &&
    (SleipnirType<LHS> || SleipnirType<RHS>);

/// Whether two matrix operands multiply into a RealMatrix. They're either
/// dense matrix operands, or a matrix of autodiff expressions and an Eigen
/// sparse matrix.
///
/// @tparam LHS Left-hand side operand type.
/// @tparam RHS Right-hand side operand type.
/// @tparam Scalar Scalar type.
template <typename LHS, typename RHS, typename Scalar>
concept RealMatrixProductOperands =
    RealMatrixOperands<LHS, RHS, Scalar> ||
    (EigenSparseMatrixOf<LHS, Scalar> && SleipnirMatrixLike<RHS, Scalar>) ||
    (SleipnirMatrixLike<LHS, Scalar> && EigenSparseMatrixOf<RHS, Scalar>);

/// Whether a matrix operand and a scalar operand combine into a RealMatrix.
/// They're either a matrix of autodiff expressions and a scalar operand, or an
/// Eigen matrix of constants and a Real.
///
/// @tparam M Matrix operand type.
/// @tparam S Scalar operand type.
/// @tparam Scalar Scalar type.
template <typename M, typename S, typename Scalar>
concept RealMatrixScalarOperands =
    (SleipnirMatrixLike<M, Scalar> && RealOperand<S, Scalar>) ||
    (EigenMatrixLike<M> &&
     std::same_as<typename std::decay_t<M>::Scalar, Scalar> &&
     std::same_as<std::decay_t<S>, Real<Scalar>>);

/// Whether T is Complex<Scalar>.
///
/// @tparam T The operand type.
/// @tparam Scalar Scalar type.
template <typename T, typename Scalar>
concept SleipnirComplex = std::same_as<std::decay_t<T>, Complex<Scalar>>;

/// Whether T is a std::complex<Scalar>.
///
/// @tparam T The operand type.
/// @tparam Scalar Scalar type.
template <typename T, typename Scalar>
concept StdComplex = std::same_as<std::decay_t<T>, std::complex<Scalar>>;

/// Whether T converts to Complex<Scalar> as an operand of complex arithmetic:
/// a Complex, a Real, a std::complex, or a real constant.
///
/// Complex's binary operators take a Complex on one side and a ComplexOperand
/// on the other. The overload with the ComplexOperand on the left-hand side
/// excludes a Complex there, so Complex-Complex operands select the overload
/// with the Complex on the left-hand side. Both mixed-operand equality
/// operators exclude a Complex from their ComplexOperand side, so their
/// constraints are identical and `a == b` selects the non-reversed candidate.
///
/// @tparam T The operand type.
/// @tparam Scalar Scalar type.
template <typename T, typename Scalar>
concept ComplexOperand = SleipnirComplex<T, Scalar> || StdComplex<T, Scalar> ||
                         RealOperand<T, Scalar>;

/// Whether a pair of operands has a complex autodiff result: at least one holds
/// autodiff expressions and at least one is complex-valued.
///
/// The constraint is atomic, so Clang and MSVC check it as a single
/// expression instead of normalizing its disjunctions, which speeds up
/// overload resolution.
///
/// @tparam LHS Left-hand side operand type.
/// @tparam RHS Right-hand side operand type.
template <typename LHS, typename RHS>
concept ComplexAutodiffPair =
    static_cast<bool>((SleipnirType<LHS> || SleipnirType<RHS>) &&
                      (ComplexLike<LHS> || ComplexLike<RHS>));

/// The scalar type of the real and imaginary parts of a matrix entry type.
///
/// @tparam T Matrix entry type.
template <typename T>
struct complex_part_scalar {};

/// The scalar type of the real and imaginary parts of a constant matrix entry
/// type.
///
/// @tparam T Matrix entry type.
template <typename T>
  requires(!SleipnirType<T>) && requires { typename Eigen::NumTraits<T>::Real; }
struct complex_part_scalar<T> {
  /// The scalar type.
  using type = typename Eigen::NumTraits<T>::Real;
};

/// The scalar type of the real and imaginary parts of an autodiff matrix
/// entry type.
///
/// @tparam T Matrix entry type.
template <SleipnirType T>
struct complex_part_scalar<T> {
  /// The scalar type.
  using type = typename T::Scalar;
};

/// The scalar type of a matrix operand's real and imaginary parts.
///
/// @tparam T Matrix operand type.
template <typename T>
using complex_matrix_scalar_t =
    typename complex_part_scalar<typename std::decay_t<T>::Scalar>::type;

/// Whether T is a matrix operand of complex matrix arithmetic with the given
/// scalar type: a matrix of autodiff expressions, or an Eigen dense or sparse
/// matrix of constants. Its entries are real or complex.
///
/// @tparam T Matrix operand type.
/// @tparam Scalar Scalar type.
template <typename T, typename Scalar>
concept ComplexMatrixOperand =
    (SleipnirType<T> ||
     std::derived_from<std::decay_t<T>, Eigen::MatrixBase<std::decay_t<T>>> ||
     EigenSparseMatrix<T>) &&
    requires(std::decay_t<T> t) {
      t.rows();
      t.cols();
    } && std::same_as<complex_matrix_scalar_t<T>, Scalar>;

/// Whether two matrix operands combine into a ComplexMatrix with the given
/// scalar type.
///
/// @tparam LHS Left-hand side operand type.
/// @tparam RHS Right-hand side operand type.
/// @tparam Scalar Scalar type.
template <typename LHS, typename RHS, typename Scalar>
concept ComplexMatrixOperands =
    ComplexMatrixOperand<LHS, Scalar> && ComplexMatrixOperand<RHS, Scalar> &&
    ComplexAutodiffPair<LHS, RHS>;

/// Whether a matrix operand and a scalar operand combine into a ComplexMatrix
/// with the given scalar type. An Eigen matrix operand has constant entries.
///
/// @tparam M Matrix operand type.
/// @tparam S Scalar operand type.
/// @tparam Scalar Scalar type.
template <typename M, typename S, typename Scalar>
concept ComplexMatrixScalarOperands =
    ComplexMatrixOperand<M, Scalar> && ComplexOperand<S, Scalar> &&
    ComplexAutodiffPair<M, S> &&
    (SleipnirType<M> || !SleipnirType<typename std::decay_t<M>::Scalar>);

/// Whether T is a scalar operand of arithmetic with the given element type: a
/// RealOperand for Real elements, or a ComplexOperand for Complex elements.
///
/// @tparam T The operand type.
/// @tparam Element Element type.
template <typename T, typename Element>
concept ElementOperand =
    (!is_complex<Element> && RealOperand<T, typename Element::Scalar>) ||
    (is_complex<Element> && ComplexOperand<T, typename Element::Scalar>);

/// Whether T is a matrix operand of arithmetic with the given element type: a
/// RealMatrixOperand for Real elements, or a ComplexMatrixOperand for Complex
/// elements.
///
/// @tparam T The operand type.
/// @tparam Element Element type.
template <typename T, typename Element>
concept MatrixOperand =
    (!is_complex<Element> && RealMatrixOperand<T, typename Element::Scalar>) ||
    (is_complex<Element> && ComplexMatrixOperand<T, typename Element::Scalar>);

}  // namespace detail

}  // namespace slp
