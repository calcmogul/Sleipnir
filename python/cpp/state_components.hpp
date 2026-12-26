// Copyright (c) Sleipnir contributors

#pragma once

#include <nanobind/nanobind.h>

#include <concepts>
#include <cstddef>
#include <format>
#include <type_traits>

#include <sleipnir/autodiff/matrix.hpp>
#include <sleipnir/autodiff/pose2.hpp>
#include <sleipnir/autodiff/pose3.hpp>
#include <sleipnir/autodiff/real.hpp>
#include <sleipnir/autodiff/rotation2.hpp>
#include <sleipnir/autodiff/rotation3.hpp>
#include <sleipnir/autodiff/submatrix.hpp>
#include <sleipnir/autodiff/twist2.hpp>
#include <sleipnir/autodiff/twist3.hpp>
#include <sleipnir/optimization/control/detail/state_components.hpp>

#include "real_vector_caster.hpp"  // IWYU pragma: keep

namespace slp::detail {

/// Operations on a Python state, which is one component or a tuple of states.
/// The component types are looked up at runtime.
template <>
struct StateComponents<nanobind::object> {
 private:
  /// Throws if an object isn't a tuple with the given size.
  ///
  /// @param object The object.
  /// @param size The size.
  static void check_tuple(const nanobind::object& object, size_t size) {
    if (!nanobind::isinstance<nanobind::tuple>(object) ||
        nanobind::len(object) != size) {
      throw nanobind::type_error(
          std::format("Expected a tuple with {} elements to match the state, "
                      "got {}.",
                      size, nanobind::repr(object).c_str())
              .c_str());
    }
  }

  /// Converts an object to a C++ type, and throws if it can't be converted.
  ///
  /// @tparam T The type.
  /// @param object The object.
  /// @return The converted object.
  template <typename T>
  static T cast(const nanobind::object& object) {
    try {
      return nanobind::cast<T>(object);
    } catch (const nanobind::cast_error&) {
      // Python only has RealMatrix
      using PyT = std::conditional_t<std::same_as<T, RealVector<double>>,
                                     RealMatrix<double>, T>;
      throw nanobind::type_error(
          std::format("Expected a {}, got a {}.",
                      nanobind::type_name(nanobind::type<PyT>()).c_str(),
                      nanobind::type_name(object.type()).c_str())
              .c_str());
    }
  }

  /// Calls a function with a state component converted to the first matching
  /// C++ type.
  ///
  /// @tparam State The first type to try.
  /// @tparam States The other types to try.
  /// @param x The state component.
  /// @param f The function.
  /// @return The function's return value.
  template <typename State, typename... States>
  static auto visit_types(const nanobind::object& x, auto&& f) {
    if (nanobind::isinstance<State>(x)) {
      return f(nanobind::cast<const State&>(x));
    }
    if constexpr (sizeof...(States) > 0) {
      return visit_types<States...>(x, f);
    } else {
      throw nanobind::type_error(
          std::format("States can't contain a {}.",
                      nanobind::type_name(x.type()).c_str())
              .c_str());
    }
  }

  /// Calls a function with a state component converted to its C++ type.
  ///
  /// @param x The state component.
  /// @param f The function.
  /// @return The function's return value.
  static auto visit(const nanobind::object& x, auto&& f) {
    if (nanobind::isinstance<Submatrix<RealMatrix<double>>>(x)) {
      return f(cast<RealMatrix<double>>(x));
    }
    return visit_types<Real<double>, RealMatrix<double>, Rotation2<double>,
                       Rotation3<double>, Pose2<double>, Pose3<double>,
                       Twist2<double>, Twist3<double>>(x, f);
  }

 public:
  /// Derivative type alias.
  using Derivative = nanobind::object;

  /// Whether the state can be a vector. The object's type is only known at
  /// runtime.
  static constexpr bool CAN_BE_VECTOR = true;

  /// Calls a function with each state component and the matching component of
  /// each derivative.
  ///
  /// @param f The function f(x, ks...) to call.
  /// @param x The state.
  /// @param ks The derivatives, which are tuples if the state is.
  /// @return The results, which are a tuple if the state is.
  static nanobind::object map(auto&& f, const nanobind::object& x,
                              const auto&... ks) {
    if (nanobind::isinstance<nanobind::tuple>(x)) {
      const size_t size = nanobind::len(x);
      (check_tuple(ks, size), ...);

      nanobind::list results;
      for (size_t i = 0; i < size; ++i) {
        results.append(
            map(f, nanobind::object{x[i]}, nanobind::object{ks[i]}...));
      }
      return nanobind::tuple{results};
    }

    return visit(x, [&]<typename State>(const State& x) {
      using Derivative = typename ComponentDerivative<State>::type;
      return nanobind::cast(f(x, cast<Derivative>(ks)...));
    });
  }

  /// Returns equality constraints for two states.
  ///
  /// @param lhs Left-hand side.
  /// @param rhs Right-hand side.
  /// @return The equality constraints.
  static EqualityConstraints<double> equal(const nanobind::object& lhs,
                                           const nanobind::object& rhs) {
    if (nanobind::isinstance<nanobind::tuple>(lhs)) {
      const size_t size = nanobind::len(lhs);
      check_tuple(rhs, size);

      EqualityConstraints<double> result{};
      for (size_t i = 0; i < size; ++i) {
        result = {result,
                  equal(nanobind::object{lhs[i]}, nanobind::object{rhs[i]})};
      }
      return result;
    }

    return visit(lhs, [&]<typename State>(const State& lhs) {
      return EqualityConstraints<double>{lhs == cast<State>(rhs)};
    });
  }

  /// Returns true if the state is a vector.
  ///
  /// @param x The state.
  /// @return True if the state is a vector.
  static bool is_vector(const nanobind::object& x) {
    RealVector<double> vector;
    return nanobind::try_cast(x, vector);
  }

  /// Converts a vector to a state.
  ///
  /// @param x The vector.
  /// @return The state.
  static nanobind::object from_vector(const RealVector<double>& x) {
    return nanobind::cast(x);
  }

  /// Converts a state to a vector, and throws if it isn't one.
  ///
  /// @param x The state.
  /// @return The vector.
  static RealVector<double> to_vector(const nanobind::object& x) {
    return cast<RealVector<double>>(x);
  }
};

}  // namespace slp::detail
