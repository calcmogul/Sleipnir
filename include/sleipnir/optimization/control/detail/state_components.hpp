// Copyright (c) Sleipnir contributors

#pragma once

#include <concepts>
#include <cstddef>
#include <tuple>
#include <utility>

#include "sleipnir/autodiff/matrix.hpp"
#include "sleipnir/autodiff/pose2.hpp"
#include "sleipnir/autodiff/pose3.hpp"
#include "sleipnir/autodiff/real.hpp"
#include "sleipnir/autodiff/rotation2.hpp"
#include "sleipnir/autodiff/rotation3.hpp"
#include "sleipnir/autodiff/twist2.hpp"
#include "sleipnir/autodiff/twist3.hpp"

namespace slp::detail {

/// The type of a state component's derivative.
///
/// This primary template is for scalars, vectors, and twists.
///
/// @tparam State The state component's type.
template <typename State>
struct ComponentDerivative {
  /// Derivative type alias.
  using type = State;
};

// @cond Suppress Doxygen

template <typename Scalar>
struct ComponentDerivative<Rotation2<Scalar>> {
  using type = Real<Scalar>;
};

template <typename Scalar>
struct ComponentDerivative<Rotation3<Scalar>> {
  using type = RealVector<Scalar>;
};

template <typename Scalar>
struct ComponentDerivative<Pose2<Scalar>> {
  using type = Twist2<Scalar>;
};

template <typename Scalar>
struct ComponentDerivative<Pose3<Scalar>> {
  using type = Twist3<Scalar>;
};

// @endcond

/// Moves a scalar, vector, or twist.
///
/// @param x The state component.
/// @param k The displacement, which is a derivative times a duration.
/// @return The moved state component.
auto displace(const auto& x, const auto& k) {
  return x + k;
}

/// Moves a rotation.
///
/// @param x The rotation.
/// @param k The displacement in the rotation's own frame.
/// @return The moved rotation.
template <typename Scalar>
Rotation2<Scalar> displace(const Rotation2<Scalar>& x, const auto& k) {
  return x * Rotation2<Scalar>{k};
}

/// Moves a rotation.
///
/// @param x The rotation.
/// @param k The displacement in the rotation's own frame.
/// @return The moved rotation.
template <typename Scalar>
Rotation3<Scalar> displace(const Rotation3<Scalar>& x, const auto& k) {
  return x * Rotation3<Scalar>{k};
}

/// Moves a pose.
///
/// @param x The pose.
/// @param k The displacement in the pose's own frame.
/// @return The moved pose.
template <typename Scalar>
Pose2<Scalar> displace(const Pose2<Scalar>& x, const auto& k) {
  return x * k.exp();
}

/// Moves a pose.
///
/// @param x The pose.
/// @param k The displacement in the pose's own frame.
/// @return The moved pose.
template <typename Scalar>
Pose3<Scalar> displace(const Pose3<Scalar>& x, const auto& k) {
  return x * k.exp();
}

/// Returns the commutator of two derivatives of a rotation.
///
/// Only components whose displacements don't commute have an overload.
///
/// @param x The rotation, which selects the overload.
/// @param a The first derivative.
/// @param b The second derivative.
/// @return The commutator [a, b].
template <typename Scalar>
RealVector<Scalar> commutator([[maybe_unused]] const Rotation3<Scalar>& x,
                              const auto& a, const auto& b) {
  return cross(RealVector<Scalar>{a}, RealVector<Scalar>{b});
}

/// Returns the commutator of two derivatives of a pose.
///
/// @param x The pose, which selects the overload.
/// @param a The first derivative.
/// @param b The second derivative.
/// @return The commutator [a, b].
template <typename Scalar>
Twist2<Scalar> commutator([[maybe_unused]] const Pose2<Scalar>& x,
                          const auto& a, const auto& b) {
  const auto& v_a = a.linear();
  const auto& v_b = b.linear();
  const auto& ω_a = a.angular();
  const auto& ω_b = b.angular();

  return Twist2<Scalar>{
      RealVector{{ω_b * v_a[1] - ω_a * v_b[1]}, {ω_a * v_b[0] - ω_b * v_a[0]}},
      Real{Scalar(0)}};
}

/// Returns the commutator of two derivatives of a pose.
///
/// @param x The pose, which selects the overload.
/// @param a The first derivative.
/// @param b The second derivative.
/// @return The commutator [a, b].
template <typename Scalar>
Twist3<Scalar> commutator([[maybe_unused]] const Pose3<Scalar>& x,
                          const auto& a, const auto& b) {
  return Twist3<Scalar>{
      cross(a.angular(), b.linear()) + cross(a.linear(), b.angular()),
      cross(a.angular(), b.angular())};
}

/// Operations on a state, which is one component or a tuple of states.
///
/// This primary template is for one component. The vector conversions are only
/// for vector states.
///
/// @tparam State The state's type.
template <typename State>
struct StateComponents {
  /// Derivative type alias.
  using Derivative = typename ComponentDerivative<State>::type;

  /// Whether the state can be a vector.
  static constexpr bool CAN_BE_VECTOR =
      std::same_as<State, RealVector<typename State::Scalar>>;

  /// Calls a function with each state component and the matching component of
  /// each derivative.
  ///
  /// @param f The function f(x, ks...) to call.
  /// @param x The state.
  /// @param ks The derivatives, which are tuples if the state is.
  /// @return The results, which are a tuple if the state is.
  static auto map(auto&& f, const State& x, const auto&... ks) {
    return f(x, ks...);
  }

  /// Returns equality constraints for two states.
  ///
  /// @param lhs Left-hand side.
  /// @param rhs Right-hand side.
  /// @return The equality constraints.
  static auto equal(const State& lhs, const State& rhs) { return lhs == rhs; }

  /// Returns true if the state is a vector.
  ///
  /// @param x The state.
  /// @return True if the state is a vector.
  static constexpr bool is_vector([[maybe_unused]] const State& x) {
    return CAN_BE_VECTOR;
  }

  /// Converts a vector to a state.
  ///
  /// @param x The vector.
  /// @return The state.
  static State from_vector(const State& x) { return x; }

  /// Converts a state to a vector.
  ///
  /// @param x The state.
  /// @return The vector.
  static State to_vector(const State& x) { return x; }
};

// @cond Suppress Doxygen

template <typename... States>
struct StateComponents<std::tuple<States...>> {
  using Derivative =
      std::tuple<typename StateComponents<States>::Derivative...>;

  static constexpr bool CAN_BE_VECTOR = false;

  static auto map(auto&& f, const std::tuple<States...>& x, const auto&... ks) {
    auto map_component = [&]<size_t I, typename State> {
      return StateComponents<State>::map(f, std::get<I>(x), std::get<I>(ks)...);
    };
    return [&]<size_t... Is>(std::index_sequence<Is...>) {
      return std::tuple{map_component.template operator()<Is, States>()...};
    }(std::index_sequence_for<States...>{});
  }

  static auto equal(const std::tuple<States...>& lhs,
                    const std::tuple<States...>& rhs) {
    return [&]<size_t... Is>(std::index_sequence<Is...>) {
      return EqualityConstraints{StateComponents<States>::equal(
          std::get<Is>(lhs), std::get<Is>(rhs))...};
    }(std::index_sequence_for<States...>{});
  }
};

// @endcond

}  // namespace slp::detail
