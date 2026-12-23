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

/// How rk4() moves a state component along its derivatives.
///
/// This primary template is for scalars, vectors, and twists.
///
/// @tparam State The state component's type.
template <typename State>
struct StateSpace {
  /// Derivative type alias.
  using Derivative = State;

  /// Moves a state component.
  ///
  /// @param x The state component.
  /// @param k The displacement, which is a derivative times a duration.
  /// @return The moved state component.
  static auto displace(const State& x, const auto& k) { return x + k; }

  /// Returns k + c[a, b], where [a, b] is the commutator of a and b.
  ///
  /// The commutator is zero if the order of displacements doesn't matter.
  ///
  /// @param k The displacement.
  /// @param c The commutator's coefficient.
  /// @param a The first derivative.
  /// @param b The second derivative.
  /// @return The corrected displacement.
  static auto add_commutator(const auto& k, [[maybe_unused]] const auto& c,
                             [[maybe_unused]] const auto& a,
                             [[maybe_unused]] const auto& b) {
    return k;
  }
};

// @cond Suppress Doxygen

template <typename Scalar>
struct StateSpace<Rotation2<Scalar>> {
  using Derivative = Real<Scalar>;

  static Rotation2<Scalar> displace(const Rotation2<Scalar>& x,
                                    const Real<Scalar>& k) {
    return x * Rotation2<Scalar>{k};
  }

  static Real<Scalar> add_commutator(const Real<Scalar>& k, const Real<Scalar>&,
                                     const Real<Scalar>&, const Real<Scalar>&) {
    return k;
  }
};

template <typename Scalar>
struct StateSpace<Rotation3<Scalar>> {
  using Derivative = RealVector<Scalar>;

  static Rotation3<Scalar> displace(const Rotation3<Scalar>& x,
                                    const RealVector<Scalar>& k) {
    return x * Rotation3<Scalar>{k};
  }

  static RealVector<Scalar> add_commutator(const RealVector<Scalar>& k,
                                           const Real<Scalar>& c,
                                           const RealVector<Scalar>& a,
                                           const RealVector<Scalar>& b) {
    return k + c * cross(a, b);
  }
};

template <typename Scalar>
struct StateSpace<Pose2<Scalar>> {
  using Derivative = Twist2<Scalar>;

  static Pose2<Scalar> displace(const Pose2<Scalar>& x,
                                const Twist2<Scalar>& k) {
    return x * k.exp();
  }

  static Twist2<Scalar> add_commutator(const Twist2<Scalar>& k,
                                       const Real<Scalar>& c,
                                       const Twist2<Scalar>& a,
                                       const Twist2<Scalar>& b) {
    const auto& v_a = a.linear();
    const auto& v_b = b.linear();
    const auto& ω_a = a.angular();
    const auto& ω_b = b.angular();

    return k + c * Twist2<Scalar>{RealVector{{ω_b * v_a[1] - ω_a * v_b[1]},
                                             {ω_a * v_b[0] - ω_b * v_a[0]}},
                                  Real{Scalar(0)}};
  }
};

template <typename Scalar>
struct StateSpace<Pose3<Scalar>> {
  using Derivative = Twist3<Scalar>;

  static Pose3<Scalar> displace(const Pose3<Scalar>& x,
                                const Twist3<Scalar>& k) {
    return x * k.exp();
  }

  static Twist3<Scalar> add_commutator(const Twist3<Scalar>& k,
                                       const Real<Scalar>& c,
                                       const Twist3<Scalar>& a,
                                       const Twist3<Scalar>& b) {
    return k + c * Twist3<Scalar>{cross(a.angular(), b.linear()) +
                                      cross(a.linear(), b.angular()),
                                  cross(a.angular(), b.angular())};
  }
};

// @endcond

/// Operations on a state, which is one component or a tuple of states.
///
/// This primary template is for one component. The vector conversions are only
/// for vector states.
///
/// @tparam State The state's type.
template <typename State>
struct StateComponents {
  /// Derivative type alias.
  using Derivative = typename StateSpace<State>::Derivative;

  /// Whether the state can be a vector.
  static constexpr bool CAN_BE_VECTOR =
      std::same_as<State, RealVector<typename State::Scalar>>;

  /// Calls a function with each state component and the matching component of
  /// each derivative.
  ///
  /// @param f The function f(space, x, ks...) to call, where space is the
  ///     component's StateSpace.
  /// @param x The state.
  /// @param ks The derivatives, which are tuples if the state is.
  /// @return The results, which are a tuple if the state is.
  static auto map(auto&& f, const State& x, const auto&... ks) {
    return f(StateSpace<State>{}, x, ks...);
  }

  /// Returns equality constraints for two states.
  ///
  /// @param lhs Left-hand side.
  /// @param rhs Right-hand side.
  /// @return The equality constraints.
  static auto equal(const State& lhs, const State& rhs) { return lhs == rhs; }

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
