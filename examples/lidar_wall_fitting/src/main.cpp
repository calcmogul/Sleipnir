// Copyright (c) Sleipnir contributors

// Localizes a 2D lidar in a rectangular room by fitting lines to the room's
// walls in one scan.
//
// A segmentation step has grouped the scan's points by wall, but furniture and
// people in front of a wall block some of its beams, so their points end up in
// that wall's group. A least squares fit lets those points pull the walls
// toward them. A Cauchy loss of each point's distance from its wall ignores
// points much farther away than the range noise, and constraining adjacent
// walls to be perpendicular uses the fact that the room is rectangular.
//
// The lidar is at the origin of its own frame, so a wall's closest point to the
// origin is the lidar's closest point on that wall. Its norm is the lidar's
// distance from the wall, and the walls' directions give the lidar's heading.

#include <array>
#include <cmath>
#include <limits>
#include <numbers>
#include <optional>
#include <print>
#include <random>
#include <vector>

#include <Eigen/Core>
#include <sleipnir/autodiff/line2.hpp>
#include <sleipnir/autodiff/matrix.hpp>
#include <sleipnir/autodiff/real.hpp>
#include <sleipnir/optimization/problem.hpp>
#include <sleipnir/optimization/solver/exit_status.hpp>

/// A lidar point.
struct Point {
  /// The point's position in the lidar's frame.
  Eigen::Vector2d position;

  /// The index of the wall whose group the point is in.
  int wall;
};

/// A box-shaped obstacle aligned with the room's axes.
struct Box {
  /// The box's corner with the smallest coordinates, in the room's frame.
  Eigen::Vector2d min;

  /// The box's corner with the largest coordinates, in the room's frame.
  Eigen::Vector2d max;
};

/// A fitted wall.
struct Wall {
  /// The wall's unit direction in the lidar's frame.
  Eigen::Vector2d direction;

  /// The lidar's closest point on the wall, in the lidar's frame.
  Eigen::Vector2d closest_point;
};

/// Returns the distance along a ray to a box, or std::nullopt if the ray misses
/// it.
///
/// @param origin The ray's origin, outside the box.
/// @param direction The ray's unit direction.
/// @param box The box.
/// @return The distance along the ray to the box.
std::optional<double> ray_box_distance(const Eigen::Vector2d& origin,
                                       const Eigen::Vector2d& direction,
                                       const Box& box) {
  // The ray is inside the box's x and y extents between the distances where it
  // crosses each pair of sides, so it hits the box where the later entry
  // distance comes before the earlier exit distance
  Eigen::Vector2d t_min = (box.min - origin).cwiseQuotient(direction);
  Eigen::Vector2d t_max = (box.max - origin).cwiseQuotient(direction);
  double entry = t_min.cwiseMin(t_max).maxCoeff();
  double exit = t_min.cwiseMax(t_max).minCoeff();
  if (entry > exit || entry <= 0.0) {
    return std::nullopt;
  }
  return entry;
}

/// Fits lines to the walls.
///
/// @param points The lidar points.
/// @param robust Whether to use a Cauchy loss and constrain adjacent walls to
///     be perpendicular instead of using least squares.
/// @return The fitted walls, or std::nullopt if the solver failed.
std::optional<std::array<Wall, 4>> fit_walls(const std::vector<Point>& points,
                                             bool robust) {
  slp::Problem<double> problem;

  // Each wall's initial guess is the line through the first and last points in
  // its group
  std::vector<slp::Line2<double>> walls;
  std::vector<slp::RealVector<double>> directions;
  for (int wall = 0; wall < 4; ++wall) {
    std::vector<Eigen::Vector2d> group;
    for (const auto& point : points) {
      if (point.wall == wall) {
        group.push_back(point.position);
      }
    }
    auto& line = walls.emplace_back(problem.line2_decision_variable());
    line.set_value(group.front(), group.back() - group.front());
    directions.emplace_back(line.direction());
  }

  // The signed distance from a point p to a wall is d × (p − o), where d is
  // the wall's direction and o is its closest point to the origin. Points much
  // farther than c from their wall barely affect the Cauchy loss.
  constexpr double c = 0.03;
  slp::Real J = 0.0;
  for (const auto& [position, wall] : points) {
    const auto& d = directions[wall];
    auto o = walls[wall].closest_point_to_origin();
    auto r = d[0] * (position.y() - o[1]) - d[1] * (position.x() - o[0]);
    if (robust) {
      J += c * c * slp::log(1.0 + r * r / (c * c));
    } else {
      J += r * r;
    }
  }
  problem.minimize(J);

  // Adjacent walls are perpendicular, which also makes opposite walls parallel
  if (robust) {
    for (int wall = 0; wall < 3; ++wall) {
      problem.subject_to(directions[wall].dot(directions[wall + 1]) == 0.0);
    }
  }

  if (problem.solve() != slp::ExitStatus::SUCCESS) {
    return std::nullopt;
  }

  std::array<Wall, 4> result;
  for (int wall = 0; wall < 4; ++wall) {
    result[wall] = {walls[wall].direction().value(),
                    walls[wall].closest_point_to_origin().value()};
  }
  return result;
}

int main() {
  // The room is 6 m long along its x-axis and 4 m wide. Its walls are, in
  // order, y = 0, x = 6, y = 4, and x = 0.
  constexpr double length = 6.0;
  constexpr double width = 4.0;

  // The lidar's position and heading in the room
  const Eigen::Vector2d lidar_position{2.2, 1.5};
  constexpr double lidar_heading = 0.4;

  // A cabinet against wall x = 0, a sofa against wall y = 4, and a person
  // block some of the lidar's beams
  const std::vector<Box> obstacles{{{0.0, 0.8}, {0.5, 2.6}},
                                   {{2.6, 3.1}, {4.8, 4.0}},
                                   {{4.3, 0.8}, {4.7, 1.2}}};

  // Standard deviation of each range measurement
  constexpr double σ = 0.01;

  // The lidar takes 360 range measurements, one per degree. The seed is fixed
  // so the results are repeatable.
  std::mt19937 rng{1};
  std::normal_distribution<> range_noise{0.0, σ};
  std::vector<Point> points;
  for (int beam = 0; beam < 360; ++beam) {
    double angle = beam * std::numbers::pi / 180.0;
    Eigen::Vector2d room_direction{std::cos(lidar_heading + angle),
                                   std::sin(lidar_heading + angle)};

    // The beam's distance to each wall, in the walls' order
    std::array<double, 4> wall_distances{
        -lidar_position.y() / room_direction.y(),
        (length - lidar_position.x()) / room_direction.x(),
        (width - lidar_position.y()) / room_direction.y(),
        -lidar_position.x() / room_direction.x()};
    int wall = -1;
    double range = std::numeric_limits<double>::infinity();
    for (int i = 0; i < 4; ++i) {
      if (wall_distances[i] > 0.0 && wall_distances[i] < range) {
        wall = i;
        range = wall_distances[i];
      }
    }

    // An obstacle in front of the wall returns the beam first, but its point
    // stays in the wall's group
    for (const auto& obstacle : obstacles) {
      if (auto distance =
              ray_box_distance(lidar_position, room_direction, obstacle);
          distance && distance.value() < range) {
        range = distance.value();
      }
    }

    range += range_noise(rng);
    points.push_back(
        {range * Eigen::Vector2d{std::cos(angle), std::sin(angle)}, wall});
  }

  std::println("True position: ({:.4f}, {:.4f}) m, heading: {:.4f} rad",
               lidar_position.x(), lidar_position.y(), lidar_heading);

  for (bool robust : {false, true}) {
    auto walls = fit_walls(points, robust);
    if (!walls) {
      return 1;
    }

    // The lidar's distances from the walls x = 0 and y = 0 are its position in
    // the room. Wall y = 0 runs along the room's x-axis, so its direction in
    // the lidar's frame is the room's x-axis rotated by −heading. Lines have
    // no orientation, so the heading is only known up to a half turn.
    Eigen::Vector2d position{(*walls)[3].closest_point.norm(),
                             (*walls)[0].closest_point.norm()};
    const auto& d = (*walls)[0].direction;
    double heading = -std::atan2(d.y(), d.x());
    heading = std::remainder(heading, std::numbers::pi);

    std::println("{} position: ({:.4f}, {:.4f}) m, heading: {:.4f} rad",
                 robust ? "Robust fit" : "Least squares", position.x(),
                 position.y(), heading);
  }
}
