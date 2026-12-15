// Copyright (c) Sleipnir contributors

// Maps the straight edges of a corridor with a stereo camera rig while
// estimating the rig's trajectory (bundle adjustment with line landmarks).
//
// Man-made scenes have long straight edges, like wall–floor junctions and door
// frames, that stay detectable where point features are scarce. An infinite
// 3D line has four degrees of freedom, which a Line3 decision variable stores
// without constraints.
//
// A single camera can't observe absolute scale, and a camera moving straight
// down a corridor can't triangulate the lines parallel to its motion. A stereo
// rig's two cameras are a known baseline apart, which fixes the scale and
// triangulates those lines in every keyframe.
//
// Each detection is a 2D line segment. Its endpoints don't correspond to points
// on the 3D line, since detectors break and shorten edges, so the error of a
// detection is the pixel distance from each of its endpoints to the projected
// line.

#include <array>
#include <cmath>
#include <numbers>
#include <print>
#include <random>
#include <utility>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <sleipnir/autodiff/line3.hpp>
#include <sleipnir/autodiff/matrix.hpp>
#include <sleipnir/autodiff/pose3.hpp>
#include <sleipnir/autodiff/real.hpp>
#include <sleipnir/autodiff/twist3.hpp>
#include <sleipnir/optimization/problem.hpp>
#include <sleipnir/optimization/solver/exit_status.hpp>

/// A 3D line segment.
struct Segment {
  /// The first endpoint.
  Eigen::Vector3d start;

  /// The second endpoint.
  Eigen::Vector3d end;
};

/// A line segment detected in a camera image.
struct Detection {
  /// The index of the keyframe.
  int keyframe;

  /// The index of the camera in the rig.
  int camera;

  /// The index of the line.
  int line;

  /// The pixel coordinates (u, v) of the detected segment's endpoints.
  std::array<Eigen::Vector2d, 2> endpoints;
};

int main() {
  // Number of keyframes
  constexpr int N = 8;

  // Camera calibration: the focal length and principal point in pixels
  constexpr double f = 600.0;
  constexpr double cx = 640.0;
  constexpr double cy = 480.0;

  // Distance between the rig's two cameras
  constexpr double baseline = 0.2;

  // Standard deviation of a detected endpoint's pixel coordinates. Fitting a
  // line to an edge's pixels locates it to a fraction of a pixel.
  constexpr double σ_pixel = 0.5;

  // The corridor is 2 m wide, 2.5 m high, and 10 m long. It runs along the
  // world's x-axis, with z up. Its lines are the wall–floor and wall–ceiling
  // junctions, a door frame on each side wall, and a doorway in the end wall.
  const std::vector<Segment> true_lines{
      // Wall–floor and wall–ceiling junctions
      {{6.0, 1.0, 0.0}, {10.0, 1.0, 0.0}},
      {{6.0, -1.0, 0.0}, {10.0, -1.0, 0.0}},
      {{6.0, 1.0, 2.5}, {10.0, 1.0, 2.5}},
      {{6.0, -1.0, 2.5}, {10.0, -1.0, 2.5}},
      // Left door frame
      {{6.5, 1.0, 0.0}, {6.5, 1.0, 2.0}},
      {{7.4, 1.0, 0.0}, {7.4, 1.0, 2.0}},
      {{6.5, 1.0, 2.0}, {7.4, 1.0, 2.0}},
      // Right door frame
      {{8.0, -1.0, 0.0}, {8.0, -1.0, 2.0}},
      {{8.9, -1.0, 0.0}, {8.9, -1.0, 2.0}},
      {{8.0, -1.0, 2.0}, {8.9, -1.0, 2.0}},
      // End wall doorway
      {{10.0, 0.45, 0.0}, {10.0, 0.45, 2.0}},
      {{10.0, -0.45, 0.0}, {10.0, -0.45, 2.0}},
      {{10.0, -0.45, 2.0}, {10.0, 0.45, 2.0}},
  };
  const int L = static_cast<int>(true_lines.size());

  // The rig walks 0.5 m down the corridor per keyframe, weaving and yawing
  // slightly. The rig frame is x forward, y left, and z up. world2rig maps a
  // point in the rig's frame to the world frame.
  std::vector<slp::Pose3<double>> true_world2rig;
  for (int i = 0; i < N; ++i) {
    double phase = std::numbers::pi * i / 4.0;
    true_world2rig.emplace_back(
        Eigen::Vector3d{0.5 * i, 0.15 * std::sin(phase),
                        1.2 + 0.03 * std::sin(2.0 * phase)},
        Eigen::Quaterniond{Eigen::AngleAxisd{0.08 * std::sin(phase + 0.5),
                                             Eigen::Vector3d::UnitZ()}});
  }

  // The cameras are x right, y down, and z forward, and are half the baseline
  // to the left and right of the rig's origin
  const Eigen::Quaterniond rig2camera_rotation{Eigen::Matrix3d{
      {0.0, 0.0, 1.0},
      {-1.0, 0.0, 0.0},
      {0.0, -1.0, 0.0},
  }};
  const std::array rig2camera{
      slp::Pose3{Eigen::Vector3d{0.0, baseline / 2.0, 0.0},
                 rig2camera_rotation},
      slp::Pose3{Eigen::Vector3d{0.0, -baseline / 2.0, 0.0},
                 rig2camera_rotation},
  };

  // Every line is in view of both cameras in every keyframe. A detection covers
  // a random part of the line's projection, from within the first 20% of the
  // segment to within the last 20%, with pixel noise on each endpoint. The seed
  // is fixed so the results are repeatable.
  std::mt19937 rng{42};
  std::normal_distribution<> standard_normal;
  auto uniform = [&](double low, double high) {
    return std::uniform_real_distribution{low, high}(rng);
  };
  auto normal3 = [&](double σ) {
    return Eigen::Vector3d{σ * standard_normal(rng), σ * standard_normal(rng),
                           σ * standard_normal(rng)};
  };
  std::vector<Detection> detections;
  for (int i = 0; i < N; ++i) {
    for (int camera = 0; camera < 2; ++camera) {
      auto camera2world = (true_world2rig[i] * rig2camera[camera]).inverse();
      for (int line = 0; line < L; ++line) {
        const auto& [start, end] = true_lines[line];
        std::array fractions{uniform(0.0, 0.2), uniform(0.8, 1.0)};
        Detection& detection = detections.emplace_back(i, camera, line);
        for (int k = 0; k < 2; ++k) {
          Eigen::Vector3d point =
              (camera2world * (start + fractions[k] * (end - start))).value();
          detection.endpoints[k] = {
              f * point.x() / point.z() + cx + σ_pixel * standard_normal(rng),
              f * point.y() / point.z() + cy + σ_pixel * standard_normal(rng)};
        }
      }
    }
  }

  // Odometry chains noisy relative poses between keyframes for the initial
  // guess, with standard deviations of 2 cm and 0.01 rad per keyframe.
  // The first keyframe defines the world frame.
  std::vector<slp::Pose3<double>> odometry{true_world2rig[0]};
  for (int i = 0; i + 1 < N; ++i) {
    slp::Twist3 noise{normal3(0.02), normal3(0.01)};
    odometry.push_back(odometry[i] *
                       true_world2rig[i + 1].relative_to(true_world2rig[i]) *
                       noise.exp());
  }

  // Each line's initial guess, as if triangulated from a single keyframe, has
  // 10 cm of error per endpoint coordinate
  std::vector<Segment> initial_lines;
  for (const auto& [start, end] : true_lines) {
    initial_lines.push_back({start + normal3(0.1), end + normal3(0.1)});
  }

  // Root mean square position error of a trajectory against the truth
  auto rms_position_error = [&](auto&& position) {
    double sum = 0.0;
    for (int i = 0; i < N; ++i) {
      sum +=
          (position(i) - true_world2rig[i].translation().value()).squaredNorm();
    }
    return std::sqrt(sum / N);
  };

  // Root mean square distance from the true segments' endpoints to the
  // estimated lines. The distance from a point x to the line through p with
  // direction d is ‖(x − p) × d‖/‖d‖.
  auto rms_line_error = [&](auto&& point_and_direction) {
    double sum = 0.0;
    for (int line = 0; line < L; ++line) {
      auto [p, d] = point_and_direction(line);
      for (const auto& x : {true_lines[line].start, true_lines[line].end}) {
        sum += (x - p).cross(d).squaredNorm() / d.squaredNorm();
      }
    }
    return std::sqrt(sum / (2 * L));
  };

  std::println("Odometry RMS position error: {:.4f} m",
               rms_position_error(
                   [&](int i) { return odometry[i].translation().value(); }));
  std::println("Initial guess lines RMS endpoint distance: {:.4f} m",
               rms_line_error([&](int line) {
                 const auto& [start, end] = initial_lines[line];
                 return std::pair{start, Eigen::Vector3d{end - start}};
               }));

  slp::Problem<double> problem;

  // The first keyframe is fixed because it defines the world frame. The stereo
  // baseline fixes the scale.
  std::vector<slp::Pose3<double>> world2rig{odometry[0]};
  for (int i = 1; i < N; ++i) {
    auto& pose = world2rig.emplace_back(problem.pose3_decision_variable());
    pose.translation().set_value(odometry[i].translation().value());
    pose.rotation().set_value(odometry[i].rotation().value());
  }

  std::vector<slp::Line3<double>> lines;
  for (const auto& [start, end] : initial_lines) {
    auto& line = lines.emplace_back(problem.line3_decision_variable());
    line.set_value(start, end - start);
  }

  // The camera poses that map world points into each camera's frame
  std::vector<std::array<slp::Pose3<double>, 2>> camera2world;
  for (int i = 0; i < N; ++i) {
    camera2world.push_back({(world2rig[i] * rig2camera[0]).inverse(),
                            (world2rig[i] * rig2camera[1]).inverse()});
  }

  // The error of each detection is the distance from each of its endpoints to
  // the projected line, divided by the endpoints' noise standard deviation, so
  // the cost is the detections' negative log-likelihood up to a constant. The
  // distances are in normalized image coordinates (x̄, ȳ) = ((u − cx)/f,
  // (v − cy)/f), where the noise standard deviation is σ_pixel/f.
  constexpr double σ = σ_pixel / f;
  slp::Real J = 0.0;
  for (const auto& [i, camera, line, endpoints] : detections) {
    // The line's moment n in the camera's frame is normal to the plane
    // through the line and the camera center. Every point p on the line
    // satisfies n · p = 0, so its projection (x̄, ȳ, 1) = p/p_z does too.
    auto n = (camera2world[i][camera] * lines[line]).moment();

    // The squared distance from (x̄, ȳ) to the projected line is
    // (n · (x̄, ȳ, 1))²/(n₀² + n₁²)
    auto normal_sq = n[0] * n[0] + n[1] * n[1];
    for (const auto& endpoint : endpoints) {
      double x̄ = (endpoint.x() - cx) / f;
      double ȳ = (endpoint.y() - cy) / f;
      auto residual = n[0] * x̄ + n[1] * ȳ + n[2];
      J += residual * residual / normal_sq / (σ * σ);
    }
  }
  problem.minimize(J);

  // The cost's curvature is about 10⁷ along the rig positions, so rounding them
  // to double precision alone leaves a gradient near 10⁻⁸. The tolerance is
  // above that.
  if (problem.solve({.tolerance = 1e-6, .diagnostics = true}) !=
      slp::ExitStatus::SUCCESS) {
    return 1;
  }

  std::println("Solution RMS position error: {:.4f} m",
               rms_position_error(
                   [&](int i) { return world2rig[i].translation().value(); }));
  std::println(
      "Solution lines RMS endpoint distance: {:.4f} m",
      rms_line_error([&](int line) {
        return std::pair{
            Eigen::Vector3d{lines[line].closest_point_to_origin().value()},
            Eigen::Vector3d{lines[line].direction().value()}};
      }));
}
