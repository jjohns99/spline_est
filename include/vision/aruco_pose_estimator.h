#pragma once

#include <Eigen/Dense>
#include <ceres/ceres.h>

#include "lie_groups/se3.hpp"
#include "parameterizations/sen_parameterization.hpp"
#include "vision/camera_projection_residual.h"

namespace vision
{

class ArucoPoseEstimator
{
public:
  ArucoPoseEstimator(Eigen::Matrix<double, 2, 3> K, double s, Eigen::Matrix2d sqrt_W_cam);

  lie_groups::SE3d estimate_pose(std::vector<Eigen::Vector2d> corners);

private:
  Eigen::Matrix<double, 2, 3> K_;
  double s_;

  Eigen::Matrix2d sqrt_W_cam_;
  std::vector<Eigen::Vector3d> aruco_corners_;
};


} // namespace vision