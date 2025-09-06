#pragma once

#include <Eigen/Dense>

namespace utils
{

struct SE2IMUBiasParams
{
  bool est_bias = false;
  bool use_bias_spline = false;
  int bias_spline_k = 4;
  double bias_spline_dt = 0.1;

  bool gyro_bias_init = 0.0;
  Eigen::Vector2d accel_bias_init = Eigen::Vector2d::Zero();
};

} // namespace utils