#pragma once

#include <vector>
#include <cmath>
#include <Eigen/Dense>
#include <ceres/ceres.h>

#include "lie_groups/so3.hpp"
#include "lie_groups/se3.hpp"

namespace vision
{

class CameraProjectionResidual : public ceres::SizedCostFunction<2, 7>
{
public:
  CameraProjectionResidual(Eigen::Vector2d z, Eigen::Matrix<double, 2, 3> K, Eigen::Vector3d p, Eigen::Matrix2d sqrt_W);
  virtual bool Evaluate(double const* const* parameters, double* residuals, double** jacobians) const override;

private:
  Eigen::Vector2d z_;
  Eigen::Matrix<double, 2, 3> K_;
  Eigen::Vector3d p_;
  Eigen::Matrix2d sqrt_W_;

};

} // namespace vision