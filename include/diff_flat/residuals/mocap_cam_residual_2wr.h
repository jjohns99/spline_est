#pragma once

#include <vector>
#include <memory>

#include <Eigen/Dense>
#include <ceres/ceres.h>

#include "lie_groups/se3.hpp"
#include "spline/rn_spline.hpp"
#include "diff_flat/models/two_wheel_robot.h"

namespace diff_flat
{

class MocapCamResidual : public ceres::SizedCostFunction<6, 7, 1>
{
private:
  using SplineT = spline::RnSpline<Eigen::Map<Eigen::Vector2d>, 2>;
  using ModelT = diff_flat::TwoWheelRobot;
  using Vector6d = Eigen::Matrix<double, 6, 1>;
  using Matrix6d = Eigen::Matrix<double, 6, 6>;

public:
  MocapCamResidual(lie_groups::SE3d z_mocap, double t, lie_groups::SE3d T_c_w, std::shared_ptr<SplineT> spl, std::shared_ptr<ModelT> robot_model);

  virtual bool Evaluate(double const* const* parameters, double* residuals, double** jacobians) const override;

private:
  std::shared_ptr<SplineT> spline_;
  std::shared_ptr<ModelT> robot_model_;
  double t_;
  lie_groups::SE3d z_mocap_;
  lie_groups::SE3d T_c_w_;

};

} // namespace diff_flat