#pragma once

#include <vector>
#include <memory>
#include <Eigen/Dense>
#include <ceres/ceres.h>

#include "lie_groups/se2.hpp"
#include "lie_groups/so3.hpp"
#include "lie_groups/se3.hpp"
#include "spline/rn_spline.hpp"
#include "diff_flat/models/two_wheel_robot.h"

namespace diff_flat
{

// uses differentially flat two wheel robot model to compute states
class ArucoPoseResidual2WR : public ceres::CostFunction
{
private:
  using SplineT = spline::RnSpline<Eigen::Map<Eigen::Vector2d>, 2>;
  using ModelT = diff_flat::TwoWheelRobot;
  using Vector6d = Eigen::Matrix<double, 6, 1>;
  using Matrix6d = Eigen::Matrix<double, 6, 6>;

public:
  ArucoPoseResidual2WR(lie_groups::SE3d const& z_pose, lie_groups::SE3d const& T_i_l, int pre_eval_id, Matrix6d sqrt_W, std::shared_ptr<SplineT> spl,
    std::shared_ptr<ModelT> robot_model, bool est_ext, lie_groups::SE3d* T_w_c = nullptr);

  virtual bool Evaluate(double const* const* parameters, double* residuals, double** jacobians) const override;

private:
  std::shared_ptr<SplineT> spline_;
  std::shared_ptr<ModelT> robot_model_;
  const lie_groups::SE3d z_pose_; // tx from lth landmark frame to camera frame
  const lie_groups::SE3d T_i_l_;
  int pre_eval_id_;
  const Matrix6d sqrt_W_;
  bool est_ext_; // estimate extrinsic tx between camera and wheel frame
  lie_groups::SE3d T_c_w_precalib_; // this is only used if est_ext_ = false
};

} // namespace diff_flat