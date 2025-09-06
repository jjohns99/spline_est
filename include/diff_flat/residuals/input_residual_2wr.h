#pragma once

#include <vector>
#include <memory>
#include <Eigen/Dense>
#include <ceres/ceres.h>

#include "spline/rn_spline.hpp"
#include "diff_flat/models/two_wheel_robot.h"

namespace diff_flat
{

// uses differentially flat two wheel robot model to compute states
class InputResidual2WR : public ceres::CostFunction
{
private:
  using SplineT = spline::RnSpline<Eigen::Map<Eigen::Vector2d>, 2>;
  using ModelT = diff_flat::TwoWheelRobot;

public:
  InputResidual2WR(Eigen::Vector2d z_inp, double t, int ind, Eigen::Matrix2d sqrt_W, std::shared_ptr<SplineT> spl,
    std::shared_ptr<ModelT> robot_model, bool est_coeffs, bool est_time_offset, double* dt_input = nullptr);

  virtual bool Evaluate(double const* const* parameters, double* residuals, double** jacobians) const override;

protected:
  std::shared_ptr<SplineT> spline_;
  std::shared_ptr<ModelT> robot_model_;
  const Eigen::Vector2d z_inp_;
  double t_;
  int ind_; // used to make sure spline control point indices line up, given that dt_input can change
  const Eigen::Matrix2d sqrt_W_;
  bool est_coeffs_; // estimate wheel rotation coefficients
  bool est_time_offset_; // estimate the time difference between the IMU clock
                         // and the clock reference for the inputs
  double dt_input_precalib_; // this is only used if est_time_offset_ = false
};

} // namespace diff_flat