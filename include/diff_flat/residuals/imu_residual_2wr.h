#pragma once

#include <vector>
#include <memory>
#include <Eigen/Dense>
#include <ceres/ceres.h>

#include "lie_groups/so3.hpp"
#include "spline/rn_spline.hpp"
#include "diff_flat/models/two_wheel_robot.h"

namespace diff_flat
{

// uses differentially flat two wheel robot model to compute states
class IMUResidual2WR : public ceres::CostFunction
{
private:
  using SplineT = spline::RnSpline<Eigen::Map<Eigen::Vector2d>, 2>;
  using BiasSplineT = spline::RnSpline<Eigen::Map<Eigen::Vector3d>, 3>;
  using ModelT = diff_flat::TwoWheelRobot;
  using Vector6d = Eigen::Matrix<double, 6, 1>;
  using Matrix6d = Eigen::Matrix<double, 6, 6>;

public:
  IMUResidual2WR(Vector6d z_imu, double t, double g, Matrix6d sqrt_W, std::shared_ptr<SplineT> spl,
    std::shared_ptr<ModelT> robot_model, bool est_ext, bool use_precalibrated_imu_cam_transformation,
    lie_groups::SO3d const* R_w_b = nullptr, lie_groups::SO3d const* R_b_c = nullptr,
    std::shared_ptr<BiasSplineT> gb_spl = nullptr, std::shared_ptr<BiasSplineT> ab_spl = nullptr);

  virtual bool Evaluate(double const* const* parameters, double* residuals, double** jacobians) const override;

private:
  std::shared_ptr<SplineT> spline_;
  std::shared_ptr<ModelT> robot_model_;
  const Vector6d z_imu_;
  double t_;
  double g_;
  const Matrix6d sqrt_W_;
  bool est_ext_; // estimate extrinsic rotation between imu and wheel frame
  bool use_precalibrated_imu_cam_transformation_; // use precalibrated tranformation from imu to camera 
                                                  // to determine imu extrinsic rotation.
                                                  // est_ext_ will be ignored, and T_w^c must be supplied
                                                  // in parameters
  lie_groups::SO3d R_w_b_precalib_; // this is only used if est_ext_ = false
  lie_groups::SO3d R_b_c_; // this is only used if use_precalibrated_imu_cam_transformation = true

  // imu bias splines, if supplied. Otherwise assume biases are constant
  std::shared_ptr<BiasSplineT> gyro_bias_spline_;
  std::shared_ptr<BiasSplineT> accel_bias_spline_;
  bool use_bias_splines_;
};

} // namespace diff_flat