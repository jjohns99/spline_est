#pragma once

#include <vector>
#include <memory>
#include <cmath>
#include <limits>
#include <ceres/ceres.h>
#include <Eigen/Dense>

#include "lie_groups/so2.hpp"
#include "lie_groups/se2.hpp"
#include "spline/rn_spline.hpp"

#include "diff_flat/residuals/se2_df_spline_imu_residual.h"
#include "diff_flat/residuals/se2_df_spline_range_bearing_residual.h"
#include "diff_flat/residuals/se2_df_spline_input_residual.h"
#include "diff_flat/residuals/se2_df_spline_input_vel_residual.h"
#include "diff_flat/residuals/se2_df_spline_pose_eval_callback.h"

#include "utils/se2_imu_bias_params.h"

namespace diff_flat
{

class SE2DFSplineOptimizer
{
private:
  using SplineT = spline::RnSpline<Eigen::Map<Eigen::Vector2d>, 2>;
  using GyroBiasSplineT = spline::RnSpline<Eigen::Map<Eigen::Matrix<double, 1, 1>>, 1>;
  using AccelBiasSplineT = SplineT;

public:

  SE2DFSplineOptimizer();

  void add_imu_measurements(std::shared_ptr<std::vector<std::pair<double, Eigen::Vector3d>>> z_imu, Eigen::Matrix3d sqrt_W, 
    utils::SE2IMUBiasParams bias_params = utils::SE2IMUBiasParams());
  void add_range_bearing_measurements(std::shared_ptr<std::vector<std::pair<double, std::vector<std::pair<int, Eigen::Vector2d>>>>> z_rb, Eigen::Matrix2d sqrt_W);
  // if force_torque, input represents (force, torque). Otherwise, it represents (vel, omega)
  void add_input_measurements(std::shared_ptr<std::vector<std::pair<double, Eigen::Vector2d>>> z_inp, Eigen::Matrix2d sqrt_W, bool force_torque = true);
  void set_landmark_truth(std::vector<Eigen::Vector2d> const& lm);
  // must be called after all measurements have been added
  void init_spline(double dt, int k, std::vector<Eigen::Vector2d>* init_guess = nullptr);
  void init_uni_model(UnicycleParams uni_params);
  ceres::Solver::Summary solve();
  std::shared_ptr<SplineT> get_spline();
  std::shared_ptr<UnicycleDiffFlat> get_uni_model();
  void get_gyro_bias(double* d);
  void get_gyro_bias(std::shared_ptr<GyroBiasSplineT>& spl);
  void get_accel_bias(Eigen::Vector2d* vec);
  void get_accel_bias(std::shared_ptr<AccelBiasSplineT>& spl);

private:
  void setup_opt(ceres::Problem& problem);
  void set_start_and_end_time();
  
  std::shared_ptr<SplineT> spline_;
  std::shared_ptr<std::vector<Eigen::Map<Eigen::Vector2d>>> ctrl_pts_;

  std::shared_ptr<UnicycleDiffFlat> uni_model_;

  // ceres::Problem doesn't take ownership of eval callbacks,
  // so we have to delete it
  std::unique_ptr<ceres::EvaluationCallback> lm_eval_callback_;

  double start_time_;
  double end_time_;
  int k_;

  Eigen::Matrix3d sqrt_W_imu_;
  Eigen::Matrix2d sqrt_W_rb_;
  Eigen::Matrix2d sqrt_W_inp_;

  std::shared_ptr<std::vector<std::pair<double, Eigen::Vector3d>>> z_imu_;
  std::shared_ptr<std::vector<std::pair<double, std::vector<std::pair<int, Eigen::Vector2d>>>>> z_rb_;
  std::shared_ptr<std::vector<std::pair<double, Eigen::Vector2d>>> z_inp_;

  utils::SE2IMUBiasParams imu_bias_params_;

  // use these if use_bias_splines = false
  double* gyro_bias_;
  Eigen::Map<Eigen::Vector2d> accel_bias_;
  // otherwise, use these
  std::shared_ptr<GyroBiasSplineT> gyro_bias_spline_;
  std::shared_ptr<AccelBiasSplineT> accel_bias_spline_;
  std::shared_ptr<std::vector<Eigen::Map<Eigen::Matrix<double, 1, 1>>>> gyro_bias_ctrl_pts_;
  std::shared_ptr<std::vector<Eigen::Map<Eigen::Vector2d>>> accel_bias_ctrl_pts_;

  // indicates whether input is (force, torque) or (vel, omega)
  bool force_torque_;

  std::vector<Eigen::Vector2d> landmark_truth_;
};

} // namespace diff_flat