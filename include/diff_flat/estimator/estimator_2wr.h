#pragma once

#include <vector>
#include <memory>
#include <cmath>
#include <limits>
#include <Eigen/Dense>
#include <ceres/ceres.h>

#include "lie_groups/so2.hpp"
#include "lie_groups/se2.hpp"
#include "lie_groups/se3.hpp"
#include "spline/rn_spline.hpp"

#include "parameterizations/son_parameterization.hpp"
#include "parameterizations/sen_parameterization.hpp"
#include "diff_flat/models/two_wheel_robot.h"
#include "diff_flat/residuals/imu_residual_2wr.h"
#include "diff_flat/residuals/aruco_pose_residual_2wr.h"
#include "diff_flat/residuals/input_residual_2wr.h"
#include "diff_flat/residuals/se2_df_spline_pose_eval_callback.h"
#include "residuals/rn_spline_pos_residual.hpp"
#include "diff_flat/residuals/mocap_cam_residual_2wr.h"

#include <iostream>

namespace diff_flat
{

struct Estimator2WRParams
{
  bool est_cam_ext = false;
  bool est_imu_ext = false;
  bool est_wheel_constants = false;
  bool est_inp_time_offset = false;

  bool bound_inp_time_offset = false;

  double g = 9.81;
  lie_groups::SO3d R_w_b; // used as initial guess if est_imu_ext == true
  lie_groups::SE3d T_c_w; // used as initial guess if est_cam_ext == true
  double dt_input = 0.0; // used as initial guess if est_inp_time_offset == true
  // k_wheel not included here because it will be a parameter of robot_model_

  // option to use a precalibrated transformation from imu to camera.
  // this will only be used if est_cam_ext = true.
  // if this is set to true and est_cam_ext = true, R_w_b will not be used
  // or calibrated (i.e. est_imu_ext will be ignored), but imu extrinsic
  // rotation will be determined
  // if this is set to false, R_w_b must be provided or est_imu_ext
  // must be true.
  // IMPORTANT: set this to false if est_cam_ext is false! R_w_b must be
  //  set in this case
  bool use_precalibrated_imu_cam_transformation = false;
  lie_groups::SE3d T_b_c;

  bool use_bias_splines = false; // use splines for imu biases. assume constant if false
  int bias_spline_k;
  double bias_spline_dt;

  // initial guess for imu biases
  Eigen::Vector3d gyro_bias = Eigen::Vector3d::Zero();
  Eigen::Vector3d accel_bias = Eigen::Vector3d::Zero();

  // parameters to determine aruco pose covariance
  Eigen::Matrix3d cam_mat = Eigen::Matrix3d::Identity();
  double aruco_side_length;
};

// base estimator class that R2 and SE2 estimators inherit from
template <typename SplineT, int MEM>
class Estimator2WRBase
{
protected:
  using BiasSplineT = spline::RnSpline<Eigen::Map<Eigen::Vector3d>, 3>;
  using Vector6d = Eigen::Matrix<double, 6, 1>;
  using Matrix6d = Eigen::Matrix<double, 6, 6>;

public:
  Estimator2WRBase(Estimator2WRParams est_params) : est_params_{est_params}
  {}

  virtual void add_imu_measurements(std::shared_ptr<std::vector<std::pair<double, Vector6d>>> z_imu, Matrix6d sqrt_W) = 0;
  virtual void add_lm_pose_measurements(std::shared_ptr<std::vector<std::pair<double, std::vector<std::pair<int, lie_groups::SE3d>>>>> z_land, Eigen::Matrix2d cam_feat_W) = 0;
  virtual void add_lm_pose_measurements(std::shared_ptr<std::vector<std::pair<double, std::vector<std::pair<int, lie_groups::SE3d>>>>> z_land, Matrix6d pose_sqrt_W) = 0;
  virtual void set_landmark_truth(std::vector<lie_groups::SE3d> const& lm) = 0;
  virtual void init_spline(double dt, int k, std::vector<Eigen::Matrix<double, MEM, 1>> const* init_guess = nullptr) = 0;
  virtual ceres::Solver::Summary solve(bool print_calib_progress = true) = 0;
  virtual std::shared_ptr<SplineT> get_spline() = 0;
  virtual void get_gyro_bias(Eigen::Vector3d* vec) = 0;
  virtual void get_gyro_bias(std::shared_ptr<BiasSplineT>& spl) = 0;
  virtual void get_accel_bias(Eigen::Vector3d* vec) = 0;
  virtual void get_accel_bias(std::shared_ptr<BiasSplineT>& spl) = 0;
  Estimator2WRParams& get_params()
  {
    return est_params_;
  }

protected:
  Estimator2WRParams est_params_;
};


class Estimator2WR : public Estimator2WRBase<spline::RnSpline<Eigen::Map<Eigen::Vector2d>, 2>, 2>
{
private:
  using SplineT = spline::RnSpline<Eigen::Map<Eigen::Vector2d>, 2>;

public:
  Estimator2WR(Estimator2WRParams est_params);

  void add_imu_measurements(std::shared_ptr<std::vector<std::pair<double, Vector6d>>> z_imu, Matrix6d sqrt_W) override;
  // use this function if you want pose covariance to be determined from camera covariance
  void add_lm_pose_measurements(std::shared_ptr<std::vector<std::pair<double, std::vector<std::pair<int, lie_groups::SE3d>>>>> z_land, Eigen::Matrix2d cam_feat_W) override;
  // use this function if you want to give constant pose covariance
  void add_lm_pose_measurements(std::shared_ptr<std::vector<std::pair<double, std::vector<std::pair<int, lie_groups::SE3d>>>>> z_land, Matrix6d pose_sqrt_W) override;
  void add_input_measurements(std::shared_ptr<std::vector<std::pair<double, Eigen::Vector2d>>> z_inp, Eigen::Matrix2d sqrt_W);
  void set_landmark_truth(std::vector<lie_groups::SE3d> const& lm) override;
  // must be called after all measurements have been added
  void init_spline(double dt, int k, std::vector<Eigen::Vector2d> const* init_guess = nullptr) override;
  void init_robot_model(TwoWheelRobotParams robot_params);
  ceres::Solver::Summary solve(bool print_calib_progress = true) override;
  std::shared_ptr<SplineT> get_spline() override;
  std::shared_ptr<TwoWheelRobot> get_robot_model();
  lie_groups::SO3d get_imu_ext();
  lie_groups::SE3d get_cam_ext();
  Eigen::Vector2d get_wheel_constants();
  double get_input_time_offset();
  // provide bias getters for spline biases or constant biases
  void get_gyro_bias(Eigen::Vector3d* vec) override;
  void get_gyro_bias(std::shared_ptr<BiasSplineT>& spl) override;
  void get_accel_bias(Eigen::Vector3d* vec) override;
  void get_accel_bias(std::shared_ptr<BiasSplineT>& spl) override;

  // function to compute spline control points that fit true positions. this is mainly for debugging
  // std::shared_ptr<SplineT> compute_truth_spline(std::vector<std::pair<double, Eigen::Vector2d>> const& positions, int spline_k, double spline_dt);
  void add_truth_position_measurements(std::shared_ptr<std::vector<std::pair<double, Eigen::Vector2d>>> z_pos);

  // calibrate the transformation from the camera to the motion capture coordinate system
  // this assumes that get_cam_ext() will return a reasonable value for T_c_w_ (i.e. it is precalibrated)
  // and that the base frame of the spline is the same as the base frame of the motion capture poses
  std::pair<double, lie_groups::SE3d> calibrate_mocap_cam_transformation(std::vector<std::pair<double, lie_groups::SE3d>> const& z_mocap,
    lie_groups::SE3d* T_guess, double* time_offset_guess);

private:
  void setup_opt(ceres::Problem& problem);
  void set_start_and_end_time();
  void set_aruco_cov_params();
  void get_aruco_pose_sqrt_W(lie_groups::SE3d const& T_l_c, Matrix6d& sqrt_W_lm);
  
  std::shared_ptr<SplineT> spline_;
  std::shared_ptr<std::vector<Eigen::Map<Eigen::Vector2d>>> ctrl_pts_;

  std::shared_ptr<TwoWheelRobot> robot_model_;

  // ceres::Problem doesn't take ownership of eval callbacks,
  // so we have to delete it
  std::unique_ptr<ceres::EvaluationCallback> lm_eval_callback_;

  double start_time_;
  double end_time_;
  int k_;

  Matrix6d sqrt_W_imu_;
  Eigen::Matrix2d sqrt_W_inp_;

  // parameters for determining aruco pose covariance
  Eigen::Matrix2d cam_feature_W_;
  std::vector<Eigen::Vector3d> aruco_corners_;
  Eigen::Matrix<double, 8, 8> W_cam_;

  // constant pose sqrt inv covariance (only used if provided, otherwise use camera covariance)
  Matrix6d pose_sqrt_W_;
  bool use_constant_pose_cov_ = false;

  std::shared_ptr<std::vector<std::pair<double, Vector6d>>> z_imu_;
  std::shared_ptr<std::vector<std::pair<double, std::vector<std::pair<int, lie_groups::SE3d>>>>> z_land_;
  std::shared_ptr<std::vector<std::pair<double, Eigen::Vector2d>>> z_inp_;

  // only used for debugging
  std::shared_ptr<std::vector<std::pair<double, Eigen::Vector2d>>> z_pos_;

  lie_groups::Map<lie_groups::SO3d> R_w_b_; // only used if est_params.est_imu_ext == true
  lie_groups::Map<lie_groups::SE3d> T_c_w_; // only used if est_params.est_cam_ext == true
  Eigen::Map<Eigen::Vector2d> k_wheel_; // only used if est_params.est_wheel_constants == true
  double* dt_input_; // only used if est_params.est_wheel_constants == true

  // use these if use_bias_splines = false
  Eigen::Map<Eigen::Vector3d> gyro_bias_;
  Eigen::Map<Eigen::Vector3d> accel_bias_;
  // otherwise, use these
  std::shared_ptr<BiasSplineT> gyro_bias_spline_;
  std::shared_ptr<BiasSplineT> accel_bias_spline_;
  std::shared_ptr<std::vector<Eigen::Map<Eigen::Vector3d>>> gyro_bias_ctrl_pts_;
  std::shared_ptr<std::vector<Eigen::Map<Eigen::Vector3d>>> accel_bias_ctrl_pts_;

  std::vector<lie_groups::SE3d> landmark_truth_;
};

} // namespace diff_flat