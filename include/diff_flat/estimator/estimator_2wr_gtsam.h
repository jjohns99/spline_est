#pragma once

#include <vector>
#include <memory>
#include <chrono>
#include <Eigen/Dense>

#include "lie_groups/so3.hpp"
#include "lie_groups/se3.hpp"
#include "diff_flat/residuals/gtsam_aruco_pose.h"

#include <gtsam/geometry/Pose3.h>
#include <gtsam/linear/NoiseModel.h>
#include <gtsam/navigation/ImuBias.h>
#include <gtsam/navigation/ImuFactor.h>
#include <gtsam/inference/Symbol.h>
#include <gtsam/slam/BetweenFactor.h>
#include <gtsam/nonlinear/LevenbergMarquardtOptimizer.h>


namespace diff_flat
{

struct Estimator2WRgtsamParams
{
  double g = 9.81;
  lie_groups::SE3d T_b_c;

  // parameters to determine aruco pose covariance
  Eigen::Matrix3d cam_mat = Eigen::Matrix3d::Identity();
  double aruco_side_length;

  bool use_constant_bias = false;
};

struct gtsamSolveStats
{
  int iterations = 0;
  double time = 0.0;
};

class Estimator2WRgtsam
{
private:
  using Vector6d = Eigen::Matrix<double, 6, 1>;
  using Matrix6d = Eigen::Matrix<double, 6, 6>;

public:
  Estimator2WRgtsam(Estimator2WRgtsamParams params);
  void add_imu_measurements(std::shared_ptr<std::vector<std::pair<double, Vector6d>>> z_imu, Matrix6d imu_cov, Matrix6d bw_cov);
  void add_lm_pose_measurements(std::shared_ptr<std::vector<std::pair<double, std::vector<std::pair<int, lie_groups::SE3d>>>>> z_land, Eigen::Matrix2d pix_sigma);
  void add_lm_pose_measurements(std::shared_ptr<std::vector<std::pair<double, std::vector<std::pair<int, lie_groups::SE3d>>>>> z_land, Matrix6d pose_sigma);
  void set_landmark_truth(std::vector<lie_groups::SE3d> const& lm);

  gtsamSolveStats solve(bool print_progress = false);

  std::shared_ptr<std::vector<std::pair<double, lie_groups::SE3d>>> get_poses();

private:
  void set_aruco_cov_params();
  void get_aruco_pose_sqrt_W(lie_groups::SE3d const& T_l_c, Matrix6d& sqrt_W_lm);

  gtsam::Pose3 se3_to_gtsam(lie_groups::SE3d& T);
  lie_groups::SE3d gtsam_to_se3(gtsam::Pose3& pose);

  Estimator2WRgtsamParams est_params_;

  Matrix6d imu_cov_;
  Matrix6d bw_cov_;

  // parameters for determining aruco pose covariance
  Eigen::Matrix2d cam_feature_W_;
  std::vector<Eigen::Vector3d> aruco_corners_;
  Eigen::Matrix<double, 8, 8> W_cam_;

  // constant pose sqrt inv covariance (only used if provided, otherwise use camera covariance)
  Matrix6d pose_sqrt_W_;
  bool use_constant_pose_cov_ = false;

  std::shared_ptr<std::vector<std::pair<double, Vector6d>>> z_imu_;
  std::shared_ptr<std::vector<std::pair<double, std::vector<std::pair<int, lie_groups::SE3d>>>>> z_land_;

  // optimized imu poses at each camera image timestamp
  std::shared_ptr<std::vector<std::pair<double, lie_groups::SE3d>>> poses_;

  std::vector<lie_groups::SE3d> landmark_truth_;
};

} // namespace diff_flat