#include "vision/aruco_pose_estimator.h"

namespace vision
{

ArucoPoseEstimator::ArucoPoseEstimator(Eigen::Matrix<double, 2, 3> K, double s, Eigen::Matrix2d sqrt_W_cam) :
  K_{K}, s_{s}, sqrt_W_cam_{sqrt_W_cam}
{
  aruco_corners_.push_back(s/2.0 * (Eigen::Vector3d() << -1.0, 1.0, 0.0).finished());
  aruco_corners_.push_back(s/2.0 * (Eigen::Vector3d() << 1.0, 1.0, 0.0).finished());
  aruco_corners_.push_back(s/2.0 * (Eigen::Vector3d() << 1.0, -1.0, 0.0).finished());
  aruco_corners_.push_back(s/2.0 * (Eigen::Vector3d() << -1.0, -1.0, 0.0).finished());
}

lie_groups::SE3d ArucoPoseEstimator::estimate_pose(std::vector<Eigen::Vector2d> corners)
{
  assert(corners.size() == 4);

  ceres::Problem problem;
  lie_groups::Map<lie_groups::SE3d> T_lc(new double[7]{0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 1.0});
  problem.AddParameterBlock(T_lc.data(), 7, new SEnParameterization<lie_groups::SE3d>());
  std::vector<double*> params;
  params.push_back(T_lc.data());

  // make sure corners are in same order as aruco_corners_
  for(int i = 0; i < corners.size(); ++i)
  {
    ceres::CostFunction* r_proj = new CameraProjectionResidual(corners[i], K_, aruco_corners_[i], sqrt_W_cam_);
    problem.AddResidualBlock(r_proj, nullptr, params);
  }

  ceres::Solver::Options solver_options;
  solver_options.linear_solver_type = ceres::SPARSE_NORMAL_CHOLESKY;
  solver_options.minimizer_progress_to_stdout = false;
  solver_options.num_threads = 1;
  solver_options.max_num_iterations = 50;

  ceres::Solver::Summary summary;
  ceres::Solve(solver_options, &problem, &summary);    
  // std::cout << summary.FullReport();

  return T_lc;
}

} // namespace vision