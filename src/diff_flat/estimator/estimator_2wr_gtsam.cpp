#include "diff_flat/estimator/estimator_2wr_gtsam.h"

namespace diff_flat
{

Estimator2WRgtsam::Estimator2WRgtsam(Estimator2WRgtsamParams params) : 
  est_params_{params}
{}

void Estimator2WRgtsam::add_imu_measurements(std::shared_ptr<std::vector<std::pair<double, Vector6d>>> z_imu, Matrix6d imu_cov, Matrix6d bw_cov)
{
  z_imu_ = z_imu;
  imu_cov_ = imu_cov;
  bw_cov_ = bw_cov;
}

void Estimator2WRgtsam::add_lm_pose_measurements(std::shared_ptr<std::vector<std::pair<double, std::vector<std::pair<int, lie_groups::SE3d>>>>> z_land, Eigen::Matrix2d cam_feat_W)
{
  z_land_ = z_land;
  cam_feature_W_ = cam_feat_W;
  set_aruco_cov_params();
}

void Estimator2WRgtsam::add_lm_pose_measurements(std::shared_ptr<std::vector<std::pair<double, std::vector<std::pair<int, lie_groups::SE3d>>>>> z_land, Matrix6d pose_sqrt_W)
{
  z_land_ = z_land;
  pose_sqrt_W_ = pose_sqrt_W;
  use_constant_pose_cov_ = true;
}

void Estimator2WRgtsam::set_landmark_truth(std::vector<lie_groups::SE3d> const& lm)
{
  landmark_truth_ = lm;
}

gtsamSolveStats Estimator2WRgtsam::solve(bool print_progress)
{
  gtsam::NonlinearFactorGraph graph;
  gtsam::Values initial;

  if(z_land_ != nullptr)
  {
    int num_pose = 0;
    for(auto const& z_land : *z_land_)
    {
      initial.insert(num_pose, gtsam::Pose3());
      for(auto& meas : z_land.second)
      {
        Matrix6d sqrt_W;
        if(use_constant_pose_cov_) sqrt_W = pose_sqrt_W_;
        else get_aruco_pose_sqrt_W(meas.second, sqrt_W);
        
        gtsam::noiseModel::Gaussian::shared_ptr noise = gtsam::noiseModel::Gaussian::SqrtInformation(sqrt_W);
        graph.add(boost::make_shared<GtsamArucoPose>(num_pose, landmark_truth_[meas.first], est_params_.T_b_c.inverse(), meas.second, noise));
      }
      num_pose++;
    }
  }

  if(z_imu_ != nullptr)
  {
    // set preintegration params
    auto preint_params = gtsam::PreintegrationParams::MakeSharedU(est_params_.g);
    preint_params->setAccelerometerCovariance(imu_cov_.block<3,3>(3,3));
    preint_params->setGyroscopeCovariance(imu_cov_.block<3,3>(0,0));
    preint_params->setIntegrationCovariance(Eigen::Matrix3d::Identity() * 1e-8);
    preint_params->setUse2ndOrderCoriolis(false);
    preint_params->setOmegaCoriolis(Eigen::Vector3d::Zero());

    gtsam::PreintegratedImuMeasurements accum(preint_params);

    int imu_ind = 1;
    gtsam::Key bias_key = gtsam::Symbol('b', 0);
    gtsam::Key vel_key = gtsam::Symbol('v', 0);
    // add initial velocity and bias parameters
    initial.insert(vel_key++, gtsam::Vector3());
    initial.insert(bias_key++, gtsam::imuBias::ConstantBias());

    int num_poses = z_land_->size();
    for(int i = 0; i < num_poses - 1; ++i)
    {
      // add unconstrained velocity variable
      initial.insert(vel_key, gtsam::Vector3());

      // add bias parameters periodically
      if(!est_params_.use_constant_bias)
      {
        if(i % 10 == 0)
        {
          gtsam::Symbol b1 = bias_key - 1;
          gtsam::Symbol b2 = bias_key;

          gtsam::noiseModel::Gaussian::shared_ptr bias_noise = gtsam::noiseModel::Gaussian::Covariance(bw_cov_);
          graph.add(boost::make_shared<gtsam::BetweenFactor<gtsam::imuBias::ConstantBias>>(b1, b2, gtsam::imuBias::ConstantBias(), bias_noise));

          initial.insert(bias_key++, gtsam::imuBias::ConstantBias());
        }
      }

      // preintegrate imu between camera poses
      while(z_imu_->at(imu_ind).first < z_land_->at(i+1).first)
      {
        double dt = z_imu_->at(imu_ind).first - z_imu_->at(imu_ind-1).first;
        Vector6d imu_meas = z_imu_->at(imu_ind).second;
        if(imu_meas.hasNaN()) std::cout << "nan\n";
        accum.integrateMeasurement(imu_meas.tail<3>(), imu_meas.head<3>(), dt);
        imu_ind++;
      }

      // add imu factor
      gtsam::ImuFactor imu_factor(i, vel_key - 1, i + 1, vel_key, bias_key - 1, accum);
      graph.add(imu_factor);
      accum.resetIntegration();
      vel_key++;
    }
  }

  gtsam::LevenbergMarquardtParams params;
  params.verbosityLM = print_progress ? gtsam::LevenbergMarquardtParams::VerbosityLM::SUMMARY : gtsam::LevenbergMarquardtParams::VerbosityLM::SILENT;
  params.relativeErrorTol = 1e-6;

  gtsam::LevenbergMarquardtOptimizer opt = gtsam::LevenbergMarquardtOptimizer(graph, initial, params);

  auto start = std::chrono::high_resolution_clock::now();
  gtsam::Values result = opt.optimize();
  auto stop = std::chrono::high_resolution_clock::now();

  poses_.reset(new std::vector<std::pair<double, lie_groups::SE3d>>());
  for(int i = 0; i < z_land_->size(); ++i) 
  {
    gtsam::Pose3 opt_pose = result.at<gtsam::Pose3>(i);
    poses_->push_back(std::make_pair(z_land_->at(i).first, gtsam_to_se3(opt_pose)));
  }

  gtsamSolveStats ret = gtsamSolveStats();
  ret.iterations = opt.iterations();
  ret.time = static_cast<double>(std::chrono::duration_cast<std::chrono::microseconds>(stop-start).count()) * 1e-6;

  return ret;
}

std::shared_ptr<std::vector<std::pair<double, lie_groups::SE3d>>> Estimator2WRgtsam::get_poses()
{
  return poses_;
}

void Estimator2WRgtsam::set_aruco_cov_params()
{
  W_cam_.setZero();
  for(int i = 0; i < 4; ++i) W_cam_.block<2,2>(2*i, 2*i) = cam_feature_W_;

  aruco_corners_.push_back(est_params_.aruco_side_length/2.0 * (Eigen::Vector3d() << -1.0, 1.0, 0.0).finished());
  aruco_corners_.push_back(est_params_.aruco_side_length/2.0 * (Eigen::Vector3d() << 1.0, 1.0, 0.0).finished());
  aruco_corners_.push_back(est_params_.aruco_side_length/2.0 * (Eigen::Vector3d() << 1.0, -1.0, 0.0).finished());
  aruco_corners_.push_back(est_params_.aruco_side_length/2.0 * (Eigen::Vector3d() << -1.0, -1.0, 0.0).finished());
}

void Estimator2WRgtsam::get_aruco_pose_sqrt_W(lie_groups::SE3d const& T_l_c, Matrix6d& sqrt_W_lm)
{
  Eigen::Matrix<double, 8, 6> J_aruco_est;
  for(int i = 0; i < aruco_corners_.size(); ++i)
  {
    Eigen::Vector3d corner_c = T_l_c * aruco_corners_[i];
    Eigen::Matrix<double, 2, 3> dpi_dcorner = (Eigen::Matrix<double, 2, 3>() << 1.0/corner_c(2), 0.0, -corner_c(0)/std::pow(corner_c(2), 2),
                                                                                0.0, 1.0/corner_c(2), -corner_c(1)/std::pow(corner_c(2), 2)).finished();
    Eigen::Matrix<double, 3, 6> dcorner_dT;
    dcorner_dT.block<3,3>(0,0).setIdentity();
    dcorner_dT.block<3,3>(0,3) = -lie_groups::SO3d::hat(corner_c);
    J_aruco_est.block<2,6>(2*i, 0) = est_params_.cam_mat.block<2,2>(0,0) * dpi_dcorner * dcorner_dT;
  }
  Matrix6d lm_pose_W = J_aruco_est.transpose() * W_cam_ * J_aruco_est;

  // gtsam uses [r, t].transpose() instead of [t, r].transpose(). Need to flip
  Matrix6d lm_pose_W_flip = (Matrix6d() << lm_pose_W.block<3,3>(3,3), lm_pose_W.block<3,3>(3,0), 
                                           lm_pose_W.block<3,3>(0,3), lm_pose_W.block<3,3>(0,0)).finished();

  Eigen::LLT<Matrix6d> chol(lm_pose_W_flip);
  assert(chol.info() == Eigen::Success); // will fail if cov isn't positive definite
  
  sqrt_W_lm = chol.matrixL().transpose();
}

gtsam::Pose3 Estimator2WRgtsam::se3_to_gtsam(lie_groups::SE3d& T)
{
  return gtsam::Pose3(T.matrix());
}

lie_groups::SE3d Estimator2WRgtsam::gtsam_to_se3(gtsam::Pose3& pose)
{
  return lie_groups::SE3d(pose.matrix());
}

} // namespace diff_flat