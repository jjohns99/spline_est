#include "diff_flat/estimator/estimator_2wr.h"

namespace diff_flat
{

Estimator2WR::Estimator2WR(Estimator2WRParams est_params) :
  Estimator2WRBase<SplineT, 2>{est_params}, R_w_b_{nullptr}, T_c_w_{nullptr}, k_wheel_{nullptr}, dt_input_{nullptr}, gyro_bias_{nullptr}, accel_bias_{nullptr}
{}

void Estimator2WR::add_imu_measurements(std::shared_ptr<std::vector<std::pair<double, Vector6d>>> z_imu, Matrix6d sqrt_W)
{
  z_imu_ = z_imu;
  sqrt_W_imu_ = sqrt_W;
}

void Estimator2WR::add_lm_pose_measurements(std::shared_ptr<std::vector<std::pair<double, std::vector<std::pair<int, lie_groups::SE3d>>>>> z_land, Eigen::Matrix2d cam_feat_W)
{
  z_land_ = z_land;
  cam_feature_W_ = cam_feat_W;
  set_aruco_cov_params();
}

void Estimator2WR::add_lm_pose_measurements(std::shared_ptr<std::vector<std::pair<double, std::vector<std::pair<int, lie_groups::SE3d>>>>> z_land, Matrix6d pose_sqrt_W)
{
  z_land_ = z_land;
  pose_sqrt_W_ = pose_sqrt_W;
  use_constant_pose_cov_ = true;
}

void Estimator2WR::add_input_measurements(std::shared_ptr<std::vector<std::pair<double, Eigen::Vector2d>>> z_inp, Eigen::Matrix2d sqrt_W)
{
  z_inp_ = z_inp;
  sqrt_W_inp_ = sqrt_W;
}

// this is for debugging purposes
void Estimator2WR::add_truth_position_measurements(std::shared_ptr<std::vector<std::pair<double, Eigen::Vector2d>>> z_pos)
{
  z_pos_ = z_pos;
}

void Estimator2WR::set_landmark_truth(std::vector<lie_groups::SE3d> const& lm)
{
  landmark_truth_ = lm;
}

// must be called after all measurements have been added
void Estimator2WR::init_spline(double dt, int k, std::vector<Eigen::Vector2d> const* init_guess)
{
  k_ = k;
  set_start_and_end_time();

  ctrl_pts_.reset(new std::vector<Eigen::Map<Eigen::Vector2d>>);
  if(init_guess == nullptr)
  {
    int num_cp = static_cast<int>(std::ceil((end_time_ - start_time_)/dt)) + k;
    for(int i = 0; i < num_cp; ++i)
      ctrl_pts_->emplace_back(new double[2]{i*0.1, 0.0});
  }
  else
  {
    for(int i = 0; i < init_guess->size(); ++i)
      ctrl_pts_->emplace_back(new double[2]{init_guess->at(i)(0), init_guess->at(i)(1)});
  }

  spline_.reset(new SplineT(k));
  spline_->init_ctrl_pts(ctrl_pts_, start_time_, dt);

  // initialize imu bias splines, if desired
  if(est_params_.use_bias_splines)
  {
    gyro_bias_ctrl_pts_.reset(new std::vector<Eigen::Map<Eigen::Vector3d>>);
    accel_bias_ctrl_pts_.reset(new std::vector<Eigen::Map<Eigen::Vector3d>>);
    int num_cp = static_cast<int>(std::ceil((end_time_ - start_time_)/est_params_.bias_spline_dt)) + est_params_.bias_spline_k;
    for(int i = 0; i < num_cp; ++i)
    {
      gyro_bias_ctrl_pts_->emplace_back(new double[3]{est_params_.gyro_bias(0), est_params_.gyro_bias(1), est_params_.gyro_bias(2)});
      accel_bias_ctrl_pts_->emplace_back(new double[3]{est_params_.accel_bias(0), est_params_.accel_bias(1), est_params_.accel_bias(2)});
    }

    gyro_bias_spline_.reset(new BiasSplineT(est_params_.bias_spline_k));
    accel_bias_spline_.reset(new BiasSplineT(est_params_.bias_spline_k));
    gyro_bias_spline_->init_ctrl_pts(gyro_bias_ctrl_pts_, start_time_, est_params_.bias_spline_dt);
    accel_bias_spline_->init_ctrl_pts(accel_bias_ctrl_pts_, start_time_, est_params_.bias_spline_dt);
  }
}

void Estimator2WR::init_robot_model(TwoWheelRobotParams robot_params)
{
  robot_model_.reset(new TwoWheelRobot(robot_params));
}

ceres::Solver::Summary Estimator2WR::solve(bool print_calib_progress)
{
  ceres::Problem problem;
  setup_opt(problem);

  ceres::Solver::Options solver_options;
  solver_options.linear_solver_type = ceres::SPARSE_NORMAL_CHOLESKY;
  solver_options.minimizer_progress_to_stdout = print_calib_progress;
  solver_options.num_threads = 1;
  solver_options.max_num_iterations = 200;
  solver_options.check_gradients = false;

  ceres::Solver::Summary summary;
  ceres::Solve(solver_options, &problem, &summary);    
  if(print_calib_progress) std::cout << summary.FullReport();
  return summary;
}

std::shared_ptr<spline::RnSpline<Eigen::Map<Eigen::Vector2d>, 2>> Estimator2WR::get_spline()
{
  return spline_;
}


std::shared_ptr<TwoWheelRobot> Estimator2WR::get_robot_model()
{
  return robot_model_;
}

void Estimator2WR::setup_opt(ceres::Problem& problem)
{
  // can only set problem options in constructor, unfortunately
  if(z_land_ != nullptr)
  {
    std::vector<double> t_pre_eval;
    for(auto const& z : *z_land_) t_pre_eval.push_back(z.first);
    
    ceres::Problem::Options problem_options;
    lm_eval_callback_.reset(new SE2DFSplinePoseEvalCallback(t_pre_eval, spline_));
    problem_options.evaluation_callback = lm_eval_callback_.get();

    problem = ceres::Problem(problem_options);
  }

  // for(auto& ctrl_pt : *ctrl_pts_)
  // {
  //   problem.AddParameterBlock(ctrl_pt.data(), 2, new SEnParameterization<typename SE2::NonmapT>());
  // }

  // add calibration parameters to problem, if they are to be estimated
  if(!est_params_.use_precalibrated_imu_cam_transformation && est_params_.est_imu_ext)
  {
    Eigen::Quaterniond q = est_params_.R_w_b.mem();
    new (&R_w_b_) lie_groups::Map<lie_groups::SO3d>(new double[4]{q.x(), q.y(), q.z(), q.w()});
    problem.AddParameterBlock(R_w_b_.data(), 4, new SOnParameterization<lie_groups::SO3d>());
  }

  if(est_params_.est_cam_ext)
  {
    Eigen::Quaterniond q = est_params_.T_c_w.rotation().mem();
    Eigen::Vector3d tr = est_params_.T_c_w.translation();
    new (&T_c_w_) lie_groups::Map<lie_groups::SE3d>(new double[7]{tr(0), tr(1), tr(2), q.x(), q.y(), q.z(), q.w()});
    problem.AddParameterBlock(T_c_w_.data(), 7, new SEnParameterization<lie_groups::SE3d>());
  }

  if(est_params_.est_wheel_constants)
  {
    new (&k_wheel_) Eigen::Map<Eigen::Vector2d>(new double[2]{robot_model_->get_params().k_r, robot_model_->get_params().k_l});
    problem.AddParameterBlock(k_wheel_.data(), 2);
  }

  if(est_params_.est_inp_time_offset)
  {
    dt_input_ = new double{est_params_.dt_input};
    problem.AddParameterBlock(dt_input_, 1);
    if(est_params_.bound_inp_time_offset)
    {
      problem.SetParameterLowerBound(dt_input_, 0, -spline_->get_dt()/2.0);
      problem.SetParameterUpperBound(dt_input_, 0, spline_->get_dt()/2.0);
    }
  }

  // add IMU residuals to problem
  if(z_imu_ != nullptr)
  {
    if(!est_params_.use_bias_splines)
    {
      new (&gyro_bias_) Eigen::Map<Eigen::Vector3d>(new double[3]{est_params_.gyro_bias(0), est_params_.gyro_bias(1), est_params_.gyro_bias(2)});
      new (&accel_bias_) Eigen::Map<Eigen::Vector3d>(new double[3]{est_params_.accel_bias(0), est_params_.accel_bias(1), est_params_.accel_bias(2)});
      problem.AddParameterBlock(gyro_bias_.data(), 3);
      problem.AddParameterBlock(accel_bias_.data(), 3);
    }

    for(auto const& z_imu : *z_imu_)
    {
      int i = spline_->get_i(z_imu.first);
      ceres::CostFunction* r_imu = new IMUResidual2WR(z_imu.second, z_imu.first, est_params_.g, sqrt_W_imu_, spline_, robot_model_, 
              est_params_.est_imu_ext, est_params_.use_precalibrated_imu_cam_transformation, 
              ((est_params_.use_precalibrated_imu_cam_transformation && est_params_.est_cam_ext) || est_params_.est_imu_ext) ? nullptr : &est_params_.R_w_b, 
              est_params_.use_precalibrated_imu_cam_transformation ? &est_params_.T_b_c.rotation() : nullptr,
              est_params_.use_bias_splines ? gyro_bias_spline_ : nullptr, est_params_.use_bias_splines ? accel_bias_spline_ : nullptr);
      std::vector<double*> params;
      for(int j = 0; j < k_; ++j) params.push_back(ctrl_pts_->at(i + 1 + j).data());
      if(est_params_.use_bias_splines)
      {
        int i_bias = gyro_bias_spline_->get_i(z_imu.first);
        for(int j = 0; j < est_params_.bias_spline_k; ++j) params.push_back(gyro_bias_ctrl_pts_->at(i_bias + 1 + j).data());
        for(int j = 0; j < est_params_.bias_spline_k; ++j) params.push_back(accel_bias_ctrl_pts_->at(i_bias + 1 + j).data());
      }
      else
      {
        params.push_back(gyro_bias_.data());
        params.push_back(accel_bias_.data());
      }
      if(!est_params_.use_precalibrated_imu_cam_transformation && est_params_.est_imu_ext) params.push_back(R_w_b_.data());
      if(est_params_.use_precalibrated_imu_cam_transformation) params.push_back(T_c_w_.data());
      problem.AddResidualBlock(r_imu, nullptr, params);
    }
  }

  // add landmark residuals to problem
  if(z_land_ != nullptr)
  {
    for(int ind = 0; ind < z_land_->size(); ++ind)
    {
      double t = z_land_->at(ind).first;
      int i = spline_->get_i(t);
      std::vector<double*> params;
      for(int j = 0; j < k_; ++j) params.push_back(ctrl_pts_->at(i + 1 + j).data());
      if(est_params_.est_cam_ext) params.push_back(T_c_w_.data());

      for(auto const& z_land : z_land_->at(ind).second)
      {
        Matrix6d lm_sqrt_W;
        if(!use_constant_pose_cov_) get_aruco_pose_sqrt_W(z_land.second, lm_sqrt_W);
        else lm_sqrt_W = pose_sqrt_W_;
        ceres::CostFunction* r_land = new ArucoPoseResidual2WR(z_land.second, landmark_truth_[z_land.first], ind, lm_sqrt_W,
                spline_, robot_model_, est_params_.est_cam_ext, est_params_.est_cam_ext ? nullptr : &est_params_.T_c_w);
        problem.AddResidualBlock(r_land, nullptr, params);
      }
    }
  }

  // add input residuals to problem
  if(z_inp_ != nullptr)
  {
    for(auto const& z_inp : *z_inp_)
    {
      int i = spline_->get_i(z_inp.first);
      ceres::CostFunction* r_inp = new InputResidual2WR(z_inp.second, z_inp.first, i + 1, sqrt_W_inp_, spline_, robot_model_, est_params_.est_wheel_constants, 
              est_params_.est_inp_time_offset, est_params_.est_inp_time_offset ? nullptr : &est_params_.dt_input); // don't give wheel constants here, they come from robot_model_
      std::vector<double*> params;
      for(int j = 0; j < k_; ++j) params.push_back(ctrl_pts_->at(i + 1 + j).data());
      if(est_params_.est_wheel_constants) params.push_back(k_wheel_.data());
      if(est_params_.est_inp_time_offset) params.push_back(dt_input_);
      problem.AddResidualBlock(r_inp, nullptr, params);
    }
  }

  if(z_pos_ != nullptr)
  {
    for(auto const& z_pos : *z_pos_)
    {
      int i = spline_->get_i(z_pos.first);
      ceres::CostFunction* r_pos = new RnSplinePosResidual<2>(z_pos.second, z_pos.first, spline_, 0.0001 * Eigen::Matrix2d::Identity());
      std::vector<double*> params;
      for(int j = 0; j < k_; ++j) params.push_back(ctrl_pts_->at(i + 1 + j).data());
      problem.AddResidualBlock(r_pos, nullptr, params);
    }
  }
}

void Estimator2WR::set_start_and_end_time()
{
  // this assumes that the measurement vectors are ordered by time
  double t0_imu = (z_imu_ != nullptr) ? z_imu_->at(0).first : std::numeric_limits<double>::infinity();
  double t0_land = (z_land_ != nullptr) ? z_land_->at(0).first : std::numeric_limits<double>::infinity();
  double t0_inp = (z_inp_ != nullptr) ? z_inp_->at(0).first : std::numeric_limits<double>::infinity();
  double tf_imu = (z_imu_ != nullptr) ? z_imu_->back().first : -std::numeric_limits<double>::infinity();
  double tf_land = (z_land_ != nullptr) ? z_land_->back().first : -std::numeric_limits<double>::infinity();
  double tf_inp = (z_inp_ != nullptr) ? z_inp_->back().first : -std::numeric_limits<double>::infinity();
  
  start_time_ = std::min({t0_imu, t0_land, t0_inp});
  end_time_ = std::max({tf_imu, tf_land, tf_inp});
}

lie_groups::SO3d Estimator2WR::get_imu_ext()
{
  if(!est_params_.use_precalibrated_imu_cam_transformation && est_params_.est_imu_ext) return R_w_b_;
  else if(est_params_.use_precalibrated_imu_cam_transformation) return (T_c_w_.rotation() * est_params_.T_b_c.rotation()).inverse();
  else return est_params_.R_w_b;
}

lie_groups::SE3d Estimator2WR::get_cam_ext()
{
  return est_params_.est_cam_ext ? T_c_w_ : est_params_.T_c_w;
}

Eigen::Vector2d Estimator2WR::get_wheel_constants()
{
  return est_params_.est_wheel_constants ? k_wheel_ : 
    (Eigen::Vector2d() << robot_model_->get_params().k_r, robot_model_->get_params().k_r).finished();
}

double Estimator2WR::get_input_time_offset()
{
  return est_params_.est_inp_time_offset ? *dt_input_ : est_params_.dt_input;
}

void Estimator2WR::get_gyro_bias(Eigen::Vector3d* vec)
{
  assert(vec != nullptr);
  *vec = gyro_bias_;
}

void Estimator2WR::get_gyro_bias(std::shared_ptr<BiasSplineT>& spl)
{
  assert(gyro_bias_spline_ != nullptr);
  spl = gyro_bias_spline_;
}

void Estimator2WR::get_accel_bias(Eigen::Vector3d* vec)
{
  assert(vec != nullptr);
  *vec = accel_bias_;
}

void Estimator2WR::get_accel_bias(std::shared_ptr<BiasSplineT>& spl)
{
  assert(accel_bias_spline_ != nullptr);
  spl = accel_bias_spline_;
}

void Estimator2WR::set_aruco_cov_params()
{
  W_cam_.setZero();
  for(int i = 0; i < 4; ++i) W_cam_.block<2,2>(2*i, 2*i) = cam_feature_W_;

  aruco_corners_.push_back(est_params_.aruco_side_length/2.0 * (Eigen::Vector3d() << -1.0, 1.0, 0.0).finished());
  aruco_corners_.push_back(est_params_.aruco_side_length/2.0 * (Eigen::Vector3d() << 1.0, 1.0, 0.0).finished());
  aruco_corners_.push_back(est_params_.aruco_side_length/2.0 * (Eigen::Vector3d() << 1.0, -1.0, 0.0).finished());
  aruco_corners_.push_back(est_params_.aruco_side_length/2.0 * (Eigen::Vector3d() << -1.0, -1.0, 0.0).finished());
}

void Estimator2WR::get_aruco_pose_sqrt_W(lie_groups::SE3d const& T_l_c, Matrix6d& sqrt_W_lm)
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
  Eigen::LLT<Matrix6d> chol(lm_pose_W);
  assert(chol.info() == Eigen::Success); // will fail if cov isn't positive definite
  
  sqrt_W_lm = chol.matrixL().transpose();
}

std::pair<double, lie_groups::SE3d> Estimator2WR::calibrate_mocap_cam_transformation(std::vector<std::pair<double, lie_groups::SE3d>> const& z_mocap,
    lie_groups::SE3d* T_guess, double* time_offset_guess)
{
  lie_groups::Map<lie_groups::SE3d> T_c_m(new double[7]{T_guess->translation()(0), T_guess->translation()(1), T_guess->translation()(2), 
    T_guess->rotation().mem().x(), T_guess->rotation().mem().y(), T_guess->rotation().mem().z(), T_guess->rotation().mem().w()});
  double* mocap_time_offset = new double{*time_offset_guess};

  ceres::Problem problem;
  problem.AddParameterBlock(T_c_m.data(), 7, new SEnParameterization<lie_groups::SE3d>());
  problem.AddParameterBlock(mocap_time_offset, 1);
  problem.SetParameterLowerBound(mocap_time_offset, 0, -spline_->get_dt());
  problem.SetParameterUpperBound(mocap_time_offset, 0, spline_->get_dt());

  for(auto const& z : z_mocap)
  {
    if(!spline_->get_time_range().valid(z.first)) continue;

    ceres::SizedCostFunction<6, 7, 1>* r_mocap = new MocapCamResidual(z.second, z.first, get_cam_ext(), spline_, robot_model_);

    std::vector<double*> params;
    params.push_back(T_c_m.data());
    params.push_back(mocap_time_offset);

    problem.AddResidualBlock(r_mocap, nullptr, params);
  }

  ceres::Solver::Options solver_options;
  solver_options.linear_solver_type = ceres::SPARSE_NORMAL_CHOLESKY;
  solver_options.minimizer_progress_to_stdout = true;
  solver_options.num_threads = 1;
  solver_options.max_num_iterations = 200;
  solver_options.check_gradients = false;

  std::cout << "Calibrating transformation from camera frame to mocap frame and time offset\n";
  ceres::Solver::Summary summary;
  ceres::Solve(solver_options, &problem, &summary);
  std::cout << summary.FullReport();

  std::cout << "T_c_m: " << T_c_m.matrix() << "\n";
  std::cout << "Time offset: " << *mocap_time_offset << "\n";

  return std::make_pair(*mocap_time_offset, T_c_m);
}

// std::shared_ptr<spline::RnSpline<Eigen::Map<Eigen::Vector2d>, 2>> Estimator2WR::compute_truth_spline(std::vector<std::pair<double, Eigen::Vector2d>> const& positions, int spline_k, double spline_dt)
// {
//   // initialize "truth" spline
//   int num_cp = static_cast<int>(std::ceil((positions.back().first - positions[0].first)/spline_dt)) + spline_k;
//   std::shared_ptr<std::vector<Eigen::Map<Eigen::Vector2d>>> ctrl_pts(new std::vector<Eigen::Map<Eigen::Vector2d>>);
//   std::vector<Eigen::Vector2d> ctrl_pts_initial;
//   for(int i = 0; i < num_cp; ++i)
//   {
//     ctrl_pts->emplace_back(new double[2]{i*0.1, i*(-0.02)});
//     ctrl_pts_initial.push_back(ctrl_pts->back());
//   }
//   std::shared_ptr<SplineT> truth_spline(new SplineT(spline_k));
//   truth_spline->init_ctrl_pts(ctrl_pts, positions[0].first, spline_dt);

//   // set up problem
//   ceres::Problem problem;
//   for(auto const& pos : positions)
//   {
//     int i = spline_->get_i(pos.first);
//     ceres::CostFunction* r_pos = new RnSplinePosResidual<2>(pos.second, pos.first, truth_spline, 0.0001 * Eigen::Matrix2d::Identity());
//     std::vector<double*> params;
//     for(int j = 0; j < spline_k; ++j) params.push_back(ctrl_pts->at(i + 1 + j).data());
//     problem.AddResidualBlock(r_pos, nullptr, params);
//   }

//   // solve
//   ceres::Solver::Options solver_options;
//   solver_options.linear_solver_type = ceres::DENSE_QR;
//   solver_options.minimizer_progress_to_stdout = true;
//   solver_options.num_threads = 1;
//   solver_options.max_num_iterations = 50;
//   solver_options.check_gradients = false;

//   ceres::Solver::Summary summary;
//   ceres::Solve(solver_options, &problem, &summary);    
//   std::cout << summary.FullReport();

//   for(int i = 0; i < num_cp; ++i)
//   {
//     std::cout << ctrl_pts->at(i) - ctrl_pts_initial[i];
//   }

//   return truth_spline;
// }

} // diff_flat