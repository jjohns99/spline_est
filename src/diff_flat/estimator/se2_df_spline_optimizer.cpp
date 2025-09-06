#include "diff_flat/estimator/se2_df_spline_optimizer.h"

namespace diff_flat
{

SE2DFSplineOptimizer::SE2DFSplineOptimizer() : gyro_bias_{nullptr}, accel_bias_{nullptr}
{}

void SE2DFSplineOptimizer::add_imu_measurements(std::shared_ptr<std::vector<std::pair<double, Eigen::Vector3d>>> z_imu, Eigen::Matrix3d sqrt_W, utils::SE2IMUBiasParams bias_params)
{
  z_imu_ = z_imu;
  sqrt_W_imu_ = sqrt_W;

  imu_bias_params_ = bias_params;
}

void SE2DFSplineOptimizer::add_range_bearing_measurements(std::shared_ptr<std::vector<std::pair<double, std::vector<std::pair<int, Eigen::Vector2d>>>>> z_rb, Eigen::Matrix2d sqrt_W)
{
  z_rb_ = z_rb;
  sqrt_W_rb_ = sqrt_W;
}

// if force_torque, input represents (force, torque). Otherwise, it represents (vel, omega)
void SE2DFSplineOptimizer::add_input_measurements(std::shared_ptr<std::vector<std::pair<double, Eigen::Vector2d>>> z_inp, Eigen::Matrix2d sqrt_W, bool force_torque)
{
  z_inp_ = z_inp;
  sqrt_W_inp_ = sqrt_W;

  force_torque_ = force_torque;
}

void SE2DFSplineOptimizer::set_landmark_truth(std::vector<Eigen::Vector2d> const& lm)
{
  landmark_truth_ = lm;
}

// must be called after all measurements have been added
void SE2DFSplineOptimizer::init_spline(double dt, int k, std::vector<Eigen::Vector2d>* init_guess)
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
  if(imu_bias_params_.est_bias && imu_bias_params_.use_bias_spline)
  {
    gyro_bias_ctrl_pts_.reset(new std::vector<Eigen::Map<Eigen::Matrix<double, 1, 1>>>);
    accel_bias_ctrl_pts_.reset(new std::vector<Eigen::Map<Eigen::Vector2d>>);
    int num_cp = static_cast<int>(std::ceil((end_time_ - start_time_)/imu_bias_params_.bias_spline_dt)) + imu_bias_params_.bias_spline_k;
    for(int i = 0; i < num_cp; ++i)
    {
      gyro_bias_ctrl_pts_->emplace_back(new double(imu_bias_params_.gyro_bias_init));
      accel_bias_ctrl_pts_->emplace_back(new double[2]{imu_bias_params_.accel_bias_init(0), imu_bias_params_.accel_bias_init(1)});
    }

    gyro_bias_spline_.reset(new GyroBiasSplineT(imu_bias_params_.bias_spline_k));
    accel_bias_spline_.reset(new AccelBiasSplineT(imu_bias_params_.bias_spline_k));
    gyro_bias_spline_->init_ctrl_pts(gyro_bias_ctrl_pts_, start_time_, imu_bias_params_.bias_spline_dt);
    accel_bias_spline_->init_ctrl_pts(accel_bias_ctrl_pts_, start_time_, imu_bias_params_.bias_spline_dt);
  }
}

void SE2DFSplineOptimizer::init_uni_model(UnicycleParams uni_params)
{
  uni_model_.reset(new UnicycleDiffFlat(uni_params));
}

ceres::Solver::Summary SE2DFSplineOptimizer::solve()
{
  ceres::Problem problem;
  setup_opt(problem);

  ceres::Solver::Options solver_options;
  solver_options.linear_solver_type = ceres::SPARSE_NORMAL_CHOLESKY;
  solver_options.minimizer_progress_to_stdout = false;
  solver_options.num_threads = 1;
  solver_options.max_num_iterations = 200;

  ceres::Solver::Summary summary;
  ceres::Solve(solver_options, &problem, &summary);    
  // std::cout << summary.FullReport();
  return summary;
}

std::shared_ptr<spline::RnSpline<Eigen::Map<Eigen::Vector2d>, 2>> SE2DFSplineOptimizer::get_spline()
{
  return spline_;
}


std::shared_ptr<UnicycleDiffFlat> SE2DFSplineOptimizer::get_uni_model()
{
  return uni_model_;
}

void SE2DFSplineOptimizer::get_gyro_bias(double* d)
{
  assert(imu_bias_params_.est_bias);
  *d = *gyro_bias_;
}

void SE2DFSplineOptimizer::get_gyro_bias(std::shared_ptr<GyroBiasSplineT>& spl)
{
  assert(gyro_bias_spline_ != nullptr);
  spl = gyro_bias_spline_;
}

void SE2DFSplineOptimizer::get_accel_bias(Eigen::Vector2d* vec)
{
  assert(imu_bias_params_.est_bias);
  *vec = accel_bias_;
}

void SE2DFSplineOptimizer::get_accel_bias(std::shared_ptr<AccelBiasSplineT>& spl)
{
  assert(accel_bias_spline_ != nullptr);
  spl = accel_bias_spline_;
}

void SE2DFSplineOptimizer::setup_opt(ceres::Problem& problem)
{
  // can only set problem options in constructor, unfortunately
  if(z_rb_ != nullptr)
  {
    std::vector<double> t_pre_eval;
    for(auto const& z : *z_rb_) t_pre_eval.push_back(z.first);
    
    ceres::Problem::Options problem_options;
    lm_eval_callback_.reset(new SE2DFSplinePoseEvalCallback(t_pre_eval, spline_));
    problem_options.evaluation_callback = lm_eval_callback_.get();

    problem = ceres::Problem(problem_options);
  }

  if(z_imu_ != nullptr)
  {
    if(imu_bias_params_.est_bias && !imu_bias_params_.use_bias_spline)
    {
      gyro_bias_ = new double(imu_bias_params_.gyro_bias_init);
      new (&accel_bias_) Eigen::Map<Eigen::Vector2d>(new double[3]{imu_bias_params_.accel_bias_init(0), imu_bias_params_.accel_bias_init(1)});
      problem.AddParameterBlock(gyro_bias_, 1);
      problem.AddParameterBlock(accel_bias_.data(), 2);
    }

    for(auto const& z_imu : *z_imu_)
    {
      int i = spline_->get_i(z_imu.first);
      ceres::CostFunction* r_imu = new SE2DFSplineImuResidual(z_imu.second, z_imu.first, sqrt_W_imu_, spline_, uni_model_, imu_bias_params_.est_bias,
        imu_bias_params_.use_bias_spline ? gyro_bias_spline_ : nullptr, imu_bias_params_.use_bias_spline ? accel_bias_spline_ : nullptr);
      std::vector<double*> params;
      for(int j = 0; j < k_; ++j) params.push_back(ctrl_pts_->at(i + 1 + j).data());
      if(imu_bias_params_.est_bias)
      {
        if(imu_bias_params_.use_bias_spline)
        {
          int i_bias = gyro_bias_spline_->get_i(z_imu.first);
          for(int j = 0; j < gyro_bias_spline_->get_order(); ++j) params.push_back(gyro_bias_ctrl_pts_->at(i_bias + 1 + j).data());
          for(int j = 0; j < accel_bias_spline_->get_order(); ++j) params.push_back(accel_bias_ctrl_pts_->at(i_bias + 1 + j).data());
        }
        else
        {
          params.push_back(gyro_bias_);
          params.push_back(accel_bias_.data());
        }
      }
      problem.AddResidualBlock(r_imu, nullptr, params);
    }
  }

  if(z_rb_ != nullptr)
  {
    for(int ind = 0; ind < z_rb_->size(); ++ind)
    {
      double t = z_rb_->at(ind).first;
      int i = spline_->get_i(t);
      std::vector<double*> params;
      for(int j = 0; j < k_; ++j) params.push_back(ctrl_pts_->at(i + 1 + j).data());

      for(auto const& z_rb : z_rb_->at(ind).second)
      {
        ceres::CostFunction* r_rb = new SE2DFSplineRangeBearingResidual(z_rb.second, landmark_truth_[z_rb.first], ind, sqrt_W_rb_, spline_, uni_model_);
        problem.AddResidualBlock(r_rb, nullptr, params);
      }
    }
  }

  if(z_inp_ != nullptr)
  {
    for(auto const& z_inp : *z_inp_)
    {
      int i = spline_->get_i(z_inp.first);
      ceres::CostFunction* r_inp;
      if(force_torque_) r_inp =  new SE2DFSplineInputResidual(z_inp.second, z_inp.first, sqrt_W_inp_, spline_, uni_model_);
      else r_inp = new SE2DFSplineInputVelResidual(z_inp.second, z_inp.first, sqrt_W_inp_, spline_, uni_model_);

      std::vector<double*> params;
      for(int j = 0; j < k_; ++j) params.push_back(ctrl_pts_->at(i + 1 + j).data());
      problem.AddResidualBlock(r_inp, nullptr, params);
    }
  }
}

void SE2DFSplineOptimizer::set_start_and_end_time()
{
  double t0_imu = (z_imu_ != nullptr) ? z_imu_->at(0).first : std::numeric_limits<double>::infinity();
  double t0_rb = (z_rb_ != nullptr) ? z_rb_->at(0).first : std::numeric_limits<double>::infinity();
  double t0_inp = (z_inp_ != nullptr) ? z_inp_->at(0).first : std::numeric_limits<double>::infinity();
  double tf_imu = (z_imu_ != nullptr) ? z_imu_->back().first : -std::numeric_limits<double>::infinity();
  double tf_rb = (z_rb_ != nullptr) ? z_rb_->back().first : -std::numeric_limits<double>::infinity();
  double tf_inp = (z_inp_ != nullptr) ? z_inp_->back().first : -std::numeric_limits<double>::infinity();
  
  start_time_ = std::min({t0_imu, t0_rb, t0_inp});
  end_time_ = std::max({tf_imu, tf_rb, tf_inp});
}

} // namespace diff_flat