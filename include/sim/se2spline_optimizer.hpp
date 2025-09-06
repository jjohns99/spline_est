#pragma once

#include <vector>
#include <memory>
#include <cmath>
#include <limits>
#include <iostream>
#include <ceres/ceres.h>
#include <Eigen/Dense>

#include "lie_groups/so2.hpp"
#include "lie_groups/se2.hpp"
#include "spline/lie_spline.hpp"
#include "spline/rn_spline.hpp"

#include "parameterizations/sen_parameterization.hpp"
#include "residuals/se2spline_imu_residual.hpp"
#include "residuals/se2spline_range_bearing_residual.hpp"
#include "residuals/spline_pose_eval_callback.hpp"

#include "utils/se2_imu_bias_params.h"

// SplineT must be a LieSpline<Map<SE2>> or LieSpline<Map<SO2xR2>> type
template <typename SplineT>
class SE2SplineOptimizer
{
private:
  using SE2 = typename SplineT::GroupT;
  using GyroBiasSplineT = spline::RnSpline<Eigen::Map<Eigen::Matrix<double, 1, 1>>, 1>;
  using AccelBiasSplineT = spline::RnSpline<Eigen::Map<Eigen::Vector2d>, 2>;

public:

  SE2SplineOptimizer() : gyro_bias_{nullptr}, accel_bias_{nullptr}
  {}

  // measurements must be time ordered
  void add_imu_measurements(std::shared_ptr<std::vector<std::pair<double, Eigen::Vector3d>>> z_imu, Eigen::Matrix3d sqrt_W, 
    utils::SE2IMUBiasParams bias_params = utils::SE2IMUBiasParams())
  {
    z_imu_ = z_imu;
    sqrt_W_imu_ = sqrt_W;

    imu_bias_params_ = bias_params;
  }

  void add_range_bearing_measurements(std::shared_ptr<std::vector<std::pair<double, std::vector<std::pair<int, Eigen::Vector2d>>>>> z_rb, Eigen::Matrix2d sqrt_W)
  {
    z_rb_ = z_rb;
    sqrt_W_rb_ = sqrt_W;
  }

  void set_landmark_truth(std::vector<Eigen::Vector2d>& lm)
  {
    landmark_truth_ = lm;
  }

  // must be called after all measurements have been added
  void init_spline(double dt, int k, std::vector<Eigen::Vector3d>* init_guess = nullptr)
  {
    k_ = k;
    set_start_and_end_time();

    ctrl_pts_.reset(new std::vector<SE2>);
    if(init_guess == nullptr)
    {
      int num_cp = static_cast<int>(std::ceil((end_time_ - start_time_)/dt)) + k;
      for(int i = 0; i < num_cp; ++i)
        ctrl_pts_->emplace_back(new double[3]{0.0, 0.0, 0.0});
    }
    else
    {
      for(int i = 0; i < init_guess->size(); ++i)
        ctrl_pts_->emplace_back(new double[3]{init_guess->at(i)(0), init_guess->at(i)(1), init_guess->at(i)(2)});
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

  ceres::Solver::Summary solve()
  {
    ceres::Problem problem;
    setup_opt(problem);

    ceres::Solver::Options solver_options;
    solver_options.linear_solver_type = ceres::SPARSE_NORMAL_CHOLESKY;
    solver_options.minimizer_progress_to_stdout = false;
    solver_options.num_threads = 1;

    ceres::Solver::Summary summary;
    ceres::Solve(solver_options, &problem, &summary);    
    // std::cout << summary.FullReport();
    return summary;
  }

  std::shared_ptr<SplineT> get_spline()
  {
    return spline_;
  }

  void get_gyro_bias(double* d)
  {
    assert(imu_bias_params_.est_bias);
    *d = *gyro_bias_;
  }

  void get_gyro_bias(std::shared_ptr<GyroBiasSplineT>& spl)
  {
    assert(gyro_bias_spline_ != nullptr);
    spl = gyro_bias_spline_;
  }

  void get_accel_bias(Eigen::Vector2d* vec)
  {
    assert(imu_bias_params_.est_bias);
    *vec = accel_bias_;
  }

  void get_accel_bias(std::shared_ptr<AccelBiasSplineT>& spl)
  {
    assert(accel_bias_spline_ != nullptr);
    spl = accel_bias_spline_;
  }

private:
  void setup_opt(ceres::Problem& problem)
  {
    // can only set problem options in constructor, unfortunately
    if(z_rb_ != nullptr)
    {
      std::vector<double> t_pre_eval;
      for(auto const& z : *z_rb_) t_pre_eval.push_back(z.first);
      
      ceres::Problem::Options problem_options;
      lm_eval_callback_.reset(new SplinePoseEvalCallback<SplineT>(t_pre_eval, spline_));
      problem_options.evaluation_callback = lm_eval_callback_.get();

      problem = ceres::Problem(problem_options);
    }

    for(auto& ctrl_pt : *ctrl_pts_)
    {
      problem.AddParameterBlock(ctrl_pt.data(), 3, new SEnParameterization<typename SE2::NonmapT>());
    }
    
    // if(z_gyro_ != nullptr)
    // {
    //   for(auto const& z_gyro : *z_gyro_)
    //   {
    //     int i = spline_->get_i(z_gyro.first);
    //     ceres::CostFunction* r_g = new SE2SplineGyroResidual<SplineT>(z_gyro.second, z_gyro.first, sqrt_W_gyro_, spline_);
    //     std::vector<double*> params;
    //     for(int j = 0; j < k_; ++j) params.push_back(ctrl_pts_->at(i + 1 + j).data());
    //     problem.AddResidualBlock(r_g, nullptr, params);
    //   }
    // }

    // if(z_accel_ != nullptr)
    // {
    //   for(auto const& z_accel : *z_accel_)
    //   {
    //     int i = spline_->get_i(z_accel.first);
    //     ceres::CostFunction* r_a = new SE2SplineAccelResidual<SplineT>(z_accel.second, z_accel.first, sqrt_W_accel_, spline_);
    //     std::vector<double*> params;
    //     for(int j = 0; j < k_; ++j) params.push_back(ctrl_pts_->at(i + 1 + j).data());
    //     problem.AddResidualBlock(r_a, nullptr, params);
    //   }
    // }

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
        ceres::CostFunction* r_imu = new SE2SplineImuResidual<SplineT>(z_imu.second, z_imu.first, sqrt_W_imu_, spline_, imu_bias_params_.est_bias,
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
          ceres::CostFunction* r_rb = new SE2SplineRangeBearingResidual<SplineT>(z_rb.second, landmark_truth_[z_rb.first], ind, sqrt_W_rb_, spline_);
          problem.AddResidualBlock(r_rb, nullptr, params);
        }
      }
    }
  }

  void set_start_and_end_time()
  {
    // double t0_gyro = (z_gyro_ != nullptr) ? z_gyro_->at(0).first : std::numeric_limits<double>::infinity();
    // double t0_accel = (z_accel_ != nullptr) ? z_accel_->at(0).first : std::numeric_limits<double>::infinity();
    double t0_imu = (z_imu_ != nullptr) ? z_imu_->at(0).first : std::numeric_limits<double>::infinity();
    double t0_rb = (z_rb_ != nullptr) ? z_rb_->at(0).first : std::numeric_limits<double>::infinity();
    // double tf_gyro = (z_gyro_ != nullptr) ? z_gyro_->back().first : -std::numeric_limits<double>::infinity();
    // double tf_accel = (z_accel_ != nullptr) ? z_accel_->back().first : -std::numeric_limits<double>::infinity();
    double tf_imu = (z_imu_ != nullptr) ? z_imu_->back().first : -std::numeric_limits<double>::infinity();
    double tf_rb = (z_rb_ != nullptr) ? z_rb_->back().first : -std::numeric_limits<double>::infinity();
    
    // start_time_ = std::min({t0_gyro, t0_accel, t0_rb});
    // end_time_ = std::max({tf_gyro, tf_accel, tf_rb});
    start_time_ = std::min(t0_imu, t0_rb);
    end_time_ = std::max(tf_imu, tf_rb);
  }
  
  std::shared_ptr<SplineT> spline_;
  std::shared_ptr<std::vector<SE2>> ctrl_pts_;

  // ceres::Problem doesn't take ownership of eval callbacks,
  // so we have to delete it
  std::unique_ptr<ceres::EvaluationCallback> lm_eval_callback_;

  double start_time_;
  double end_time_;
  int k_;

  // double sqrt_W_gyro_;
  // Eigen::Matrix2d sqrt_W_accel_;
  Eigen::Matrix3d sqrt_W_imu_;
  Eigen::Matrix2d sqrt_W_rb_;

  // std::shared_ptr<std::vector<std::pair<double, double>>> z_gyro_;
  // std::shared_ptr<std::vector<std::pair<double, Eigen::Vector2d>>> z_accel_;
  std::shared_ptr<std::vector<std::pair<double, Eigen::Vector3d>>> z_imu_;
  std::shared_ptr<std::vector<std::pair<double, std::vector<std::pair<int, Eigen::Vector2d>>>>> z_rb_;

  utils::SE2IMUBiasParams imu_bias_params_;

  // use these if use_bias_splines = false
  double* gyro_bias_;
  Eigen::Map<Eigen::Vector2d> accel_bias_;
  // otherwise, use these
  std::shared_ptr<GyroBiasSplineT> gyro_bias_spline_;
  std::shared_ptr<AccelBiasSplineT> accel_bias_spline_;
  std::shared_ptr<std::vector<Eigen::Map<Eigen::Matrix<double, 1, 1>>>> gyro_bias_ctrl_pts_;
  std::shared_ptr<std::vector<Eigen::Map<Eigen::Vector2d>>> accel_bias_ctrl_pts_;

  std::vector<Eigen::Vector2d> landmark_truth_;
};