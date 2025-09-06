#pragma once

#include <vector>
#include <memory>
#include <cmath>
#include <limits>
#include <Eigen/Dense>
#include <ceres/ceres.h>

#include "lie_groups/so3.hpp"
#include "lie_groups/se3.hpp"
#include "spline/rn_spline.hpp"

// needed for param struct
#include "diff_flat/estimator/estimator_2wr.h"

#include "parameterizations/sen_parameterization.hpp"
#include "diff_flat/residuals/aruco_pose_residual_2wr_se3.hpp"
#include "diff_flat/residuals/imu_residual_2wr_se3.hpp"
#include "residuals/spline_pose_eval_callback.hpp"
#include "residuals/mocap_imu_residual.hpp"

namespace diff_flat
{

// This class is for comparing flatness-based two-wheel robot 
// estimation with SE(3) spline estimation. We assume that the 
// that the transformation from the wheel frame to the camera frame
// is not known, and since the differential flatness constraint is not
// assumed, inputs can't be used so there is no way to estimate it.
// In this case, we don't even know where the ground plane is wrt the 
// camera, so we have to estimate on SE(3). The spline represents the 
// transformation from the inertial frame to the IMU frame. This class 
// can be used for either SE(3) splines or SO(3)xR3 splines.

// SplineT must either be LieSpline<Map<SE3>> or LieSpline<Map<SO3xR3>>
template <typename SplineT>
class Estimator2WRSE3 : public Estimator2WRBase<SplineT, 7>
{
private:
  using SE3 = typename SplineT::GroupT;
  using BiasSplineT = spline::RnSpline<Eigen::Map<Eigen::Vector3d>, 3>;
  using Vector6d = Eigen::Matrix<double, 6, 1>;
  using Matrix6d = Eigen::Matrix<double, 6, 6>;

public:
  Estimator2WRSE3(Estimator2WRParams est_params) :
    Estimator2WRBase<SplineT, 7>{est_params}, gyro_bias_{nullptr}, accel_bias_{nullptr}, R_w_b_{nullptr}
  {}

  void add_imu_measurements(std::shared_ptr<std::vector<std::pair<double, Vector6d>>> z_imu, Matrix6d sqrt_W) override
  {
    z_imu_ = z_imu;
    sqrt_W_imu_ = sqrt_W;
  }

  void add_lm_pose_measurements(std::shared_ptr<std::vector<std::pair<double, std::vector<std::pair<int, lie_groups::SE3d>>>>> z_land, Eigen::Matrix2d cam_feat_W) override
  {
    z_land_ = z_land;
    cam_feature_W_ = cam_feat_W;
    set_aruco_cov_params();
  }

  void add_lm_pose_measurements(std::shared_ptr<std::vector<std::pair<double, std::vector<std::pair<int, lie_groups::SE3d>>>>> z_land, Matrix6d pose_sqrt_W) override
  {
    z_land_ = z_land;
    pose_sqrt_W_ = pose_sqrt_W;
    use_constant_pose_cov_ = true;
  }

  void set_landmark_truth(std::vector<lie_groups::SE3d> const& lm) override
  {
    landmark_truth_ = lm;
  }

  // must be called after all measurements have been added
  void init_spline(double dt, int k, std::vector<Eigen::Matrix<double, 7, 1>> const* init_guess = nullptr) override
  {
    k_ = k;
    set_start_and_end_time();

    ctrl_pts_.reset(new std::vector<SE3>);
    if(init_guess == nullptr)
    {
      int num_cp = static_cast<int>(std::ceil((end_time_ - start_time_)/dt)) + k;
      for(int i = 0; i < num_cp; ++i)
        ctrl_pts_->emplace_back(new double[7]{0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0});
    }
    else
    {
      for(int i = 0; i < init_guess->size(); ++i)
        ctrl_pts_->emplace_back(new double[7]{init_guess->at(i)(0), init_guess->at(i)(1), init_guess->at(i)(2),
                                init_guess->at(i)(3), init_guess->at(i)(4), init_guess->at(i)(5), init_guess->at(i)(6)});
    }

    spline_.reset(new SplineT(k));
    spline_->init_ctrl_pts(ctrl_pts_, start_time_, dt);

    // initialize imu bias splines, if desired
    if(this->est_params_.use_bias_splines)
    {
      gyro_bias_ctrl_pts_.reset(new std::vector<Eigen::Map<Eigen::Vector3d>>);
      accel_bias_ctrl_pts_.reset(new std::vector<Eigen::Map<Eigen::Vector3d>>);
      int num_cp = static_cast<int>(std::ceil((end_time_ - start_time_)/this->est_params_.bias_spline_dt)) + this->est_params_.bias_spline_k;
      for(int i = 0; i < num_cp; ++i)
      {
        gyro_bias_ctrl_pts_->emplace_back(new double[3]{this->est_params_.gyro_bias(0), this->est_params_.gyro_bias(1), this->est_params_.gyro_bias(2)});
        accel_bias_ctrl_pts_->emplace_back(new double[3]{this->est_params_.accel_bias(0), this->est_params_.accel_bias(1), this->est_params_.accel_bias(2)});
      }

      gyro_bias_spline_.reset(new BiasSplineT(this->est_params_.bias_spline_k));
      accel_bias_spline_.reset(new BiasSplineT(this->est_params_.bias_spline_k));
      gyro_bias_spline_->init_ctrl_pts(gyro_bias_ctrl_pts_, start_time_, this->est_params_.bias_spline_dt);
      accel_bias_spline_->init_ctrl_pts(accel_bias_ctrl_pts_, start_time_, this->est_params_.bias_spline_dt);
    }
  }

  ceres::Solver::Summary solve(bool print_calib_progress = true) override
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

  std::shared_ptr<SplineT> get_spline() override
  {
    return spline_;
  }

  void get_gyro_bias(Eigen::Vector3d* vec) override
  {
    assert(vec != nullptr);
    *vec = gyro_bias_;
  }

  void get_gyro_bias(std::shared_ptr<BiasSplineT>& spl) override
  {
    assert(gyro_bias_spline_ != nullptr);
    spl = gyro_bias_spline_;
  }

  void get_accel_bias(Eigen::Vector3d* vec) override
  {
    assert(vec != nullptr);
    *vec = accel_bias_;
  }

  void get_accel_bias(std::shared_ptr<BiasSplineT>& spl) override
  {
    assert(accel_bias_spline_ != nullptr);
    spl = accel_bias_spline_;
  }

  lie_groups::SO3d get_imu_ext()
  {
    if(this->est_params_.est_imu_ext) return R_w_b_;
    else return this->est_params_.R_w_b;
  }

  // calibrate transformation from camera frame to mocap frame
  // (it is assumed that spline tx and mocap tx have same base)
  std::pair<double, lie_groups::SE3d> calibrate_mocap_cam_transformation(std::shared_ptr<std::vector<std::pair<double, lie_groups::SE3d>>> z_mocap,
    lie_groups::SE3d* T_guess, double* time_offset_guess)
  {
    lie_groups::Map<lie_groups::SE3d> T_bm(new double[7]{T_guess->translation()(0), T_guess->translation()(1), T_guess->translation()(2), 
      T_guess->rotation().mem().x(), T_guess->rotation().mem().y(), T_guess->rotation().mem().z(), T_guess->rotation().mem().w()});
    double* mocap_time_offset = new double{*time_offset_guess};

    ceres::Problem problem;
    problem.AddParameterBlock(T_bm.data(), 7, new SEnParameterization<lie_groups::SE3d>());
    problem.AddParameterBlock(mocap_time_offset, 1);
    problem.SetParameterLowerBound(mocap_time_offset, 0, -spline_->get_dt() / 2.0);
    problem.SetParameterUpperBound(mocap_time_offset, 0, spline_->get_dt() / 2.0);

    for(auto const& z : *z_mocap)
    {
      if(!spline_->get_time_range().valid(z.first)) continue;

      ceres::SizedCostFunction<6, 7, 1>* r_mocap = new MocapImuResidual<SplineT>(z.second, z.first, spline_);

      std::vector<double*> params;
      params.push_back(T_bm.data());
      params.push_back(mocap_time_offset);

      problem.AddResidualBlock(r_mocap, nullptr, params);
    }

    ceres::Solver::Options solver_options;
    solver_options.linear_solver_type = ceres::SPARSE_NORMAL_CHOLESKY;
    solver_options.minimizer_progress_to_stdout = true;
    solver_options.num_threads = 1;
    solver_options.max_num_iterations = 200;
    solver_options.check_gradients = false;

    std::cout << "Calibrating transformation from imu frame to mocap frame and time offset\n";
    ceres::Solver::Summary summary;
    ceres::Solve(solver_options, &problem, &summary);
    std::cout << summary.FullReport();

    std::cout << "T_cm: " << (T_bm * this->est_params_.T_b_c.inverse()).matrix() << "\n";
    std::cout << "Time offset: " << *mocap_time_offset << "\n";

    return std::make_pair(*mocap_time_offset, T_bm * this->est_params_.T_b_c.inverse());
  }

private:
  void set_start_and_end_time()
  {
    // this assumes that the measurement vectors are ordered by time
    double t0_imu = (z_imu_ != nullptr) ? z_imu_->at(0).first : std::numeric_limits<double>::infinity();
    double t0_land = (z_land_ != nullptr) ? z_land_->at(0).first : std::numeric_limits<double>::infinity();
    double tf_imu = (z_imu_ != nullptr) ? z_imu_->back().first : -std::numeric_limits<double>::infinity();
    double tf_land = (z_land_ != nullptr) ? z_land_->back().first : -std::numeric_limits<double>::infinity();
    
    start_time_ = std::min({t0_imu, t0_land});
    end_time_ = std::max({tf_imu, tf_land});
  }

  void set_aruco_cov_params()
  {
    W_cam_.setZero();
    for(int i = 0; i < 4; ++i) W_cam_.block<2,2>(2*i, 2*i) = cam_feature_W_;

    aruco_corners_.push_back(this->est_params_.aruco_side_length/2.0 * (Eigen::Vector3d() << -1.0, 1.0, 0.0).finished());
    aruco_corners_.push_back(this->est_params_.aruco_side_length/2.0 * (Eigen::Vector3d() << 1.0, 1.0, 0.0).finished());
    aruco_corners_.push_back(this->est_params_.aruco_side_length/2.0 * (Eigen::Vector3d() << 1.0, -1.0, 0.0).finished());
    aruco_corners_.push_back(this->est_params_.aruco_side_length/2.0 * (Eigen::Vector3d() << -1.0, -1.0, 0.0).finished());
  }

  void get_aruco_pose_sqrt_W(lie_groups::SE3d const& T_l_c, Matrix6d& sqrt_W_lm)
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
      J_aruco_est.block<2,6>(2*i, 0) = this->est_params_.cam_mat.template block<2,2>(0,0) * dpi_dcorner * dcorner_dT;
    }
    Matrix6d lm_pose_W = J_aruco_est.transpose() * W_cam_ * J_aruco_est;
    Eigen::LLT<Matrix6d> chol(lm_pose_W);
    assert(chol.info() == Eigen::Success); // will fail if cov isn't positive definite
    
    sqrt_W_lm = chol.matrixL().transpose();
  }

  void setup_opt(ceres::Problem& problem)
  {
    // can only set problem options in constructor, unfortunately
    if(z_land_ != nullptr)
    {
      std::vector<double> t_pre_eval;
      for(auto const& z : *z_land_) t_pre_eval.push_back(z.first);
      
      ceres::Problem::Options problem_options;
      lm_eval_callback_.reset(new SplinePoseEvalCallback<SplineT>(t_pre_eval, spline_));
      problem_options.evaluation_callback = lm_eval_callback_.get();

      problem = ceres::Problem(problem_options);
    }

    for(auto& ctrl_pt : *ctrl_pts_)
    {
      problem.AddParameterBlock(ctrl_pt.data(), 7, new SEnParameterization<typename SE3::NonmapT>());
    }

    // add calibration parameters to problem, if they are to be estimated
    if(this->est_params_.est_imu_ext)
    {
      Eigen::Quaterniond q = this->est_params_.R_w_b.mem();
      new (&R_w_b_) lie_groups::Map<lie_groups::SO3d>(new double[4]{q.x(), q.y(), q.z(), q.w()});
      problem.AddParameterBlock(R_w_b_.data(), 4, new SOnParameterization<lie_groups::SO3d>());
    }

    // add IMU residuals to problem
    if(z_imu_ != nullptr)
    {
      if(!this->est_params_.use_bias_splines)
      {
        new (&gyro_bias_) Eigen::Map<Eigen::Vector3d>(new double[3]{this->est_params_.gyro_bias(0), this->est_params_.gyro_bias(1), this->est_params_.gyro_bias(2)});
        new (&accel_bias_) Eigen::Map<Eigen::Vector2d>(new double[3]{this->est_params_.accel_bias(0), this->est_params_.accel_bias(1), this->est_params_.accel_bias(2)});
        problem.AddParameterBlock(gyro_bias_.data(), 3);
        problem.AddParameterBlock(accel_bias_.data(), 3);
      }

      for(auto const& z_imu : *z_imu_)
      {
        int i = spline_->get_i(z_imu.first);
        ceres::CostFunction* r_imu = new IMUResidual2WRSE3<SplineT>(z_imu.second, z_imu.first, this->est_params_.g, sqrt_W_imu_, spline_, 
                this->est_params_.est_imu_ext ? nullptr : &this->est_params_.R_w_b, this->est_params_.use_bias_splines ? gyro_bias_spline_ : nullptr, 
                this->est_params_.use_bias_splines ? accel_bias_spline_ : nullptr);
        std::vector<double*> params;
        for(int j = 0; j < k_; ++j) params.push_back(ctrl_pts_->at(i + 1 + j).data());
        if(this->est_params_.use_bias_splines)
        {
          int i_bias = gyro_bias_spline_->get_i(z_imu.first);
          for(int j = 0; j < this->est_params_.bias_spline_k; ++j) params.push_back(gyro_bias_ctrl_pts_->at(i_bias + 1 + j).data());
          for(int j = 0; j < this->est_params_.bias_spline_k; ++j) params.push_back(accel_bias_ctrl_pts_->at(i_bias + 1 + j).data());
        }
        else
        {
          params.push_back(gyro_bias_.data());
          params.push_back(accel_bias_.data());
        }
        if(this->est_params_.est_imu_ext) params.push_back(R_w_b_.data());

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

        for(auto const& z_land : z_land_->at(ind).second)
        {
          Matrix6d lm_sqrt_W;
          if(!use_constant_pose_cov_) get_aruco_pose_sqrt_W(z_land.second, lm_sqrt_W);
          else lm_sqrt_W = pose_sqrt_W_;
          ceres::CostFunction* r_land = new ArucoPoseResidual2WRSE3<SplineT>(z_land.second, landmark_truth_[z_land.first], ind, lm_sqrt_W,
                  spline_, this->est_params_.T_b_c.inverse());
          problem.AddResidualBlock(r_land, nullptr, params);
        }
      }
    }
  }

  std::shared_ptr<SplineT> spline_;
  std::shared_ptr<std::vector<SE3>> ctrl_pts_;

  // ceres::Problem doesn't take ownership of eval callbacks,
  // so we have to delete it
  std::unique_ptr<ceres::EvaluationCallback> lm_eval_callback_;

  double start_time_;
  double end_time_;
  int k_;

  Matrix6d sqrt_W_imu_;

  // parameters for determining aruco pose covariance
  Eigen::Matrix2d cam_feature_W_;
  std::vector<Eigen::Vector3d> aruco_corners_;
  Eigen::Matrix<double, 8, 8> W_cam_;

  // gravity is assumed to be aligned with the z-axis of the wheel frame, so need to rotate
  // gravity vector into IMU frame
  lie_groups::Map<lie_groups::SO3d> R_w_b_; // only used if est_params.est_imu_ext == true

  // constant pose sqrt inv covariance (only used if provided, otherwise use camera covariance)
  Matrix6d pose_sqrt_W_;
  bool use_constant_pose_cov_ = false;

  std::shared_ptr<std::vector<std::pair<double, Vector6d>>> z_imu_;
  std::shared_ptr<std::vector<std::pair<double, std::vector<std::pair<int, lie_groups::SE3d>>>>> z_land_;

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