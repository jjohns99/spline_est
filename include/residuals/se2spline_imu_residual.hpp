#pragma once

#include <vector>
#include <memory>
#include <Eigen/Dense>
#include <ceres/ceres.h>

#include "lie_groups/so2.hpp"
#include "spline/rn_spline.hpp"
#include "spline/sonxrn_spline.hpp"

//this residual class combines gyro and accel measurements to speed up solver
template <typename SplineT>
class SE2SplineImuResidualBase : public ceres::CostFunction
{
private:
  using GyroBiasSplineT = spline::RnSpline<Eigen::Map<Eigen::Matrix<double, 1, 1>>, 1>;
  using AccelBiasSplineT = spline::RnSpline<Eigen::Map<Eigen::Vector2d>, 2>;

public:
  SE2SplineImuResidualBase(Eigen::Vector3d z_imu, double t, Eigen::Matrix3d sqrt_W, std::shared_ptr<SplineT> spl, bool est_bias = false,
    std::shared_ptr<GyroBiasSplineT> gb_spl = nullptr, std::shared_ptr<AccelBiasSplineT> ab_spl = nullptr) : 
      spline_{spl}, z_imu_{z_imu}, t_{t}, sqrt_W_{sqrt_W}, est_bias_{est_bias}, 
      use_bias_spline_{gb_spl != nullptr}, gyro_bias_spline_{gb_spl}, accel_bias_spline_{ab_spl}
  {
    set_num_residuals(3);
    std::vector<int32_t> param_block_sizes;
    for(int i = 0; i < spline_->get_order(); ++i) param_block_sizes.push_back(3);

    if(est_bias_)
    {
      if(use_bias_spline_)
      {
        for(int i = 0; i < gyro_bias_spline_->get_order(); ++i) param_block_sizes.push_back(1);
        for(int i = 0; i < accel_bias_spline_->get_order(); ++i) param_block_sizes.push_back(2);
      }
      else
      {
        param_block_sizes.push_back(1);
        param_block_sizes.push_back(2);
      }
    }

    *mutable_parameter_block_sizes() = param_block_sizes;
  }

protected:
  std::shared_ptr<SplineT> spline_;
  Eigen::Vector3d z_imu_;
  double t_;
  Eigen::Matrix3d sqrt_W_;

  bool est_bias_;
  bool use_bias_spline_;
  std::shared_ptr<GyroBiasSplineT> gyro_bias_spline_;
  std::shared_ptr<AccelBiasSplineT> accel_bias_spline_;
};

template <typename SplineT>
class SE2SplineImuResidual : public SE2SplineImuResidualBase<SplineT>
{
private:
  using GyroBiasSplineT = spline::RnSpline<Eigen::Map<Eigen::Matrix<double, 1, 1>>, 1>;
  using AccelBiasSplineT = spline::RnSpline<Eigen::Map<Eigen::Vector2d>, 2>;

public:
  SE2SplineImuResidual(Eigen::Vector3d z_imu, double t, Eigen::Matrix3d sqrt_W, std::shared_ptr<SplineT> spl, bool est_bias = false,
    std::shared_ptr<GyroBiasSplineT> gb_spl = nullptr, std::shared_ptr<AccelBiasSplineT> ab_spl = nullptr) :
    SE2SplineImuResidualBase<SplineT>{z_imu, t, sqrt_W, spl, est_bias, gb_spl, ab_spl}
  {}

  virtual bool Evaluate(double const* const* parameters, double* residuals, double** jacobians) const override
  {
    // we don't need to use parameters because the spline control points point to the same memory
    Eigen::Map<Eigen::Vector3d> r(residuals);

    int gyro_bias_ind = this->spline_->get_order();
    int accel_bias_ind = this->use_bias_spline_ ? gyro_bias_ind + this->gyro_bias_spline_->get_order() : gyro_bias_ind + 1;

    Eigen::Vector3d v, a;
    std::vector<Eigen::Matrix3d> spl_d1_jacs, spl_d2_jacs;
    this->spline_->eval(this->t_, nullptr, &v, &a, nullptr, (jacobians == nullptr) ? nullptr : &spl_d1_jacs, 
      (jacobians == nullptr) ? nullptr : &spl_d2_jacs);

    Eigen::Vector2d acc = -a.head<2>(); // negative because v is the left time derivative of T_i^b
    double om = -v(2);

    double gyro_bias = 0.0;
    Eigen::Vector2d accel_bias = Eigen::Vector2d::Zero();
    std::vector<Eigen::Matrix<double, 1, 1>> gyro_bias_jacs;
    std::vector<Eigen::Matrix2d> accel_bias_jacs;
    if(this->est_bias_)
    {
      if(this->use_bias_spline_)
      {
        Eigen::Matrix<double, 1, 1> gyro_bias_eig;
        this->gyro_bias_spline_->eval(this->t_, &gyro_bias_eig, nullptr, nullptr, (jacobians != nullptr) ? &gyro_bias_jacs : nullptr);
        this->accel_bias_spline_->eval(this->t_, &accel_bias, nullptr, nullptr, (jacobians != nullptr) ? &accel_bias_jacs : nullptr);
        gyro_bias = gyro_bias_eig(0);
      }
      else
      {
        gyro_bias = *parameters[gyro_bias_ind];
        accel_bias = Eigen::Map<const Eigen::Vector2d>(parameters[accel_bias_ind]);
      }
    }

    r = this->sqrt_W_ * ((Eigen::Vector3d() << acc, om).finished() + (Eigen::Vector3d() << accel_bias, gyro_bias).finished() - this->z_imu_);

    if(jacobians != nullptr)
    {
      for(int i = 0; i < this->spline_->get_order(); ++i)
      {
        if(jacobians[i] != nullptr)
        {
          Eigen::Matrix3d dz_dT;
          dz_dT.block<2,3>(0,0) = spl_d2_jacs[i].block<2,3>(0,0);
          dz_dT.row(2) = spl_d1_jacs[i].row(2);
          Eigen::Map<Eigen::Matrix<double, 3, 3, Eigen::RowMajor>> J(jacobians[i]);
          J = -this->sqrt_W_ * dz_dT;
        }
      }

      // biases
      if(this->est_bias_)
      {
        if(this->use_bias_spline_)
        {
          for(int i = 0; i < this->gyro_bias_spline_->get_order(); ++i)
          {
            if(jacobians[gyro_bias_ind + i] != nullptr)
            {
              Eigen::Map<Eigen::Matrix<double, 3, 1>> J_gyro(jacobians[gyro_bias_ind + i]);
              J_gyro(2) = this->sqrt_W_(2,2) * gyro_bias_jacs[i](0);
              J_gyro.head<2>(0).setZero();
            }
          }
          for(int i = 0; i < this->accel_bias_spline_->get_order(); ++i)
          {
            if(jacobians[accel_bias_ind + i] != nullptr)
            {
              Eigen::Map<Eigen::Matrix<double, 3, 2, Eigen::RowMajor>> J_accel(jacobians[accel_bias_ind + i]);
              J_accel.block<1,2>(2,0).setZero();
              J_accel.block<2,2>(0,0) = (this->sqrt_W_.template block<2,2>(0,0)) * accel_bias_jacs[i];
            }
          }
        }
        else
        {
          if(jacobians[gyro_bias_ind] != nullptr)
          {
            Eigen::Map<Eigen::Matrix<double, 3, 1>> J_gyro(jacobians[gyro_bias_ind]);
            J_gyro(2) = this->sqrt_W_(2,2);
            J_gyro.head<2>().setZero();
          }
          if(jacobians[accel_bias_ind] != nullptr)
          {
            Eigen::Map<Eigen::Matrix<double, 3, 2, Eigen::RowMajor>> J_accel(jacobians[accel_bias_ind]);
            J_accel.block<1,2>(2,0).setZero();
            J_accel.block<2,2>(0,0) = this->sqrt_W_.template block<2,2>(0,0);
          }
        }
      }
    }

    return true;
  }
};

// Need explicit specialization for SO2xR2 type
// Evaluate() only needs to evaluate the Rn spline
// for acc data and the SOn spline for gyro data
template <typename G>
class SE2SplineImuResidual<spline::SOnxRnSpline<G>> : public SE2SplineImuResidualBase<spline::SOnxRnSpline<G>>
{
private:
  using GyroBiasSplineT = spline::RnSpline<Eigen::Map<Eigen::Matrix<double, 1, 1>>, 1>;
  using AccelBiasSplineT = spline::RnSpline<Eigen::Map<Eigen::Vector2d>, 2>;

public:
  SE2SplineImuResidual(Eigen::Vector3d z_imu, double t, Eigen::Matrix3d sqrt_W, std::shared_ptr<spline::SOnxRnSpline<G>> spl, bool est_bias = false,
    std::shared_ptr<GyroBiasSplineT> gb_spl = nullptr, std::shared_ptr<AccelBiasSplineT> ab_spl = nullptr) :
    SE2SplineImuResidualBase<spline::SOnxRnSpline<G>>{z_imu, t, sqrt_W, spl, est_bias, gb_spl, ab_spl}
  {}

  virtual bool Evaluate(double const* const* parameters, double* residuals, double** jacobians) const override
  {
    // we don't need to use parameters because the spline control points point to the same memory
    Eigen::Map<Eigen::Vector3d> r(residuals);

    int gyro_bias_ind = this->spline_->get_order();
    int accel_bias_ind = this->use_bias_spline_ ? gyro_bias_ind + this->gyro_bias_spline_->get_order() : gyro_bias_ind + 1;

    lie_groups::SO2d R_i_b; // have to rotate acceleration into the body frame
    Eigen::Matrix<double, 1, 1> omega; // omega is required for calculating coriolis terms on acc
    Eigen::Vector2d v, a; // v is needed to calculate coriolis terms on acc
    std::vector<Eigen::Matrix<double, 1, 1>> spl_R_jacs, spl_om_jacs;
    std::vector<Eigen::Matrix2d> spl_v_jacs, spl_a_jacs;
    this->spline_->eval_son(this->t_, &R_i_b, &omega, nullptr, (jacobians == nullptr) ? nullptr : &spl_R_jacs, 
                            (jacobians == nullptr) ? nullptr : &spl_om_jacs);
    this->spline_->eval_rn(this->t_, nullptr, &v, &a, nullptr, (jacobians == nullptr) ? nullptr : &spl_v_jacs, 
                           (jacobians == nullptr) ? nullptr : &spl_a_jacs);

    Eigen::Matrix2d om_hat = lie_groups::SO2d::hat(-omega);
    Eigen::Vector2d acc = R_i_b*a - om_hat*(R_i_b*v);

    double om = -omega(0); // negative because om is in the left tangent space of R

    double gyro_bias = 0.0;
    Eigen::Vector2d accel_bias = Eigen::Vector2d::Zero();
    std::vector<Eigen::Matrix<double, 1, 1>> gyro_bias_jacs;
    std::vector<Eigen::Matrix2d> accel_bias_jacs;
    if(this->est_bias_)
    {
      if(this->use_bias_spline_)
      {
        Eigen::Matrix<double, 1, 1> gyro_bias_eig;
        this->gyro_bias_spline_->eval(this->t_, &gyro_bias_eig, nullptr, nullptr, (jacobians != nullptr) ? &gyro_bias_jacs : nullptr);
        this->accel_bias_spline_->eval(this->t_, &accel_bias, nullptr, nullptr, (jacobians != nullptr) ? &accel_bias_jacs : nullptr);
        gyro_bias = gyro_bias_eig(0);
      }
      else
      {
        gyro_bias = *parameters[gyro_bias_ind];
        accel_bias = Eigen::Map<const Eigen::Vector2d>(parameters[accel_bias_ind]);
      }
    }

    r = this->sqrt_W_ * ((Eigen::Vector3d() << acc, om).finished() + (Eigen::Vector3d() << accel_bias, gyro_bias).finished() - this->z_imu_);

    if(jacobians != nullptr)
    {
      for(int i = 0; i < this->spline_->get_order(); ++i)
      {
        if(jacobians[i] != nullptr)
        {
          Eigen::Matrix3d dz_dT(Eigen::Matrix3d::Zero());

          dz_dT.block<2,2>(0,0) = -om_hat*R_i_b.matrix()*spl_v_jacs[i] + R_i_b.matrix()*spl_a_jacs[i];

          Eigen::Matrix2d one_hat = lie_groups::SO2d::hat(Eigen::Matrix<double, 1, 1>::Identity());
          dz_dT.block<2,1>(0,2) = ((one_hat*(R_i_b*a) - om_hat*one_hat*(R_i_b*v))*spl_R_jacs[i]
                                    - one_hat*(R_i_b*v)*spl_om_jacs[i]);

          dz_dT(2,2) = -spl_om_jacs[i](0);
          Eigen::Map<Eigen::Matrix<double, 3, 3, Eigen::RowMajor>> J(jacobians[i]);
          J = this->sqrt_W_ * dz_dT;
        }
      }

      // biases
      if(this->est_bias_)
      {
        if(this->use_bias_spline_)
        {
          for(int i = 0; i < this->gyro_bias_spline_->get_order(); ++i)
          {
            if(jacobians[gyro_bias_ind + i] != nullptr)
            {
              Eigen::Map<Eigen::Matrix<double, 3, 1>> J_gyro(jacobians[gyro_bias_ind + i]);
              J_gyro(2) = this->sqrt_W_(2,2) * gyro_bias_jacs[i](0);
              J_gyro.head<2>(0).setZero();
            }
          }
          for(int i = 0; i < this->accel_bias_spline_->get_order(); ++i)
          {
            if(jacobians[accel_bias_ind + i] != nullptr)
            {
              Eigen::Map<Eigen::Matrix<double, 3, 2, Eigen::RowMajor>> J_accel(jacobians[accel_bias_ind + i]);
              J_accel.block<1,2>(2,0).setZero();
              J_accel.block<2,2>(0,0) = (this->sqrt_W_.template block<2,2>(0,0)) * accel_bias_jacs[i];
            }
          }
        }
        else
        {
          if(jacobians[gyro_bias_ind] != nullptr)
          {
            Eigen::Map<Eigen::Matrix<double, 3, 1>> J_gyro(jacobians[gyro_bias_ind]);
            J_gyro(2) = this->sqrt_W_(2,2);
            J_gyro.head<2>().setZero();
          }
          if(jacobians[accel_bias_ind] != nullptr)
          {
            Eigen::Map<Eigen::Matrix<double, 3, 2, Eigen::RowMajor>> J_accel(jacobians[accel_bias_ind]);
            J_accel.block<1,2>(2,0).setZero();
            J_accel.block<2,2>(0,0) = this->sqrt_W_.template block<2,2>(0,0);
          }
        }
      }
    }

    return true;
  }
};