#pragma once

#include <vector>
#include <memory>
#include <Eigen/Dense>
#include <ceres/ceres.h>

#include "lie_groups/so3.hpp"

namespace diff_flat
{

template <typename SplineT>
class IMUResidual2WRSE3Base : public ceres::CostFunction
{
private:
  using BiasSplineT = spline::RnSpline<Eigen::Map<Eigen::Vector3d>, 3>;
  using Vector6d = Eigen::Matrix<double, 6, 1>;
  using Matrix6d = Eigen::Matrix<double, 6, 6>;

public:
  IMUResidual2WRSE3Base(Vector6d z_imu, double t, double g, Matrix6d sqrt_W, std::shared_ptr<SplineT> spl, lie_groups::SO3d* R_g_b = nullptr, 
    std::shared_ptr<BiasSplineT> gb_spl = nullptr, std::shared_ptr<BiasSplineT> ab_spl = nullptr) :
    z_imu_{z_imu}, t_{t}, g_{g}, sqrt_W_{sqrt_W}, spline_{spl}, gyro_bias_spline_{gb_spl},
    accel_bias_spline_{ab_spl}, use_bias_splines_{gb_spl != nullptr}, est_grav_{R_g_b == nullptr}
  {
    set_num_residuals(6);
    std::vector<int32_t> param_block_sizes;
    for(int i = 0; i < spline_->get_order(); ++i) param_block_sizes.push_back(7);

    // initialize gyro and accel biases
    if(use_bias_splines_)
    {
      for(int i = 0; i < gyro_bias_spline_->get_order(); ++i) param_block_sizes.push_back(3);
      for(int i = 0; i < accel_bias_spline_->get_order(); ++i) param_block_sizes.push_back(3);
    }
    else
    {
      for(int i = 0; i < 2; ++i) param_block_sizes.push_back(3); // gyro and accel biases
    }

    if(!est_grav_)
    {
      R_g_b_precalib_ = *R_g_b;
    }
    else param_block_sizes.push_back(4);

    *mutable_parameter_block_sizes() = param_block_sizes;
  }

protected:
  std::shared_ptr<SplineT> spline_;
  const Vector6d z_imu_;
  double t_;
  double g_;
  const Matrix6d sqrt_W_;

  // Need R_g_b to rotate gravity vector into the IMU frame.
  // May or may not be precalibrated. 
  bool est_grav_;
  lie_groups::SO3d R_g_b_precalib_;

  // imu bias splines, if supplied. Otherwise assume biases are constant
  std::shared_ptr<BiasSplineT> gyro_bias_spline_;
  std::shared_ptr<BiasSplineT> accel_bias_spline_;
  bool use_bias_splines_;

};

template <typename SplineT>
class IMUResidual2WRSE3 : public IMUResidual2WRSE3Base<SplineT>
{
private:
  using BiasSplineT = spline::RnSpline<Eigen::Map<Eigen::Vector3d>, 3>;
  using Vector6d = Eigen::Matrix<double, 6, 1>;
  using Matrix6d = Eigen::Matrix<double, 6, 6>;

public:
  IMUResidual2WRSE3(Vector6d z_imu, double t, double g, Matrix6d sqrt_W, std::shared_ptr<SplineT> spl, lie_groups::SO3d* R_g_b = nullptr, 
    std::shared_ptr<BiasSplineT> gb_spl = nullptr, std::shared_ptr<BiasSplineT> ab_spl = nullptr) :
    IMUResidual2WRSE3Base<SplineT>{z_imu, t, g, sqrt_W, spl, R_g_b, gb_spl, ab_spl}
  {}

  virtual bool Evaluate(double const* const* parameters, double* residuals, double** jacobians) const override
  {
    Eigen::Map<Vector6d> r(residuals);
    int gyro_bias_param_ind = this->spline_->get_order();
    int accel_bias_param_ind = !this->use_bias_splines_ ? gyro_bias_param_ind + 1 : gyro_bias_param_ind + this->gyro_bias_spline_->get_order();
    int grav_param_ind = !this->use_bias_splines_ ? accel_bias_param_ind + 1 : accel_bias_param_ind + this->accel_bias_spline_->get_order();

    lie_groups::SO3d R_g_b;
    if(this->est_grav_) R_g_b = lie_groups::SO3d(Eigen::Map<const Eigen::Quaterniond>(parameters[grav_param_ind]));
    else R_g_b = this->R_g_b_precalib_;

    Vector6d v, a;
    std::vector<Matrix6d> spl_d1_jacs, spl_d2_jacs;
    this->spline_->eval(this->t_, nullptr, &v, &a, nullptr, (jacobians == nullptr) ? nullptr : &spl_d1_jacs, 
      (jacobians == nullptr) ? nullptr : &spl_d2_jacs);

    Eigen::Vector3d omega = -v.tail<3>();
    Eigen::Vector3d acc = -a.head<3>();

    // get biases
    Eigen::Vector3d b_gyro, b_accel;
    std::vector<Eigen::Matrix3d> b_gyro_d0_jacs, b_accel_d0_jacs;
    if(this->use_bias_splines_)
    {
      this->gyro_bias_spline_->eval(this->t_, &b_gyro, nullptr, nullptr, (jacobians == nullptr) ? nullptr : & b_gyro_d0_jacs);
      this->accel_bias_spline_->eval(this->t_, &b_accel, nullptr, nullptr, (jacobians == nullptr) ? nullptr : & b_accel_d0_jacs);
    }
    else
    {
      b_gyro = Eigen::Map<const Eigen::Vector3d>(parameters[gyro_bias_param_ind]);
      b_accel = Eigen::Map<const Eigen::Vector3d>(parameters[accel_bias_param_ind]);
    }
    
    Eigen::Vector3d z_gyro = omega + b_gyro;
    Eigen::Vector3d z_accel = acc + this->g_ * R_g_b.matrix().col(2) + b_accel;

    r = this->sqrt_W_ * ((Vector6d() << z_gyro, z_accel).finished() - this->z_imu_);

    if(jacobians != nullptr)
    {
      // control point jacobians
      for(int i = 0; i < this->spline_->get_order(); ++i)
      {
        if(jacobians[i] != nullptr)
        {
          Eigen::Matrix<double, 6, 6> dz_dT;
          dz_dT.block<3,6>(0,0) = -spl_d1_jacs[i].block<3,6>(3,0);
          dz_dT.block<3,6>(3,0) = -spl_d2_jacs[i].block<3,6>(0,0);

          Eigen::Map<Eigen::Matrix<double, 6, 7, Eigen::RowMajor>> J(jacobians[i]);
          J.setZero();
          J.block<6,6>(0,0) = this->sqrt_W_ * dz_dT;
        }
      }

      // biases
      if(this->use_bias_splines_)
      {
        for(int i = 0; i < this->gyro_bias_spline_->get_order(); ++i)
        {
          if(jacobians[gyro_bias_param_ind + i] != nullptr)
          {
            Eigen::Map<Eigen::Matrix<double, 6, 3, Eigen::RowMajor>> J_gyro(jacobians[gyro_bias_param_ind + i]);
            J_gyro.block<3,3>(0,0) = (this->sqrt_W_.template block<3,3>(0,0)) * b_gyro_d0_jacs[i];
            J_gyro.block<3,3>(3,0).setZero();
          }
        }
        for(int i = 0; i < this->accel_bias_spline_->get_order(); ++i)
        {
          if(jacobians[accel_bias_param_ind + i] != nullptr)
          {
            Eigen::Map<Eigen::Matrix<double, 6, 3, Eigen::RowMajor>> J_accel(jacobians[accel_bias_param_ind + i]);
            J_accel.block<3,3>(0,0).setZero();
            J_accel.block<3,3>(3,0) = (this->sqrt_W_.template block<3,3>(3,3)) * b_accel_d0_jacs[i];
          }
        }
      }
      else
      {
        if(jacobians[gyro_bias_param_ind] != nullptr)
        {
          Eigen::Map<Eigen::Matrix<double, 6, 3, Eigen::RowMajor>> J_gyro(jacobians[gyro_bias_param_ind]);
          J_gyro.block<3,3>(0,0) = this->sqrt_W_.template block<3,3>(0,0);
          J_gyro.block<3,3>(3,0).setZero();
        }
        if(jacobians[accel_bias_param_ind] != nullptr)
        {
          Eigen::Map<Eigen::Matrix<double, 6, 3, Eigen::RowMajor>> J_accel(jacobians[accel_bias_param_ind]);
          J_accel.block<3,3>(0,0).setZero();
          J_accel.block<3,3>(3,0) = this->sqrt_W_.template block<3,3>(3,3);
        }
      }

      // gravity rotation
      if(this->est_grav_)
      {
        if(jacobians[grav_param_ind] != nullptr)
        {
          Eigen::Map<Eigen::Matrix<double, 6, 4, Eigen::RowMajor>> J_grav(jacobians[grav_param_ind]);
          J_grav.setZero();
          J_grav.block<3,3>(3,0) = -this->g_ * this->sqrt_W_.template block<3,3>(3,3) * lie_groups::SO3d::hat(R_g_b.matrix().col(2));
        }
      }
    }    

    return true;
  }
};


// Need explicit specialization for SO3xR3
template <typename G>
class IMUResidual2WRSE3<spline::SOnxRnSpline<G>> : public IMUResidual2WRSE3Base<spline::SOnxRnSpline<G>>
{
private:
  using BiasSplineT = spline::RnSpline<Eigen::Map<Eigen::Vector3d>, 3>;
  using Vector6d = Eigen::Matrix<double, 6, 1>;
  using Matrix6d = Eigen::Matrix<double, 6, 6>;

public:
  IMUResidual2WRSE3(Vector6d z_imu, double t, double g, Matrix6d sqrt_W, std::shared_ptr<spline::SOnxRnSpline<G>> spl, lie_groups::SO3d* R_g_b = nullptr, 
    std::shared_ptr<BiasSplineT> gb_spl = nullptr, std::shared_ptr<BiasSplineT> ab_spl = nullptr) :
    IMUResidual2WRSE3Base<spline::SOnxRnSpline<G>>{z_imu, t, g, sqrt_W, spl, R_g_b, gb_spl, ab_spl}
  {}

  virtual bool Evaluate(double const* const* parameters, double* residuals, double** jacobians) const override
  {
    Eigen::Map<Vector6d> r(residuals);
    int gyro_bias_param_ind = this->spline_->get_order();
    int accel_bias_param_ind = !this->use_bias_splines_ ? gyro_bias_param_ind + 1 : gyro_bias_param_ind + this->gyro_bias_spline_->get_order();
    int grav_param_ind = !this->use_bias_splines_ ? accel_bias_param_ind + 1 : accel_bias_param_ind + this->accel_bias_spline_->get_order();

    lie_groups::SO3d R_g_b;
    if(this->est_grav_) R_g_b = lie_groups::SO3d(Eigen::Map<const Eigen::Quaterniond>(parameters[grav_param_ind]));
    else R_g_b = this->R_g_b_precalib_;

    lie_groups::SO3d R_i_b;
    Eigen::Vector3d om, v, a;
    std::vector<Eigen::Matrix3d> spl_R_jacs, spl_om_jacs, spl_v_jacs, spl_a_jacs;
    this->spline_->eval_son(this->t_, &R_i_b, &om, nullptr, (jacobians == nullptr) ? nullptr : &spl_R_jacs,
      (jacobians == nullptr) ? nullptr : &spl_om_jacs);
    this->spline_->eval_rn(this->t_, nullptr, &v, &a, nullptr, (jacobians == nullptr) ? nullptr : &spl_v_jacs, 
      (jacobians == nullptr) ? nullptr : &spl_a_jacs);
    Eigen::Vector3d omega = -om;

    // get biases
    Eigen::Vector3d b_gyro, b_accel;
    std::vector<Eigen::Matrix3d> b_gyro_d0_jacs, b_accel_d0_jacs;
    if(this->use_bias_splines_)
    {
      this->gyro_bias_spline_->eval(this->t_, &b_gyro, nullptr, nullptr, (jacobians == nullptr) ? nullptr : & b_gyro_d0_jacs);
      this->accel_bias_spline_->eval(this->t_, &b_accel, nullptr, nullptr, (jacobians == nullptr) ? nullptr : & b_accel_d0_jacs);
    }
    else
    {
      b_gyro = Eigen::Map<const Eigen::Vector3d>(parameters[gyro_bias_param_ind]);
      b_accel = Eigen::Map<const Eigen::Vector3d>(parameters[accel_bias_param_ind]);
    }
    
    Eigen::Vector3d z_gyro = omega + b_gyro;
    Eigen::Vector3d z_accel = R_i_b * a - lie_groups::SO3d::hat(omega) * (R_i_b * v) + this->g_ * R_g_b.matrix().col(2) + b_accel;

    r = this->sqrt_W_ * ((Vector6d() << z_gyro, z_accel).finished() - this->z_imu_);

    if(jacobians != nullptr)
    {
      // control point jacobians
      for(int i = 0; i < this->spline_->get_order(); ++i)
      {
        if(jacobians[i] != nullptr)
        {
          Eigen::Matrix<double, 6, 6> dz_dT;
          dz_dT.block<3,3>(0,0).setZero();
          dz_dT.block<3,3>(0,3) = -spl_om_jacs[i];
          dz_dT.block<3,3>(3,0) = -lie_groups::SO3d::hat(omega) * R_i_b.matrix() * spl_v_jacs[i] + R_i_b.matrix() * spl_a_jacs[i];
          dz_dT.block<3,3>(3,3) = (-lie_groups::SO3d::hat(R_i_b * a) + lie_groups::SO3d::hat(omega) * lie_groups::SO3d::hat(R_i_b * v)) * spl_R_jacs[i]
                                  - lie_groups::SO3d::hat(R_i_b * v) * spl_om_jacs[i];

          Eigen::Map<Eigen::Matrix<double, 6, 7, Eigen::RowMajor>> J(jacobians[i]);
          J.setZero();
          J.block<6,6>(0,0) = this->sqrt_W_ * dz_dT;
        }
      }

      // biases
      if(this->use_bias_splines_)
      {
        for(int i = 0; i < this->gyro_bias_spline_->get_order(); ++i)
        {
          if(jacobians[gyro_bias_param_ind + i] != nullptr)
          {
            Eigen::Map<Eigen::Matrix<double, 6, 3, Eigen::RowMajor>> J_gyro(jacobians[gyro_bias_param_ind + i]);
            J_gyro.block<3,3>(0,0) = (this->sqrt_W_.template block<3,3>(0,0)) * b_gyro_d0_jacs[i];
            J_gyro.block<3,3>(3,0).setZero();
          }
        }
        for(int i = 0; i < this->accel_bias_spline_->get_order(); ++i)
        {
          if(jacobians[accel_bias_param_ind + i] != nullptr)
          {
            Eigen::Map<Eigen::Matrix<double, 6, 3, Eigen::RowMajor>> J_accel(jacobians[accel_bias_param_ind + i]);
            J_accel.block<3,3>(0,0).setZero();
            J_accel.block<3,3>(3,0) = (this->sqrt_W_.template block<3,3>(3,3)) * b_accel_d0_jacs[i];
          }
        }
      }
      else
      {
        if(jacobians[gyro_bias_param_ind] != nullptr)
        {
          Eigen::Map<Eigen::Matrix<double, 6, 3, Eigen::RowMajor>> J_gyro(jacobians[gyro_bias_param_ind]);
          J_gyro.block<3,3>(0,0) = this->sqrt_W_.template block<3,3>(0,0);
          J_gyro.block<3,3>(3,0).setZero();
        }
        if(jacobians[accel_bias_param_ind] != nullptr)
        {
          Eigen::Map<Eigen::Matrix<double, 6, 3, Eigen::RowMajor>> J_accel(jacobians[accel_bias_param_ind]);
          J_accel.block<3,3>(0,0).setZero();
          J_accel.block<3,3>(3,0) = this->sqrt_W_.template block<3,3>(3,3);
        }
      }

      // gravity rotation
      if(this->est_grav_)
      {
        if(jacobians[grav_param_ind] != nullptr)
        {

          Eigen::Map<Eigen::Matrix<double, 6, 4, Eigen::RowMajor>> J_grav(jacobians[grav_param_ind]);
          J_grav.setZero();
          J_grav.block<3,3>(3,0) = -this->g_ * this->sqrt_W_.template block<3,3>(3,3) * lie_groups::SO3d::hat(R_g_b.matrix().col(2));
        }
      }
    }

    return true;
  }
};

} // namespace diff_flat