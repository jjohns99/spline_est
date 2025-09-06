#include "diff_flat/residuals/se2_df_spline_imu_residual.h"

namespace diff_flat
{

SE2DFSplineImuResidual::SE2DFSplineImuResidual(Eigen::Vector3d z_imu, double t, 
      Eigen::Matrix3d sqrt_W, std::shared_ptr<SplineT> spl,std::shared_ptr<UniModelT> uni_model, 
      bool est_bias, std::shared_ptr<GyroBiasSplineT> gb_spl, std::shared_ptr<AccelBiasSplineT> ab_spl) : 
  spline_{spl}, uni_model_{uni_model}, z_imu_{z_imu}, t_{t}, sqrt_W_{sqrt_W}, est_bias_{est_bias}, 
  use_bias_spline_{gb_spl != nullptr}, gyro_bias_spline_{gb_spl}, accel_bias_spline_{ab_spl}
{
  set_num_residuals(3);
  std::vector<int32_t> param_block_sizes;
  for(int i = 0; i < spline_->get_order(); ++i) param_block_sizes.push_back(2);
  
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

bool SE2DFSplineImuResidual::Evaluate(double const* const* parameters, double* residuals, double** jacobians) const
{
  // we don't need to use parameters because the spline control points point to the same memory
  Eigen::Map<Eigen::Vector3d> r(residuals);

  int gyro_bias_ind = spline_->get_order();
  int accel_bias_ind = use_bias_spline_ ? gyro_bias_ind + gyro_bias_spline_->get_order() : gyro_bias_ind + 1;

  Eigen::Vector2d v, a;
  std::vector<Eigen::Matrix2d> spl_d1_jacs, spl_d2_jacs;
  spline_->eval(t_, nullptr, &v, &a, nullptr, (jacobians == nullptr) ? nullptr : &spl_d1_jacs, 
    (jacobians == nullptr) ? nullptr : &spl_d2_jacs);

  Eigen::Matrix<double, 1, 2> om_vel_jac, om_acc_jac;
  double om = uni_model_->eval_ang_vel(v, a, (jacobians == nullptr) ? nullptr : &om_vel_jac, 
    (jacobians == nullptr) ? nullptr : &om_acc_jac);
  
  Eigen::Matrix<double, 1, 2> acc_vel_jac, acc_acc_jac;
  double acc = uni_model_->eval_acc(v, a, (jacobians == nullptr) ? nullptr : &acc_vel_jac, 
    (jacobians == nullptr) ? nullptr : &acc_acc_jac);

  double gyro_bias = 0.0;
  Eigen::Vector2d accel_bias = Eigen::Vector2d::Zero();
  std::vector<Eigen::Matrix<double, 1, 1>> gyro_bias_jacs;
  std::vector<Eigen::Matrix2d> accel_bias_jacs;
  if(est_bias_)
  {
    if(use_bias_spline_)
    {
      Eigen::Matrix<double, 1, 1> gyro_bias_eig;
      gyro_bias_spline_->eval(t_, &gyro_bias_eig, nullptr, nullptr, (jacobians != nullptr) ? &gyro_bias_jacs : nullptr);
      accel_bias_spline_->eval(t_, &accel_bias, nullptr, nullptr, (jacobians != nullptr) ? &accel_bias_jacs : nullptr);
      gyro_bias = gyro_bias_eig(0);
    }
    else
    {
      gyro_bias = *parameters[gyro_bias_ind];
      accel_bias = Eigen::Map<const Eigen::Vector2d>(parameters[accel_bias_ind]);
    }
  }

  r = sqrt_W_ * ((Eigen::Vector3d() << acc, 0.0, om).finished() + (Eigen::Vector3d() << accel_bias, gyro_bias).finished() - z_imu_);

  if(jacobians != nullptr)
  {
    for(int i = 0; i < spline_->get_order(); ++i)
    {
      if(jacobians[i] != nullptr)
      {
        Eigen::Matrix<double, 3, 2> dz_dT(Eigen::Matrix<double, 3, 2>::Zero());
        dz_dT.row(0) = acc_vel_jac * spl_d1_jacs[i] + acc_acc_jac * spl_d2_jacs[i];
        dz_dT.row(2) = om_vel_jac * spl_d1_jacs[i] + om_acc_jac * spl_d2_jacs[i];
        Eigen::Map<Eigen::Matrix<double, 3, 2, Eigen::RowMajor>> J(jacobians[i]);
        J = sqrt_W_ * dz_dT;
      }
    }

    // biases
    if(est_bias_)
    {
      if(use_bias_spline_)
      {
        for(int i = 0; i < gyro_bias_spline_->get_order(); ++i)
        {
          if(jacobians[gyro_bias_ind + i] != nullptr)
          {
            Eigen::Map<Eigen::Matrix<double, 3, 1>> J_gyro(jacobians[gyro_bias_ind + i]);
            J_gyro(2) = sqrt_W_(2,2) * gyro_bias_jacs[i](0);
            J_gyro.head<2>(0).setZero();
          }
        }
        for(int i = 0; i < accel_bias_spline_->get_order(); ++i)
        {
          if(jacobians[accel_bias_ind + i] != nullptr)
          {
            Eigen::Map<Eigen::Matrix<double, 3, 2, Eigen::RowMajor>> J_accel(jacobians[accel_bias_ind + i]);
            J_accel.block<1,2>(2,0).setZero();
            J_accel.block<2,2>(0,0) = (sqrt_W_.block<2,2>(0,0)) * accel_bias_jacs[i];
          }
        }
      }
      else
      {
        if(jacobians[gyro_bias_ind] != nullptr)
        {
          Eigen::Map<Eigen::Matrix<double, 3, 1>> J_gyro(jacobians[gyro_bias_ind]);
          J_gyro(2) = sqrt_W_(2,2);
          J_gyro.head<2>().setZero();
        }
        if(jacobians[accel_bias_ind] != nullptr)
        {
          Eigen::Map<Eigen::Matrix<double, 3, 2, Eigen::RowMajor>> J_accel(jacobians[accel_bias_ind]);
          J_accel.block<1,2>(2,0).setZero();
          J_accel.block<2,2>(0,0) = sqrt_W_.block<2,2>(0,0);
        }
      }
    }
  }

  return true;
}

} // namespace diff_flat