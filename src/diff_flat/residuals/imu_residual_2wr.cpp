#include "diff_flat/residuals/imu_residual_2wr.h"

namespace diff_flat
{

IMUResidual2WR::IMUResidual2WR(Vector6d z_imu, double t, double g, Matrix6d sqrt_W, std::shared_ptr<SplineT> spl,
  std::shared_ptr<ModelT> robot_model, bool est_ext, bool use_precalibrated_imu_cam_transformation, 
  lie_groups::SO3d const* R_w_b, lie_groups::SO3d const* R_b_c, std::shared_ptr<BiasSplineT> gb_spl, std::shared_ptr<BiasSplineT> ab_spl) :
  z_imu_{z_imu}, t_{t}, g_{g}, sqrt_W_{sqrt_W}, spline_{spl}, robot_model_{robot_model}, 
    use_precalibrated_imu_cam_transformation_{use_precalibrated_imu_cam_transformation}, est_ext_{est_ext},
    gyro_bias_spline_{gb_spl}, accel_bias_spline_{ab_spl}, use_bias_splines_{gb_spl != nullptr}
{
  set_num_residuals(6);
  std::vector<int32_t> param_block_sizes;
  for(int i = 0; i < spline_->get_order(); ++i) param_block_sizes.push_back(2);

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

  if(use_precalibrated_imu_cam_transformation_)
  {
    est_ext_ = false;
    assert(R_b_c != nullptr);
    R_b_c_ = *R_b_c;
  }

  if(est_ext_) param_block_sizes.push_back(4); // quaternion representing rotation from wheel frame to imu
  else if(use_precalibrated_imu_cam_transformation_) param_block_sizes.push_back(7); // transformation from imu to camera
  else
  {
    assert(R_w_b != nullptr);
    R_w_b_precalib_ = *R_w_b;
  }

  *mutable_parameter_block_sizes() = param_block_sizes;
}

bool IMUResidual2WR::Evaluate(double const* const* parameters, double* residuals, double** jacobians) const
{
  Eigen::Map<Vector6d> r(residuals);
  int gyro_bias_param_ind = spline_->get_order();
  int accel_bias_param_ind = !use_bias_splines_ ? gyro_bias_param_ind + 1 : gyro_bias_param_ind + gyro_bias_spline_->get_order();
  int calib_param_ind = !use_bias_splines_ ? accel_bias_param_ind + 1 : accel_bias_param_ind + accel_bias_spline_->get_order();

  lie_groups::SO3d R_w_b;
  if(est_ext_) R_w_b = lie_groups::SO3d(Eigen::Map<const Eigen::Quaterniond>(parameters[calib_param_ind]));
  else if(use_precalibrated_imu_cam_transformation_)
  {
    lie_groups::SO3d R_c_w = lie_groups::SO3d(Eigen::Map<const Eigen::Quaterniond>(parameters[calib_param_ind] + 3));
    R_w_b = (R_c_w * R_b_c_).inverse();
  }
  else R_w_b = R_w_b_precalib_;

  Eigen::Vector2d v, a;
  std::vector<Eigen::Matrix2d> spl_d1_jacs, spl_d2_jacs;
  spline_->eval(t_, nullptr, &v, &a, nullptr, (jacobians == nullptr) ? nullptr : &spl_d1_jacs, 
    (jacobians == nullptr) ? nullptr : &spl_d2_jacs);

  Eigen::Matrix<double, 1, 2> vel_vel_jac;
  double vel = robot_model_->eval_vel(v, (jacobians == nullptr) ? nullptr : &vel_vel_jac);

  Eigen::Matrix<double, 1, 2> om_vel_jac, om_acc_jac;
  double om = robot_model_->eval_ang_vel(v, a, (jacobians == nullptr) ? nullptr : &om_vel_jac, 
    (jacobians == nullptr) ? nullptr : &om_acc_jac);
  
  Eigen::Matrix<double, 1, 2> acc_vel_jac, acc_acc_jac;
  double acc = robot_model_->eval_acc(v, a, (jacobians == nullptr) ? nullptr : &acc_vel_jac, 
    (jacobians == nullptr) ? nullptr : &acc_acc_jac);

  Eigen::Vector3d omega3 = (Eigen::Vector3d() << 0.0, 0.0, om).finished();
  Eigen::Vector3d vel3 = (Eigen::Vector3d() << vel, 0.0, 0.0).finished();

  // the second element corresponds to -omega3^ vel3
  Eigen::Vector3d total_acc = (Eigen::Vector3d() << acc, -om * vel, g_).finished();

  // get biases
  Eigen::Vector3d b_gyro, b_accel;
  std::vector<Eigen::Matrix3d> b_gyro_d0_jacs, b_accel_d0_jacs;
  if(use_bias_splines_)
  {
    gyro_bias_spline_->eval(t_, &b_gyro, nullptr, nullptr, (jacobians == nullptr) ? nullptr : & b_gyro_d0_jacs);
    accel_bias_spline_->eval(t_, &b_accel, nullptr, nullptr, (jacobians == nullptr) ? nullptr : & b_accel_d0_jacs);
  }
  else
  {
    b_gyro = Eigen::Map<const Eigen::Vector3d>(parameters[gyro_bias_param_ind]);
    b_accel = Eigen::Map<const Eigen::Vector3d>(parameters[accel_bias_param_ind]);
  }
  
  Eigen::Vector3d z_gyro = R_w_b * omega3 + b_gyro;
  Eigen::Vector3d z_accel = R_w_b * total_acc + b_accel;

  r = sqrt_W_ * ((Vector6d() << z_gyro, z_accel).finished() - z_imu_);

  if(jacobians != nullptr)
  {
    // control point jacobians
    for(int i = 0; i < spline_->get_order(); ++i)
    {
      if(jacobians[i] != nullptr)
      {
        Eigen::Matrix<double, 6, 2> dz_dT;
        dz_dT.block<3,2>(0,0) = (R_w_b.matrix().col(2)) * 
            (om_vel_jac * spl_d1_jacs[i] + om_acc_jac * spl_d2_jacs[i]);

        dz_dT.block<3,2>(3,0) = -(R_w_b * lie_groups::SO3d::hat(omega3).col(0)) *
            (vel_vel_jac * spl_d1_jacs[i]) +
            R_w_b.matrix().col(0) *
            (acc_vel_jac * spl_d1_jacs[i] + acc_acc_jac * spl_d2_jacs[i]) + 
            (R_w_b * lie_groups::SO3d::hat(vel3).col(2)) * 
            (om_vel_jac * spl_d1_jacs[i] + om_acc_jac * spl_d2_jacs[i]);

        Eigen::Map<Eigen::Matrix<double, 6, 2, Eigen::RowMajor>> J(jacobians[i]);
        J = sqrt_W_ * dz_dT;
      }
    }

    // biases
    if(use_bias_splines_)
    {
      for(int i = 0; i < gyro_bias_spline_->get_order(); ++i)
      {
        if(jacobians[gyro_bias_param_ind + i] != nullptr)
        {
          Eigen::Map<Eigen::Matrix<double, 6, 3, Eigen::RowMajor>> J_gyro(jacobians[gyro_bias_param_ind + i]);
          J_gyro.block<3,3>(0,0) = sqrt_W_.block<3,3>(0,0) * b_gyro_d0_jacs[i];
          J_gyro.block<3,3>(3,0).setZero();
        }
      }
      for(int i = 0; i < accel_bias_spline_->get_order(); ++i)
      {
        if(jacobians[accel_bias_param_ind + i] != nullptr)
        {
          Eigen::Map<Eigen::Matrix<double, 6, 3, Eigen::RowMajor>> J_accel(jacobians[accel_bias_param_ind + i]);
          J_accel.block<3,3>(0,0).setZero();
          J_accel.block<3,3>(3,0) = sqrt_W_.block<3,3>(3,3) * b_accel_d0_jacs[i];
        }
      }
    }
    else
    {
      if(jacobians[gyro_bias_param_ind] != nullptr)
      {
        Eigen::Map<Eigen::Matrix<double, 6, 3, Eigen::RowMajor>> J_gyro(jacobians[gyro_bias_param_ind]);
        J_gyro.block<3,3>(0,0) = sqrt_W_.block<3,3>(0,0);
        J_gyro.block<3,3>(3,0).setZero();
      }
      if(jacobians[accel_bias_param_ind] != nullptr)
      {
        Eigen::Map<Eigen::Matrix<double, 6, 3, Eigen::RowMajor>> J_accel(jacobians[accel_bias_param_ind]);
        J_accel.block<3,3>(0,0).setZero();
        J_accel.block<3,3>(3,0) = sqrt_W_.block<3,3>(3,3);
      }
    }

    if(est_ext_)
    {
      // R_w_b
      if(jacobians[calib_param_ind] != nullptr)
      {
        Eigen::Map<Eigen::Matrix<double, 6, 4, Eigen::RowMajor>> J_R_w_b(jacobians[calib_param_ind]);
        J_R_w_b.setZero();
        J_R_w_b.block<3,3>(0,0) = -sqrt_W_.block<3,3>(0,0) * lie_groups::SO3d::hat(om * R_w_b.matrix().col(2));
        J_R_w_b.block<3,3>(3,0) = -sqrt_W_.block<3,3>(3,3) * lie_groups::SO3d::hat(R_w_b * total_acc);
      }
    }
    else if(use_precalibrated_imu_cam_transformation_)
    {
      // T_c_w
      if(jacobians[calib_param_ind] != nullptr)
      {
        Eigen::Map<Eigen::Matrix<double, 6, 7, Eigen::RowMajor>> J_T_c_w(jacobians[calib_param_ind]);
        J_T_c_w.setZero();
        J_T_c_w.block<3,3>(0,3) = sqrt_W_.block<3,3>(0,0) * lie_groups::SO3d::hat(om * R_w_b.matrix().col(2)) * R_w_b.matrix();
        J_T_c_w.block<3,3>(3,3) = sqrt_W_.block<3,3>(3,3) * lie_groups::SO3d::hat(R_w_b * total_acc) * R_w_b.matrix();
      }
    }
  }

  return true;
}

} // namespace diff_flat