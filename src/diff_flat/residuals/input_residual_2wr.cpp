#include "diff_flat/residuals/input_residual_2wr.h"

namespace diff_flat
{

InputResidual2WR::InputResidual2WR(Eigen::Vector2d z_inp, double t, int ind, Eigen::Matrix2d sqrt_W, std::shared_ptr<SplineT> spl,
  std::shared_ptr<ModelT> robot_model, bool est_coeffs, bool est_time_offset, double* dt_input) :
  z_inp_{z_inp}, t_{t}, ind_{ind}, sqrt_W_{sqrt_W}, spline_{spl}, robot_model_{robot_model}, est_coeffs_{est_coeffs},
  est_time_offset_{est_time_offset}
{
  set_num_residuals(2);
  std::vector<int32_t> param_block_sizes;
  for(int i = 0; i < spline_->get_order(); ++i) param_block_sizes.push_back(2);

  if(est_coeffs_) param_block_sizes.push_back(2); // wheel coefficients
  if(est_time_offset_) param_block_sizes.push_back(1);
  else
  {
    assert(dt_input != nullptr);
    dt_input_precalib_ = *dt_input;
  }

  *mutable_parameter_block_sizes() = param_block_sizes;
}

bool InputResidual2WR::Evaluate(double const* const* parameters, double* residuals, double** jacobians) const
{
  Eigen::Map<Eigen::Vector2d> r(residuals);
  TwoWheelRobotParams const& params = robot_model_->get_params();

  int spline_k = spline_->get_order();

  // get time offset
  double dt_input;
  if(est_time_offset_) dt_input = est_coeffs_ ? *parameters[spline_k + 1] :
                                          *parameters[spline_k];
  else dt_input = dt_input_precalib_;

  Eigen::Vector2d v, a;
  std::vector<Eigen::Matrix2d> spl_d1_jacs, spl_d2_jacs;
  int cp_ind = spline_->eval(t_ + dt_input, nullptr, &v, &a, nullptr, (jacobians == nullptr) ? nullptr : &spl_d1_jacs, 
    (jacobians == nullptr) ? nullptr : &spl_d2_jacs);

  // test if dt_input is so high that control point index has shifted. If so,
  // disable residual by setting all residuals and jacobians to zero
  if(cp_ind != ind_) 
  {
    r = Eigen::Vector2d::Zero();
    if(jacobians != nullptr)
    {
      for(int i = 0; i < spline_k; ++i)
      {
        if(jacobians[i] != nullptr)
        {
          Eigen::Map<Eigen::Matrix<double, 2, 2, Eigen::RowMajor>> J(jacobians[i]);
          J.setZero();
        }
      }
      if(est_coeffs_)
      {
        if(jacobians[spline_k] != nullptr)
        {
          Eigen::Map<Eigen::Matrix<double, 2, 2, Eigen::RowMajor>> J_k(jacobians[spline_k]);
          J_k.setZero();
        }

        if(est_time_offset_)
        {
          if(jacobians[spline_k + 1] != nullptr)
          {
            Eigen::Map<Eigen::Vector2d> J_dt(jacobians[spline_k + 1]);
            J_dt.setZero();
          }
        }
      }
      else
      {
        if(est_time_offset_)
        {
          if(jacobians[spline_k] != nullptr)
          {
            Eigen::Map<Eigen::Vector2d> J_dt(jacobians[spline_k]);
            J_dt.setZero();
          }
        }
      }
    }

    return true;
  }

  Eigen::Vector2d jerk;
  if(est_time_offset_) spline_->eval_d3(t_ + dt_input, &jerk);

  if(est_coeffs_)
  {
    const double k_r = parameters[spline_k][0];
    const double k_l = parameters[spline_k][1];

    Eigen::Matrix<double, 1, 2> vel_vel_jac;
    double vel = robot_model_->eval_vel(v, (jacobians == nullptr) ? nullptr : &vel_vel_jac);

    Eigen::Matrix<double, 1, 2> om_vel_jac, om_acc_jac;
    double om = robot_model_->eval_ang_vel(v, a, (jacobians == nullptr) ? nullptr : &om_vel_jac, 
      (jacobians == nullptr) ? nullptr : &om_acc_jac);

    Eigen::Matrix2d K = (1.0/params.rad) * (Eigen::Matrix2d() << k_r, params.wheel_base/2.0*k_r, 
                                                                 k_l, -params.wheel_base/2.0*k_l).finished();

    r = sqrt_W_ * (K * (Eigen::Vector2d() << vel, om).finished() - z_inp_);

    if(jacobians != nullptr)
    {
      for(int i = 0; i < spline_k; ++i)
      {
        if(jacobians[i] != nullptr)
        {
          Eigen::Matrix2d dz_dP = K.col(0) * (vel_vel_jac * spl_d1_jacs[i]) + 
                                  K.col(1) * (om_vel_jac * spl_d1_jacs[i] + om_acc_jac * spl_d2_jacs[i]);

          Eigen::Map<Eigen::Matrix<double, 2, 2, Eigen::RowMajor>> J(jacobians[i]);
          J = sqrt_W_ * dz_dP;
        }
      }

      if(jacobians[spline_k] != nullptr)
      {
        Eigen::Map<Eigen::Matrix<double, 2, 2, Eigen::RowMajor>> J_k(jacobians[spline_k]);
        J_k = sqrt_W_ * ((1.0/params.rad) * (Eigen::Matrix2d() << vel + om*params.wheel_base/2.0, 0.0,
                                                                0.0, vel - om*params.wheel_base/2.0).finished());
      }

      if(est_time_offset_)
      {
        if(jacobians[spline_k + 1] != nullptr)
        {
          Eigen::Map<Eigen::Vector2d> J_dt(jacobians[spline_k + 1]);
          J_dt = sqrt_W_ * (K.col(0) * (vel_vel_jac * a) + 
                           K.col(1) * (om_vel_jac * a + om_acc_jac * jerk));
        }
      }
    }
  }
  else
  {
    Eigen::Matrix<double, 2, 2> inp_vel_jac, inp_acc_jac;
    Eigen::Vector2d inp = robot_model_->eval_inp(v, a, (jacobians == nullptr) ? nullptr : &inp_vel_jac, 
      (jacobians == nullptr) ? nullptr : &inp_acc_jac);

    r = sqrt_W_ * (inp - z_inp_);

    if(jacobians != nullptr)
    {
      for(int i = 0; i < spline_k; ++i)
      {
        if(jacobians[i] != nullptr)
        {
          Eigen::Matrix2d dz_dP = inp_vel_jac * spl_d1_jacs[i] + inp_acc_jac * spl_d2_jacs[i];

          Eigen::Map<Eigen::Matrix<double, 2, 2, Eigen::RowMajor>> J(jacobians[i]);
          J = sqrt_W_ * dz_dP;
        }
      }

      if(est_time_offset_)
      {
        if(jacobians[spline_k] != nullptr)
        {
          Eigen::Map<Eigen::Vector2d> J_dt(jacobians[spline_k]);
          J_dt = sqrt_W_ * (inp_vel_jac * a + inp_acc_jac * jerk);
        }
      }
    }
  }

  return true;
}

} // namespace diff_flat