#include "diff_flat/residuals/se2_df_spline_input_residual.h"

namespace diff_flat
{

SE2DFSplineInputResidual::SE2DFSplineInputResidual(Eigen::Vector2d z_ft, double t, Eigen::Matrix<double, 2, 2> sqrt_W, 
      std::shared_ptr<SplineT> spl, std::shared_ptr<UniModelT> uni_model) : 
    spline_{spl}, uni_model_{uni_model}, z_ft_{z_ft}, t_{t}, sqrt_W_{sqrt_W}
{
  set_num_residuals(2);
  std::vector<int32_t> param_block_sizes;
  for(int i = 0; i < spline_->get_order(); ++i) param_block_sizes.push_back(2);
  *mutable_parameter_block_sizes() = param_block_sizes;
}

bool SE2DFSplineInputResidual::Evaluate(double const* const* parameters, double* residuals, double** jacobians) const
{
  // we don't need to use parameters because the spline control points point to the same memory
  Eigen::Map<Eigen::Vector2d> r(residuals);

  Eigen::Vector2d vel, acc, jerk;
  std::vector<Eigen::Matrix2d> spl_d1_jacs, spl_d2_jacs, spl_d3_jacs;
  spline_->eval(t_, nullptr, &vel, &acc, nullptr, (jacobians == nullptr) ? nullptr : &spl_d1_jacs, 
    (jacobians == nullptr) ? nullptr : &spl_d2_jacs);
  spline_->eval_d3(t_, &jerk, (jacobians == nullptr) ? nullptr : &spl_d3_jacs);

  Eigen::Matrix<double, 1, 2> torque_vel_jac, torque_acc_jac, torque_jerk_jac;
  double torque = uni_model_->eval_torque(vel, acc, jerk, (jacobians == nullptr) ? nullptr : &torque_vel_jac, 
    (jacobians == nullptr) ? nullptr : &torque_acc_jac, (jacobians == nullptr) ? nullptr : &torque_jerk_jac);
  
  Eigen::Matrix<double, 1, 2> force_vel_jac, force_acc_jac;
  double force = uni_model_->eval_force(vel, acc, (jacobians == nullptr) ? nullptr : &force_vel_jac, 
    (jacobians == nullptr) ? nullptr : &force_acc_jac);

  r = sqrt_W_ * ((Eigen::Vector2d() << force, torque).finished() - z_ft_);

  if(jacobians != nullptr)
  {
    for(int i = 0; i < spline_->get_order(); ++i)
    {
      if(jacobians[i] != nullptr)
      {
        Eigen::Matrix<double, 2, 2> dz_dp(Eigen::Matrix<double, 2, 2>::Zero());
        dz_dp.row(0) = force_vel_jac * spl_d1_jacs[i] + force_acc_jac * spl_d2_jacs[i];
        dz_dp.row(1) = torque_vel_jac * spl_d1_jacs[i] + torque_acc_jac * spl_d2_jacs[i] + torque_jerk_jac * spl_d3_jacs[i];
        Eigen::Map<Eigen::Matrix<double, 2, 2, Eigen::RowMajor>> J(jacobians[i]);
        J = sqrt_W_ * dz_dp;
      }
    }
  }

  return true;
}

} // namespace diff_flat