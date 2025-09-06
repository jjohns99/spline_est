#include "diff_flat/residuals/se2_df_spline_input_vel_residual.h"

namespace diff_flat
{

SE2DFSplineInputVelResidual::SE2DFSplineInputVelResidual(Eigen::Vector2d z_vom, double t, Eigen::Matrix<double, 2, 2> sqrt_W, 
      std::shared_ptr<SplineT> spl, std::shared_ptr<UniModelT> uni_model) : 
    spline_{spl}, uni_model_{uni_model}, z_vom_{z_vom}, t_{t}, sqrt_W_{sqrt_W}
{
  set_num_residuals(2);
  std::vector<int32_t> param_block_sizes;
  for(int i = 0; i < spline_->get_order(); ++i) param_block_sizes.push_back(2);
  *mutable_parameter_block_sizes() = param_block_sizes;
}

bool SE2DFSplineInputVelResidual::Evaluate(double const* const* parameters, double* residuals, double** jacobians) const
{
  // we don't need to use parameters because the spline control points point to the same memory
  Eigen::Map<Eigen::Vector2d> r(residuals);

  Eigen::Vector2d vel, acc;
  std::vector<Eigen::Matrix2d> spl_d1_jacs, spl_d2_jacs;
  spline_->eval(t_, nullptr, &vel, &acc, nullptr, (jacobians == nullptr) ? nullptr : &spl_d1_jacs, 
    (jacobians == nullptr) ? nullptr : &spl_d2_jacs);

  Eigen::Matrix<double, 1, 2> vel_vel_jac;
  double v = uni_model_->eval_vel(vel, (jacobians == nullptr) ? nullptr : &vel_vel_jac);
  
  Eigen::Matrix<double, 1, 2> om_vel_jac, om_acc_jac;
  double omega = uni_model_->eval_force(vel, acc, (jacobians == nullptr) ? nullptr : &om_vel_jac, 
    (jacobians == nullptr) ? nullptr : &om_acc_jac);

  r = sqrt_W_ * ((Eigen::Vector2d() << v, omega).finished() - z_vom_);

  if(jacobians != nullptr)
  {
    for(int i = 0; i < spline_->get_order(); ++i)
    {
      if(jacobians[i] != nullptr)
      {
        Eigen::Matrix<double, 2, 2> dz_dp(Eigen::Matrix<double, 2, 2>::Zero());
        dz_dp.row(0) = vel_vel_jac * spl_d1_jacs[i];
        dz_dp.row(1) = om_vel_jac * spl_d1_jacs[i] + om_acc_jac * spl_d2_jacs[i];
        Eigen::Map<Eigen::Matrix<double, 2, 2, Eigen::RowMajor>> J(jacobians[i]);
        J = sqrt_W_ * dz_dp;
      }
    }
  }

  return true;
}

} // namespace diff_flat