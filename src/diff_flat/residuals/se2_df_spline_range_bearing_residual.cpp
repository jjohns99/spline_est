#include "diff_flat/residuals/se2_df_spline_range_bearing_residual.h"

namespace diff_flat
{

SE2DFSplineRangeBearingResidual::SE2DFSplineRangeBearingResidual(Eigen::Vector2d z_rb, Eigen::Vector2d b_l_i, int pre_eval_id, Eigen::Matrix<double, 2, 2> sqrt_W, 
      std::shared_ptr<SplineT> spl, std::shared_ptr<UniModelT> uni_model) : 
    spline_{spl}, uni_model_{uni_model}, z_rb_{z_rb}, b_l_i_{b_l_i}, pre_eval_id_{pre_eval_id}, sqrt_W_{sqrt_W}
{
  set_num_residuals(2);
  std::vector<int32_t> param_block_sizes;
  for(int i = 0; i < spline_->get_order(); ++i) param_block_sizes.push_back(2);
  *mutable_parameter_block_sizes() = param_block_sizes;
}

bool SE2DFSplineRangeBearingResidual::Evaluate(double const* const* parameters, double* residuals, double** jacobians) const
{
  // we don't need to use parameters because the spline control points point to the same memory

  // the evaluation callback precomputes jacobians to avoid calling spline->get_jac() for every residual
  Eigen::Vector2d p, v;
  std::vector<Eigen::Matrix2d> spl_d0_jacs, spl_d1_jacs;
  spline_->get_pre_eval(pre_eval_id_, &p, &v, nullptr, (jacobians == nullptr) ? nullptr : &spl_d0_jacs,
    (jacobians == nullptr) ? nullptr : &spl_d1_jacs);

  //TODO: pre evaluate this
  Eigen::Matrix<double, 3, 2> T_pos_jac, T_vel_jac;
  lie_groups::SE2d T_b_i = uni_model_->eval_pose(p, v, (jacobians == nullptr) ? nullptr : &T_pos_jac,
    (jacobians == nullptr) ? nullptr : &T_vel_jac);

  Eigen::Vector2d b_l_b = T_b_i.inverse() * b_l_i_;
  Eigen::Vector2d z_hat;
  z_hat << b_l_b.norm(), std::atan2(b_l_b(1), b_l_b(0));

  Eigen::Map<Eigen::Vector2d> r(residuals);
  r = sqrt_W_ * (z_hat - z_rb_);

  if(jacobians != nullptr)
  {
    Eigen::Matrix<double, 2, 3> db_dT;
    db_dT.block<2, 2>(0,0).setIdentity();
    db_dT.col(2) = lie_groups::SO2d::hat(Eigen::Matrix<double, 1, 1>::Identity()) * b_l_b;

    Eigen::Matrix<double, 2, 2> dz_db;
    dz_db.row(0) = (1.0 / z_hat(0)) * b_l_b.transpose();
    dz_db.row(1) = (1.0 / (1.0 + std::pow(b_l_b(1) / b_l_b(0), 2))) * 
        (Eigen::Vector2d() << -b_l_b(1)/std::pow(b_l_b(0), 2), 1.0/b_l_b(0)).finished().transpose();
    Eigen::Matrix<double, 2, 3> dz_dT = sqrt_W_ * dz_db * db_dT * (-T_b_i.inverse().Ad());

    for(int i = 0; i < spline_->get_order(); ++i)
    {
      if(jacobians[i] != nullptr)
      {
        Eigen::Map<Eigen::Matrix<double, 2, 2, Eigen::RowMajor>> J(jacobians[i]);
        J = dz_dT * (T_pos_jac * spl_d0_jacs[i] + T_vel_jac * spl_d1_jacs[i]);
      }
    }
  }

  return true;
}

} // namespace diff_flat