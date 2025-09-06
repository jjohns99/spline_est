#include "diff_flat/residuals/aruco_pose_residual_2wr.h"

namespace diff_flat
{

ArucoPoseResidual2WR::ArucoPoseResidual2WR(lie_groups::SE3d const& z_pose, lie_groups::SE3d const& T_i_l, int pre_eval_id, 
  Matrix6d sqrt_W, std::shared_ptr<SplineT> spl, std::shared_ptr<ModelT> robot_model, bool est_ext, lie_groups::SE3d* T_c_w) :
  z_pose_{z_pose}, T_i_l_{T_i_l}, pre_eval_id_{pre_eval_id}, sqrt_W_{sqrt_W}, spline_{spl}, robot_model_{robot_model},
  est_ext_{est_ext}
{
  set_num_residuals(6);
  std::vector<int32_t> param_block_sizes;
  for(int i = 0; i < spline_->get_order(); ++i) param_block_sizes.push_back(2);

  if(est_ext_) param_block_sizes.push_back(7); // tx from camera to wheel frame
  else
  {
    assert(T_c_w != nullptr);
    T_c_w_precalib_ = *T_c_w;
  }

  *mutable_parameter_block_sizes() = param_block_sizes;
}

bool ArucoPoseResidual2WR::Evaluate(double const* const* parameters, double* residuals, double** jacobians) const
{
  Eigen::Map<Vector6d> r(residuals);

  lie_groups::SE3d T_c_w;
  if(est_ext_) T_c_w = lie_groups::SE3d(Eigen::Map<const Eigen::Quaterniond>(parameters[spline_->get_order()] + 3),
                                         Eigen::Map<const Eigen::Vector3d>(parameters[spline_->get_order()]));
  else T_c_w = T_c_w_precalib_;

  // the evaluation callback precomputes jacobians to avoid calling spline->get_jac() for every residual
  Eigen::Vector2d p, v;
  std::vector<Eigen::Matrix2d> spl_d0_jacs, spl_d1_jacs;
  spline_->get_pre_eval(pre_eval_id_, &p, &v, nullptr, (jacobians == nullptr) ? nullptr : &spl_d0_jacs,
    (jacobians == nullptr) ? nullptr : &spl_d1_jacs);

  // TODO: pre evaluate this
  Eigen::Matrix<double, 3, 2> T_pos_jac, T_vel_jac;
  lie_groups::SE2d T_w_i_2 = robot_model_->eval_pose(p, v, (jacobians == nullptr) ? nullptr : &T_pos_jac,
    (jacobians == nullptr) ? nullptr : &T_vel_jac);

  // T_w_i_2 is in SE(2), need to embed into SE(3) and determine new jacobians
  lie_groups::SO3d R_w_i = lie_groups::SO3d(0.0, 0.0, T_w_i_2.rotation().Log()(0));
  lie_groups::SE3d T_w_i = lie_groups::SE3d(R_w_i, (Eigen::Vector3d() << T_w_i_2.translation(), robot_model_->get_params().rad).finished());

  // use right invariant error so that noise ends up in camera frame
  lie_groups::SE3d T_l_c = (T_i_l_ * T_w_i * T_c_w).inverse();
  Vector6d err = (T_l_c * z_pose_.inverse()).Log();
  r = sqrt_W_ * err;
  
  if(jacobians != nullptr)
  {
    Matrix6d dr_dTlc = lie_groups::SE3d::Jl_inv(err);
    Matrix6d dr_dTwi = -dr_dTlc * (T_w_i * T_c_w).inverse().Ad();
    for(int i = 0; i < spline_->get_order(); ++i)
    {
      if(jacobians[i] != nullptr)
      {
        Eigen::Matrix<double, 3, 2> dTwi2_dP = T_pos_jac * spl_d0_jacs[i] + T_vel_jac * spl_d1_jacs[i];
        Eigen::Matrix<double, 6, 2> dTwi_dP{Eigen::Matrix<double, 6, 2>::Zero()};
        dTwi_dP.block<2,2>(0,0) = dTwi2_dP.block<2,2>(0,0);
        dTwi_dP.block<1,2>(5,0) = dTwi2_dP.block<1,2>(2,0);

        Eigen::Matrix<double, 6, 2> dr_dP = dr_dTwi * dTwi_dP; // TODO: get rid of zero multiplies here
        Eigen::Map<Eigen::Matrix<double, 6, 2, Eigen::RowMajor>> J(jacobians[i]);
        J = sqrt_W_ * dr_dP;
      }
    }

    if(est_ext_)
    {
      if(jacobians[spline_->get_order()] != nullptr)
      {
        Eigen::Map<Eigen::Matrix<double, 6, 7, Eigen::RowMajor>> J_T_c_w(jacobians[spline_->get_order()]);
        J_T_c_w.block<6,6>(0,0) = -sqrt_W_ * dr_dTlc * T_c_w.inverse().Ad();
        J_T_c_w.col(6).setZero();
      }
    }
  }

  return true;
}

} // namespace diff_flat