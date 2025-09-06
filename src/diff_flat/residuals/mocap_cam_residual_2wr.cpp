#include "diff_flat/residuals/mocap_cam_residual_2wr.h"

namespace diff_flat
{

MocapCamResidual::MocapCamResidual(lie_groups::SE3d z_mocap, double t, lie_groups::SE3d T_c_w, std::shared_ptr<SplineT> spl, std::shared_ptr<ModelT> robot_model) :
  z_mocap_{z_mocap}, t_{t}, spline_{spl}, T_c_w_{T_c_w}, robot_model_{robot_model}
{}

bool MocapCamResidual::Evaluate(double const* const* parameters, double* residuals, double** jacobians) const
{
  Eigen::Map<Vector6d> r(residuals);
  lie_groups::Map<const lie_groups::SE3d> T_c_m(parameters[0]);
  double time_offset = parameters[1][0];
  
  Eigen::Vector2d p, v, a;
  spline_->eval(t_ + time_offset, &p, &v, (jacobians == nullptr) ? nullptr : &a);
  lie_groups::SE2d T_w_i_2 = robot_model_->eval_pose(p, v);

  // T_w_i_2 is in SE(2), need to embed into SE(3) and determine new jacobians
  lie_groups::SO3d R_w_i = lie_groups::SO3d(0.0, 0.0, T_w_i_2.rotation().Log()(0));
  lie_groups::SE3d T_w_i = lie_groups::SE3d(R_w_i, (Eigen::Vector3d() << T_w_i_2.translation(), robot_model_->get_params().rad).finished());

  r = (T_c_m * T_c_w_.inverse() * T_w_i.inverse() * z_mocap_.inverse()).Log();

  if(jacobians != nullptr)
  {
    Matrix6d dz_dTcm = lie_groups::SE3d::Jl_inv(r);
    if(jacobians[0] != nullptr)
    {
      Eigen::Map<Eigen::Matrix<double, 6, 7, Eigen::RowMajor>> J_pose(jacobians[0]);
      J_pose.setZero();
      J_pose.block<6,6>(0,0) = dz_dTcm;
    }

    if(jacobians[1] != nullptr)
    {

      Vector6d vel = Vector6d::Zero();
      vel(0) = -robot_model_->eval_vel(v);
      vel(5) = -robot_model_->eval_ang_vel(v, a);

      Eigen::Map<Vector6d> J_time(jacobians[1]);
      J_time = dz_dTcm * (T_c_m * T_c_w_.inverse()).Ad() * vel;
    }
  }

  return true;
}

}