#include "diff_flat/residuals/gtsam_aruco_pose.h"

namespace diff_flat
{

GtsamArucoPose::GtsamArucoPose(gtsam::Key key, lie_groups::SE3d const& T_i_l, lie_groups::SE3d const& T_c_b, lie_groups::SE3d const& z_pose, const gtsam::SharedNoiseModel& model) :
  gtsam::NoiseModelFactor1<gtsam::Pose3>(model, key), T_i_l_{T_i_l}, T_c_b_{T_c_b}, z_pose_{z_pose}
{}

gtsam::Vector GtsamArucoPose::evaluateError(const gtsam::Pose3& T_i_b_gtsam, boost::optional<gtsam::Matrix&> H) const
{
  lie_groups::SE3d T_i_b = lie_groups::SE3d(T_i_b_gtsam.matrix());
  lie_groups::SE3d T_l_c = (T_i_l_ * T_i_b.inverse() * T_c_b_).inverse();

  Vector6d r = (T_l_c * z_pose_.inverse()).Log();
  
  // gtsam uses [r, t].transpose() instead of [t, r].transpose(). Need to flip
  Vector6d r_flip = (Vector6d() << r.tail<3>(), r.head<3>()).finished();

  // gtsam uses right jacobians
  if(H) 
  {
    Matrix6d jac = lie_groups::SE3d::Jr_inv(r) * (z_pose_ * T_i_l_).Ad();
    (*H) = (Matrix6d() << jac.block<3,3>(3,3), jac.block<3,3>(3,0), 
                          jac.block<3,3>(0,3), jac.block<3,3>(0,0)).finished();
  }

  return r_flip;
}

} // namespace diff_flat