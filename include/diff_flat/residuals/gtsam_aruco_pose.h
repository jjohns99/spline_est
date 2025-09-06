#pragma once

#include <gtsam/geometry/Pose3.h>
#include <gtsam/nonlinear/NonlinearFactor.h>
#include <Eigen/Dense>

#include "lie_groups/se3.hpp"

namespace diff_flat
{

class GtsamArucoPose : public gtsam::NoiseModelFactor1<gtsam::Pose3>
{
private:
  using Vector6d = Eigen::Matrix<double, 6, 1>;
  using Matrix6d = Eigen::Matrix<double, 6, 6>;

public:
  GtsamArucoPose(gtsam::Key key, lie_groups::SE3d const& T_i_l, lie_groups::SE3d const& T_c_b, lie_groups::SE3d const& z_pose, const gtsam::SharedNoiseModel& model);

  gtsam::Vector evaluateError(const gtsam::Pose3& T_i_b_gtsam, boost::optional<gtsam::Matrix&> H = boost::none) const;

private:
  const lie_groups::SE3d z_pose_;
  const lie_groups::SE3d T_i_l_;
  const lie_groups::SE3d T_c_b_;
};

} // namespace diff_flat