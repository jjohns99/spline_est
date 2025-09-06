#include "vision/camera_projection_residual.h"

namespace vision
{

CameraProjectionResidual::CameraProjectionResidual(Eigen::Vector2d z, Eigen::Matrix<double, 2, 3> K, Eigen::Vector3d p, Eigen::Matrix2d sqrt_W) :
  z_{z}, K_{K}, p_{p}, sqrt_W_{sqrt_W}
{}

bool CameraProjectionResidual::Evaluate(double const* const* parameters, double* residuals, double** jacobians) const
{
  lie_groups::SE3d T = lie_groups::SE3d(Eigen::Map<const Eigen::Quaterniond>(parameters[0] + 3),
                                         Eigen::Map<const Eigen::Vector3d>(parameters[0]));

  Eigen::Map<Eigen::Vector2d> r(residuals);

  Eigen::Vector3d p_proj = T * p_;

  Eigen::Vector2d z_hat = K_ * (p_proj / p_proj(2));
  r = sqrt_W_ * (z_hat - z_);

  if(jacobians != nullptr)
  {
    Eigen::Map<Eigen::Matrix<double, 2, 7, Eigen::RowMajor>> J(jacobians[0]);
    J.setZero();
    Eigen::Matrix<double, 3, 3> dpi_dp;
    dpi_dp << 1.0/p_proj(2), 0.0, -p_proj(0)/std::pow(p_proj(2), 2.0),
              0.0, 1.0/p_proj(2), -p_proj(1)/std::pow(p_proj(2), 2.0),
              0.0, 0.0, 0.0;
    J.block<2,6>(0,0) = sqrt_W_ * K_ * dpi_dp * 
          (Eigen::Matrix<double, 3, 6>() << Eigen::Matrix3d::Identity(), -lie_groups::SO3d::hat(p_proj)).finished();
  }

  return true;
}

} // namespace vision