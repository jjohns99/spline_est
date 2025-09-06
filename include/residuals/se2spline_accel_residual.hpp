#pragma once

#include <vector>
#include <memory>
#include <Eigen/Dense>
#include <ceres/ceres.h>

template <typename SplineT>
class SE2SplineAccelResidual : public ceres::CostFunction
{
public:
  SE2SplineAccelResidual(Eigen::Vector2d z_accel, double t, Eigen::Matrix2d sqrt_W, std::shared_ptr<SplineT> spl) : 
      spline_{spl}, z_accel_{z_accel}, t_{t}, sqrt_W_{sqrt_W}
  {
    set_num_residuals(2);
    std::vector<int32_t> param_block_sizes;
    for(int i = 0; i < spline_->get_order(); ++i) param_block_sizes.push_back(3);
    *mutable_parameter_block_sizes() = param_block_sizes;
  }

  virtual bool Evaluate(double const* const* parameters, double* residuals, double** jacobians) const override
  {
    // we don't need to use parameters because the spline control points point to the same memory
    Eigen::Map<Eigen::Vector2d> r(residuals);

    Eigen::Vector3d a;
    std::vector<Eigen::Matrix3d> spl_d2_jacs;
    spline_->eval(t_, nullptr, nullptr, &a, nullptr, nullptr, (jacobians == nullptr) ? nullptr : &spl_d2_jacs);

    Eigen::Vector2d acc = -a.head<2>(); // negative because v is the left time derivative of T_i^b
    r = sqrt_W_ * (acc - z_accel_);

    if(jacobians != nullptr)
    {
      for(int i = 0; i < spline_->get_order(); ++i)
      {
        if(jacobians[i] != nullptr)
        {
          Eigen::Map<Eigen::Matrix<double, 2, 3, Eigen::RowMajor>> J(jacobians[i]);
          J = -sqrt_W_ * spl_d2_jacs[i].block<2,3>(0,0);
        }
      }
    }

    return true;
  }

private:
  std::shared_ptr<SplineT> spline_;
  Eigen::Vector2d z_accel_;
  double t_;
  Eigen::Matrix2d sqrt_W_;
};