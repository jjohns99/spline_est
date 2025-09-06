#pragma once

#include <vector>
#include <memory>
#include <Eigen/Dense>
#include <ceres/ceres.h>

template <typename SplineT>
class SE2SplineGyroResidual : public ceres::CostFunction
{
public:
  SE2SplineGyroResidual(double z_gyro, double t, double sqrt_W, std::shared_ptr<SplineT> spl) : 
      spline_{spl}, z_gyro_{z_gyro}, t_{t}, sqrt_W_{sqrt_W}
  {
    set_num_residuals(1);
    std::vector<int32_t> param_block_sizes;
    for(int i = 0; i < spline_->get_order(); ++i) param_block_sizes.push_back(3);
    *mutable_parameter_block_sizes() = param_block_sizes;
  }

  virtual bool Evaluate(double const* const* parameters, double* residuals, double** jacobians) const override
  {
    // we don't need to use parameters because the spline control points point to the same memory

    Eigen::Vector3d v;
    std::vector<Eigen::Matrix3d> spl_d1_jacs;
    spline_->eval(t_, nullptr, &v, nullptr, nullptr, (jacobians == nullptr) ? nullptr : &spl_d1_jacs);

    if(v.hasNaN()) std::cout << "NaN!! " << v << std::endl;

    double om = -v(2); // negative because v is the left time derivative of T_i^b
    *residuals = sqrt_W_ * (om - z_gyro_);

    if(jacobians != nullptr)
    {
      for(int i = 0; i < spline_->get_order(); ++i)
      {
        if(jacobians[i] != nullptr)
        {
          Eigen::Map<Eigen::Matrix<double, 1, 3, Eigen::RowMajor>> J(jacobians[i]);
          J = -sqrt_W_ * spl_d1_jacs[i].row(2);
        }
      }
    }

    return true;
  }

private:
  std::shared_ptr<SplineT> spline_;
  double z_gyro_;
  double t_;
  double sqrt_W_;
};