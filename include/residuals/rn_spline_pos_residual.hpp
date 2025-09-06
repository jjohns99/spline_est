#pragma once

#include <vector>
#include <memory>
#include <Eigen/Dense>
#include <ceres/ceres.h>

#include "spline/rn_spline.hpp"

template <int N>
class RnSplinePosResidual : public ceres::CostFunction
{
private:
  using SplineT = spline::RnSpline<Eigen::Map<Eigen::Matrix<double, N, 1>>, N>;
  using VectorNd = Eigen::Matrix<double, N, 1>;
  using MatrixNd = Eigen::Matrix<double, N, N>;

public:
  RnSplinePosResidual(VectorNd z_pos, double t, std::shared_ptr<SplineT> spl, MatrixNd sqrt_W) : 
      spline_{spl}, z_pos_{z_pos}, t_{t}, sqrt_W_{sqrt_W}
  {
    set_num_residuals(N);
    std::vector<int32_t> param_block_sizes;
    for(int i = 0; i < spline_->get_order(); ++i) param_block_sizes.push_back(N);
    *mutable_parameter_block_sizes() = param_block_sizes;
  }

  virtual bool Evaluate(double const* const* parameters, double* residuals, double** jacobians) const override
  {
    Eigen::Map<VectorNd> r(residuals);

    VectorNd p;
    std::vector<MatrixNd> spl_d0_jacs;
    spline_->eval(t_, &p, nullptr, nullptr, (jacobians == nullptr) ? nullptr : &spl_d0_jacs);
    
    r = sqrt_W_ * (p - z_pos_);

    if(jacobians != nullptr)
    {
      for(int i = 0; i < spline_->get_order(); ++i)
      {
        if(jacobians[i] != nullptr)
        {
          Eigen::Map<Eigen::Matrix<double, N, N, Eigen::RowMajor>> J(jacobians[i]);
          J = sqrt_W_ * spl_d0_jacs[i];
        }
      }
    }

    return true;
  }

private:
  std::shared_ptr<SplineT> spline_;
  const VectorNd z_pos_;
  double t_;
  const MatrixNd sqrt_W_;
};