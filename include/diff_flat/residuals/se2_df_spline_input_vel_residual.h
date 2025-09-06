#pragma once

#include <vector>
#include <memory>
#include <Eigen/Dense>
#include <ceres/ceres.h>

#include "spline/rn_spline.hpp"
#include "diff_flat/models/unicycle_diff_flat.h"

namespace diff_flat
{

// similar to SE2DFSplineInputResidual, but inputs are (vel, ang_vel) rather than (force, torque)
// this is better suited for modeling differential drive robots
class SE2DFSplineInputVelResidual : public ceres::CostFunction
{
private:
  using SplineT = spline::RnSpline<Eigen::Map<Eigen::Vector2d>, 2>;
  using UniModelT = diff_flat::UnicycleDiffFlat;
public:
  SE2DFSplineInputVelResidual(Eigen::Vector2d z_vom, double t, Eigen::Matrix<double, 2, 2> sqrt_W, 
    std::shared_ptr<SplineT> spl, std::shared_ptr<UniModelT> uni_model);

  virtual bool Evaluate(double const* const* parameters, double* residuals, double** jacobians) const override;

private:
  std::shared_ptr<SplineT> spline_;
  std::shared_ptr<UniModelT> uni_model_;
  Eigen::Vector2d z_vom_;
  double t_;
  Eigen::Matrix2d sqrt_W_;
};

} // namespace diff_flat