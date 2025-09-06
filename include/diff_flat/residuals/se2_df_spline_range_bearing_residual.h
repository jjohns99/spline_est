#pragma once

#include <vector>
#include <memory>
#include <Eigen/Dense>
#include <ceres/ceres.h>

#include "lie_groups/so2.hpp"
#include "lie_groups/se2.hpp"
#include "spline/rn_spline.hpp"
#include "diff_flat/models/unicycle_diff_flat.h"

namespace diff_flat
{

class SE2DFSplineRangeBearingResidual : public ceres::CostFunction
{
private:
  using SplineT = spline::RnSpline<Eigen::Map<Eigen::Vector2d>, 2>;
  using UniModelT = diff_flat::UnicycleDiffFlat;
public:
  SE2DFSplineRangeBearingResidual(Eigen::Vector2d z_rb, Eigen::Vector2d b_l_i, int pre_eval_id, Eigen::Matrix<double, 2, 2> sqrt_W, 
    std::shared_ptr<SplineT> spl, std::shared_ptr<UniModelT> uni_model);

  virtual bool Evaluate(double const* const* parameters, double* residuals, double** jacobians) const override;

private:
  std::shared_ptr<SplineT> spline_;
  std::shared_ptr<UniModelT> uni_model_;
  Eigen::Vector2d z_rb_;
  Eigen::Vector2d b_l_i_;
  int pre_eval_id_;
  Eigen::Matrix2d sqrt_W_;
};

} // namespace diff_flat