#pragma once

#include <vector>
#include <memory>
#include <ceres/ceres.h>

#include "spline/rn_spline.hpp"

namespace diff_flat
{

class SE2DFSplinePoseEvalCallback : public ceres::EvaluationCallback
{
private:
  using SplineT = spline::RnSpline<Eigen::Map<Eigen::Vector2d>, 2>;

public:
  SE2DFSplinePoseEvalCallback(std::vector<double> t_pre_eval, std::shared_ptr<SplineT> spl);

  void PrepareForEvaluation(bool evaluate_jacobians, bool new_evaluation_point) override;

private:
  std::vector<double> t_pre_eval_;
  std::shared_ptr<SplineT> spline_;
};

} // namespace diff_flat