#pragma once

#include <vector>
#include <memory>
#include <ceres/ceres.h>

template <typename SplineT>
class SplinePoseEvalCallback : public ceres::EvaluationCallback
{
public:
  SplinePoseEvalCallback(std::vector<double> t_pre_eval, std::shared_ptr<SplineT> spl) :
    t_pre_eval_{t_pre_eval}, spline_{spl}
  {}

  void PrepareForEvaluation(bool evaluate_jacobians, bool new_evaluation_point) override
  {
    // if(new_evaluation_point)
    // {
    if(evaluate_jacobians)
      spline_->pre_eval(t_pre_eval_, true, false, false, true, false, false);
    else
      spline_->pre_eval(t_pre_eval_, true, false, false, false, false, false);
    // } 
  }

private:
  std::vector<double> t_pre_eval_;
  std::shared_ptr<SplineT> spline_;
};