#pragma once

#include <ceres/ceres.h>

class DummyCallback : public ceres::EvaluationCallback
{
public:
  DummyCallback();

  void PrepareForEvaluation(bool evaluate_jacobians, bool new_evaluation_point) override;
};