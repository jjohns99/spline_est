#pragma once

#include <vector>
#include <memory>
#include <Eigen/Dense>
#include <ceres/ceres.h>

#include "spline/rn_spline.hpp"
#include "diff_flat/models/unicycle_diff_flat.h"

namespace diff_flat
{

//this residual class combines gyro and accel measurements to speed up solver
//uses differentially flat unicycle model to compute states
class SE2DFSplineImuResidual : public ceres::CostFunction
{
private:
  using SplineT = spline::RnSpline<Eigen::Map<Eigen::Vector2d>, 2>;
  using UniModelT = diff_flat::UnicycleDiffFlat;
  using GyroBiasSplineT = spline::RnSpline<Eigen::Map<Eigen::Matrix<double, 1, 1>>, 1>;
  using AccelBiasSplineT = SplineT;

public:
  SE2DFSplineImuResidual(Eigen::Vector3d z_imu, double t, Eigen::Matrix3d sqrt_W, std::shared_ptr<SplineT> spl,
    std::shared_ptr<UniModelT> uni_model, bool est_bias = false,
    std::shared_ptr<GyroBiasSplineT> gb_spl = nullptr, std::shared_ptr<AccelBiasSplineT> ab_spl = nullptr);

  virtual bool Evaluate(double const* const* parameters, double* residuals, double** jacobians) const override;

protected:
  std::shared_ptr<SplineT> spline_;
  std::shared_ptr<UniModelT> uni_model_;
  Eigen::Vector3d z_imu_;
  double t_;
  Eigen::Matrix3d sqrt_W_;

  bool est_bias_;
  bool use_bias_spline_;
  std::shared_ptr<GyroBiasSplineT> gyro_bias_spline_;
  std::shared_ptr<AccelBiasSplineT> accel_bias_spline_;
};

} // namespace diff_flat