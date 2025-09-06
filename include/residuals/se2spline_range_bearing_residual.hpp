#pragma once

#include <vector>
#include <memory>
#include <iostream>
#include <Eigen/Dense>
#include <ceres/ceres.h>

#include "lie_groups/so2.hpp"
#include "lie_groups/se2.hpp"
#include "spline/sonxrn_spline.hpp"

template <typename SplineT>
class SE2SplineRangeBearingResidualBase : public ceres::CostFunction
{
public:
  SE2SplineRangeBearingResidualBase(Eigen::Vector2d z_rb, Eigen::Vector2d b_l_i, int pre_eval_id, Eigen::Matrix<double, 2, 2> sqrt_W, std::shared_ptr<SplineT> spl) : 
      spline_{spl}, z_rb_{z_rb}, b_l_i_{b_l_i}, pre_eval_id_{pre_eval_id}, sqrt_W_{sqrt_W}
  {
    set_num_residuals(2);
    std::vector<int32_t> param_block_sizes;
    for(int i = 0; i < spline_->get_order(); ++i) param_block_sizes.push_back(3);
    *mutable_parameter_block_sizes() = param_block_sizes;
  }

protected:
  std::shared_ptr<SplineT> spline_;
  Eigen::Vector2d z_rb_;
  Eigen::Vector2d b_l_i_;
  int pre_eval_id_;
  Eigen::Matrix2d sqrt_W_;
};

template <typename SplineT>
class SE2SplineRangeBearingResidual : public SE2SplineRangeBearingResidualBase<SplineT>
{
public:
  SE2SplineRangeBearingResidual(Eigen::Vector2d z_rb, Eigen::Vector2d b_l_i, int pre_eval_id, Eigen::Matrix<double, 2, 2> sqrt_W, std::shared_ptr<SplineT> spl) : 
      SE2SplineRangeBearingResidualBase<SplineT>{z_rb, b_l_i, pre_eval_id, sqrt_W, spl}
  {}

  virtual bool Evaluate(double const* const* parameters, double* residuals, double** jacobians) const override
  {
    // we don't need to use parameters because the spline control points point to the same memory

    // the evaluation callback precomputes jacobians to avoid calling spline->get_jac() for every residual
    typename SplineT::NonmapT T_i_b;
    std::vector<Eigen::Matrix3d> spl_jacs;
    this->spline_->get_pre_eval(this->pre_eval_id_, &T_i_b, nullptr, nullptr, (jacobians == nullptr) ? nullptr : &spl_jacs);

    Eigen::Vector2d b_l_b = T_i_b * this->b_l_i_;
    Eigen::Vector2d z_hat;
    z_hat << b_l_b.norm(), std::atan2(b_l_b(1), b_l_b(0));

    Eigen::Map<Eigen::Vector2d> r(residuals);
    r = this->sqrt_W_ * (z_hat - this->z_rb_);

    if(jacobians != nullptr)
    {
      Eigen::Matrix<double, 2, 3> db_dT;
      db_dT.block<2, 2>(0,0).setIdentity();
      db_dT.col(2) = lie_groups::SO2d::hat(Eigen::Matrix<double, 1, 1>::Identity()) * b_l_b;

      Eigen::Matrix<double, 2, 2> dz_db;
      dz_db.row(0) = (1.0 / z_hat(0)) * b_l_b.transpose();
      dz_db.row(1) = (1.0 / (1.0 + std::pow(b_l_b(1) / b_l_b(0), 2))) * 
          (Eigen::Vector2d() << -b_l_b(1)/std::pow(b_l_b(0), 2), 1.0/b_l_b(0)).finished().transpose();
      Eigen::Matrix<double, 2, 3> dz_dT = this->sqrt_W_ * dz_db * db_dT;

      for(int i = 0; i < this->spline_->get_order(); ++i)
      {
        if(jacobians[i] != nullptr)
        {
          Eigen::Map<Eigen::Matrix<double, 2, 3, Eigen::RowMajor>> J(jacobians[i]);
          J = dz_dT * spl_jacs[i];
        }
      }
    }

    return true;
  }
};


// Need explicit specialization for SO2xR2 type
template <typename G>
class SE2SplineRangeBearingResidual<spline::SOnxRnSpline<G>> : public SE2SplineRangeBearingResidualBase<spline::SOnxRnSpline<G>>
{
public:
  SE2SplineRangeBearingResidual(Eigen::Vector2d z_rb, Eigen::Vector2d b_l_i, int pre_eval_id, Eigen::Matrix<double, 2, 2> sqrt_W, std::shared_ptr<spline::SOnxRnSpline<G>> spl) : 
      SE2SplineRangeBearingResidualBase<spline::SOnxRnSpline<G>>{z_rb, b_l_i, pre_eval_id, sqrt_W, spl}
  {}

  virtual bool Evaluate(double const* const* parameters, double* residuals, double** jacobians) const override
  {
    // we don't need to use parameters because the spline control points point to the same memory

    // the evaluation callback precomputes jacobians to avoid calling spline->get_jac() for every residual
    typename G::NonmapT R_i_bxp;
    std::vector<Eigen::Matrix3d> spl_jacs;
    this->spline_->get_pre_eval(this->pre_eval_id_, &R_i_bxp, nullptr, nullptr, (jacobians == nullptr) ? nullptr : &spl_jacs);
    lie_groups::SO2d R_i_b = R_i_bxp.rotation();
    Eigen::Vector2d p = R_i_bxp.translation(); // the is the position in the inertial frame

    Eigen::Vector2d b_l_b = R_i_b * (this->b_l_i_ - p);
    Eigen::Vector2d z_hat;
    z_hat << b_l_b.norm(), std::atan2(b_l_b(1), b_l_b(0));

    Eigen::Map<Eigen::Vector2d> r(residuals);
    r = this->sqrt_W_ * (z_hat - this->z_rb_);

    if(jacobians != nullptr)
    {
      Eigen::Vector2d db_dR = lie_groups::SO2d::hat(Eigen::Matrix<double, 1, 1>::Identity()) * b_l_b;
      Eigen::Matrix2d db_dp = -R_i_b.matrix();

      Eigen::Matrix<double, 2, 2> dz_db;
      dz_db.row(0) = (1.0 / z_hat(0)) * b_l_b.transpose();
      dz_db.row(1) = (1.0 / (1.0 + std::pow(b_l_b(1) / b_l_b(0), 2))) * 
          (Eigen::Vector2d() << -b_l_b(1)/std::pow(b_l_b(0), 2), 1.0/b_l_b(0)).finished().transpose();
      Eigen::Matrix<double, 2, 2> dzw_db = this->sqrt_W_ * dz_db;

      for(int i = 0; i < this->spline_->get_order(); ++i)
      {
        if(jacobians[i] != nullptr)
        {
          Eigen::Matrix<double, 2, 3> db_dT = Eigen::Matrix<double, 2, 3>::Zero();
          db_dT.block<2,2>(0,0) = db_dp * spl_jacs[i].block<2,2>(0,0);
          db_dT.block<2,1>(0,2) = db_dR * spl_jacs[i](2,2);
          Eigen::Map<Eigen::Matrix<double, 2, 3, Eigen::RowMajor>> J(jacobians[i]);
          J = dzw_db * db_dT;
        }
      }
    }

    return true;
  }
};