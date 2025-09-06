#pragma once

#include <vector>
#include <memory>
#include <Eigen/Dense>
#include <ceres/ceres.h>

#include "lie_groups/se2.hpp"
#include "lie_groups/so3.hpp"
#include "lie_groups/se3.hpp"
#include "lie_groups/sonxrn.hpp"
#include "spline/sonxrn_spline.hpp"

namespace diff_flat
{

template <typename SplineT>
class ArucoPoseResidual2WRSE2Base : public ceres::CostFunction
{
private:
  using Matrix6d = Eigen::Matrix<double, 6, 6>;

public:
  ArucoPoseResidual2WRSE2Base(lie_groups::SE3d const& z_pose, lie_groups::SE3d const& T_i_l, int pre_eval_id, 
    Matrix6d sqrt_W, std::shared_ptr<SplineT> spl, lie_groups::SE3d& T_c_w) :
    z_pose_{z_pose}, T_i_l_{T_i_l}, pre_eval_id_{pre_eval_id}, sqrt_W_{sqrt_W}, spline_{spl}, T_c_w_{T_c_w}
  {
    set_num_residuals(6);
    std::vector<int32_t> param_block_sizes;
    for(int i = 0; i < spline_->get_order(); ++i) param_block_sizes.push_back(3);

    *mutable_parameter_block_sizes() = param_block_sizes;
  }

protected:
  std::shared_ptr<SplineT> spline_;
  const lie_groups::SE3d z_pose_; // tx from lth landmark frame to camera frame
  const lie_groups::SE3d T_i_l_;
  int pre_eval_id_;
  const Matrix6d sqrt_W_;
  lie_groups::SE3d T_c_w_; // this must be precalibrated

};


template <typename SplineT>
class ArucoPoseResidual2WRSE2 : public ArucoPoseResidual2WRSE2Base<SplineT>
{
private:
  using SE2 = typename SplineT::GroupT;
  using Vector6d = Eigen::Matrix<double, 6, 1>;
  using Matrix6d = Eigen::Matrix<double, 6, 6>;

public:
  ArucoPoseResidual2WRSE2(lie_groups::SE3d const& z_pose, lie_groups::SE3d const& T_i_l, int pre_eval_id, 
    Matrix6d sqrt_W, std::shared_ptr<SplineT> spl, lie_groups::SE3d& T_c_w) :
    ArucoPoseResidual2WRSE2Base<SplineT>{z_pose, T_i_l, pre_eval_id, sqrt_W, spl, T_c_w}
  {}

  virtual bool Evaluate(double const* const* parameters, double* residuals, double** jacobians) const override
  {
    Eigen::Map<Vector6d> r(residuals);

    // the evaluation callback precomputes jacobians to avoid calling spline->get_jac() for every residual
    typename SplineT::NonmapT T_i_w_2;
    std::vector<Eigen::Matrix3d> spl_d0_jacs;
    this->spline_->get_pre_eval(this->pre_eval_id_, &T_i_w_2, nullptr, nullptr, (jacobians == nullptr) ? nullptr : &spl_d0_jacs);
    typename SplineT::NonmapT T_w_i_2 = T_i_w_2.inverse();

    // T_w_i_2 is in SE(2), need to embed into SE(3) and determine new jacobians
    lie_groups::SO3d R_w_i = lie_groups::SO3d(0.0, 0.0, T_w_i_2.rotation().Log()(0));
    lie_groups::SE3d T_w_i = lie_groups::SE3d(R_w_i, (Eigen::Vector3d() << T_w_i_2.translation(), 0.0).finished()); // TODO: get actual height

    // use right invariant error so that noise ends up in camera frame
    lie_groups::SE3d T_l_c = (this->T_i_l_ * T_w_i * this->T_c_w_).inverse();
    Vector6d err = (T_l_c * this->z_pose_.inverse()).Log();
    r = this->sqrt_W_ * err;
    
    if(jacobians != nullptr)
    {
      Matrix6d dr_dTlc = lie_groups::SE3d::Jl_inv(err);
      Matrix6d dr_dTwi = -dr_dTlc * (T_w_i * this->T_c_w_).inverse().Ad();
      for(int i = 0; i < this->spline_->get_order(); ++i)
      {
        if(jacobians[i] != nullptr)
        {
          Eigen::Matrix3d dTwi_2_dT = -T_w_i_2.Ad() * spl_d0_jacs[i];
          Eigen::Matrix<double, 6, 3> dTwi_dT = Eigen::Matrix<double, 6, 3>::Zero();
          dTwi_dT.block<2,3>(0,0) = dTwi_2_dT.block<2,3>(0,0);
          dTwi_dT.block<1,3>(5,0) = dTwi_2_dT.block<1,3>(2,0);

          Eigen::Matrix<double, 6, 3> dr_dT = dr_dTwi * dTwi_dT; // TODO: get rid of zero multiplies here
          Eigen::Map<Eigen::Matrix<double, 6, 3, Eigen::RowMajor>> J(jacobians[i]);
          J = this->sqrt_W_ * dr_dT;
        }
      }
    }

    return true;
  }
};


// Need explicit specialization for SO2xR2
template <typename G>
class ArucoPoseResidual2WRSE2<spline::SOnxRnSpline<G>> : public ArucoPoseResidual2WRSE2Base<spline::SOnxRnSpline<G>>
{
private:
  using SE2 = typename spline::SOnxRnSpline<G>::GroupT;
  using Vector6d = Eigen::Matrix<double, 6, 1>;
  using Matrix6d = Eigen::Matrix<double, 6, 6>;

public:
  ArucoPoseResidual2WRSE2(lie_groups::SE3d const& z_pose, lie_groups::SE3d const& T_i_l, int pre_eval_id, 
    Matrix6d sqrt_W, std::shared_ptr<spline::SOnxRnSpline<G>> spl, lie_groups::SE3d& T_c_w) :
    ArucoPoseResidual2WRSE2Base<spline::SOnxRnSpline<G>>{z_pose, T_i_l, pre_eval_id, sqrt_W, spl, T_c_w}
  {}

  virtual bool Evaluate(double const* const* parameters, double* residuals, double** jacobians) const override
  {
    Eigen::Map<Vector6d> r(residuals);

    // the evaluation callback precomputes jacobians to avoid calling spline->get_jac() for every residual
    typename G::NonmapT R_i_wxp_2;
    std::vector<Eigen::Matrix3d> spl_d0_jacs;
    this->spline_->get_pre_eval(this->pre_eval_id_, &R_i_wxp_2, nullptr, nullptr, (jacobians == nullptr) ? nullptr : &spl_d0_jacs);
    lie_groups::SO2d R_w_i_2 = R_i_wxp_2.rotation().inverse();

    // R_i_wxp_2 is in SO(2)xR2, need to embed into SE(3) and determine new jacobians
    lie_groups::SO3d R_w_i = lie_groups::SO3d(0.0, 0.0, R_w_i_2.Log()(0));
    lie_groups::SE3d T_w_i = lie_groups::SE3d(R_w_i, (Eigen::Vector3d() << R_i_wxp_2.translation(), 0.0).finished()); // TODO: get actual height

    // use right invariant error so that noise ends up in camera frame
    lie_groups::SE3d T_l_c = (this->T_i_l_ * T_w_i * this->T_c_w_).inverse();
    Vector6d err = (T_l_c * this->z_pose_.inverse()).Log();
    r = this->sqrt_W_ * err;
    
    if(jacobians != nullptr)
    {
      Matrix6d dr_dTlc = lie_groups::SE3d::Jl_inv(err);
      Matrix6d dr_dTwi = -dr_dTlc * (T_w_i * this->T_c_w_).inverse().Ad();
      for(int i = 0; i < this->spline_->get_order(); ++i)
      {
        if(jacobians[i] != nullptr)
        {
          Eigen::Matrix<double, 6, 3> dTwi_dT{Eigen::Matrix<double, 6, 3>::Zero()};
          dTwi_dT.block<2,2>(0,0) = spl_d0_jacs[i].block<2,2>(0,0);
          dTwi_dT.block<1,1>(5,2) = -spl_d0_jacs[i].block<1,1>(2,2);

          Eigen::Matrix<double, 6, 3> dr_dT = dr_dTwi * dTwi_dT; // TODO: get rid of zero multiplies here
          Eigen::Map<Eigen::Matrix<double, 6, 3, Eigen::RowMajor>> J(jacobians[i]);
          J = this->sqrt_W_ * dr_dT;
        }
      }
    }

    return true;
  }
};

} // namespace diff_flat