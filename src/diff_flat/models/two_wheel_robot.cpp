#include "diff_flat/models/two_wheel_robot.h"

namespace diff_flat
{

TwoWheelRobot::TwoWheelRobot() 
{}

TwoWheelRobot::TwoWheelRobot(TwoWheelRobotParams params) :
  params_{params}
{
  K_ = (1.0/params_.rad) * (Eigen::Matrix2d() << params_.k_r, params_.wheel_base/2.0*params_.k_r,
                                                 params_.k_l, -params_.wheel_base/2.0*params_.k_l).finished();
}

lie_groups::SE2d TwoWheelRobot::eval_pose(Eigen::Vector2d const& pos, Eigen::Vector2d const& vel, 
                      Eigen::Matrix<double, 3, 2> *j_pos, Eigen::Matrix<double, 3, 2> *j_vel)
{
  if(j_pos != nullptr)
  {
    *j_pos = Eigen::Matrix<double, 3, 2>::Zero();
    j_pos->block<2,2>(0,0).setIdentity();
  }

  if(j_vel != nullptr)
  {
    Eigen::Matrix<double, 2, 2> one_hat = lie_groups::SO2d::hat(Eigen::Matrix<double, 1, 1>::Identity());
    Eigen::Vector3d dT_th = (Eigen::Vector3d() << -one_hat * pos, 1.0).finished();
    Eigen::Matrix<double, 1, 2> dth_dv = -1.0/std::pow(vel.norm(), 2) * vel.transpose() * one_hat;
    *j_vel = dT_th * dth_dv;
  }

  double theta = std::atan2(vel(1), vel(0));
  return lie_groups::SE2d(lie_groups::SO2d::Exp((Eigen::Matrix<double, 1, 1>() << theta).finished()), pos);
}

double TwoWheelRobot::eval_vel(Eigen::Vector2d const& vel, Eigen::Matrix<double, 1, 2> *j_vel)
{
  if(j_vel != nullptr)
    *j_vel = 1.0/vel.norm() * vel.transpose();

  return vel.norm();
}

double TwoWheelRobot::eval_acc(Eigen::Vector2d const& vel, Eigen::Vector2d const& acc, 
            Eigen::Matrix<double, 1, 2> *j_vel, Eigen::Matrix<double, 1, 2> *j_acc)
{
  double v_norm = vel.norm();
  if(j_vel != nullptr)
  {
    *j_vel = 1.0/v_norm * acc.transpose() - 1.0/std::pow(v_norm, 3) * (vel.transpose() * acc) * vel.transpose();
  }

  if(j_acc != nullptr)
  {
    *j_acc = 1.0/v_norm * vel.transpose();
  }

  return 1.0/v_norm * vel.transpose() * acc;
}

double TwoWheelRobot::eval_ang_vel(Eigen::Vector2d const& vel, Eigen::Vector2d const& acc, 
                Eigen::Matrix<double, 1, 2> *j_vel, Eigen::Matrix<double, 1, 2> *j_acc)
{
  double v_norm = vel.norm();
  Eigen::Matrix<double, 2, 2> one_hat = lie_groups::SO2d::hat(Eigen::Matrix<double, 1, 1>::Identity());
  if(j_vel != nullptr)
  {
    *j_vel = 1.0/std::pow(v_norm, 2) * acc.transpose() * one_hat
              - 2.0/std::pow(v_norm, 4) * (acc.transpose() * one_hat * vel) * vel.transpose();
  }

  if(j_acc != nullptr)
  {
    *j_acc = -1.0/std::pow(v_norm, 2) * vel.transpose() * one_hat;
  }

  return -1.0/std::pow(v_norm, 2) * vel.transpose() * one_hat * acc;
}

Eigen::Vector2d TwoWheelRobot::eval_inp(Eigen::Vector2d const& vel, Eigen::Vector2d const& acc, 
                  Eigen::Matrix2d *j_vel, Eigen::Matrix2d *j_acc)
{
  assert(params_.wheel_coeffs_provided);

  Eigen::Matrix<double, 1, 2> vel_vel_jac, angvel_vel_jac, angvel_acc_jac;
  double v = eval_vel(vel, (j_vel == nullptr) ? nullptr : &vel_vel_jac);
  double om = eval_ang_vel(vel, acc, (j_vel == nullptr) ? nullptr : &angvel_vel_jac, 
                                     (j_acc == nullptr) ? nullptr : &angvel_acc_jac);

  if(j_vel != nullptr)
  {
    *j_vel = K_.block<2,1>(0,0) * vel_vel_jac + K_.block<2,1>(0,1) * angvel_vel_jac;
  }

  if(j_acc != nullptr)
  {
    *j_acc = K_.block<2,1>(0,1) * angvel_acc_jac;
  }

  return K_ * (Eigen::Vector2d() << v, om).finished();
}

TwoWheelRobotParams const& TwoWheelRobot::get_params()
{
  return params_;
}

void TwoWheelRobot::update_wheel_constants(Eigen::Vector2d k_wheel)
{
  params_.k_r = k_wheel(0);
  params_.k_l = k_wheel(1);
  params_.wheel_coeffs_provided = true;

  K_ = (1.0/params_.rad) * (Eigen::Matrix2d() << params_.k_r, params_.wheel_base/2.0*params_.k_r,
                                                 params_.k_l, -params_.wheel_base/2.0*params_.k_l).finished();
}

} // namespace diff_flat