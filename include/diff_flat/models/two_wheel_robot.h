#pragma once

#include <cmath>
#include <Eigen/Dense>

#include "lie_groups/so2.hpp"
#include "lie_groups/se2.hpp"

namespace diff_flat
{

struct TwoWheelRobotParams
{
  TwoWheelRobotParams()
  {}
  
  TwoWheelRobotParams(double r, double l, double kr, double kl) :
    rad{r}, wheel_base{l}, k_r{kr}, k_l{kl}, wheel_coeffs_provided{true}
  {}

  // use this constructor if k_r and k_l are to be calibrated
  TwoWheelRobotParams(double r, double l) :
  rad{r}, wheel_base{l}
  {}
  
  double rad; // wheel radius (m)
  double wheel_base; // distance between wheels (m)

  // wheel coeffs (s/rad), map from input [0,1] to inverse wheel angular velocity
  double k_r;
  double k_l;

  bool wheel_coeffs_provided = false;
};


class TwoWheelRobot
{
public:
  TwoWheelRobot();
  TwoWheelRobot(TwoWheelRobotParams params);

  lie_groups::SE2d eval_pose(Eigen::Vector2d const& pos, Eigen::Vector2d const& vel, 
                        Eigen::Matrix<double, 3, 2> *j_pos = nullptr, Eigen::Matrix<double, 3, 2> *j_vel = nullptr);
  double eval_vel(Eigen::Vector2d const& vel, Eigen::Matrix<double, 1, 2> *j_vel = nullptr);
  double eval_acc(Eigen::Vector2d const& vel, Eigen::Vector2d const& acc, Eigen::Matrix<double, 1, 2> *j_vel = nullptr,
             Eigen::Matrix<double, 1, 2> *j_acc = nullptr);
  double eval_ang_vel(Eigen::Vector2d const& vel, Eigen::Vector2d const& acc, Eigen::Matrix<double, 1, 2> *j_vel = nullptr,
                 Eigen::Matrix<double, 1, 2> *j_acc = nullptr);

  // this function should only be used if k_r and k_l were provided
  Eigen::Vector2d eval_inp(Eigen::Vector2d const& vel, Eigen::Vector2d const& acc, Eigen::Matrix2d *j_vel = nullptr,
                 Eigen::Matrix2d *j_acc = nullptr);

  TwoWheelRobotParams const& get_params();
  void update_wheel_constants(Eigen::Vector2d k_wheel);

private:
  TwoWheelRobotParams params_;
  Eigen::Matrix2d K_;

};

} // diff_flat