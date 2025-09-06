#pragma once

#include <cmath>
#include <Eigen/Dense>

#include "lie_groups/so2.hpp"
#include "lie_groups/se2.hpp"

namespace diff_flat
{

struct UnicycleParams
{
  UnicycleParams(double m, double J, double d, double a) :
    m{m}, J{J}, d{d}, a{a}
  {}
  
  double m; //mass
  double J; //inertia
  double d; //linear drag
  double a; //angular drag
};

// struct for setting what gets evaluated
// when pre_eval is called
// struct UnicyclePreEvalParams
// {
//   bool pose = false;
//   bool vel = false;
//   bool acc = false;
//   bool ang_vel = false;
//   bool force = false;
//   bool torque = false;

//   bool pose_jac = false;
//   bool vel_jac = false;
//   bool acc_jac = false;
//   bool ang_vel_jac = false;
//   bool force_jac = false;
//   bool torque_jac = false;

//   std::vector<Eigen::Vector2d> pos, vel, acc, jerk;
// };

class UnicycleDiffFlat
{
public:
  UnicycleDiffFlat(UnicycleParams params);

  lie_groups::SE2d eval_pose(Eigen::Vector2d const& pos, Eigen::Vector2d const& vel, 
                        Eigen::Matrix<double, 3, 2> *j_pos = nullptr, Eigen::Matrix<double, 3, 2> *j_vel = nullptr);
  double eval_vel(Eigen::Vector2d const& vel, Eigen::Matrix<double, 1, 2> *j_vel = nullptr);
  double eval_acc(Eigen::Vector2d const& vel, Eigen::Vector2d const& acc, Eigen::Matrix<double, 1, 2> *j_vel = nullptr,
             Eigen::Matrix<double, 1, 2> *j_acc = nullptr);
  double eval_ang_vel(Eigen::Vector2d const& vel, Eigen::Vector2d const& acc, Eigen::Matrix<double, 1, 2> *j_vel = nullptr,
                 Eigen::Matrix<double, 1, 2> *j_acc = nullptr);
  double eval_ang_acc(Eigen::Vector2d const& vel, Eigen::Vector2d const& acc, Eigen::Vector2d const& jerk, 
                Eigen::Matrix<double, 1, 2> *j_vel = nullptr, 
                Eigen::Matrix<double, 1, 2> *j_acc = nullptr, 
                Eigen::Matrix<double, 1, 2> *j_jerk = nullptr);
  double eval_force(Eigen::Vector2d const& vel, Eigen::Vector2d const& acc, Eigen::Matrix<double, 1, 2> *j_vel = nullptr,
                Eigen::Matrix<double, 1, 2> *j_acc = nullptr);
  double eval_torque(Eigen::Vector2d const& vel, Eigen::Vector2d const& acc, Eigen::Vector2d const& jerk, 
                Eigen::Matrix<double, 1, 2> *j_vel = nullptr,
                Eigen::Matrix<double, 1, 2> *j_acc = nullptr,
                Eigen::Matrix<double, 1, 2> *j_jerk = nullptr);

  // void pre_eval(UnicyclePreEvalParams const& pre_eval_params);

private:
  // void clear_pre_evals();

  UnicycleParams params_;

  // std::vector<lie_groups::SE2d> pose_pre_eval_;
  // std::vector<double> vel_pre_eval_;
  // std::vector<double> acc_pre_eval_;
  // std::vector<double> ang_vel_pre_eval_;
  // std::vector<double> force_pre_eval_;

  // std::vector<Eigen::Matrix<double, 3, 2>> pose_pos_jac_pre_eval_;
  // std::vector<Eigen::Matrix<double, 3, 2>> pose_vel_jac_pre_eval_;
  // std::vector<Eigen::Matrix<double, 1, 2>> vel_vel_jac_pre_eval_;
  // std::vector<Eigen::Matrix<double, 1, 2>> acc_vel_jac_pre_eval_;
  // std::vector<Eigen::Matrix<double, 1, 2>> acc_acc_jac_pre_eval_;
  // std::vector<Eigen::Matrix<double, 1, 2>> angvel_vel_jac_pre_eval_;
  // std::vector<Eigen::Matrix<double, 1, 2>> angvel_acc_jac_pre_eval_;
  // std::vector<Eigen::Matrix<double, 1, 2>> force_vel_jac_pre_eval_;
  // std::vector<Eigen::Matrix<double, 1, 2>> force_acc_jac_pre_eval_;
  // std::vector<Eigen::Matrix<double, 1, 2>> torque_vel_jac_pre_eval_;
  // std::vector<Eigen::Matrix<double, 1, 2>> torque_acc_jac_pre_eval_;
  // std::vector<Eigen::Matrix<double, 1, 2>> torque_jerk_jac_pre_eval_;
};

} // diff_flat