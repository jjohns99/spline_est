#include <vector>
#include <memory>
#include <Eigen/Dense>
#include <gtest/gtest.h>

#include "lie_groups/se2.hpp"
#include "diff_flat/models/unicycle_diff_flat.h"

namespace diff_flat
{

class UnicycleDFJacTest : public testing::Test
{
protected:
  using vec2 = Eigen::Vector2d;
  using mat2 = Eigen::Matrix2d;
  using mat12 = Eigen::Matrix<double, 1, 2>;
  using mat32 = Eigen::Matrix<double, 3, 2>;
  using se2 = lie_groups::SE2d;

public:
  UnicycleDFJacTest() :
    uni_model_{UnicycleParams(1.0, 1.0, 1.0, 1.0)}
  {}

  void pose_fin_diff_jacs(vec2 pos, vec2 vel, mat32& pose_pos_jac, mat32& pose_vel_jac)
  {
    se2 nom = uni_model_.eval_pose(pos, vel);
    for(int i = 0; i < 2; ++i)
    {
      vec2 pert = vec2::Zero();
      pert(i) = h_;
      pose_pos_jac.col(i) = ((uni_model_.eval_pose(pos + pert, vel) * nom.inverse()).Log())/h_;
    }
    for(int i = 0; i < 2; ++i)
    {
      vec2 pert = vec2::Zero();
      pert(i) = h_;
      pose_vel_jac.col(i) = ((uni_model_.eval_pose(pos, vel + pert) * nom.inverse()).Log())/h_;
    }
  }

  void vel_fin_diff_jacs(vec2 vel, mat12& vel_vel_jac)
  {
    double nom = uni_model_.eval_vel(vel);
    for(int i = 0; i < 2; ++i)
    {
      vec2 pert = vec2::Zero();
      pert(i) = h_;
      vel_vel_jac(i) = (uni_model_.eval_vel(vel + pert) - nom)/h_;
    }
  }

  void acc_fin_diff_jacs(vec2 vel, vec2 acc, mat12& acc_vel_jac, mat12& acc_acc_jac)
  {
    double nom = uni_model_.eval_acc(vel, acc);
    for(int i = 0; i < 2; ++i)
    {
      vec2 pert = vec2::Zero();
      pert(i) = h_;
      acc_vel_jac(i) = (uni_model_.eval_acc(vel + pert, acc) - nom)/h_;
    }
    for(int i = 0; i < 2; ++i)
    {
      vec2 pert = vec2::Zero();
      pert(i) = h_;
      acc_acc_jac(i) = (uni_model_.eval_acc(vel, acc + pert) - nom)/h_;
    }
  }

  void ang_vel_fin_diff_jacs(vec2 vel, vec2 acc, mat12& angvel_vel_jac, mat12& angvel_acc_jac)
  {
    double nom = uni_model_.eval_ang_vel(vel, acc);
    for(int i = 0; i < 2; ++i)
    {
      vec2 pert = vec2::Zero();
      pert(i) = h_;
      angvel_vel_jac(i) = (uni_model_.eval_ang_vel(vel + pert, acc) - nom)/h_;
    }
    for(int i = 0; i < 2; ++i)
    {
      vec2 pert = vec2::Zero();
      pert(i) = h_;
      angvel_acc_jac(i) = (uni_model_.eval_ang_vel(vel, acc + pert) - nom)/h_;
    }
  }

  void ang_acc_fin_diff_jacs(vec2 vel, vec2 acc, vec2 jerk, mat12& angacc_vel_jac, mat12& angacc_acc_jac, mat12& angacc_jerk_jac)
  {
    double nom = uni_model_.eval_ang_acc(vel, acc, jerk);
    for(int i = 0; i < 2; ++i)
    {
      vec2 pert = vec2::Zero();
      pert(i) = h_;
      angacc_vel_jac(i) = (uni_model_.eval_ang_acc(vel + pert, acc, jerk) - nom)/h_;
    }
    for(int i = 0; i < 2; ++i)
    {
      vec2 pert = vec2::Zero();
      pert(i) = h_;
      angacc_acc_jac(i) = (uni_model_.eval_ang_acc(vel, acc + pert, jerk) - nom)/h_;
    }
    for(int i = 0; i < 2; ++i)
    {
      vec2 pert = vec2::Zero();
      pert(i) = h_;
      angacc_jerk_jac(i) = (uni_model_.eval_ang_acc(vel, acc, jerk + pert) - nom)/h_;
    }
  }

  void force_fin_diff_jacs(vec2 vel, vec2 acc, mat12& force_vel_jac, mat12& force_acc_jac)
  {
    double nom = uni_model_.eval_force(vel, acc);
    for(int i = 0; i < 2; ++i)
    {
      vec2 pert = vec2::Zero();
      pert(i) = h_;
      force_vel_jac(i) = (uni_model_.eval_force(vel + pert, acc) - nom)/h_;
    }
    for(int i = 0; i < 2; ++i)
    {
      vec2 pert = vec2::Zero();
      pert(i) = h_;
      force_acc_jac(i) = (uni_model_.eval_force(vel, acc + pert) - nom)/h_;
    }
  }

  void torque_fin_diff_jacs(vec2 vel, vec2 acc, vec2 jerk, mat12& torque_vel_jac, mat12& torque_acc_jac, mat12& torque_jerk_jac)
  {
    double nom = uni_model_.eval_torque(vel, acc, jerk);
    for(int i = 0; i < 2; ++i)
    {
      vec2 pert = vec2::Zero();
      pert(i) = h_;
      torque_vel_jac(i) = (uni_model_.eval_torque(vel + pert, acc, jerk) - nom)/h_;
    }
    for(int i = 0; i < 2; ++i)
    {
      vec2 pert = vec2::Zero();
      pert(i) = h_;
      torque_acc_jac(i) = (uni_model_.eval_torque(vel, acc + pert, jerk) - nom)/h_;
    }
    for(int i = 0; i < 2; ++i)
    {
      vec2 pert = vec2::Zero();
      pert(i) = h_;
      torque_jerk_jac(i) = (uni_model_.eval_torque(vel, acc, jerk + pert) - nom)/h_;
    }
  }

  double ang_acc_fin_diff(vec2 vel, vec2 acc, vec2 jerk)
  {
    double om_nom = uni_model_.eval_ang_vel(vel, acc);
    vec2 acc_pert = acc + jerk*h_;
    vec2 vel_pert = vel + acc_pert*h_;
    double om_pert = uni_model_.eval_ang_vel(vel_pert, acc_pert);
    return (om_pert - om_nom)/h_;
  }

protected:
  UnicycleDiffFlat uni_model_;

  double h_{1e-5};
  double tolerance_{1e-2};
};


TEST_F(UnicycleDFJacTest, TestUnicycleDiffFlatJacobians)
{
  for(int i = 0; i < 100; ++i)
  {
    vec2 pos = 5*vec2::Random();
    vec2 vel = 5*vec2::Random();
    vec2 acc = 5*vec2::Random();
    vec2 jerk = 5*vec2::Random();

    // test pose jacobians
    mat32 pose_pos_fin_diff, pose_vel_fin_diff;
    pose_fin_diff_jacs(pos, vel, pose_pos_fin_diff, pose_vel_fin_diff);
    mat32 pose_pos_eval, pose_vel_eval;
    uni_model_.eval_pose(pos, vel, &pose_pos_eval, &pose_vel_eval);
    EXPECT_TRUE((pose_pos_fin_diff - pose_pos_eval).isZero(tolerance_));
    if(!(pose_pos_fin_diff - pose_pos_eval).isZero(tolerance_))
      std::cout << "Pose pos jac: Eval: \n" << pose_pos_eval << "\n Fin diff: \n" << pose_pos_fin_diff << "\n\n";
    EXPECT_TRUE((pose_vel_fin_diff - pose_vel_eval).isZero(tolerance_));
    if(!(pose_vel_fin_diff - pose_vel_eval).isZero(tolerance_))
      std::cout << "Pose vel jac: Eval: \n" << pose_vel_eval << "\n Fin diff: \n" << pose_vel_fin_diff << "\n\n";

    // test vel jacobians
    mat12 vel_vel_fin_diff;
    vel_fin_diff_jacs(vel, vel_vel_fin_diff);
    mat12 vel_pos_eval, vel_vel_eval;
    uni_model_.eval_vel(vel, &vel_vel_eval);
    EXPECT_TRUE((vel_vel_fin_diff - vel_vel_eval).isZero(tolerance_));
    if(!(vel_vel_fin_diff - vel_vel_eval).isZero(tolerance_))
      std::cout << "Vel vel jac: Eval: \n" << vel_vel_eval << "\n Fin diff: \n" << vel_vel_fin_diff << "\n\n";

    // test acc jacobians
    mat12 acc_vel_fin_diff, acc_acc_fin_diff;
    acc_fin_diff_jacs(vel, acc, acc_vel_fin_diff, acc_acc_fin_diff);
    mat12 acc_vel_eval, acc_acc_eval;
    uni_model_.eval_acc(vel, acc, &acc_vel_eval, &acc_acc_eval);
    EXPECT_TRUE((acc_vel_fin_diff - acc_vel_eval).isZero(tolerance_));
    if(!(acc_vel_fin_diff - acc_vel_eval).isZero(tolerance_))
      std::cout << "Acc vel jac: Eval: \n" << acc_vel_eval << "\n Fin diff: \n" << acc_vel_fin_diff << "\n\n";
    EXPECT_TRUE((acc_acc_fin_diff - acc_acc_eval).isZero(tolerance_));
    if(!(acc_acc_fin_diff - acc_acc_eval).isZero(tolerance_))
      std::cout << "Acc acc jac: Eval: \n" << acc_acc_eval << "\n Fin diff: \n" << acc_acc_fin_diff << "\n\n";

    // test angvel jacobians
    mat12 angvel_vel_fin_diff, angvel_acc_fin_diff;
    ang_vel_fin_diff_jacs(vel, acc, angvel_vel_fin_diff, angvel_acc_fin_diff);
    mat12 angvel_vel_eval, angvel_acc_eval;
    uni_model_.eval_ang_vel(vel, acc, &angvel_vel_eval, &angvel_acc_eval);
    EXPECT_TRUE((angvel_vel_fin_diff - angvel_vel_eval).isZero(tolerance_));
    if(!(angvel_vel_fin_diff - angvel_vel_eval).isZero(tolerance_))
      std::cout << "Angvel vel jac: Eval: \n" << angvel_vel_eval << "\n Fin diff: \n" << angvel_vel_fin_diff << "\n\n";
    EXPECT_TRUE((angvel_acc_fin_diff - angvel_acc_eval).isZero(tolerance_));
    if(!(angvel_acc_fin_diff - angvel_acc_eval).isZero(tolerance_))
      std::cout << "Angvel acc jac: Eval: \n" << angvel_acc_eval << "\n Fin diff: \n" << angvel_acc_fin_diff << "\n\n";

    // test angacc jacobians
    mat12 angacc_vel_fin_diff, angacc_acc_fin_diff, angacc_jerk_fin_diff;
    ang_acc_fin_diff_jacs(vel, acc, jerk, angacc_vel_fin_diff, angacc_acc_fin_diff, angacc_jerk_fin_diff);
    mat12 angacc_vel_eval, angacc_acc_eval, angacc_jerk_eval;
    uni_model_.eval_ang_acc(vel, acc, jerk, &angacc_vel_eval, &angacc_acc_eval, &angacc_jerk_eval);
    EXPECT_TRUE((angacc_vel_fin_diff - angacc_vel_eval).isZero(tolerance_));
    if(!(angacc_vel_fin_diff - angacc_vel_eval).isZero(tolerance_))
      std::cout << "Angacc vel jac: Eval: \n" << angacc_vel_eval << "\n Fin diff: \n" << angacc_vel_fin_diff << "\n\n";
    EXPECT_TRUE((angacc_acc_fin_diff - angacc_acc_eval).isZero(tolerance_));
    if(!(angacc_acc_fin_diff - angacc_acc_eval).isZero(tolerance_))
      std::cout << "Angacc acc jac: Eval: \n" << angacc_acc_eval << "\n Fin diff: \n" << angacc_acc_fin_diff << "\n\n";
    EXPECT_TRUE((angacc_jerk_fin_diff - angacc_jerk_eval).isZero(tolerance_));
    if(!(angacc_jerk_fin_diff - angacc_jerk_eval).isZero(tolerance_))
      std::cout << "Angacc acc jac: Eval: \n" << angacc_jerk_eval << "\n Fin diff: \n" << angacc_jerk_fin_diff << "\n\n";
    
    // test force jacobians
    mat12 force_vel_fin_diff, force_acc_fin_diff;
    force_fin_diff_jacs(vel, acc, force_vel_fin_diff, force_acc_fin_diff);
    mat12 force_vel_eval, force_acc_eval;
    uni_model_.eval_force(vel, acc, &force_vel_eval, &force_acc_eval);
    EXPECT_TRUE((force_vel_fin_diff - force_vel_eval).isZero(tolerance_));
    if(!(force_vel_fin_diff - force_vel_eval).isZero(tolerance_))
      std::cout << "Force vel jac: Eval: \n" << force_vel_eval << "\n Fin diff: \n" << force_vel_fin_diff << "\n\n";
    EXPECT_TRUE((force_acc_fin_diff - force_acc_eval).isZero(tolerance_));
    if(!(force_acc_fin_diff - force_acc_eval).isZero(tolerance_))
      std::cout << "Force acc jac: Eval: \n" << force_acc_eval << "\n Fin diff: \n" << force_acc_fin_diff << "\n\n";

    // test torque jacobians
    mat12 torque_vel_fin_diff, torque_acc_fin_diff, torque_jerk_fin_diff;
    torque_fin_diff_jacs(vel, acc, jerk, torque_vel_fin_diff, torque_acc_fin_diff, torque_jerk_fin_diff);
    mat12 torque_vel_eval, torque_acc_eval, torque_jerk_eval;
    uni_model_.eval_torque(vel, acc, jerk, &torque_vel_eval, &torque_acc_eval, &torque_jerk_eval);
    EXPECT_TRUE((torque_vel_fin_diff - torque_vel_eval).isZero(tolerance_));
    if(!(torque_vel_fin_diff - torque_vel_eval).isZero(tolerance_))
      std::cout << "Torque vel jac: Eval: \n" << torque_vel_eval << "\n Fin diff: \n" << torque_vel_fin_diff << "\n\n";
    EXPECT_TRUE((torque_acc_fin_diff - torque_acc_eval).isZero(tolerance_));
    if(!(torque_acc_fin_diff - torque_acc_eval).isZero(tolerance_))
      std::cout << "Torque acc jac: Eval: \n" << torque_acc_eval << "\n Fin diff: \n" << torque_acc_fin_diff << "\n\n";
    EXPECT_TRUE((torque_jerk_fin_diff - torque_jerk_eval).isZero(tolerance_));
    if(!(torque_jerk_fin_diff - torque_jerk_eval).isZero(tolerance_))
      std::cout << "Torque acc jac: Eval: \n" << torque_jerk_eval << "\n Fin diff: \n" << torque_jerk_fin_diff << "\n\n";
  }
}

TEST_F(UnicycleDFJacTest, TestUnicycleDiffFlatAngAcc)
{
  for(int i = 0; i < 500; ++i)
  {
    vec2 vel = 5*vec2::Random();
    vec2 acc = 5*vec2::Random();
    vec2 jerk = 5*vec2::Random();

    double angacc_fin_diff = ang_acc_fin_diff(vel, acc, jerk);
    double angacc_eval = uni_model_.eval_ang_acc(vel, acc, jerk);
    EXPECT_NEAR(angacc_eval, angacc_fin_diff, tolerance_);
  }
}

} // namespace diff_flat