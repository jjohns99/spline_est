#include "diff_flat/models/unicycle_diff_flat.h"

namespace diff_flat
{

UnicycleDiffFlat::UnicycleDiffFlat(UnicycleParams params) :
  params_{params}
{}

lie_groups::SE2d UnicycleDiffFlat::eval_pose(Eigen::Vector2d const& pos, Eigen::Vector2d const& vel, 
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

double UnicycleDiffFlat::eval_vel(Eigen::Vector2d const& vel, Eigen::Matrix<double, 1, 2> *j_vel)
{
  if(j_vel != nullptr)
    *j_vel = 1.0/vel.norm() * vel.transpose();

  return vel.norm();
}

double UnicycleDiffFlat::eval_acc(Eigen::Vector2d const& vel, Eigen::Vector2d const& acc, 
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

double UnicycleDiffFlat::eval_ang_vel(Eigen::Vector2d const& vel, Eigen::Vector2d const& acc, 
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

double UnicycleDiffFlat::eval_ang_acc(Eigen::Vector2d const& vel, Eigen::Vector2d const& acc, 
                Eigen::Vector2d const& jerk, Eigen::Matrix<double, 1, 2> *j_vel, 
                Eigen::Matrix<double, 1, 2> *j_acc, Eigen::Matrix<double, 1, 2> *j_jerk)
{
  double v_norm = vel.norm();
  Eigen::Matrix<double, 2, 2> one_hat = lie_groups::SO2d::hat(Eigen::Matrix<double, 1, 1>::Identity());

  Eigen::Matrix<double, 1, 2> angvel_vel_jac, angvel_acc_jac;
  double om = eval_ang_vel(vel, acc, (j_vel == nullptr) ? nullptr : &angvel_vel_jac,
    (j_acc == nullptr) ? nullptr : &angvel_acc_jac);

  Eigen::Matrix<double, 1, 2> acc_vel_jac, acc_acc_jac;
  double a = eval_acc(vel, acc, (j_vel == nullptr) ? nullptr : &acc_vel_jac, 
    (j_acc == nullptr) ? nullptr : &acc_acc_jac);

  if(j_vel != nullptr)
  {
    *j_vel = 1.0/std::pow(v_norm, 3) * (2.0*a*om * vel.transpose() - 2.0/v_norm*(jerk.transpose() * one_hat * vel) * vel.transpose())
            + 1.0/v_norm * (1.0/v_norm*jerk.transpose() * one_hat - 2.0 * (a * angvel_vel_jac + om * acc_vel_jac));
  }

  if(j_acc != nullptr)
  {
    *j_acc = -2.0/v_norm * (a * angvel_acc_jac + om * acc_acc_jac);
  }

  if(j_jerk != nullptr)
  {
    *j_jerk = -1.0/std::pow(v_norm, 2) * vel.transpose() * one_hat;
  }

  return -1.0/v_norm * (2.0*a*om + 1.0/v_norm*vel.transpose() * one_hat * jerk);
}

double UnicycleDiffFlat::eval_force(Eigen::Vector2d const& vel, Eigen::Vector2d const& acc, 
              Eigen::Matrix<double, 1, 2> *j_vel, Eigen::Matrix<double, 1, 2> *j_acc)
{
  Eigen::Matrix<double, 1, 2> vel_vel_jac;
  double v = eval_vel(vel, (j_vel == nullptr) ? nullptr : &vel_vel_jac);

  Eigen::Matrix<double, 1, 2> acc_vel_jac, acc_acc_jac;
  double a = eval_acc(vel, acc, (j_vel == nullptr) ? nullptr : &acc_vel_jac, 
    (j_acc == nullptr) ? nullptr : &acc_acc_jac);

  if(j_vel != nullptr)
  {
    *j_vel = params_.m * acc_vel_jac + params_.d * vel_vel_jac;
  }

  if(j_acc != nullptr)
  {
    *j_acc = params_.m * acc_acc_jac;
  }

  return params_.m * a + params_.d * v;
}

double UnicycleDiffFlat::eval_torque(Eigen::Vector2d const& vel, Eigen::Vector2d const& acc, Eigen::Vector2d const& jerk, 
              Eigen::Matrix<double, 1, 2> *j_vel, Eigen::Matrix<double, 1, 2> *j_acc,
              Eigen::Matrix<double, 1, 2> *j_jerk)
{
  Eigen::Matrix<double, 1, 2> angacc_vel_jac, angacc_acc_jac, angacc_jerk_jac;
  double ang_acc = eval_ang_acc(vel, acc, jerk, (j_vel == nullptr) ? nullptr : &angacc_vel_jac,
    (j_acc == nullptr) ? nullptr : &angacc_acc_jac, (j_jerk == nullptr) ? nullptr : &angacc_jerk_jac);

  Eigen::Matrix<double, 1, 2> angvel_vel_jac, angvel_acc_jac;
  double om = eval_ang_vel(vel, acc, (j_vel == nullptr) ? nullptr : &angvel_vel_jac,
    (j_acc == nullptr) ? nullptr : &angvel_acc_jac);

  if(j_vel != nullptr)
  {
    *j_vel = params_.J * angacc_vel_jac + params_.a * angvel_vel_jac;
  }

  if(j_acc != nullptr)
  {
    *j_acc = params_.J * angacc_acc_jac + params_.a * angvel_acc_jac;
  }

  if(j_jerk != nullptr)
  {
    *j_jerk = params_.J * angacc_jerk_jac;
  }

  return params_.J * ang_acc + params_.a * om;
}

// void UnicycleDiffFlat::pre_eval(UnicyclePreEvalParams const& pre_eval_params)
// {
//   clear_pre_evals();

//   for(double t : t_vec)
//   {
//     VectorNd d0_t, d1_t, d2_t;
//     std::vector<MatrixNd> j0_t, j1_t, j2_t;
//     eval(t, d0 ? &d0_t : nullptr, d1 ? &d1_t : nullptr, d2 ? &d2_t : nullptr,
//       j0 ? &j0_t : nullptr, j1 ? &j1_t : nullptr, j2 ? &j2_t : nullptr);
    
//     if(d0) d0_pre_eval_.push_back(d0_t);
//     if(d1) d1_pre_eval_.push_back(d1_t);
//     if(d2) d2_pre_eval_.push_back(d2_t);
//     if(j0) j0_pre_eval_.push_back(j0_t);
//     if(j1) j1_pre_eval_.push_back(j1_t);
//     if(j2) j2_pre_eval_.push_back(j2_t);
//   }
// }

// // pre_eval_id is the index of the time in t_vec given to pre_eval()
// void get_pre_eval(int pre_eval_id, VectorNd* d0 = nullptr, VectorNd* d1 = nullptr, VectorNd* d2 = nullptr,
//   std::vector<MatrixNd>* J0 = nullptr, std::vector<MatrixNd>* J1 = nullptr, std::vector<MatrixNd>* J2 = nullptr)
// {
//   if(d0 != nullptr)
//   {
//     assert(pre_eval_id < d0_pre_eval_.size());
//     *d0 = d0_pre_eval_[pre_eval_id];
//   }

//   if(d1 != nullptr)
//   {
//     assert(pre_eval_id < d1_pre_eval_.size());
//     *d1 = d1_pre_eval_[pre_eval_id];
//   }

//   if(d2 != nullptr)
//   {
//     assert(pre_eval_id < d2_pre_eval_.size());
//     *d2 = d2_pre_eval_[pre_eval_id];
//   }

//   if(J0 != nullptr)
//   {
//     assert(pre_eval_id < j0_pre_eval_.size());
//     *J0 = j0_pre_eval_[pre_eval_id];
//   }

//   if(J1 != nullptr)
//   {
//     assert(pre_eval_id < j1_pre_eval_.size());
//     *J1 = j1_pre_eval_[pre_eval_id];
//   }

//   if(J2 != nullptr)
//   {
//     assert(pre_eval_id < j2_pre_eval_.size());
//     *J2 = j2_pre_eval_[pre_eval_id];
//   }
// }

// void UnicycleDiffFlat::clear_pre_evals()
// {
//   pose_pre_eval_.clear();
//   vel_pre_eval_.clear();
//   acc_pre_eval_.clear();
//   ang_vel_pre_eval_.clear();
//   force_pre_eval_.clear();

//   pose_pos_jac_pre_eval_.clear();
//   pose_vel_jac_pre_eval_.clear();
//   vel_vel_jac_pre_eval_.clear();
//   acc_vel_jac_pre_eval_.clear();
//   acc_acc_jac_pre_eval_.clear();
//   angvel_vel_jac_pre_eval_.clear();
//   angvel_acc_jac_pre_eval_.clear();
//   force_vel_jac_pre_eval_.clear();
//   force_acc_jac_pre_eval_.clear();
//   torque_vel_jac_pre_eval_.clear();
//   torque_acc_jac_pre_eval_.clear();
//   torque_jerk_jac_pre_eval_.clear();
// }

} // namespace diff_flat