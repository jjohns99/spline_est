#include <vector>
#include <iostream>
#include <fstream>
#include <cmath>
#include <random>
#include <time.h>

#include <Eigen/Dense>
#include <ceres/ceres.h>

#include "lie_groups/so2.hpp"
#include "lie_groups/se2.hpp"
#include "lie_groups/sonxrn.hpp"
#include "spline/lie_spline.hpp"
#include "spline/sonxrn_spline.hpp"
#include "sim/se2spline_optimizer.hpp"

#include "utils/se2_imu_bias_params.h"

using so2 = lie_groups::SO2d;
using se2 = lie_groups::SE2d;
using so2xr2 = lie_groups::SO2xR2d;
using vec2 = Eigen::Vector2d;
using vec3 = Eigen::Vector3d;
using mat1 = Eigen::Matrix<double, 1, 1>;
using mat2 = Eigen::Matrix2d;

std::vector<vec3> get_initial_guess(double pos_pert_stdev, double ang_pert_stdev, std::normal_distribution<>& SND, std::mt19937& RNG)
{
  std::vector<vec3> ctrl_pts;
  std::ifstream ctrl_pt_file("../data/se2_sim/opt_cp.txt");

  double tx, ty, th;
  while(ctrl_pt_file >> tx && ctrl_pt_file >> ty && ctrl_pt_file >> th)
  {
    se2 T = se2(so2::Exp((th + ang_pert_stdev*SND(RNG))*Eigen::Matrix<double, 1, 1>::Identity()), (vec2() << tx + pos_pert_stdev*SND(RNG), ty + pos_pert_stdev*SND(RNG)).finished());
    se2 T_inv = T.inverse();

    // use this for se2
    // ctrl_pts.push_back((vec3() << T_inv.translation()(0), T_inv.translation()(1), T_inv.rotation().Log()(0)).finished());

    // use this for so2xr2
    ctrl_pts.push_back((vec3() << T.translation()(0), T.translation()(1), T_inv.rotation().Log()(0)).finished());
  }

  return ctrl_pts;
}

double compute_average(std::vector<double> vec)
{
  double sum = 0.0;
  for(double & v : vec)
    sum += v;
  return sum/static_cast<double>(vec.size());  
}


int main()
{
  // setup normal distribution generator
  srand((unsigned)time(NULL));
  std::random_device RD;
  std::mt19937 RNG(RD());
  std::normal_distribution<> SND{0,1};

  // create time vector
  const double end_time = 20.0;
  const double dt = 0.01;
  std::vector<double> t_vec;
  t_vec.push_back(0.0);
  while(t_vec.back() < end_time)  t_vec.push_back(t_vec.back() + dt);

  // set sim params
  const double m = 1.0;
  const double J = 1.0;

  // set spline params
  const int k = 6;
  const double spline_dt = 1.0;

  const double force_stdev = 0.01;
  const double torque_stdev = 0.01;

  const double force_offset = 0.5;//0.5;
  const double force_om = 0.2 * M_PI;
  const double force_amp = 0.0;//0.05;
  const double lin_drag_coeff = 1.0;

  const double torque_offset = 0.07;//0.07;
  const double torque_om = 0.2 * M_PI;
  const double torque_amp = 0.0;//0.002;
  const double rot_drag_coeff = 0.3;

  const double landmark_meas_period = dt * 10;
  const double imu_period = dt;
  const double ft_period = dt;
  const double gyro_stdev = 0.005;
  const double accel_stdev = 0.01;
  const double range_stdev = 0.1;
  const double bearing_stdev = 0.01;
  const double landmark_meas_r_max = 3;
  const double landmark_meas_b_max = M_PI/3.0;

  // imu biases
  const bool sim_imu_bias = false;
  const vec2 accel_bias_init = (vec2() << 0.2, 0.4).finished();
  const double gyro_bias_init = 0.1;
  const double accel_bias_walk_stdev = 0.00004;
  const double gyro_bias_walk_stdev = 0.00007;

  const double lm_max_x = 10;
  const double lm_max_y = 10;
  const double lm_min_x = -10;
  const double lm_min_y = -10;
  const int num_landmarks = 500;

  const bool use_rb = true;
  const bool use_imu = true;

  const bool est_imu_biases = false;
  const bool use_bias_splines = false;
  const int bias_spline_k = 4;
  const double bias_spline_dt = 2.0;

  // Note: if using initial guess, spline parameters (k, dt)
  //       have to match initial guess spline parameters or
  //       this will segfault
  const bool use_initial_guess = true;
  const double init_guess_pos_pert_stdev = 0.3;
  const double init_guess_ang_pert_stdev = 0.0;//M_PI/6.0;  
  const int num_runs = 50;
  std::vector<double> pose_rmse_vec, vel_rmse_vec, solve_time_vec,
                      num_iter_vec, time_per_iter_vec;

  const bool write_control_points = false;
  const bool log_results = false;

  // loop through to compute average rmse
  for(int run = 0; run < num_runs; ++run)
  {

    // create truth vectors
    std::vector<se2> T_ib;
    std::vector<vec3> twist_bi_b;
    std::vector<vec3> twist_dot_bi_b;
    std::vector<vec2> input;
    std::vector<vec2> accel_bias;
    std::vector<double> gyro_bias;

    std::shared_ptr<std::vector<std::pair<double, double>>> z_gyro(new std::vector<std::pair<double, double>>);
    std::shared_ptr<std::vector<std::pair<double, vec2>>> z_accel(new std::vector<std::pair<double, vec2>>);
    // each element is in image, with a vector of landmarks seen and a landmark id
    std::shared_ptr<std::vector<std::pair<double, std::vector<std::pair<int, vec2>>>>> z_land(new 
                                std::vector<std::pair<double, std::vector<std::pair<int, vec2>>>>);

    T_ib.push_back(se2());
    // twist_bi_b.push_back(vec3::Zero());
    twist_bi_b.push_back((vec3() << 0.2, 0.0, 0.0).finished());
    twist_dot_bi_b.push_back(vec3::Zero());
    input.push_back(vec2::Zero());
    accel_bias.push_back(sim_imu_bias ? accel_bias_init : vec2::Zero());
    gyro_bias.push_back(sim_imu_bias ? gyro_bias_init : 0.0);

    // create random landmarks
    std::vector<vec2> landmarks;
    for(int i = 0; i < num_landmarks; ++i)
    {
      vec2 rand = vec2::Random();
      rand(0) = ((rand(0) + 1.0)/2.0) * (lm_max_x - lm_min_x) + lm_min_x;
      rand(1) = ((rand(1) + 1.0)/2.0) * (lm_max_y - lm_min_y) + lm_min_y;
      landmarks.push_back(rand);
    }

    double last_imu_update = -imu_period;
    double last_landmark_update = -landmark_meas_period;

    // collect simulated data
    for(double t : t_vec)
    {
      double f = force_offset + force_amp*std::sin(force_om*t);
      double f_noisy = f + force_stdev * SND(RNG);
      vec2 F = (vec2() << f_noisy, 0.0).finished() - lin_drag_coeff * twist_bi_b.back().head<2>();

      double tau = torque_offset + torque_amp*std::sin(torque_om*t);
      double tau_noisy = tau + torque_stdev * SND(RNG);

      vec3 twist;
      twist.head<2>() = twist_bi_b.back().head<2>() + dt / m * F;
      double om_dot = 1.0/J * (tau_noisy - rot_drag_coeff * twist_bi_b.back()(2));
      twist(2) = twist_bi_b.back()(2) + dt * om_dot;
      twist_bi_b.push_back(twist);
      T_ib.push_back(se2::Exp(-dt * twist) * T_ib.back());

      twist_dot_bi_b.push_back((vec3() << F/m, om_dot).finished());
      input.push_back((vec2() << f_noisy, tau_noisy).finished());

      vec2 a_bias = accel_bias.back() + accel_bias_walk_stdev*(vec2() << SND(RNG), SND(RNG)).finished();
      accel_bias.push_back(sim_imu_bias ? a_bias : vec2::Zero());
      gyro_bias.push_back(sim_imu_bias ? gyro_bias.back() + gyro_bias_walk_stdev*SND(RNG) : 0.0);

      // get imu measurements
      if(t - last_imu_update >= imu_period)
      {
        z_gyro->push_back(std::make_pair(t, twist(2) + gyro_bias.back() + gyro_stdev*SND(RNG)));
        z_accel->push_back(std::make_pair(t, F/m + accel_bias.back() + accel_stdev*(vec2() << SND(RNG), SND(RNG)).finished()));
        last_imu_update = t;
      }

      // get landmark range/bearing measurements
      if(t - last_landmark_update >= landmark_meas_period)
      {
        std::vector<std::pair<int, vec2>> landmark_meas;
        for(int l = 0; l < num_landmarks; ++l)
        {
          vec2 lm_b = T_ib.back() * landmarks[l];
          double range = lm_b.norm();
          double bearing = std::atan2(lm_b(1), lm_b(0));
          if(range <= landmark_meas_r_max && std::abs(bearing) <= landmark_meas_b_max)
            landmark_meas.push_back(std::make_pair(l, (vec2() << range + range_stdev*SND(RNG), bearing + bearing_stdev*SND(RNG)).finished()));
        }
        
        if(landmark_meas.size() > 0)
          z_land->push_back(std::make_pair(t, landmark_meas));

        last_landmark_update = t;
      }
    }

    //create z_imu
    std::shared_ptr<std::vector<std::pair<double, Eigen::Vector3d>>> z_imu(new std::vector<std::pair<double, Eigen::Vector3d>>);
    for(int i = 0; i < z_accel->size(); ++i)
      z_imu->push_back(std::make_pair(z_accel->at(i).first, (Eigen::Vector3d() << z_accel->at(i).second, z_gyro->at(i).second).finished()));
    Eigen::Matrix3d sqrt_W_imu;
    sqrt_W_imu.block<2,2>(0,0) = (1.0/accel_stdev)*Eigen::Matrix2d::Identity();
    sqrt_W_imu(2,2) = 1.0/gyro_stdev;

    utils::SE2IMUBiasParams imu_params;
    imu_params.est_bias = est_imu_biases;
    imu_params.use_bias_spline = use_bias_splines;
    imu_params.bias_spline_k = bias_spline_k;
    imu_params.bias_spline_dt = bias_spline_dt;

    // setup SE2 spline solver and solve
    SE2SplineOptimizer<spline::LieSpline<lie_groups::Map<se2>>> opt;
    // SE2SplineOptimizer<spline::SOnxRnSpline<lie_groups::Map<so2xr2>>> opt;
    if(use_imu) opt.add_imu_measurements(z_imu, sqrt_W_imu, imu_params);
    if(use_rb) opt.add_range_bearing_measurements(z_land, (Eigen::Matrix2d() << 1.0/range_stdev, 0.0, 0.0, 1.0/bearing_stdev).finished());
    opt.set_landmark_truth(landmarks);
    if(use_initial_guess) 
    {
      std::vector<vec3> init_guess = get_initial_guess(init_guess_pos_pert_stdev, init_guess_ang_pert_stdev, SND, RNG);
      opt.init_spline(spline_dt, k, &init_guess);
    }
    else opt.init_spline(spline_dt, k);
    ceres::Solver::Summary summary = opt.solve();

    std::shared_ptr<spline::LieSpline<lie_groups::Map<se2>>> spline = opt.get_spline();
    // std::shared_ptr<spline::SOnxRnSpline<lie_groups::Map<so2xr2>>> spline = opt.get_spline();

    // sample optimized spline and collect results
    std::vector<double> t_samp_vec;
    t_samp_vec.push_back(spline->get_time_range().start);
    while(t_samp_vec.back() < (spline->get_time_range().end - spline_dt))
      t_samp_vec.push_back(t_samp_vec.back() + dt);
    
    spline->pre_eval(t_samp_vec, true, true, true, false, false, false);
    std::vector<se2> T_opt;
    std::vector<vec3> twist_opt, acc_opt;
    for(int i = 0; i < t_samp_vec.size(); ++i)
    {
      se2 T_samp;
      // so2xr2 T_samp;
      vec3 twist_samp, acc_samp;
      spline->get_pre_eval(i, &T_samp, &twist_samp, &acc_samp);

      // use this for se2
      T_opt.push_back(T_samp);
      twist_opt.push_back(-twist_samp);
      acc_opt.push_back(-acc_samp);

      // use this for so2xr2
      // so2 R_samp = T_samp.rotation();
      // T_opt.push_back(se2(R_samp, -(R_samp * T_samp.translation())));
      
      // vec2 v = twist_samp.head<2>();
      // vec2 a = acc_samp.head<2>();
      // mat2 om_hat = so2::hat(-twist_samp.tail<1>());

      // vec2 vel = R_samp*v;
      // vec2 acc = R_samp*a - om_hat*vel;

      // twist_opt.push_back((vec3() << vel, -twist_samp(2)).finished());
      // acc_opt.push_back((vec3() << acc, -acc_samp(2)).finished());
    }

    // get optimized imu biases
    std::vector<double> gyro_bias_opt;
    std::vector<vec2> accel_bias_opt;
    if(use_imu && est_imu_biases)
    {
      double gyro_bias_const;
      vec2 accel_bias_const;
      std::shared_ptr<spline::RnSpline<Eigen::Map<Eigen::Matrix<double, 1, 1>>, 1>> gyro_bias_spline;
      std::shared_ptr<spline::RnSpline<Eigen::Map<vec2>, 2>> accel_bias_spline;
      if(use_bias_splines)
      {
        opt.get_gyro_bias(gyro_bias_spline);
        opt.get_accel_bias(accel_bias_spline);

        gyro_bias_spline->pre_eval(t_samp_vec, true, false, false, false, false, false);
        accel_bias_spline->pre_eval(t_samp_vec, true, false, false, false, false, false);
      }
      else
      {
        opt.get_gyro_bias(&gyro_bias_const);
        opt.get_accel_bias(&accel_bias_const);
      }

      // sample imu biases
      for(int i = 0; i < t_samp_vec.size(); ++i)
      {
        double gyro_bias_samp;
        vec2 accel_bias_samp;
        if(use_bias_splines)
        {
          Eigen::Matrix<double, 1, 1> gyro_bias_samp_eig;
          gyro_bias_spline->get_pre_eval(i, &gyro_bias_samp_eig);
          accel_bias_spline->get_pre_eval(i, &accel_bias_samp);
          gyro_bias_samp = gyro_bias_samp_eig(0);
        }
        else
        {
          gyro_bias_samp = gyro_bias_const;
          accel_bias_samp = accel_bias_const;
        }
        gyro_bias_opt.push_back(gyro_bias_samp);
        accel_bias_opt.push_back(accel_bias_samp);
      }
    }
    else
    {
      for(int i = 0; i < t_samp_vec.size(); ++i)
      {
        gyro_bias_opt.push_back(0.0);
        accel_bias_opt.push_back(vec2::Zero());
      }
    }

    // log data for plotting
    if(log_results)
    {
      std::ofstream truth_file("../data/se2_sim/truth.txt");
      for(int i = 0; i < t_vec.size(); ++i)
      {
        truth_file << t_vec[i] << " " << T_ib[i].inverse().translation()(0) << " " << T_ib[i].inverse().translation()(1) << " " << T_ib[i].rotation().Log()(0) << " "
          << twist_bi_b[i](0) << " " << twist_bi_b[i](1) << " " << twist_bi_b[i](2) << " "
          << twist_dot_bi_b[i](0) << " " << twist_dot_bi_b[i](1) << " " << twist_dot_bi_b[i](2) << " " 
          << input[i](0) << " " << input[i](1) << " "
          << gyro_bias[i] << " " << accel_bias[i](0) << " " << accel_bias[i](1) << "\n";
      }

      std::ofstream opt_file("../data/se2_sim/opt.txt");
      for(int i = 0; i < t_samp_vec.size(); ++i)
      {
        opt_file << t_samp_vec[i] << " " << T_opt[i].inverse().translation()(0) << " " << T_opt[i].inverse().translation()(1) << " " << T_opt[i].rotation().Log()(0) << " "
          << twist_opt[i](0) << " " << twist_opt[i](1) << " " << twist_opt[i](2) << " "
          << acc_opt[i](0) << " " << acc_opt[i](1) << " " << acc_opt[i](2) << " "
          << gyro_bias_opt[i] << " " << accel_bias_opt[i](0) << " " << accel_bias_opt[i](1) << "\n";
      }

      std::ofstream imu_file("../data/se2_sim/imu.txt");
      for(int i = 0; i < z_gyro->size(); ++i)
      {
        imu_file << z_gyro->at(i).first << " " << z_gyro->at(i).second << " " << z_accel->at(i).second(0) << " " << z_accel->at(i).second(1) << "\n";
      }

      std::ofstream lm_file("../data/se2_sim/lm.txt");
      for(auto &lm : landmarks)
      {
        lm_file << lm(0) << " " << lm(1) << "\n";
      }

      // write optimal control point data to file for seeding in other runs
      if(write_control_points)
      {
        std::ofstream cp_file("../data/se2_sim/opt_cp.txt");
        std::shared_ptr<std::vector<lie_groups::Map<se2>>> ctrl_pts_opt = spline->get_ctrl_pts();
        // std::shared_ptr<std::vector<lie_groups::Map<so2xr2>>> ctrl_pts_opt = spline->get_ctrl_pts();
        for(int i = 0; i < ctrl_pts_opt->size(); ++i)
        {
          cp_file << ctrl_pts_opt->at(i).inverse().translation()(0) << " " << ctrl_pts_opt->at(i).inverse().translation()(1) << " " << ctrl_pts_opt->at(i).inverse().rotation().Log()(0) << "\n";
        }
      }
    }

    // compute pose, vel, input RMSE
    double pose_err = 0;
    double vel_err = 0;
    for(int i = 0; i < t_samp_vec.size(); ++i)
    {
      pose_err += (T_ib[i].inverse() * T_opt[i]).Log().norm();
      vel_err += (twist_opt[i] - twist_bi_b[i]).norm();
    }
    double pose_rmse = std::sqrt(pose_err/t_samp_vec.size());
    double vel_rmse = std::sqrt(vel_err/t_samp_vec.size());
    std::cout << "Pose, vel rmse, time, iter: " << pose_rmse << ", " << vel_rmse << ", " << summary.total_time_in_seconds << ", " << summary.iterations.size() << "\n";

    // put in vec to compute averages
    pose_rmse_vec.push_back(pose_rmse);
    vel_rmse_vec.push_back(vel_rmse);
    solve_time_vec.push_back(summary.total_time_in_seconds);
    num_iter_vec.push_back(static_cast<double>(summary.iterations.size()));
    time_per_iter_vec.push_back(solve_time_vec.back()/num_iter_vec.back());

  }

  std::cout << "Done. Avg. pose, vel, inp rmse, time, iter, time per iter: " << compute_average(pose_rmse_vec) << ", " << compute_average(vel_rmse_vec) << ", " 
            << "NA, " << compute_average(solve_time_vec) << ", " << compute_average(num_iter_vec) << ", " << compute_average(time_per_iter_vec) << "\n";

  return 0;
}