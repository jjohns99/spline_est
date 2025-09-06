#include <vector>
#include <iostream>
#include <fstream>
#include <cmath>
#include <random>
#include <time.h>
#include <string>
#include <sstream>
#include <iomanip>

#include <boost/filesystem.hpp>

#include <Eigen/Dense>
#include <ceres/ceres.h>

#include "lie_groups/se2.hpp"
#include "spline/rn_spline.hpp"
#include "diff_flat/models/unicycle_diff_flat.h"
#include "diff_flat/estimator/se2_df_spline_optimizer.h"

#include "utils/se2_imu_bias_params.h"

using se2 = lie_groups::SE2d;
using vec2 = Eigen::Vector2d;
using vec3 = Eigen::Vector3d;

std::vector<vec2> get_initial_guess(double pert_stdev, std::normal_distribution<>& SND, std::mt19937& RNG)
{
  std::vector<vec2> ctrl_pts;
  std::ifstream ctrl_pt_file("../data/se2_sim/opt_cp.txt");

  double tx, ty, th;
  while(ctrl_pt_file >> tx && ctrl_pt_file >> ty && ctrl_pt_file >> th)
    ctrl_pts.push_back((vec2() << tx + pert_stdev*SND(RNG), ty + pert_stdev*SND(RNG)).finished());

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
  const bool use_input = false;

  const bool est_imu_biases = false;
  const bool use_bias_splines = true;
  const int bias_spline_k = 4;
  const double bias_spline_dt = 0.5;

  // Note: if using initial guess, spline parameters (k, dt)
  //       have to match initial guess spline parameters or
  //       this will segfault
  const bool use_initial_guess = false;
  const double init_guess_pert_stdev = 0.3;
  const int num_runs = 1;
  std::vector<double> pose_rmse_vec, vel_rmse_vec, inp_rmse_vec, solve_time_vec,
                      num_iter_vec, time_per_iter_vec;

  const bool log_results = true;
  std::ostringstream stream;
  stream << std::fixed;
  stream << std::setprecision(2);
  stream << "../data/se2_df_sim/F" << force_offset << "_T" << torque_offset << "/";
  const std::string log_folder = stream.str();
  // std::cout << log_folder << "\n";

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
    // each element is an image, with a vector of landmarks seen and a landmark id
    std::shared_ptr<std::vector<std::pair<double, std::vector<std::pair<int, vec2>>>>> z_land(new 
                                std::vector<std::pair<double, std::vector<std::pair<int, vec2>>>>);
    // input "measurement" vector
    std::shared_ptr<std::vector<std::pair<double, vec2>>> z_ft(new std::vector<std::pair<double, vec2>>);

    // set sim initial conditions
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

    // ensure that measurements are received at the first time step
    double last_imu_update = -imu_period - dt;
    double last_ft_update = -ft_period - dt;
    double last_landmark_update = -landmark_meas_period - dt;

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
      if(t - last_imu_update > imu_period)
      {
        z_gyro->push_back(std::make_pair(t, twist(2) + gyro_bias.back() + gyro_stdev*SND(RNG)));
        z_accel->push_back(std::make_pair(t, F/m + accel_bias.back() + accel_stdev*(vec2() << SND(RNG), SND(RNG)).finished()));
        last_imu_update = t;
      }

      // get input measurements
      if(t - last_ft_update > ft_period)
      {
        z_ft->push_back(std::make_pair(t, (vec2() << f, tau).finished()));
        last_ft_update = t;
      }

      // get landmark range/bearing measurements
      if(t - last_landmark_update > landmark_meas_period)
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
    diff_flat::SE2DFSplineOptimizer opt;
    if(use_imu) opt.add_imu_measurements(z_imu, sqrt_W_imu, imu_params);
    if(use_rb) opt.add_range_bearing_measurements(z_land, (Eigen::Matrix2d() << 1.0/range_stdev, 0.0, 0.0, 1.0/bearing_stdev).finished());
    if(use_input) opt.add_input_measurements(z_ft, (Eigen::Matrix2d() << 1.0/force_stdev, 0.0, 0.0, 1.0/torque_stdev).finished());
    opt.set_landmark_truth(landmarks);
    if(use_initial_guess) 
    {
      std::vector<vec2> init_guess = get_initial_guess(init_guess_pert_stdev, SND, RNG);
      opt.init_spline(spline_dt, k, &init_guess);
    }
    else opt.init_spline(spline_dt, k);
    opt.init_uni_model(diff_flat::UnicycleParams(m, J, lin_drag_coeff, rot_drag_coeff));
    ceres::Solver::Summary summary = opt.solve();

    std::shared_ptr<spline::RnSpline<Eigen::Map<vec2>, 2>> spline = opt.get_spline();
    std::shared_ptr<diff_flat::UnicycleDiffFlat> uni_model = opt.get_uni_model();

    // sample optimized spline and collect results
    std::vector<double> t_samp_vec;// = t_vec;
    t_samp_vec.push_back(spline->get_time_range().start);
    while(t_samp_vec.back() < (spline->get_time_range().end - spline_dt))
      t_samp_vec.push_back(t_samp_vec.back() + dt);
    
    spline->pre_eval(t_samp_vec, true, true, true, false, false, false);
    std::vector<se2> T_opt;
    std::vector<vec3> twist_opt, acc_opt;
    std::vector<vec2> ft_opt;
    for(int i = 0; i < t_samp_vec.size(); ++i)
    {
      vec2 pos_samp, vel_samp, acc_samp, jerk_samp;
      spline->get_pre_eval(i, &pos_samp, &vel_samp, &acc_samp);
      spline->eval_d3(t_samp_vec[i], &jerk_samp);

      se2 T_samp = uni_model->eval_pose(pos_samp, vel_samp).inverse();

      double v_samp = uni_model->eval_vel(vel_samp);
      double om_samp = uni_model->eval_ang_vel(vel_samp, acc_samp);
      vec3 twist_samp = (vec3() << v_samp, 0.0, om_samp).finished();

      double a_samp = uni_model->eval_acc(vel_samp, acc_samp);
      double alph_samp = uni_model->eval_ang_acc(vel_samp, acc_samp, jerk_samp);
      vec3 twist_dot_samp = (vec3() << a_samp, 0.0, alph_samp).finished();

      double force_samp = uni_model->eval_force(vel_samp, acc_samp);
      double torque_samp = uni_model->eval_torque(vel_samp, acc_samp, jerk_samp);
      vec2 ft_samp = (vec2() << force_samp, torque_samp).finished();

      T_opt.push_back(T_samp);
      twist_opt.push_back(twist_samp);
      acc_opt.push_back(twist_dot_samp);
      ft_opt.push_back(ft_samp);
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
      boost::filesystem::path dir(log_folder);
      if(!boost::filesystem::exists(dir))
      {
        std::cout << "Creating folder " << log_folder << "\n";
        if(!boost::filesystem::create_directory(log_folder))
          std::cout << "Couldn't create the folder!\n";
      }

      std::ofstream truth_file(log_folder + "truth.txt");
      for(int i = 0; i < t_vec.size(); ++i)
      {
        truth_file << t_vec[i] << " " << T_ib[i].inverse().translation()(0) << " " << T_ib[i].inverse().translation()(1) << " " << T_ib[i].rotation().Log()(0) << " "
          << twist_bi_b[i](0) << " " << twist_bi_b[i](1) << " " << twist_bi_b[i](2) << " "
          << twist_dot_bi_b[i](0) << " " << twist_dot_bi_b[i](1) << " " << twist_dot_bi_b[i](2) << " " 
          << input[i](0) << " " << input[i](1) << " "
          << gyro_bias[i] << " " << accel_bias[i](0) << " " << accel_bias[i](1) << "\n";
      }

      std::ofstream opt_file(log_folder + "opt.txt");
      for(int i = 0; i < t_samp_vec.size(); ++i)
      {
        opt_file << t_samp_vec[i] << " " << T_opt[i].inverse().translation()(0) << " " << T_opt[i].inverse().translation()(1) << " " << T_opt[i].rotation().Log()(0) << " "
          << twist_opt[i](0) << " " << twist_opt[i](1) << " " << twist_opt[i](2) << " "
          << acc_opt[i](0) << " " << acc_opt[i](1) << " " << acc_opt[i](2) << " " << ft_opt[i](0) << " " << ft_opt[i](1) << " "
          << gyro_bias_opt[i] << " " << accel_bias_opt[i](0) << " " << accel_bias_opt[i](1) << "\n";
      }

      std::ofstream imu_file(log_folder + "imu.txt");
      for(int i = 0; i < z_gyro->size(); ++i)
      {
        imu_file << z_gyro->at(i).first << " " << z_gyro->at(i).second << " " << z_accel->at(i).second(0) << " " << z_accel->at(i).second(1) << "\n";
      }

      std::ofstream lm_file(log_folder + "lm.txt");
      for(auto &lm : landmarks)
      {
        lm_file << lm(0) << " " << lm(1) << "\n";
      }
    }

    // compute pose, vel, input RMSE
    double pose_err = 0;
    double vel_err = 0;
    double inp_err = 0;
    for(int i = 0; i < t_samp_vec.size(); ++i)
    {
      pose_err += (T_ib[i].inverse() * T_opt[i]).Log().norm();
      vel_err += (twist_opt[i] - twist_bi_b[i]).norm();
      inp_err += (ft_opt[i] - input[i]).norm();
    }
    double pose_rmse = std::sqrt(pose_err/t_samp_vec.size());
    double vel_rmse = std::sqrt(vel_err/t_samp_vec.size());
    double inp_rmse = std::sqrt(inp_err/t_samp_vec.size());
    std::cout << "Pose, vel, inp rmse, time, iter: " << pose_rmse << ", " << vel_rmse << ", " << inp_rmse << ", " << summary.total_time_in_seconds << ", " << summary.iterations.size() << "\n";

    if(pose_rmse > 0.15)
    {
      std::cout << "Skipping!\n";
      run--;
      continue;
    }

    // put in vec to compute averages
    pose_rmse_vec.push_back(pose_rmse);
    vel_rmse_vec.push_back(vel_rmse);
    inp_rmse_vec.push_back(inp_rmse);
    solve_time_vec.push_back(summary.total_time_in_seconds);
    num_iter_vec.push_back(static_cast<double>(summary.iterations.size()));
    time_per_iter_vec.push_back(solve_time_vec.back()/num_iter_vec.back());
  }

  std::cout << "Done. Avg. pose, vel, inp rmse, time, iter, time per iter: " << compute_average(pose_rmse_vec) << ", " << compute_average(vel_rmse_vec) << ", " 
            << compute_average(inp_rmse_vec) << ", " << compute_average(solve_time_vec) << ", " << compute_average(num_iter_vec) << ", " << compute_average(time_per_iter_vec) << "\n";

  return 0;
}