#include <vector>
#include <memory>
#include <fstream>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <type_traits>
#include <string>

#include <boost/filesystem.hpp>
#include <boost/foreach.hpp>
#define foreach BOOST_FOREACH

#include <rosbag/bag.h>
#include <rosbag/view.h>
#include <geometry_msgs/PoseStamped.h>
#include <sensor_msgs/Imu.h>
#include <kobuki_msgs/SensorState.h>
#include "spline_est/ArucoPoseList.h"

#include <Eigen/Dense>
#include <ceres/ceres.h>

#include "lie_groups/so2.hpp"
#include "lie_groups/se2.hpp"
#include "lie_groups/so3.hpp"
#include "lie_groups/se3.hpp"
#include "lie_groups/sonxrn.hpp"
#include "spline/lie_spline.hpp"
#include "spline/rn_spline.hpp"
#include "spline/sonxrn_spline.hpp"
#include "diff_flat/models/unicycle_diff_flat.h"
#include "diff_flat/estimator/se2_df_spline_optimizer.h"
#include "sim/se2spline_optimizer.hpp"

#include "utils/se2_imu_bias_params.h"

using vec2 = Eigen::Vector2d;
using vec3 = Eigen::Vector3d;
using mat2 = Eigen::Matrix2d;
using mat3 = Eigen::Matrix3d;
using so2 = lie_groups::SO2d;
using se2 = lie_groups::SE2d;
using so3 = lie_groups::SO3d;
using se3 = lie_groups::SE3d;
using so2xr2 = lie_groups::SO2xR2d;

// type of spline to use in estimation
enum SplineType
{
  R2 = 0,
  SE2 = 1,
  SO2xR2 = 2
};

#define SPLINE_TYPE 0

// run data collected from ros bag through estimator for two-wheeled robot
int main()
{
  // spline type to use
  constexpr SplineType spline_type = static_cast<SplineType>(SPLINE_TYPE);

  // estimation parameters
  bool use_imu = true;
  bool use_input = false;
  bool use_rb = true;
  int spline_k = 6;
  double spline_dt = 0.1;

  // accelerometer has a butt ton of noise from rolling on carpet
  // low pass filter the data
  bool low_pass_filter_accel = false;
  double lpf_alpha = 0.3;

  double sample_time_step = 0.01; // time step for sampling optimized spline to log results

  // model parameters
  double wheel_radius = 0.035; 
  double wheel_base = 0.23;
  // get these from stampe
  double wheel_coeff_r = 0.042;//0.0458;
  double wheel_coeff_l = 0.042;//0.0446;
  mat2 wheel_K = (1.0/wheel_radius) * (Eigen::Matrix2d() << wheel_coeff_r, wheel_base/2.0*wheel_coeff_r,
                                                            wheel_coeff_l, -wheel_base/2.0*wheel_coeff_l).finished();
  vec2 p_cw_w = (vec2() << 0.149037, 0.0540263).finished();
  se2 T_c_w = se2();//se2(so2(), p_cw_w);

  // set up covariance parameters
  mat2 sigma_input = (mat2() << 0.0001,   0.0,
                                  0.0, 0.0001).finished();
  mat3 sigma_imu = (vec3() << 1.4e-03, 1.0e-01, 6.0e-04).finished().asDiagonal();
  // mat3 sigma_imu = (vec3() << 1.0e-01, 1.0e-01, 2.5e-03).finished().asDiagonal();
  mat2 sigma_rb = (vec2() << 0.003, 0.001).finished().asDiagonal();
  mat2 sigma_vom = wheel_K.inverse() * sigma_input * wheel_K.inverse().transpose();

  // compute sqrt_W
  Eigen::LLT<mat3> imu_chol(sigma_imu.inverse());
  assert(imu_chol.info() == Eigen::Success);
  mat3 sqrt_W_imu = imu_chol.matrixL().transpose();

  // this is only used if est_use_const_pose_cov == true
  Eigen::LLT<mat2> rb_chol(sigma_rb.inverse());
  assert(rb_chol.info() == Eigen::Success);
  mat2 sqrt_W_rb = rb_chol.matrixL().transpose();

  Eigen::LLT<mat2> inp_chol(sigma_vom.inverse());
  assert(inp_chol.info() == Eigen::Success);
  mat2 sqrt_W_inp = inp_chol.matrixL().transpose();

  int num_landmarks = 10; // number of aruco tags used in data collection
                         // tag ids are assumed to be 0 through num_landmarks - 1

  // set up estimator
  utils::SE2IMUBiasParams imu_params;
  imu_params.est_bias = true;
  imu_params.use_bias_spline = false;
  imu_params.bias_spline_k = 4;
  imu_params.bias_spline_dt = 5.0;

  // log parameters
  bool log_results = true;
#if SPLINE_TYPE == 0
  std::string log_directory;
  if(use_input) log_directory = "../data/se2_df_hw_inp/";
  else log_directory = "../data/se2_df_hw_no_inp/";
#else
  std::string log_directory = "../data/se2_hw/";
#endif

  // read rosbag to get measurement data, landmark poses, and robot truth (from motion capture)
  std::shared_ptr<std::vector<std::pair<double, Eigen::Vector3d>>> z_imu(new std::vector<std::pair<double, Eigen::Vector3d>>);
  // each element is an image, with a vector of landmarks seen and a landmark id
  std::shared_ptr<std::vector<std::pair<double, std::vector<std::pair<int, vec2>>>>> z_land(new 
                              std::vector<std::pair<double, std::vector<std::pair<int, vec2>>>>);
  // input "measurement" vector
  std::shared_ptr<std::vector<std::pair<double, vec2>>> z_inp(new std::vector<std::pair<double, vec2>>);
  std::vector<vec2> lm_positions(num_landmarks);
  std::vector<bool> lm_initialized(num_landmarks, false); // don't overwrite landmark positions that have already been initialized
  std::vector<std::pair<double, se2>> T_im; // poses from motion capture

  std::vector<std::pair<double, vec2>> true_inputs; // motor pwm values

  // read rosbag
  std::string bag_file = "/home/jake/rosbags/turtlebot/fig8_1aruco.bag";
  rosbag::Bag bag;
  bag.open(bag_file, rosbag::bagmode::Read);

  std::vector<std::string> topics;
  topics.push_back("/aruco_poses"); // poses of landmarks in camera frame
  topics.push_back("/camera/imu"); // imu data
  topics.push_back("/mobile_base/sensors/core"); // contains input data
  topics.push_back("/raph_enu"); // mocap turtlebot pose
  for(int i = 0; i < num_landmarks; ++i) topics.push_back("/aruco" + std::to_string(i) + "_enu"); // aruco tag poses

  rosbag::View view(bag, rosbag::TopicQuery(topics));

  // desired bag start and end data collection period (zero referenced)
  double data_start_time = 20.0;
  double data_end_time = 48.0;
  double bag_start_time = view.getBeginTime().toSec();
  double mocap_start_time = -1.0;

  foreach(rosbag::MessageInstance const m, view)
  {
    if(m.getTime().toSec() < bag_start_time + data_start_time || m.getTime().toSec() > bag_start_time + data_end_time) continue;

    if(m.getTopic() == topics[0]) // aruco poses in camera frame
    {
      spline_est::ArucoPoseList::ConstPtr msg = m.instantiate<spline_est::ArucoPoseList>();
      double timestamp = msg->header.stamp.toSec() - bag_start_time;
      std::vector<std::pair<int, vec2>> visible_landmarks;
      for(auto const& pose_msg : msg->aruco_poses)
      {
        vec3 trans = (vec3() << pose_msg.pose.position.x, pose_msg.pose.position.y, pose_msg.pose.position.z).finished();
        double range = std::sqrt(trans(2)*trans(2) + trans(0)*trans(0));
        // double bearing = std::atan2(-trans(0), trans(2));
        double bearing = std::atan2(trans(0), trans(2)); // use when camera is upside down
        visible_landmarks.push_back(std::make_pair(pose_msg.id, (vec2() << range, bearing).finished()));
      }
      z_land->push_back(std::make_pair(timestamp, visible_landmarks));
    }

    if(m.getTopic() == topics[1]) // imu
    {
      sensor_msgs::Imu::ConstPtr msg = m.instantiate<sensor_msgs::Imu>();
      double timestamp = msg->header.stamp.toSec() - bag_start_time;
      // vec3 imu_meas = (vec3() << msg->linear_acceleration.z, -msg->linear_acceleration.x, -msg->angular_velocity.y).finished();
      vec3 imu_meas = (vec3() << msg->linear_acceleration.z, msg->linear_acceleration.x, msg->angular_velocity.y).finished(); // use when camera is upside down
      z_imu->push_back(std::make_pair(timestamp, imu_meas));
    }

    if(m.getTopic() == topics[2]) // inputs
    {
      kobuki_msgs::SensorState::ConstPtr msg = m.instantiate<kobuki_msgs::SensorState>();
      double timestamp = msg->header.stamp.toSec() - bag_start_time;
      vec2 inp_meas = (vec2() << static_cast<double>(msg->right_pwm)/100.0, static_cast<double>(msg->left_pwm)/100.0).finished();
      vec2 vom = wheel_K.inverse() * inp_meas;
      z_inp->push_back(std::make_pair(timestamp, vom));

      true_inputs.push_back(std::make_pair(timestamp, inp_meas));
    }

    if(m.getTopic() == topics[3]) // mocap turtlebot pose
    {
      geometry_msgs::PoseStamped::ConstPtr msg = m.instantiate<geometry_msgs::PoseStamped>();
      if(mocap_start_time == -1.0) mocap_start_time = msg->header.stamp.toSec();

      Eigen::Quaterniond quat(msg->pose.orientation.w, msg->pose.orientation.x, msg->pose.orientation.y, msg->pose.orientation.z);
      vec3 trans = (vec3() << msg->pose.position.x, msg->pose.position.y, msg->pose.position.z).finished();
      so2 R_im = so2::Exp((Eigen::Matrix<double, 1, 1>() << so3(quat).inverse().Log()(2)).finished());
      se2 T = se2(R_im, -(R_im * trans.head<2>()));
      T_im.push_back(std::make_pair(msg->header.stamp.toSec() - mocap_start_time, T));
    }

    for(int i = 0; i < num_landmarks; ++i)
    {
      if(m.getTopic() == topics[i+4] && !lm_initialized[i])
      {
        geometry_msgs::PoseStamped::ConstPtr msg = m.instantiate<geometry_msgs::PoseStamped>();
        vec3 trans = (vec3() << msg->pose.position.x, msg->pose.position.y, msg->pose.position.z).finished();
        lm_positions[i] = trans.head<2>();
      }
    }
  }
  bag.close();

  // low pass filter the accelerometer data
  if(low_pass_filter_accel)
  {
    vec2 accel_last = vec2::Zero();
    for(int i = 0; i < z_imu->size(); ++i)
    {
      z_imu->at(i).second.head<2>() = lpf_alpha * z_imu->at(i).second.head<2>() + (1.0-lpf_alpha) * accel_last;
      accel_last = z_imu->at(i).second.head<2>();
    }
  }

  // declare estimator and spline type
  // There's gotta be a better way than this
  typedef std::conditional<spline_type == SplineType::R2, diff_flat::SE2DFSplineOptimizer,
          std::conditional<spline_type == SplineType::SE2, SE2SplineOptimizer<spline::LieSpline<lie_groups::Map<se2>>>,
          SE2SplineOptimizer<spline::SOnxRnSpline<lie_groups::Map<so2xr2>>>>::type>::type EstT;
  typedef std::conditional<spline_type == SplineType::R2, spline::RnSpline<Eigen::Map<vec2>, 2>,
          std::conditional<spline_type == SplineType::SE2, spline::LieSpline<lie_groups::Map<se2>>,
          spline::SOnxRnSpline<lie_groups::Map<so2xr2>>>::type>::type SplineT;

  std::unique_ptr<EstT> est(new EstT());

  if(use_imu) est->add_imu_measurements(z_imu, sqrt_W_imu, imu_params);
  if(use_rb) est->add_range_bearing_measurements(z_land, sqrt_W_rb);
#if SPLINE_TYPE == 0
  if(use_input) est->add_input_measurements(z_inp, sqrt_W_inp, false);
#endif
  est->set_landmark_truth(lm_positions);

  est->init_spline(spline_dt, spline_k);
#if SPLINE_TYPE == 0
  // because inputs are at velocity level, we don't need to know any of the parameters
  est->init_uni_model(diff_flat::UnicycleParams(0.0, 0.0, 0.0, 0.0));
#endif

  // solve the problem
  ceres::Solver::Summary summary = est->solve();
  std::shared_ptr<SplineT> spline = est->get_spline();

  // create time vector for sampling results
  std::vector<double> t_samp_vec;
  t_samp_vec.push_back(spline->get_time_range().start);
  while(t_samp_vec.back() < (spline->get_time_range().end - spline_dt))
    t_samp_vec.push_back(t_samp_vec.back() + sample_time_step);

  spline->pre_eval(t_samp_vec, true, true, true, false, false, false);

  // sample optimized splines
  std::vector<se2> T_opt;
  std::vector<vec3> twist_opt;
  std::vector<vec2> inp_opt;
#if SPLINE_TYPE == 0
  std::shared_ptr<diff_flat::UnicycleDiffFlat> uni_model = est->get_uni_model();
  for(int i = 0; i < t_samp_vec.size(); ++i)
  {
    vec2 pos_samp, vel_samp, acc_samp;
    spline->get_pre_eval(i, &pos_samp, &vel_samp, &acc_samp);

    se2 T_samp = uni_model->eval_pose(pos_samp, vel_samp).inverse();

    double v_samp = uni_model->eval_vel(vel_samp);
    double om_samp = uni_model->eval_ang_vel(vel_samp, acc_samp);
    vec3 twist_samp = T_c_w.Ad() * (vec3() << v_samp, 0.0, om_samp).finished();

    T_opt.push_back(T_c_w * T_samp);
    twist_opt.push_back(twist_samp);
    inp_opt.push_back(wheel_K * (vec2() << v_samp, om_samp).finished());
  }
#elif SPLINE_TYPE == 1
  for(int i = 0; i < t_samp_vec.size(); ++i)
  {
    se2 T_samp;
    vec3 twist_samp;
    spline->get_pre_eval(i, &T_samp, &twist_samp);

    T_opt.push_back(T_c_w * T_samp);
    twist_opt.push_back(T_c_w.Ad() * (-twist_samp));
    inp_opt.push_back(vec2::Zero());
  }
#elif SPLINE_TYPE == 2
  for(int i = 0; i < t_samp_vec.size(); ++i)
  {
    so2xr2 T_samp;
    vec3 twist_samp;
    spline->get_pre_eval(i, &T_samp, &twist_samp);

    so2 R_samp = T_samp.rotation();
    T_opt.push_back(T_c_w * se2(R_samp, -(R_samp * T_samp.translation())));
    
    vec2 v = twist_samp.head<2>();
    vec2 vel = R_samp*v;

    twist_opt.push_back(T_c_w.Ad() * (vec3() << vel, -twist_samp(2)).finished());
    inp_opt.push_back(vec2::Zero());
  }
#endif

  // get optimized imu biases
  std::vector<double> gyro_bias_opt;
  std::vector<vec2> accel_bias_opt;
  if(use_imu && imu_params.est_bias)
  {
    double gyro_bias_const;
    vec2 accel_bias_const;
    std::shared_ptr<spline::RnSpline<Eigen::Map<Eigen::Matrix<double, 1, 1>>, 1>> gyro_bias_spline;
    std::shared_ptr<spline::RnSpline<Eigen::Map<vec2>, 2>> accel_bias_spline;
    if(imu_params.use_bias_spline)
    {
      est->get_gyro_bias(gyro_bias_spline);
      est->get_accel_bias(accel_bias_spline);

      gyro_bias_spline->pre_eval(t_samp_vec, true, false, false, false, false, false);
      accel_bias_spline->pre_eval(t_samp_vec, true, false, false, false, false, false);
    }
    else
    {
      est->get_gyro_bias(&gyro_bias_const);
      est->get_accel_bias(&accel_bias_const);
    }

    // sample imu biases
    for(int i = 0; i < t_samp_vec.size(); ++i)
    {
      double gyro_bias_samp;
      vec2 accel_bias_samp;
      if(imu_params.use_bias_spline)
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
    boost::filesystem::path dir(log_directory);
    if(!boost::filesystem::exists(dir))
    {
      std::cout << "Creating folder " << log_directory << "\n";
      if(!boost::filesystem::create_directory(log_directory))
        std::cout << "Couldn't create the folder!\n";
    }

    std::ofstream truth_file(log_directory + "truth.txt");
    for(int i = 0; i < T_im.size(); ++i)
    {
      vec3 twist_mi_m = i == 0 ? (vec3::Zero()).eval() : (-1.0/0.01 * (T_im[i].second * T_im[i-1].second.inverse()).Log()).eval();
      truth_file << T_im[i].first << " " << T_im[i].second.inverse().translation()(0) << " " << T_im[i].second.inverse().translation()(1) << " " << T_im[i].second.rotation().Log()(0) << " "
        << twist_mi_m(0) << " " << twist_mi_m(1) << " " << twist_mi_m(2) << "\n";
    }

    std::ofstream inp_file(log_directory + "inp.txt");
    for(int i = 0; i < true_inputs.size(); ++i)
    {
      inp_file << true_inputs[i].first << " " << true_inputs[i].second(0) << " " << true_inputs[i].second(1) << "\n";
    }

    std::ofstream opt_file(log_directory + "opt.txt");
    for(int i = 0; i < t_samp_vec.size(); ++i)
    {
      opt_file << t_samp_vec[i] << " " << T_opt[i].inverse().translation()(0) << " " << T_opt[i].inverse().translation()(1) << " " << T_opt[i].rotation().Log()(0) << " "
        << twist_opt[i](0) << " " << twist_opt[i](1) << " " << twist_opt[i](2) << " "
        << inp_opt[i](0) << " " << inp_opt[i](1) << " "
        << gyro_bias_opt[i] << " " << accel_bias_opt[i](0) << " " << accel_bias_opt[i](1) << "\n";
    }

    std::ofstream imu_file(log_directory + "imu.txt");
    for(int i = 0; i < z_imu->size(); ++i)
    {
      imu_file << z_imu->at(i).first << " " << z_imu->at(i).second(2) << " " << z_imu->at(i).second(0) << " " << z_imu->at(i).second(1) << "\n";
    }

    std::ofstream lm_file(log_directory + "lm.txt");
    for(auto &lm : lm_positions)
    {
      lm_file << lm(0) << " " << lm(1) << "\n";
    }
  }

  // compute pose RMSE
  double pose_err = 0.0;
  for(int i = 0; i < T_im.size(); ++i) pose_err += (T_im[i].second.inverse() * T_opt[i]).Log().norm();
  std::cout << "Pose rmse, solve time, iter: " << std::sqrt(pose_err/T_im.size()) << ", " << summary.total_time_in_seconds << ", " << summary.iterations.size() << "\n";

  return 0;
}