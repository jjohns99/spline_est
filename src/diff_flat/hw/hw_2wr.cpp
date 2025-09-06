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

#include "lie_groups/so3.hpp"
#include "lie_groups/se3.hpp"
#include "lie_groups/se2.hpp"
#include "spline/rn_spline.hpp"
#include "diff_flat/models/two_wheel_robot.h"
#include "diff_flat/estimator/estimator_2wr.h"
#include "diff_flat/estimator/estimator_2wr_se2.hpp"
#include "diff_flat/estimator/estimator_2wr_se3.hpp"
#include "diff_flat/estimator/estimator_2wr_gtsam.h"
#include "utils/fit_rn_spline_to_samples.hpp"

using vec2 = Eigen::Vector2d;
using vec3 = Eigen::Vector3d;
using vec6 = Eigen::Matrix<double, 6, 1>;
using mat2 = Eigen::Matrix2d;
using mat3 = Eigen::Matrix3d;
using mat4 = Eigen::Matrix<double, 4, 4>;
using mat6 = Eigen::Matrix<double, 6, 6>;
using se2 = lie_groups::SE2d;
using so3 = lie_groups::SO3d;
using se3 = lie_groups::SE3d;
using so2xr2 = lie_groups::SO2xR2d;
using so3xr3 = lie_groups::SO3xR3d;

// type of spline to use in estimation
enum SplineType
{
  R2 = 0,
  SE2 = 1,
  SO2xR2 = 2,
  SE3 = 3,
  SO3xR3 = 4,
  DISCRETE = 5
};

#define SPLINE_TYPE 0

se3 embed_se2_to_se3(se2 T2, double height)
{
  so3 R3 = so3(0.0, 0.0, T2.rotation().Log()(0));
  return se3(R3, (vec3() << T2.translation(), height).finished());
}

// run data collected from ros bag through estimator for dynamic calibration
// of a hardware two-wheeled robot (e.g. turtlebot, robot vacuum, etc.)
int main()
{
  // spline type to use
  constexpr SplineType spline_type = static_cast<SplineType>(SPLINE_TYPE);

  // estimation parameters
  bool use_imu = true;
  bool use_input = false;
  bool use_cam = true;
  bool use_const_pose_cov = false;
  int spline_k = 6;
  double spline_dt = 0.2; //0.05;

  // choose whether to find a good initialization using less control points first
  // this is especially helpful during calibration
  bool init_with_small_spline = false;
  int small_spline_k = 6;
  double small_spline_dt = 1.0;

  // calibrate transformation from camera to mocap frame, for plotting and truth comparison
  // if false, guess values will be used for comparison
  bool calibrate_mocap_cam_tx = false;
  se3 T_c_m_guess = se3((mat4() <<  -0.0918915,   0.0221895,    0.995522,    0.167637,
                                     -0.995735,  0.00615661,  -0.0920485,    0.123103,
                                   -0.00817155,   -0.999735,   0.0215291,   -0.190956,
                                           0.0,         0.0,         0.0,         1.0).finished());
  double dt_mocap_guess = -0.0310;

  // time step for sampling optimized spline to log results
  double sample_time_step = 0.01; 

  // model parameters
  double wheel_radius = 0.035; 
  double wheel_base = 0.23;

  // set up covariance parameters
  // these work on turtle2aruco.bag
  // mat3 sigma_gyro = (vec3() << 1.0e-04, 1.0e-04, 1.0e-04).finished().asDiagonal();
  // mat3 sigma_accel = (vec3() << 1.0e-03, 1.0e-03, 1.0e-03).finished().asDiagonal();
  // mat6 sigma_lm_const = (vec6() << 0.0004, 0.0004, 0.0016, std::pow(3.0*M_PI/180.0,2), 
  //                                 std::pow(3.0*M_PI/180.0,2), std::pow(3.0*M_PI/180.0,2)).finished().asDiagonal();
  // mat2 sigma_input = (mat2() << 0.001,   0.0,
  //                                 0.0, 0.001).finished();
  // mat2 sigma_cam_pix = (mat2() << 1.0, 0.0,
  //                                 0.0, 1.0).finished();

  mat3 sigma_gyro = (vec3() << 1.0e-04, 1.0e-04, 1.0e-04).finished().asDiagonal();
  mat3 sigma_accel = (vec3() << 1.0e-03, 1.0e-03, 1.0e-03).finished().asDiagonal();
  mat6 sigma_lm_const = (vec6() << 0.0004, 0.0004, 0.0016, std::pow(3.0*M_PI/180.0,2), 
                                  std::pow(3.0*M_PI/180.0,2), std::pow(3.0*M_PI/180.0,2)).finished().asDiagonal();
  mat2 sigma_input = 0.01*(mat2() << 0.000001,   0.0,
                                  0.0, 0.000001).finished();
  mat2 sigma_cam_pix = (mat2() << 0.25, 0.0,
                                  0.0, 0.25).finished();

    // compute sqrt_W
  Eigen::LLT<mat6> imu_chol((mat6() << sigma_gyro.inverse(), mat3::Zero(),
                                       mat3::Zero(), sigma_accel.inverse()).finished());
  assert(imu_chol.info() == Eigen::Success); // will fail if cov isn't positive definite
  mat6 sqrt_W_imu = imu_chol.matrixL().transpose();

  // this is only used if est_use_const_pose_cov == true
  Eigen::LLT<mat6> lm_chol(sigma_lm_const.inverse());
  assert(lm_chol.info() == Eigen::Success); // will fail if cov isn't positive definite
  mat6 sqrt_W_lm = lm_chol.matrixL().transpose();

  Eigen::LLT<mat2> inp_chol(sigma_input.inverse());
  assert(inp_chol.info() == Eigen::Success); // will fail if cov isn't positive definite
  mat2 sqrt_W_inp = inp_chol.matrixL().transpose();

  // precalibrated parameters and initial guesses
  // se3 T_c_w_init = se3();
  // double dt_input_init = 0.0;
  // vec3 gyro_bias_init = vec3::Zero();
  // vec3 accel_bias_init = vec3::Zero();
  // vec2 k_wheel_init = (vec2() << 0.5, 0.5).finished();

  se3 T_c_w_init = se3(so3::Exp((vec3() << -1.1801681607496266, 1.2268295312333515, -1.2404444419715062).finished()),
                            (vec3() << 0.13508284615384614, 0.130816, 0.19392269230769232).finished());
  double dt_input_init = 0.028818899999999998;
  vec3 gyro_bias_init = vec3::Zero();
  vec3 accel_bias_init = vec3::Zero();
  vec2 k_wheel_init = (vec2() << 0.0439477076923077, 0.042704361538461535).finished();

  se3 T_b_c = se3((mat4() <<  0.9999005,  0.00479003,  0.01326819,  0.01571363,
                            -0.00506716,  0.99976806,  0.02093217, -0.00533074,
                            -0.01316484, -0.02099732,  0.99969285, -0.01824329,
                                    0.0,         0.0,         0.0,         1.0).finished()); // precalibrated using kalibr
  mat3 cam_mat = (mat3() << 607.5391406321571, 0.0, 312.5832809272231,
                            0.0, 607.9870929546429, 241.2563459076099,
                            0.0, 0.0, 1.0).finished();
  double aruco_side_length = 0.186;

  int num_landmarks = 10; // number of aruco tags used in data collection
                         // tag ids are assumed to be 0 through num_landmarks - 1

  // this is needed if using se3 or so3xr3 splines to plot estimated poses
  // of suspected wheel frame (camera frame poses will likely be more accurate)
  se3 T_w_b_guess = (T_c_w_init * T_b_c).inverse();

  so3 R_w_b_guess = so3((mat3() << 0.999983, -0.000422299,  -0.00584237,
                                -0.00231843,     0.887414,    -0.460968,
                                 0.00537927,     0.460973,     0.887398).finished());

  // set up estimator
  diff_flat::Estimator2WRParams est_params;
  est_params.est_cam_ext = false;
  est_params.est_imu_ext = false;
  est_params.est_wheel_constants = false;
  est_params.est_inp_time_offset = false;
  est_params.bound_inp_time_offset = false;
  est_params.use_precalibrated_imu_cam_transformation = est_params.est_cam_ext && true;
  est_params.g = 9.805;
  est_params.use_bias_splines = false;
  est_params.bias_spline_k = 4;
  est_params.bias_spline_dt = 0.25;
  est_params.R_w_b = R_w_b_guess;
  est_params.T_c_w = T_c_w_init;
  est_params.dt_input = dt_input_init;
  est_params.gyro_bias = gyro_bias_init;
  est_params.accel_bias = accel_bias_init;
  est_params.T_b_c = T_b_c;
  est_params.cam_mat = cam_mat;
  est_params.aruco_side_length = aruco_side_length;

  // log parameters
  bool log_results = true;
  std::string log_directory = "../data/hw_2wr/";

  // read rosbag to get measurement data, landmark poses, and robot truth (from motion capture)
  std::shared_ptr<std::vector<std::pair<double, vec6>>> z_imu(new std::vector<std::pair<double, vec6>>);
  std::shared_ptr<std::vector<std::pair<double, std::vector<std::pair<int, se3>>>>> z_land(new 
                              std::vector<std::pair<double, std::vector<std::pair<int, se3>>>>);
  std::shared_ptr<std::vector<std::pair<double, vec2>>> z_inp(new std::vector<std::pair<double, vec2>>);
  std::vector<lie_groups::SE3d> lm_poses(num_landmarks);
  std::vector<bool> lm_initialized(num_landmarks, false); // don't overwrite landmark poses that have already been initialized
  std::vector<std::pair<double, lie_groups::SE3d>> T_im; // poses from motion capture

  // read rosbag
  std::string bag_file = "/home/jake/rosbags/turtlebot/calib3aruco.bag";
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
  // turtle2aruco.bag
  // double data_start_time = 3.0;
  // double data_end_time = 22.0;

  // calib0aruco.bag
  // double data_start_time = 2.2;
  // double data_end_time = 17.2;

  // calib1aruco.bag
  // double data_start_time = 2.0;
  // double data_end_time = 18.0;

  // calib2aruco.bag
  // double data_start_time = 2.0;
  // double data_end_time = 18.0;

  // // calib3aruco.bag
  // used this one for post-calib. Need to start at 7s because gtsam fails at 4.8
  double data_start_time = 7.0;//2.0;
  double data_end_time = 16.0;//18.0;

  // // calib4aruco.bag
  // double data_start_time = 2.5;
  // double data_end_time = 16.5;

  // calib5aruco.bag
  // double data_start_time = 1.5;
  // double data_end_time = 15.5;

  // calib6aruco.bag
  // double data_start_time = 2.0;
  // double data_end_time = 17.0;

  // // calib7aruco.bag
  // double data_start_time = 2.5;
  // double data_end_time = 19.5;

  // // calib8aruco.bag
  // double data_start_time = 2.3;
  // double data_end_time = 17.3;

  // // calib9aruco.bag
  // double data_start_time = 2.0;
  // double data_end_time = 17.0;

  // // calib10aruco.bag
  // double data_start_time = 2.0;
  // double data_end_time = 17.0;

  // calib11aruco.bag
  // double data_start_time = 2.0;
  // double data_end_time = 18.0;

  // calib12aruco.bag
  // double data_start_time = 2.0;
  // double data_end_time = 17.0;

  // // calib13aruco.bag
  // double data_start_time = 2.75;
  // double data_end_time = 17.75;

  // // calib14aruco.bag
  // double data_start_time = 2.5;
  // double data_end_time = 18.5;

  // line0aruco.bag
  // double data_start_time = 4.0;
  // double data_end_time = 13.0;

  // line1aruco.bag
  // double data_start_time = 4.0;
  // double data_end_time = 10.0;

  // line2aruco.bag
  // double data_start_time = 4.0;
  // double data_end_time = 12.0;

  // arc0aruco.bag
  // double data_start_time = 3.0;
  // double data_end_time = 14.5;

  // this is the best arc
  // arc1aruco.bag
  // double data_start_time = 2.4;
  // double data_end_time = 13.5;

  // arc2aruco.bag
  // double data_start_time = 2.5;
  // double data_end_time = 14.0;

  // circle0aruco.bag, p1
  // double data_start_time = 2.5;
  // double data_end_time = 16.5;

  // circle0aruco.bag, p2
  // double data_start_time = 15.0;
  // double data_end_time = 28.5;

  // circle1aruco.bag, p1
  // double data_start_time = 4.5;
  // double data_end_time = 18.5;

  // circle1aruco.bag, p2
  // double data_start_time = 18.0;
  // double data_end_time = 32.0;

  // figure8_0aruco.bag, p1
  // double data_start_time = 11.5;
  // double data_end_time = 34.0;

  // this is the best figure 8
  // figure8_0aruco.bag, p2
  // double data_start_time = 37.0;
  // double data_end_time = 61.0;

  // figure8_1aruco.bag, p1
  // double data_start_time = 12.0;
  // double data_end_time = 35.0;

  // figure8_1aruco.bag, p2
  // double data_start_time = 46.0;
  // double data_end_time = 70.0;

  // sin0aruco.bag
  // double data_start_time = 3.5;
  // double data_end_time = 14.0;

  // sin1aruco.bag
  // double data_start_time = 3.5;
  // double data_end_time = 12.0;

  // sin2aruco.bag
  // double data_start_time = 4.0;
  // double data_end_time = 14.0;

  // sin3aruco.bag
  // double data_start_time = 3.5;
  // double data_end_time = 13.0;

  // sin4aruco.bag
  // double data_start_time = 4.0;
  // double data_end_time = 14.0;

  double bag_start_time = view.getBeginTime().toSec();
  double mocap_start_time = -1.0;

  foreach(rosbag::MessageInstance const m, view)
  {
    if(m.getTime().toSec() < bag_start_time + data_start_time || m.getTime().toSec() > bag_start_time + data_end_time) continue;

    if(m.getTopic() == topics[0]) // aruco poses in camera frame
    {
      spline_est::ArucoPoseList::ConstPtr msg = m.instantiate<spline_est::ArucoPoseList>();
      double timestamp = msg->header.stamp.toSec() - bag_start_time;
      std::vector<std::pair<int, se3>> visible_landmarks;
      for(auto const& pose_msg : msg->aruco_poses)
      {
        Eigen::Quaterniond quat(pose_msg.pose.orientation.w, pose_msg.pose.orientation.x, pose_msg.pose.orientation.y, pose_msg.pose.orientation.z);
        vec3 trans = (vec3() << pose_msg.pose.position.x, pose_msg.pose.position.y, pose_msg.pose.position.z).finished();
        se3 T_l_c = se3(so3(quat).inverse(), trans);
        visible_landmarks.push_back(std::make_pair(pose_msg.id, T_l_c));
      }
      z_land->push_back(std::make_pair(timestamp, visible_landmarks));
    }

    if(m.getTopic() == topics[1]) // imu
    {
      sensor_msgs::Imu::ConstPtr msg = m.instantiate<sensor_msgs::Imu>();
      double timestamp = msg->header.stamp.toSec() - bag_start_time;
      vec6 imu_meas = (vec6() << msg->angular_velocity.x, msg->angular_velocity.y, msg->angular_velocity.z,
                                 msg->linear_acceleration.x, msg->linear_acceleration.y, msg->linear_acceleration.z).finished();
      z_imu->push_back(std::make_pair(timestamp, imu_meas));
    }

    if(m.getTopic() == topics[2]) // inputs
    {
      kobuki_msgs::SensorState::ConstPtr msg = m.instantiate<kobuki_msgs::SensorState>();
      double timestamp = msg->header.stamp.toSec() - bag_start_time;
      vec2 inp_meas = (vec2() << static_cast<double>(msg->right_pwm)/100.0, static_cast<double>(msg->left_pwm)/100.0).finished();
      z_inp->push_back(std::make_pair(timestamp, inp_meas));
    }

    if(m.getTopic() == topics[3]) // mocap turtlebot pose
    {
      geometry_msgs::PoseStamped::ConstPtr msg = m.instantiate<geometry_msgs::PoseStamped>();
      if(mocap_start_time == -1.0) mocap_start_time = msg->header.stamp.toSec() - data_start_time;

      Eigen::Quaterniond quat(msg->pose.orientation.w, msg->pose.orientation.x, msg->pose.orientation.y, msg->pose.orientation.z);
      vec3 trans = (vec3() << msg->pose.position.x, msg->pose.position.y, msg->pose.position.z).finished();
      se3 T = se3(so3(quat), trans).inverse(); // TODO: check if quat needs to be inverted
      T_im.push_back(std::make_pair(msg->header.stamp.toSec() - mocap_start_time, T));
    }

    for(int i = 0; i < num_landmarks; ++i)
    {
      if(m.getTopic() == topics[i+4] && !lm_initialized[i])
      {
        geometry_msgs::PoseStamped::ConstPtr msg = m.instantiate<geometry_msgs::PoseStamped>();
        Eigen::Quaterniond quat(msg->pose.orientation.w, msg->pose.orientation.x, msg->pose.orientation.y, msg->pose.orientation.z);
        vec3 trans = (vec3() << msg->pose.position.x, msg->pose.position.y, msg->pose.position.z).finished();
        se3 T = se3(so3(quat), trans).inverse(); // TODO: check if quat needs to be inverted
        lm_poses[i] = T;
      }
    }
  }
  bag.close();

  // sort measurement vectors
  // std::sort(z_imu->begin(), z_imu->end(), [](const auto& a, const auto& b) -> bool { return a.first > b.first; });
  // std::sort(z_land->begin(), z_land->end(), [](const auto& a, const auto& b) -> bool { return a.first > b.first; });
  // std::sort(z_inp->begin(), z_inp->end(), [](const auto& a, const auto& b) -> bool { return a.first > b.first; });
  // std::sort(T_im.begin(), T_im.end(), [](const auto& a, const auto& b) -> bool { return a.first > b.first; });


#if SPLINE_TYPE != 5
  // declare estimator and spline type
  // There's gotta be a better way than this
  typedef std::conditional<spline_type == SplineType::R2, diff_flat::Estimator2WR,
          std::conditional<spline_type == SplineType::SE2, diff_flat::Estimator2WRSE2<spline::LieSpline<lie_groups::Map<se2>>>,
          std::conditional<spline_type == SplineType::SO2xR2, diff_flat::Estimator2WRSE2<spline::SOnxRnSpline<lie_groups::Map<so2xr2>>>,
          std::conditional<spline_type == SplineType::SE3, diff_flat::Estimator2WRSE3<spline::LieSpline<lie_groups::Map<se3>>>,
          diff_flat::Estimator2WRSE3<spline::SOnxRnSpline<lie_groups::Map<so3xr3>>>>::type>::type>::type>::type EstT;
  typedef std::conditional<spline_type == SplineType::R2, spline::RnSpline<Eigen::Map<vec2>, 2>,
          std::conditional<spline_type == SplineType::SE2, spline::LieSpline<lie_groups::Map<se2>>,
          std::conditional<spline_type == SplineType::SO2xR2, spline::SOnxRnSpline<lie_groups::Map<so2xr2>>,
          std::conditional<spline_type == SplineType::SE3, spline::LieSpline<lie_groups::Map<se3>>,
          spline::SOnxRnSpline<lie_groups::Map<so3xr3>>>::type>::type>::type>::type SplineT;
  constexpr int mem_size = (spline_type == SplineType::R2) ? 2 : 
                           (spline_type == SplineType::SE2 || spline_type == SplineType::SO2xR2) ? 3 : 7;

  std::unique_ptr<diff_flat::Estimator2WRBase<SplineT, mem_size>> est(new EstT(est_params));

  if(use_imu) est->add_imu_measurements(z_imu, sqrt_W_imu);
  if(use_cam) 
  {
    if(!use_const_pose_cov) 
    {
      mat2 cam_W = sigma_cam_pix.inverse();
      est->add_lm_pose_measurements(z_land, cam_W);
    }
    else est->add_lm_pose_measurements(z_land, sqrt_W_lm);
  }
#if SPLINE_TYPE == 0
  if(use_input) 
  {
    // can only use inputs if using differential flatness
    // have to cast to derived because base doesn't have this function
    static_cast<EstT*>(est.get())->add_input_measurements(z_inp, sqrt_W_inp);
  }
#endif
  est->set_landmark_truth(lm_poses);

#if SPLINE_TYPE == 0
  // TODO: give spline estimator an initial guess
  std::vector<vec2>* init_guess = nullptr;

  // get good initial guess by solving the problem with a smaller spline
  if(init_with_small_spline)
  {
    init_guess = new std::vector<vec2>();

    // set more simple parameters
    est->get_params().est_inp_time_offset = false;
    est->get_params().use_bias_splines = false;

    est->init_spline(small_spline_dt, small_spline_k, nullptr);
    diff_flat::TwoWheelRobotParams robot_params(wheel_radius, wheel_base, 
      k_wheel_init(0), k_wheel_init(1));
    static_cast<EstT*>(est.get())->init_robot_model(robot_params);

    // solve and sample small spline
    est->solve();
    std::shared_ptr<SplineT> small_spline = est->get_spline();

    std::vector<double> small_samp_time_vec;
    small_samp_time_vec.push_back(small_spline->get_time_range().start);
    while(small_samp_time_vec.back() < (small_spline->get_time_range().end - small_spline_dt))
      small_samp_time_vec.push_back(small_samp_time_vec.back() + sample_time_step);

    std::vector<std::pair<double, vec2>> small_samples;
    for(double t_samp : small_samp_time_vec)
    {
      vec2 small_sample;
      small_spline->eval(t_samp, &small_sample);
      small_samples.push_back(std::make_pair(t_samp, small_sample));
    }

    // fit normal sized spline to samples
    utils::FitSplineParams fit_spline_params;
    fit_spline_params.spline_k = spline_k;
    fit_spline_params.spline_dt = spline_dt;
    fit_spline_params.start_time = small_spline->get_time_range().start;
    fit_spline_params.end_time = small_spline->get_time_range().end;
    utils::FitRnSplineToSamples<2> spline_sample_fitter(fit_spline_params);
    std::shared_ptr<SplineT> big_spline_init = spline_sample_fitter.fit(small_samples);

    // load init_guess, modify initial calibration parameters
    for(auto const& ctrl_pt : *big_spline_init->get_ctrl_pts()) init_guess->push_back((vec2() << ctrl_pt(0), ctrl_pt(1)).finished());
    est->get_params().T_c_w = static_cast<EstT*>(est.get())->get_cam_ext();
    est->get_params().dt_input = static_cast<EstT*>(est.get())->get_input_time_offset();
    est->get_gyro_bias(&est->get_params().gyro_bias);
    est->get_accel_bias(&est->get_params().accel_bias);
    k_wheel_init = static_cast<EstT*>(est.get())->get_wheel_constants();

    // reset changed parameters
    est->get_params().est_inp_time_offset = est_params.est_inp_time_offset;
    est->get_params().use_bias_splines = est_params.use_bias_splines;
  }

  est->init_spline(spline_dt, spline_k, init_guess);
  diff_flat::TwoWheelRobotParams robot_params(wheel_radius, wheel_base, 
    k_wheel_init(0), k_wheel_init(1));
  static_cast<EstT*>(est.get())->init_robot_model(robot_params);
#else
  est->init_spline(spline_dt, spline_k);
#endif

  // solve the problem
  ceres::Solver::Summary summary = est->solve();
  std::shared_ptr<SplineT> spline = est->get_spline();

  // create time vector for sampling results
  std::vector<double> t_samp_vec;
  // t_samp_vec.push_back(spline->get_time_range().start);
  // while(t_samp_vec.back() < (spline->get_time_range().end - spline_dt))
  //   t_samp_vec.push_back(t_samp_vec.back() + sample_time_step);
  t_samp_vec.push_back(data_start_time);
  while(t_samp_vec.back() < data_end_time - spline_dt)
  t_samp_vec.push_back(t_samp_vec.back() + sample_time_step);

  spline->pre_eval(t_samp_vec, true, true, true, false, false, false);

  // sample optimized splines
  std::vector<se3> T_opt;
  std::vector<vec6> twist_opt;
  std::vector<vec2> inp_opt;
#if SPLINE_TYPE == 0
  std::shared_ptr<diff_flat::TwoWheelRobot> robot_model = static_cast<EstT*>(est.get())->get_robot_model();
  robot_model->update_wheel_constants(static_cast<EstT*>(est.get())->get_wheel_constants());

  for(int i = 0; i < t_samp_vec.size(); ++i)
  {
    vec2 pos_samp, vel_samp, acc_samp;
    spline->get_pre_eval(i, &pos_samp, &vel_samp, &acc_samp);

    se2 T_samp_2 = robot_model->eval_pose(pos_samp, vel_samp); // this is T_w_i in SE(2)
    // T_w_i_2 is in SE(2), need to embed into SE(3)
    se3 T_samp = embed_se2_to_se3(T_samp_2, wheel_radius).inverse();

    double v_samp = robot_model->eval_vel(vel_samp);
    double om_samp = robot_model->eval_ang_vel(vel_samp, acc_samp);
    vec6 twist_samp = (vec6() << v_samp, 0.0, 0.0, 0.0, 0.0, om_samp).finished();

    vec2 inp_samp = robot_model->eval_inp(vel_samp, acc_samp);

    T_opt.push_back(T_samp);
    twist_opt.push_back(twist_samp);
    inp_opt.push_back(inp_samp);
  }
#elif SPLINE_TYPE == 1
  for(int i = 0; i < t_samp_vec.size(); ++i)
  {
    se2 T_i_w_2;
    vec3 twist_samp_2;
    spline->get_pre_eval(i, &T_i_w_2, &twist_samp_2);
    se3 T_samp = embed_se2_to_se3(T_i_w_2.inverse(), wheel_radius).inverse();

    vec6 twist_samp = (vec6() << -twist_samp_2.head<2>(), 0.0, 0.0, 0.0, -twist_samp_2(2)).finished();
    vec2 inp_samp = vec2::Zero(); // this can't be determined from the se2 spline

    T_opt.push_back(T_samp);
    twist_opt.push_back(twist_samp);
    inp_opt.push_back(inp_samp);
  }
#elif SPLINE_TYPE == 2
  for(int i = 0; i < t_samp_vec.size(); ++i)
  {
    so2xr2 R_i_wxp_2;
    vec3 v_i_om_2;
    spline->get_pre_eval(i, &R_i_wxp_2, &v_i_om_2);
    se2 T_w_i_2 = se2(R_i_wxp_2.rotation().inverse(), R_i_wxp_2.translation());
    se3 T_samp = embed_se2_to_se3(T_w_i_2, wheel_radius).inverse();

    vec6 twist_samp = (vec6() << R_i_wxp_2.rotation() * v_i_om_2.head<2>(), 0.0, 0.0, 0.0, -v_i_om_2(2)).finished();
    vec2 inp_samp = vec2::Zero(); // this can't be determined from the so2xr2 spline

    T_opt.push_back(T_samp);
    twist_opt.push_back(twist_samp);
    inp_opt.push_back(inp_samp);
  }
#elif SPLINE_TYPE == 3
  for(int i = 0; i < t_samp_vec.size(); ++i)
  {
    se3 T_i_b;
    vec6 twist_b;
    spline->get_pre_eval(i, &T_i_b, &twist_b);
    se3 T_samp = T_w_b_guess.inverse() * T_i_b;
    vec6 twist_samp = T_w_b_guess.inverse().Ad() * (-twist_b);
    vec2 inp_samp = vec2::Zero();

    T_opt.push_back(T_samp);
    twist_opt.push_back(twist_samp);
    inp_opt.push_back(inp_samp);
  }
#elif SPLINE_TYPE == 4
  for(int i = 0; i < t_samp_vec.size(); ++i)
  {
    so3xr3 R_i_bxp;
    vec6 v_i_om;
    spline->get_pre_eval(i, &R_i_bxp, &v_i_om);
    se3 T_i_b = se3(R_i_bxp.rotation(), -(R_i_bxp.rotation() * R_i_bxp.translation()));
    se3 T_samp = T_w_b_guess.inverse() * T_i_b;
    // TODO: I think the velocity also needs p x omega, but I'm not sure from which frames
    vec6 twist_samp = (vec6() << T_samp.rotation() * v_i_om.head<3>(), T_w_b_guess.rotation().inverse() * (-v_i_om.tail<3>())).finished();
    vec2 inp_samp = vec2::Zero();

    T_opt.push_back(T_samp);
    twist_opt.push_back(twist_samp);
    inp_opt.push_back(inp_samp);
  }
#endif

  // get optimized imu biases
  std::vector<vec3> gyro_bias_opt;
  std::vector<vec3> accel_bias_opt;
  if(use_imu)
  {
    vec3 gyro_bias_const, accel_bias_const;
    std::shared_ptr<spline::RnSpline<Eigen::Map<vec3>, 3>> gyro_bias_spline, accel_bias_spline;
    if(est_params.use_bias_splines)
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
      vec3 gyro_bias_samp, accel_bias_samp;
      if(est_params.use_bias_splines)
      {
        gyro_bias_spline->get_pre_eval(i, &gyro_bias_samp);
        accel_bias_spline->get_pre_eval(i, &accel_bias_samp);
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
      gyro_bias_opt.push_back(Eigen::Vector3d::Zero());
      accel_bias_opt.push_back(Eigen::Vector3d::Zero());
    }
  }

  // print calibrated parameters
#if SPLINE_TYPE == 0
  if(use_imu)
    if(!est_params.use_precalibrated_imu_cam_transformation && est_params.est_imu_ext) 
      std::cout << "R_w_b: " << static_cast<EstT*>(est.get())->get_imu_ext().matrix() << "\n\n";

  if(use_cam)
    if(est_params.est_cam_ext) std::cout << "T_c_w: " << static_cast<EstT*>(est.get())->get_cam_ext().matrix() << "\n\n";

  if(use_input)
  {
    if(est_params.est_wheel_constants) std::cout << "K_wheel: " << static_cast<EstT*>(est.get())->get_wheel_constants() << "\n\n";
    if(est_params.est_inp_time_offset) std::cout << "Input time offset: " << static_cast<EstT*>(est.get())->get_input_time_offset() << "\n\n";
  }
#elif SPLINE_TYPE == 3 || SPLINE_TYPE == 4
  if(use_imu)
    if(est_params.est_imu_ext)
      std::cout << "R_w_b: " << static_cast<EstT*>(est.get())->get_imu_ext().matrix() << "\n\n";
#endif

#else
  diff_flat::Estimator2WRgtsamParams gtsam_est_params;
  gtsam_est_params.g = 9.805;
  gtsam_est_params.T_b_c = T_b_c;
  gtsam_est_params.cam_mat = cam_mat;
  gtsam_est_params.aruco_side_length = aruco_side_length;
  gtsam_est_params.use_constant_bias = !est_params.use_bias_splines;

  mat3 sigma_g_bias = 0.01*mat3::Identity();
  mat3 sigma_a_bias = 0.01*mat3::Identity();

  std::unique_ptr<diff_flat::Estimator2WRgtsam> est(new diff_flat::Estimator2WRgtsam(gtsam_est_params));
  if(use_imu) est->add_imu_measurements(z_imu, (Eigen::Matrix<double, 6, 6>() << sigma_gyro, Eigen::Matrix3d::Zero(),
                                                                                Eigen::Matrix3d::Zero(), sigma_accel).finished(),
                                                      (Eigen::Matrix<double, 6, 6>() << sigma_g_bias, Eigen::Matrix3d::Zero(),
                                                                                Eigen::Matrix3d::Zero(), sigma_a_bias).finished());
  if(use_cam) 
  {
    if(!use_const_pose_cov) 
    {
      Eigen::Matrix2d cam_W = sigma_cam_pix.inverse();
      est->add_lm_pose_measurements(z_land, cam_W);
    }
    else est->add_lm_pose_measurements(z_land, sqrt_W_lm);
  }
  est->set_landmark_truth(lm_poses);

  diff_flat::gtsamSolveStats solve_stats = est->solve(true);
  std::shared_ptr<std::vector<std::pair<double, lie_groups::SE3d>>> imu_opt_poses = est->get_poses();

  std::vector<double> t_samp_vec;
  std::vector<se3> T_opt;
  std::vector<vec6> twist_opt;
  std::vector<vec2> inp_opt;
  std::vector<vec3> gyro_bias_opt;
  std::vector<vec3> accel_bias_opt;
  for(int i = 0; i < imu_opt_poses->size(); ++i)
  {
    t_samp_vec.push_back(imu_opt_poses->at(i).first);
    T_opt.push_back(T_w_b_guess.inverse() * imu_opt_poses->at(i).second);
    twist_opt.push_back(vec6::Zero());
    inp_opt.push_back(vec2::Zero());
    gyro_bias_opt.push_back(vec3::Zero());
    accel_bias_opt.push_back(vec3::Zero());
  }
#endif

  std::pair<double, se3> T_c_m;
#if SPLINE_TYPE == 0
  if(calibrate_mocap_cam_tx) T_c_m = static_cast<EstT*>(est.get())->calibrate_mocap_cam_transformation(T_im, &T_c_m_guess, &dt_mocap_guess);
  else T_c_m = std::make_pair(dt_mocap_guess, T_c_m_guess);
#elif SPLINE_TYPE == 3
  if(calibrate_mocap_cam_tx) T_c_m = static_cast<EstT*>(est.get())->calibrate_mocap_cam_transformation(std::make_shared<std::vector<std::pair<double, se3>>>(T_im),
      &T_c_m_guess, &dt_mocap_guess);
  else T_c_m = std::make_pair(dt_mocap_guess, T_c_m_guess);
#else
  T_c_m = std::make_pair(dt_mocap_guess, T_c_m_guess);
#endif

  // compute camera pose, input RMSE
  double cam_pose_err = 0.0;
  double inp_err = 0.0;
  int num_pose_samples = 0;
  int num_inp_samples = 0;
  for(auto const& T_mocap : T_im)
  {
    double samp_time = T_mocap.first + T_c_m.first;
    if(samp_time < t_samp_vec[0] || samp_time > t_samp_vec.back()) continue;
    num_pose_samples++;

    se3 T_ic_truth = T_c_m.second.inverse() * T_mocap.second;
#if SPLINE_TYPE == 0
    vec2 pos_samp, vel_samp;
    spline->eval(samp_time, &pos_samp, &vel_samp);
    se2 T_wi_2 = robot_model->eval_pose(pos_samp, vel_samp); // this is T_w_i in SE(2)
    // T_wi_2 is in SE(2), need to embed into SE(3)
    se3 T_iw = embed_se2_to_se3(T_wi_2, wheel_radius).inverse();
    se3 T_ic_est = static_cast<EstT*>(est.get())->get_cam_ext().inverse() * T_iw;
#elif SPLINE_TYPE == 1
    se2 T_i_w_2;
    spline->eval(samp_time, &T_i_w_2);
    se3 T_iw = embed_se2_to_se3(T_i_w_2.inverse(), wheel_radius).inverse();
    se3 T_ic_est = T_c_w_init.inverse() * T_iw;
#elif SPLINE_TYPE == 2
    so2xr2 R_i_wxp_2;
    spline->eval(samp_time, &R_i_wxp_2);
    se2 T_w_i_2 = se2(R_i_wxp_2.rotation().inverse(), R_i_wxp_2.translation());
    se3 T_iw = embed_se2_to_se3(T_w_i_2, wheel_radius).inverse();
    se3 T_ic_est = T_c_w_init.inverse() * T_iw;
#elif SPLINE_TYPE == 3
    se3 T_i_b;
    spline->eval(samp_time, &T_i_b);
    se3 T_ic_est = T_b_c * T_i_b;
#elif SPLINE_TYPE == 4
    so3xr3 R_i_bxp;
    spline->eval(samp_time, &R_i_bxp);
    se3 T_i_b = se3(R_i_bxp.rotation(), -(R_i_bxp.rotation() * R_i_bxp.translation()));
    se3 T_ic_est = T_b_c * T_i_b;
#elif SPLINE_TYPE == 5
    // find the imu pose time that is closest to samp_time (O(n*m), but doesn't matter)
    int closest_index = -1;
    double best_time_diff = 10000000000;
    for(int jj = 0; jj < imu_opt_poses->size(); ++jj)
    {
      double time_diff = std::abs(samp_time - imu_opt_poses->at(jj).first);
      if(time_diff < best_time_diff) 
      {
        closest_index = jj;
        best_time_diff = time_diff;
      }
    }
    se3 T_ic_est = T_b_c * imu_opt_poses->at(closest_index).second;
#endif
    cam_pose_err += std::pow((T_ic_truth * T_ic_est.inverse()).Log().norm(), 2.0);
  }
  double cam_pose_rmse = std::sqrt(cam_pose_err/static_cast<double>(num_pose_samples));

#if SPLINE_TYPE == 0
  for(auto const& inp_true : *z_inp)
  {
    double samp_time = inp_true.first + static_cast<EstT*>(est.get())->get_input_time_offset();
    if(samp_time < t_samp_vec[0] || samp_time > t_samp_vec.back()) continue;
    num_inp_samples++;

    vec2 vel_samp, acc_samp;
    spline->eval(samp_time, nullptr, &vel_samp, &acc_samp);
    vec2 inp_est = robot_model->eval_inp(vel_samp, acc_samp);

    inp_err += std::pow((inp_true.second - inp_est).norm(), 2.0);
  }
  double inp_rmse = std::sqrt(inp_err/static_cast<double>(num_inp_samples));
#else
  double inp_rmse = 0.0;
#endif
#if SPLINE_TYPE == 1
    // SE(2) is taking a second to start the first iteration, and counts that second toward the solve time.
    // None of the other estimation types are doing that, so get rid of the first iteration time for fair comparison.
    double solve_time = (summary.total_time_in_seconds - summary.iterations[0].iteration_time_in_seconds) * (1.0 + 1.0/(static_cast<double>(summary.iterations.size()) - 1.0));
    double num_iters = static_cast<double>(summary.iterations.size());
#elif SPLINE_TYPE == 5
  double solve_time = solve_stats.time;
  int num_iters = solve_stats.iterations;
#else
  double solve_time = summary.total_time_in_seconds;
  int num_iters = summary.iterations.size();
#endif
  double solve_time_per_iter = solve_time/num_iters;
  std::cout << "Cam pose RMSE, inp RMSE, solve time, num iters, time per iter: " << cam_pose_rmse << ", " << inp_rmse << ", " << solve_time << ", " << num_iters << ", " << solve_time_per_iter << "\n\n";


  if(log_results)
  {
    boost::filesystem::path dir(log_directory);
    if(!boost::filesystem::exists(dir))
    {
      std::cout << "Creating folder " << log_directory << "\n";
      if(!boost::filesystem::create_directory(log_directory))
        std::cout << "Couldn't create the folder!\n";
    }

    std::ofstream mocap_file(log_directory + "mocap.txt");
    for(int i = 0; i < T_im.size(); ++i)
    {
      se3 T_ic_truth = T_c_m.second.inverse() * T_im[i].second;
      vec3 p_ci_i = T_ic_truth.inverse().translation();
      vec3 r_ic = T_ic_truth.rotation().Log();
      mocap_file << T_im[i].first + T_c_m.first << " " << p_ci_i(0) << " " << p_ci_i(1) << " " << p_ci_i(2) << " " << r_ic(0) << " " << r_ic(1) << " " << r_ic(2) << "\n";
    }

    std::ofstream inp_file(log_directory + "inp.txt");
    for(int i = 0; i < z_inp->size(); ++i)
    {
      inp_file << z_inp->at(i).first << " " << z_inp->at(i).second(0) << " " << z_inp->at(i).second(1) << "\n";
    }

    std::ofstream opt_file(log_directory + "opt.txt");
    for(int i = 0; i < t_samp_vec.size(); ++i)
    {
      vec3 p_wi_i = T_opt[i].inverse().translation();
      vec3 r_iw = T_opt[i].rotation().Log();
      opt_file << t_samp_vec[i] << " " << p_wi_i(0) << " " << p_wi_i(1) << " " << p_wi_i(2) << " " << r_iw(0) << " " << r_iw(1) << " " << r_iw(2) << " "
        << twist_opt[i](0) << " " << twist_opt[i](1) << " " << twist_opt[i](2) << " " << twist_opt[i](3) << " " << twist_opt[i](4) << " " << twist_opt[i](5) << " "
        << inp_opt[i](0) << " " << inp_opt[i](1) << " "
        << gyro_bias_opt[i](0) << " " << gyro_bias_opt[i](1) << " " << gyro_bias_opt[i](2) << " " << accel_bias_opt[i](0) << " " << accel_bias_opt[i](1) << " " << accel_bias_opt[i](2) << "\n";
    }

    std::ofstream opt_cam_file(log_directory + "opt_cam.txt");
    for(int i = 0; i < t_samp_vec.size(); ++i)
    {
#if SPLINE_TYPE == 0
      se3 T_i_cam = static_cast<EstT*>(est.get())->get_cam_ext().inverse() * T_opt[i];
#else
      se3 T_i_cam = T_c_w_init.inverse() * T_opt[i];
#endif
      vec3 p_ci_i = T_i_cam.inverse().translation();
      vec3 r_ic = T_i_cam.rotation().Log();
      opt_cam_file << t_samp_vec[i] << " " << p_ci_i(0) << " " << p_ci_i(1) << " " << p_ci_i(2) << " " << r_ic(0) << " " << r_ic(1) << " " << r_ic(2) << "\n";
    }

    std::ofstream landmark_file(log_directory + "lm.txt");
    for(int i = 0; i < lm_poses.size(); ++i)
    {
      vec3 pos = lm_poses[i].inverse().translation();
      vec3 rot = lm_poses[i].rotation().Log();

      landmark_file << pos(0) << " " << pos(1) << " " << pos(2) << " " << rot(0) << " " << rot(1) << " " << rot(2) << "\n";
    }

    std::ofstream imu_file(log_directory + "imu.txt");
    for(auto const& z : *z_imu)
    {
      imu_file << z.first << " " << z.second(0) << " " << z.second(1) << " " << z.second(2) << " " << z.second(3) << " " << z.second(4) << " " << z.second(5) << "\n";
    }
  }

  return 0;
}