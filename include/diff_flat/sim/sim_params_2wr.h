#pragma once

#include <vector>
#include <cmath>
#include <string>
#include <Eigen/Dense>

#include "lie_groups/so3.hpp"
#include "lie_groups/se3.hpp"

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

struct LandmarkBounds
{
  double lower_x = -10.0;
  double lower_y = -10.0;
  double lower_z = 0.0;
  double upper_x = 10.0;
  double upper_y = 10.0;
  double upper_z = 0.5;
  
  // constrain rotation bounds too?
};

struct SimParams2wr
{
  // create landmark poses
  const int num_landmarks = 10; //100;
  // const LandmarkBounds lm_bounds = LandmarkBounds();
  // const std::vector<lie_groups::SE3d> lm_poses = create_random_landmark_poses(num_landmarks, lm_bounds);

  const double landmark_circle_radius = 3.5;
  const double landmark_height = 0.2;
  const int num_circles = 2; // creates concentric circles of landmarks
  std::vector<lie_groups::SE3d> lm_poses = create_circle_landmark_poses(num_landmarks, landmark_circle_radius, landmark_height, num_circles);

  const double sim_time = 20.0;
  const double time_step = 0.001;

  // model parameters
  const double k_r = 1.0/(4.0*M_PI); // inverse of wheel rotation coefficient, throttle = k * ang_vel (s/rad)
  const double k_l = 1.0/(4.0*M_PI);
  const double wheel_radius = 0.05; // (m)
  const double wheel_base = 0.3; // (m)
  const lie_groups::SE3d T_w_b = lie_groups::SE3d(lie_groups::SO3d((Eigen::Vector3d() << 0.0, 0.0, 0.0).finished()),
                      (Eigen::Vector3d() << 0.05, -0.03, -0.2).finished()); // transformation from wheel frame to imu frame
  const lie_groups::SE3d T_c_w = lie_groups::SE3d(lie_groups::SO3d((Eigen::Vector3d() << -M_PI/2.0, 0.0, -M_PI/2.0).finished()).inverse(), 
                      (Eigen::Vector3d() << 0.2, -0.1, 0.1).finished()); // transformation from camera frame to wheel frame
  const double dt_input = -0.02; // time offset between imu and input clocks (s)
  const double gravity = 9.81; // (m/s^2)

  // measurement noise
  const Eigen::Matrix3d sigma_gyro = (Eigen::Matrix3d() << 0.002,   0.0,   0.0,
                                                             0.0, 0.002,   0.0,
                                                             0.0,   0.0, 0.002).finished(); // gyro covariance
  const Eigen::Matrix3d sigma_accel = (Eigen::Matrix3d() << 0.0020,   0.0,   0.0,
                                                              0.0, 0.0020,   0.0,
                                                              0.0,   0.0, 0.0020).finished(); // accel covariance
  const Eigen::Matrix3d sigma_g_bias = (Eigen::Matrix3d() << 0.005,   0.0,   0.0,
                                                               0.0, 0.005,   0.0,
                                                               0.0,   0.0, 0.005).finished(); // gyro bias walk covariance
  const Eigen::Matrix3d sigma_a_bias = (Eigen::Matrix3d() << 0.005,   0.0,   0.0,
                                                               0.0, 0.005,   0.0,
                                                               0.0,   0.0, 0.005).finished(); // accel bias walk covariance
  const Eigen::Matrix2d sigma_input = (Eigen::Matrix2d() << 0.0001,   0.0,
                                                              0.0, 0.0001).finished(); // input covariance

  const Eigen::Matrix<double, 6, 6> sigma_lm_pose = (Eigen::Matrix<double, 6, 1>() << 0.0004, 0.0004, 0.0016, std::pow(1.0*M_PI/180.0,2), 
  std::pow(1.0*M_PI/180.0,2), std::pow(1.0*M_PI/180.0,2)).finished().asDiagonal(); // landmark pose covariance in camera frame
                                                                                   // (only used if sim_use_const_pose_cov = true
                                                                                   // or est_use_const_pose_cov = true)

  const Eigen::Matrix2d sigma_cam_pix = (Eigen::Matrix2d() << 0.25, 0.0, 
                                                              0.0, 0.25).finished(); // feature projection covariance (pixels^2)
                                                                                    // this will be converted to pose convariance
                                                                                    // for each individual pose measurement
  const Eigen::Matrix3d cam_mat = (Eigen::Matrix3d() << 320.0,   0.0, 320.0,
                                                          0.0, 320.0, 240.0,
                                                          0.0,   0.0,   1.0).finished(); // this is used to determine the landmark
                                                                                         // pose covariance
  const double aruco_side_length = 0.2; // side length of the aruco tags (m)

  // measurement periods
  const double landmark_meas_period = 0.1;//time_step * 10;
  const double imu_period = 0.01;//time_step;
  const double inp_meas_period = 0.01;//time_step;
  
  // field of view
  const double max_range = 5.0;
  const double min_range = 0.0;
  const double max_azimuth = M_PI/4.0;
  const double max_elevation = M_PI/4.0;
  const bool assert_facing_camera = true; // aruco has to be facing camera to be detected

  // spline parameters
  const int spline_k = 6;
  const double spline_dt = 0.2;

  // type of spline to be used
  // R2: spline on R2, uses diff. flatness to evaluate residuals.
  //     inputs can be used, and all parameters can be calibrated
  // SE2: spline on SE2, inputs can't be used, nothing can be calibrated
  // SO2xR2: spline on SO2xR2, inputs can't be used, nothing can be calibrated
  // const SplineType spline_type = SplineType::R2;

  // fast sinusoid calibration (this one works the best)
  // double inp_right_offset = 0.5;
  // const double inp_right_om = 1.5 * M_PI;
  // const double inp_right_amp = 0.5;
  // double inp_left_offset = 0.5;
  // const double inp_left_om = 1.5 * M_PI;
  // const double inp_left_amp = -0.3;

  // slow sinusoid calibration
  double inp_right_offset = 0.4;
  const double inp_right_om = 0.2 * M_PI;
  const double inp_right_amp = 0.06;
  double inp_left_offset = 0.4;
  const double inp_left_om = 0.2 * M_PI;
  const double inp_left_amp = -0.06;

  // circle calibration (this can't calibrate anything, but still gets the camera trajectory right.
  //                       use it to show there is a gauge freedom if omega is constant)
  // double inp_right_offset = 0.36; //0.4;
  // const double inp_right_om = 0.2 * M_PI;
  // const double inp_right_amp = 0.0;
  // double inp_left_offset = 0.35;
  // const double inp_left_om = 0.2 * M_PI;
  // const double inp_left_amp = 0.0;

  // line estimation (this can't calibrate anything)
  // double inp_right_offset = 0.35;
  // const double inp_right_om = 0.0;
  // const double inp_right_amp = 0.0;
  // double inp_left_offset = 0.35;
  // const double inp_left_om = 0.0;
  // const double inp_left_amp = 0.0;

  // add noise to the input offsets to diversify the trajectories taken
  const bool add_input_offset_noise = false;
  const double input_offset_noise_stdev = 0.02;

  const bool sim_use_const_pose_cov = false;
  const bool sim_pose_with_pnp = false;
  const bool est_use_const_pose_cov = false;

  // choose whether to create inputs from spline trajectory, so that 
  // truth control points are known. input parameters will not be used
  const bool use_truth_spline = false;
  const std::vector<Eigen::Vector2d> truth_control_points = set_truth_ctrl_pts(sim_time, spline_k, spline_dt);
  const bool seed_est_with_truth = use_truth_spline && false; // this will start the estimation with the true control points
                                                       // for debugging

  // since inputs are at the order of velocity, we need to differentiate velocity
  // to determine acceleration to simulate the IMU. We will use the dirty derivative
  const double sigma_dd = 0.05;
  const double prev_dd = (2.0*sigma_dd - time_step) / (2.0*sigma_dd + time_step);
  const double new_dd = 2.0 / (2.0*sigma_dd + time_step);

  // logging parameters
  const bool log_results = false;
  const std::string log_directory = "../data/sim_2wr/";

  // parameters to estimate (only applicable if spline_type == R2, 
  // and if spline_type == SE3 or SO3xR3, est_imu_ext is used to estimate
  // the gravity vector)
  const bool est_cam_ext = false;
  const bool est_imu_ext = false;
  const bool est_wheel_constants = false;
  const bool est_inp_time_offset = false;
  const bool bound_inp_time_offset = est_inp_time_offset && true;
  const bool use_precalibrated_imu_cam_transformation = est_cam_ext && true;
  const lie_groups::SE3d T_b_c = (T_w_b * T_c_w).inverse();
  const bool use_bias_splines = true; // use splines for imu biases, otherwise assume constant
  const int bias_spline_k = 4;
  const double bias_spline_dt = 2.0; //0.35;

  // which measurements to use
  // note: if doing any calibration, all of these must be true
  const bool use_imu = true;
  const bool use_landmark_poses = true;
  const bool use_input = false; // inputs can only be used if spline_type == R2
  const bool use_truth_pos = false; // this is just for debugging purposes

  // initial guess for calibration params
  // use when calibrating
  // const lie_groups::SE3d T_c_w_guess = lie_groups::SE3d();
  // const lie_groups::SO3d R_w_b_guess = lie_groups::SO3d(M_PI/4.0, -M_PI/2.0, 2*M_PI/3.0);
  // const Eigen::Vector2d k_wheel_guess = (Eigen::Vector2d() << 0.5, 0.5).finished();
  // const double dt_input_guess = 0.0;
  // const Eigen::Vector3d gyro_bias_guess = Eigen::Vector3d::Zero();
  // const Eigen::Vector3d accel_bias_guess = Eigen::Vector3d::Zero();

  // use when precalibrated
  const lie_groups::SE3d T_c_w_guess = T_c_w;
  const lie_groups::SO3d R_w_b_guess = T_w_b.rotation();
  const Eigen::Vector2d k_wheel_guess = (Eigen::Vector2d() << k_r, k_l).finished();
  const double dt_input_guess = dt_input;
  const Eigen::Vector3d gyro_bias_guess = Eigen::Vector3d::Zero();
  const Eigen::Vector3d accel_bias_guess = Eigen::Vector3d::Zero();

  const bool sample_at_image_times = false;

  // monte carlo parameters
  const int num_runs = 50;
  const double failure_tolerance = 0.1;
  const bool print_calib_params = false;
  const bool print_est_progress = false;

private:
  static std::vector<Eigen::Vector2d> set_truth_ctrl_pts(double end_time, int k, double dt)
  {
    std::vector<Eigen::Vector2d> ret;
    int num_truth_cp = static_cast<int>(std::ceil((end_time)/dt)) + k;
    for(int i = 0; i < num_truth_cp; ++i)
    {
      ret.push_back((Eigen::Vector2d() << 0.1*i, 0.003*i*i).finished());
    }
    return ret;
  }

  static std::vector<lie_groups::SE3d> create_random_landmark_poses(int num_lm, LandmarkBounds bounds)
  {
    std::vector<lie_groups::SE3d> ret;
    for(int i = 0; i < num_lm; ++i)
    {
      // create random translation
      Eigen::Vector3d rand_trans = Eigen::Vector3d::Random(); // t_li^i
      rand_trans(0) = ((rand_trans(0) + 1.0)/2.0) * (bounds.upper_x - bounds.lower_x) + bounds.lower_x;
      rand_trans(1) = ((rand_trans(1) + 1.0)/2.0) * (bounds.upper_y - bounds.lower_y) + bounds.lower_y;
      rand_trans(2) = ((rand_trans(2) + 1.0)/2.0) * (bounds.upper_z - bounds.lower_z) + bounds.lower_z;

      // create rotation from inertial to standard aruco frame (x->z, y->x, z->y)
      lie_groups::SO3d R_i_a = lie_groups::SO3d(M_PI/2.0, 0.0, M_PI/2.0).inverse();
      Eigen::Vector3d yaw_rot = Eigen::Vector3d::Zero();
      yaw_rot(1) = Eigen::Matrix<double, 1, 1>::Random()(0) * M_PI; // only allow aruco tags to yaw

      // need T_i^l
      ret.push_back(lie_groups::SE3d((lie_groups::SO3d::Exp(yaw_rot) * R_i_a).inverse(), rand_trans).inverse());
    }

    return ret;
  }

  // // creates a circle of landmarks that point in toward the center
  // static std::vector<lie_groups::SE3d> create_circle_landmark_poses(int num_lm, double radius, double height, int num_circles = 1)
  // {
  //   double alpha = 2.0 * M_PI / static_cast<double>(num_lm);
  //   std::vector<lie_groups::SE3d> ret;

  //   for(int n = 0; n < num_circles; ++n)
  //   {
  //     double rad = radius * static_cast<double>(n+1);
  //     for(int i = 0; i < num_lm; ++i)
  //     {
  //       Eigen::Vector3d trans = (Eigen::Vector3d() << 
  //           rad * std::cos(alpha * static_cast<double>(i) + M_PI/(4.0*(n+1))), rad * std::sin(alpha * static_cast<double>(i) + M_PI/(4.0*(n+1))), height).finished();

  //       lie_groups::SO3d R_i_a = lie_groups::SO3d(M_PI/2.0, 0.0, M_PI/2.0).inverse();
        
  //       Eigen::Vector3d yaw_rot = (Eigen::Vector3d() << 0.0, -alpha*static_cast<double>(i) + M_PI - M_PI/(4.0*(n+1)), 0.0).finished();
  //       ret.push_back(lie_groups::SE3d((lie_groups::SO3d::Exp(yaw_rot) * R_i_a).inverse(), trans).inverse());
  //     }
  //   }

  //   return ret;
  // }

  // creates a circle of landmarks that point in toward the center
  static std::vector<lie_groups::SE3d> create_circle_landmark_poses(int num_lm, double radius, double height, int num_circles = 1)
  {
    std::vector<lie_groups::SE3d> ret;

    for(int n = 0; n < num_circles; ++n)
    {
      double rad = radius * static_cast<double>(n+1);
      double alpha = 2.0 * M_PI / static_cast<double>(num_lm*(n+1));

      for(int i = 0; i < num_lm*(n+1); ++i)
      {
        Eigen::Vector3d trans = (Eigen::Vector3d() << 
            rad * std::cos(alpha * static_cast<double>(i)), rad * std::sin(alpha * static_cast<double>(i)), height).finished();

        lie_groups::SO3d R_i_a = lie_groups::SO3d(M_PI/2.0, 0.0, M_PI/2.0).inverse();
        
        Eigen::Vector3d yaw_rot = (Eigen::Vector3d() << 0.0, -alpha*static_cast<double>(i) + M_PI, 0.0).finished();
        ret.push_back(lie_groups::SE3d((lie_groups::SO3d::Exp(yaw_rot) * R_i_a).inverse(), trans).inverse());
      }
    }

    return ret;
  }

};