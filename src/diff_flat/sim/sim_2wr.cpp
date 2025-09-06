#include <vector>
#include <memory>
#include <fstream>
#include <random>
#include <time.h>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <type_traits>

#include <boost/filesystem.hpp>

#include <Eigen/Dense>
#include <ceres/ceres.h>

#include "lie_groups/so3.hpp"
#include "lie_groups/se3.hpp"
#include "lie_groups/se2.hpp"
#include "spline/rn_spline.hpp"
#include "diff_flat/models/two_wheel_robot.h"
#include "utils/multivariate_gaussian.hpp"
#include "diff_flat/estimator/estimator_2wr.h"
#include "diff_flat/estimator/estimator_2wr_se2.hpp"
#include "diff_flat/estimator/estimator_2wr_se3.hpp"
#include "diff_flat/estimator/estimator_2wr_gtsam.h"
#include "vision/aruco_pose_estimator.h"

#include "diff_flat/sim/sim_params_2wr.h"

using vec2 = Eigen::Vector2d;
using vec3 = Eigen::Vector3d;
using vec6 = Eigen::Matrix<double, 6, 1>;
using mat2 = Eigen::Matrix2d;
using se2 = lie_groups::SE2d;
using so3 = lie_groups::SO3d;
using se3 = lie_groups::SE3d;
using so2xr2 = lie_groups::SO2xR2d;
using so3xr3 = lie_groups::SO3xR3d;

se3 embed_se2_to_se3(se2 T2, double height)
{
  so3 R3 = so3(0.0, 0.0, T2.rotation().Log()(0));
  return se3(R3, (vec3() << T2.translation(), height).finished());
}

double compute_average(std::vector<double> vec)
{
  double sum = 0.0;
  for(double & v : vec)
    sum += v;
  return sum/static_cast<double>(vec.size());  
}

#define SPLINE_TYPE 0

int main()
{
  srand((unsigned)time(NULL));

  constexpr SplineType spline_type = static_cast<SplineType>(SPLINE_TYPE);
  SimParams2wr sim_params = SimParams2wr();


  std::vector<double> T_cw_err_vec, k_err_vec, dt_err_vec, cam_pose_rmse_vec, cam_vel_rmse_vec, inp_rmse_vec, solve_time_vec, num_iter_vec, time_per_iter_vec;

  for(int nn = 0; nn < sim_params.num_runs; ++nn)
  {

    if(sim_params.add_input_offset_noise)
    {
      utils::MultivariateGaussian<1> input_offset_dist(Eigen::Matrix<double, 1, 1>::Zero(), (Eigen::Matrix<double, 1, 1>() << std::pow(sim_params.input_offset_noise_stdev, 2.0)).finished());
      sim_params.inp_right_offset += input_offset_dist.sample()(0);
      sim_params.inp_left_offset += input_offset_dist.sample()(0);
      std::cout << sim_params.inp_right_offset << " " << sim_params.inp_left_offset << "\n";
    }

    std::vector<double> t_vec;
    t_vec.push_back(0.0);
    while(t_vec.back() < (sim_params.sim_time - 1e-6)) t_vec.push_back(t_vec.back() + sim_params.time_step);

    // create truth vectors
    std::vector<se3> T_iw;
    std::vector<vec6> twist_wi_w;
    std::vector<vec6> twist_dot_wi_w;
    std::vector<vec2> input;
    std::vector<vec3> gyro_bias;
    std::vector<vec3> accel_bias;
    std::shared_ptr<std::vector<std::pair<double, vec6>>> z_imu(new std::vector<std::pair<double, vec6>>);
    // each element is an image, with a vector of landmarks seen and a landmark id
    std::shared_ptr<std::vector<std::pair<double, std::vector<std::pair<int, se3>>>>> z_land(new 
                                std::vector<std::pair<double, std::vector<std::pair<int, se3>>>>);
    // input "measurement" vector
    std::shared_ptr<std::vector<std::pair<double, vec2>>> z_inp(new std::vector<std::pair<double, vec2>>);

    // noise samplers
    utils::MultivariateGaussian<2> input_dist(vec2::Zero(), sim_params.sigma_input);
    utils::MultivariateGaussian<3> gyro_dist(vec3::Zero(), sim_params.sigma_gyro);
    utils::MultivariateGaussian<3> accel_dist(vec3::Zero(), sim_params.sigma_accel);
    utils::MultivariateGaussian<3> gyro_bias_dist(vec3::Zero(), sim_params.sigma_g_bias);
    utils::MultivariateGaussian<3> accel_bias_dist(vec3::Zero(), sim_params.sigma_a_bias);
    // utils::MultivariateGaussian<6> lm_pose_dist(vec6::Zero(), sim_params.sigma_lm_pose);
    utils::MultivariateGaussian<2> cam_dist(vec2::Zero(), sim_params.sigma_cam_pix);

    // create vector of aruco corners in aruco frame
    std::vector<Eigen::Vector3d> aruco_corners;
    aruco_corners.push_back(sim_params.aruco_side_length/2.0 * (Eigen::Vector3d() << -1.0, 1.0, 0.0).finished());
    aruco_corners.push_back(sim_params.aruco_side_length/2.0 * (Eigen::Vector3d() << 1.0, 1.0, 0.0).finished());
    aruco_corners.push_back(sim_params.aruco_side_length/2.0 * (Eigen::Vector3d() << 1.0, -1.0, 0.0).finished());
    aruco_corners.push_back(sim_params.aruco_side_length/2.0 * (Eigen::Vector3d() << -1.0, -1.0, 0.0).finished());

    // create aruco pose estimator (only used if sim_params.sim_const_pose_cov == false)
    Eigen::LLT<Eigen::Matrix2d> cam_pix_chol(sim_params.sigma_cam_pix.inverse());
    assert(cam_pix_chol.info() == Eigen::Success);
    Eigen::Matrix2d sqrt_W_cam_pix = cam_pix_chol.matrixL().transpose();
    vision::ArucoPoseEstimator aruco_pose_estimator(sim_params.cam_mat.block<2,3>(0,0), sim_params.aruco_side_length, sqrt_W_cam_pix);

    // set up truth spline, if desired
    spline::RnSpline<vec2, 2> truth_spline(sim_params.spline_k);
    diff_flat::TwoWheelRobot truth_robot;
    if(sim_params.use_truth_spline)
    {
      std::shared_ptr<std::vector<vec2>> truth_control_points_ptr(new std::vector<vec2>);
      for(auto ctrl_pt : sim_params.truth_control_points)
        truth_control_points_ptr->push_back(ctrl_pt);
      truth_spline.init_ctrl_pts(truth_control_points_ptr, 0.0, sim_params.spline_dt);
      diff_flat::TwoWheelRobotParams robot_truth_params(sim_params.wheel_radius, sim_params.wheel_base, 
        sim_params.k_r, sim_params.k_l);
      truth_robot = diff_flat::TwoWheelRobot(robot_truth_params);
    }
    // set sim initial conditions
    if(sim_params.use_truth_spline)
    {
      vec2 p, v;
      truth_spline.eval(0.0, &p, &v);
      T_iw.push_back(embed_se2_to_se3(truth_robot.eval_pose(p, v), sim_params.wheel_radius).inverse());
    }
    else
    {
      T_iw.push_back(se3(so3(), (vec3() << 0.0, 0.0, -sim_params.wheel_radius).finished()));
    }
    twist_wi_w.push_back((vec6() << 0.2, 0.0, 0.0, 0.0, 0.0, 0.0).finished()); //this will get overwritten
    twist_dot_wi_w.push_back(vec6::Zero());
    input.push_back(vec2::Zero());
    gyro_bias.push_back((vec3() << 0.1, 0.1, 0.1).finished());
    accel_bias.push_back((vec3() << 0.1, 0.1, 0.1).finished());

    // map from wheel inputs to forward and angular velocity
    mat2 K = sim_params.wheel_radius * (mat2() << 1.0/(sim_params.k_r * 2.0), 1.0/(sim_params.k_l * 2.0),
              1.0/(sim_params.k_r * sim_params.wheel_base), -1.0/(sim_params.k_l * sim_params.wheel_base)).finished();

    // ensure that measurements are received at the first time step
    double last_imu_update = -sim_params.imu_period - sim_params.time_step;
    double last_inp_update = -sim_params.inp_meas_period - sim_params.time_step;
    double last_landmark_update = -sim_params.landmark_meas_period - sim_params.time_step;

    for(double t : t_vec)
    {
      double delta_r, delta_l; // these are the inputs that we think we apply, before they get perturbed by noise
      if(sim_params.use_truth_spline)
      {
        vec2 p, v, a;
        truth_spline.eval(t, &p, &v, &a);
        double vel = truth_robot.eval_vel(v);
        double om = truth_robot.eval_ang_vel(v, a);
        T_iw.push_back(embed_se2_to_se3(truth_robot.eval_pose(p, v), sim_params.wheel_radius).inverse());

        vec6 twist = (vec6() << vel, 0.0, 0.0, 0.0, 0.0, om).finished();
        if(t == 0.0) twist_wi_w.back() = twist; // this is to not throw off dirty derivative at beginning

        double vel_dot = sim_params.prev_dd * twist_dot_wi_w.back()(0) + sim_params.new_dd * (vel - twist_wi_w.back()(0));
        double om_dot = sim_params.prev_dd * twist_dot_wi_w.back()(5) + sim_params.new_dd * (om - twist_wi_w.back()(5));
        vec6 twist_dot = vec6::Zero();
        twist_dot(0) = vel_dot;
        twist_dot(5) = om_dot;

        twist_wi_w.push_back(twist);
        twist_dot_wi_w.push_back(twist_dot);
        input.push_back(truth_robot.eval_inp(v, a));
        delta_r = input.back()(0);
        delta_l = input.back()(1);
      }
      else
      {
        // sample input
        delta_r = sim_params.inp_right_offset + sim_params.inp_right_amp*std::sin(sim_params.inp_right_om*t);
        delta_l = sim_params.inp_left_offset + sim_params.inp_left_amp*std::sin(sim_params.inp_left_om*t);
        vec2 delta_noisy = (vec2() << delta_r, delta_l).finished() + input_dist.sample();
        
        // determine twist
        vec2 vel_om = K * delta_noisy;
        vec6 twist = vec6::Zero();
        twist(0) = vel_om(0);
        twist(5) = vel_om(1);
        if(t == 0.0) twist_wi_w.back() = twist; // this is to not throw off dirty derivative at beginning

        // determine twist dot (using dirty derivative)
        double vel_dot = sim_params.prev_dd * twist_dot_wi_w.back()(0) + sim_params.new_dd * (vel_om(0) - twist_wi_w.back()(0));
        double om_dot = sim_params.prev_dd * twist_dot_wi_w.back()(5) + sim_params.new_dd * (vel_om(1) - twist_wi_w.back()(5));

        vec6 twist_dot = vec6::Zero();
        twist_dot(0) = vel_dot;
        twist_dot(5) = om_dot;
        twist_dot.head<3>() -= lie_groups::SO3d::hat(twist.tail<3>()) * twist.head<3>();

        // apply velocity to pose, save results
        T_iw.push_back(se3::Exp(-sim_params.time_step * twist) * T_iw.back());
        twist_wi_w.push_back(twist);
        twist_dot_wi_w.push_back(twist_dot);
        input.push_back(delta_noisy);
      }
      gyro_bias.push_back(gyro_bias.back() + gyro_bias_dist.sample() * sim_params.time_step);
      accel_bias.push_back(accel_bias.back() + accel_bias_dist.sample() * sim_params.time_step);
      

      // simulate measurements
      // simulate imu
      if(t - last_imu_update > sim_params.imu_period)
      {
        vec3 z_gyro = sim_params.T_w_b.rotation() * twist_wi_w.back().tail<3>() + gyro_bias.back() + gyro_dist.sample();
        vec3 z_accel = sim_params.T_w_b.rotation() * (twist_dot_wi_w.back().head<3>() + (vec3() << 0.0, 0.0, sim_params.gravity).finished()) 
                        + accel_bias.back() + accel_dist.sample();
        z_imu->push_back(std::make_pair(t, (vec6() << z_gyro, z_accel).finished()));

        last_imu_update = t;
      }

      // simulate landmark pose measurements
      if(t - last_landmark_update > sim_params.landmark_meas_period)
      {
        std::vector<std::pair<int, se3>> landmarks_seen;
        for(int l = 0; l < sim_params.lm_poses.size(); ++l)
        {
          se3 T_i_l = sim_params.lm_poses[l];
          se3 T_l_c = (T_i_l * T_iw.back().inverse() * sim_params.T_c_w).inverse();

          // check if landmark is in camera fov
          vec3 trans = T_l_c.translation(); // t_l/c^c
          double lm_dist = trans.norm();
          double lm_azimuth = std::atan2(trans(0), trans(2));
          double lm_elevation = std::atan2(trans(1), trans(2));
          if((lm_dist < sim_params.max_range) && (lm_dist > sim_params.min_range) && (std::abs(lm_azimuth) < sim_params.max_azimuth) && (std::abs(lm_elevation) < sim_params.max_elevation))
          {
            // make sure aruco tag is facing camera. This is done by asserting that the dot product of the camera
            // normal vector with the aruco normal vector is negative
            if(!sim_params.assert_facing_camera || (T_l_c.rotation().matrix()(2,2) < 0.0))
            {
              if(!sim_params.sim_pose_with_pnp)
              {
                // need to determine aruco pose covariance
                Eigen::Matrix<double, 6, 6> lm_pose_covariance;
                if(sim_params.sim_use_const_pose_cov) lm_pose_covariance = sim_params.sigma_lm_pose;
                else
                {
                  Eigen::Matrix<double, 8, 6> J_aruco_est;
                  Eigen::Matrix<double, 8, 8> W_cam;
                  W_cam.setZero();
                  for(int ii = 0; ii < aruco_corners.size(); ++ii)
                  {
                    Eigen::Vector3d corner_c = T_l_c * aruco_corners[ii];
                    Eigen::Matrix<double, 2, 3> dpi_dcorner = (Eigen::Matrix<double, 2, 3>() << 1.0/corner_c(2), 0.0, -corner_c(0)/std::pow(corner_c(2), 2),
                                                                                                0.0, 1.0/corner_c(2), -corner_c(1)/std::pow(corner_c(2), 2)).finished();
                    Eigen::Matrix<double, 3, 6> dcorner_dT;
                    dcorner_dT.block<3,3>(0,0).setIdentity();
                    dcorner_dT.block<3,3>(0,3) = -lie_groups::SO3d::hat(corner_c);
                    J_aruco_est.block<2,6>(2*ii, 0) = sim_params.cam_mat.block<2,2>(0,0) * dpi_dcorner * dcorner_dT;

                    W_cam.block<2,2>(2.0*ii, 2.0*ii) = sim_params.sigma_cam_pix.inverse();
                  }
                  lm_pose_covariance = (J_aruco_est.transpose() * W_cam * J_aruco_est).inverse();
                }
                utils::MultivariateGaussian<6> lm_pose_dist(vec6::Zero(), lm_pose_covariance);

                // sample distribution
                landmarks_seen.push_back(std::make_pair(l, se3::Exp(lm_pose_dist.sample()) * T_l_c)); // measurement of T_l^c
              }
              else
              {
                std::vector<vec2> image_corners;
                for(auto const& corner : aruco_corners)
                {
                  vec3 corner_c = T_l_c * corner;
                  vec2 corner_proj = sim_params.cam_mat.block<2,3>(0,0) * (corner_c/corner_c(2)) + cam_dist.sample();
                  image_corners.push_back(corner_proj);
                }
                se3 T_l_c_meas = aruco_pose_estimator.estimate_pose(image_corners);
                landmarks_seen.push_back(std::make_pair(l, T_l_c_meas));
              }
            }
          }
        }
        if(landmarks_seen.size()) z_land->push_back(std::make_pair(t, landmarks_seen)); // here we assume that the imu and camera are time synchronized

        last_landmark_update = t;
      }

      // save input
      if(t - last_inp_update > sim_params.inp_meas_period)
      {
        z_inp->push_back(std::make_pair(t - sim_params.dt_input, (vec2() << delta_r, delta_l).finished()));
        last_inp_update = t;
      }
    }
    
    // compute sqrt_W
    Eigen::LLT<Eigen::Matrix<double, 6, 6>> imu_chol((Eigen::Matrix<double, 6, 6>() << sim_params.sigma_gyro.inverse(), Eigen::Matrix3d::Zero(),
                                                                                      Eigen::Matrix3d::Zero(), sim_params.sigma_accel.inverse()).finished());
    assert(imu_chol.info() == Eigen::Success); // will fail if cov isn't positive definite
    Eigen::Matrix<double, 6, 6> sqrt_W_imu = imu_chol.matrixL().transpose();

    // this is only used if sim_params.est_use_const_pose_cov == true
    Eigen::LLT<Eigen::Matrix<double, 6, 6>> lm_chol(sim_params.sigma_lm_pose.inverse());
    assert(lm_chol.info() == Eigen::Success); // will fail if cov isn't positive definite
    Eigen::Matrix<double, 6, 6> sqrt_W_lm = lm_chol.matrixL().transpose();

    Eigen::LLT<Eigen::Matrix2d> inp_chol(sim_params.sigma_input.inverse());
    assert(inp_chol.info() == Eigen::Success); // will fail if cov isn't positive definite
    Eigen::Matrix2d sqrt_W_inp = inp_chol.matrixL().transpose();

#if SPLINE_TYPE != 5
    // setup estimator
    diff_flat::Estimator2WRParams est_params;
    est_params.est_cam_ext = sim_params.est_cam_ext;
    est_params.est_imu_ext = sim_params.est_imu_ext;
    est_params.est_wheel_constants = sim_params.est_wheel_constants;
    est_params.est_inp_time_offset = sim_params.est_inp_time_offset;
    est_params.bound_inp_time_offset = sim_params.bound_inp_time_offset;
    est_params.use_precalibrated_imu_cam_transformation = sim_params.use_precalibrated_imu_cam_transformation;
    est_params.g = sim_params.gravity;
    est_params.use_bias_splines = sim_params.use_bias_splines;
    est_params.bias_spline_k = sim_params.bias_spline_k;
    est_params.bias_spline_dt = sim_params.bias_spline_dt;
    est_params.R_w_b = sim_params.R_w_b_guess;
    est_params.T_c_w = sim_params.T_c_w_guess;
    est_params.dt_input = sim_params.dt_input_guess;
    est_params.gyro_bias = sim_params.gyro_bias_guess;
    est_params.accel_bias = sim_params.accel_bias_guess;
    est_params.T_b_c = sim_params.T_b_c;
    est_params.cam_mat = sim_params.cam_mat;
    est_params.aruco_side_length = sim_params.aruco_side_length;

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

    if(sim_params.use_imu) est->add_imu_measurements(z_imu, sqrt_W_imu);
    if(sim_params.use_landmark_poses) 
    {
      if(!sim_params.est_use_const_pose_cov) 
      {
        Eigen::Matrix2d cam_W = sim_params.sigma_cam_pix.inverse();
        est->add_lm_pose_measurements(z_land, cam_W);
      }
      else est->add_lm_pose_measurements(z_land, sqrt_W_lm);
    }
#if SPLINE_TYPE == 0
    if(sim_params.use_input) 
    {
      // can only use inputs if using differential flatness
      // have to cast to derived because base doesn't have this function
      static_cast<EstT*>(est.get())->add_input_measurements(z_inp, sqrt_W_inp);
    }
    if(sim_params.use_truth_pos) 
    {
      std::shared_ptr<std::vector<std::pair<double, Eigen::Vector2d>>> truth_positions(new std::vector<std::pair<double, Eigen::Vector2d>>);
      for(int tt = 0; tt < t_vec.size(); ++tt)
        truth_positions->push_back(std::make_pair(t_vec[tt], T_iw[tt].inverse().translation().head<2>()));
      static_cast<EstT*>(est.get())->add_truth_position_measurements(truth_positions);
    }
#endif
    est->set_landmark_truth(sim_params.lm_poses);

#if SPLINE_TYPE == 0
    // TODO: give spline estimator an initial guess
    // TODO: truth control points will only work if spline_type == R2
    std::vector<Eigen::Vector2d> const* init_guess = sim_params.seed_est_with_truth ? &sim_params.truth_control_points : nullptr;
    est->init_spline(sim_params.spline_dt, sim_params.spline_k, init_guess);
    diff_flat::TwoWheelRobotParams robot_params(sim_params.wheel_radius, sim_params.wheel_base, 
      sim_params.k_wheel_guess(0), sim_params.k_wheel_guess(1));
    static_cast<EstT*>(est.get())->init_robot_model(robot_params);
#else
    est->init_spline(sim_params.spline_dt, sim_params.spline_k);
#endif

    // solve the problem
    ceres::Solver::Summary summary = est->solve(sim_params.print_est_progress);
    std::shared_ptr<SplineT> spline = est->get_spline();

    // create time vector for sampling results
    std::vector<double> t_samp_vec;
    if(sim_params.sample_at_image_times)
    {
      for(auto const& z : *z_land) t_samp_vec.push_back(z.first);
    }
    else
    {
      t_samp_vec.push_back(spline->get_time_range().start);
      while(t_samp_vec.back() < (spline->get_time_range().end - sim_params.spline_dt))
        t_samp_vec.push_back(t_samp_vec.back() + sim_params.time_step);
    }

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
      se3 T_samp = embed_se2_to_se3(T_samp_2, sim_params.wheel_radius).inverse();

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
      se3 T_samp = embed_se2_to_se3(T_i_w_2.inverse(), sim_params.wheel_radius).inverse();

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
      se3 T_samp = embed_se2_to_se3(T_w_i_2, sim_params.wheel_radius).inverse();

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
      se3 T_samp = sim_params.T_w_b.inverse() * T_i_b;
      vec6 twist_samp = sim_params.T_w_b.inverse().Ad() * (-twist_b);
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
      se3 T_samp = sim_params.T_w_b.inverse() * T_i_b;
      // TODO: I think the velocity also needs p x omega, but I'm not sure from which frames
      vec6 twist_samp = (vec6() << T_samp.rotation() * v_i_om.head<3>(), sim_params.T_w_b.rotation().inverse() * (-v_i_om.tail<3>())).finished();
      vec2 inp_samp = vec2::Zero();

      T_opt.push_back(T_samp);
      twist_opt.push_back(twist_samp);
      inp_opt.push_back(inp_samp);
    }
#endif

    // get optimized imu biases
    std::vector<vec3> gyro_bias_opt;
    std::vector<vec3> accel_bias_opt;
    if(sim_params.use_imu)
    {
      vec3 gyro_bias_const, accel_bias_const;
      std::shared_ptr<spline::RnSpline<Eigen::Map<vec3>, 3>> gyro_bias_spline, accel_bias_spline;
      if(sim_params.use_bias_splines)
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
        if(sim_params.use_bias_splines)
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

    // std::vector<std::pair<double, Eigen::Vector2d>> truth_positions;
    // for(int tt = 0; tt < t_vec.size(); ++tt)
    //   truth_positions.push_back(std::make_pair(t_vec[tt], T_iw[tt].inverse().translation().head<2>()));
    // std::shared_ptr<spline::RnSpline<Eigen::Map<vec2>, 2>> spline = est.compute_truth_spline(truth_positions, sim_params.spline_k, sim_params.spline_dt);

    // print calibrated parameters
    if(sim_params.print_calib_params)
    {
#if SPLINE_TYPE == 0
      if(sim_params.use_imu)
      {
        if(!sim_params.use_precalibrated_imu_cam_transformation && sim_params.est_imu_ext) 
          std::cout << "R_w_b: \n\tTruth: " << sim_params.T_w_b.rotation().matrix() << "\n\tEst: " 
          << static_cast<EstT*>(est.get())->get_imu_ext().matrix() << "\n\tError: " << (sim_params.T_w_b.rotation() * static_cast<EstT*>(est.get())->get_imu_ext().inverse()).Log() << "\n\n";
      }

      if(sim_params.use_landmark_poses)
        if(sim_params.est_cam_ext) std::cout << "T_c_w: \n\tTruth: " << sim_params.T_c_w.matrix() << "\n\tEst: " 
          << static_cast<EstT*>(est.get())->get_cam_ext().matrix() << "\n\tError: " << (sim_params.T_c_w * static_cast<EstT*>(est.get())->get_cam_ext().inverse()).Log() << "\n\n";

      if(sim_params.use_input)
      {
        if(sim_params.est_wheel_constants) std::cout << "K_wheel: \n\tTruth: " << (Eigen::Vector2d() << sim_params.k_r, sim_params.k_l).finished() << "\n\tEst: " << static_cast<EstT*>(est.get())->get_wheel_constants() << "\n\n";
        if(sim_params.est_inp_time_offset) std::cout << "Input time offset \n\tTruth: " << sim_params.dt_input << "\n\tEst: " << static_cast<EstT*>(est.get())->get_input_time_offset() << "\n\n";
      }
#elif SPLINE_TYPE == 3 || SPLINE_TYPE == 4
      if(sim_params.use_imu)
      {
        if(sim_params.est_imu_ext)
          std::cout << "R_w_b: \n\tTruth: " << sim_params.T_w_b.rotation().matrix() << "\n\tEst: " 
          << static_cast<EstT*>(est.get())->get_imu_ext().matrix() << "\n\tError: " << (sim_params.T_w_b.rotation() * static_cast<EstT*>(est.get())->get_imu_ext().inverse()).Log() << "\n\n";
      }
#endif
    }

#else
    diff_flat::Estimator2WRgtsamParams est_params;
    est_params.g = sim_params.gravity;
    est_params.T_b_c = sim_params.T_b_c;
    est_params.cam_mat = sim_params.cam_mat;
    est_params.aruco_side_length = sim_params.aruco_side_length;

    std::unique_ptr<diff_flat::Estimator2WRgtsam> est(new diff_flat::Estimator2WRgtsam(est_params));
    if(sim_params.use_imu) est->add_imu_measurements(z_imu, (Eigen::Matrix<double, 6, 6>() << sim_params.sigma_gyro, Eigen::Matrix3d::Zero(),
                                                                                      Eigen::Matrix3d::Zero(), sim_params.sigma_accel).finished(),
                                                            (Eigen::Matrix<double, 6, 6>() << sim_params.sigma_g_bias, Eigen::Matrix3d::Zero(),
                                                                                      Eigen::Matrix3d::Zero(), sim_params.sigma_a_bias).finished());
    if(sim_params.use_landmark_poses) 
    {
      if(!sim_params.est_use_const_pose_cov) 
      {
        Eigen::Matrix2d cam_W = sim_params.sigma_cam_pix.inverse();
        est->add_lm_pose_measurements(z_land, cam_W);
      }
      else est->add_lm_pose_measurements(z_land, sqrt_W_lm);
    }
    est->set_landmark_truth(sim_params.lm_poses);

    diff_flat::gtsamSolveStats solve_stats = est->solve(sim_params.print_est_progress);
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
      T_opt.push_back(sim_params.T_w_b.inverse() * imu_opt_poses->at(i).second);
      twist_opt.push_back(vec6::Zero());
      inp_opt.push_back(vec2::Zero());
      gyro_bias_opt.push_back(vec3::Zero());
      accel_bias_opt.push_back(vec3::Zero());
    }
#endif

    if(sim_params.log_results)
    {
      boost::filesystem::path dir(sim_params.log_directory);
      if(!boost::filesystem::exists(dir))
      {
        std::cout << "Creating folder " << sim_params.log_directory << "\n";
        if(!boost::filesystem::create_directory(sim_params.log_directory))
          std::cout << "Couldn't create the folder!\n";
      }

      std::ofstream truth_file(sim_params.log_directory + "truth.txt");
      for(int i = 0; i < t_vec.size(); ++i)
      {
        vec3 p_wi_i = T_iw[i].inverse().translation();
        vec3 r_iw = T_iw[i].rotation().Log();
        truth_file << t_vec[i] << " " << p_wi_i(0) << " " << p_wi_i(1) << " " << p_wi_i(2) << " " << r_iw(0) << " " << r_iw(1) << " " << r_iw(2) << " "
          << twist_wi_w[i](0) << " " << twist_wi_w[i](1) << " " << twist_wi_w[i](2) << " " << twist_wi_w[i](3) << " " << twist_wi_w[i](4) << " " << twist_wi_w[i](5) << " "
          << twist_dot_wi_w[i](0) << " " << twist_dot_wi_w[i](1) << " " << twist_dot_wi_w[i](2) << " " << twist_dot_wi_w[i](3) << " " << twist_dot_wi_w[i](4) << " " << twist_dot_wi_w[i](5) << " " 
          << input[i](0) << " " << input[i](1) << " "
          << gyro_bias[i](0) << " " << gyro_bias[i](1) << " " << gyro_bias[i](2) << " " << accel_bias[i](0) << " " << accel_bias[i](1) << " " << accel_bias[i](2) << "\n";
      }

      std::ofstream opt_file(sim_params.log_directory + "opt.txt");
      for(int i = 0; i < t_samp_vec.size(); ++i)
      {
        vec3 p_wi_i = T_opt[i].inverse().translation();
        vec3 r_iw = T_opt[i].rotation().Log();
        opt_file << t_samp_vec[i] << " " << p_wi_i(0) << " " << p_wi_i(1) << " " << p_wi_i(2) << " " << r_iw(0) << " " << r_iw(1) << " " << r_iw(2) << " "
          << twist_opt[i](0) << " " << twist_opt[i](1) << " " << twist_opt[i](2) << " " << twist_opt[i](3) << " " << twist_opt[i](4) << " " << twist_opt[i](5) << " "
          << inp_opt[i](0) << " " << inp_opt[i](1) << " "
          << gyro_bias_opt[i](0) << " " << gyro_bias_opt[i](1) << " " << gyro_bias_opt[i](2) << " " << accel_bias_opt[i](0) << " " << accel_bias_opt[i](1) << " " << accel_bias_opt[i](2) << "\n";
      }

      std::ofstream truth_cam_file(sim_params.log_directory + "truth_cam.txt");
      for(int i = 0; i < t_vec.size(); ++i)
      {
        se3 T_i_cam = sim_params.T_c_w.inverse() * T_iw[i];
        vec3 p_ci_i = T_i_cam.inverse().translation();
        vec3 r_ic = T_i_cam.rotation().Log();
        truth_cam_file << t_vec[i] << " " << p_ci_i(0) << " " << p_ci_i(1) << " " << p_ci_i(2) << " " << r_ic(0) << " " << r_ic(1) << " " << r_ic(2) << "\n";
      }

      std::ofstream opt_cam_file(sim_params.log_directory + "opt_cam.txt");
      for(int i = 0; i < t_samp_vec.size(); ++i)
      {
#if SPLINE_TYPE == 0
        se3 T_i_cam = static_cast<EstT*>(est.get())->get_cam_ext().inverse() * T_opt[i];
#else
        se3 T_i_cam = sim_params.T_c_w_guess.inverse() * T_opt[i];
#endif
        vec3 p_ci_i = T_i_cam.inverse().translation();
        vec3 r_ic = T_i_cam.rotation().Log();
        opt_cam_file << t_samp_vec[i] << " " << p_ci_i(0) << " " << p_ci_i(1) << " " << p_ci_i(2) << " " << r_ic(0) << " " << r_ic(1) << " " << r_ic(2) << "\n";
      }

      std::ofstream landmark_file(sim_params.log_directory + "lm.txt");
      for(int i = 0; i < sim_params.lm_poses.size(); ++i)
      {
        vec3 pos = sim_params.lm_poses[i].inverse().translation();
        vec3 rot = sim_params.lm_poses[i].rotation().Log();

        landmark_file << pos(0) << " " << pos(1) << " " << pos(2) << " " << rot(0) << " " << rot(1) << " " << rot(2) << "\n";
      }

      std::ofstream imu_file(sim_params.log_directory + "imu.txt");
      for(auto const& z : *z_imu)
      {
        imu_file << z.first << " " << z.second(0) << " " << z.second(1) << " " << z.second(2) << " " << z.second(3) << " " << z.second(4) << " " << z.second(5) << "\n";
      }
    }


    // compute errors and save run metrics
    double cam_pose_err = 0.0;
    double cam_vel_err = 0.0;
    double inp_err = 0.0;
    for(int ii = 0; ii < t_samp_vec.size(); ++ii)
    {
      int truth_index = round(t_samp_vec[ii] / sim_params.time_step);
      se3 T_ic_true = sim_params.T_c_w.inverse() * T_iw[truth_index];
      vec6 twist_ci_c_true = sim_params.T_c_w.inverse().Ad() * twist_wi_w[truth_index];
#if SPLINE_TYPE == 0
      se3 T_cw_guess = static_cast<EstT*>(est.get())->get_cam_ext();
#else
      se3 T_cw_guess = sim_params.T_c_w_guess;
#endif
      se3 T_ic_opt = T_cw_guess.inverse() * T_opt[ii];
      vec6 twist_ci_c_opt = T_cw_guess.inverse().Ad() * twist_opt[ii];

      cam_pose_err += std::pow((T_ic_true * T_ic_opt.inverse()).Log().norm(), 2.0);
      cam_vel_err += std::pow((twist_ci_c_true - twist_ci_c_opt).norm(), 2.0);
      inp_err += std::pow((input[truth_index] - inp_opt[ii]).norm(), 2.0);
    }
    double cam_pose_rmse = std::sqrt(cam_pose_err/t_samp_vec.size());
    double cam_vel_rmse = std::sqrt(cam_vel_err/t_samp_vec.size());
    double inp_rmse = std::sqrt(inp_err/t_samp_vec.size());

    if(cam_pose_rmse > sim_params.failure_tolerance)
    {
      std::cout << "Run failed. Skipping!\n";
      nn--;
      continue;
    }

#if SPLINE_TYPE == 0
    T_cw_err_vec.push_back(sim_params.est_cam_ext ? (sim_params.T_c_w * static_cast<EstT*>(est.get())->get_cam_ext().inverse()).Log().norm() : 0.0);
    k_err_vec.push_back(sim_params.est_wheel_constants ? ((Eigen::Vector2d() << sim_params.k_r, sim_params.k_l).finished() - static_cast<EstT*>(est.get())->get_wheel_constants()).norm() : 0.0);
    dt_err_vec.push_back(sim_params.est_inp_time_offset ? std::abs(sim_params.dt_input - static_cast<EstT*>(est.get())->get_input_time_offset()) : 0.0);
#else
    T_cw_err_vec.push_back(0.0);
    k_err_vec.push_back(0.0);
    dt_err_vec.push_back(0.0);
#endif
    cam_pose_rmse_vec.push_back(cam_pose_rmse);
    cam_vel_rmse_vec.push_back(cam_vel_rmse);
    inp_rmse_vec.push_back(inp_rmse);
#if SPLINE_TYPE == 1
    // SE(2) is taking a second to start the first iteration, and counts that second toward the solve time.
    // None of the other estimation types are doing that, so get rid of the first iteration time for fair comparison.
    solve_time_vec.push_back((summary.total_time_in_seconds - summary.iterations[0].iteration_time_in_seconds) * (1.0 + 1.0/(static_cast<double>(summary.iterations.size()) - 1.0)));
    num_iter_vec.push_back(static_cast<double>(summary.iterations.size()));
#elif SPLINE_TYPE == 5
    solve_time_vec.push_back(solve_stats.time);
    num_iter_vec.push_back(solve_stats.iterations);
#else
    solve_time_vec.push_back(summary.total_time_in_seconds);
    num_iter_vec.push_back(static_cast<double>(summary.iterations.size()));
#endif
    time_per_iter_vec.push_back(solve_time_vec.back()/num_iter_vec.back());
    std::cout << "Run " << nn << ". Cam pose, cam vel, inp rmse, T_cw err, k err, dt err, time, iter, time per iter: " << cam_pose_rmse << ", " << cam_vel_rmse << ", " << inp_rmse << ", " << T_cw_err_vec.back() << ", " 
                                                                                << k_err_vec.back() << ", " << dt_err_vec.back() << ", " << solve_time_vec.back() << ", " << num_iter_vec.back() << ", " 
                                                                                << time_per_iter_vec.back() << "\n";

  }

  std::cout << "Done. Avg. cam pose, cam vel, inp rmse, T_cw err, k err, dt err, time, iter, time per iter: " << compute_average(cam_pose_rmse_vec) << ", " << compute_average(cam_vel_rmse_vec) << ", " 
            << compute_average(inp_rmse_vec) << ", " << compute_average(T_cw_err_vec) << ", " << compute_average(k_err_vec) << ", " << compute_average(dt_err_vec) << ", " 
            << compute_average(solve_time_vec) << ", " << compute_average(num_iter_vec) << ", " << compute_average(time_per_iter_vec) << "\n";

  return 0;
}