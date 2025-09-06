cmake_minimum_required(VERSION 3.5)
project(spline_est)

add_compile_options(-std=c++17 -fvisibility=hidden)
set(CMAKE_BUILD_TYPE "Release")

set(CMAKE_CXX_FLAGS "-fopenmp")

find_package(catkin REQUIRED COMPONENTS
  roscpp
  rospy
  rosbag
  sensor_msgs
  geometry_msgs
  nav_msgs
  kobuki_msgs
  cv_bridge
  image_transport
  message_generation
)

find_package(Eigen3 REQUIRED NO_MODULE)
find_package(GTest REQUIRED)
find_package(Ceres REQUIRED)
find_package(OpenCV 4.4.0 REQUIRED)
find_package(GTSAM REQUIRED)

set(Boost_USE_STATIC_LIBS OFF) 
set(Boost_USE_MULTITHREADED ON)  
set(Boost_USE_STATIC_RUNTIME OFF)
find_package(Boost 1.45.0 COMPONENTS filesystem REQUIRED)

add_message_files(
  DIRECTORY msg
  FILES
  ArucoPose.msg
  ArucoPoseList.msg
)

generate_messages(
  DEPENDENCIES
  std_msgs
  geometry_msgs
)

catkin_package(
  INCLUDE_DIRS include
  CATKIN_DEPENDS roscpp rospy rosbag sensor_msgs geometry_msgs kobuki_msgs cv_bridge image_transport message_runtime
)

include_directories(include
  ${catkin_INCLUDE_DIRS}
	${EIGEN3_INCLUDE_DIR}
  ${CERES_INCLUDE_DIRS}
  ${Boost_INCLUDE_DIRS})

add_executable(spline_test src/test/spline_test.cpp)

add_executable(lie_spline_jac_test
    src/test/lie_spline_jac_test.cpp)
target_link_libraries(lie_spline_jac_test
    ${GTEST_LIBRARIES} 
    ${GTEST_MAIN_LIBRARIES} 
    pthread)

add_executable(lie_group_jac_test
    src/lie_groups/test/jac_test.cpp)
target_link_libraries(lie_group_jac_test
    ${GTEST_LIBRARIES} 
    ${GTEST_MAIN_LIBRARIES}
    pthread)

add_executable(se2_sim src/sim/se2_sim.cpp)
target_link_libraries(se2_sim 
    ${CERES_LIBRARIES})

add_executable(unicycle_df_jac_test
    src/diff_flat/test/unicycle_df_jac_test.cpp
    src/diff_flat/models/unicycle_diff_flat.cpp)
target_link_libraries(unicycle_df_jac_test
    ${GTEST_LIBRARIES} 
    ${GTEST_MAIN_LIBRARIES} 
    pthread)

add_executable(se2_df_sim src/diff_flat/sim/se2_df_sim.cpp
                          src/diff_flat/models/unicycle_diff_flat.cpp
                          src/diff_flat/residuals/se2_df_spline_imu_residual.cpp
                          src/diff_flat/residuals/se2_df_spline_range_bearing_residual.cpp
                          src/diff_flat/residuals/se2_df_spline_input_residual.cpp
                          src/diff_flat/residuals/se2_df_spline_input_vel_residual.cpp
                          src/diff_flat/residuals/se2_df_spline_pose_eval_callback.cpp
                          src/diff_flat/estimator/se2_df_spline_optimizer.cpp)
target_link_libraries(se2_df_sim 
    ${CERES_LIBRARIES}
    ${Boost_LIBRARIES})

add_executable(sim_2wr src/diff_flat/sim/sim_2wr.cpp
                       src/diff_flat/models/two_wheel_robot.cpp
                       src/diff_flat/estimator/estimator_2wr.cpp
                       src/diff_flat/residuals/imu_residual_2wr.cpp
                       src/diff_flat/residuals/aruco_pose_residual_2wr.cpp
                       src/diff_flat/residuals/input_residual_2wr.cpp
                       src/diff_flat/residuals/se2_df_spline_pose_eval_callback.cpp
                       src/diff_flat/estimator/estimator_2wr_gtsam.cpp
                       src/diff_flat/residuals/gtsam_aruco_pose.cpp
                       src/vision/aruco_pose_estimator.cpp
                       src/vision/camera_projection_residual.cpp
                       src/diff_flat/residuals/mocap_cam_residual_2wr.cpp)
target_link_libraries(sim_2wr 
    ${CERES_LIBRARIES}
    ${Boost_LIBRARIES}
    gtsam)

add_executable(play
    src/lie_groups/test/play.cpp)

# ROS nodes

add_executable(aruco_detector src/vision/aruco_detector_node.cpp
                              src/vision/aruco_detector.cpp)
add_dependencies(aruco_detector ${catkin_EXPORTED_TARGETS})
target_link_libraries(aruco_detector ${catkin_LIBRARIES} ${OpenCV_LIBS})

add_executable(se2_df_hw src/diff_flat/hw/se2_df_hw.cpp
                         src/diff_flat/models/unicycle_diff_flat.cpp
                         src/diff_flat/residuals/se2_df_spline_imu_residual.cpp
                         src/diff_flat/residuals/se2_df_spline_range_bearing_residual.cpp
                         src/diff_flat/residuals/se2_df_spline_input_residual.cpp
                         src/diff_flat/residuals/se2_df_spline_input_vel_residual.cpp
                         src/diff_flat/residuals/se2_df_spline_pose_eval_callback.cpp
                         src/diff_flat/estimator/se2_df_spline_optimizer.cpp)
add_dependencies(se2_df_hw ${catkin_EXPORTED_TARGETS})
target_link_libraries(se2_df_hw 
    ${catkin_LIBRARIES}
    ${CERES_LIBRARIES}
    ${Boost_LIBRARIES})

add_executable(hw_2wr src/diff_flat/hw/hw_2wr.cpp
                      src/diff_flat/models/two_wheel_robot.cpp
                      src/diff_flat/estimator/estimator_2wr.cpp
                      src/diff_flat/residuals/imu_residual_2wr.cpp
                      src/diff_flat/residuals/aruco_pose_residual_2wr.cpp
                      src/diff_flat/residuals/input_residual_2wr.cpp
                      src/diff_flat/residuals/se2_df_spline_pose_eval_callback.cpp
                      src/residuals/dummy_callback.cpp
                      src/diff_flat/residuals/mocap_cam_residual_2wr.cpp
                      src/diff_flat/estimator/estimator_2wr_gtsam.cpp
                      src/diff_flat/residuals/gtsam_aruco_pose.cpp)
add_dependencies(hw_2wr ${catkin_EXPORTED_TARGETS})
target_link_libraries(hw_2wr
    ${catkin_LIBRARIES}
    ${CERES_LIBRARIES}
    ${Boost_LIBRARIES}
    gtsam)