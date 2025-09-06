#pragma once

#include <map>
#include <string>
#include <ros/ros.h>
#include <sensor_msgs/Image.h>
#include <cv_bridge/cv_bridge.h>
#include <image_transport/image_transport.h>
#include <sensor_msgs/image_encodings.h>
#include <opencv2/opencv.hpp>
#include <Eigen/Dense>
#include "spline_est/ArucoPose.h"
#include "spline_est/ArucoPoseList.h"

#include "lie_groups/se3.hpp"
#include "vision/aruco_detector.h"

namespace aruco_detector
{

class ArucoDetectorNode
{
public:
  ArucoDetectorNode();
  float spin();

private:
  void setup_detector();
  void image_callback(const sensor_msgs::ImageConstPtr msg);

  ros::NodeHandle nh_;
  ros::NodeHandle nh_private_;
  image_transport::ImageTransport it_;
  ros::Subscriber image_sub_;
  ros::Publisher poses_pub_;
  image_transport::Publisher draw_image_pub_;

  ArucoDetector aruco_detector_;
  bool draw_poses_;

};

} // namespace aruco_detector