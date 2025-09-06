#pragma once

#include <vector>
#include <map>
#include <Eigen/Dense>
#include <opencv2/opencv.hpp>
#include <opencv2/aruco.hpp>
#include <opencv2/core/eigen.hpp>

#include "lie_groups/so3.hpp"
#include "lie_groups/se3.hpp"

namespace aruco_detector
{

struct ArucoDetectorParams
{
  cv::Mat K;
  cv::Mat D;

  bool draw_poses;
  double marker_size;
};

class ArucoDetector
{
public:
  ArucoDetector();

  void set_params(ArucoDetectorParams params);
  std::map<int, lie_groups::SE3d> process(cv::Mat const& image);
  cv::Mat const& get_draw_image();

private:

  ArucoDetectorParams params_;
  cv::Ptr<cv::aruco::Dictionary> aruco_dictionary_;
  cv::Mat draw_image_;
};

} // namespace aruco_detector