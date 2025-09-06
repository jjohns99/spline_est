#include "vision/aruco_detector.h"

namespace aruco_detector
{

ArucoDetector::ArucoDetector() :
  aruco_dictionary_{cv::aruco::getPredefinedDictionary(cv::aruco::DICT_6X6_50)}
{}

void ArucoDetector::set_params(ArucoDetectorParams params)
{
  params_ = params;
}

std::map<int, lie_groups::SE3d> ArucoDetector::process(cv::Mat const& image)
{
  std::vector<int> ids;
  std::vector<std::vector<cv::Point2f>> corners;
  cv::aruco::detectMarkers(image, aruco_dictionary_, corners, ids);

  image.copyTo(draw_image_);

  if(!ids.size())
  {
    return std::map<int, lie_groups::SE3d>();
  }

  std::vector<cv::Vec3d> rvecs, tvecs;
  cv::aruco::estimatePoseSingleMarkers(corners, params_.marker_size, params_.K, params_.D, rvecs, tvecs);

  std::map<int, lie_groups::SE3d> ret;
  for(int i = 0; i < ids.size(); ++i)
  {
    Eigen::Vector3d r, t;
    cv::cv2eigen(rvecs[i], r);
    cv::cv2eigen(tvecs[i], t);
    ret[ids[i]] = lie_groups::SE3d(lie_groups::SO3d(r), t);
    if(params_.draw_poses) cv::drawFrameAxes(draw_image_, params_.K, params_.D, rvecs[i], tvecs[i], 0.1);
  }

  return ret;
}

cv::Mat const& ArucoDetector::get_draw_image()
{
  return draw_image_;
}

} // namespace aruco_detector