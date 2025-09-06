#include "vision/aruco_detector_node.h"

namespace aruco_detector
{

ArucoDetectorNode::ArucoDetectorNode() :
  nh_{}, nh_private_{}, it_{nh_}, aruco_detector_{}
{
  std::string image_topic;
  if(!nh_private_.getParam("/camera_params/image_topic", image_topic))
  {
    ROS_FATAL("You must set /camera_params/image_topic to run the aruco detector!");
    ros::shutdown();
  }

  image_sub_ = nh_.subscribe(image_topic, 1, &ArucoDetectorNode::image_callback, this);
  poses_pub_ = nh_.advertise<spline_est::ArucoPoseList>("aruco_poses", 10);
  
  nh_private_.param<bool>("/aruco_detector_params/draw_poses", draw_poses_, false);
  if(draw_poses_) draw_image_pub_ = it_.advertise("aruco_image", 1);

  setup_detector();
}

void ArucoDetectorNode::setup_detector()
{
  ArucoDetectorParams detector_params;
  double k1, k2, p1, p2, fx, fy, cx, cy; 
  nh_private_.param<double>("/camera_params/distortion_parameters/k1", k1, 0.0);
  nh_private_.param<double>("/camera_params/distortion_parameters/k2", k2, 0.0);
  nh_private_.param<double>("/camera_params/distortion_parameters/p1", p1, 0.0);
  nh_private_.param<double>("/camera_params/distortion_parameters/p2", p2, 0.0);
  nh_private_.param<double>("/camera_params/projection_parameters/fx", fx, 600.0);
  nh_private_.param<double>("/camera_params/projection_parameters/fy", fy, 600.0);
  nh_private_.param<double>("/camera_params/projection_parameters/cx", cx, 320.0);
  nh_private_.param<double>("/camera_params/projection_parameters/cy", cy, 240.0);

  nh_private_.param<double>("/aruco_detector_params/marker_size", detector_params.marker_size, 0.1);
  detector_params.K = (cv::Mat_<double>(3,3) << fx, 0, cx, 0, fy, cy, 0, 0, 1);
  detector_params.D = (cv::Mat_<double>(4,1) << k1, k2, p1, p2);
  detector_params.draw_poses = draw_poses_;

  aruco_detector_.set_params(detector_params);
}

void ArucoDetectorNode::image_callback(const sensor_msgs::ImageConstPtr msg)
{
  cv_bridge::CvImageConstPtr cv_ptr;
  try
  {
    cv_ptr = cv_bridge::toCvCopy(msg, sensor_msgs::image_encodings::BGR8);
  }
  catch(cv_bridge::Exception& e)
  {
    ROS_ERROR("cv_bridge exception: %s", e.what());
    return;
  }

  std::map<int, lie_groups::SE3d> poses = aruco_detector_.process(cv_ptr->image);
  if(!poses.empty())
  {
    spline_est::ArucoPoseList pose_list_msg;
    pose_list_msg.header = msg->header;
    for(auto const& it : poses)
    {
      Eigen::Vector3d pos = it.second.translation();
      Eigen::Quaterniond quat = it.second.rotation().mem();
      spline_est::ArucoPose pose_msg;
      pose_msg.id = it.first;
      pose_msg.pose.position.x = pos(0);
      pose_msg.pose.position.y = pos(1);
      pose_msg.pose.position.z = pos(2);
      
      pose_msg.pose.orientation.w = quat.w();
      pose_msg.pose.orientation.x = quat.x();
      pose_msg.pose.orientation.y = quat.y();
      pose_msg.pose.orientation.z = quat.z();

      pose_list_msg.aruco_poses.push_back(pose_msg);
    }

    poses_pub_.publish(pose_list_msg);
  }

  if(draw_poses_)
  {
    cv::Mat draw_image = aruco_detector_.get_draw_image();
    cv_bridge::CvImage image_bridge = 
      cv_bridge::CvImage(msg->header, sensor_msgs::image_encodings::BGR8, draw_image);
    sensor_msgs::Image draw_image_msg;
    image_bridge.toImageMsg(draw_image_msg);
    draw_image_pub_.publish(draw_image_msg);
  }
}

} // namespace aruco_detector

int main(int argc, char **argv)
{
  ros::init(argc, argv, "aruco_detector");
  aruco_detector::ArucoDetectorNode *node = new aruco_detector::ArucoDetectorNode();

  ros::spin();

  delete node;

  return 0;
}