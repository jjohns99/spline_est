import rosbag

directory = "/home/jake/rosbags/cam_rtk_realsense_calibration/"
bagname = "cam_imu1_norm_ts"

downsample_factor = 2
num_msg = 0

first_msg = True
with rosbag.Bag(directory + bagname + '_downsample.bag', 'w') as outbag:
    for topic, msg, t in rosbag.Bag(directory + bagname + '.bag').read_messages():
      if topic == "/camera/imu":
        if num_msg == downsample_factor - 1:
          num_msg = 0
          continue
        else:
          num_msg += 1
      outbag.write(topic, msg, msg.header.stamp)
