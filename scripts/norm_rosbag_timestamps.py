import rosbag

directory = "/home/jake/rosbags/cam_rtk_realsense_calibration/"
bagname = "cam_imu1"

first_msg = True
with rosbag.Bag(directory + bagname + '_norm_ts.bag', 'w') as outbag:
    for topic, msg, t in rosbag.Bag(directory + bagname + '.bag').read_messages():
      if first_msg:
        first_time = msg.header.stamp.secs
        first_msg = False
      stamp = msg.header.stamp
      stamp.secs -= first_time
      outbag.write(topic, msg, stamp)
