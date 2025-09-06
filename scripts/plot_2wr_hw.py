import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.spatial.transform import Rotation

def plot_coordinate_axes(ax, t, R):
  ax.quiver(t.item(0), t.item(1), t.item(2), R.item(0,0), R.item(1,0), R.item(2,0), length=0.2, color='r')
  ax.quiver(t.item(0), t.item(1), t.item(2), R.item(0,1), R.item(1,1), R.item(2,1), length=0.2, color='g')
  ax.quiver(t.item(0), t.item(1), t.item(2), R.item(0,2), R.item(1,2), R.item(2,2), length=0.2, color='b')

def plot_lm_poses(ax, lm_data):
  for i in range(lm_data.shape[0]):
    if not np.any(lm_data[i,:]):
      continue
    t = lm_data[i,:3]
    # get rotation from landmark to inertial
    # then columns represent coordinate axes of landmark frame in inertial frame
    R = Rotation.from_rotvec(lm_data[i,3:]).as_matrix().T
    plot_coordinate_axes(ax, t, R)


def main():

  save_figs = True
  
  directory = "../data/hw_2wr/"

  mocap_data = np.loadtxt(directory + "mocap.txt", dtype=float)

  t = mocap_data[:,0]
  x = mocap_data[:,1]
  y = mocap_data[:,2]
  z = mocap_data[:,3]
  r0 = mocap_data[:,4]
  r1 = mocap_data[:,5]
  r2 = mocap_data[:,6]

  inp_data = np.loadtxt(directory + "inp.txt", dtype=float)
  t_inp = inp_data[:,0]
  r_inp = inp_data[:,1]
  l_inp = inp_data[:,2]

  opt_data = np.loadtxt(directory + "opt.txt", dtype=float)

  t_opt = opt_data[:,0]
  x_opt = opt_data[:,1]
  y_opt = opt_data[:,2]
  z_opt = opt_data[:,3]
  r0_opt = opt_data[:,4]
  r1_opt = opt_data[:,5]
  r2_opt = opt_data[:,6]
  v0_opt = opt_data[:,7]
  v1_opt = opt_data[:,8]
  v2_opt = opt_data[:,9]
  om0_opt = opt_data[:,10]
  om1_opt = opt_data[:,11]
  om2_opt = opt_data[:,12]
  dr_opt = opt_data[:,13]
  dl_opt = opt_data[:,14]
  b_g_x_opt = opt_data[:,15]
  b_g_y_opt = opt_data[:,16]
  b_g_z_opt = opt_data[:,17]
  b_a_x_opt = opt_data[:,18]
  b_a_y_opt = opt_data[:,19]
  b_a_z_opt = opt_data[:,20]

  opt_cam_data = np.loadtxt(directory + "opt_cam.txt", dtype=float)

  t_opt_cam = opt_cam_data[:,0]
  x_opt_cam = opt_cam_data[:,1]
  y_opt_cam = opt_cam_data[:,2]
  z_opt_cam = opt_cam_data[:,3]
  r0_opt_cam = opt_cam_data[:,4]
  r1_opt_cam = opt_cam_data[:,5]
  r2_opt_cam = opt_cam_data[:,6]

  lm_data = np.loadtxt(directory + "lm.txt", dtype=float)
  if len(lm_data.shape) == 1:
    lm_data = np.array([lm_data.tolist()])

  imu_data = np.loadtxt(directory + "imu.txt", dtype=float)

  t_imu = imu_data[:,0]
  gyro_x = imu_data[:,1]
  gyro_y = imu_data[:,2]
  gyro_z = imu_data[:,3]
  accel_x = imu_data[:,4]
  accel_y = imu_data[:,5]
  accel_z = imu_data[:,6]

  fig, ax = plt.subplots(6,1)
  ax[0].plot(t-t[0], x)
  ax[1].plot(t-t[0], y)
  ax[2].plot(t-t[0], z)
  ax[3].plot(t-t[0], r0)
  ax[4].plot(t-t[0], r1)
  ax[5].plot(t-t[0], r2)
  ax[0].plot(t_opt-t_opt[0], x_opt)
  ax[1].plot(t_opt-t_opt[0], y_opt)
  ax[2].plot(t_opt-t_opt[0], z_opt)
  ax[3].plot(t_opt-t_opt[0], r0_opt)
  ax[4].plot(t_opt-t_opt[0], r1_opt)
  ax[5].plot(t_opt-t_opt[0], r2_opt)
  ax[0].set_title("D0")

  fig, ax = plt.subplots(6,1)
  ax[0].plot(t_opt-t_opt[0], v0_opt)
  ax[1].plot(t_opt-t_opt[0], v1_opt)
  ax[2].plot(t_opt-t_opt[0], v2_opt)
  ax[3].plot(t_opt-t_opt[0], om0_opt)
  ax[4].plot(t_opt-t_opt[0], om1_opt)
  ax[5].plot(t_opt-t_opt[0], om2_opt)
  ax[0].set_title("D1")

  fig, ax = plt.subplots(6,1)
  ax[0].plot(t_opt-t_opt[0], b_g_x_opt)
  ax[1].plot(t_opt-t_opt[0], b_g_y_opt)
  ax[2].plot(t_opt-t_opt[0], b_g_z_opt)
  ax[3].plot(t_opt-t_opt[0], b_a_x_opt)
  ax[4].plot(t_opt-t_opt[0], b_a_y_opt)
  ax[5].plot(t_opt-t_opt[0], b_a_z_opt)
  ax[0].set_title("IMU biases")

  fig, ax = plt.subplots(2,1)
  ax[0].plot(t_inp-t_inp[0], r_inp)
  ax[1].plot(t_inp-t_inp[0], l_inp)
  ax[0].plot(t_opt-t_opt[0], dr_opt)
  ax[1].plot(t_opt-t_opt[0], dl_opt)
  ax[0].set_title("Input")

  fig, ax = plt.subplots(6,1)
  ax[0].plot(t_imu, gyro_x)
  ax[1].plot(t_imu, gyro_y)
  ax[2].plot(t_imu, gyro_z)
  ax[3].plot(t_imu, accel_x)
  ax[4].plot(t_imu, accel_y)
  ax[5].plot(t_imu, accel_z)
  ax[0].set_title("IMU")

  fig, ax = plt.subplots(6,1)
  ax[0].plot(t[:-18]-t[0], x[:-18])
  ax[1].plot(t[:-18]-t[0], y[:-18])
  ax[2].plot(t[:-18]-t[0], z[:-18])
  ax[3].plot(t[:-18]-t[0], r0[:-18])
  ax[4].plot(t[:-18]-t[0], r1[:-18])
  ax[5].plot(t[:-18]-t[0], r2[:-18])
  ax[0].plot(t_opt_cam-t_opt_cam[0], x_opt_cam)
  ax[1].plot(t_opt_cam-t_opt_cam[0], y_opt_cam)
  ax[2].plot(t_opt_cam-t_opt_cam[0], z_opt_cam)
  ax[3].plot(t_opt_cam-t_opt_cam[0], r0_opt_cam)
  ax[4].plot(t_opt_cam-t_opt_cam[0], r1_opt_cam)
  ax[5].plot(t_opt_cam-t_opt_cam[0], r2_opt_cam)
  ax[0].set_title("Cam")

  # fig = plt.figure(figsize=(10,5))
  fig = plt.figure(figsize=(8,4))
  ax = fig.add_subplot(111, projection='3d')
  plot_lm_poses(ax, lm_data)
  ax.plot(x_opt, y_opt, z_opt, label='est wheels', c='tab:green')
  ax.plot(x[:-18], y[:-18], z[:-18], label='true cam', c='tab:blue')
  ax.plot(x_opt_cam, y_opt_cam, z_opt_cam, label='est cam', c='tab:orange')
  

  # calib traj
  # ax.set_xlim([-1.2, 1.2])
  # ax.set_ylim([-1.2, 1.2])
  # ax.set_zlim([-0.7, 0.7])
  # ax.view_init(elev=35, azim=15)

  # arc traj
  # ax.set_xlim([-1.8, 0.6])
  # ax.set_ylim([-1.0, 1.4])
  # ax.set_zlim([-0.3, 1.2])
  # ax.view_init(30.0, 180.0)

  # sin traj
  # ax.set_xlim([-1.2, 1.2])
  # ax.set_ylim([-1.2, 1.2])
  # ax.set_zlim([-0.7, 0.7])
  # ax.view_init(elev=45, azim=0)

  # sin traj
  ax.set_xlim([-1.2, 1.2])
  ax.set_ylim([-1.4, 1.0])
  ax.set_zlim([-0.7, 0.7])
  ax.view_init(elev=45, azim=0)

  handles, labels = plt.gca().get_legend_handles_labels()
  legend_order = [1,2,0]

  ax.legend([handles[idx] for idx in legend_order],[labels[idx] for idx in legend_order])
  ax.set_xlabel('x (m)')
  ax.set_ylabel('y (m)')
  ax.set_zlabel('z (m)')

  if save_figs:
    fig.savefig('fig8_traj_gtsam_hw.png', dpi=300, bbox_inches="tight")

  plt.show()

if __name__ == "__main__":
  main()