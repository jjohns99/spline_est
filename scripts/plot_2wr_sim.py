import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.spatial.transform import Rotation

def plot_coordinate_axes(ax, t, R):
  ax.quiver(t.item(0), t.item(1), t.item(2), R.item(0,0), R.item(1,0), R.item(2,0), length=1.0, color='r')
  ax.quiver(t.item(0), t.item(1), t.item(2), R.item(0,1), R.item(1,1), R.item(2,1), length=1.0, color='g')
  ax.quiver(t.item(0), t.item(1), t.item(2), R.item(0,2), R.item(1,2), R.item(2,2), length=1.0, color='b')

def plot_lm_poses(ax, lm_data):
  for i in range(lm_data.shape[0]):
    t = lm_data[i,:3]
    # get rotation from landmark to inertial
    # then columns represent coordinate axes of landmark frame in inertial frame
    R = Rotation.from_rotvec(lm_data[i,3:]).as_matrix().T
    plot_coordinate_axes(ax, t, R)


def main():
  directory = "../data/sim_2wr/"
  save_figs = True

  truth_data = np.loadtxt(directory + "truth.txt", dtype=float)

  t = truth_data[:,0]
  x = truth_data[:,1]
  y = truth_data[:,2]
  z = truth_data[:,3]
  r0 = truth_data[:,4]
  r1 = truth_data[:,5]
  r2 = truth_data[:,6]
  v0 = truth_data[:,7]
  v1 = truth_data[:,8]
  v2 = truth_data[:,9]
  om0 = truth_data[:,10]
  om1 = truth_data[:,11]
  om2 = truth_data[:,12]
  a0 = truth_data[:,13]
  a1 = truth_data[:,14]
  a2 = truth_data[:,15]
  alph0 = truth_data[:,16]
  alph1 = truth_data[:,17]
  alph2 = truth_data[:,18]
  dr = truth_data[:,19]
  dl = truth_data[:,20]
  b_g_x = truth_data[:,21]
  b_g_y = truth_data[:,22]
  b_g_z = truth_data[:,23]
  b_a_x = truth_data[:,24]
  b_a_y = truth_data[:,25]
  b_a_z = truth_data[:,26]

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

  truth_cam_data = np.loadtxt(directory + "truth_cam.txt", dtype=float)

  t_truth_cam = truth_cam_data[:,0]
  x_truth_cam = truth_cam_data[:,1]
  y_truth_cam = truth_cam_data[:,2]
  z_truth_cam = truth_cam_data[:,3]
  r0_truth_cam = truth_cam_data[:,4]
  r1_truth_cam = truth_cam_data[:,5]
  r2_truth_cam = truth_cam_data[:,6]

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
  ax[0].plot(t, x)
  ax[1].plot(t, y)
  ax[2].plot(t, z)
  ax[3].plot(t, r0)
  ax[4].plot(t, r1)
  ax[5].plot(t, r2)
  ax[0].plot(t_opt, x_opt)
  ax[1].plot(t_opt, y_opt)
  ax[2].plot(t_opt, z_opt)
  ax[3].plot(t_opt, r0_opt)
  ax[4].plot(t_opt, r1_opt)
  ax[5].plot(t_opt, r2_opt)
  ax[0].set_title("D0")

  fig, ax = plt.subplots(6,1)
  ax[0].plot(t, v0)
  ax[1].plot(t, v1)
  ax[2].plot(t, v2)
  ax[3].plot(t, om0)
  ax[4].plot(t, om1)
  ax[5].plot(t, om2)
  ax[0].plot(t_opt, v0_opt)
  ax[1].plot(t_opt, v1_opt)
  ax[2].plot(t_opt, v2_opt)
  ax[3].plot(t_opt, om0_opt)
  ax[4].plot(t_opt, om1_opt)
  ax[5].plot(t_opt, om2_opt)
  ax[0].set_title("D1")

  fig, ax = plt.subplots(6,1)
  ax[0].plot(t, a0)
  ax[1].plot(t, a1)
  ax[2].plot(t, a2)
  ax[3].plot(t, alph0)
  ax[4].plot(t, alph1)
  ax[5].plot(t, alph2)
  ax[0].set_title("D2")

  fig, ax = plt.subplots(6,1)
  ax[0].plot(t, b_g_x)
  ax[1].plot(t, b_g_y)
  ax[2].plot(t, b_g_z)
  ax[3].plot(t, b_a_x)
  ax[4].plot(t, b_a_y)
  ax[5].plot(t, b_a_z)
  ax[0].plot(t_opt, b_g_x_opt)
  ax[1].plot(t_opt, b_g_y_opt)
  ax[2].plot(t_opt, b_g_z_opt)
  ax[3].plot(t_opt, b_a_x_opt)
  ax[4].plot(t_opt, b_a_y_opt)
  ax[5].plot(t_opt, b_a_z_opt)
  ax[0].set_title("IMU biases")

  fig, ax = plt.subplots(2,1)
  ax[0].plot(t, dr)
  ax[1].plot(t, dl)
  ax[0].plot(t_opt, dr_opt)
  ax[1].plot(t_opt, dl_opt)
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
  ax[0].plot(t_truth_cam, x_truth_cam)
  ax[1].plot(t_truth_cam, y_truth_cam)
  ax[2].plot(t_truth_cam, z_truth_cam)
  ax[3].plot(t_truth_cam, r0_truth_cam)
  ax[4].plot(t_truth_cam, r1_truth_cam)
  ax[5].plot(t_truth_cam, r2_truth_cam)
  ax[0].plot(t_opt_cam, x_opt_cam)
  ax[1].plot(t_opt_cam, y_opt_cam)
  ax[2].plot(t_opt_cam, z_opt_cam)
  ax[3].plot(t_opt_cam, r0_opt_cam)
  ax[4].plot(t_opt_cam, r1_opt_cam)
  ax[5].plot(t_opt_cam, r2_opt_cam)
  ax[0].set_title("Cam")

  fig = plt.figure()
  ax = fig.add_subplot(111, projection='3d')
  ax.plot(x, y, z)
  ax.plot(x_opt, y_opt, z_opt)
  ax.plot(x_truth_cam, y_truth_cam, z_truth_cam)
  ax.plot(x_opt_cam, y_opt_cam, z_opt_cam)
  plot_lm_poses(ax, lm_data)
  # ax.set_xlim([-10, 10])
  # ax.set_ylim([-10, 10])
  # ax.set_zlim([-10, 10])

  ax.set_xlim([1.0, 4.0])
  ax.set_ylim([-0.5, 2.5])
  ax.set_zlim([-1.0, 2.0])
  ax.view_init(40.0, 180.0)
    
  # ax.set_xlim([-1.0, 3.0])
  # ax.set_ylim([-0.5, 3.5])
  # ax.set_zlim([-1.5, 2.5])
  # ax.view_init(40.0, 215.0)
  ax.legend(['true wheels', 'est wheels', 'true cam', 'est cam'])
  ax.set_xlabel("x (m)")
  ax.set_ylabel("y (m)")
  ax.set_zlabel("z (m)")

  if save_figs:
    fig.savefig('est_traj_gtsam.png', dpi=300, bbox_inches="tight")

  plt.show()

if __name__ == "__main__":
  main()