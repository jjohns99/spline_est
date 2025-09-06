import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import os

def wrap(th):
  while th > np.pi:
    th -= 2.0*np.pi
  while th < -np.pi:
    th += 2.0*np.pi
  return th

def main():
  save_figs = True
  df_inp_directory = "../data/se2_df_hw_inp/"
  df_noinp_directory = "../data/se2_df_hw_no_inp/"
  se2_directory = "../data/se2_hw/"

  truth_data = np.loadtxt(df_inp_directory + "truth.txt", dtype=float)

  t = truth_data[:,0] - truth_data[0,0]
  x = truth_data[:,1]
  y = truth_data[:,2]
  th = truth_data[:,3]
  v0 = truth_data[:,4]
  v1 = truth_data[:,5]
  v2 = truth_data[:,6]

  inp_data = np.loadtxt(df_inp_directory + "inp.txt", dtype=float)

  t_inp = inp_data[:,0] - inp_data[0,0]
  inp1 = inp_data[:,1]
  inp2 = inp_data[:,2]

  df_inp_opt_data = np.loadtxt(df_inp_directory + "opt.txt", dtype=float)

  t_df_inp_opt = df_inp_opt_data[:,0] - df_inp_opt_data[0,0]
  x_df_inp_opt = df_inp_opt_data[:,1]
  y_df_inp_opt = df_inp_opt_data[:,2]
  th_df_inp_opt = df_inp_opt_data[:,3]
  v0_df_inp_opt = df_inp_opt_data[:,4]
  v1_df_inp_opt = df_inp_opt_data[:,5]
  v2_df_inp_opt = df_inp_opt_data[:,6]
  inp1_df_inp_opt = df_inp_opt_data[:,7]
  inp2_df_inp_opt = df_inp_opt_data[:,8]
  b_gyro_df_inp_opt = df_inp_opt_data[:,9]
  b_acc_x_df_inp_opt = df_inp_opt_data[:,10]
  b_acc_y_df_inp_opt = df_inp_opt_data[:,11]

  df_noinp_opt_data = np.loadtxt(df_noinp_directory + "opt.txt", dtype=float)

  t_df_noinp_opt = df_noinp_opt_data[:,0] - df_noinp_opt_data[0,0]
  x_df_noinp_opt = df_noinp_opt_data[:,1]
  y_df_noinp_opt = df_noinp_opt_data[:,2]
  th_df_noinp_opt = df_noinp_opt_data[:,3]
  v0_df_noinp_opt = df_noinp_opt_data[:,4]
  v1_df_noinp_opt = df_noinp_opt_data[:,5]
  v2_df_noinp_opt = df_noinp_opt_data[:,6]
  inp1_df_noinp_opt = df_noinp_opt_data[:,7]
  inp2_df_noinp_opt = df_noinp_opt_data[:,8]
  b_gyro_df_noinp_opt = df_noinp_opt_data[:,9]
  b_acc_x_df_noinp_opt = df_noinp_opt_data[:,10]
  b_acc_y_df_noinp_opt = df_noinp_opt_data[:,11]

  se2_opt_data = np.loadtxt(se2_directory + "opt.txt", dtype=float)

  t_se2_opt = se2_opt_data[:,0] - se2_opt_data[0,0]
  x_se2_opt = se2_opt_data[:,1]
  y_se2_opt = se2_opt_data[:,2]
  th_se2_opt = se2_opt_data[:,3]
  v0_se2_opt = se2_opt_data[:,4]
  v1_se2_opt = se2_opt_data[:,5]
  v2_se2_opt = se2_opt_data[:,6]
  inp1_se2_opt = se2_opt_data[:,7]
  inp2_se2_opt = se2_opt_data[:,8]
  b_gyro_se2_opt = se2_opt_data[:,9]
  b_acc_x_se2_opt = se2_opt_data[:,10]
  b_acc_y_se2_opt = se2_opt_data[:,11]

  lm_data = np.loadtxt(df_inp_directory + "lm.txt", dtype=float)

  lm_x = lm_data[:,0]
  lm_y = lm_data[:,1]

  fig, ax = plt.subplots(3,1)
  ax[0].plot(t,x, color="tab:blue")
  ax[1].plot(t,y, color="tab:blue")
  ax[2].plot(t,th, color="tab:blue")
  ax[0].plot(t_se2_opt[1:-1],x_se2_opt[1:-1], color="mediumorchid")
  ax[1].plot(t_se2_opt[1:-1],y_se2_opt[1:-1], color="mediumorchid")
  ax[2].plot(t_se2_opt[1:-1],th_se2_opt[1:-1], color="mediumorchid")
  ax[0].plot(t_df_inp_opt[1:-1],x_df_inp_opt[1:-1], color="tab:orange")
  ax[1].plot(t_df_inp_opt[1:-1],y_df_inp_opt[1:-1], color="tab:orange")
  ax[2].plot(t_df_inp_opt[1:-1],th_df_inp_opt[1:-1], color="tab:orange")
  ax[0].set_title("pos")
  ax[2].legend(("truth", "se2 opt", "df opt"))

  fig, ax = plt.subplots(3,1)
  ax[0].plot(t[1:],v0[1:], color="tab:blue")
  ax[1].plot(t[1:],v1[1:], color="tab:blue")
  ax[2].plot(t[1:],v2[1:], color="tab:blue")
  ax[0].plot(t_se2_opt[1:-1],v0_se2_opt[1:-1], color="mediumorchid")
  ax[1].plot(t_se2_opt[1:-1],v1_se2_opt[1:-1], color="mediumorchid")
  ax[2].plot(t_se2_opt[1:-1],v2_se2_opt[1:-1], color="mediumorchid")
  ax[0].plot(t_df_inp_opt[1:-1],v0_df_inp_opt[1:-1], color="tab:orange")
  ax[1].plot(t_df_inp_opt[1:-1],v1_df_inp_opt[1:-1], color="tab:orange")
  ax[2].plot(t_df_inp_opt[1:-1],v2_df_inp_opt[1:-1], color="tab:orange")
  ax[0].set_title("vel")
  ax[2].legend(("truth", "se2 opt", "df opt"))

  fig, ax = plt.subplots(2,1)
  ax[0].plot(t_inp, inp1)
  ax[1].plot(t_inp, inp2)
  ax[0].plot(t_df_inp_opt[1:-1], inp1_df_inp_opt[1:-1])
  ax[1].plot(t_df_inp_opt[1:-1], inp2_df_inp_opt[1:-1])
  ax[0].set_title("inp")
  ax[1].legend(("truth", "opt"))

  fig, ax = plt.subplots(8,1)
  ax[0].plot(t,x, color="tab:blue")
  ax[1].plot(t,y, color="tab:blue")
  ax[2].plot(t,th, color="tab:blue")
  ax[0].plot(t_se2_opt[1:-1],x_se2_opt[1:-1], color="mediumorchid")
  ax[1].plot(t_se2_opt[1:-1],y_se2_opt[1:-1], color="mediumorchid")
  ax[2].plot(t_se2_opt[1:-1],th_se2_opt[1:-1], color="mediumorchid")
  ax[0].plot(t_df_inp_opt[1:-1],x_df_inp_opt[1:-1], color="tab:orange")
  ax[1].plot(t_df_inp_opt[1:-1],y_df_inp_opt[1:-1], color="tab:orange")
  ax[2].plot(t_df_inp_opt[1:-1],th_df_inp_opt[1:-1], color="tab:orange")
  # ax[0].plot(t_df_noinp_opt[1:-1],x_df_noinp_opt[1:-1], color="tab:brown")
  # ax[1].plot(t_df_noinp_opt[1:-1],y_df_noinp_opt[1:-1], color="tab:brown")
  # ax[2].plot(t_df_noinp_opt[1:-1],th_df_noinp_opt[1:-1], color="tab:brown")
  ax[3].plot(t[1:],v0[1:], color="tab:blue")
  ax[4].plot(t[1:],v1[1:], color="tab:blue")
  ax[5].plot(t[1:],v2[1:], color="tab:blue")
  ax[3].plot(t_se2_opt[1:-1],v0_se2_opt[1:-1], color="mediumorchid")
  ax[4].plot(t_se2_opt[1:-1],v1_se2_opt[1:-1], color="mediumorchid")
  ax[5].plot(t_se2_opt[1:-1],v2_se2_opt[1:-1], color="mediumorchid")
  ax[3].plot(t_df_inp_opt[1:-1],v0_df_inp_opt[1:-1], color="tab:orange")
  ax[4].plot(t_df_inp_opt[1:-1],v1_df_inp_opt[1:-1], color="tab:orange")
  ax[5].plot(t_df_inp_opt[1:-1],v2_df_inp_opt[1:-1], color="tab:orange")
  # ax[3].plot(t_df_noinp_opt[1:-1],v0_df_noinp_opt[1:-1], color="tab:brown")
  # ax[4].plot(t_df_noinp_opt[1:-1],v1_df_noinp_opt[1:-1], color="tab:brown")
  # ax[5].plot(t_df_noinp_opt[1:-1],v2_df_noinp_opt[1:-1], color="tab:brown")
  ax[6].plot(t_inp+0.1, inp1, color="tab:blue")
  ax[7].plot(t_inp+0.1, inp2, color="tab:blue")
  ax[6].plot(t_df_inp_opt, inp1_df_inp_opt, color="tab:orange")
  # ax[6].plot(t_df_inp_opt, inp1_df_noinp_opt, color="tab:brown")
  ax[7].plot([],[], color='mediumorchid')
  ax[7].plot(t_df_inp_opt, inp2_df_inp_opt, color="tab:orange")
  # ax[7].plot(t_df_inp_opt, inp2_df_noinp_opt, color="tab:brown")
  # ax[0].set_title("Hardware Trajectory")
  ax[0].set_ylabel(r'$t_x$' + " (m)", fontsize=8)
  ax[1].set_ylabel(r'$t_y$' + " (m)", fontsize=8)
  ax[2].set_ylabel(r'$\theta$' + " (rad)", fontsize=8)
  ax[3].set_ylabel(r'$v_x$' + " (m/s)", fontsize=8)
  ax[4].set_ylabel(r'$v_y$' + " (m/s)", fontsize=8)
  ax[5].set_ylabel(r'$\omega$' + " (rad/s)", fontsize=8)
  ax[6].set_ylabel(r'$\delta_r$', fontsize=8)
  ax[7].set_ylabel(r'$\delta_l$', fontsize=8)
  ax[7].set_xlabel(r'$t$' + " (s)", fontsize=8)
  # ax[7].legend(("truth", "se2 opt", "df opt (inp)", "df opt (no inp)",), loc="lower right")
  ax[7].legend(("truth", "se2 opt", "df opt"), loc="lower right")

  [ax[i].tick_params(labelbottom=False) for i in range(len(ax)-1)]
  fig.set_size_inches((6,6))
  fig.align_ylabels(ax)
  if save_figs:
    fig.savefig('hw_traj.png', dpi=300, bbox_inches="tight")

  # ax_err = [ax[i].twinx() for i in range(len(ax)-2)]
  # ax_err[0].plot(t[1:],[x[i]-x_df_inp_opt[i] for i in range(1,len(x))], color='g')
  # ax_err[1].plot(t[1:],[y[i]-y_df_inp_opt[i] for i in range(1,len(y))], color='g')
  # ax_err[2].plot(t[1:],[wrap(th[i]-th_df_inp_opt[i]) for i in range(1,len(th))], color='g')
  # ax_err[3].plot(t[1:],[v0[i]-v0_df_inp_opt[i] for i in range(1,len(v0))], color='g')
  # ax_err[4].plot(t[1:],[v1[i]-v1_df_inp_opt[i] for i in range(1,len(v1))], color='g')
  # ax_err[5].plot(t[1:],[v2[i]-v2_df_inp_opt[i] for i in range(1,len(v2))], color='g')
  # # [ax_err[i].set_ylabel('err') for i in range(len(ax_err))]
  # ax_err[3].set_ylabel('error')

  # [ax[i].tick_params(labelbottom=False) for i in range(len(ax)-1)]
  # [ax_err[i].tick_params(labelbottom=False) for i in range(len(ax_err))]

  # fig.set_size_inches((6,7))
  # fig.align_ylabels(ax)
  # fig.align_ylabels(ax_err)
  # if save_figs:
  #   fig.savefig('example_traj.png', dpi=300, bbox_inches="tight")

  # #error plot
  # fig, ax = plt.subplots(8,1)
  # ax[0].plot(t[1:],[x[i]-x_df_inp_opt[i] for i in range(1,len(x))])
  # ax[1].plot(t[1:],[y[i]-y_df_inp_opt[i] for i in range(1,len(y))])
  # ax[2].plot(t[1:],[wrap(th[i]-th_df_inp_opt[i]) for i in range(1,len(th))])
  # ax[3].plot(t[1:],[v0[i]-v0_df_inp_opt[i] for i in range(1,len(v0))])
  # ax[4].plot(t[1:],[v1[i]-v1_df_inp_opt[i] for i in range(1,len(v1))])
  # ax[5].plot(t[1:],[v2[i]-v2_df_inp_opt[i] for i in range(1,len(v2))])
  # ax[6].plot(t[1:],[f[i]-f_opt[i] for i in range(1,len(f))])
  # ax[7].plot(t[1:],[tau[i]-tau_opt[i] for i in range(1,len(tau))])

  #imu biases
  fig, ax = plt.subplots(3,1)
  ax[0].plot(t_df_inp_opt, b_gyro_df_inp_opt)
  ax[1].plot(t_df_inp_opt, b_acc_x_df_inp_opt)
  ax[2].plot(t_df_inp_opt, b_acc_y_df_inp_opt)
  ax[0].plot(t_se2_opt, b_gyro_se2_opt)
  ax[1].plot(t_se2_opt, b_acc_x_se2_opt)
  ax[2].plot(t_se2_opt, b_acc_y_se2_opt)
  ax[0].set_title("imu bias")
  ax[1].legend(("df opt", "se2 opt"))

  #xy plot
  plt.figure()
  plt.plot(x,y, color="tab:blue")
  plt.plot(x_se2_opt[1:-1], y_se2_opt[1:-1], color="mediumorchid")
  plt.plot(x_df_inp_opt[1:-1], y_df_inp_opt[1:-1], color="tab:orange")
  # plt.plot(x_df_noinp_opt[1:-1], y_df_noinp_opt[1:-1], color="tab:brown")
  plt.scatter(lm_x, lm_y, color='y')
  # plt.title("Hardware Trajectory")
  plt.xlabel(r'$t_x$' + " (m)")
  plt.ylabel(r'$t_y$' + " (m)")
  # plt.legend(("truth", "se2 opt", "df opt (inp)", "df opt (no inp)", "landmark"), loc="lower right")
  plt.legend(("truth", "se2 opt", "df opt", "landmark"), loc="lower right")
  fig = plt.gcf()
  fig.set_size_inches((5,2))
  if save_figs:
    fig.savefig('hw_traj_xy.png', dpi=300, bbox_inches="tight", transparent=True)


  imu_data = np.loadtxt(df_inp_directory + "imu.txt", dtype=float)

  t = imu_data[:,0]
  gyro = imu_data[:,1]
  accel_x = imu_data[:,2]
  accel_y = imu_data[:,3]

  fig, ax = plt.subplots(3,1)
  ax[0].plot(t,gyro)
  ax[1].plot(t,accel_x)
  ax[2].plot(t,accel_y)
  ax[0].set_title("imu")



  plt.show()


if __name__ == "__main__":
  main()