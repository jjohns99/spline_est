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
  directory = "../data/se2_df_sim/F0.50_T0.07/"

  truth_data = np.loadtxt(directory + "truth.txt", dtype=float)

  t = truth_data[:,0]
  x = truth_data[:,1]
  y = truth_data[:,2]
  th = truth_data[:,3]
  v0 = truth_data[:,4]
  v1 = truth_data[:,5]
  v2 = truth_data[:,6]
  a0 = truth_data[:,7]
  a1 = truth_data[:,8]
  a2 = truth_data[:,9]
  f = truth_data[:,10]
  tau = truth_data[:,11]
  b_gyro = truth_data[:,12]
  b_acc_x = truth_data[:,13]
  b_acc_y = truth_data[:,14]

  opt_data = np.loadtxt(directory + "opt.txt", dtype=float)

  t_opt = opt_data[:,0]
  x_opt = opt_data[:,1]
  y_opt = opt_data[:,2]
  th_opt = opt_data[:,3]
  v0_opt = opt_data[:,4]
  v1_opt = opt_data[:,5]
  v2_opt = opt_data[:,6]
  a0_opt = opt_data[:,7]
  a1_opt = opt_data[:,8]
  a2_opt = opt_data[:,9]
  f_opt = opt_data[:,10]
  tau_opt = opt_data[:,11]
  b_gyro_opt = opt_data[:,12]
  b_acc_x_opt = opt_data[:,13]
  b_acc_y_opt = opt_data[:,14]

  lm_data = np.loadtxt(directory + "lm.txt", dtype=float)

  lm_x = lm_data[:,0]
  lm_y = lm_data[:,1]

  # fig, ax = plt.subplots(3,1)
  # ax[0].plot(t,x)
  # ax[1].plot(t,y)
  # ax[2].plot(t,th)
  # ax[0].plot(t_opt[1:-1],x_opt[1:-1])
  # ax[1].plot(t_opt[1:-1],y_opt[1:-1])
  # ax[2].plot(t_opt[1:-1],th_opt[1:-1])
  # ax[0].set_title("pos")
  # ax[2].legend(("truth", "opt"))

  # fig, ax = plt.subplots(3,1)
  # ax[0].plot(t,v0)
  # ax[1].plot(t,v1)
  # ax[2].plot(t,v2)
  # ax[0].plot(t_opt[1:-1],v0_opt[1:-1])
  # ax[1].plot(t_opt[1:-1],v1_opt[1:-1])
  # ax[2].plot(t_opt[1:-1],v2_opt[1:-1])
  # ax[0].set_title("vel")
  # ax[2].legend(("truth", "opt"))

  # fig, ax = plt.subplots(3,1)
  # ax[0].plot(t,a0)
  # ax[1].plot(t,a1)
  # ax[2].plot(t,a2)
  # ax[0].plot(t_opt[1:-1],a0_opt[1:-1])
  # ax[1].plot(t_opt[1:-1],a1_opt[1:-1])
  # ax[2].plot(t_opt[1:-1],a2_opt[1:-1])
  # ax[0].set_title("acc")
  # ax[2].legend(("truth", "opt"))

  # fig, ax = plt.subplots(2,1)
  # ax[0].plot(t,f)
  # ax[1].plot(t,tau)
  # ax[0].plot(t_opt[1:-1],f_opt[1:-1])
  # ax[1].plot(t_opt[1:-1],tau_opt[1:-1])
  # ax[0].set_title("inp")
  # ax[1].legend(("truth", "opt"))

  fig, ax = plt.subplots(8,1)
  ax[0].plot(t[1:],x[1:], linestyle='dotted')
  ax[1].plot(t[1:],y[1:], linestyle='dotted')
  ax[2].plot(t[1:],th[1:], linestyle='dotted')
  ax[0].plot(t_opt[1:-1],x_opt[1:-1], linestyle=(0, (3, 6)))
  ax[1].plot(t_opt[1:-1],y_opt[1:-1], linestyle=(0, (3, 6)))
  ax[2].plot(t_opt[1:-1],th_opt[1:-1], linestyle=(0, (3, 6)))
  ax[3].plot(t[1:],v0[1:], linestyle='dotted')
  ax[4].plot(t[1:],v1[1:], linestyle='dotted')
  ax[5].plot(t[1:],v2[1:], linestyle='dotted')
  ax[3].plot(t_opt[1:-1],v0_opt[1:-1], linestyle=(0, (3, 6)))
  ax[4].plot(t_opt[1:-1],v1_opt[1:-1], linestyle=(0, (3, 6)))
  ax[5].plot(t_opt[1:-1],v2_opt[1:-1], linestyle=(0, (3, 6)))
  ax[6].plot(t[1:],f[1:], linestyle='dotted')
  ax[7].plot(t[1:],tau[1:], linestyle='dotted')
  ax[6].plot(t_opt[1:-1],f_opt[1:-1], linestyle=(0, (3, 6)))
  ax[7].plot(t_opt[1:-1],tau_opt[1:-1], linestyle=(0, (3, 6)))
  # ax[0].set_title("Example Trajectory")
  ax[0].set_ylabel(r'$t_x$' + " (m)")
  ax[1].set_ylabel(r'$t_y$' + " (m)")
  ax[2].set_ylabel(r'$\theta$' + " (rad)")
  ax[3].set_ylabel(r'$v_x$' + " (m/s)")
  ax[4].set_ylabel(r'$v_y$' + " (m/s)")
  ax[5].set_ylabel(r'$\omega$' + " (rad/s)")
  ax[6].set_ylabel(r'$F$' + " (N)")
  ax[7].set_ylabel(r'$\tau$' + " (Nm)")
  ax[7].set_xlabel(r'$t$' + " (s)")
  ax[7].plot([],[], color='g', linestyle=(0, (3, 5, 1, 5)))
  ax[7].legend(("truth", "opt", "error"), loc="lower right")

  ax_err = [ax[i].twinx() for i in range(len(ax)-2)]
  ax_err[0].plot(t[1:],[x[i]-x_opt[i] for i in range(1,len(x))], color='g', linestyle=(0, (3, 5, 1, 5)))
  ax_err[0].set_ylabel('err (m)')
  ax_err[1].plot(t[1:],[y[i]-y_opt[i] for i in range(1,len(y))], color='g', linestyle=(0, (3, 5, 1, 5)))
  ax_err[1].set_ylabel('err (m)')
  ax_err[2].plot(t[1:],[wrap(th[i]-th_opt[i]) for i in range(1,len(th))], color='g', linestyle=(0, (3, 5, 1, 5)))
  ax_err[2].set_ylabel('err (rad)')
  ax_err[3].plot(t[1:],[v0[i]-v0_opt[i] for i in range(1,len(v0))], color='g', linestyle=(0, (3, 5, 1, 5)))
  ax_err[3].set_ylabel('err (m/s)')
  ax_err[4].plot(t[1:],[v1[i]-v1_opt[i] for i in range(1,len(v1))], color='g', linestyle=(0, (3, 5, 1, 5)))
  ax_err[4].set_ylabel('err (m/s)')
  ax_err[5].plot(t[1:],[v2[i]-v2_opt[i] for i in range(1,len(v2))], color='g', linestyle=(0, (3, 5, 1, 5)))
  ax_err[5].set_ylabel('err (rad/s)')
  # [ax_err[i].set_ylabel('err') for i in range(len(ax_err))]
  # ax_err[3].set_ylabel('error')

  [ax[i].tick_params(labelbottom=False) for i in range(len(ax)-1)]
  [ax_err[i].tick_params(labelbottom=False) for i in range(len(ax_err))]

  fig.set_size_inches((6,7))
  fig.align_ylabels(ax)
  fig.align_ylabels(ax_err)
  if save_figs:
    fig.savefig('example_traj.png', dpi=300, bbox_inches="tight")

  #error plot
  fig, ax = plt.subplots(8,1)
  ax[0].plot(t[1:],[x[i]-x_opt[i] for i in range(1,len(x))])
  ax[1].plot(t[1:],[y[i]-y_opt[i] for i in range(1,len(y))])
  ax[2].plot(t[1:],[wrap(th[i]-th_opt[i]) for i in range(1,len(th))])
  ax[3].plot(t[1:],[v0[i]-v0_opt[i] for i in range(1,len(v0))])
  ax[4].plot(t[1:],[v1[i]-v1_opt[i] for i in range(1,len(v1))])
  ax[5].plot(t[1:],[v2[i]-v2_opt[i] for i in range(1,len(v2))])
  ax[6].plot(t[1:],[f[i]-f_opt[i] for i in range(1,len(f))])
  ax[7].plot(t[1:],[tau[i]-tau_opt[i] for i in range(1,len(tau))])

  #imu biases
  fig, ax = plt.subplots(3,1)
  ax[0].plot(t[1:], b_gyro[1:])
  ax[0].plot(t_opt, b_gyro_opt)
  ax[1].plot(t[1:], b_acc_x[1:])
  ax[1].plot(t_opt, b_acc_x_opt)
  ax[2].plot(t[1:], b_acc_y[1:])
  ax[2].plot(t_opt, b_acc_y_opt)
  ax[0].set_title("imu bias")
  ax[1].legend(("truth", "opt"))

  # fig, ax = plt.subplots(3,1)
  # ax[0].plot(t,a0)
  # ax[1].plot(t,a1)
  # ax[2].plot(t,a2)
  # ax[0].plot(t_opt[1:-1],a0_opt[1:-1])
  # ax[1].plot(t_opt[1:-1],a1_opt[1:-1])
  # ax[2].plot(t_opt[1:-1],a2_opt[1:-1])
  # ax[0].set_title("acc")
  # ax[2].legend(("truth", "opt"))

  # fig, ax = plt.subplots(2,1)
  # ax[0].plot(t,f)
  # ax[1].plot(t,tau)
  # ax[0].plot(t_opt[1:-1],f_opt[1:-1])
  # ax[1].plot(t_opt[1:-1],tau_opt[1:-1])
  # ax[0].set_title("inp")
  # ax[1].legend(("truth", "opt"))

  plt.figure()
  dirs = [x[0] for x in os.walk("../data/se2_df_sim")][1:]
  for dir in dirs:
    truth_data_i = np.loadtxt(dir + "/truth.txt", dtype=float)
    x_i = truth_data_i[:,1]
    y_i = truth_data_i[:,2]
    opt_data_i = np.loadtxt(dir + "/opt.txt", dtype=float)
    x_opt_i = opt_data_i[:,1]
    y_opt_i = opt_data_i[:,2]
    plt.plot(x_i,y_i, color="tab:blue", linestyle = 'dotted' if (dir + "/") != directory else 'solid')
    plt.plot(x_opt_i, y_opt_i, color="tab:orange", linestyle = (0, (3, 6)) if (dir + "/") != directory else 'solid')

  plt.scatter(lm_x, lm_y, color='y')
  plt.xlabel(r'$t_x$' + " (m)")
  plt.ylabel(r'$t_y$' + " (m)")
  # plt.title("Example Trajectories")
  legend_elements = [Line2D([0], [0], color='tab:blue', linestyle = 'dotted', lw=2, label='truth'),
                     Line2D([0], [0], color='tab:orange', linestyle = (0, (3, 6)), lw=2, label='opt'),
                     Line2D([0], [0], marker='o', color='w', markerfacecolor='y', markersize=10, label='landmark')]
  plt.legend(handles=legend_elements, loc="lower right")
  plt.xlim([-1.5, 6.0])
  plt.ylim([-5.5, 5.5])
  fig = plt.gcf()
  fig.set_size_inches((5,4))
  if save_figs:
    fig.savefig('example_traj_xy.png', dpi=300, bbox_inches="tight")

  imu_data = np.loadtxt(directory + "imu.txt", dtype=float)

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