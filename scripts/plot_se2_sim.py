import numpy as np
import matplotlib.pyplot as plt

def main():
  truth_data = np.loadtxt("../data/se2_sim/truth.txt", dtype=float)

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

  opt_data = np.loadtxt("../data/se2_sim/opt.txt", dtype=float)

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
  b_gyro_opt = opt_data[:,10]
  b_acc_x_opt = opt_data[:,11]
  b_acc_y_opt = opt_data[:,12]

  lm_data = np.loadtxt("../data/se2_sim/lm.txt", dtype=float)

  lm_x = lm_data[:,0]
  lm_y = lm_data[:,1]

  fig, ax = plt.subplots(3,1)
  ax[0].plot(t,x)
  ax[1].plot(t,y)
  ax[2].plot(t,th)
  ax[0].plot(t_opt,x_opt)
  ax[1].plot(t_opt,y_opt)
  ax[2].plot(t_opt,th_opt)
  ax[0].set_title("pos")
  ax[2].legend(("truth", "opt"))

  fig, ax = plt.subplots(3,1)
  ax[0].plot(t,v0)
  ax[1].plot(t,v1)
  ax[2].plot(t,v2)
  ax[0].plot(t_opt,v0_opt)
  ax[1].plot(t_opt,v1_opt)
  ax[2].plot(t_opt,v2_opt)
  ax[0].set_title("vel")
  ax[2].legend(("truth", "opt"))

  fig, ax = plt.subplots(3,1)
  ax[0].plot(t,a0)
  ax[1].plot(t,a1)
  ax[2].plot(t,a2)
  ax[0].plot(t_opt,a0_opt)
  ax[1].plot(t_opt,a1_opt)
  ax[2].plot(t_opt,a2_opt)
  ax[0].set_title("acc")
  ax[2].legend(("truth", "opt"))

  fig, ax = plt.subplots(2,1)
  ax[0].plot(t,f)
  ax[1].plot(t,tau)
  ax[0].set_title("inp")
  ax[1].legend(("truth"))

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

  plt.figure()
  plt.plot(x,y, color='b')
  plt.plot(x_opt, y_opt, color='g')
  plt.scatter(lm_x, lm_y)


  imu_data = np.loadtxt("../data/se2_sim/imu.txt", dtype=float)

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