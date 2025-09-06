import numpy as np
import matplotlib.pyplot as plt

def main():
  data = np.loadtxt("../data/spline_data.txt", dtype=float)

  t = data[:,0]
  x = data[:,1]
  y = data[:,2]
  th = data[:,3]
  v0 = data[:,4]
  v1 = data[:,5]
  v2 = data[:,6]
  a0 = data[:,7]
  a1 = data[:,8]
  a2 = data[:,9]

  fig, ax = plt.subplots(3,1)
  ax[0].plot(t,x)
  ax[1].plot(t,y)
  ax[2].plot(t,th)
  ax[0].set_title("pos")

  fig, ax = plt.subplots(3,1)
  ax[0].plot(t,v0)
  ax[1].plot(t,v1)
  ax[2].plot(t,v2)
  ax[0].set_title("vel")

  fig, ax = plt.subplots(3,1)
  ax[0].plot(t,a0)
  ax[1].plot(t,a1)
  ax[2].plot(t,a2)
  ax[0].set_title("acc")

  plt.figure()
  plt.plot(x,y)

  plt.show()


if __name__ == "__main__":
  main()