import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation

def plot_coordinate_axes(ax, t, R):
  ax.quiver(t.item(0), t.item(1), t.item(2), R.item(0,0), R.item(1,0), R.item(2,0), length=0.02, color='r')
  ax.quiver(t.item(0), t.item(1), t.item(2), R.item(0,1), R.item(1,1), R.item(2,1), length=0.02, color='g')
  ax.quiver(t.item(0), t.item(1), t.item(2), R.item(0,2), R.item(1,2), R.item(2,2), length=0.02, color='b')


def main():

  save_figs = True

  # pose0 = np.array([[-0.0388258,   0.0195342,    0.999055,    0.118429],
  #                  [  -0.999226,  0.00556211,  -0.0389412,    0.120268],
  #                  [-0.00631754,   -0.999794,   0.0193031,    0.186218],
  #                    [        0,           0,           0,           1]])
  # k0 = np.array([0.0419498, 0.0410558])
  # t0 = 0.0543327

  # pose1 = np.array([[-0.0373642,   0.0142543,      0.9992,    0.225444],
  #                  [  -0.999289,  0.00460764,  -0.0374332,    0.222748],
  #                  [-0.00513754,   -0.999888,    0.014072,    0.191482],
  #                  [          0,           0,           0,           1]])
  # k1 = np.array([0.0447032, 0.043724])
  # t1 = 0.0243502

  pose2 = np.array([[-0.014597,   0.0159486,    0.999766,    0.126855],
                    [-0.999885,  0.00383251,  -0.0146599,    0.135657],
                  [-0.00406542,   -0.999865,   0.0158908,    0.193143],
                    [      0.0,         0.0,         0.0,         1.0]])
  k2 = np.array([0.0440982, 0.0436779])
  t2 = 0.0329625

  pose3 = np.array([[-0.0254857,   0.0132117,    0.999588,    0.152774],
                     [-0.999671,  0.00254135,  -0.0255214,    0.131937],
                   [-0.00287749,   -0.999909,   0.0131426,    0.195599],
                             [0,           0,           0,           1]])
  k3 = np.array([0.0437352, 0.0427363])
  t3 = 0.0273514

  pose4 = np.array([[-0.0428938,   0.0171312,    0.998933,    0.118956],
                     [-0.999066,  0.00451154,  -0.0429769,    0.125205],
                   [-0.00524297,   -0.999843,   0.0169217,    0.189791],
                   [          0,           0,           0,           1]])
  k4 = np.array([0.0431585, 0.0420798])
  t4 = 0.0269801

  pose5 = np.array([[-0.0483372,   0.0147239,    0.998723,    0.127624],
                      [-0.99883, 0.000802818,  -0.0483543,    0.121124],
                   [-0.00151376,   -0.999891,   0.0146679,    0.191449],
                    [         0,           0,           0,           1]])
  k5 = np.array([0.0441783, 0.0424559])
  t5 = 0.022624

  pose6 = np.array([[-0.0471321,   0.0151796,    0.998773,     0.12032],
                   [  -0.998887,  0.00119948,  -0.0471557,    0.130143],
                   [-0.00191382,   -0.999884,   0.0151062,    0.191586],
                    [         0,           0,           0,           1]])
  k6 = np.array([0.0429451, 0.0419495])
  t6 = 0.0372711
  
  pose7 = np.array([[-0.0379898,   0.0126874,    0.999198,    0.191019],
                     [-0.999271,   0.0032051,  -0.0380333,    0.125142],
                   [-0.00368507,   -0.999914,   0.0125564,     0.19395],
                         [    0,           0,           0,           1]])
  k7 = np.array([0.045852, 0.0439077])
  t7 = 0.0402991

  pose8 = np.array([[-0.0512284,     0.014678,     0.998579,      0.12234],
                     [-0.998687, -0.000779127,   -0.0512225,     0.114679],
                   [2.61767e-05,    -0.999892,    0.0146986,     0.192572],
                             [0,            0,            0,            1]])
  k8 = np.array([0.0442517, 0.0423306])
  t8 = 0.019969

  pose9 = np.array([[-0.0461383,   0.0114087,     0.99887,    0.118221],
                     [-0.998928,  0.00328201,  -0.0461785,    0.117984],
                   [-0.00380514,    -0.99993,    0.011245,    0.198193],
                            [ 0,           0,           0,           1]])
  k9 = np.array([0.043909, 0.0422498])
  t9 = 0.0282668

  pose10 = np.array([[-0.0230663,  0.00947042,    0.999689,    0.178463],
                      [-0.999733, -0.00133822,  -0.0230546,    0.148322],
                     [0.00111946,   -0.999954,  0.00949876,    0.200766],
                          [    0,           0,           0,           1]])
  k10 = np.array([0.0452814, 0.0437111])
  t10 = 0.0259062

  pose11 = np.array([[-0.0517124,   0.0113601,    0.998597,    0.144746],
                      [-0.998661, 0.000846255,  -0.0517254,    0.135522],
                    [-0.00143267,   -0.999935,   0.0113012,    0.196657],
                      [        0,           0,           0,           1]])
  k11 = np.array([0.0439906, 0.0426117])
  t11 = 0.0420864

  pose12 = np.array([[-0.0344428,    0.0133599,     0.999317,      0.12495],
                      [-0.999407, -0.000713988,   -0.0344363,     0.112973],
                    [0.000253434,     -0.99991,    0.0133766,     0.192747],
                             [ 0,            0,            0,            1]])
  k12 = np.array([0.0429142, 0.0420066])
  t12 = 0.0214971

  pose13 = np.array([[-0.0322096,    0.0135658,     0.999389,     0.116051],
                   [   -0.999481, -0.000366712,   -0.0322076,     0.131361],
                   [-7.04326e-05,    -0.999908,    0.0135705,      0.19426],
                           [   0,            0,            0,            1]])
  k13 = np.array([0.0436208, 0.0424779])
  t13 = 0.03202

  pose14 = np.array([[-0.0148822,   0.0135487,    0.999797,    0.113758],
                    [  -0.999841,  0.00963266,  -0.0150134,    0.170559],
                    [-0.00983412,   -0.999862,   0.0134031,    0.190282],
                        [      0,           0,           0,           1]])
  k14 = np.array([0.0433852, 0.0429619])
  t14 = 0.017412

  calib_poses = [pose2, pose3, pose4, pose5, pose6, pose7, pose8, pose9, pose10, pose11, pose12, pose13, pose14]
  calib_ks = [k2, k3, k4, k5, k6, k7, k8, k9, k10, k11, k12, k13, k14]
  calib_ts = [t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12, t13, t14]

  fig = plt.figure(figsize=(3,1))
  plt.scatter(calib_ts, [0.0 for t in calib_ts], marker='+')
  plt.yticks([])
  plt.ylim([-0.1, 0.1])
  plt.xlabel(r'$\Delta t_\delta$' + '(s)')

  if save_figs:
    fig.savefig('calib_t_hw.png', dpi=300, bbox_inches="tight")

  fig = plt.figure(figsize=(2,2))
  plt.scatter([k.item(0) for k in calib_ks],[k.item(1) for k in calib_ks], marker='+')
  plt.xlabel(r'$k_1^{-1}$' + '(s/rad)')
  plt.ylabel(r'$k_2^{-1}$' + '(s/rad)')

  if save_figs:
    fig.savefig('calib_k_hw.png', dpi=300, bbox_inches="tight")

  fig = plt.figure(figsize=(10,3))
  ax = fig.add_subplot(111, projection='3d')
  for pose in calib_poses:
    plot_coordinate_axes(ax, pose[:3, 3], pose[:3,:3])
  ax.set_xlim([0.1, 0.2])
  ax.set_ylim([0.1, 0.2])
  ax.set_zlim([0.171, 0.209])
  ax.set_xlabel("x (m)")
  ax.set_ylabel("y (m)")
  ax.set_zlabel("z (m)")

  if save_figs:
    fig.savefig('calib_pose_hw.png', dpi=300, bbox_inches="tight")


  # compute means and std devs
  print("p_c/w^w mean: ", np.mean([pose.item(0,3) for pose in calib_poses]), " ", np.mean([pose.item(1,3) for pose in calib_poses]), " ", np.mean([pose.item(2,3) for pose in calib_poses]))
  print("p_c/w^w stdev: ", np.std([pose.item(0,3) for pose in calib_poses]), " ", np.std([pose.item(1,3) for pose in calib_poses]), " ", np.std([pose.item(2,3) for pose in calib_poses]))

  log_r = [Rotation.from_matrix(pose[:3,:3]).as_rotvec() for pose in calib_poses]
  print("Log R_c^w mean: ", np.mean([r.item(0) for r in log_r]), " ", np.mean([r.item(1) for r in log_r]), " ", np.mean([r.item(2) for r in log_r]))
  print("Log R_c^w stdev: ", np.std([r.item(0) for r in log_r]), " ", np.std([r.item(1) for r in log_r]), " ", np.std([r.item(2) for r in log_r]))

  print("k mean: ", np.mean([k.item(0) for k in calib_ks]), " ", np.mean([k.item(1) for k in calib_ks]))
  print("k stdev: ", np.std([k.item(0) for k in calib_ks]), " ", np.std([k.item(1) for k in calib_ks]))

  print("t mean: ", np.mean(calib_ts))
  print("t stdev: ", np.std(calib_ts))


  plt.show()



if __name__ == "__main__":
  main()
