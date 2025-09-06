#include <vector>
#include <cmath>
#include "lie_groups/so2.hpp"
#include "lie_groups/se2.hpp"
#include "spline/lie_spline.hpp"
#include <fstream>
#include <iostream>

int main()
{
  std::vector<double> params = {0.5, 0.5, 0.5, 0.5, 0.5, 4, 1, 0.1, 0.1, 0.1};
  std::shared_ptr<std::vector<lie_groups::SE2d>> ctrl_pts(new std::vector<lie_groups::SE2d>);
  for(double p : params)
    ctrl_pts->push_back(lie_groups::SE2d(-M_PI/3.0*p, 5.0*std::sin(3*p), -2*std::cos(0.4*p)));

  for(auto ctrl : *ctrl_pts)
    std::cout << ctrl.matrix() << "\n\n";

  double knot_spacing = 1.0;
  int k = 4;
  spline::SE2Spline spline(k);
  spline.init_ctrl_pts(ctrl_pts, 0.0, 1.0);

  int num_eval = 1000;
  double end_time = knot_spacing * (ctrl_pts->size() - k);
  std::vector<double> t_eval;
  for(int i = 0; i < num_eval; ++i)
    t_eval.push_back(end_time * static_cast<double>(i)/num_eval);

  std::vector<double> x, y, th;
  std::ofstream file("../data/spline_data.txt");
  for(auto t : t_eval)
  {
    lie_groups::SE2d T;
    Eigen::Vector3d v, a;
    spline.eval(t, &T, &v, &a);
    x.push_back(T.translation()(0));
    y.push_back(T.translation()(1));
    th.push_back(T.rotation().Log()(0));
    file << t << " " << x.back() << " " << y.back() << " " << th.back() << " "
      << v(0) << " " << v(1) << " " << v(2) << " " 
      << a(0) << " " << a(1) << " " << a(2) << "\n";
  }

  return 0;
}
